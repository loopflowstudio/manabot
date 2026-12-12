//! Project a committed event while its subjects still have the appearances and
//! visibility they had when it happened. Only the labels used by one line leave
//! this projection. Later positions (even in the same step) cannot add a name.

use crate::{
    cards::content_pack::default_content_pack,
    experience::{
        LookAction, ObjectRenderId, PlayerId as Seat, PresentationKind as Kind, PresentationLabels,
        RequiredNullable, StackRenderId, SubjectRef,
    },
    flow::{
        event::{DamageTarget, EventSubject, GameEvent, ObjectEventRef},
        game::Game,
        presentation::PresentationLine,
    },
    state::{
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId, Target},
        stack_object::StackObject,
        zone::ZoneType,
    },
};

fn seat(player: PlayerId) -> Seat {
    Seat(player.0 as u8)
}

impl PresentationLabels {
    fn object(&mut self, game: &Game, id: ObjectRenderId, object: ObjectId) {
        let id = format!("{}:{}", id.entity, id.incarnation);
        let (name, key) = game.object_label(object);
        if let Some(key) = key {
            self.object_keys.insert(id.clone(), key.to_owned());
        } else {
            self.object_keys.remove(&id);
        }
        self.objects.insert(id, name);
    }

    fn stack(&mut self, id: StackRenderId, name: String, key: Option<&str>) {
        let id = id.0.to_string();
        if let Some(key) = key {
            self.stack_keys.insert(id.clone(), key.to_owned());
        } else {
            self.stack_keys.remove(&id);
        }
        self.stacks.insert(id, name);
    }

    fn line(self, kind: Kind) -> PresentationLine {
        PresentationLine {
            kind,
            labels: self,
            combat: false,
        }
    }
}

impl Game {
    fn object_label(&self, object: ObjectId) -> (String, Option<&'static str>) {
        let name = self.observed_object_name(object);
        let key = self.observed_definition(object).and_then(|definition| {
            let is_copy = if self.state.live(object).is_some() {
                self.state.effects.copy_on(object).is_some()
            } else {
                self.object_lki(object)
                    .is_some_and(|lki| lki.definition_id != self.state.source_base(object).0)
            };
            (!definition.key.is_empty() && (!is_copy || name == definition.registry_name()))
                .then_some(definition.key)
        });
        (name, key)
    }

    fn can_name_object(&self, object: ObjectId, viewer: PlayerId) -> bool {
        // A departed battlefield object keeps its exact public appearance in LKI.
        self.object_lki(object).is_some() || self.visible_reference(object, viewer).object.is_some()
    }

    fn named_object(
        &self,
        object: ObjectId,
        viewer: PlayerId,
        labels: &mut PresentationLabels,
    ) -> Option<ObjectRenderId> {
        if !self.can_name_object(object, viewer) {
            return None;
        }
        let id = self.object_event_ref(object)?.into();
        labels.object(self, id, object);
        Some(id)
    }

    /// Combat and death facts already carry a public appearance, including a
    /// face-down alias. Look up only that appearance's effective name.
    fn named_permanent(
        &self,
        reference: ObjectEventRef,
        labels: &mut PresentationLabels,
    ) -> ObjectRenderId {
        let object = self
            .state
            .permanents
            .iter()
            .flatten()
            .find(|p| p.id == reference.entity)
            .map(|p| p.object)
            .or_else(|| {
                self.state
                    .object_lki
                    .iter()
                    .find(|(_, lki)| lki.presentation_id == reference.entity)
                    .map(|(object, _)| *object)
            });
        let id = reference.into();
        if let Some(object) =
            object.filter(|object| self.object_event_ref(*object) == Some(reference))
        {
            labels.object(self, id, object);
        }
        id
    }

    // The legacy board identifies a stacked spell by its card's display id.
    fn named_spell(
        &self,
        object: ObjectId,
        labels: &mut PresentationLabels,
    ) -> Option<StackRenderId> {
        let stack = StackRenderId(self.object_event_ref(object)?.entity.0.into());
        let info = self.spell_info(object)?;
        if self.observed_face_down(object) || self.is_face_down_in_exile(object) {
            labels.stack(stack, self.observed_object_name(object), None);
        } else {
            let definition = default_content_pack().definition(info.definition_id)?;
            let key = (!definition.key.is_empty()).then_some(definition.key);
            labels.stack(stack, definition.printed.name.clone(), key);
        }
        Some(stack)
    }

    fn name_stack_source(
        &self,
        object: ObjectId,
        stack: StackRenderId,
        viewer: PlayerId,
        labels: &mut PresentationLabels,
    ) {
        if self.can_name_object(object, viewer) && self.object_event_ref(object).is_some() {
            let (name, key) = self.object_label(object);
            labels.stack(stack, name, key);
        }
    }

    fn permanent_or_lki_object(&self, permanent: PermanentId) -> Option<ObjectId> {
        self.permanent_object(permanent).or_else(|| {
            self.state
                .object_lki
                .for_permanent(permanent)
                .map(|lki| lki.object)
        })
    }

    fn named_target(
        &self,
        target: Target,
        viewer: PlayerId,
        labels: &mut PresentationLabels,
    ) -> Option<SubjectRef> {
        Some(match target {
            Target::Player(player) => SubjectRef::Player { id: seat(player) },
            Target::Permanent(p) => SubjectRef::Object {
                id: self.named_object(self.permanent_or_lki_object(p)?, viewer, labels)?,
            },
            Target::GraveyardCard(card) | Target::ExiledCard(card) => SubjectRef::Object {
                id: self.named_object(card, viewer, labels)?,
            },
            Target::StackSpell(spell) => SubjectRef::Stack {
                id: self.named_spell(spell, labels)?,
            },
            Target::StackAbility(id) => {
                let source = self.stack_ability_source(id)?;
                let stack = StackRenderId(id.0.into());
                self.name_stack_source(source, stack, viewer, labels);
                SubjectRef::Stack { id: stack }
            }
        })
    }

    /// One `targeted` line per target a spell or ability on the stack chose,
    /// after the line that put it there.
    fn target_lines(
        &self,
        targets: &[Target],
        stack: StackRenderId,
        source: &PresentationLabels,
        viewer: PlayerId,
    ) -> Vec<PresentationLine> {
        let id = stack.0.to_string();
        let name = source.stacks.get(&id);
        let key = source.stack_keys.get(&id).map(String::as_str);
        targets
            .iter()
            .filter_map(|target| {
                let mut labels = PresentationLabels::default();
                let target = self.named_target(*target, viewer, &mut labels)?;
                if let Some(name) = name {
                    labels.stack(stack, name.clone(), key);
                }
                Some(labels.line(Kind::Targeted {
                    source: SubjectRef::Stack { id: stack },
                    target,
                }))
            })
            .collect()
    }

    pub(super) fn mill_skipped_line(player: PlayerId, count: u32) -> Vec<PresentationLine> {
        vec![PresentationLabels::default().line(Kind::MillSkipped {
            player: seat(player),
            count,
        })]
    }

    pub(super) fn pass_line(player: PlayerId) -> Vec<PresentationLine> {
        vec![PresentationLabels::default().line(Kind::Passed {
            player: seat(player),
        })]
    }

    pub(super) fn lost_line(player: PlayerId) -> Vec<PresentationLine> {
        vec![PresentationLabels::default().line(Kind::Lost {
            player: seat(player),
        })]
    }

    pub(super) fn destroyed_line(&self, objects: &[ObjectEventRef]) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let objects: Vec<ObjectRenderId> = objects
            .iter()
            .map(|r| self.named_permanent(*r, &mut labels))
            .collect();
        if objects.is_empty() {
            return vec![];
        }
        vec![labels.line(Kind::Destroyed { objects })]
    }

    pub(super) fn pt_changed_line(
        &self,
        objects: &[ObjectId],
        power: i32,
        toughness: i32,
        viewer: PlayerId,
    ) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let objects: Vec<ObjectRenderId> = objects
            .iter()
            .filter_map(|object| self.named_object(*object, viewer, &mut labels))
            .collect();
        if objects.is_empty() {
            return vec![];
        }
        vec![labels.line(Kind::PtChanged {
            objects,
            power,
            toughness,
        })]
    }

    pub(super) fn control_changed_line(
        &self,
        object: ObjectId,
        controller: PlayerId,
        returned: bool,
        viewer: PlayerId,
    ) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let Some(object) = self.named_object(object, viewer, &mut labels) else {
            return vec![];
        };
        vec![labels.line(Kind::ControlChanged {
            object,
            controller: seat(controller),
            returned,
        })]
    }

    pub(super) fn draw_line(
        &self,
        player: PlayerId,
        card: ObjectId,
        viewer: PlayerId,
    ) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let object = (self.shares_information(viewer, player)
            && self.state.zones.zone_of(card) == Some(ZoneType::Hand))
        .then(|| self.named_object(card, viewer, &mut labels))
        .flatten();
        vec![labels.line(Kind::Drew {
            player: seat(player),
            object,
        })]
    }

    pub(super) fn stack_line(
        &self,
        stacked: &StackObject,
        viewer: PlayerId,
        resolving: bool,
    ) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let Some(object) = stacked.source_object() else {
            return vec![];
        };
        let kind = if matches!(stacked, StackObject::Spell(_)) {
            let Some(stack) = self.named_spell(object, &mut labels) else {
                return vec![];
            };
            Kind::Resolved { stack }
        } else {
            let Some(source) = self.named_object(object, viewer, &mut labels) else {
                return vec![];
            };
            let stack = StackRenderId(stacked.id().0.into());
            let (name, key) = self.object_label(object);
            labels.stack(stack, name, key);
            if resolving {
                Kind::AbilityResolved { source, stack }
            } else {
                let targets = self.target_lines(stacked.targets(), stack, &labels, viewer);
                let mut lines = vec![labels.line(Kind::Activated {
                    source,
                    controller: seat(stacked.controller()),
                    stack,
                })];
                lines.extend(targets);
                return lines;
            }
        };
        vec![labels.line(kind)]
    }

    pub(super) fn ability_fizzled_line(
        &self,
        stacked: &StackObject,
        viewer: PlayerId,
    ) -> Vec<PresentationLine> {
        let mut labels = PresentationLabels::default();
        let stack = StackRenderId(stacked.id().0.into());
        if let Some(object) = stacked.source_object() {
            self.name_stack_source(object, stack, viewer, &mut labels);
        }
        vec![labels.line(Kind::Countered { stack })]
    }

    pub(super) fn event_lines(&self, event: &GameEvent, viewer: PlayerId) -> Vec<PresentationLine> {
        use GameEvent::*;
        let mut labels = PresentationLabels::default();
        let kind = match event {
            SpellCast {
                object_id,
                targets,
                caster,
                ..
            } => {
                let (Some(object), Some(stack)) = (
                    self.named_object(*object_id, viewer, &mut labels),
                    self.named_spell(*object_id, &mut labels),
                ) else {
                    return vec![];
                };
                let targets = self.target_lines(targets, stack, &labels, viewer);
                let mut lines = vec![labels.line(Kind::Cast {
                    object,
                    stack,
                    controller: seat(*caster),
                })];
                lines.extend(targets);
                return lines;
            }
            SpellCountered { object_id, .. } => {
                let Some(stack) = self.named_spell(*object_id, &mut labels) else {
                    return vec![];
                };
                Kind::Countered { stack }
            }
            DamageDealt {
                source,
                target,
                amount,
                combat: false,
            } => {
                let target = match target {
                    DamageTarget::Player(p) => Target::Player(*p),
                    DamageTarget::Permanent(p) => Target::Permanent(*p),
                };
                let Some(target) = self.named_target(target, viewer, &mut labels) else {
                    return vec![];
                };
                let source = source.and_then(|id| {
                    if self.spell_on_stack(id).is_some() {
                        self.named_spell(id, &mut labels)
                            .map(|id| SubjectRef::Stack { id })
                    } else {
                        self.named_object(id, viewer, &mut labels)
                            .map(|id| SubjectRef::Object { id })
                    }
                });
                Kind::Damage {
                    source: RequiredNullable(source),
                    target,
                    amount: *amount as i32,
                }
            }
            CombatAttackersDeclared {
                attackers,
                defender,
                permanent_defenders,
                ..
            } => {
                if let Some(overrides) = permanent_defenders.as_deref().filter(|v| !v.is_empty()) {
                    let mut groups: Vec<(Option<ObjectEventRef>, Vec<ObjectEventRef>)> = Vec::new();
                    for attacker in attackers {
                        let target = overrides
                            .iter()
                            .find(|(a, _)| a == attacker)
                            .map(|(_, pw)| *pw);
                        if let Some((_, list)) = groups.iter_mut().find(|(t, _)| *t == target) {
                            list.push(*attacker);
                        } else {
                            groups.push((target, vec![*attacker]));
                        }
                    }
                    return groups
                        .into_iter()
                        .map(|(target, group)| {
                            let mut labels = PresentationLabels::default();
                            let attackers = group
                                .iter()
                                .map(|r| self.named_permanent(*r, &mut labels))
                                .collect();
                            let defender = match target {
                                Some(pw) => SubjectRef::Object {
                                    id: self.named_permanent(pw, &mut labels),
                                },
                                None => SubjectRef::Player {
                                    id: seat(*defender),
                                },
                            };
                            labels.line(Kind::AttackGroup {
                                attackers,
                                defender,
                            })
                        })
                        .collect();
                }
                Kind::AttackGroup {
                    attackers: attackers
                        .iter()
                        .map(|r| self.named_permanent(*r, &mut labels))
                        .collect(),
                    defender: SubjectRef::Player {
                        id: seat(*defender),
                    },
                }
            }
            BlockersDeclared { assignments } => {
                return assignments
                    .iter()
                    .filter(|(_, blockers)| !blockers.is_empty())
                    .map(|(attacker, blockers)| {
                        let mut labels = PresentationLabels::default();
                        let attacker = self.named_permanent(*attacker, &mut labels);
                        let blockers = blockers
                            .iter()
                            .map(|r| self.named_permanent(*r, &mut labels))
                            .collect();
                        labels.line(Kind::Blocked { attacker, blockers })
                    })
                    .collect()
            }
            CombatDamageDealt {
                source,
                target,
                amount,
            } => {
                let source = SubjectRef::Object {
                    id: self.named_permanent(*source, &mut labels),
                };
                let target = match target {
                    EventSubject::Object(r) => SubjectRef::Object {
                        id: self.named_permanent(*r, &mut labels),
                    },
                    EventSubject::Player(p) => SubjectRef::Player { id: seat(*p) },
                };
                let mut line = labels.line(Kind::Damage {
                    source: RequiredNullable(Some(source)),
                    target,
                    amount: *amount as i32,
                });
                line.combat = true;
                return vec![line];
            }
            PermanentsDied { objects } => {
                let sacrificed = self
                    .presentation
                    .as_deref()
                    .map(|sink| sink.sacrificed.as_slice())
                    .unwrap_or(&[]);
                let objects: Vec<ObjectRenderId> = objects
                    .iter()
                    .filter(|r| !sacrificed.contains(r))
                    .map(|r| self.named_permanent(*r, &mut labels))
                    .collect();
                if objects.is_empty() {
                    return vec![];
                }
                Kind::Died { objects }
            }
            PermanentSacrificed {
                object_id,
                controller,
                ..
            } => {
                let Some(object) = self.named_object(*object_id, viewer, &mut labels) else {
                    return vec![];
                };
                Kind::Sacrificed {
                    objects: vec![object],
                    player: seat(*controller),
                }
            }
            LibrarySearched { player } => Kind::Searched {
                player: seat(*player),
            },
            Scried { player } => Kind::Looked {
                player: seat(*player),
                action: LookAction::Scry,
            },
            Proliferated { .. } => return vec![],
            FacedDilemma { .. } => return vec![],
            CoinFlipped { .. } => return vec![],
            DieRolled { .. } => return vec![],
            Connived { .. } => return vec![],
            Surveilled { player } => Kind::Looked {
                player: seat(*player),
                action: LookAction::Surveil,
            },
            DayNightChanged { to, .. } => Kind::DayNight { to: *to },
            TurnStarted {
                player,
                turn_number,
            } => Kind::TurnStarted {
                player: seat(*player),
                turn_number: *turn_number as u32,
            },
            CardMoved {
                object_id,
                from,
                departed,
                to,
                controller,
                face_down: false,
                ..
            } => {
                if from.is_none() && *to == ZoneType::Battlefield {
                    if self.state[*object_id].kind() != ObjectKind::Token {
                        return vec![];
                    }
                    let Some(object) = self.named_object(*object_id, viewer, &mut labels) else {
                        return vec![];
                    };
                    Kind::TokenCreated {
                        objects: vec![object],
                        player: seat(*controller),
                    }
                } else if *to == ZoneType::Exile {
                    // Use the departed permanent's identity for face-up battlefield departures
                    // so the board highlights the permanent that left.
                    let subject = if *from == Some(ZoneType::Battlefield) {
                        departed
                            .filter(|departed| !self.observed_face_down(*departed))
                            .unwrap_or(*object_id)
                    } else {
                        *object_id
                    };
                    let Some(object) = self.named_object(subject, viewer, &mut labels) else {
                        return vec![];
                    };
                    Kind::Exiled {
                        objects: vec![object],
                    }
                } else if let (Some(from), Some(departed)) = (from, departed) {
                    let played = *to == ZoneType::Battlefield
                        && self.presentation.as_ref().and_then(|sink| sink.land_play)
                            == Some(*departed);
                    let discarded = (*from, *to) == (ZoneType::Hand, ZoneType::Graveyard);
                    let milled = (*from, *to) == (ZoneType::Library, ZoneType::Graveyard)
                        && self.presentation.as_ref().is_some_and(|sink| sink.milling);
                    if !played && !discarded && !milled {
                        return vec![];
                    }
                    let Some(object) = self.named_object(*object_id, viewer, &mut labels) else {
                        return vec![];
                    };
                    if played {
                        Kind::LandPlayed {
                            object,
                            player: seat(*controller),
                        }
                    } else if milled {
                        Kind::Milled {
                            objects: vec![object],
                            player: seat(*controller),
                        }
                    } else {
                        Kind::Discarded {
                            objects: vec![object],
                            player: seat(*controller),
                        }
                    }
                } else {
                    return vec![];
                }
            }
            CardRevealed { owner, definition } => {
                let Some(card) = default_content_pack().definition(*definition) else {
                    return vec![];
                };
                Kind::Revealed {
                    player: seat(*owner),
                    cards: vec![card.printed.name.clone()],
                }
            }
            AbilityTriggered {
                source_object,
                controller,
                ability,
                ..
            } => {
                let Some(source_object) = source_object else {
                    return vec![];
                };
                let Some(source) = self.named_object(*source_object, viewer, &mut labels) else {
                    return vec![];
                };
                let stack = StackRenderId(ability.0.into());
                let (name, key) = self.object_label(*source_object);
                labels.stack(stack, name, key);
                let targets = self
                    .stack_index_of(Target::StackAbility(*ability))
                    .map_or(&[][..], |index| self.state.stack_objects[index].targets());
                let targets = self.target_lines(targets, stack, &labels, viewer);
                let mut lines = vec![labels.line(Kind::Triggered {
                    source,
                    controller: seat(*controller),
                    stack,
                })];
                lines.extend(targets);
                return lines;
            }
            CountersPut {
                permanent,
                kind,
                count,
                total,
                ..
            } => {
                let Some(object) = self
                    .permanent_or_lki_object(*permanent)
                    .and_then(|o| self.named_object(o, viewer, &mut labels))
                else {
                    return vec![];
                };
                Kind::Counters {
                    object,
                    counter: kind.name().to_owned(),
                    count: *count,
                    total: *total,
                }
            }
            // Damage to a player tells its own life loss; `presentation_event`
            // drops the change that follows it.
            LifeChanged {
                player, old, new, ..
            } => Kind::Life {
                player: seat(*player),
                amount: new - old,
                total: *new,
            },
            _ => return vec![],
        };
        vec![labels.line(kind)]
    }
}
