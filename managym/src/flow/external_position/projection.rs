//! The control sees the same inputs as a Forge seat, not an engine clone.

use super::ability_match::{projected_trigger_mode, ActivationCost};
use super::*;
use crate::{
    agent::action::ActionSpaceKind,
    flow::opening::Stage,
    state::ability::{HistoryTurn, TurnCount},
};

impl Ref {
    fn card(object: &Object) -> Self {
        Self {
            kind: RefKind::Card,
            id: object.id.0,
        }
    }

    fn player(id: PlayerId) -> Self {
        Self {
            kind: RefKind::Player,
            id: id.0 as u32,
        }
    }
}

fn current_object<'a>(
    game: &'a Game,
    object: ObjectId,
    role: &str,
) -> Result<&'a Object, AgentError> {
    game.state
        .object(object)
        .map_err(|error| invalid(format!("{role} is not current ({error:?})")))
}

impl MenuOption {
    fn inspected_card(object: &Object) -> Self {
        Self {
            _kind: "card".into(),
            source: Some(Ref::card(object)),
            target: None,
            _target_groups: Vec::new(),
            ability: None,
            _cast_route: None,
            name: Some(object.name.clone()),
        }
    }
}

impl ExternalDecision {
    pub fn from_game(game: &Game) -> Result<Self, AgentError> {
        let space = game
            .action_space()
            .ok_or_else(|| invalid("no live decision"))?;
        let viewer = space.player.ok_or_else(|| invalid("no live chooser"))?;
        let mut options = Vec::new();
        let (method, min, max) = if let Some(opening) = game.state.opening() {
            match opening.stage {
                Stage::Declare => {
                    let count = usize::from(opening.mulligans[viewer.0]);
                    ("mulliganKeepHand", count, count)
                }
                Stage::Bottom => {
                    let count = usize::from(opening.remaining_to_bottom());
                    ("tuckCardsViaMulligan", count, count)
                }
                Stage::Enter => {
                    return Err(invalid("opening battlefield entry has no Forge prompt"));
                }
                Stage::Exile => {
                    return Err(invalid("opening exile has no Forge prompt"));
                }
            }
        } else if let Some(resolution) = &game.state.suspended_decision {
            match &resolution.decision {
                Decision::Scry {
                    looked,
                    top,
                    bottom,
                    ..
                } if top.is_empty() && bottom.is_empty() => {
                    options = inspected_options(game, looked)?;
                    ("arrangeForScry", 0, looked.len())
                }
                Decision::Surveil {
                    looked, graveyard, ..
                } if graveyard.is_empty() => {
                    options = inspected_options(game, looked)?;
                    ("arrangeForSurveil", 0, looked.len())
                }
                Decision::Discard {
                    remaining,
                    selected,
                    ..
                } if selected.is_empty() => (
                    "chooseCardsToDiscardToMaximumHandSize",
                    *remaining,
                    *remaining,
                ),
                _ => {
                    return Err(invalid(
                        "no independent Forge counterpart for this resolution choice",
                    ));
                }
            }
        } else {
            match space.kind {
                ActionSpaceKind::Priority => ("chooseSpellAbilityToPlay", 0, 1),
                ActionSpaceKind::DeclareAttacker => ("declareAttackers", 0, 0),
                ActionSpaceKind::DeclareBlocker => ("declareBlockers", 0, 0),
                _ => {
                    return Err(invalid(
                        "no independent Forge counterpart for this decision",
                    ));
                }
            }
        };
        Ok(Self {
            kind: "decision".into(),
            position: ExternalPosition::from_game(game, viewer)?,
            method: method.into(),
            options,
            min,
            max,
            trigger_confirmation: None,
        })
    }
}

fn inspected_options(game: &Game, looked: &[ObjectId]) -> Result<Vec<MenuOption>, AgentError> {
    looked
        .iter()
        .map(|&id| {
            Ok(MenuOption::inspected_card(current_object(
                game,
                id,
                "inspected card",
            )?))
        })
        .collect()
}

impl ExternalPosition {
    /// Copy only the transport's visible facts. No deck order, events, full
    /// resolution frames, or past viewer knowledge survive the projection.
    pub fn from_game(game: &Game, viewer: PlayerId) -> Result<Self, AgentError> {
        seat(viewer.0)?;
        let opening = game.state.opening().is_some();
        let turn = &game.state.turn;
        let seats = std::array::from_fn(|i| {
            let player = PlayerId(i);
            let state = &game.state.players[i];
            let history = turn.history[i];
            let mana = state.mana_pool.mana();
            Seat {
                id: i,
                life: state.life,
                poison: state.counters.get(CounterKind::Poison),
                hand_size: game.state.zones.size(ZoneType::Hand, player),
                library_size: game.state.zones.size(ZoneType::Library, player),
                lands_played: if game.active_player() == player {
                    turn.lands_played
                } else {
                    0
                },
                mana_pool: Color::MANA_TYPES
                    .into_iter()
                    .zip(mana.mana)
                    .flat_map(|(color, count)| std::iter::repeat_n(color.bit(), usize::from(count)))
                    .collect(),
                cards_drawn: history.cards_drawn,
                spells_cast: turn.count(player, HistoryTurn::ThisTurn, TurnCount::SpellsCast),
                life_gained: history.life_gained,
                life_lost: history.life_lost,
            }
        });

        let mut cards = Vec::new();
        for zone in [
            ZoneType::Hand,
            ZoneType::Battlefield,
            ZoneType::Graveyard,
            ZoneType::Exile,
            ZoneType::Stack,
            ZoneType::Command,
        ] {
            for player in [viewer, game.next_player(viewer)] {
                if zone == ZoneType::Hand && player != viewer {
                    continue;
                }
                for &object in game.state.zones.zone_objects(zone, player).iter() {
                    let record = current_object(game, object, "visible card")?;
                    if record.is_face_down() || record.kind() == ObjectKind::Copy {
                        return Err(invalid("face-down card or spell copy cannot be projected"));
                    }
                    let permanent = game
                        .state
                        .permanent_of(object)
                        .and_then(|id| game.state.permanents[id].as_ref().map(|p| (id, p)));
                    let (power, toughness, color_mask, types, names) = if let Some((id, _)) =
                        permanent
                    {
                        let view = game.characteristics(id);
                        let color = view.colors.iter().fold(0, |mask, color| mask | color.bit());
                        let types = view
                            .types
                            .types
                            .iter()
                            .map(|kind| format!("{kind:?}"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        let types = if view.subtypes.is_empty() {
                            types
                        } else {
                            format!("{types} - {}", view.subtypes.join(" "))
                        };
                        (
                            view.is_creature().then_some(view.power),
                            view.is_creature().then_some(view.toughness),
                            color,
                            types,
                            view.keywords
                                .names()
                                .into_iter()
                                .map(str::to_owned)
                                .collect(),
                        )
                    } else {
                        (None, None, 0, String::new(), Vec::new())
                    };
                    let record_counters = permanent
                        .map(|(_, p)| &p.counters)
                        .or_else(|| game.state.object_counters.get(&object));
                    let attached_to = match permanent.and_then(|(_, p)| p.attached_to) {
                        Some(AttachmentTarget::Permanent(host)) => {
                            Some(Ref::card(current_object(game, host, "attachment host")?))
                        }
                        Some(AttachmentTarget::Player(index)) => Some(Ref {
                            kind: RefKind::Player,
                            id: index,
                        }),
                        None => None,
                    };
                    let name = game
                        .state
                        .card_of(object)
                        .and_then(|id| {
                            default_content_pack().definition(game.state.cards[id].definition)
                        })
                        .map_or_else(
                            || record.name.clone(),
                            |definition| definition.printed.name.clone(),
                        );
                    cards.push(Card {
                        id: record.id.0,
                        name: Some(name),
                        owner: record.owner.0,
                        controller: permanent.map_or(player, |(_, p)| p.controller).0,
                        zone,
                        token: record.kind() == ObjectKind::Token,
                        face_down: false,
                        tapped: permanent.is_some_and(|(_, p)| p.tapped),
                        summoning_sick: permanent
                            .is_some_and(|(_, p)| p.without_continuous_control),
                        damage: permanent.map_or(0, |(_, p)| p.damage),
                        counters: record_counters
                            .into_iter()
                            .flat_map(Counters::iter)
                            .map(|(kind, count)| (kind.name().to_owned(), count))
                            .collect(),
                        attached_to,
                        power,
                        toughness,
                        color_mask,
                        types,
                        keywords: names,
                        entered_this_turn: permanent
                            .is_some_and(|(_, p)| p.entered_this_turn(turn.turn_number)),
                        attacked_this_turn: permanent
                            .is_some_and(|_| turn.attack_count(object) != 0),
                        dealt_damage_this_turn: false,
                        dealt_combat_damage_this_turn: permanent
                            .is_some_and(|(_, p)| p.history.dealt_combat()),
                    });
                }
            }
        }

        let visible_objects = cards.iter().map(|card| card.id).collect::<BTreeSet<_>>();
        let stack = game
            .state
            .stack_objects
            .iter()
            .rev()
            .map(|item| {
                let kind = match item {
                    StackObject::Spell(_) => StackKind::Spell,
                    StackObject::ActivatedAbility(_) => StackKind::Ability,
                    StackObject::TriggeredAbility(_) => StackKind::Trigger,
                };
                let source_object = item
                    .source_object()
                    .and_then(|source| game.state.object(source).ok());
                let source = source_object
                    .map(Ref::card)
                    .filter(|source| visible_objects.contains(&source.id));
                let has_catalog_source = source_object.is_some_and(|object| {
                    Some(object.definition_id) == item.source_definition_id()
                });
                let modes = match item {
                    StackObject::Spell(spell) => spell.chosen_modes.clone(),
                    StackObject::TriggeredAbility(trigger) => trigger.chosen_modes.clone(),
                    _ => Vec::new(),
                };
                let occupied_groups = item
                    .target_req_indices()
                    .iter()
                    .max()
                    .map_or(usize::from(!item.targets().is_empty()), |&index| index + 1);
                let target_group_count = game
                    .stack_target_requirements(item, None)
                    .len()
                    .max(occupied_groups);
                let mut ability = match item {
                    StackObject::Spell(_) => None,
                    StackObject::ActivatedAbility(ability) => {
                        let definition = default_content_pack()
                            .definition(ability.source_definition_id)
                            .and_then(|row| row.activated_abilities.get(ability.ability_index));
                        Some(AbilityRef {
                            kind,
                            printed: has_catalog_source
                                && definition.is_some()
                                && !ability.program
                                && ability.acquired.is_none()
                                && ability.inherited_from.is_none(),
                            trigger_mode: None,
                            cost: definition.map(ActivationCost::from_definition),
                            target_group_count,
                        })
                    }
                    StackObject::TriggeredAbility(trigger) => Some(AbilityRef {
                        kind,
                        printed: has_catalog_source
                            && !trigger.program
                            && trigger.inline.is_none()
                            && trigger.inherited_from.is_none()
                            && trigger.acquired.is_none()
                            && trigger.source_face.is_none(),
                        trigger_mode: projected_trigger_mode(
                            crate::flow::resolution::stacked_trigger_rule(trigger),
                        )
                        .map(str::to_owned),
                        cost: None,
                        target_group_count,
                    }),
                };
                let mut target_groups = vec![Vec::new(); target_group_count];
                for (slot, target) in item.targets().iter().enumerate() {
                    let reference = (|| {
                        let reference = match *target {
                            Target::Player(player) => Ref::player(player),
                            Target::StackAbility(id) => Ref {
                                kind: RefKind::Stack,
                                id: id.0,
                            },
                            Target::Permanent(id) => {
                                Ref::card(game.state.object(game.permanent_object(id)?).ok()?)
                            }
                            Target::StackSpell(object)
                            | Target::GraveyardCard(object)
                            | Target::ExiledCard(object) => {
                                Ref::card(game.state.object(object).ok()?)
                            }
                        };
                        (reference.kind != RefKind::Card || visible_objects.contains(&reference.id))
                            .then_some(reference)
                    })();
                    if let Some(reference) = reference {
                        if let Some(group) = target_groups.get_mut(item.target_clause(slot)) {
                            group.push(reference);
                        }
                    } else if let Some(identity) = &mut ability {
                        identity.printed = false;
                    }
                }
                StackItem {
                    id: item.id().0,
                    kind,
                    controller: Some(item.controller().0),
                    source,
                    ability,
                    announced: Announced {
                        target_groups,
                        kicked: item.kicked(),
                        x: u8::try_from(item.x()).ok().filter(|&x| x != 0),
                        modes,
                    },
                }
            })
            .collect();

        let combat = game
            .state
            .combat
            .iter()
            .flat_map(|combat| combat.attack_targets.iter().map(move |row| (combat, row)))
            .map(|(combat, &(id, target))| {
                let permanent = |id, role| -> Result<_, AgentError> {
                    let object = game
                        .permanent_object(id)
                        .ok_or_else(|| invalid(format!("{role} is not a current permanent")))?;
                    Ok(Ref::card(current_object(game, object, role)?))
                };
                let defender = match target.ok_or_else(|| invalid("attacker has no defender"))? {
                    AttackTarget::Permanent(object) => {
                        Ref::card(current_object(game, object, "combat defender")?)
                    }
                    AttackTarget::Player(player) => Ref::player(player),
                };
                Ok(Attack {
                    attacker: permanent(id, "attacker")?,
                    defender,
                    blocked: combat.is_blocked(id),
                    blockers: combat
                        .attacker_to_blockers
                        .get(&id)
                        .into_iter()
                        .flatten()
                        .map(|&id| permanent(id, "blocker"))
                        .collect::<Result<_, AgentError>>()?,
                })
            })
            .collect::<Result<_, AgentError>>()?;

        let phase = if opening {
            None
        } else {
            let step = game.visible_step();
            let (_, name) = FORGE_STEPS
                .iter()
                .find(|(candidate, _)| *candidate == step)
                .ok_or_else(|| invalid(format!("no Forge phase for {step:?}")))?;
            Some((*name).to_owned())
        };
        Ok(Self {
            viewer: viewer.0,
            turn: turn.turn_number,
            phase,
            active_player: Some(game.active_player().0),
            priority_player: (!opening).then_some(game.state.priority.holder.0),
            seats,
            cards,
            stack,
            resolving: None,
            combat,
            pending_triggers: Vec::new(),
        })
    }
}
