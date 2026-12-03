//! Scalar policy view at the published chooser's decision. Row and action
//! coordinates are gathers only. Every learned word describes public content.
mod combat;
mod delayed;
mod execution;
mod instructions;
mod offers;
mod replacements;
mod rows;
#[cfg(test)]
pub(crate) mod tests;

use rows::{
    Ability, ArrowRole, Card, EventWord, OfferRole, Operand, Permanent, Player, Prompt, PromptKind,
    Row, RowData,
};

use self::instructions::Instructions;
use crate::{
    agent::{
        action::AgentError,
        observation::{visit_visible_cards, CastPermissionData},
        play_grant::PlayGrantTerms,
    },
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, rules_tokens, TokenKind},
    },
    flow::{
        cast_permission::PlayGrant, decision::Decision, game::PendingChoice,
        resolution::stacked_trigger_rule,
    },
    state::{
        ability::Effect,
        card::{CardDefId, SpellProfile},
        effect::{Affected, Modification},
        game_object::{ObjectId, PlayerId, Target},
        mana::ManaCost,
        payment::{How, PaymentReceipt, Toward},
        stack_object::StackObject,
        zone::ZoneType,
    },
    Game,
};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

type Word = (u16, i32);
type Program = Vec<Word>;

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone)]
struct Arrow {
    role: Word,
    source: usize,
    target: usize,
    span: Option<(usize, usize)>,
    operand: usize,
    amount: Option<i32>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[derive(Clone)]
struct Offer {
    action: usize,
    operands: Vec<Operand>,
    focus: Vec<usize>,
}

#[cfg_attr(feature = "python", pyclass(frozen, get_all, name = "_Scene"))]
pub struct Scene {
    rows: Vec<Row>,
    prompt_kind: Word,
    about: Option<usize>,
    arrows: Vec<Arrow>,
    offers: Vec<Offer>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Scene {
    #[staticmethod]
    fn words() -> Vec<Word> {
        rows::words()
    }

    #[staticmethod]
    fn columns() -> Vec<(Word, Vec<rows::Column>)> {
        rows::columns()
    }
}

fn program(value: &impl Serialize) -> Result<Program, AgentError> {
    rules_tokens(value, default_content_pack()).map_err(|error| AgentError(error.to_string()))
}

/// Insets use the field that introduces their text in the printed catalog.
fn inset_word(profile: SpellProfile) -> Option<Word> {
    let field = match profile {
        SpellProfile::Adventure => "adventure",
        SpellProfile::Omen => "omen",
        SpellProfile::Front | SpellProfile::BackFace => return None,
    };
    Some((TokenKind::Field as u16, name_value(field)))
}

struct Projection<'a> {
    game: &'a Game,
    viewer: PlayerId,
    targets: HashMap<Target, usize>,
    cards: HashMap<ObjectId, usize>,
    scene: Scene,
    prompt_program: Program,
    prompt_operand: usize,
    prompt_arrows: Vec<(ArrowRole, usize)>,
}

impl Projection<'_> {
    fn row(&mut self, data: RowData, definition: Option<CardDefId>, program: Program) -> usize {
        let index = self.scene.rows.len();
        self.scene.rows.push(Row {
            data,
            programs: if program.is_empty() {
                Vec::new()
            } else {
                vec![program]
            },
            definition: definition.and_then(CardDefId::catalog_id).map(|d| d.0),
        });
        index
    }

    /// The program belongs to the current face. A prepared inset and its
    /// stack copy can both retain their source creature's catalog identity.
    fn spell_row(
        &mut self,
        data: rows::Spell,
        definition: CardDefId,
        profile: SpellProfile,
        effects: &[Effect],
    ) -> Result<usize, AgentError> {
        let row = self.row(RowData::Spell(data), Some(definition), program(&effects)?);
        if let Some(word) = inset_word(profile) {
            self.scene.rows[row].programs.push(vec![word]);
        }
        Ok(row)
    }

    fn permission_program(
        &self,
        grant: &PlayGrant,
        caster: PlayerId,
        cost: Option<ManaCost>,
    ) -> Result<Program, AgentError> {
        let terms = CastPermissionData::from_grant(self.game, grant, caster, cost);
        program(&PlayGrantTerms::of(
            &terms,
            self.game.state.players[self.viewer.0].id.0 as i32,
        ))
    }

    fn exile_permissions(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        for grant in &game.state.cast_permissions.grants {
            if grant.prepared || game.state.zones.zone_of(grant.object) != Some(ZoneType::Exile) {
                continue;
            }
            let (Some(&card), Some(caster)) =
                (self.cards.get(&grant.object), game.grant_player(grant))
            else {
                continue;
            };
            let span = self.instruction_span(
                card,
                self.permission_program(grant, caster, game.grant_card_cast_cost(grant))?,
            );
            let grantee = self.target(Target::Player(caster));
            self.instruction_arrow(card, span, ArrowRole::MayCast, grantee, 0);
            if let Some(&source) = grant.source.and_then(|id| self.cards.get(&id)) {
                self.instruction_arrow(card, span, ArrowRole::GrantedBy, source, 0);
            }
        }
        Ok(())
    }

    fn board(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        let seats = [self.viewer, game.next_player(self.viewer)];
        let decision = game.state.suspended_decision.as_ref().map(|s| &s.decision);
        let payer = match decision {
            Some(Decision::ManaSpend { player, .. }) => Some(*player),
            Some(Decision::Payment(payment)) => Some(payment.player),
            None => match game.pending_choice.as_ref() {
                Some(
                    PendingChoice::Pay { player, .. } | PendingChoice::KickerChoice { player, .. },
                ) => Some(*player),
                _ => None,
            },
            _ => None,
        };
        let opening = game.state.opening();
        for seat in seats {
            let player = &game.state.players[seat.0];
            let row = self.row(
                RowData::Player(Player {
                    life: player.life,
                    is_viewer: (seat == self.viewer).into(),
                    active: (seat == game.active_player()).into(),
                    payer: (payer == Some(seat)).into(),
                    library_count: game.state.zones.size(ZoneType::Library, seat) as i32,
                    mulligans: opening.map_or(0, |o| o.mulligans[seat.0].into()),
                    kept_opening_hand: opening.is_some_and(|o| o.kept[seat.0]).into(),
                }),
                None,
                program(player.mana_pool.mana())?,
            );
            // A remembered printing at a depth identifies no particular object.
            for (position, definition) in game.library_facts(seat, self.viewer) {
                if let Some(card) = definition.catalog_id() {
                    self.scene.rows[row].programs.push(vec![
                        rows::PlayerFact::KnownLibrary.word(),
                        (TokenKind::Integer as u16, position as i32 + 1),
                        (TokenKind::DefinitionRef as u16, card.0 as i32),
                    ]);
                }
            }
            self.targets.insert(Target::Player(seat), row);
        }
        let combat = game.state.combat.as_ref();
        let blockers: HashSet<_> = combat
            .into_iter()
            .flat_map(|c| c.attacker_to_blockers.values().flatten().copied())
            .collect();
        let blocked: HashSet<_> = combat
            .into_iter()
            .flat_map(|c| c.blocked.iter().copied())
            .collect();
        let permanents = seats
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        for (id, view) in game.characteristics_many(permanents) {
            let perm = game.state.permanents[id].as_ref().unwrap();
            let row = self.row(
                RowData::Permanent(Permanent {
                    power: view.power,
                    toughness: view.toughness,
                    damage: perm.damage,
                    tapped: perm.tapped.into(),
                    attacking: perm.attacking.into(),
                    blocking: blockers.contains(&id).into(),
                    blocked: blocked.contains(&id).into(),
                    viewer_owns: (game.state[perm.object].owner == self.viewer).into(),
                    viewer_controls: (perm.controller == self.viewer).into(),
                }),
                game.observed_permanent_definition(self.viewer, perm),
                vec![],
            );
            for counter in perm.counters.iter() {
                self.scene.rows[row].programs.push(program(&counter)?);
            }
            self.targets.insert(Target::Permanent(id), row);
            self.cards.insert(perm.object, row);
        }
        for effect in game.state.effects.iter() {
            let Affected::Object(object) = effect.affected else {
                continue;
            };
            if !matches!(
                effect.modification,
                Modification::CantBeBlocked | Modification::BecomeCreature | Modification::Saddled
            ) {
                continue;
            }
            if let Some(&creature) = self.cards.get(&object) {
                let row = self.row(
                    RowData::Effect(rows::Controlled {
                        viewer_controls: (effect.controller == self.viewer).into(),
                    }),
                    effect.source,
                    program(&(&effect.modification, effect.duration))?,
                );
                self.arrow(row, creature, ArrowRole::Affects);
                if let Some(source) = effect.source_object {
                    self.object_arrow(row, source, ArrowRole::Source);
                }
            }
        }
        self.combat_relations();
        // Concealed cards have public multiplicity but no object or printing join.
        let mut concealed = seats.map(|seat| {
            [ZoneType::Hand, ZoneType::Exile].map(|zone| game.state.zones.size(zone, seat))
        });
        let mut preparations = Vec::new();
        let opponent_hand = game.exposed_opponent_hand(self.viewer);
        visit_visible_cards(game, self.viewer, &opponent_hand, |object, zone| {
            if matches!(zone, ZoneType::Battlefield | ZoneType::Stack) {
                return;
            }
            let record = &game.state[object];
            let other = usize::from(record.owner != self.viewer);
            match zone {
                ZoneType::Hand => concealed[other][0] -= 1,
                ZoneType::Exile => concealed[other][1] -= 1,
                _ => {}
            }
            let row = self.zone_card(zone, record.owner, Some(record.definition_id));
            self.cards.insert(object, row);
            if let Some(source) = game.preparation_source(object) {
                preparations.push((row, object, source));
            }
        });
        for (row, object, source) in preparations {
            self.scene.rows[row]
                .programs
                .push(program(&game.state[object].spell_effects)?);
            self.object_arrow(row, source, ArrowRole::PreparedBy);
        }
        for (seat, counts) in seats.into_iter().zip(concealed) {
            for (zone, count) in [ZoneType::Hand, ZoneType::Exile].into_iter().zip(counts) {
                for _ in 0..count {
                    self.zone_card(zone, seat, None);
                }
            }
        }
        // Allocate all occurrences first: a target may itself be a stack row.
        for (depth, item) in game.state.stack_objects.iter().rev().enumerate() {
            let pending = Ability {
                viewer_controls: (item.controller() == self.viewer).into(),
                stack_depth: (depth + 1) as i32,
                x: 0,
            };
            let row = match item {
                StackObject::Spell(s) => {
                    let card = &game.state[s.object];
                    let row = self.spell_row(
                        rows::Spell {
                            viewer_controls: pending.viewer_controls,
                            stack_depth: pending.stack_depth,
                            is_copy: (!card.is_card()).into(),
                            from_prepared: s.from_prepared.into(),
                            kicked: s.kicked.into(),
                            x: s.x.into(),
                        },
                        card.definition_id,
                        s.profile,
                        &card.spell_effects_for_modes(&s.chosen_modes),
                    )?;
                    self.cards.insert(s.object, row);
                    row
                }
                StackObject::TriggeredAbility(t) => self.row(
                    RowData::Ability(pending),
                    Some(t.source_definition_id),
                    program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
                ),
                StackObject::ActivatedAbility(a) => self.row(
                    RowData::Ability(Ability { x: a.x, ..pending }),
                    Some(a.source_definition_id),
                    program(&a.effects)?,
                ),
            };
            self.targets.insert(item.as_target(), row);
        }
        for item in game.state.stack_objects.iter() {
            let source = self.targets[&item.as_target()];
            match item {
                StackObject::Spell(s) => {
                    let text = Instructions::spell(&game.state[s.object], &s.chosen_modes);
                    self.bind(source, &text, &s.targets, &s.target_req_indices)?;
                }
                StackObject::TriggeredAbility(t) => {
                    self.object_arrow(source, t.source_object(), ArrowRole::Source);
                    let rule = stacked_trigger_rule(t);
                    let text = Instructions::new(rule.effects, &t.chosen_modes);
                    self.bind(source, &text, &t.targets, &t.target_req_indices)?;
                }
                StackObject::ActivatedAbility(a) => {
                    self.object_arrow(source, a.source_object, ArrowRole::Source);
                    self.tapped_for_power(source, &a.paid);
                    self.bind(
                        source,
                        &Instructions::whole(&a.effects),
                        &a.targets,
                        &a.target_req_indices,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn tapped_for_power(&mut self, ability: usize, receipt: &PaymentReceipt) {
        for paid in receipt.contributions() {
            if paid.how == How::Tapped && matches!(paid.toward, Toward::Crew | Toward::Saddle) {
                self.object_arrow(ability, paid.object, ArrowRole::TappedForPower);
            }
        }
    }

    fn zone_card(
        &mut self,
        zone: ZoneType,
        owner: PlayerId,
        definition: Option<CardDefId>,
    ) -> usize {
        self.row(
            RowData::Card(Card {
                zone: zone as i32 + 1,
                viewer_owns: (owner == self.viewer).into(),
            }),
            definition,
            vec![],
        )
    }

    fn card(&self, object: ObjectId) -> Result<usize, AgentError> {
        self.cards
            .get(&object)
            .copied()
            .ok_or_else(|| AgentError("Scene offer names a card outside the viewer's board".into()))
    }

    fn target(&mut self, target: Target) -> usize {
        if let Some(&row) = self.targets.get(&target) {
            return row;
        }
        if let Target::GraveyardCard(object) = target {
            if let Some(&row) = self.cards.get(&object) {
                return row;
            }
        }
        // Only departed targets are materialized while binding an instruction.
        let reference = self.game.target_reference(target, self.viewer);
        let row = self.reference_row(reference.definition);
        self.targets.insert(target, row);
        row
    }

    fn reference_row(&mut self, definition: Option<u32>) -> usize {
        self.row(
            RowData::Card(Card {
                zone: 0,
                viewer_owns: 0,
            }),
            definition.map(CardDefId),
            vec![],
        )
    }

    fn arrow(&mut self, source: usize, target: usize, role: ArrowRole) -> &mut Arrow {
        self.scene.arrows.push(Arrow {
            role: role.word(),
            source,
            target,
            span: None,
            operand: 0,
            amount: None,
        });
        self.scene.arrows.last_mut().unwrap()
    }

    fn instruction_arrow(
        &mut self,
        row: usize,
        span: (usize, usize),
        role: ArrowRole,
        target: usize,
        operand: usize,
    ) {
        self.scene.arrows.push(Arrow {
            source: row,
            target,
            role: role.word(),
            span: Some(span),
            operand,
            amount: None,
        });
    }

    fn object_arrow(&mut self, source: usize, object: ObjectId, role: ArrowRole) {
        if let Some(&target) = self.cards.get(&object) {
            self.arrow(source, target, role);
        }
    }

    fn bind(
        &mut self,
        source: usize,
        text: &Instructions<'_>,
        targets: &[Target],
        requirements: &[usize],
    ) -> Result<(), AgentError> {
        for (slot, target) in targets.iter().enumerate() {
            let requirement = requirements.get(slot).copied().unwrap_or(0);
            let (span, operand) =
                text.binding(requirement, &self.scene.rows[source].programs[0])?;
            let target = self.target(*target);
            self.instruction_arrow(
                source,
                (span.start, span.end),
                ArrowRole::Target,
                target,
                operand,
            );
        }
        Ok(())
    }
}

pub(crate) fn project(game: &Game) -> Result<Scene, AgentError> {
    let space = game
        .action_space()
        .ok_or_else(|| AgentError("Scene requires a decision".into()))?;
    let viewer = space
        .player
        .ok_or_else(|| AgentError("Scene requires a chooser".into()))?;
    let mut view = Projection {
        game,
        viewer,
        targets: HashMap::new(),
        cards: HashMap::new(),
        prompt_program: vec![],
        prompt_operand: 0,
        prompt_arrows: Vec::new(),
        scene: Scene {
            rows: vec![],
            about: None,
            prompt_kind: PromptKind::Priority.word(),
            arrows: vec![],
            offers: vec![],
        },
    };
    view.board()?;
    view.exile_permissions()?;
    view.delayed_triggers()?;
    view.decision(space.kind, &space.actions)?;
    let turn = &game.state.turn;
    let playing = game.state.opening().is_none();
    let prompt = Prompt {
        turn: turn.turn_number as i32,
        phase: if playing {
            turn.current_phase_kind() as i32 + 1
        } else {
            0
        },
        step: if playing {
            game.visible_step() as i32 + 1
        } else {
            0
        },
        step_after_passes: if view.scene.prompt_kind == PromptKind::Priority.word()
            && view.scene.about.is_none()
        {
            game.step_after_passes() as i32 + 1
        } else {
            0
        },
        operand: view.prompt_operand as i32,
    };
    let program = std::mem::take(&mut view.prompt_program);
    let source = view.row(RowData::Prompt(prompt), None, program);
    for (role, target) in std::mem::take(&mut view.prompt_arrows) {
        view.arrow(source, target, role);
    }
    Ok(view.scene)
}
