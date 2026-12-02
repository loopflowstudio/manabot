//! Scalar policy view at the published chooser's decision. Row and action
//! coordinates are gathers only. Every learned word describes public content.
mod instructions;
mod offers;

use self::instructions::Instructions;
use crate::{
    agent::action::AgentError,
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, rules_tokens, TokenKind},
    },
    flow::resolution::stacked_trigger_rule,
    state::{
        card::CardDefId,
        game_object::{ObjectId, PlayerId, Target},
        stack_object::StackObject,
        zone::ZoneType,
    },
    Game,
};
use pyo3::prelude::*;
use serde::Serialize;
use std::collections::HashMap;

type Word = (u16, i32);
type Program = Vec<Word>;

// These private words share the rules encoder, but only Scene admits them.
macro_rules! roles {
    ($($name:ident),+ $(,)?) => {
        #[derive(Clone, Copy)]
        enum Role { $($name),+ }
        impl Role {
            fn word(self) -> Word {
                let label = match self { $(Self::$name => concat!("Scene::", stringify!($name))),+ };
                (TokenKind::Variant as u16, name_value(label))
            }
            const ALL: &'static [Self] = &[$(Self::$name),+];
        }
    };
}
roles!(
    Player, Permanent, Spell, Ability, Card, Graveyard, Priority, Cast, Land, Pass, Activate, Tap,
    Modes, Bullet, Finish, Target, Spend, Unit, Remaining, Partition, ChoosePile, FaceUp, FaceDown
);

impl Role {
    fn text(self, program: Program) -> Operand {
        Operand {
            role: self.word(),
            program,
        }
    }

    fn bare(self) -> Operand {
        self.text(Vec::new())
    }
}

#[pyclass(frozen, get_all)]
#[derive(Clone)]
struct Operand {
    role: Word,
    program: Program,
}

#[pyclass(frozen, get_all)]
#[derive(Clone)]
struct Row {
    text: Operand,
    definition: Option<u32>,
    // life, power, toughness, damage, tapped, viewer owns, viewer controls, active, payer, stack depth
    values: [i32; 10],
}

#[pyclass(frozen, get_all)]
#[derive(Clone)]
struct TargetArrow {
    source: usize,
    target: usize,
    instruction: Program,
    operand: usize,
}

#[pyclass(frozen, get_all)]
#[derive(Clone)]
struct Offer {
    action: usize,
    operands: Vec<Operand>,
    focus: Vec<usize>,
}

#[pyclass(frozen, get_all, name = "_Scene")]
pub(crate) struct Scene {
    rows: Vec<Row>,
    prompt: Operand,
    prompt_operand: usize,
    about: Option<usize>,
    arrows: Vec<TargetArrow>,
    offers: Vec<Offer>,
}

#[pymethods]
impl Scene {
    #[staticmethod]
    fn role_words() -> Vec<Word> {
        Role::ALL.iter().map(|role| role.word()).collect()
    }
}

fn program(value: &impl Serialize) -> Result<Program, AgentError> {
    rules_tokens(value, default_content_pack()).map_err(|error| AgentError(error.to_string()))
}

struct Projection<'a> {
    game: &'a Game,
    viewer: PlayerId,
    targets: HashMap<Target, usize>,
    cards: HashMap<ObjectId, usize>,
    scene: Scene,
}

impl Projection<'_> {
    fn row(&mut self, text: Operand, definition: Option<CardDefId>, values: [i32; 10]) -> usize {
        let index = self.scene.rows.len();
        self.scene.rows.push(Row {
            text,
            definition: definition.and_then(CardDefId::catalog_id).map(|d| d.0),
            values,
        });
        index
    }

    fn board(&mut self) -> Result<(), AgentError> {
        let game = self.game;
        let seats = [self.viewer, game.next_player(self.viewer)];
        for seat in seats {
            let player = &game.state.players[seat.0];
            let row = self.row(
                Role::Player.text(program(player.mana_pool.mana())?),
                None,
                [
                    player.life,
                    0,
                    0,
                    0,
                    0,
                    0,
                    (seat == self.viewer).into(),
                    (seat == game.active_player()).into(),
                    0,
                    0,
                ],
            );
            self.targets.insert(Target::Player(seat), row);
        }
        let permanents = seats
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        for (id, view) in game.characteristics_many(permanents) {
            let perm = game.state.permanents[id].as_ref().unwrap();
            let row = self.row(
                Role::Permanent.bare(),
                game.observed_permanent_definition(self.viewer, perm),
                [
                    0,
                    view.power,
                    view.toughness,
                    perm.damage,
                    perm.tapped.into(),
                    (game.state[perm.object].owner == self.viewer).into(),
                    (perm.controller == self.viewer).into(),
                    0,
                    0,
                    0,
                ],
            );
            self.targets.insert(Target::Permanent(id), row);
            self.cards.insert(perm.object, row);
        }
        for seat in seats {
            for card in game.state.zone_cards(ZoneType::Graveyard, seat) {
                let id = game.state.object_of(card);
                let mut values = [0; 10];
                values[5] = (seat == self.viewer).into();
                let row = self.row(
                    Role::Graveyard.bare(),
                    Some(game.state[id].definition_id),
                    values,
                );
                self.cards.insert(id, row);
            }
        }
        // Allocate all occurrences first: a target may itself be a stack row.
        for (depth, item) in game.state.stack_objects.iter().rev().enumerate() {
            let (role, body) = match item {
                StackObject::Spell(s) => (
                    Role::Spell,
                    program(&game.state[s.object].spell_effects_for_modes(&s.chosen_modes))?,
                ),
                StackObject::TriggeredAbility(t) => (
                    Role::Ability,
                    program(&stacked_trigger_rule(t).shown(Some(&t.chosen_modes)))?,
                ),
                StackObject::ActivatedAbility(a) => (Role::Ability, program(&a.effects)?),
            };
            let row = self.pending(
                role,
                body,
                Some(item.source_definition_id()),
                item.controller(),
            );
            self.scene.rows[row].values[9] = (depth + 1) as i32;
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
                    let rule = stacked_trigger_rule(t);
                    let text = Instructions::new(rule.effects, &t.chosen_modes);
                    self.bind(source, &text, &t.targets, &t.target_req_indices)?;
                }
                StackObject::ActivatedAbility(a) => self.bind(
                    source,
                    &Instructions::whole(&a.effects),
                    &a.targets,
                    &a.target_req_indices,
                )?,
            }
        }
        Ok(())
    }

    fn pending(
        &mut self,
        role: Role,
        body: Program,
        def: Option<CardDefId>,
        controller: PlayerId,
    ) -> usize {
        let mut values = [0; 10];
        values[6] = (controller == self.viewer).into();
        self.row(role.text(body), def, values)
    }

    fn card(&mut self, object: ObjectId) -> usize {
        if let Some(&row) = self.cards.get(&object) {
            return row;
        }
        let visible = self.game.visible_reference(object, self.viewer);
        let row = self.row(
            Role::Card.bare(),
            visible.definition.map(CardDefId),
            [0; 10],
        );
        self.cards.insert(object, row);
        row
    }

    fn target(&mut self, target: Target) -> usize {
        if let Some(&row) = self.targets.get(&target) {
            return row;
        }
        // A graveyard card or a departed target's public last-known face.
        let row = match target {
            Target::GraveyardCard(id) => self.card(id),
            _ => {
                let reference = self.game.target_reference(target, self.viewer);
                self.row(
                    Role::Card.bare(),
                    reference.definition.map(CardDefId),
                    [0; 10],
                )
            }
        };
        self.targets.insert(target, row);
        row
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
            let (instruction, operand) = text.binding(requirement)?;
            let target = self.target(*target);
            self.scene.arrows.push(TargetArrow {
                source,
                target,
                instruction,
                operand,
            });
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
        scene: Scene {
            rows: vec![],
            about: None,
            prompt: Role::Priority.bare(),
            prompt_operand: 0,
            arrows: vec![],
            offers: vec![],
        },
    };
    view.board()?;
    view.decision(space.kind, &space.actions)?;
    Ok(view.scene)
}
