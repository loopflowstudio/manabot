//! The acting seat's Scene at a live decision. Programs contain rules words
//! and quantities. Only the offer list carries native action coordinates.
use crate::{
    agent::action::{Action, AgentError},
    cards::{content_pack::default_content_pack, tokens::rules_tokens},
    flow::decision::Decision,
    state::mana::{Color, ManaCost},
    Game,
};
use pyo3::prelude::*;
use serde::Serialize;

type Program = Vec<(u16, i32)>;

#[pyclass(frozen, get_all)]
pub(crate) struct Scene {
    // In viewer order. Columns are life, is viewer, is payer, is active.
    players: Vec<[i32; 4]>,
    pools: Vec<Program>,
    cost: Program,
    // The unit and the remaining cost, paired in published native order.
    spends: Vec<(Program, Program)>,
}

fn program(value: &impl Serialize) -> Result<Program, AgentError> {
    rules_tokens(value, default_content_pack()).map_err(|error| AgentError(error.to_string()))
}

fn pips(cost: &ManaCost) -> Result<Program, AgentError> {
    #[derive(Serialize)]
    #[serde(rename = "ManaCost")]
    struct Pips<'a> {
        cost: &'a [u8; 7],
        mana_value: u8,
        #[serde(skip_serializing_if = "<[_]>::is_empty")]
        hybrid: &'a [[Color; 2]],
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        x: u8,
    }
    program(&Pips {
        cost: &cost.cost,
        mana_value: cost.mana_value,
        hybrid: &cost.hybrid,
        x: cost.x,
    })
}

pub(crate) fn project(game: &Game) -> Result<Scene, AgentError> {
    let space = game
        .action_space()
        .ok_or_else(|| AgentError("Scene requires a decision".into()))?;
    let Some(Decision::ManaSpend { player, cost, .. }) =
        game.state.suspended_decision.as_ref().map(|s| &s.decision)
    else {
        return Err(AgentError(
            "Scene supports pooled mana spending decisions".into(),
        ));
    };
    let viewer = game.decision_controller(*player);
    if space.player != Some(viewer) {
        return Err(AgentError(
            "Scene payment is not the published decision".into(),
        ));
    }
    let choices = game.mana_spend_choices(*player, cost);
    let mut spends = Vec::with_capacity(space.actions.len());
    for action in &space.actions {
        let Action::ChooseMode {
            player: payer,
            mode,
        } = action
        else {
            return Err(AgentError("unexpected offer in Scene payment".into()));
        };
        let choice = choices
            .get(*mode)
            .filter(|_| payer == player)
            .ok_or_else(|| AgentError("unbound Scene payment offer".into()))?;
        spends.push((program(&choice.unit)?, pips(&choice.remaining)?));
    }
    let mut players = Vec::with_capacity(2);
    let mut pools = Vec::with_capacity(2);
    for seat in [viewer, game.next_player(viewer)] {
        let state = &game.state.players[seat.0];
        players.push([
            state.life,
            (seat == viewer).into(),
            (seat == *player).into(),
            (seat == game.active_player()).into(),
        ]);
        // Origins are engine identities. Only the color and class of pooled
        // mana are public operands of a spend.
        pools.push(program(state.mana_pool.mana())?);
    }
    Ok(Scene {
        players,
        pools,
        cost: pips(cost)?,
        spends,
    })
}
