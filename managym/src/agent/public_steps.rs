//! Opt-in common-knowledge history. Rules commit facts in native seat order.
//! Pass runs are derived from a slice, so appending a pass never alters a cursor.

use std::sync::Arc;

use super::observation::Observation;
use crate::{
    flow::{event::GameEvent, game::Game, turn::StepKind},
    state::game_object::{PlayerId, PublicId},
};

const CHUNK_SIZE: usize = 32;

#[derive(Clone, Debug)]
struct Journal<T> {
    tail: Option<Arc<Chunk<T>>>,
    len: u32,
}

impl<T> Default for Journal<T> {
    fn default() -> Self {
        Self { tail: None, len: 0 }
    }
}

#[derive(Clone, Debug)]
struct Chunk<T> {
    earlier: Option<Arc<Chunk<T>>>,
    rows: Vec<T>,
}

impl<T: Clone> Journal<T> {
    fn push(&mut self, row: T) -> u32 {
        if self
            .tail
            .as_ref()
            .is_none_or(|tail| tail.rows.len() == CHUNK_SIZE)
        {
            self.tail = Some(Arc::new(Chunk {
                earlier: self.tail.take(),
                rows: Vec::new(),
            }));
        }
        Arc::make_mut(self.tail.as_mut().expect("append chunk"))
            .rows
            .push(row);
        let id = self.len;
        self.len = id.checked_add(1).expect("public journal exhausted");
        id
    }

    fn last(&self) -> Option<&T> {
        self.tail.as_ref()?.rows.last()
    }

    fn since(&self, start: u32) -> impl Iterator<Item = &T> {
        let mut slices = Vec::new();
        let mut next = self.tail.as_deref();
        let mut end = self.len;
        while let Some(chunk) = next {
            if end <= start {
                break;
            }
            let begin = end - chunk.rows.len() as u32;
            slices.push(&chunk.rows[start.saturating_sub(begin) as usize..]);
            end = begin;
            next = chunk.earlier.as_deref();
        }
        slices.into_iter().rev().flatten()
    }
}

/// One public board with only its live rows. Lands played is a turn total
/// outside the existing policy layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PublicBoard {
    pub(crate) observation: Observation,
    pub(crate) lands_played: u32,
}

impl PublicBoard {
    fn capture(game: &Game) -> Self {
        Self {
            observation: Observation::public(game),
            lands_played: game.state.turn.lands_played,
        }
    }

    fn same_pass_position(&self, other: &Self) -> bool {
        let a = &self.observation;
        let b = &other.observation;
        // Phase and step travel on the pass descriptors. Everything here is
        // public at priority, including the untapped sources and land plays.
        a.turn.turn_number == b.turn.turn_number
            && a.turn.active_player_id == b.turn.active_player_id
            && a.turn.creature_died_this_turn == b.turn.creature_died_this_turn
            && self.lands_played == other.lands_played
            && a.agent == b.agent
            && a.opponent == b.opponent
            && a.agent_cards == b.agent_cards
            && a.opponent_cards == b.opponent_cards
            && a.agent_permanents == b.agent_permanents
            && a.opponent_permanents == b.opponent_permanents
            && a.stack_objects == b.stack_objects
            && a.shared_effects == b.shared_effects
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PublicPass {
    pub(crate) actor: PlayerId,
    pub(crate) step: StepKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum PublicFactKind {
    Passed(PublicPass),
    SpellCast {
        actor: PlayerId,
        spell: PublicId,
        mana: u32,
    },
    Searched {
        actor: PlayerId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PublicFact {
    pub(crate) id: u32,
    pub(crate) board_before: u32,
    pub(crate) board_after: u32,
    pub(crate) kind: PublicFactKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PublicGroup {
    CastOrActivate {
        fact: u32,
        board: u32,
    },
    ResolveChoice {
        fact: u32,
        board: u32,
    },
    PassRun {
        first_fact: u32,
        board: u32,
        passers: u8,
        passes: Vec<PublicPass>,
    },
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PublicSteps {
    facts: Journal<PublicFact>,
    boards: Journal<Arc<PublicBoard>>,
    pub(crate) last_decision_cursor: [u32; 2],
}

impl PublicSteps {
    pub(crate) fn cursor(&self) -> u32 {
        self.facts.len
    }

    pub(crate) fn facts_since(&self, since: u32) -> impl Iterator<Item = &PublicFact> {
        self.facts.since(since)
    }

    pub(crate) fn boards_since(&self, since: u32) -> impl Iterator<Item = &PublicBoard> {
        self.boards.since(since).map(Arc::as_ref)
    }

    fn append(&mut self, kind: PublicFactKind, board: PublicBoard) {
        let previous = self.boards.len - 1;
        let pass = matches!(kind, PublicFactKind::Passed(_));
        let same = self.boards.last().is_some_and(|last| {
            if pass {
                last.same_pass_position(&board)
            } else {
                last.as_ref() == &board
            }
        });
        let after = if same {
            previous
        } else {
            self.boards.push(Arc::new(board))
        };
        self.facts.push(PublicFact {
            id: self.cursor(),
            board_before: if pass { after } else { previous },
            board_after: after,
            kind,
        });
    }

    pub(crate) fn groups_since(&self, since: u32) -> Vec<PublicGroup> {
        let mut groups = Vec::new();
        for fact in self.facts_since(since) {
            let board = fact.board_after;
            let group = match fact.kind {
                PublicFactKind::Passed(pass) => {
                    let mask = 1 << pass.actor.0;
                    if let Some(PublicGroup::PassRun {
                        board: prior,
                        passers,
                        passes,
                        ..
                    }) = groups.last_mut()
                    {
                        if *prior == board {
                            *passers |= mask;
                            passes.push(pass);
                            continue;
                        }
                    }
                    PublicGroup::PassRun {
                        first_fact: fact.id,
                        board,
                        passers: mask,
                        passes: vec![pass],
                    }
                }
                PublicFactKind::SpellCast { .. } => PublicGroup::CastOrActivate {
                    fact: fact.id,
                    board,
                },
                PublicFactKind::Searched { .. } => PublicGroup::ResolveChoice {
                    fact: fact.id,
                    board,
                },
            };
            groups.push(group);
        }
        groups
    }
}

impl Game {
    pub(crate) fn enable_public_steps(&mut self) {
        if self.public_steps.is_none() {
            let mut steps = PublicSteps::default();
            steps.boards.push(Arc::new(PublicBoard::capture(self)));
            self.public_steps = Some(Box::new(steps));
        }
    }

    pub(crate) fn fork_with_public_steps(&self) -> Self {
        let mut fork = self.clone();
        fork.public_steps = self.public_steps.clone();
        fork
    }

    fn record_public_fact(&mut self, kind: PublicFactKind, board: PublicBoard) {
        self.public_steps
            .as_mut()
            .expect("capture enabled")
            .append(kind, board);
    }

    pub(crate) fn record_public_pass(&mut self, actor: PlayerId) {
        let board = PublicBoard::capture(self);
        let step = board.observation.turn.step;
        self.record_public_fact(PublicFactKind::Passed(PublicPass { actor, step }), board);
    }

    pub(crate) fn record_public_event(&mut self, event: &GameEvent) {
        let kind = match event {
            GameEvent::SpellCast {
                caster,
                object_id,
                spend_before,
                spend_after,
                ..
            } => {
                let Some(spell) = self.spell_on_stack(*object_id) else {
                    return;
                };
                PublicFactKind::SpellCast {
                    actor: *caster,
                    spell: spell.id,
                    mana: spend_after - spend_before,
                }
            }
            GameEvent::LibrarySearched { player } => PublicFactKind::Searched { actor: *player },
            _ => return,
        };
        self.record_public_fact(kind, PublicBoard::capture(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::Target,
            player::{DecklistMode, GameSetup, PlayerConfig},
            zone::ZoneType,
        },
    };

    fn ready_game(skip_trivial: bool, decklists: DecklistMode) -> Game {
        let deck: std::collections::BTreeMap<String, usize> = [
            ("Mountain".into(), 16),
            ("Lightning Bolt".into(), 4),
            ("Gray Ogre".into(), 4),
            ("Shared Roots".into(), 4),
        ]
        .into();
        let mut setup: GameSetup = vec![
            PlayerConfig::new("first", deck.clone()),
            PlayerConfig::new("second", deck),
        ]
        .into();
        setup.decklists = decklists;
        let mut game = Game::new(setup, 7, false);
        game.keep_opening_hands();
        for player in [PlayerId(0), PlayerId(1)] {
            game.scenario_clear_hand(player);
            game.scenario_force_battlefield(player, "Mountain", true)
                .unwrap();
        }
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.skip_trivial = skip_trivial;
        game.restart_priority_round();
        game.publish_action_space(game.priority_action_space(game.active_player()));
        game
    }

    fn choose(game: &mut Game, chooser: impl Fn(&Action) -> bool) {
        let action = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(chooser)
            .unwrap();
        game.step(action).unwrap();
    }

    fn pass(game: &mut Game) {
        choose(game, |action| matches!(action, Action::PassPriority { .. }));
    }

    fn stream(game: &Game) -> (&PublicSteps, Vec<PublicGroup>) {
        let log = game.public_steps.as_deref().unwrap();
        (log, log.groups_since(0))
    }

    #[test]
    fn public_steps_passes_ignore_hidden_legality_and_dispatch() {
        let mut samples = Vec::new();
        for skip_trivial in [false, true] {
            for hand in ["Gray Ogre", "Lightning Bolt"] {
                let mut game = ready_game(skip_trivial, DecklistMode::Closed);
                let opponent = game.non_active_player();
                let active = game.active_player();
                game.scenario_force_card_in_hand(opponent, hand).unwrap();
                assert_eq!(
                    game.priority_action_space(opponent)
                        .actions
                        .iter()
                        .any(|a| matches!(a, Action::CastSpell { .. })),
                    hand == "Lightning Bolt",
                );
                // Stop at both ends of the tested exchange, even in the
                // trivial-eliding games. Only the opponent's pass can elide.
                game.state.players[active.0].mana_pool =
                    crate::state::mana::Mana::parse("R").into();
                game.scenario_force_card_in_hand(active, "Lightning Bolt")
                    .unwrap();
                game.scenario_refresh_priority().unwrap();
                game.enable_public_steps();
                pass(&mut game);
                if game.action_space().unwrap().player == Some(opponent) {
                    pass(&mut game);
                }
                // The active player gets priority at beginning of combat and
                // R has emptied. Compare exactly the first exchange and its board.
                let log = game.public_steps.unwrap();
                let facts: Vec<_> = log.facts_since(0).take(2).cloned().collect();
                assert_eq!(
                    facts.iter().map(|fact| fact.kind).collect::<Vec<_>>(),
                    [active, opponent].map(|actor| PublicFactKind::Passed(PublicPass {
                        actor,
                        step: StepKind::Main
                    })),
                );
                assert_eq!(facts[0].board_after, facts[1].board_after);
                samples.push((facts, log.boards_since(0).next().unwrap().clone()));
            }
        }
        assert!(samples.iter().all(|sample| *sample == samples[0]));
    }

    #[test]
    fn public_steps_projection_survives_resampling() {
        let mut root = ready_game(false, DecklistMode::Open);
        let viewer = root.active_player();
        let opponent = root.non_active_player();
        root.scenario_force_card_in_hand(opponent, "Lightning Bolt")
            .unwrap();
        root.scenario_force_card_in_hand(opponent, "Gray Ogre")
            .unwrap();
        let private = Observation::for_player(&root, opponent);
        let public = Observation::public(&root);
        assert_eq!(public.agent.player_index, 0);
        assert_eq!(public.opponent.player_index, 1);
        assert!(public.agent_cards.is_empty() && public.opponent_cards.is_empty());
        assert!(public.action_space.actions.is_empty());
        assert!(public.continuation.is_empty());
        assert!(public.agent.unseen_counts.is_none() && public.opponent.unseen_counts.is_none());

        let mut changed_hand = false;
        for seed in 0..8 {
            let mut sampled = root.clone();
            sampled.determinize(viewer, seed).unwrap();
            changed_hand |=
                Observation::for_player(&sampled, opponent).agent_cards != private.agent_cards;
            assert_eq!(Observation::public(&sampled), public);
        }
        assert!(
            changed_hand,
            "the control should change what the opponent sees"
        );

        root.state.disclosure = crate::state::player::DecklistDisclosure::Closed;
        let closed = Observation::public(&root);
        assert!(closed.agent.main_counts.is_none() && closed.opponent.main_counts.is_none());
        assert!(
            closed.agent.sideboard_counts.is_none() && closed.opponent.sideboard_counts.is_none()
        );
    }

    #[test]
    fn public_steps_pass_groups_cross_steps_and_preserve_cursors() {
        let mut game = ready_game(false, DecklistMode::Closed);
        game.enable_public_steps();
        let active = game.active_player();
        let other = game.non_active_player();

        pass(&mut game);
        let cut = game.public_steps.as_ref().unwrap().cursor();
        assert_eq!(cut, 1);
        pass(&mut game);
        pass(&mut game);
        let (log, groups) = stream(&game);
        assert_eq!(
            groups,
            vec![PublicGroup::PassRun {
                first_fact: 0,
                board: 0,
                passers: 3,
                passes: vec![
                    PublicPass {
                        actor: active,
                        step: StepKind::Main
                    },
                    PublicPass {
                        actor: other,
                        step: StepKind::Main
                    },
                    PublicPass {
                        actor: active,
                        step: StepKind::BeginningOfCombat
                    },
                ],
            }]
        );
        assert_eq!(log.last_decision_cursor[active.0], 2);
        assert_eq!(log.last_decision_cursor[other.0], 1);
        assert_eq!(
            log.facts_since(cut).map(|fact| fact.id).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            matches!(&log.groups_since(cut)[..], [PublicGroup::PassRun { first_fact: 1, passes, .. }] if passes.len() == 2)
        );
        assert!(game.clone().public_steps.is_none());
        let mut fork = game.fork_with_public_steps();
        pass(&mut fork);
        assert_eq!(fork.public_steps.as_ref().unwrap().cursor(), 4);
        assert_eq!(log.cursor(), 3);
        let mut snapshot = game.rollback_snapshot();
        pass(&mut game);
        std::mem::swap(&mut snapshot, &mut game);
        assert_eq!(game.public_steps.unwrap().cursor(), 3);
    }

    #[test]
    fn public_steps_cast_board_has_spell_and_target_before_resolution() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let opponent = game.non_active_player();
        game.scenario_force_card_in_hand(player, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_steps();
        choose(&mut game, |action| {
            matches!(action, Action::CastSpell { .. })
        });
        assert_eq!(
            game.public_steps.as_ref().unwrap().cursor(),
            0,
            "announcement is private"
        );
        assert_eq!(
            game.action_space().unwrap().kind,
            ActionSpaceKind::ChooseTarget
        );
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseTarget { target: Target::Player(p), .. } if *p == opponent),
        );
        if game.action_space().unwrap().kind != ActionSpaceKind::Priority {
            choose(&mut game, |action| {
                matches!(action, Action::TapForMana { .. } | Action::PayCost { .. })
            });
        }
        let (log, groups) = stream(&game);
        let [PublicGroup::CastOrActivate { fact, board }] = groups.as_slice() else {
            panic!("expected one committed cast, got {groups:?}");
        };
        assert_eq!(*fact, 0);
        let board = &log.boards_since(*board).next().unwrap().observation;
        let spell = &board.stack_objects[0];
        assert_eq!(
            spell.spell.as_ref().unwrap().characteristics.name,
            "Lightning Bolt"
        );
        assert_eq!(
            spell.targets[0].player_id,
            Some(game.state.players[opponent.0].id.0 as i32)
        );
        let permanents = if player.0 == 0 {
            &board.agent_permanents
        } else {
            &board.opponent_permanents
        };
        assert!(permanents[0].tapped);
        assert_eq!(game.state.players[opponent.0].life, 20);
    }

    fn shared_roots(findable: bool) -> (Vec<PublicFact>, Vec<PublicBoard>, Vec<PublicGroup>) {
        let mut game = ready_game(true, DecklistMode::Closed);
        let player = game.active_player();
        let opponent = game.non_active_player();
        // Exchange the library's only candidate with a nonbasic card in hand.
        let mountains: Vec<_> = game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .filter(|&object| game.state[object].name == "Mountain")
            .collect();
        for &mountain in &mountains {
            game.state.place_object(mountain, player, ZoneType::Hand);
        }
        game.scenario_force_card_in_hand(player, "Shared Roots")
            .unwrap();
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        if findable {
            game.state
                .place_object(mountains[0], player, ZoneType::Library);
            game.scenario_force_card_in_hand(player, "Gray Ogre")
                .unwrap();
        }
        game.state.players[player.0].mana_pool = crate::state::mana::Mana::parse("1G").into();
        game.scenario_force_card_in_hand(opponent, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_steps();
        let roots = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|&object| game.state[object].name == "Shared Roots")
            .unwrap();
        choose(
            &mut game,
            |action| matches!(action, Action::CastSpell { object, .. } if *object == roots),
        );
        assert_eq!(game.action_space().unwrap().player, Some(opponent));
        pass(&mut game);
        assert_eq!(
            game.action_space().unwrap().kind == ActionSpaceKind::LookAndSelect,
            findable
        );
        if findable {
            choose(&mut game, |action| matches!(action, Action::Decline { .. }));
        }
        let (log, groups) = stream(&game);
        assert_eq!(
            log.facts_since(0)
                .filter(|f| matches!(f.kind, PublicFactKind::Searched { .. }))
                .count(),
            1,
        );
        (
            log.facts_since(0).cloned().collect(),
            log.boards_since(0).cloned().collect(),
            groups,
        )
    }

    #[test]
    fn public_steps_search_with_no_offer_and_decline_emit_the_same_stream() {
        assert_eq!(shared_roots(false), shared_roots(true));
    }
}
