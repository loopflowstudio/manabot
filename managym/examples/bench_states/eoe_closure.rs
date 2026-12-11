//! Edge of Eternities closure: Stellar Sights lands and Special Guests whose
//! cost could grow with the board.
use super::{
    advance_to, before_resolution, first_action, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, spg, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat, State, ZoneType,
};
use managym::{
    flow::turn::StepKind,
    state::{
        game_object::{AttachmentTarget, PermanentId},
        mana::Mana,
        permanent::CounterKind,
    },
};

pub(super) const STATES: &[State] = &[
    State::sized(
        "eoe-cataracts",
        "N Cascading Cataracts and N basic lands; five mana in any of 126 combinations toward Progenitus",
        &[2, 4, 8],
    ),
    State::new(
        "eoe-reflecting-pools",
        "N Reflecting Pools read N lands with several abilities each, toward Progenitus",
    ),
    State::new(
        "eoe-pools-basics",
        "N Reflecting Pools among N basic lands, toward Progenitus",
    ),
    State::new(
        "eoe-pools-control",
        "eoe-reflecting-pools with N Mana Confluences in place of the Pools; the fixed-output control",
    ),
    State::new(
        "eoe-pool-treasures",
        "A Reflecting Pool and a Plaza of Heroes beside N Treasures and N basic lands, toward Progenitus",
    ),
    State::new(
        "eoe-pool-treasures-control",
        "eoe-pool-treasures with Mana Confluences in place of the Pool and Plaza; the fixed-output control",
    ),
    State::new(
        "eoe-color-lands",
        "N Meteor Craters and N Plazas of Heroes read the colors of N creatures, toward Progenitus",
    ),
    State::new(
        "eoe-silence-hand",
        "N Deafening Silences and N noncreature spells in hand, one already cast",
    ),
    State::new(
        "eoe-magus-lands",
        "Magus of the Moon with N Mutavaults and N other nonbasic lands; Mutavaults animate",
    ),
    State::sized(
        "eoe-ravine-attack",
        "Raging Ravine activated N times, so its attack puts N triggers on the stack",
        &[2, 4, 8, 16],
    ),
    State::new(
        "eoe-nesting-grounds",
        "Nesting Grounds among N creatures with four counter kinds each",
    ),
    State::new(
        "eoe-blast-zone",
        "Blast Zone destroys N permanents of mana value 1",
    ),
    State::new(
        "eoe-sands-return",
        "Endless Sands returns N creatures it exiled",
    ),
    State::new(
        "eoe-scavenger-exile",
        "Scavenger Grounds exiles N cards from each graveyard",
    ),
    State::new(
        "eoe-regenerate-sweep",
        "Day of Judgment against N Typhoid Rats, each with a Swarmyard shield",
    ),
    State::new(
        "eoe-regenerate-stacked",
        "Day of Judgment against one Typhoid Rats with N Swarmyard shields",
    ),
    State::sized(
        "eoe-hazes",
        "N Paradox Hazes on one player with two upkeep triggers each upkeep",
        &[2, 4, 8], // each additional upkeep draws from a 24-card library
    ),
    State::new(
        "eoe-stage-copies",
        "N Thespian's Stages become copies of Mutavault",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "eoe-cataracts" => {
            own.hand.push("Progenitus".into());
            own.add("Cascading Cataracts", n);
            own.cycle(&["Plains", "Island", "Swamp", "Forest"], n);
        }
        "eoe-reflecting-pools" | "eoe-pools-control" => {
            own.hand.push("Progenitus".into());
            let flexible = if name == "eoe-reflecting-pools" {
                "Reflecting Pool"
            } else {
                "Mana Confluence"
            };
            own.add(flexible, n);
            own.cycle(
                &[
                    "Grove of the Burnwillows",
                    "Plaza of Heroes",
                    "Celestial Colonnade",
                    "Swamp",
                ],
                n,
            );
        }
        "eoe-pools-basics" => {
            own.hand.push("Progenitus".into());
            own.add("Reflecting Pool", n);
            own.cycle(&["Plains", "Island", "Swamp", "Forest"], n);
        }
        "eoe-pool-treasures" | "eoe-pool-treasures-control" => {
            own.hand.push("Progenitus".into());
            if name == "eoe-pool-treasures" {
                own.add("Reflecting Pool", 1);
                own.add("Plaza of Heroes", 1);
            } else {
                own.add("Mana Confluence", 2);
            }
            own.cycle(&["token.treasure"], n);
            own.cycle(&["Plains", "Island", "Swamp", "Forest"], n);
        }
        "eoe-color-lands" => {
            own.hand.push("Progenitus".into());
            own.add("Meteor Crater", n);
            own.add("Plaza of Heroes", n);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-silence-hand" => {
            own.add("Deafening Silence", n);
            own.cycle(&["Plains", "Island", "Swamp", "Forest"], 4);
            own.hand.extend(vec!["Sol Ring".into(); n]);
            own.hand.extend(vec!["Day of Judgment".into(); n]);
        }
        "eoe-magus-lands" => {
            own.add("Magus of the Moon", 1);
            own.add("Mutavault", n);
            own.cycle(&["Raging Ravine", "Reflecting Pool", "Plaza of Heroes"], n);
            opponent.add("Grove of the Burnwillows", n);
        }
        "eoe-ravine-attack" => {
            own.add("Raging Ravine", 1);
            own.add("Gray Ogre", 1);
        }
        "eoe-nesting-grounds" => {
            own.add("Nesting Grounds", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-blast-zone" => {
            own.add("Blast Zone", 1);
            for seat in [&mut *own, &mut *opponent] {
                seat.cycle(&["Llanowar Elves", "Sol Ring"], n / 2);
            }
        }
        "eoe-sands-return" => {
            own.add("Endless Sands", 1);
            own.add("Helpful Hunter", n + 1);
        }
        "eoe-scavenger-exile" => {
            own.add("Scavenger Grounds", 1);
            for seat in [&mut *own, &mut *opponent] {
                seat.graveyard = hob::vanilla_creatures(n);
            }
        }
        "eoe-regenerate-sweep" | "eoe-regenerate-stacked" => {
            own.hand.push("Day of Judgment".into());
            let rats = if name == "eoe-regenerate-sweep" { n } else { 1 };
            own.add("Typhoid Rats", rats);
            own.add("Swarmyard", n);
            opponent.add("Gray Ogre", n);
        }
        "eoe-hazes" => {
            own.add("Paradox Haze", n);
            own.add(PHYREXIAN, 2);
        }
        "eoe-stage-copies" => {
            own.add("Mutavault", 1);
            own.add("Thespian's Stage", n);
        }
        _ => unreachable!(),
    }
    for seat in [own, opponent] {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

/// An unconditional trigger at the beginning of its controller's upkeep.
const PHYREXIAN: &str = "Phyrexian Arena";

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let pool = match recipe.state.as_str() {
        "eoe-silence-hand" => "1".into(),
        "eoe-magus-lands" => format!("{n}"),
        "eoe-ravine-attack" => "RRRG".repeat(n),
        "eoe-nesting-grounds" => "1".into(),
        "eoe-blast-zone" => "3".into(),
        "eoe-sands-return" => format!("{}", 2 * n + 4),
        "eoe-scavenger-exile" => "2".into(),
        "eoe-regenerate-sweep" | "eoe-regenerate-stacked" => "WWWW".into(),
        "eoe-stage-copies" => format!("{}", 2 * n),
        _ => String::new(),
    };
    let state = &mut *env.fixture_game_mut().state;
    state.players[0].mana_pool.add(&Mana::parse(&pool), None);
    if recipe.state == "eoe-hazes" {
        for player in &mut state.players {
            player.life = 1000;
        }
    }
    for p in state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
        let object = &state.objects[p.object.slot()];
        match recipe.state.as_str() {
            "eoe-hazes" if object.name == "Paradox Haze" => {
                p.attached_to = Some(AttachmentTarget::of_player(PlayerId(0)));
            }
            "eoe-nesting-grounds" if object.types.is_creature() => {
                for kind in [
                    CounterKind::PlusOnePlusOne,
                    CounterKind::Stun,
                    CounterKind::Trample,
                    CounterKind::Finality,
                ] {
                    p.change_counters(kind, 1);
                }
            }
            "eoe-blast-zone" if object.name == "Blast Zone" => {
                p.change_counters(CounterKind::Charge, 1);
            }
            _ => {}
        }
    }
}

fn named(env: &mut Env, name: &str) -> Vec<PermanentId> {
    let game = env.fixture_game_mut();
    game.state
        .permanents
        .iter()
        .flatten()
        .filter(|p| game.state[p.object].name == name)
        .filter_map(|p| game.state.permanent_of(p.object))
        .collect()
}

/// Activate the source's offered ability at `nth`, naming `target` if asked.
fn activate(env: &mut Env, source: PermanentId, nth: usize, target: Option<PermanentId>) {
    let offers: Vec<_> = super::actions(env)
        .iter()
        .enumerate()
        .filter(|(_, a)| {
            matches!(a, Action::ActivateAbility { .. })
                && format!("{a:?}").contains(&format!("{source:?}"))
        })
        .map(|(index, _)| index)
        .collect();
    env.step(offers[nth] as i64).unwrap();
    if let Some(target) = target {
        if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
            choose(env, |a| {
                matches!(a, Action::ChooseTarget { target: t, .. }
                    if format!("{t:?}") == format!("Permanent({target:?})"))
            });
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        // The priority decision prices every payment.
        "eoe-cataracts"
        | "eoe-reflecting-pools"
        | "eoe-pools-basics"
        | "eoe-pools-control"
        | "eoe-pool-treasures"
        | "eoe-pool-treasures-control"
        | "eoe-color-lands" => {}
        "eoe-silence-hand" => {
            cast(&mut env, "Sol Ring");
            points.push(("limited".into(), settle(env)));
        }
        "eoe-magus-lands" => {
            let shape = named(&mut env, "Mutavault").len();
            assert_eq!(shape, n);
        }
        "eoe-ravine-attack" => {
            let ravine = permanent(&mut env, "Raging Ravine");
            for _ in 0..n {
                activate(&mut env, ravine, 0, None);
                env = settle(env);
            }
            points.push(("animated".into(), env.fork().unwrap()));
            let mut env = super::combat(&env, false).expect("an attack");
            points.push(("attack".into(), env.fork().unwrap()));
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let index = first_action(&mut env, "attack").unwrap();
                env.step(index as i64).unwrap();
            }
            let mut env = advance_to(env, ActionSpaceKind::Priority);
            let state = &env.fixture_game_mut().state;
            assert_eq!(state.stack_objects.len(), n, "one trigger per activation");
            points.push(("triggers".into(), env));
        }
        "eoe-nesting-grounds" => {
            let grounds = permanent(&mut env, "Nesting Grounds");
            activate(&mut env, grounds, 0, None);
            points.push(("first-target".into(), env.fork().unwrap()));
            let ogre = format!("{:?}", first_creature(&mut env));
            choose(&mut env, |a| {
                matches!(a, Action::ChooseTarget { target, .. }
                    if format!("{target:?}") == format!("Permanent({ogre})"))
            });
            points.push(("second-target".into(), env.fork().unwrap()));
            let index = first_action(&mut env, "choice").unwrap();
            env.step(index as i64).unwrap();
            let kind = advance_to(before_resolution(env, false), ActionSpaceKind::Modal);
            points.push(("kind".into(), kind));
        }
        "eoe-blast-zone" => {
            let zone = permanent(&mut env, "Blast Zone");
            let last = last_ability(&mut env, zone);
            activate(&mut env, zone, last, None);
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-sands-return" => {
            let sands = permanent(&mut env, "Endless Sands");
            for _ in 0..n {
                let hunter = permanent(&mut env, "Helpful Hunter");
                activate(&mut env, sands, 0, Some(hunter));
                env = spg::untap(settle(env));
            }
            let last = last_ability(&mut env, sands);
            activate(&mut env, sands, last, None);
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut env = settle(env);
            assert_eq!(named(&mut env, "Helpful Hunter").len(), n + 1);
        }
        "eoe-scavenger-exile" => {
            let grounds = permanent(&mut env, "Scavenger Grounds");
            activate(&mut env, grounds, 0, None);
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut env = settle(env);
            let zones = &env.fixture_game_mut().state.zones;
            assert_eq!(zones.size(ZoneType::Exile, PlayerId(1)), n);
        }
        "eoe-regenerate-sweep" | "eoe-regenerate-stacked" => {
            let yards = named(&mut env, "Swarmyard");
            let rats = named(&mut env, "Typhoid Rats");
            for (yard, rat) in yards.into_iter().zip(rats.iter().cycle()) {
                activate(&mut env, yard, 0, Some(*rat));
                env = settle(env);
            }
            points.push(("shielded".into(), env.fork().unwrap()));
            cast(&mut env, "Day of Judgment");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut env = settle(env);
            assert_eq!(named(&mut env, "Typhoid Rats").len(), rats.len());
            assert!(named(&mut env, "Gray Ogre").is_empty());
        }
        "eoe-hazes" => {
            let upkeep = until(env, "upkeep", |e| {
                let state = &e.fixture_game_mut().state;
                state.turn.current_step_kind() == StepKind::Upkeep
                    && state.turn.active_player == PlayerId(0)
                    && !state.stack_objects.is_empty()
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            points.push(("upkeep".into(), upkeep.fork().unwrap()));
            let last = until(upkeep, "last additional upkeep", |e| {
                let state = &e.fixture_game_mut().state;
                state.turn.in_additional_upkeep
                    && state.turn.additional_upkeep_steps == 0
                    && state.stack_objects.len() == 1
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            points.push(("last-upkeep".into(), last));
        }
        "eoe-stage-copies" => {
            let vault = permanent(&mut env, "Mutavault");
            for stage in named(&mut env, "Thespian's Stage") {
                activate(&mut env, stage, 0, Some(vault));
                env = settle(env);
            }
            assert_eq!(named(&mut env, "Mutavault").len(), n + 1);
            points.push(("copies".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

fn first_creature(env: &mut Env) -> PermanentId {
    let game = env.fixture_game_mut();
    game.state
        .permanents
        .iter()
        .flatten()
        .find(|p| game.state[p.object].types.is_creature())
        .and_then(|p| game.state.permanent_of(p.object))
        .unwrap()
}

/// The index of the last ability `source` offers.
fn last_ability(env: &mut Env, source: PermanentId) -> usize {
    super::actions(env)
        .iter()
        .filter(|a| {
            matches!(a, Action::ActivateAbility { .. })
                && format!("{a:?}").contains(&format!("{source:?}"))
        })
        .count()
        - 1
}

#[test]
fn reaches_eoe_closure_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            let points = checkpoints(&super::build(&recipe), &recipe);
            for (label, env) in points {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
