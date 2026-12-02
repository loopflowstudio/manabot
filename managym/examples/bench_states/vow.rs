//! Crimson Vow decisions at changing battlefield, graveyard and hand sizes.
use super::{
    actions, before_resolution, combat, follow, Action, ActionSpaceKind, Env, Recipe, Seat,
};
use managym::{
    flow::turn::StepKind,
    state::{ability::DayNight, permanent::CounterKind},
};

pub(super) const STATES: &[(&str, &str)] = &[
    ("daybound-flip", "Into the Night transforms N Pipers, Caretakers and Children of the Pack; Fearful Villager enters at night and the next untap restores day"),
    ("daybound-control", "Same spells over N Gray Ogres; no bound permanents before Fearful Villager enters"),
    ("volatile-arsonist", "Volatile Arsonist attacks beside N other creatures and N planeswalkers, up to sixteen distinct seat/name pairs"),
    ("howlpack-avenger", "Pyroclasm hits Howlpack Avenger and N surviving Hill Giants"),
    ("loner-blocked", "N Gray Ogres block one Ill-Tempered Loner, which triggers once"),
    ("kessig-wolfrider", "Kessig Wolfrider exiles three of N graveyard cards, distinct through size sixteen"),
    ("into-the-night", "Into the Night offers any number of N hand cards, distinct through size sixteen"),
    ("blossom-clad-werewolf", "N transformed Weavers of Blossoms paying for Grim Tutor from two-mana outputs"),
];

// Sixteen different definitions keep every hand or graveyard choice visible.
const CARDS: [&str; 16] = [
    "Hill Giant",
    "Island",
    "Wind Drake",
    "Plains",
    "Tiger-Seal",
    "Forest",
    "Gray Ogre",
    "Swamp",
    "Lightning Wolf",
    "Snarling Wolf",
    "Sporeback Wolf",
    "Fearful Villager",
    "Packsong Pup",
    "Desperate Farmer",
    "Lightning Bolt",
    "Giant Spider",
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [active, other] = seats;
    match name {
        "daybound-flip" | "daybound-control" => {
            if name == "daybound-flip" {
                active.cycle(
                    &["Howlpack Piper", "Avabruck Caretaker", "Child of the Pack"],
                    size,
                );
            } else {
                active.add("Gray Ogre", size);
            }
            active.add("Mountain", 7);
            active
                .hand
                .extend(["Into the Night".into(), "Fearful Villager".into()]);
        }
        "volatile-arsonist" => {
            active.add("Volatile Arsonist", 1);
            other.add("Hill Giant", size);
            let walkers = [
                "Vivien Reid",
                "Chandra, Flameshaper",
                "Ajani, Caller of the Pride",
                "Kaito, Cunning Infiltrator",
                "Jace, Reality Sculptor",
                "Liliana, Dreadhorde General",
                "Ajani Resolute",
                "Garruk, Curse Breaker",
            ];
            for (i, walker) in walkers
                .iter()
                .flat_map(|name| [name, name])
                .take(size)
                .enumerate()
            {
                if i % 2 == 0 {
                    other.add(walker, 1);
                } else {
                    active.add(walker, 1);
                }
            }
        }
        "howlpack-avenger" => {
            active.add("Ill-Tempered Loner", 1);
            active.add("Hill Giant", size);
            active.add("Mountain", 2);
            active.hand.push("Pyroclasm".into());
        }
        "loner-blocked" => {
            active.add("Ill-Tempered Loner", 1);
            other.add("Gray Ogre", size);
            active.add("Mountain", 1);
            active.hand.push("Lightning Bolt".into());
        }
        "kessig-wolfrider" => {
            active.add("Kessig Wolfrider", 1);
            active.add("Mountain", 3);
            active
                .graveyard
                .extend(CARDS.iter().cycle().take(size).map(|&c| c.into()));
        }
        "into-the-night" => {
            active.add("Mountain", 4);
            active.hand.push("Into the Night".into());
            active
                .hand
                .extend(CARDS.iter().cycle().take(size).map(|&c| c.into()));
        }
        "blossom-clad-werewolf" => {
            active.add("Weaver of Blossoms", size);
            active.hand.push("Grim Tutor".into());
        }
        _ => unreachable!(),
    }
    // Keep the last priority pass before spell resolution and untap visible.
    other.add("Mountain", 1);
    other.hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(env: &mut Env, name: &str) {
    let game = env.fixture_game_mut();
    if name == "volatile-arsonist" {
        // All N creatures are separate strategic choices, including after folding.
        let state = &mut *game.state;
        let mut rank = 0;
        for p in state.permanents.iter_mut().flatten() {
            if state.objects[p.object.slot()].name == "Hill Giant" {
                p.change_counters(CounterKind::PlusOnePlusOne, rank);
                rank += 1;
            }
        }
    }
    match name {
        "daybound-flip" | "daybound-control" | "loner-blocked" | "volatile-arsonist" => {
            game.scenario_set_day_night(DayNight::Day)
        }
        "howlpack-avenger" | "blossom-clad-werewolf" => {
            game.scenario_set_day_night(DayNight::Night)
        }
        _ => {}
    }
}

fn transformed_count(env: &mut Env) -> usize {
    let state = &env.fixture_game_mut().state;
    state
        .permanents
        .iter()
        .flatten()
        .filter(|p| state[p.object].is_transformed())
        .count()
}

fn cast(env: &mut Env, spell: &str) -> Option<usize> {
    actions(env).iter().position(|a| {
        matches!(a, Action::CastSpell { object, .. }
        if env.fixture_game_mut().state[*object].name == spell)
    })
}

fn final_pass(root: &Env, spell: &str) -> Env {
    let mut env = root.fork().unwrap();
    let index = cast(&mut env, spell).expect("fixture spell is available");
    env.step(index as i64).unwrap();
    before_resolution(env, false)
}

// Advance through the named turn while declining optional choices. Stop before
// stepping so the benchmark can measure the transition from that decision.
fn advance(env: &mut Env, until: impl Fn(&mut Env) -> bool) {
    let turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..512 {
        if until(env) {
            return;
        }
        assert_eq!(env.fixture_game_mut().state.turn.turn_number, turn);
        let offers = actions(env);
        let i = offers
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::PassPriority { .. }
                        | Action::Decline { .. }
                        | Action::DeclareAttacker { attack: None, .. }
                )
            })
            .unwrap_or(0);
        env.step(i as i64).unwrap();
    }
    panic!("missed VOW checkpoint");
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe, points: &mut Vec<(String, Env)>) {
    match recipe.state.as_str() {
        "daybound-flip" | "daybound-control" => {
            let dusk = final_pass(root, "Into the Night");
            let mut night = follow(&dusk, &[("resolve", 0)]);
            assert_eq!(
                night.fixture_game_mut().state.turn.day_night,
                Some(DayNight::Night)
            );
            let pack = if recipe.state == "daybound-flip" {
                recipe.size
            } else {
                0
            };
            assert_eq!(transformed_count(&mut night), pack);
            advance(&mut night, |env| cast(env, "Fearful Villager").is_some());
            let entry = final_pass(&night, "Fearful Villager");
            let mut dawn = follow(&entry, &[("resolve", 0)]);
            assert_eq!(transformed_count(&mut dawn), pack + 1);
            advance(&mut dawn, |env| {
                let state = &env.fixture_game_mut().state;
                state.turn.current_step_kind() == StepKind::End
                    && state.priority.consecutive_passes == 1
            });
            let mut day = follow(&dawn, &[("resolve", 0)]);
            assert_eq!(
                day.fixture_game_mut().state.turn.day_night,
                Some(DayNight::Day)
            );
            assert_eq!(transformed_count(&mut day), 0);
            points.extend([
                ("resolution".into(), dusk),
                ("night-entry".into(), entry),
                ("before-dawn".into(), dawn),
            ]);
        }
        "volatile-arsonist" => {
            let attack = combat(root, false).expect("Arsonist may attack");
            let mut target = follow(&attack, &[("attack", 0)]);
            for (label, offers) in [
                ("creature", recipe.size + 2),
                ("player", 3),
                ("planeswalker", recipe.size.min(16) + 1),
            ] {
                assert_eq!(
                    target.action_space_kind(),
                    Some(ActionSpaceKind::ChooseTarget)
                );
                assert_eq!(target.action_count().unwrap(), offers);
                points.push((label.into(), target.fork().unwrap()));
                let decline = actions(&mut target)
                    .iter()
                    .position(|a| matches!(a, Action::Decline { .. }))
                    .unwrap();
                target.step(decline as i64).unwrap();
            }
            points.push(("attack".into(), attack));
        }
        "into-the-night" | "howlpack-avenger" => {
            let spell = if recipe.state == "into-the-night" {
                "Into the Night"
            } else {
                "Pyroclasm"
            };
            let resolution = final_pass(root, spell);
            let resolved = follow(&resolution, &[("resolve", 0)]);
            if spell == "Pyroclasm" {
                assert_eq!(
                    resolved.action_space_kind(),
                    Some(ActionSpaceKind::OrderTriggers)
                );
                assert_eq!(resolved.action_count().unwrap(), recipe.size + 1);
            } else {
                if recipe.size <= CARDS.len() {
                    assert_eq!(resolved.action_count().unwrap(), recipe.size + 1);
                }
                assert_eq!(
                    resolved.action_space_kind(),
                    Some(ActionSpaceKind::LookAndSelect)
                );
            }
            points.extend([
                ("resolution".into(), resolution),
                ("after-resolution".into(), resolved),
            ]);
        }
        "loner-blocked" => {
            let mut env = combat(root, true).expect("Loner may be blocked");
            for _ in 0..recipe.size {
                env = follow(&env, &[("block", 0)]);
            }
            // Damage assignment can suspend on a quantity before dealing the batch.
            for _ in 0..recipe.size + 12 {
                let before = env.fork().unwrap();
                let offers = actions(&mut env);
                let next = offers
                    .iter()
                    .position(|a| matches!(a, Action::PassPriority { .. }))
                    .unwrap_or(0);
                env.step(next as i64).unwrap();
                if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                    assert_eq!(env.current_agent_index(), Some(0));
                    points.extend([("damage-commit".into(), before), ("target".into(), env)]);
                    return;
                }
            }
            panic!("blocked Loner never triggered");
        }
        "kessig-wolfrider" if recipe.size < 3 => {}
        "kessig-wolfrider" => {
            let mut payment = follow(root, &[("activate", 0)]);
            // Native trivial skipping pays the last forced card in a three-card graveyard.
            for (used, label) in ["first-exile", "second-exile", "third-exile"]
                .into_iter()
                .take(recipe.size - 1)
                .enumerate()
            {
                if recipe.size <= CARDS.len() {
                    assert_eq!(payment.action_count().unwrap(), recipe.size - used);
                }
                assert!(actions(&mut payment)
                    .iter()
                    .all(|a| matches!(a, Action::SelectCard { .. })));
                points.push((label.into(), payment.fork().unwrap()));
                payment = follow(&payment, &[("choice", 0)]);
            }
        }
        "blossom-clad-werewolf" if recipe.size < 2 => {}
        "blossom-clad-werewolf" => {
            let payment = follow(root, &[("cast", 0)]);
            points.push(("payment".into(), payment));
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, first_action, recipe};
    use managym::benchmark_layers;

    #[test]
    fn dusk_checks_one_source_per_wildsong_howler() {
        for (state, size, howlers) in [
            ("daybound-flip", 4, 2),
            ("daybound-flip", 8, 3),
            ("daybound-flip", 16, 6),
            ("daybound-control", 16, 0),
        ] {
            let mut env = final_pass(&build(&recipe(state, size)), "Into the Night");
            let pass = first_action(&mut env, "resolve").unwrap();
            benchmark_layers::reset();
            env.step(pass as i64).unwrap();
            let work = benchmark_layers::snapshot();
            assert_eq!(
                (work.trigger_sources, work.triggers_found),
                (howlers, howlers)
            );
        }
    }
}
