//! Final Fantasy boards and the game decisions each recipe measures.
use super::{
    actions, advance_to, combat, follow,
    hob::{distinct_cards, vanilla_creatures},
    settle, Recipe, Seat, State,
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
    },
    flow::turn::StepKind,
    state::{
        game_object::{AttachmentTarget, PlayerId},
        mana::{Color, Mana},
        permanent::CounterKind,
    },
};

pub(super) const STATES: &[State] = &[
    State::new(
        "choco-bird-flock-and-memories-pool",
        "N attacking Birds including Choco look at N lands and spells; Memories Returning alternates picks from five revealed cards on the same board",
    ),
    State::new(
        "zodiark-large-board-half-sacrifice",
        "Zodiark enters facing another Zodiark with N distinct non-Gods per seat; both choose half before the sacrifice",
    ),
    State::new(
        "garnet-saga-subset-selection",
        "Garnet attacks beside N distinguishable Sagas with lore; choose through the last counter removal",
    ),
    State::new(
        "opera-love-song-exile-grants-and-end-steps",
        "Opera Love Songs grant N distinct artifacts until the next end step beside Y'shtola and N untapped Mountains",
    ),
    State::new(
        "vivi-high-power-payment",
        "Vivi Ornitier with N +1/+1 counters beside N Islands and Mountains and a mixed hand; X = N combinations of {U} and {R}",
    ),
    State::new(
        "yshtola-end-steps-and-genji-combats",
        "Y'shtola Rhul, a Genji Glove-equipped attacker and N Dragoon's Wyverns with distinct counter totals; double-strike attack, then the end-step blink target among N + 2 creatures",
    ),
    State::new(
        "balthier-fran-vehicles-and-crew",
        "Balthier and Fran beside N Cargo Ships and N Gray Ogres; crew payment, then an attack of every crewed Vehicle",
    ),
    State::new(
        "cargo-freya-restricted-mana-pricing",
        "Cargo Ship and Freya Crescent beside N Genji Gloves, N/2 Instant Ramens and Bender's Waterskins and two Gray Ogres; restricted mana prices equip and artifact activations",
    ),
    State::new(
        "blitzball-legendary-combat-and-realm-reborn",
        "A Realm Reborn and Blitzball beside N distinct legendary creatures and N Towns and Instant Ramens, each tapping for any color; legendary combat damage unlocks Blitzball",
    ),
];

const HAND: [&str; 4] = ["Lightning Bolt", "Gray Ogre", "Iron Giant", "Syncopate"];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "choco-bird-flock-and-memories-pool" => {
            assert!(size >= 4, "both nested choices need a mixed pool");
            seat.add("Choco, Seeker of Paradise", 1);
            seat.cycle(&["token.bird_soldier_4_4_w_flying"], size - 1);
            seat.add("Island", 4);
            seat.hand.push("Memories Returning".into());
            let lands = distinct_cards(size.div_ceil(2), |c| c.types.is_land());
            let spells = distinct_cards(size.div_ceil(2), |c| c.types.is_instant());
            seat.library_top = lands
                .into_iter()
                .zip(spells)
                .flat_map(|(land, spell)| [land, spell])
                .take(size)
                .collect();
        }
        "zodiark-large-board-half-sacrifice" => {
            let creatures = vanilla_creatures(size);
            seat.battlefield = creatures.clone();
            seat.add("Swamp", 5);
            seat.hand.push("Zodiark, Umbral God".into());
            seats[1].battlefield = creatures;
            seats[1].add("Zodiark, Umbral God", 1);
        }
        "garnet-saga-subset-selection" => {
            seat.add("Garnet, Princess of Alexandria", 1);
            seat.add("Leaves from the Vine", size);
        }
        "opera-love-song-exile-grants-and-end-steps" => {
            assert!(size >= 4 && size % 2 == 0, "each Song exiles two cards");
            seat.add("Y'shtola Rhul", 1);
            seat.add("Mountain", size);
            seat.hand = vec!["Opera Love Song".into(); size / 2];
            seat.library_top = distinct_cards(size, |c| {
                c.types.is_artifact()
                    && c.mana_cost.as_ref().is_some_and(|cost| {
                        (1..=3).contains(&cost.mana_value)
                            && cost.cost[Color::Generic as usize] == cost.mana_value
                            && cost.x == 0
                    })
            });
        }
        "vivi-high-power-payment" => {
            seat.add("Vivi Ornitier", 1);
            seat.cycle(&["Island", "Mountain"], size);
            seat.hand = HAND.map(String::from).to_vec();
        }
        "yshtola-end-steps-and-genji-combats" => {
            seat.add("Y'shtola Rhul", 1);
            seat.add("Gray Ogre", 1);
            seat.add("Genji Glove", 1);
            seat.add("Dragoon's Wyvern", size);
        }
        "balthier-fran-vehicles-and-crew" => {
            seat.add("Balthier and Fran", 1);
            seat.add("Cargo Ship", size);
            seat.add("Gray Ogre", size);
        }
        "cargo-freya-restricted-mana-pricing" => {
            seat.add("Cargo Ship", 1);
            seat.add("Freya Crescent", 1);
            seat.add("Genji Glove", size);
            // Half as many other artifacts and two equip targets keep size 16
            // within the vector layer's forty-permanent encoding.
            seat.cycle(&["Instant Ramen", "Bender's Waterskin"], (size / 2).max(2));
            seat.add("Gray Ogre", 2);
            seat.add("Mountain", 3);
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            seat.add("A Realm Reborn", 1);
            seat.add("Blitzball", 1);
            for legend in distinct_cards(size, |c| {
                c.types.is_creature()
                    && c.supertypes
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case("legendary"))
                    && c.power.is_some_and(|p| p > 0)
                    && c.abilities.is_empty()
                    && c.activated_abilities.is_empty()
                    && c.replacement_effects.is_empty()
            }) {
                seat.add(&legend, 1);
            }
            seat.cycle(&["Adventurer's Inn", "Instant Ramen", "Capital City"], size);
            seat.hand = HAND.map(String::from).to_vec();
        }
        _ => unreachable!(),
    }
    // Keep priority visible while spells and triggers settle.
    seats[0].hand.push("Plains".into());
    seats[1].add("Mountain", 1);
    seats[1].hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let battlefield = game.state.zones.battlefield_objects(PlayerId(0)).to_vec();
    let named = |name: &str| -> Vec<_> {
        battlefield
            .iter()
            .copied()
            .filter(|&id| game.state[id].name == name)
            .map(|id| game.state.permanent_of(id).unwrap())
            .collect()
    };
    match recipe.state.as_str() {
        "garnet-saga-subset-selection" => {
            for (i, saga) in named("Leaves from the Vine").into_iter().enumerate() {
                let permanent = game.state.permanents[saga].as_mut().unwrap();
                permanent.change_counters(CounterKind::Lore, 1);
                // Differentiate copies without reaching their final chapter.
                permanent.change_counters(CounterKind::PlusOnePlusOne, i as i32);
            }
        }
        "opera-love-song-exile-grants-and-end-steps" => {
            // Pay for the Songs from the pool, leaving the lands for the exiled spells.
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(&"R".repeat(recipe.size)), None);
        }
        "vivi-high-power-payment" => {
            let vivi = named("Vivi Ornitier")[0];
            game.state.permanents[vivi]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, recipe.size as i32);
        }
        "yshtola-end-steps-and-genji-combats" => {
            let glove = named("Genji Glove")[0];
            let wyverns = named("Dragoon's Wyvern");
            let ogre = battlefield
                .iter()
                .copied()
                .find(|&id| game.state[id].name == "Gray Ogre")
                .map(|id| game.state.live(id).unwrap())
                .unwrap();
            game.state.permanents[glove].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(ogre));
            for (i, wyvern) in wyverns.into_iter().enumerate() {
                game.state.permanents[wyvern]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::PlusOnePlusOne, i as i32);
            }
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            game.state.players[0].mana_pool.add(&Mana::parse("C"), None);
        }
        _ => {}
    }
    // Attacks in these fixtures never end the game.
    env.fixture_game_mut().state.players[1].life = 1000;
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let size = recipe.size;
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let following: Vec<(String, Env)> = match recipe.state.as_str() {
        "choco-bird-flock-and-memories-pool" => {
            let mut attack = combat(root, false).unwrap();
            for _ in 1..size {
                let next = super::first_action(&mut attack, "attack").unwrap();
                attack.step(next as i64).unwrap();
            }
            let mut look = advance_to(
                follow(&attack, &[("attack", 0)]),
                ActionSpaceKind::LookAndSelect,
            );
            assert_eq!(look.action_count().unwrap(), size + 1);
            let decline = actions(&mut look)
                .iter()
                .position(|a| matches!(a, Action::Decline { .. }))
                .unwrap();
            let mut lands = look.fork().unwrap();
            lands.step(decline as i64).unwrap();
            assert_eq!(lands.action_count().unwrap(), size.div_ceil(2) + 1);

            let memories = advance_to(follow(root, &[("cast", 0)]), ActionSpaceKind::LookAndSelect);
            let opponent = follow(&memories, &[("choice", 0)]);
            assert_eq!(memories.action_count().unwrap(), 5);
            assert_eq!(opponent.current_agent_index(), Some(1));
            assert_eq!(opponent.action_count().unwrap(), 4);
            vec![
                ("last-attacker".into(), attack),
                ("private-look".into(), look),
                ("land-picks".into(), lands),
                ("revealed-pick".into(), memories),
                ("opponent-pick".into(), opponent),
            ]
        }
        "zodiark-large-board-half-sacrifice" => {
            let active = advance_to(follow(root, &[("cast", 0)]), ActionSpaceKind::LookAndSelect);
            assert_eq!(active.action_count().unwrap(), size);
            let mut opponent = active.fork().unwrap();
            for _ in 0..size / 2 {
                pick_first_card(&mut opponent);
            }
            assert_eq!(opponent.current_agent_index(), Some(1));
            assert_eq!(opponent.action_count().unwrap(), size);
            let mut last = opponent.fork().unwrap();
            for _ in 1..size / 2 {
                pick_first_card(&mut last);
            }
            vec![
                ("active-sacrifice".into(), active),
                ("opponent-sacrifice".into(), opponent),
                ("commit-sacrifices".into(), last),
            ]
        }
        "garnet-saga-subset-selection" => {
            let attack = combat(root, false).unwrap();
            let select = advance_to(
                follow(&attack, &[("attack", 0)]),
                ActionSpaceKind::LookAndSelect,
            );
            assert_eq!(select.action_count().unwrap(), size + 1);
            let mut last = select.fork().unwrap();
            for _ in 1..size {
                pick_first_card(&mut last);
            }
            assert_eq!(last.action_count().unwrap(), 2);
            vec![
                ("saga-selection".into(), select),
                ("remove-lore".into(), last),
            ]
        }
        "opera-love-song-exile-grants-and-end-steps" => {
            let mut env = root.fork().unwrap();
            for _ in 0..size / 2 {
                let offered = actions(&mut env);
                let game = env.fixture_game_mut();
                let song = offered
                    .iter()
                    .position(|action| {
                        matches!(action, Action::CastSpell { object, .. }
                        if game.state[*object].name == "Opera Love Song")
                    })
                    .expect("another Opera Love Song in hand");
                env.step(song as i64).unwrap();
                env = settle(env);
            }
            let mut main = until(&env, |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
                    && env.current_agent_index() == Some(0)
            });
            assert_eq!(
                main.fixture_game_mut().state.cast_permissions.grants.len(),
                size
            );
            assert_eq!(
                actions(&mut main)
                    .iter()
                    .filter(|a| matches!(a, Action::CastSpell { .. }))
                    .count(),
                size
            );
            let game = main.fixture_game_mut();
            let untapped = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| {
                    p.controller == PlayerId(0)
                        && !p.tapped
                        && game.state[p.object].name == "Mountain"
                })
                .count();
            assert_eq!(
                untapped, size,
                "Mountains available to pay for the exiled cards"
            );

            let before_end = follow(&main, &[("resolve", 0)]);
            let mut end = follow(&before_end, &[("resolve", 0)]);
            assert_eq!(
                end.fixture_game_mut().state.turn.current_step_kind(),
                StepKind::End
            );
            assert!(end
                .fixture_game_mut()
                .state
                .cast_permissions
                .grants
                .is_empty());
            vec![
                ("postcombat-grants".into(), main),
                ("before-expiry".into(), before_end),
                ("expired".into(), end),
            ]
        }
        "vivi-high-power-payment" => {
            let combination = activate(root, "Vivi Ornitier", 0);
            assert!(combination.action_count().unwrap() > 1);
            vec![("combination".into(), combination)]
        }
        "yshtola-end-steps-and-genji-combats" => {
            let attack = combat(root, false).expect("the gloved Ogre attacks");
            let blink = until(root, |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == StepKind::End
                    && env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            assert!(blink.action_count().unwrap() >= size + 2);
            vec![("attack".into(), attack), ("blink-target".into(), blink)]
        }
        "balthier-fran-vehicles-and-crew" => {
            let crew = activate(root, "Cargo Ship", 1);
            assert!(crew.action_count().unwrap() > 1);
            // Balthier and Fran crews one Vehicle; the rest stay vehicles.
            let mut crewed = crew.fork().unwrap();
            while crewed.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                let offered = actions(&mut crewed);
                let game = crewed.fixture_game_mut();
                let index = offered
                    .iter()
                    .position(|action| {
                        matches!(action, Action::SelectCard { object, .. }
                            if game.state[*object].name == "Balthier and Fran")
                    })
                    .unwrap_or(offered.len() - 1);
                crewed.step(index as i64).unwrap();
            }
            let attack = combat(&settle(crewed), false).expect("the crewed Vehicle attacks");
            vec![("crew".into(), crew), ("attack".into(), attack)]
        }
        "cargo-freya-restricted-mana-pricing" => {
            let equip = activate(root, "Genji Glove", 0);
            vec![("equip".into(), equip)]
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            let mut attack = combat(root, false).expect("legends attack");
            while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let index = super::first_action(&mut attack, "attack").unwrap_or(0);
                attack.step(index as i64).unwrap();
            }
            let postcombat = until(&attack, |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
                    && env.action_space_kind() == Some(ActionSpaceKind::Priority)
                    && env.current_agent_index() == Some(0)
            });
            vec![("postcombat".into(), postcombat)]
        }
        _ => unreachable!(),
    };
    points.extend(following);
    points
}

fn pick_first_card(env: &mut Env) {
    let index = actions(env)
        .iter()
        .position(|a| matches!(a, Action::SelectCard { .. }))
        .unwrap();
    env.step(index as i64).unwrap();
}

/// The offer activating ability `ability` of a permanent named `name`.
fn offer(env: &mut Env, name: &str, ability: usize) -> Option<usize> {
    let offered = actions(env);
    let game = env.fixture_game_mut();
    offered.iter().position(|action| {
        matches!(action, Action::ActivateAbility { permanent, ability_index, .. }
            if *ability_index == ability
                && game.state[game.state.permanents[*permanent].as_ref().unwrap().object].name
                    == name)
    })
}

/// The decision after activating ability `ability` of a permanent named `name`.
pub(super) fn activate(root: &Env, name: &str, ability: usize) -> Env {
    let mut env = root.fork().unwrap();
    let index = offer(&mut env, name, ability)
        .unwrap_or_else(|| panic!("{name} offers no ability {ability}"));
    env.step(index as i64).unwrap();
    env
}

/// Pass and take first continuations until `reached`, within this turn.
fn until(root: &Env, mut reached: impl FnMut(&mut Env) -> bool) -> Env {
    let mut env = root.fork().unwrap();
    for _ in 0..1024 {
        assert!(!env.is_game_over(), "game ended before the checkpoint");
        if reached(&mut env) {
            return env;
        }
        let next = super::first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("missed the checkpoint");
}
