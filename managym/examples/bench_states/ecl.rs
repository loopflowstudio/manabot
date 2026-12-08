//! Lorwyn Eclipsed cost choices, counter removal and Vivid.
use super::{
    advance_to, before_resolution, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, Recipe, Seat, State,
    Target,
};
use managym::state::mana::Mana;

const MORCANT: &str = "High Perfect Morcant";
const RHYS: &str = "Rhys, the Evermore";
const PRISM: &str = "Prismabasher";

pub(super) const STATES: &[State] = &[
    State::new("morcant-elves", "Morcant enters beside N Elf tokens and N opposing Ogres (N >= 2); blight, tap three Elves, then proliferate"),
    State::new("rhys-counters", "Rhys removes N counters from one Giant, choosing the kind after each removal"),
    State::new("prismabasher-targets", "Prismabasher selects five targets on a five-color board with N additional Ogres"),
    State::new("vivid-hand-prices", "Price N Vivid spells beside N colorful permanents, Squawkroaster and an attached Eaten by Piranhas"),
    State::new("blight-behold-costs", "Blight or behold among N Changelings on the battlefield and N Kindred cards in hand (N >= 2)"),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "morcant-elves" => {
            assert!(n >= 2, "opposing blight must offer a choice");
            seat.cycle(&["token.elf_2_2_bg"], n);
            seat.add("Morcant's Eyes", 1);
            seat.hand.push(MORCANT.into());
            opponent.add("Gray Ogre", n);
        }
        "rhys-counters" => {
            seat.add(RHYS, 1);
            seat.add("Hill Giant", 1);
        }
        "prismabasher-targets" => {
            seat.cycle(
                &[
                    "Savannah Lions",
                    "Fog Bank",
                    "Vampire Nighthawk",
                    "Hill Giant",
                ],
                4,
            );
            seat.add("Gray Ogre", n);
            seat.hand.push(PRISM.into());
        }
        "vivid-hand-prices" => {
            seat.cycle(
                &[
                    "Squawkroaster",
                    "Kithkeeper",
                    "Changeling Wayfinder",
                    "token.shapeshifter_1_1_changeling",
                ],
                n,
            );
            seat.add("Gray Ogre", 1);
            seat.add("Eaten by Piranhas", 1);
            seat.hand.extend(
                ["Rime Chill", "Wildvine Pummeler"]
                    .into_iter()
                    .cycle()
                    .take(n)
                    .map(String::from),
            );
        }
        "blight-behold-costs" => {
            assert!(n >= 2, "blight payment must offer a choice");
            seat.add("Changeling Wayfinder", n);
            seat.hand.extend(
                ["Crib Swap", "Nameless Inversion"]
                    .into_iter()
                    .cycle()
                    .take(n)
                    .map(String::from),
            );
            seat.hand.extend(
                [
                    "Pyrrhic Strike",
                    "Bogslither's Embrace",
                    "Wild Unraveling",
                    "Cinder Strike",
                    "Silvergill Mentor",
                    "Kinsbaile Aspirant",
                    "Soulbright Seeker",
                ]
                .map(String::from),
            );
        }
        _ => unreachable!(),
    }
    // Both seats retain a response, even after paying for the featured spell.
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let pool = match recipe.state.as_str() {
        "rhys-counters" => {
            // No pair of these kinds annihilates. Vary both the number of
            // choices and the number of visits up to sixteen distinct kinds.
            use CounterKind::*;
            let kinds = [
                Fire, Quest, Conqueror, Loyalty, Defense, Lore, Age, Ice, Charge, Plan, Page, Soul,
                Bait, Stash, Revival, Wish,
            ];
            let id = permanent(env, "Hill Giant");
            let giant = env.fixture_game_mut().state.permanents[id]
                .as_mut()
                .unwrap();
            for kind in kinds.into_iter().cycle().take(recipe.size) {
                giant.change_counters(kind, 1);
            }
            "W"
        }
        "vivid-hand-prices" => {
            let ogre = permanent(env, "Gray Ogre");
            let aura = permanent(env, "Eaten by Piranhas");
            let state = &mut env.fixture_game_mut().state;
            let host = state.permanents[ogre].as_ref().unwrap().object;
            state.permanents[aura].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(host));
            "6UUUGGG"
        }
        "morcant-elves" => "2BG",
        "prismabasher-targets" => "4GG",
        "blight-behold-costs" => "4WWUUBBRRGG",
        _ => unreachable!(),
    };
    let state = &mut *env.fixture_game_mut().state;
    // Distinct counter counts keep the expanding battlefield choice pools visible.
    let creatures: Vec<_> = state
        .permanents
        .iter()
        .flatten()
        .filter(|p| {
            matches!(
                state[p.object].name.as_str(),
                "Elf Token" | "Gray Ogre" | "Changeling Wayfinder"
            )
        })
        .map(|p| state.permanent_of(p.object).unwrap())
        .collect();
    for (i, id) in creatures.into_iter().enumerate() {
        state.permanents[id]
            .as_mut()
            .unwrap()
            .change_counters(CounterKind::Fire, i as i32 + 1);
    }
    state.players[0].mana_pool.add(&Mana::parse(pool), None);
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "morcant-elves" => {
            cast(&mut env, MORCANT);
            env = advance_to(env, ActionSpaceKind::LookAndSelect);
            assert_eq!(env.current_agent_index().unwrap(), 1);
            points.push(("opponent-blight".into(), env.fork().unwrap()));
            env = settle(env);
            points.push(("before-activation".into(), env.fork().unwrap()));
            hob::choose_named(&mut env, MORCANT);
            for pick in 1..=3 {
                points.push((format!("tap-{pick}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            points.push(("proliferate".into(), env.fork().unwrap()));
            assert_eq!(env.action_count().unwrap(), 2 * recipe.size + 1);
            for _ in 1..2 * recipe.size {
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            assert_eq!(env.action_count().unwrap(), 2);
            points.push(("last-proliferate".into(), env));
        }
        "rhys-counters" => {
            let giant = permanent(&mut env, "Hill Giant");
            hob::choose_named(&mut env, RHYS);
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant),
            );
            env = advance_to(env, ActionSpaceKind::Modal);
            for left in (1..=recipe.size).rev() {
                if left == recipe.size {
                    points.push(("first-removal".into(), env.fork().unwrap()));
                }
                if left == 1 {
                    points.push(("last-removal".into(), env.fork().unwrap()));
                }
                choose(&mut env, |a| {
                    matches!(a, Action::ChooseMode { mode: 0, .. })
                });
            }
            assert!(!env.fixture_game_mut().state.permanents[giant]
                .as_ref()
                .unwrap()
                .has_counters());
        }
        "prismabasher-targets" => {
            cast(&mut env, PRISM);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            for pick in 1..=5 {
                points.push((format!("target-{pick}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "blight-behold-costs" => {
            cast(&mut env, "Cinder Strike");
            choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            assert_eq!(
                env.action_space_kind(),
                Some(ActionSpaceKind::LookAndSelect)
            );
            points.push(("blight".into(), env));
            let mut behold = root.fork().unwrap();
            cast(&mut behold, "Silvergill Mentor");
            behold = advance_to(behold, ActionSpaceKind::LookAndSelect);
            points.push(("behold".into(), behold));
        }
        "vivid-hand-prices" => {
            // Hold hand width fixed on the same layered board to separate the
            // cost of extra permanents from pricing every extra spell.
            env.scenario_clear_hand(0).unwrap();
            for name in ["Lightning Bolt", "Rime Chill", "Wildvine Pummeler"]
                .into_iter()
                .take(1 + recipe.size.min(2))
            {
                env.scenario_force_card_in_hand(0, name).unwrap();
            }
            env.scenario_refresh().unwrap();
            points.push(("fixed-hand".into(), env));
        }
        _ => unreachable!(),
    }
    points
}
