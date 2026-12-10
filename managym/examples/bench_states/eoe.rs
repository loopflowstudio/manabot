use super::{
    advance_to, before_resolution, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    ZoneType,
};
use managym::{
    flow::cast_permission::PlayRoute,
    state::{mana::Mana, player::ManaPayment},
};

const WARP: [&str; 3] = ["Knight Luminary", "Bygone Colossus", "Eusocial Engineering"];
const SHIP: &str = "Uthros Scanship";
const ELEVATOR: &str = "The Eternity Elevator";
const UTHROS: &str = "Uthros, Titanic Godcore";

pub(super) const STATES: &[State] = &[
    State::new(
        "eoe-routes",
        "Tannuk grants overlapping routes across a mixed hand",
    ),
    State::new(
        "eoe-warp",
        "Warp N permanents and order their delayed triggers",
    ),
    State::new(
        "eoe-station",
        "Choose Station contributors with scaled artifacts and charged Planets",
    ),
    State::new(
        "eoe-second",
        "Second spell with Zenith, Terrasymbiosis and Station Monitors",
    ),
    State::new(
        "eoe-targets",
        "Exile charged Spacecraft or choose creatures for Weftblade",
    ),
    State::new(
        "eoe-names",
        "Scroll and Colossus with repeated and distinct land names",
    ),
    State::new(
        "eoe-loot",
        "Station contributors and Scanship private discard among distinct cards",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let s = &mut seats[0];
    match name {
        "eoe-routes" => {
            s.add("Tannuk, Steadfast Second", 1);
            s.hand.extend(
                ["Bygone Colossus", "Gray Ogre", "Wedgelight Rammer"]
                    .into_iter()
                    .cycle()
                    .take(n)
                    .map(String::from),
            );
        }
        "eoe-warp" => {
            s.hand
                .extend(WARP.into_iter().cycle().take(n).map(String::from));
            s.add("Plains", 4);
        }
        "eoe-station" => {
            s.add(ELEVATOR, 1);
            s.add(UTHROS, 1);
            s.add("Wedgelight Rammer", n);
            s.cycle(&["token.robot_2_2"], n);
            s.hand.push("Drill Too Deep".into());
        }
        "eoe-second" => {
            s.add("Cosmogrand Zenith", 1);
            s.add("Terrasymbiosis", 1);
            s.add("Doubling Season", 1);
            s.add("Station Monitor", n);
            s.hand.extend(["Gray Ogre", "Gray Ogre"].map(String::from));
        }
        "eoe-targets" => {
            s.add(SHIP, n);
            s.hand
                .extend(["Beyond the Quiet", "Weftblade Enhancer"].map(String::from));
        }
        "eoe-names" => {
            s.add("All-Fates Scroll", 1);
            s.add("Forest", n / 2);
            for land in
                hob::distinct_cards(n.div_ceil(2), |c| c.types.is_land() && c.name != "Forest")
            {
                s.add(&land, 1);
            }
            s.hand.push("Fungal Colossus".into());
        }
        "eoe-loot" => {
            s.add(SHIP, 1);
            s.add("Starfighter Pilot", n / 2);
            s.add("Mechan Navigator", n.div_ceil(2));
            s.hand.push(SHIP.into());
            s.hand.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    game.mana_payment[0] = ManaPayment::Auto;
    let pool = if recipe.state == "eoe-warp" {
        "WWWGGG".repeat(recipe.size)
    } else {
        "WWWWUUUUBBBBRRRRGGGG".into()
    };
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
    let state = &mut *game.state;
    for (i, p) in state.permanents.iter_mut().flatten().enumerate() {
        let name = &state.objects[p.object.slot()].name;
        let charge = match name.as_str() {
            SHIP if recipe.state == "eoe-targets" => 8,
            ELEVATOR => 19,
            UTHROS => 11,
            _ => 0,
        };
        if charge > 0 {
            p.change_counters(CounterKind::Charge, charge);
        }
        if matches!(
            name.as_str(),
            SHIP | "Robot Token" | "Starfighter Pilot" | "Mechan Navigator"
        ) {
            p.change_counters(CounterKind::PlusOnePlusOne, i as i32 + 1);
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "eoe-routes" => cast(&mut env, "Bygone Colossus"),
        "eoe-warp" => {
            for name in WARP.into_iter().cycle().take(recipe.size) {
                let game = env.fixture_game_mut();
                let id = *game
                    .state
                    .zones
                    .zone_objects(ZoneType::Hand, PlayerId(0))
                    .iter()
                    .find(|&&id| game.state[id].name == name)
                    .unwrap();
                choose(
                    &mut env,
                    |a| matches!(a,Action::CastSpell{object,route:Some(PlayRoute::SelfCard(_)),..} if *object == id),
                );
                env = settle(env);
            }
            assert_eq!(
                env.fixture_game_mut().state.delayed_triggers.len(),
                recipe.size
            );
            env = until(env, "delayed triggers", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
                    || !e.fixture_game_mut().state.stack_objects.is_empty()
            });
            points.push(("end-step".into(), env.fork().unwrap()));
            env = until(env, "later-turn recast", |e| {
                let offers = super::actions(e);
                let g = e.fixture_game_mut();
                offers.iter().any(|a| matches!(a,Action::CastSpell{object,..} if g.state.zones.zone_objects(ZoneType::Exile,PlayerId(0)).contains(*object)))
            });
        }
        "eoe-station" => {
            let mut drill = root.fork().unwrap();
            cast(&mut drill, "Drill Too Deep");
            points.push(("drill".into(), drill));
            let id = permanent(&mut env, UTHROS);
            choose(
                &mut env,
                |a| matches!(a,Action::ActivateAbility{permanent,ability_index:1,..} if *permanent==id),
            );
            points.push(("contribute".into(), env.fork().unwrap()));
            if super::actions(&mut env)
                .iter()
                .any(|a| matches!(a, Action::SelectCard { .. }))
            {
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            env = settle(env);
            assert!(
                env.fixture_game_mut().state.permanents[id]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Charge)
                    >= 12
            );
        }
        "eoe-second" => {
            cast(&mut env, "Gray Ogre");
            env = settle(env);
            cast(&mut env, "Gray Ogre");
            points.push(("second-spell".into(), env.fork().unwrap()));
            env = advance_to(env, ActionSpaceKind::Modal);
            choose(&mut env, |a| {
                matches!(a, Action::ChooseMode { mode: 1, .. })
            });
            env = advance_to(env, ActionSpaceKind::PayOrNot);
        }
        "eoe-targets" => {
            let mut quiet = root.fork().unwrap();
            cast(&mut quiet, "Beyond the Quiet");
            points.push(("exile".into(), before_resolution(quiet, false)));
            cast(&mut env, "Weftblade Enhancer");
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
        }
        "eoe-names" => {
            let mut colossus = root.fork().unwrap();
            cast(&mut colossus, "Fungal Colossus");
            points.push(("colossus".into(), colossus));
            let id = permanent(&mut env, "All-Fates Scroll");
            choose(
                &mut env,
                |a| matches!(a,Action::ActivateAbility{permanent,ability_index:1,..} if *permanent==id),
            );
            env = before_resolution(env, false);
        }
        "eoe-loot" => {
            let mut station = root.fork().unwrap();
            hob::choose_named(&mut station, SHIP);
            points.push(("contribute".into(), station.fork().unwrap()));
            let pilot = permanent(&mut station, "Mechan Navigator");
            let object = station.fixture_game_mut().state.permanents[pilot]
                .as_ref()
                .unwrap()
                .object;
            choose(
                &mut station,
                |a| matches!(a, Action::SelectCard {object: id, ..} if *id == object),
            );
            points.push((
                "navigator-loot".into(),
                advance_to(station, ActionSpaceKind::Discard),
            ));
            cast(&mut env, SHIP);
            env = advance_to(env, ActionSpaceKind::Discard);
        }
        _ => unreachable!(),
    }
    points.push(("continuation".into(), env));
    points
}
