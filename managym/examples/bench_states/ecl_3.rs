//! Lorwyn Eclipsed third cohort: mass copies, trigger doubling, granted
//! convoke/persist, dynamic entry anthems, dynamic modal mana, unbounded
//! targets and kindred Command mode pairs.
use super::{
    actions, advance_to, before_resolution, msh::permanent, msh_connive::cast, settle, Action,
    ActionSpaceKind, Env, Recipe, Seat, State,
};
use managym::{flow::zones::TransformCause, state::mana::Mana};

pub(super) const STATES: &[State] = &[
    State::new(
        "mirrorform-fanout",
        "Mirrorform turns Kinbinding, N Gray Ogres and N Wind Drakes into Deepway Navigator; layer records and static lords grow together",
    ),
    State::new(
        "twinflame-doubling",
        "Ashling, Rekindled enters beside N Twinflame Travelers; N+1 optional loots are ordered and resolved",
    ),
    State::new(
        "eirdu-convoke",
        "Eirdu, Carrier of Dawn grants convoke over N untapped Gray Ogres and Savannah Lions to creature spells in hand",
    ),
    State::new(
        "isilu-persist",
        "Isilu, Carrier of Twilight grants persist to N nontoken creatures facing Day of Judgment; wrath queues N simultaneous persist triggers",
    ),
    State::new(
        "kinbinding-entries",
        "Kinbinding over N creatures that entered this turn and N already on the battlefield; dynamic entry-count anthem layer recomputation",
    ),
    State::new(
        "morningtide-targets",
        "Morningtide's Light picks any number of 2N creatures one at a time",
    ),
    State::new(
        "trystans-command-targets",
        "Trystan's Command declares mode pairs over N Llanowar Elves, N enchantments and N graveyard cards",
    ),
    State::new(
        "brigid-modal-mana",
        "Brigid, Doun's Mind beside N creatures and 5 shocklands funding expensive spells via dynamic modal mana",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "mirrorform-fanout" => {
            seat.add("Deepway Navigator", 1);
            seat.add("Kinbinding", 1);
            seat.add("Gray Ogre", n);
            seat.add("Wind Drake", n);
            seat.hand.push("Mirrorform".into());
        }
        "twinflame-doubling" => {
            seat.add("Twinflame Travelers", n);
            seat.hand.push("Ashling, Rekindled".into());
        }
        "eirdu-convoke" => {
            seat.add("Eirdu, Carrier of Dawn", 1);
            seat.cycle(&["Gray Ogre", "Savannah Lions"], n);
            seat.hand
                .extend(["Hill Giant", "Savannah Lions"].map(String::from));
        }
        "isilu-persist" => {
            seat.add("Eirdu, Carrier of Dawn", 1);
            seat.cycle(&["Gray Ogre", "Savannah Lions"], n);
            seat.hand.push("Day of Judgment".into());
        }
        "kinbinding-entries" => {
            seat.add("Kinbinding", 1);
            seat.add("Gray Ogre", n);
            seat.entered
                .extend(std::iter::repeat_n("Savannah Lions".into(), n));
            seat.hand.push("Savannah Lions".into());
        }
        "morningtide-targets" => {
            seat.add("Gray Ogre", n);
            opponent.add("Gray Ogre", n);
            seat.hand.push("Morningtide's Light".into());
        }
        "trystans-command-targets" => {
            seat.add("Llanowar Elves", n);
            opponent.add("Kinbinding", n);
            seat.graveyard = vec!["Llanowar Elves".into(); n];
            seat.hand.push("Trystan's Command".into());
        }
        "brigid-modal-mana" => {
            seat.add("Brigid, Clachan's Heart", 1);
            seat.cycle(&["Gray Ogre", "Savannah Lions"], n);
            for land in [
                "Blood Crypt",
                "Hallowed Fountain",
                "Overgrown Tomb",
                "Steam Vents",
                "Temple Garden",
            ] {
                seat.add(land, 1);
            }
            seat.hand
                .extend(["Hill Giant", "Mirrorform", "Morningtide's Light"].map(String::from));
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "isilu-persist" => {
            let eirdu = permanent(env, "Eirdu, Carrier of Dawn");
            env.fixture_game_mut()
                .transform_permanent(eirdu, TransformCause::Instruction);
        }
        "brigid-modal-mana" => {
            let brigid = permanent(env, "Brigid, Clachan's Heart");
            env.fixture_game_mut()
                .transform_permanent(brigid, TransformCause::Instruction);
        }
        _ => {}
    }
    let mana = match recipe.state.as_str() {
        "mirrorform-fanout" => "4UU",
        "twinflame-doubling" => "1R",
        "eirdu-convoke" => "R",
        "isilu-persist" => "2WW",
        "kinbinding-entries" => "W",
        "morningtide-targets" => "3W",
        "trystans-command-targets" => "4GB",
        "brigid-modal-mana" => "",
        _ => unreachable!(),
    };
    if !mana.is_empty() {
        env.fixture_game_mut().state.players[0]
            .mana_pool
            .add(&Mana::parse(mana), None);
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let target = |env: &mut Env| {
        super::msh::choose(env, |a| matches!(a, Action::ChooseTarget { .. }));
    };
    match recipe.state.as_str() {
        "mirrorform-fanout" => {
            let navigator = permanent(&mut env, "Deepway Navigator");
            cast(&mut env, "Mirrorform");
            super::msh::choose(&mut env, |a| {
                matches!(a, Action::ChooseTarget { target: super::Target::Permanent(id), .. } if *id == navigator)
            });
            env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            env = settle(env);
            points.push(("after-resolution".into(), env));
        }
        "twinflame-doubling" => {
            cast(&mut env, "Ashling, Rekindled");
            env = advance_to(env, ActionSpaceKind::OrderTriggers);
            points.push(("order-triggers".into(), env));
        }
        "eirdu-convoke" => {
            cast(&mut env, "Hill Giant");
            points.push(("payment".into(), env));
        }
        "isilu-persist" => {
            cast(&mut env, "Day of Judgment");
            env = before_resolution(env, false);
            points.push(("wrath-resolve".into(), env.fork().unwrap()));
            let pass = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .expect("pass priority to resolve Day of Judgment");
            env.step(pass as i64).unwrap();
            if env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers) {
                points.push(("order-persist".into(), env));
            }
        }
        "kinbinding-entries" => {
            cast(&mut env, "Savannah Lions");
            env = before_resolution(env, false);
            points.push(("entry-resolve".into(), env));
        }
        "morningtide-targets" => {
            cast(&mut env, "Morningtide's Light");
            for pick in 1..=recipe.size {
                target(&mut env);
                if pick == 1 {
                    points.push(("next-target".into(), env.fork().unwrap()));
                }
            }
            points.push(("last-target".into(), env));
        }
        "trystans-command-targets" => {
            cast(&mut env, "Trystan's Command");
            points.push(("first-mode".into(), env.fork().unwrap()));
            super::msh::choose(&mut env, |a| matches!(a, Action::ChooseMode { .. }));
            points.push(("second-mode".into(), env));
        }
        "brigid-modal-mana" => {
            cast(&mut env, "Mirrorform");
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                target(&mut env);
            }
            points.push(("payment".into(), env));
        }
        _ => unreachable!(),
    }
    points
}
