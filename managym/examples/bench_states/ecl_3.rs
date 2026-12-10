//! Lorwyn Eclipsed third cohort: mass copies, trigger doubling, granted
//! convoke, unbounded targets and kindred Command mode pairs.
use super::{
    advance_to, before_resolution, msh::permanent, msh_connive::cast, Action, ActionSpaceKind, Env,
    Recipe, Seat, State,
};
use managym::state::mana::Mana;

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
        "morningtide-targets",
        "Morningtide's Light picks any number of 2N creatures one at a time",
    ),
    State::new(
        "trystans-command-targets",
        "Trystan's Command declares mode pairs over N Llanowar Elves, N enchantments and N graveyard cards",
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
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let mana = match recipe.state.as_str() {
        "mirrorform-fanout" => "4UU",
        "twinflame-doubling" => "1R",
        "eirdu-convoke" => "R",
        "morningtide-targets" => "3W",
        "trystans-command-targets" => "4GB",
        _ => unreachable!(),
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(mana), None);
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
            points.push(("resolution".into(), env));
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
        _ => unreachable!(),
    }
    points
}
