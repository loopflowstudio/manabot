// Compare ordered decision labels, actions and results across engine revisions.
mod curated;

use managym::agent::env::Env;
use managym::state::player::{GameSetup, PlayerConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};

const LANDS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];

fn permission_deck() -> GameSetup {
    let spells = [
        "Think Twice",
        "Recoup",
        "Brine Comber",
        "Iroh, Grand Lotus",
        "Quilled Greatwurm",
        "Dwarven Reinforcements",
        "Twinmaw Stormbrood",
        "Prudent Fateseer",
        "Airbending Lesson",
        "Reckless Impulse",
        "Chandra, Dressed to Kill",
        "Chandra, Flameshaper",
        "Hama, the Bloodbender",
        "Azula, Cunning Usurper",
        "Null Summoner",
        "Vizier of the Menagerie",
        "Cemetery Illuminator",
        "Jacob Hauken, Inspector",
        "Tinybones, Bauble Burglar",
        "Grolnok, the Omnivore",
        "Muldrotha, the Gravetide",
        "Omniscience",
        "Omnipresence",
        "Gandalf, Goblins' Bane",
        "Lightning Bolt",
        "Firebending Lesson",
    ];
    let mut players = curated::setup(false);
    players.players[0] = PlayerConfig::new(
        "permissions",
        LANDS
            .into_iter()
            .map(|name| (name.to_owned(), 5))
            .chain(spells.into_iter().map(|name| (name.to_owned(), 2)))
            .collect(),
    );
    players
}

fn main() {
    let mut args = std::env::args().skip(1);
    let suite = args.next().expect("curated or permissions");
    let start = args.next().map_or(0, |value| value.parse().unwrap());
    let end = args.next().map_or(500, |value| value.parse().unwrap());
    let is_curated = suite == "curated";
    let setup = if is_curated {
        curated::setup(false)
    } else {
        assert_eq!(suite, "permissions");
        permission_deck()
    };
    let mut output = BufWriter::new(std::io::stdout().lock());
    let mut route_offers = BTreeMap::new();
    for seed in start..end {
        let mut env = Env::new(seed, true, false);
        let mut observation = env.reset(setup.clone()).unwrap().0;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut placed_lands = false;
        let mut steps = 0;
        while !env.is_game_over() && steps < 2_000 {
            let opening = observation.turn.turn_number == 0;
            // Give the permission deck a land of each color at the first
            // priority phase so it can reach its expensive enablers.
            if !is_curated && !opening && !placed_lands {
                for land in LANDS {
                    env.scenario_force_battlefield(0, land, true).unwrap();
                }
                observation = env.scenario_refresh().unwrap();
                placed_lands = true;
            }
            let surface = env.decision_surface().unwrap();
            let frame = surface.projection();
            let count = env.action_count().unwrap();
            assert_eq!(count, frame.offers.len());
            let labels: Vec<_> = frame.offers.iter().map(|offer| &offer.label).collect();
            if !is_curated {
                for code in observation
                    .action_space
                    .actions
                    .iter()
                    .filter_map(|row| row.play_route)
                {
                    *route_offers.entry(code).or_insert(0u64) += 1;
                }
            }
            let choice = if !is_curated && opening {
                0
            } else {
                rng.gen_range(0..count)
            };
            writeln!(
                output,
                "{}",
                json!([seed, steps, frame.actor, count, choice, labels])
            )
            .unwrap();
            observation = env.step(choice as i64).unwrap().0;
            steps += 1;
        }
        writeln!(
            output,
            "{}",
            json!([seed, steps, env.is_game_over(), env.winner_index()])
        )
        .unwrap();
    }
    if !is_curated {
        eprintln!("offered route codes: {route_offers:?}");
    }
}
