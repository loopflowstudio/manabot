//! Compare strict and isolated vector writers on the seeded games from bench_steps.
//! The strict-frame control explicitly requests the same diagnostic JSON before stepping.
//! All modes consume the same native observations and digest the choices and winners.
#[allow(dead_code)]
mod curated;

use managym::agent::{
    observation::Observation, player_policy::PlayerPolicy, vector_env::VectorEnv,
};
use managym::infra::profiler::InfoValue;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "isolated".into());
    assert!(matches!(
        mode.as_str(),
        "isolated" | "strict" | "strict-frame"
    ));
    let mut digest = 0u64;
    let mut steps = 0usize;
    let mut capped = 0;
    let start = Instant::now();
    for seed in 0..512 {
        let mut vector = VectorEnv::new(1, seed, true, [PlayerPolicy::Agent; 2]);
        let opening = vector.reset_all(curated::setup(false)).unwrap();
        let count = AtomicUsize::new(opening[0].0.action_space.actions.len());
        drop(opening);
        let done = AtomicBool::new(false);
        let write = |_: usize, obs: &Observation, _: f64, terminated: bool, truncated: bool| {
            count.store(obs.action_space.actions.len(), Relaxed);
            done.store(terminated || truncated, Relaxed);
            Ok(())
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut winner = 2;
        for _ in 0..2000 {
            let offers = count.load(Relaxed);
            let choice = rng.gen_range(0..offers);
            let action = [choice as i64];
            let infos = if mode == "isolated" {
                vector.step_isolated_with_writer(&action, &[true], false, write)
            } else {
                if mode == "strict-frame" {
                    std::hint::black_box(
                        vector.semantic_decision_frames_json(Some(&[true])).unwrap(),
                    );
                }
                vector
                    .step_with_writer(&action, Some(&[true]), write)
                    .map(|(infos, _)| infos)
            }
            .unwrap();
            assert!(!infos[0].contains_key("game_error"), "{:?}", infos[0]);
            digest = digest
                .wrapping_mul(31)
                .wrapping_add((offers * 7 + choice) as u64);
            steps += 1;
            if done.load(Relaxed) {
                if let Some(InfoValue::Int(index)) = infos[0].get("winner_index") {
                    winner = *index as u64;
                }
                break;
            }
        }
        capped += usize::from(!done.load(Relaxed));
        digest = digest.wrapping_mul(31).wrapping_add(winner);
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": mode, "games": 512, "steps": steps, "capped": capped,
            "digest": digest, "elapsed_s": start.elapsed().as_secs_f64()
        })
    );
}
