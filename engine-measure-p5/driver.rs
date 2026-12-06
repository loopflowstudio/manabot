fn main() {
    let args: Vec<_> = std::env::args().collect();
    let size: usize = args[2].parse().unwrap();
    let repeats: usize = args[3].parse().unwrap();
    let mut recipe = recipe("cloud-equip-discount", size);
    let cloud = "Cloud, Planet's Champion";
    if args[1] == "yargle" {
        *recipe.seats[0].battlefield.iter_mut().find(|name| *name == cloud).unwrap() =
            "Yargle, Glutton of Urborg".into();
    }
    let mut root = build(&recipe);
    if args[1] == "undiscounted" {
        use managym::state::card::StaticAbility;
        let game = root.fixture_game_mut();
        let id = *game.state.zones.battlefield_objects(PlayerId(0)).iter()
            .find(|&&id| game.state[id].name == cloud).unwrap();
        let statics = &mut game.state[id].statics;
        let count = statics.len();
        statics.retain(|s| !matches!(s, StaticAbility::CostModification(_)));
        assert_eq!(statics.len() + 1, count);
        root.scenario_refresh().unwrap();
    }
    let (_, env) = fin_equipment::checkpoints(&recipe, &root).pop().unwrap();
    let mut expected = None;
    for _ in 0..repeats {
        let mut branch = env.fork().unwrap();
        let result = branch.flat_mc_scores(4, 1, 23, 4).unwrap();
        let digest = blake3::hash(&serde_json::to_vec(&result.scores).unwrap());
        assert_eq!(result.simulations, 4 * (size + 1) as u64);
        if let Some(expected) = expected {
            assert_eq!(digest, expected);
        } else {
            println!("{}", json!({"card":args[1],"size":size,"repeats":repeats,
                "actions":result.scores.len(),"simulations":result.simulations,"cap_hits":result.cap_hits,
                "score_digest":digest.to_hex().as_str()}));
            expected = Some(digest);
        }
    }
}
