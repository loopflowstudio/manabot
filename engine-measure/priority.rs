    if let Some(pool) = args.get(4) {
        use managym::state::mana::{Mana, ManaPool};
        let game = root.fixture_game_mut();
        game.state.players[0].mana_pool = ManaPool::default();
        game.state.players[0].mana_pool.add(&Mana::parse(pool), None);
        game.scenario_refresh_priority().unwrap();
        let offered = &game.action_space().unwrap().actions;
        let offers_digest = blake3::hash(&serde_json::to_vec(offered).unwrap());
        let hammers = offered.iter().filter(|a| matches!(a, Action::ActivateAbility { permanent, .. }
            if game.state[game.state.permanents[*permanent].as_ref().unwrap().object].name == "Colossus Hammer")).count();
        for _ in 0..repeats {
            game.scenario_refresh_priority().unwrap();
            std::hint::black_box(game.action_space().unwrap());
        }
        assert_eq!(offers_digest, blake3::hash(&serde_json::to_vec(&game.action_space().unwrap().actions).unwrap()));
        println!("{}", json!({"card":args[1], "size":size, "pool":pool, "repeats":repeats,
            "hammers":hammers, "actions":game.action_space().unwrap().actions.len(),
            "offers_digest":offers_digest.to_hex().as_str()}));
        return;
    }
