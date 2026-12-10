//! Final Fantasy batch 5 (history, queries, multi-source damage and trigger doubling) stress boards.
use super::{
    actions, advance_to, before_resolution, combat, first_action, follow, settle, Action,
    ActionSpaceKind, AttachmentTarget, Env, PlayerId, Recipe, Seat, State, Target,
};
use managym::{
    flow::turn::StepKind,
    state::{
        effect::{EffectDuration, Modification},
        game_object::PermanentId,
        mana::Mana,
    },
};

pub(super) const STATES: &[State] = &[
    State::new(
        "cloud-equipment-triggers",
        "Cloud, Midgar Mercenary wearing N Goldvein Picks attacks for 2N combat-damage triggers and dies to Day of Judgment under LKI",
    ),
    State::new(
        "ether-mana-search",
        "N untapped Ethers (exile-self mana with delayed copy trigger) beside lands and spells, plus N/2 active SpellCast delayed triggers",
    ),
    State::new(
        "cid-artificer-layers",
        "Cid, Timeless Artificer beside N Hero tokens and N graveyard Cids, cycling another Cid and playing a land",
    ),
    State::new(
        "fin-live-count-statics",
        "Snow Villiers (on board, hand, graveyard), Xande, Adelbert Steiner, Gaelicat, Scorpion Sentinel and Gigantoad across N Equipment and N graveyard instants",
    ),
    State::new(
        "bartz-bird-damage",
        "Bartz and Boko enters beside N Birds and Gratuitous Violence, firing an N-source EventBatch at Predator Ooze",
    ),
    State::new(
        "aerith-minwu-lifelink",
        "Aerith Gainsborough, Minwu and N Sun-Blessed Healers attack with lifelink, queueing 2(N+2) life-gain triggers across N+2 Clerics",
    ),
    State::new(
        "cactuar-tifa-power",
        "Jumbo Cactuar (+9999/+0) and Tifa Lockhart with N resolved power doublings (2^N power) through landfall and combat damage",
    ),
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    for player in [&mut *seat, &mut *opponent] {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
    match name {
        "cloud-equipment-triggers" => {
            seat.add("Cloud, Midgar Mercenary", 1);
            seat.add("Goldvein Pick", size);
            seat.hand.insert(0, "Day of Judgment".into());
        }
        "ether-mana-search" => {
            seat.add("Ether", size);
            seat.add("Island", 2);
            seat.hand.extend([
                "Unsummon".into(),
                "Arcane Epiphany".into(),
                "Gray Ogre".into(),
            ]);
            opponent.add("Gray Ogre", 1);
        }
        "cid-artificer-layers" => {
            seat.add("Cid, Timeless Artificer", 1);
            seat.cycle(&["token.hero"], size);
            seat.add("Scorpion Sentinel", 2);
            seat.add("Plains", 1);
            seat.add("Island", 1);
            seat.graveyard = vec!["Cid, Timeless Artificer".into(); size];
            seat.hand
                .extend(["Cid, Timeless Artificer".into(), "Plains".into()]);
        }
        "fin-live-count-statics" => {
            for card in [
                "Snow Villiers",
                "Xande, Dark Mage",
                "Adelbert Steiner",
                "Gaelicat",
                "Scorpion Sentinel",
                "Gigantoad",
            ] {
                seat.add(card, 1);
            }
            seat.add("Plains", 7);
            seat.add("Goldvein Pick", size);
            seat.graveyard.push("Snow Villiers".into());
            seat.graveyard
                .extend(std::iter::repeat_n("Lightning Bolt".into(), size));
            seat.hand
                .extend(["Snow Villiers".into(), "Plains".into(), "Gray Ogre".into()]);
        }
        "bartz-bird-damage" => {
            let hawks = size / 2;
            seat.add("Healer's Hawk", hawks);
            seat.cycle(&["token.bird_soldier_4_4_w_flying"], size - hawks);
            seat.add("Gratuitous Violence", 1);
            seat.add("Forest", 2);
            seat.hand.insert(0, "Bartz and Boko".into());
            opponent.add("Predator Ooze", 1);
            opponent.add("Gray Ogre", 1);
        }
        "aerith-minwu-lifelink" => {
            seat.add("Aerith Gainsborough", 1);
            seat.add("Minwu, White Mage", 1);
            seat.add("Sun-Blessed Healer", size);
        }
        "cactuar-tifa-power" => {
            seat.add("Jumbo Cactuar", 1);
            seat.add("Tifa Lockhart", 1);
            seat.add("Forest", size);
            seat.hand.insert(0, "Forest".into());
        }
        _ => unreachable!(),
    }
}

fn permanents(env: &mut Env, name: &str) -> Vec<PermanentId> {
    let game = env.fixture_game_mut();
    game.state
        .zones
        .battlefield_objects(PlayerId(0))
        .iter()
        .filter(|&&id| game.state[id].name == name)
        .map(|&id| game.state.permanent_of(id).unwrap())
        .collect()
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "cloud-equipment-triggers" => {
            let cloud = permanents(env, "Cloud, Midgar Mercenary")[0];
            let picks = permanents(env, "Goldvein Pick");
            let game = env.fixture_game_mut();
            let host = game.state.permanents[cloud].as_ref().unwrap().object;
            for pick in picks {
                game.state.permanents[pick].as_mut().unwrap().attached_to =
                    Some(AttachmentTarget::Permanent(host));
            }
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("2WW"), None);
            game.state.players[1].life = 1000;
        }
        "aerith-minwu-lifelink" => {
            env.fixture_game_mut().state.players[1].life = 1000;
        }
        "cactuar-tifa-power" => {
            let tifa = permanents(env, "Tifa Lockhart")[0];
            let game = env.fixture_game_mut();
            let source = game.state.permanents[tifa].as_ref().unwrap().object;
            let affected = game.affected_permanent(tifa).unwrap();
            for _ in 0..recipe.size {
                let power = game.characteristics(tifa).pt().0;
                game.apply_continuous(
                    Some(source),
                    PlayerId(0),
                    [affected],
                    Modification::pump(power, 0),
                    EffectDuration::EndOfTurn,
                );
            }
            assert_eq!(
                game.characteristics(tifa).pt().0,
                1i32.checked_shl(recipe.size as u32).unwrap_or(i32::MAX)
            );
            game.state.players[1].life = 1_000_000;
        }
        _ => {}
    }
}

fn cast_named(root: &Env, name: &str) -> Env {
    let mut env = root.fork().unwrap();
    let offered = actions(&mut env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|action| {
            matches!(action, Action::CastSpell { object, .. } if game.state[*object].name == name)
        })
        .unwrap_or_else(|| panic!("{name} is not castable in {offered:?}"));
    env.step(index as i64).unwrap();
    env
}

fn activate_named(env: &mut Env, name: &str) {
    let offered = actions(env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|action| match action {
            Action::ActivateAbility { permanent, .. } => {
                game.state[game.state.permanents[*permanent].as_ref().unwrap().object].name == name
            }
            Action::ActivateCardAbility { object, .. } => game.state[*object].name == name,
            _ => false,
        })
        .unwrap_or_else(|| panic!("{name} has no activation in {offered:?}"));
    env.step(index as i64).unwrap();
}

/// Declare every attacker against an empty board and stop one pass before combat damage.
fn unblocked_damage(root: &Env) -> Env {
    let mut env = combat(root, false).expect("attackers available");
    while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let next = first_action(&mut env, "attack").unwrap();
        env.step(next as i64).unwrap();
    }
    for _ in 0..64 {
        let is_priority = env.action_space_kind() == Some(ActionSpaceKind::Priority);
        let game = env.fixture_game_mut();
        if is_priority
            && game.state.turn.current_step_kind() == StepKind::DeclareBlockers
            && game.state.stack_objects.is_empty()
            && game.state.priority.consecutive_passes == 1
        {
            return env;
        }
        let next = first_action(&mut env, "resolve")
            .or_else(|| {
                actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::PassPriority { .. }))
            })
            .unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("did not reach combat damage priority");
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let size = recipe.size;
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let following: Vec<(String, Env)> = match recipe.state.as_str() {
        "cloud-equipment-triggers" => {
            let before_damage = unblocked_damage(root);
            let after_damage = follow(&before_damage, &[("damage", 0)]);
            assert_eq!(
                after_damage.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(after_damage.action_count().unwrap(), 2 * size);
            let wipe = before_resolution(cast_named(root, "Day of Judgment"), false);
            vec![
                ("damage".into(), before_damage),
                ("order-triggers".into(), after_damage),
                ("resolution".into(), wipe),
            ]
        }
        "ether-mana-search" => {
            let mut env = root.fork().unwrap();
            for _ in 0..size / 2 {
                activate_named(&mut env, "Ether");
            }
            assert_eq!(
                env.fixture_game_mut().state.delayed_triggers.len(),
                size / 2
            );
            vec![("delayed-triggers".into(), env)]
        }
        "cid-artificer-layers" => {
            let mut cycled = root.fork().unwrap();
            activate_named(&mut cycled, "Cid, Timeless Artificer");
            let cycled = settle(cycled);
            let mut land = root.fork().unwrap();
            let play = first_action(&mut land, "land").expect("Plains playable");
            land.step(play as i64).unwrap();
            vec![("after-cycle".into(), cycled), ("after-land".into(), land)]
        }
        "fin-live-count-statics" => {
            let mut after_land = root.fork().unwrap();
            let play = first_action(&mut after_land, "land").expect("Plains playable");
            after_land.step(play as i64).unwrap();
            vec![("after-land".into(), after_land)]
        }
        "bartz-bird-damage" => {
            let cast = cast_named(root, "Bartz and Boko");
            let target = advance_to(cast, ActionSpaceKind::ChooseTarget);
            assert_eq!(target.action_count().unwrap(), 2);
            let mut chosen = target.fork().unwrap();
            let offered = actions(&mut chosen);
            let game = chosen.fixture_game_mut();
            let ooze = offered
                .iter()
                .position(|action| match action {
                    Action::ChooseTarget {
                        target: Target::Permanent(perm),
                        ..
                    } => {
                        game.state[game.state.permanents[*perm].as_ref().unwrap().object].name
                            == "Predator Ooze"
                    }
                    _ => false,
                })
                .expect("Predator Ooze is a legal target");
            chosen.step(ooze as i64).unwrap();
            let resolution = before_resolution(chosen, false);
            vec![
                ("etb-target".into(), target),
                ("resolution".into(), resolution),
            ]
        }
        "aerith-minwu-lifelink" => {
            let before_damage = unblocked_damage(root);
            let order = follow(&before_damage, &[("damage", 0)]);
            assert_eq!(
                order.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(order.action_count().unwrap(), 2 * (size + 2));
            vec![
                ("damage".into(), before_damage),
                ("order-triggers".into(), order),
            ]
        }
        "cactuar-tifa-power" => {
            let mut before_damage = unblocked_damage(root);
            let cactuar = permanents(&mut before_damage, "Jumbo Cactuar")[0];
            assert_eq!(
                before_damage
                    .fixture_game_mut()
                    .characteristics(cactuar)
                    .pt()
                    .0,
                10_000
            );
            vec![("damage".into(), before_damage)]
        }
        _ => unreachable!(),
    };
    points.extend(following);
    points
}
