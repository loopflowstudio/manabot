//! Tarkir: Dragonstorm clan mechanics: harmonize beside mana creatures,
//! mobilize under Zurgo, mass copy and endure fan-out, X-target renew, anchor
//! words, Saga chapters and Dragonstorm returns.
use super::{
    actions, advance_to, before_resolution,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    ZoneType,
};
use managym::flow::turn::StepKind;
use managym::state::card::{Keyword, Keywords};
use managym::state::effect::{Affected, EffectDuration, Modification};
use managym::state::game_object::PermanentId;
use managym::state::mana::Mana;
use managym::state::permanent::{Counters, ValueChoice};
use std::sync::Arc;

pub(super) const STATES: &[State] = &[
    State::new(
        "harmonize-mana-creatures",
        "Three harmonize spells in graveyard beside Songcrafter Mage and N Llanowar Elves; the harmonize tap competes with mana",
    ),
    State::new(
        "harmonize-graveyard-scan",
        "N harmonize spells in graveyard beside N untapped creatures and tight mana (colored pips met, generic short)",
    ),
    State::new(
        "mobilize-zurgo",
        "N mobilize creatures attack under Zurgo, Thunder's Decree into a planeswalker; per-token defenders and end-step sacrifices",
    ),
    State::new(
        "mobilize-zurgo-end-step",
        "N mobilize creatures attack under Zurgo, Thunder's Decree and reach the end step with CantBeSacrificed delayed triggers",
    ),
    State::new(
        "naga-mass-copy",
        "Naga Fleshcrafter renews from the graveyard onto N creatures beside Warden of the Grove",
    ),
    State::new(
        "endure-fan-out",
        "Day of Judgment destroys Anafenza and N other creatures; each is a separate endure",
    ),
    State::new(
        "rakshasa-renew-x",
        "Rot-Curse Rakshasa renews decayed counters onto up to N opposing creatures",
    ),
    State::new(
        "windcrag-attack-triggers",
        "N creatures with attack triggers attack under a Mardu Windcrag Siege and an Abzan Hollowmurk Siege",
    ),
    State::new(
        "roar-double-pt",
        "Roar of Endless Song's third chapter doubles N creatures of varying size",
    ),
    State::new(
        "glacierwood-graveyard-lands",
        "A Sultai Glacierwood Siege offers N land cards in the graveyard",
    ),
    State::new(
        "dragonstorm-bounce-chain",
        "Boulderborn Dragon enters beside N Dragonstorms, each returning itself",
    ),
    State::new(
        "revival-counter-division",
        "Revival of the Ancestors' second chapter divides three counters among N creatures",
    ),
    State::new(
        "stalwart-mass-counters",
        "Duty Beyond Death puts counters on N creatures under Stalwart Successor",
    ),
    State::new(
        "host-mass-death-counters",
        "Day of Judgment destroys Host of the Hereafter and N countered creatures beside an indestructible one",
    ),
    State::new(
        "veteran-counter-kinds",
        "Hundred-Battle Veteran counts counter kinds across N creatures as one changes",
    ),
    State::new(
        "hybrid-payment-search",
        "Two three-pip two-or-color spells beside N mixed lands",
    ),
    State::new(
        "formation-breaker-blockers",
        "Formation Breaker attacks into N blockers of mixed power",
    ),
    State::new(
        "armament-counter-division",
        "Armament Dragon divides three counters among N creatures",
    ),
    State::new(
        "stormscale-scion-storm",
        "Stormscale Scion is cast after N spells; N Dragon copies each pump the others",
    ),
    State::new(
        "elspeth-dragonback-landfall",
        "Splendid Reclamation returns N lands under Dragonback Assault and Elspeth's token doubling",
    ),
    State::new(
        "taigam-multi-suspend-upkeep",
        "N suspended cards each lose their last time counter in one upkeep",
    ),
    State::new(
        "ureni-damage-division",
        "Ureni divides N damage among up to N opposing creatures",
    ),
    State::new(
        "dragonfire-blade-equip-choices",
        "Dragonfire Blade prices its equip per color across N creatures with tight mana",
    ),
    State::new(
        "eerie-ultimatum-graveyard-selection",
        "Eerie Ultimatum chooses differently named permanents among N graveyard cards",
    ),
    State::new(
        "new-way-forward-source-choice",
        "New Way Forward chooses a damage source among N permanents",
    ),
];

fn mana(name: &str, size: usize) -> String {
    match name {
        "harmonize-mana-creatures" => "GGGGUR".into(),
        "harmonize-graveyard-scan" => "U".into(),
        "naga-mass-copy" => "UUU".into(),
        "endure-fan-out" => "WWWW".into(),
        "rakshasa-renew-x" => "B".repeat(size + 2),
        "dragonstorm-bounce-chain" => "RRRRRRRR".into(),
        "stalwart-mass-counters" => "WW".into(),
        "host-mass-death-counters" => "WWWW".into(),
        "armament-counter-division" => "WWWBBG".into(),
        "stormscale-scion-storm" => "R".repeat(size + 6),
        "elspeth-dragonback-landfall" => "GGGG".into(),
        "ureni-damage-division" => "GUR5".into(),
        "dragonfire-blade-equip-choices" => "1".into(),
        "eerie-ultimatum-graveyard-selection" => "WWBBBGG".into(),
        "new-way-forward-source-choice" => "WUURR".into(),
        _ => String::new(),
    }
}

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "harmonize-mana-creatures" => {
            seat.add("Songcrafter Mage", 1);
            seat.add("Llanowar Elves", n);
            seat.graveyard.extend(
                [
                    "Nature's Rhythm",
                    "Channeled Dragonfire",
                    "Winternight Stories",
                ]
                .map(String::from),
            );
        }
        "harmonize-graveyard-scan" => {
            seat.add("Llanowar Elves", 1);
            seat.cycle(&["Gray Ogre", "Savannah Lions"], n);
            let spells = ["Unending Whisper", "Ureni's Rebuff"];
            for index in 0..n {
                seat.graveyard.push(spells[index % spells.len()].into());
            }
        }
        "mobilize-zurgo" | "mobilize-zurgo-end-step" => {
            seat.add("Zurgo, Thunder's Decree", 1);
            seat.cycle(
                &[
                    "Dalkovan Packbeasts",
                    "Voice of Victory",
                    "Venerated Stormsinger",
                    "Bone-Cairn Butcher",
                ],
                n,
            );
            opponent.add("Chandra, Torch of Defiance", 1);
        }
        "naga-mass-copy" => {
            seat.add("Warden of the Grove", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.graveyard.push("Naga Fleshcrafter".into());
        }
        "endure-fan-out" => {
            seat.add("Anafenza, Unyielding Lineage", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.hand.push("Day of Judgment".into());
        }
        "rakshasa-renew-x" => {
            seat.graveyard.push("Rot-Curse Rakshasa".into());
            opponent.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "windcrag-attack-triggers" => {
            seat.add("Windcrag Siege", 1);
            seat.add("Hollowmurk Siege", 1);
            seat.cycle(
                &[
                    "Boulderborn Dragon",
                    "Delta Bloodflies",
                    "Dalkovan Packbeasts",
                ],
                n,
            );
        }
        "roar-double-pt" => {
            seat.add("Roar of Endless Song", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "glacierwood-graveyard-lands" => {
            seat.add("Glacierwood Siege", 1);
            seat.graveyard
                .extend(std::iter::repeat_n("Forest".to_string(), n));
        }
        "dragonstorm-bounce-chain" => {
            let storms = [
                "Corroding Dragonstorm",
                "Roiling Dragonstorm",
                "Teeming Dragonstorm",
            ];
            seat.cycle(&storms, n);
            seat.hand.push("Boulderborn Dragon".into());
        }
        "revival-counter-division" => {
            seat.add("Revival of the Ancestors", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "stalwart-mass-counters" => {
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.add("Stalwart Successor", 1);
            seat.hand.push("Duty Beyond Death".into());
        }
        "host-mass-death-counters" => {
            seat.add("Host of the Hereafter", 1);
            seat.add("Darksteel Colossus", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.hand.push("Day of Judgment".into());
        }
        "veteran-counter-kinds" => {
            seat.add("Hundred-Battle Veteran", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "hybrid-payment-search" => {
            seat.cycle(&["Plains", "Swamp", "Mountain", "Island", "Forest"], n);
            seat.hand.extend(
                ["Defibrillating Current", "Rakshasa's Bargain"].map(String::from),
            );
            opponent.add("Hill Giant", 1);
        }
        "formation-breaker-blockers" => {
            seat.add("Formation Breaker", 1);
            opponent.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "armament-counter-division" => {
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.hand.push("Armament Dragon".into());
        }
        "stormscale-scion-storm" => {
            seat.hand
                .extend(std::iter::repeat_n("Raging Goblin".to_string(), n));
            seat.hand.push("Stormscale Scion".into());
        }
        "elspeth-dragonback-landfall" => {
            seat.add("Elspeth, Storm Slayer", 1);
            seat.add("Dragonback Assault", 1);
            seat.graveyard
                .extend(std::iter::repeat_n("Forest".to_string(), n));
            seat.hand.push("Splendid Reclamation".into());
        }
        "taigam-multi-suspend-upkeep" => {
            seat.add("Taigam, Master Opportunist", 1);
            seat.graveyard
                .extend(std::iter::repeat_n("Gray Ogre".to_string(), n));
        }
        "ureni-damage-division" => {
            seat.add("Forest", n);
            seat.hand.push("Ureni, the Song Unending".into());
            opponent.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
        }
        "dragonfire-blade-equip-choices" => {
            seat.add("Dragonfire Blade", 1);
            seat.cycle(
                &["Flamehold Grappler", "Yathan Roadwatcher", "Gray Ogre"],
                n,
            );
        }
        "eerie-ultimatum-graveyard-selection" => {
            let cards = ["Gray Ogre", "Hill Giant", "Savannah Lions", "Sol Ring"];
            for index in 0..n {
                seat.graveyard.push(cards[index % cards.len()].into());
            }
            seat.hand.push("Eerie Ultimatum".into());
        }
        "new-way-forward-source-choice" => {
            seat.add("Neriv, Heart of the Storm", 1);
            seat.cycle(&["Hill Giant", "Gray Ogre", "Savannah Lions"], n);
            seat.hand.push("New Way Forward".into());
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let mana = mana(&recipe.state, recipe.size);
    if !mana.is_empty() {
        env.fixture_game_mut().state.players[0]
            .mana_pool
            .add(&Mana::parse(&mana), None);
    }
    if recipe.state == "mobilize-zurgo-end-step" {
        // Keep opponent alive through wide combat so the end-step Zurgo triggers fire.
        env.fixture_game_mut().state.players[1].life = 200;
    }
    match recipe.state.as_str() {
        "elspeth-dragonback-landfall" => {
            let elspeth = permanent(env, "Elspeth, Storm Slayer");
            env.fixture_game_mut().state.permanents[elspeth]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Loyalty, 5);
        }
        "taigam-multi-suspend-upkeep" => suspend_graveyard(env),
        "windcrag-attack-triggers" => {
            choose_anchor_word(env, "Windcrag Siege", "Mardu");
            choose_anchor_word(env, "Hollowmurk Siege", "Abzan");
        }
        "glacierwood-graveyard-lands" => choose_anchor_word(env, "Glacierwood Siege", "Sultai"),
        // The lore counter already there, so the next one starts the chapter.
        "roar-double-pt" => add_lore(env, "Roar of Endless Song", 2),
        "revival-counter-division" => add_lore(env, "Revival of the Ancestors", 1),
        "host-mass-death-counters" => add_counters(env, &[CounterKind::PlusOnePlusOne]),
        "veteran-counter-kinds" => {
            add_counters(env, &[CounterKind::PlusOnePlusOne, CounterKind::Stun])
        }
        _ => {}
    }
}

/// Exile the first seat's graveyard with one time counter and suspend each.
fn suspend_graveyard(env: &mut Env) {
    let game = env.fixture_game_mut();
    let cards: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .to_vec();
    for card in cards {
        let exiled = game.move_object(card, ZoneType::Exile);
        let mut counters = Counters::default();
        counters.change(CounterKind::Time, 1);
        game.state.object_counters.insert(exiled, counters);
        game.apply_continuous(
            None,
            PlayerId(0),
            [Affected::Object(exiled)],
            Modification::AddKeywords(Keywords::of(&[Keyword::Suspend])),
            EffectDuration::Indefinite,
        );
    }
}

/// One counter on each of the first seat's vanilla creatures, cycling `kinds`.
fn add_counters(env: &mut Env, kinds: &[CounterKind]) {
    let game = env.fixture_game_mut();
    let creatures: Vec<_> = game
        .state
        .permanents
        .iter()
        .enumerate()
        .filter_map(|(index, p)| Some((PermanentId(index), p.as_ref()?.object)))
        .filter(|&(_, object)| {
            ["Hill Giant", "Gray Ogre", "Savannah Lions"]
                .contains(&game.state[object].name.as_str())
        })
        .collect();
    for ((id, _), &kind) in creatures.into_iter().zip(kinds.iter().cycle()) {
        game.state.permanents[id]
            .as_mut()
            .unwrap()
            .change_counters(kind, 1);
    }
}

fn add_lore(env: &mut Env, name: &str, count: i32) {
    let saga = permanent(env, name);
    env.fixture_game_mut().state.permanents[saga]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::Lore, count);
}

/// Fixtures put permanents onto the battlefield without their entry choice.
fn choose_anchor_word(env: &mut Env, name: &str, word: &str) {
    let siege = permanent(env, name);
    env.fixture_game_mut().state.permanents[siege]
        .as_mut()
        .unwrap()
        .chosen = Some(Arc::new(ValueChoice::AnchorWord(word.into())));
}

fn attack_with_all(env: &mut Env) {
    while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        attack_one(env);
    }
}

fn attack_one(env: &mut Env) {
    let attack = actions(env)
        .iter()
        .position(|a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        })
        .unwrap_or(0);
    env.step(attack as i64).unwrap();
}

/// Activate the one renew card in the graveyard.
fn renew(env: &mut Env) {
    choose(env, |a| matches!(a, Action::ActivateCardAbility { .. }));
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "harmonize-mana-creatures" => {
            let rhythm = {
                let game = env.fixture_game_mut();
                *game
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, PlayerId(0))
                    .iter()
                    .find(|&&id| game.state[id].name == "Nature's Rhythm")
                    .unwrap()
            };
            choose(
                &mut env,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == rhythm),
            );
            points.push(("announce-x".into(), env.fork().unwrap()));
            // Choose X = N + 3 so tapping a Llanowar Elf for harmonize genuinely
            // competes with tapping Elves for mana, while keeping all options open.
            let coupled_x = recipe.size + 3;
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == coupled_x),
            );
            points.push(("harmonize-tap".into(), env));
        }
        "harmonize-graveyard-scan" => {}
        "mobilize-zurgo" | "mobilize-zurgo-end-step" => {
            env = advance_to(env, ActionSpaceKind::DeclareAttacker);
            points.push(("declare".into(), env.fork().unwrap()));
            attack_with_all(&mut env);
            if recipe.state == "mobilize-zurgo" {
                points.push(("triggers".into(), env));
            } else {
                points.push(("triggers".into(), env.fork().unwrap()));
                env = until(env, "zurgo end-step triggers", |env| {
                    env.fixture_game_mut().state.turn.current_step_kind() == StepKind::End
                        && env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
                });
                points.push(("end-step".into(), env));
            }
        }
        "naga-mass-copy" => {
            renew(&mut env);
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                points.push(("target".into(), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            env = settle(env);
            let creatures = {
                let game = env.fixture_game_mut();
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| p.counter_count(CounterKind::PlusOnePlusOne) > 0)
                    .count()
            };
            assert!(creatures > 0, "renew put its counter");
            points.push(("copied".into(), env));
        }
        "endure-fan-out" => {
            cast(&mut env, "Day of Judgment");
            env = before_resolution(env, false);
            let pass = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .expect("pass priority to resolve Day of Judgment");
            env.step(pass as i64).unwrap();
            points.push(("triggers".into(), env));
        }
        "windcrag-attack-triggers" => {
            env = advance_to(env, ActionSpaceKind::DeclareAttacker);
            points.push(("declare".into(), env.fork().unwrap()));
            let mut last_declare = env.fork().unwrap();
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                last_declare = env.fork().unwrap();
                attack_one(&mut env);
            }
            points.push(("commit-attack".into(), last_declare));
            points.push(("triggers".into(), env));
        }
        "roar-double-pt" => {
            // The chapter triggers after the controller's next draw.
            env = until(env, "saga chapter", |env| {
                !env.fixture_game_mut().state.stack_objects.is_empty()
            });
            env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "revival-counter-division" => {
            // The chapter triggers after the controller's next draw.
            env = until(env, "saga chapter", |env| {
                !env.fixture_game_mut().state.stack_objects.is_empty()
                    || env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            points.push(("chapter".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "glacierwood-graveyard-lands" => {}
        "stormscale-scion-storm" => {
            for _ in 0..recipe.size {
                cast(&mut env, "Raging Goblin");
                env = settle(env);
            }
            cast(&mut env, "Stormscale Scion");
            points.push(("storm".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "elspeth-dragonback-landfall" => {
            cast(&mut env, "Splendid Reclamation");
            points.push(("cast".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "taigam-multi-suspend-upkeep" => {
            env = until(env, "suspend upkeep", |env| {
                let game = env.fixture_game_mut();
                game.state.turn.active_player == PlayerId(0)
                    && game.state.turn.current_step_kind() == StepKind::Upkeep
                    && !game.state.stack_objects.is_empty()
            });
            points.push(("triggers".into(), env));
        }
        "ureni-damage-division" => {
            cast(&mut env, "Ureni, the Song Unending");
            env = until(env, "damage targets", |env| {
                env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            points.push(("targets".into(), env));
        }
        "dragonfire-blade-equip-choices" => {
            choose(&mut env, |a| matches!(a, Action::ActivateAbility { .. }));
            points.push(("targets".into(), env));
        }
        "eerie-ultimatum-graveyard-selection" | "new-way-forward-source-choice" => {
            let spell = if recipe.state == "new-way-forward-source-choice" {
                "New Way Forward"
            } else {
                "Eerie Ultimatum"
            };
            cast(&mut env, spell);
            env = until(env, "resolution choice", |env| {
                env.fixture_game_mut().state.suspended_decision.is_some()
            });
            points.push(("choice".into(), env));
        }
        "hybrid-payment-search" => {
            cast(&mut env, "Defibrillating Current");
            points.push(("announce-pips".into(), env));
        }
        "stalwart-mass-counters" | "host-mass-death-counters" => {
            let spell = if recipe.state == "stalwart-mass-counters" {
                "Duty Beyond Death"
            } else {
                "Day of Judgment"
            };
            cast(&mut env, spell);
            env = until(env, "counter triggers", |env| {
                let game = env.fixture_game_mut();
                let resolved = game.state.zones.zone_objects(ZoneType::Graveyard, PlayerId(0));
                resolved.iter().any(|&id| game.state[id].name == spell)
            });
            points.push(("triggers".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "veteran-counter-kinds" => {
            add_counters(&mut env, &[CounterKind::Flying]);
            points.push(("third-kind".into(), env));
        }
        "formation-breaker-blockers" => {
            env = advance_to(env, ActionSpaceKind::DeclareAttacker);
            attack_with_all(&mut env);
            env = until(env, "blocks", |env| {
                env.action_space_kind() == Some(ActionSpaceKind::DeclareBlocker)
            });
            points.push(("block".into(), env));
        }
        "armament-counter-division" => {
            cast(&mut env, "Armament Dragon");
            env = until(env, "counter targets", |env| {
                env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            points.push(("targets".into(), env));
        }
        "dragonstorm-bounce-chain" => {
            cast(&mut env, "Boulderborn Dragon");
            env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            env = until(env, "dragonstorm triggers", |env| {
                let game = env.fixture_game_mut();
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .any(|p| game.state[p.object].name == "Boulderborn Dragon")
                    && !game.state.stack_objects.is_empty()
                    || env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
            });
            points.push(("triggers".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "rakshasa-renew-x" => {
            renew(&mut env);
            points.push(("announce-x".into(), env.fork().unwrap()));
            let most = actions(&mut env).len() - 1;
            env.step(most as i64).unwrap();
            points.push(("targets".into(), env));
        }
        _ => unreachable!(),
    }
    points
}
