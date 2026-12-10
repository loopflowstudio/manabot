//! Marvel batch triggers, replacements, and payment choices.
use super::{
    actions, advance_to, before_resolution, combat, first_action, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, Recipe, Seat, State, Target,
};
use managym::{
    flow::{decision::Decision, game::PendingChoice, payment::CostComponent},
    state::mana::Mana,
};

const BAXTER: &str = "Baxter Building";
const WOLVERINE: &str = "Wolverine, Fierce Fighter";
const MJOLNIR: &str = "Mjölnir, Hammer of Thor";
const DOC: &str = "Doc Samson, Super Psychiatrist";
const TITANIA: &str = "Titania, Rugged Rumbler";
const BULLSEYE: &str = "Bullseye, Death Dealer";
const HERO: &str = "Brave Brawler";
const TAM: &str = "Tam, the Possibility";
const RETURN: &str = "Return to the Light Realms";

pub(super) const STATES: &[State] = &[
    State::new(
        "baxter-building-combo",
        "Baxter Building and N Forests cast off-color spells; four mana in 70 color combinations",
    ),
    State::new(
        "msh-batch-triggers",
        "United Front for X=N, Day of Judgment and an unblocked Hero attack beside five batch observers and N Brave Brawlers",
    ),
    State::new(
        "wolverine-damage-replacements",
        "N blockers deal combat damage to shielded Wolverine equipped with Mjölnir, with Hawkeye observing",
    ),
    State::new(
        "doc-samson-counters",
        "Doc Samson modifies N Mossborn Hydra entries and a proliferate over N creatures with two counter kinds",
    ),
    State::new(
        "shang-chi-haste-mana",
        "Shang-Chi makes N summoning-sick mana creatures available to pay for spells and creature abilities",
    ),
    State::new(
        "titania-bullseye-anyof",
        "Titania additional cost and ward, Bullseye activation, N artifacts and N discard candidates",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opp] = seats;
    match name {
        "baxter-building-combo" => {
            seat.add(BAXTER, 1);
            seat.add("Forest", n);
            seat.hand
                .extend(["Divination".into(), "Day of Judgment".into()]);
        }
        "msh-batch-triggers" => {
            for observer in [
                "Mister Fantastic, Reed Richards",
                "Invisible Woman, Sue Storm",
                "The Thing, Ben Grimm",
                "Rewrite History",
                "Robot Domination",
            ] {
                seat.add(observer, 1);
            }
            seat.add(HERO, n);
            seat.hand
                .extend(["United Front".into(), "Day of Judgment".into()]);
        }
        "wolverine-damage-replacements" => {
            seat.add(WOLVERINE, 1);
            seat.add(MJOLNIR, 1);
            seat.add("Hawkeye, Young Avenger", 1);
            opp.add("Hill Giant", n);
        }
        "doc-samson-counters" => {
            for name in [DOC, TAM, "Ajani Resolute"] {
                seat.add(name, 1);
            }
            seat.add("Gray Ogre", n);
            seat.hand.push(RETURN.into());
            seat.graveyard
                .extend(std::iter::repeat_n("Mossborn Hydra".into(), n));
        }
        "shang-chi-haste-mana" => {
            seat.add("Shang-Chi, Master of Kung Fu", 1);
            seat.cycle(&["Hydraulic Helper", "Llanowar Elves"], n);
            seat.add("Shivan Dragon", 1);
            seat.hand.push("Prophetic Prism".into());
        }
        "titania-bullseye-anyof" => {
            seat.add(BULLSEYE, 1);
            seat.cycle(&["token.clue"], n);
            seat.hand.extend(hob::vanilla_creatures(n));
            seat.hand.push(TITANIA.into());
            opp.add(TITANIA, 1);
        }
        _ => unreachable!(),
    }
    // Both seats can respond at the final resolution and combat passes.
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let pool = match recipe.state.as_str() {
        "msh-batch-triggers" => {
            game.state.players[1].life = 500;
            format!("{}WW", recipe.size)
        }
        "doc-samson-counters" => {
            let state = &mut *game.state;
            for p in state.permanents.iter_mut().flatten() {
                match state.objects[p.object.slot()].name.as_str() {
                    "Gray Ogre" => {
                        p.change_counters(CounterKind::PlusOnePlusOne, 1);
                        p.change_counters(CounterKind::Stun, 1);
                    }
                    "Ajani Resolute" => {
                        p.change_counters(CounterKind::Loyalty, 3);
                    }
                    _ => {}
                }
            }
            "7WWUBRG".into()
        }
        "wolverine-damage-replacements" => {
            let attacker = permanent(env, WOLVERINE);
            let hammer = permanent(env, MJOLNIR);
            let game = env.fixture_game_mut();
            let p = game.state.permanents[attacker].as_mut().unwrap();
            p.damage = 1;
            p.change_counters(CounterKind::Shield, 1);
            let object = p.object;
            let live = game.state.live(object).unwrap();
            game.state.permanents[hammer].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(live));
            return;
        }
        "shang-chi-haste-mana" => {
            let state = &mut *game.state;
            let turn = state.turn.turn_number;
            for p in state.permanents.iter_mut().flatten() {
                if matches!(
                    state.objects[p.object.slot()].name.as_str(),
                    "Hydraulic Helper" | "Llanowar Elves"
                ) {
                    p.entry_turn = turn;
                    p.without_continuous_control = true;
                }
            }
            return;
        }
        "titania-bullseye-anyof" => {
            // Different counter totals keep all N sacrifices distinct in the offered actions.
            let state = &mut *game.state;
            let mut clues = 0;
            for permanent in state.permanents.iter_mut().flatten() {
                if state.objects[permanent.object.slot()]
                    .subtypes
                    .iter()
                    .any(|s| s == "Clue")
                {
                    clues += 1;
                    permanent.change_counters(CounterKind::PlusOnePlusOne, clues);
                }
            }
            assert_eq!(clues as usize, recipe.size);
            "5BR".into()
        }
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

type Points = Vec<(String, Env)>;

fn batch(root: &Env, n: usize, points: &mut Points) {
    let mut entry = root.fork().unwrap();
    cast(&mut entry, "United Front");
    choose(
        &mut entry,
        |a| matches!(a, Action::ChooseMode {mode, ..} if *mode == n),
    );
    let entry = before_resolution(entry, false);
    let triggers = follow(&entry, &[("resolve", 0)]);
    assert_eq!(
        triggers.action_space_kind(),
        Some(ActionSpaceKind::OrderTriggers)
    );
    assert_eq!(triggers.action_count().unwrap(), 2);
    points.push(("resolution-entry".into(), entry));
    points.push(("entry-and-counters".into(), triggers));
    let mut wipe = root.fork().unwrap();
    cast(&mut wipe, "Day of Judgment");
    let wipe = before_resolution(wipe, false);
    let mut after = follow(&wipe, &[("resolve", 0)]);
    assert_eq!(after.fixture_game_mut().state.stack_objects.len(), 1);
    points.push(("resolution-wipe".into(), wipe));

    let mut attack = combat(root, false).unwrap();
    while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let prev = attack.fork().unwrap();
        choose(&mut attack, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
        if attack.action_space_kind() != Some(ActionSpaceKind::DeclareAttacker) {
            points.push(("commit-attack".into(), prev));
        }
    }
    assert_eq!(attack.fixture_game_mut().state.stack_objects.len(), 1);
    for _ in 0..32 {
        let prev = attack.fork().unwrap();
        let next = first_action(&mut attack, "resolve").unwrap_or(0);
        let life = attack.fixture_game_mut().state.players[1].life;
        attack.step(next as i64).unwrap();
        if attack.fixture_game_mut().state.players[1].life < life {
            assert_eq!(attack.fixture_game_mut().state.stack_objects.len(), 1);
            points.push(("damage".into(), prev));
            return;
        }
    }
    panic!("never dealt combat damage");
}

fn wolverine(root: &Env, n: usize, points: &mut Points) {
    let mut env = combat(root, false).unwrap();
    let attacker = permanent(&mut env, WOLVERINE);
    while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        choose(
            &mut env,
            |a| matches!(a,Action::DeclareAttacker{permanent,attack,..} if (*permanent == attacker) == attack.is_some()),
        );
    }
    env = advance_to(env, ActionSpaceKind::DeclareBlocker);
    for _ in 0..n {
        choose(
            &mut env,
            |a| matches!(a,Action::DeclareBlocker{attacker:Some(id), ..} if *id == attacker),
        );
    }
    for _ in 0..128 {
        let prev = env.fork().unwrap();
        let next = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
        if ordering_damage(&mut env) {
            points.push(("damage-assignment".into(), prev));
            for packet in 1..=n {
                let order = env.fork().unwrap();
                choose(&mut env, |a| matches!(a, Action::ChooseMode { .. }));
                if !ordering_damage(&mut env) {
                    points.push(("commit-damage".into(), order));
                    return;
                }
                points.push((format!("replacement-{packet}"), order));
            }
            panic!("more replacement orders than damage sources");
        }
    }
    panic!("never reached damage replacement order");
}

fn ordering_damage(env: &mut Env) -> bool {
    matches!(
        env.fixture_game_mut()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision),
        Some(Decision::OrderReplacement { .. })
    )
}

fn doc(root: &Env, n: usize, points: &mut Points) {
    let mut env = root.fork().unwrap();
    cast(&mut env, RETURN);
    let entry = before_resolution(env, false);
    let mut after = follow(&entry, &[("resolve", 0)]);
    assert_eq!(hob::battlefield_named(&mut after, 0, "Mossborn Hydra"), n);
    points.push(("resolution-entry".into(), entry));
    let mut env = root.fork().unwrap();
    hob::choose_named(&mut env, TAM);
    env = advance_to(env, ActionSpaceKind::ChooseTarget);
    for _ in 0..n {
        let offered = actions(&mut env);
        let game = env.fixture_game_mut();
        let pick = offered.iter().position(|a|matches!(a,Action::ChooseTarget{target:Target::Permanent(id),..} if game.characteristics(*id).name == "Gray Ogre")).unwrap();
        env.step(pick as i64).unwrap();
    }
    let mut after = env.fork().unwrap();
    choose(&mut after, |a| matches!(a, Action::Decline { .. }));
    let game = after.fixture_game_mut();
    assert_eq!(
        game.state
            .permanents
            .iter()
            .flatten()
            .filter(|p| game.state[p.object].name == "Gray Ogre"
                && p.counter_count(CounterKind::PlusOnePlusOne) == 3
                && p.counter_count(CounterKind::Stun) == 3)
            .count(),
        n
    );
    points.push(("commit-proliferate".into(), env));
}

fn payment_alternatives(env: Env, ward: bool) -> Env {
    super::until(env, "two payable alternatives", |env| {
        let game = env.fixture_game_mut();
        let cost = if ward {
            match game.state.suspended_decision.as_ref().map(|s| &s.decision) {
                Some(Decision::Payment(payment)) => payment.current(),
                _ => None,
            }
        } else {
            match &game.pending_choice {
                Some(PendingChoice::Pay { payment, .. }) => payment.owed.first(),
                _ => None,
            }
        };
        matches!(cost, Some(CostComponent::AnyOf(_)))
    })
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Points {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "msh-batch-triggers" => batch(root, recipe.size, &mut points),
        "wolverine-damage-replacements" => wolverine(root, recipe.size, &mut points),
        "doc-samson-counters" => doc(root, recipe.size, &mut points),
        "baxter-building-combo" => {
            let baxter = permanent(&mut env, BAXTER);
            choose(
                &mut env,
                |a| matches!(a,Action::ActivateAbility{permanent,ability_index:0,..} if *permanent == baxter),
            );
            for _ in 0..12 {
                if env.action_count().unwrap() == 70 {
                    break;
                }
                env.step(0).unwrap();
            }
            assert_eq!(env.action_count().unwrap(), 70);
            points.push(("colors".into(), env));
            let mut spell = root.fork().unwrap();
            cast(&mut spell, "Divination");
            points.push(("off-color-payment".into(), spell));
        }
        "shang-chi-haste-mana" => {
            let offered = actions(&mut env);
            let game = env.fixture_game_mut();
            assert!(offered.iter().any(|action| match action {
                Action::ActivateAbility { permanent, .. }
                | Action::TapForMana { permanent, .. } =>
                    game.characteristics(*permanent).name == "Hydraulic Helper",
                _ => false,
            }));
            cast(&mut env, "Prophetic Prism");
            points.push(("artifact-payment".into(), env));
            let mut dragon = root.fork().unwrap();
            hob::choose_named(&mut dragon, "Shivan Dragon");
            points.push(("creature-activation".into(), dragon));
        }
        "titania-bullseye-anyof" => {
            cast(&mut env, TITANIA);
            assert!(matches!(
                env.fixture_game_mut().pending_choice,
                Some(PendingChoice::AdditionalCost { .. })
            ));
            assert_eq!(env.action_count().unwrap(), 2);
            points.push(("additional-cost".into(), env));
            let mut ability = root.fork().unwrap();
            hob::choose_named(&mut ability, BULLSEYE);
            let ability = payment_alternatives(ability, false);
            let sacrifice = follow(&ability, &[("choice", 0)]);
            let discard = follow(&ability, &[("choice", 1)]);
            assert!(sacrifice.action_count().unwrap() >= recipe.size);
            assert!(discard.action_count().unwrap() >= recipe.size);
            points.push(("activation-cost".into(), ability));
            points.push(("sacrifice".into(), sacrifice));
            points.push(("discard".into(), discard));
            let mut ward = root.fork().unwrap();
            let titania = permanent(&mut ward, TITANIA);
            cast(&mut ward, "Lightning Bolt");
            choose(
                &mut ward,
                |a| matches!(a,Action::ChooseTarget{target:Target::Permanent(id),..} if *id==titania),
            );
            let ward = payment_alternatives(ward, true);
            assert_eq!(ward.action_count().unwrap(), 3);
            points.push(("ward-cost".into(), ward));
        }
        _ => unreachable!(),
    }
    points
}
