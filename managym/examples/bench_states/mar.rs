//! Marvel bonus-sheet stress boards.
use super::{
    before_resolution, first_action, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    reach, settle, Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, PlayerId, Recipe,
    Seat, State, Target,
};
use managym::state::{
    card::CardType,
    effect::{Affected, EffectDuration, Modification},
    mana::Mana,
    permanent::ValueChoice,
    player::ManaPayment,
    predicate::CardPredicate,
};

const CAPTAIN: &str = "Captain America, First Avenger";
const GIRL: &str = "Massacre Girl";
const STORM: &str = "Storm, Force of Nature";
const WALL: &str = "Wall of Omens";
const THRONE: &str = "Roaming Throne";
const SWORD: &str = "Buster Sword";

pub(super) const STATES: &[State] = &[
    State::new(
        "mar-storm",
        "Two Storm grants after N earlier casts, with N opposing targets",
    ),
    State::new(
        "mar-throne",
        "Wall of Omens enters beside N Thrones naming Wall",
    ),
    State::sized(
        "mar-vigor",
        "One Construct created under K Primal Vigors, yielding 2^K tokens",
        &[1, 2, 4],
    ),
    State::new(
        "mar-massacre",
        "Massacre Girl enters facing creatures of toughness 1 through N",
    ),
    State::new(
        "mar-effort",
        "Resolve Concerted Effort with N creatures sharing keywords and protections",
    ),
    State::new(
        "mar-captain",
        "Throw one of N Equipment at up to three targets among N opposing creatures",
    ),
    State::new(
        "mar-void",
        "Day of Judgment sends N opposing creatures through Dauthi Voidwalker",
    ),
    State::new(
        "mar-synth",
        "N Constructs and N Synthesizers when a three-mana artifact enters",
    ),
    State::new(
        "mar-final-act",
        "Choose Final Act modes with N opposing creatures",
    ),
    State::new(
        "mar-spree",
        "Pick priced Final Showdown modes beside N creatures",
    ),
    State::new(
        "mar-show",
        "Show and Tell with N distinct creatures in each hand",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    let spell = match name {
        "mar-storm" => {
            own.add(STORM, 1);
            own.hand.extend(std::iter::repeat_n("Sol Ring".into(), n));
            opp.add("Gray Ogre", n);
            "Lightning Bolt"
        }
        "mar-throne" => {
            own.add(THRONE, n);
            own.add(WALL, n - 1);
            WALL
        }
        "mar-vigor" => {
            assert!(
                n <= 6,
                "each Primal Vigor doubles the token batch (maximum 64 tokens)"
            );
            own.add("Primal Vigor", n);
            own.add("Simulacrum Synthesizer", 1);
            "Cultivator's Caravan"
        }
        "mar-massacre" => {
            opp.add("Llanowar Elves", n);
            GIRL
        }
        "mar-captain" => {
            own.add(CAPTAIN, 1);
            own.add(SWORD, n);
            opp.add("Gray Ogre", n);
            ""
        }
        "mar-effort" => {
            own.add("Concerted Effort", 1);
            own.cycle(
                &[
                    "Chameleon Colossus",
                    "Giant Spider",
                    "Serra Angel",
                    "Lord of Atlantis",
                ],
                n,
            );
            ""
        }
        "mar-void" => {
            own.add("Dauthi Voidwalker", 1);
            opp.add("Gray Ogre", n);
            "Day of Judgment"
        }
        "mar-synth" => {
            own.add("Simulacrum Synthesizer", n);
            own.cycle(&["token.construct_artifact_count"], n);
            "Cultivator's Caravan"
        }
        "mar-spree" => {
            opp.add("Gray Ogre", n);
            "Final Showdown"
        }
        "mar-final-act" => {
            opp.add("Gray Ogre", n);
            "Final Act"
        }
        "mar-show" => {
            for seat in [&mut *own, &mut *opp] {
                seat.hand.extend(hob::vanilla_creatures(n - 1));
                seat.hand.push(WALL.into());
            }
            "Show and Tell"
        }
        _ => unreachable!(),
    };
    if !spell.is_empty() {
        own.hand.push(spell.into());
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let captain = (recipe.state == "mar-captain").then(|| permanent(env, CAPTAIN));
    let game = env.fixture_game_mut();
    game.mana_payment = [ManaPayment::Auto; 2];
    let state = &mut *game.state;
    state.players[0]
        .mana_pool
        .add(&Mana::parse("CCCCWWUUBBRR"), None);
    if recipe.state == "mar-storm" {
        state.players[0]
            .mana_pool
            .add(&Mana::parse(&recipe.size.to_string()), None);
    }
    let host = captain.map(|id| state.permanents[id].as_ref().unwrap().object);
    let mut ordinal = 0;
    for p in state.permanents.iter_mut().flatten() {
        match state.objects[p.object.slot()].name.as_str() {
            THRONE => {
                p.chosen = Some(std::sync::Arc::new(ValueChoice::CreatureType(
                    "Wall".into(),
                )))
            }
            SWORD => p.attached_to = Some(AttachmentTarget::Permanent(host.unwrap())),
            "Llanowar Elves" | "Gray Ogre" => {
                p.change_counters(CounterKind::PlusOnePlusOne, ordinal);
                ordinal += 1;
            }
            _ => {}
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut env = root.fork().unwrap();
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let spell = match recipe.state.as_str() {
        "mar-storm" => {
            for _ in 0..recipe.size {
                cast(&mut env, "Sol Ring");
                env = settle(env);
            }
            let source = permanent(&mut env, STORM);
            let g = env.fixture_game_mut();
            let source = g.state.permanents[source].as_ref().unwrap().object;
            for _ in 0..2 {
                g.apply_continuous(
                    Some(source),
                    PlayerId(0),
                    [Affected::Player(PlayerId(0))],
                    Modification::NextSpellHasStorm(Box::new(CardPredicate {
                        card_types_any: vec![CardType::Instant, CardType::Sorcery].into(),
                        ..Default::default()
                    })),
                    EffectDuration::EndOfTurn,
                );
            }
            cast(&mut env, "Lightning Bolt");
            points.push(("retarget".into(), reach(&env, "retarget")));
            return points;
        }
        "mar-captain" => {
            hob::choose_named(&mut env, CAPTAIN);
            points.push(("equipment".into(), env.fork().unwrap()));
            env.step(0).unwrap();
            points.push(("target".into(), env.fork().unwrap()));
            for _ in 0..2 {
                choose(&mut env, |a| {
                    matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::Permanent(_),
                            ..
                        }
                    )
                });
            }
            choose(&mut env, |a| matches!(a, Action::Decline { .. }));
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Modal));
            points.push(("division".into(), env));
            return points;
        }
        "mar-effort" => {
            env = reach(&env, "upkeep-triggers");
            points.push(("resolution".into(), before_resolution(env, false)));
            return points;
        }
        "mar-vigor" | "mar-synth" => "Cultivator's Caravan",
        "mar-throne" => WALL,
        "mar-massacre" => GIRL,
        "mar-void" => "Day of Judgment",
        "mar-final-act" => "Final Act",
        "mar-spree" => "Final Showdown",
        "mar-show" => "Show and Tell",
        _ => unreachable!(),
    };
    cast(&mut env, spell);
    if matches!(recipe.state.as_str(), "mar-final-act" | "mar-spree") {
        points.push(("modes".into(), env));
        return points;
    }
    env = before_resolution(env, false);
    points.push(("resolution".into(), env.fork().unwrap()));
    env = follow(&env, &[("resolve", 0)]);
    if recipe.state == "mar-show" {
        for (seat, label) in ["active-hand", "opponent-hand"].into_iter().enumerate() {
            assert_eq!(env.current_agent_index(), Some(seat));
            points.push((label.into(), env.fork().unwrap()));
            let game = env.fixture_game_mut();
            let wall = *game
                .state
                .zones
                .zone_objects(super::ZoneType::Hand, PlayerId(seat))
                .iter()
                .find(|&&id| game.state[id].name == WALL)
                .unwrap();
            choose(
                &mut env,
                |a| matches!(a, Action::SelectCard{object,..} if *object==wall),
            );
        }
        for seat in 0..2 {
            assert_eq!(hob::battlefield_named(&mut env, seat, WALL), 1);
        }
        return points;
    }
    if recipe.state == "mar-void" {
        points.push(("after-wrath".into(), env));
        return points;
    }
    let mut last = None;
    let mut waves = 0;
    for _ in 0..512 {
        if env.action_space_kind() == Some(ActionSpaceKind::Priority)
            && env.fixture_game_mut().state.stack_objects.is_empty()
        {
            break;
        }
        if last.is_none() {
            points.push(("first-trigger".into(), env.fork().unwrap()));
        }
        if recipe.state == "mar-massacre"
            && env.action_space_kind() == Some(ActionSpaceKind::Priority)
            && env.fixture_game_mut().state.priority.consecutive_passes == 1
        {
            waves += 1;
            points.push((format!("resolution-wave-{waves}"), env.fork().unwrap()));
        }
        last = Some(env.fork().unwrap());
        let i = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(i as i64).unwrap();
    }
    points.push(("resolution-trigger".into(), last.expect("entry triggered")));
    assert!(env.fixture_game_mut().state.stack_objects.is_empty());
    match recipe.state.as_str() {
        "mar-massacre" => {
            assert_eq!(waves, recipe.size + 1);
            assert_eq!(hob::battlefield_named(&mut env, 1, "Llanowar Elves"), 0);
        }
        "mar-vigor" => assert_eq!(
            hob::battlefield_named(&mut env, 0, "Construct Token"),
            1 << recipe.size
        ),
        "mar-synth" => assert_eq!(
            hob::battlefield_named(&mut env, 0, "Construct Token"),
            2 * recipe.size
        ),
        _ => {}
    }
    points.push(("settled".into(), env));
    points
}
