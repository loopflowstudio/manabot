//! Read directed engine positions through the same Scene used by Env.
use super::*;
use crate::state::card::TextSwap;
use crate::{
    agent::{action::Action, observation::Observation},
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, TokenKind},
    },
    flow::{
        cast_permission::PlayRoute,
        event::GameEvent,
        proposed_event::{DiscardCause, EventBinding, EventCause},
    },
    state::{
        ability::{Aggregate, DayNight, Effect, ObjectProperty, ObjectSelector},
        card::{CardDefId, CardTypes, Keyword, Keywords, Restriction},
        effect::EffectDuration,
        game_object::{ObjectId, PermanentId},
        mana::{Mana, ManaCost},
        permanent::CounterKind,
        permission::PlayKeyword,
        player::{DecklistMode, GameSetup, ManaPayment, PlayerConfig},
    },
};
use std::collections::BTreeMap;

fn offers(scene: &Scene) -> impl Iterator<Item = &Edge> {
    scene.edges.iter().filter(|edge| edge.offered.is_some())
}

fn answers<'a>(scene: &'a Scene, label: &str) -> impl Iterator<Item = &'a Edge> {
    let label = field(label);
    scene.edges.iter().filter(move |edge| {
        edge.offered.is_none()
            && edge.kind == variant("Edge::Answers")
            && edge.label.map(AnswerLabel::word) == Some(label)
    })
}

fn ask_text(scene: &Scene) -> &[(u16, i32)] {
    let ask = &scene.ask;
    &scene.nodes[ask.holder].programs[ask.span.text][ask.span.start..ask.span.end]
}

fn admitted_scene(game: &Game, card_frames: bool) -> Scene {
    project_with_offer_limit(game, usize::MAX, card_frames)
        .unwrap()
        .admit()
        .unwrap()
}

fn priority_fixture(names: &[&str]) -> Game {
    priority_fixture_with_decklists(names, DecklistMode::Closed)
}

fn priority_fixture_with_decklists(names: &[&str], decklists: DecklistMode) -> Game {
    let mut deck = BTreeMap::from([("Island".to_owned(), 40)]);
    for &name in names {
        *deck.entry(name.to_owned()).or_default() += 1;
    }
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("active", deck.clone()),
        PlayerConfig::new("opponent", deck),
    ]);
    setup.decklists = decklists;
    setup.mana_payment = [ManaPayment::Auto; 2];
    let mut game = Game::new(setup, 161, false);
    game.keep_opening_hands();
    while !game.can_cast_sorceries(PlayerId(0)) {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    game.scenario_clear_hand(PlayerId(0));
    game.scenario_clear_hand(PlayerId(1));
    game
}

fn step_offer(game: &mut Game, matches: impl Fn(&Action) -> bool) {
    let actions = &game.action_space().unwrap().actions;
    let slot = actions
        .iter()
        .position(matches)
        .unwrap_or_else(|| panic!("expected offer in {actions:?}"));
    game.step(slot).unwrap();
}

fn hand_card(game: &mut Game, player: PlayerId, name: &str) -> ObjectId {
    game.scenario_force_card_in_hand(player, name).unwrap();
    game.state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .find(|&object| game.state[object].name == name)
        .unwrap()
}

fn gain_control_until_end_of_turn(game: &mut Game, controller: PlayerId, object: ObjectId) {
    use crate::{
        flow::decision::EffectFrame,
        state::{ability::PlayerSelector, effect::EffectDuration},
    };
    let mut frame = EffectFrame::new(
        controller,
        vec![Effect::GainControl {
            player: PlayerSelector::You,
            what: ObjectSelector::Selected,
            duration: EffectDuration::EndOfTurn,
        }],
    );
    frame.selected.push(object);
    game.run_frame(frame);
}

#[test]
fn painters_servant_projects_current_colors_only_for_disclosed_cards() {
    use crate::agent::{
        observation_encoder::ObservationEncoderConfig, observation_layout::configured_arrays,
        observation_rows::PackedRows,
    };

    let [a, b] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture(&["Gray Ogre", "Painter's Servant"]);
    let hands = [
        hand_card(&mut game, a, "Gray Ogre"),
        hand_card(&mut game, b, "Island"),
    ];
    let public_ogre = hand_card(&mut game, b, "Gray Ogre");
    let public_ogre = game.move_object(public_ogre, ZoneType::Graveyard);
    let config = ObservationEncoderConfig::default();
    let arrays = configured_arrays(&config.layout).unwrap();

    let check = |game: &mut Game, colors: [&[Color]; 2]| {
        let names = |colors: &[Color]| {
            (!colors.is_empty()).then(|| colors.iter().map(|color| format!("{color:?}")).collect())
        };
        let public = Observation::public(game);
        let ogre = public
            .opponent_cards
            .iter()
            .find(|c| c.id == game.state[public_ogre].id.0 as i32)
            .unwrap();
        assert_eq!(ogre.colors, names(colors[a.0]));
        for viewer in [a, b] {
            game.refresh_priority_actions(viewer);
            let hand = hands[viewer.0];
            let expected = colors[viewer.0];
            let obs = Observation::for_player(game, viewer);
            let own: Vec<_> = obs
                .agent_cards
                .iter()
                .filter(|c| c.zone == ZoneType::Hand)
                .collect();
            assert_eq!(own.len(), 1);
            assert_eq!(own[0].id, game.state[hand].id.0 as i32);
            assert_eq!(own[0].colors, names(expected));
            assert!(obs.opponent_cards.iter().all(|c| c.zone != ZoneType::Hand));

            let mut scalar = PackedRows::new(&arrays);
            scalar.append(&obs, &config).unwrap();
            let mut packed = PackedRows::new(&arrays);
            packed.append_game(game, viewer, &config).unwrap();
            for (name, table) in scalar.tables() {
                assert_eq!(
                    packed.table(name).offsets,
                    table.offsets,
                    "{viewer:?} {name}"
                );
                assert_eq!(packed.table(name).values, table.values, "{viewer:?} {name}");
            }

            let scene = admitted_scene(game, true);
            for (owned, definition, colors) in [
                (1, Some(game.state[hand].definition_id.0), expected),
                (0, None, &[][..]),
            ] {
                let mut nodes = scene.nodes.iter().filter(|n| {
                    matches!(&n.data, NodeData::Object(row) if row.zone == ZoneType::Hand as i32 + 1 && row.viewer_owns == owned)
                });
                let node = nodes.next().unwrap();
                assert!(nodes.next().is_none());
                assert_eq!(node.definition, definition);
                let mut facts = node
                    .programs
                    .iter()
                    .filter(|p| p.first() == Some(&TextTerm::EffectiveColors.word()));
                let wanted = (!colors.is_empty())
                    .then(|| fact(TextTerm::EffectiveColors, program(&colors).unwrap()));
                assert_eq!(facts.next(), wanted.as_ref());
                assert!(facts.next().is_none());
            }
        }
    };

    check(&mut game, [&[], &[]]);
    let red = game
        .scenario_force_battlefield(a, "Painter's Servant", true)
        .unwrap();
    game.state.permanents[red].as_mut().unwrap().chosen =
        Some(ValueChoice::Color(Color::Red).into());
    check(&mut game, [&[], &[Color::Red]]);
    let blue = game
        .scenario_force_battlefield(b, "Painter's Servant", true)
        .unwrap();
    game.state.permanents[blue].as_mut().unwrap().chosen =
        Some(ValueChoice::Color(Color::Blue).into());
    let painted = &[Color::Blue, Color::Red];
    check(&mut game, [painted, painted]);
    let object = game.permanent_object(blue).unwrap();
    game.apply_continuous(
        None,
        b,
        [Affected::Object(object)],
        Modification::LoseAllAbilities,
        EffectDuration::EndOfTurn,
    );
    check(&mut game, [painted, painted]);
    game.move_object(object, ZoneType::Graveyard);
    check(&mut game, [&[], &[Color::Red]]);
    for color in [Color::White, Color::Black, Color::Green] {
        game.state.permanents[red].as_mut().unwrap().chosen =
            Some(ValueChoice::Color(color).into());
        let mut ogre_colors = [Color::Red, color];
        ogre_colors.sort_unstable();
        check(&mut game, [&ogre_colors, &[color]]);
    }
}

#[test]
fn scene_and_text_show_reserved_returns_until_payment_completes() {
    use crate::{
        agent::continuation::kind,
        state::{
            ability::PaymentCost,
            card::{AdditionalCost, CardType, SacrificeCost},
            predicate::CardPredicate,
        },
    };

    let [payer, opponent] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture(&["Gray Ogre", "Mountain", "Forest"]);
    let spell = hand_card(&mut game, payer, "Gray Ogre");
    game.state[spell].additional_costs = vec![AdditionalCost::Pay(PaymentCost::ReturnToHand(
        SacrificeCost {
            count: 2,
            predicate: CardPredicate::card_type(CardType::Land),
            another: false,
            attached_to_source: false,
        },
    ))];
    let stolen = game
        .scenario_force_battlefield(opponent, "Mountain", true)
        .unwrap();
    let owned = game
        .scenario_force_battlefield(payer, "Forest", true)
        .unwrap();
    game.scenario_force_battlefield(payer, "Island", true)
        .unwrap();
    let [stolen, owned] = [stolen, owned].map(|id| game.permanent_object(id).unwrap());
    let [stolen_card, owned_card] = [stolen, owned].map(|id| game.state.card_of(id).unwrap());
    gain_control_until_end_of_turn(&mut game, payer, stolen);
    game.state
        .mana_pool_mut(payer)
        .add(&Mana::parse("2R"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == spell),
    );

    for (remaining, pick) in [(2, stolen), (1, owned)] {
        let scene = project(&game).unwrap().admit().unwrap();
        assert!(ask_text(&scene).contains(&AskTerm::ReturnToHand.word()));
        assert_eq!(scene.ask.remaining, Some(remaining));
        let context = game.decision_context(payer).unwrap();
        assert!(context
            .instruction
            .contains(&format!("{remaining} still owed, including this one")));
        let frames = game.continuation_frames(payer);
        let announcement = frames
            .iter()
            .find(|frame| frame.kind == kind::ANNOUNCEMENT)
            .unwrap();
        let balance = (TokenKind::Text as u16, name_value("returns remaining"));
        assert!(announcement
            .effect_execution
            .windows(2)
            .any(|words| { words == [balance, (TokenKind::Integer as u16, remaining)] }));
        assert!(context
            .pending
            .contains(&format!("{remaining} still to return to hand.")));

        let returned: Vec<_> = answers(&scene, "returned").collect();
        if remaining == 2 {
            assert!(returned.is_empty());
            assert!(context.paid.is_empty());
        } else {
            let [edge] = returned[..] else {
                panic!("expected one reserved return")
            };
            assert_eq!(edge.source, scene.ask.holder);
            assert_eq!(
                scene.nodes[edge.target].definition,
                Some(game.state[stolen].definition_id.0)
            );
            assert!(!game.action_space().unwrap().actions.iter().any(|action| {
                matches!(action, Action::SelectCard { object, .. } if *object == stolen)
            }));
            let phrase = "Mountain, returned to its owner's hand when the payment completes";
            assert!(context.pending.iter().any(|line| line.contains(phrase)));
            assert_eq!(context.paid.len(), 1);
            assert_eq!(context.paid[0].phrase, phrase);
        }
        for permanent in [stolen, owned] {
            assert_eq!(
                game.state.zones.zone_of(permanent),
                Some(ZoneType::Battlefield)
            );
        }
        step_offer(
            &mut game,
            |action| matches!(action, Action::SelectCard { object, .. } if *object == pick),
        );
    }

    let scene = project(&game).unwrap().admit().unwrap();
    assert!(!game.state.stack_objects.is_empty());
    assert!(game.pending_choice.is_none());
    assert_eq!(scene.ask.remaining, None);
    assert_eq!(answers(&scene, "returned").count(), 0);
    for (owner, card) in [(opponent, stolen_card), (payer, owned_card)] {
        assert!(game
            .state
            .zones
            .zone_objects(ZoneType::Hand, owner)
            .contains(game.state.object_of(card)));
    }
}

#[test]
fn cast_from_objects_projects_each_live_zone() {
    use crate::{
        agent::{
            continuation::kind, observation_encoder::ObservationEncoderConfig,
            observation_rows::InputRows,
        },
        flow::decision::EffectFrame,
        state::ability::{CastFrom, CastWindow},
    };

    let player = PlayerId(0);
    for (exile, graveyard) in [(true, false), (false, true), (true, true)] {
        let mut game = priority_fixture(&["Gray Ogre", "Lightning Bolt", "Giant Growth"]);
        let ogre = hand_card(&mut game, player, "Gray Ogre");
        let bolt = hand_card(&mut game, player, "Lightning Bolt");
        let growth = hand_card(&mut game, player, "Giant Growth");
        let mut frame = EffectFrame::new(
            player,
            vec![Effect::MayCast(Box::new(
                CastWindow::new(CastFrom::Objects(ObjectSelector::Selected)).free(),
            ))],
        );
        let departed = game.move_object(growth, ZoneType::Exile);
        game.move_object(departed, ZoneType::Hand);
        frame.selected.push(departed);
        if exile {
            frame.selected.push(game.move_object(ogre, ZoneType::Exile));
        }
        if graveyard {
            frame
                .selected
                .push(game.move_object(bolt, ZoneType::Graveyard));
        }
        game.run_frame(frame);
        game.publish_action_space(game.suspended_decision_action_space().unwrap());

        let scene = project(&game).unwrap().admit().unwrap();
        let observation = Observation::for_player(&game, player);
        InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
        let frames = game.build_continuation_frames(player, true);
        let decision = frames
            .iter()
            .find(|frame| frame.kind == kind::OBLIGATION)
            .unwrap();
        let description = decision.effect_execution_description.as_deref().unwrap();
        for (zone, name, expected) in [
            (ZoneType::Exile, "cast from exile", exile),
            (ZoneType::Graveyard, "cast from graveyard", graveyard),
        ] {
            let zone = program(&zone).unwrap();
            assert_eq!(
                ask_text(&scene)
                    .windows(zone.len())
                    .any(|part| part == zone),
                expected
            );
            let token = (TokenKind::Text as u16, name_value(name));
            let references = decision
                .effect_execution
                .iter()
                .filter(|word| **word == token)
                .count();
            assert_eq!(references, usize::from(expected));
            assert_eq!(description.contains(name), expected);
        }
    }
}

fn flashback_fixture(card: &str, mana: &str, iroh: bool) -> (Game, ObjectId) {
    let player = PlayerId(0);
    let mut game = priority_fixture(&[card, "Iroh, Grand Lotus", "Forest"]);
    if iroh {
        game.scenario_force_battlefield(player, "Iroh, Grand Lotus", true)
            .unwrap();
    }
    if card == "Rockalanche" {
        game.scenario_force_battlefield(player, "Forest", false)
            .unwrap();
        game.scenario_force_battlefield(player, "Island", false)
            .unwrap();
    }
    let object = hand_card(&mut game, player, card);
    let object = game.move_object(object, ZoneType::Graveyard);
    game.state.players[player.0]
        .mana_pool
        .add(&Mana::parse(mana), None);
    game.scenario_refresh_priority().unwrap();
    (game, object)
}

#[test]
fn a_harmonize_offer_sits_beside_flashback_and_its_tap_has_a_payer() {
    // Iroh grants flashback; the printed harmonize keeps its own name.
    let (mut game, object) = flashback_fixture("Channeled Dragonfire", "7RR", true);
    let scene = project(&game).unwrap().admit().unwrap();
    let actions = &game.action_space().unwrap().actions;
    let harmonize = program(&PlayKeyword::Harmonize).unwrap();
    let (named, other): (Vec<_>, Vec<_>) = offers(&scene)
        .filter(|offer| {
            matches!(
                actions[offer.offered.unwrap()],
                Action::CastSpell { object: card, .. } if card == object
            )
        })
        .partition(|offer| {
            offer
                .literal
                .windows(harmonize.len())
                .any(|window| window == harmonize)
        });
    let ([offer], [flashback]) = (&named[..], &other[..]) else {
        panic!("expected one harmonize and one flashback offer")
    };
    assert!(!offer.literal.contains(&TextTerm::PrintedFlashback.word()));
    assert!(flashback
        .literal
        .contains(&TextTerm::GrantedFlashback.word()));
    game.step(offer.offered.unwrap()).unwrap();
    assert!(matches!(
        game.pending_choice,
        Some(PendingChoice::HarmonizeTap { .. })
    ));
    // Nothing is paid yet, and the spell on the stack is already harmonize.
    let observed = crate::agent::observation::Observation::new(&game, &[]);
    let [spell] = &observed.stack_objects[..] else {
        panic!("expected the announced spell")
    };
    assert_eq!(spell.cast_with.as_deref(), Some("Harmonize"));
    assert!(!spell.flashback);
    let scene = project(&game).unwrap().admit().unwrap();
    assert!(scene
        .nodes
        .iter()
        .any(|node| matches!(&node.data, NodeData::Player(player) if player.payer != 0)));
}

fn flashback_nodes(scene: &Scene) -> impl Iterator<Item = &Node> {
    let exile = program(&LeaveStack::Exile).unwrap();
    scene
        .nodes
        .iter()
        .filter(move |node| node.programs.contains(&exile))
}

/// CR 702.94a: the ask is about the miracle cost, and accepting is not a payment.
#[test]
fn scene_asks_a_miracle_reveal_as_a_miracle() {
    let player = PlayerId(0);
    let mut names = vec!["Lorehold, the Historian"];
    names.extend(["Lightning Bolt"; 20]);
    let mut game = priority_fixture(&names);
    game.scenario_force_battlefield(player, "Lorehold, the Historian", true)
        .unwrap();
    let bolt = (game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .iter())
    .copied()
    .find(|&object| game.state[object].name == "Lightning Bolt")
    .unwrap();
    game.state
        .zones
        .reposition(ZoneType::Library, player, bolt, usize::MAX);
    game.state.turn.history[player.0].cards_drawn = 0;
    game.draw_cards(player, 1);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    let ask = ask_text(&scene);
    assert!(ask.contains(&AskTerm::Miracle.word()));
    assert!(!ask.contains(&AskTerm::MayPay.word()));
    let paid = TextTerm::PayCost.word();
    assert!(offers(&scene).all(|offer| !offer.literal.contains(&paid)));
}

#[test]
fn scene_distinguishes_equal_price_warp_and_normal_casts() {
    let player = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "Tannuk, Steadfast Second"]);
    game.scenario_force_battlefield(player, "Tannuk, Steadfast Second", true)
        .unwrap();
    let ogre = hand_card(&mut game, player, "Gray Ogre");
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("2R"), None);
    game.scenario_refresh_priority().unwrap();

    let warp = program(&crate::state::permission::PlayKeyword::Warp).unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let actions = &game.action_space().unwrap().actions;
    let casts: Vec<_> = offers(&scene)
        .filter(|offer| matches!(actions[offer.offered.unwrap()], Action::CastSpell { object, .. } if object == ogre))
        .collect();
    let [normal, warped] = casts[..] else {
        panic!("expected normal and Warp offers");
    };
    assert_eq!(normal.target, warped.target);
    assert!(!normal.literal.windows(warp.len()).any(|part| part == warp));
    let mut price = program(&ManaCost::parse("{2}{R}")).unwrap();
    price.extend(warp);
    assert!(warped
        .literal
        .ends_with(&literal(Some(TextTerm::PayCost.word()), price)));
    for (offer, expected) in [(normal, false), (warped, true)] {
        let mut branch = game.clone();
        branch.step(offer.offered.unwrap()).unwrap();
        let Some(StackObject::Spell(spell)) = branch.state.stack_objects.last() else {
            panic!("expected announced Ogre");
        };
        assert_eq!(spell.spent.total(), 3);
        assert_eq!(
            spell
                .spent
                .was_cast_with(crate::state::permission::PlayKeyword::Warp),
            expected
        );
    }
}

#[test]
fn scene_offers_warp_exile_recast_only_on_a_later_turn() {
    use crate::{agent::play_grant::PlayGrantTerms, state::permission::PlayKeyword};

    let player = PlayerId(0);
    let mut game = priority_fixture(&["Bygone Colossus", "High Fae Trickster"]);
    game.scenario_force_battlefield(player, "High Fae Trickster", true)
        .unwrap();
    let card = hand_card(&mut game, player, "Bygone Colossus");
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("3"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == card),
    );
    let first_turn = game.state.turn.turn_number;
    let pass = |a: &Action| {
        matches!(
            a,
            Action::PassPriority { .. } | Action::DeclareAttacker { attack: None, .. }
        )
    };
    let exiled = (0..64)
        .find_map(|_| {
            let exile = game.state.zones.zone_objects(ZoneType::Exile, player);
            if let Some(&object) = exile.iter().next() {
                return Some(object);
            }
            step_offer(&mut game, pass);
            None
        })
        .expect("Warp exiles Colossus on the first end step");
    assert_eq!(game.state.turn.turn_number, first_turn);
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("9"), None);
    assert_eq!(game.action_space().unwrap().player, Some(player));
    game.scenario_refresh_priority().unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let obs = Observation::for_player(&game, player);
    let grant = obs
        .agent_cards
        .iter()
        .chain(&obs.opponent_cards)
        .find_map(|row| row.cast_permissions.first())
        .unwrap();
    assert_eq!(grant.after_turn, Some(first_turn));
    let terms = program(&PlayGrantTerms::of(grant, obs.agent.id)).unwrap();
    assert!(scene
        .nodes
        .iter()
        .any(|node| node.programs.contains(&terms)));
    let cast =
        |action: &Action| matches!(action, Action::CastSpell { object, .. } if *object == exiled);
    assert!(!offers(&scene)
        .any(|offer| cast(&game.action_space().unwrap().actions[offer.offered.unwrap()])));

    for _ in 0..64 {
        if game.state.turn.turn_number > first_turn && game.can_cast_sorceries(player) {
            break;
        }
        step_offer(&mut game, pass);
    }
    assert!(game.can_cast_sorceries(player));
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("9"), None);
    game.scenario_refresh_priority().unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let matching: Vec<_> = offers(&scene)
        .filter(|offer| cast(&game.action_space().unwrap().actions[offer.offered.unwrap()]))
        .collect();
    let [offer] = matching[..] else {
        panic!("expected exactly one later Scene offer for the exiled Colossus");
    };
    let warp = program(&PlayKeyword::Warp).unwrap();
    assert!(!offer.literal.windows(warp.len()).any(|part| part == warp));
    let price = literal(
        Some(TextTerm::PayCost.word()),
        program(&ManaCost::parse("{9}")).unwrap(),
    );
    assert!(offer.literal.ends_with(&price));
    game.step(offer.offered.unwrap()).unwrap();
    let Some(StackObject::Spell(spell)) = game.state.stack_objects.last() else {
        panic!("expected announced Colossus");
    };
    assert_eq!(spell.spent.total(), 9);
    assert!(!spell.spent.was_cast_with(PlayKeyword::Warp));
}

#[test]
fn scene_prices_both_flashback_routes_and_shows_the_stack_exit() {
    let (game, object) = flashback_fixture("Fire Nation Attacks", "8R", true);
    let scene = project(&game).unwrap().admit().unwrap();
    let actions = &game.action_space().unwrap().actions;
    let casts: Vec<_> = offers(&scene)
        .filter(|offer| {
            matches!(actions[offer.offered.unwrap()],
            Action::CastSpell { object: card, .. } if card == object)
        })
        .collect();
    assert_eq!(casts.len(), 2);
    assert_eq!(casts[0].target, casts[1].target);
    for offer in casts {
        let slot = offer.offered.unwrap();
        let (mana, left, role) = match game.resolved_play_route(&actions[slot]).unwrap() {
            PlayRoute::SelfCard(_) => ("{8}{R}", 0, TextTerm::PrintedFlashback),
            PlayRoute::Static { .. } => ("{4}{R}", 4, TextTerm::GrantedFlashback),
            route => panic!("unexpected route {route:?}"),
        };
        let mut price = program(&ManaCost::parse(mana)).unwrap();
        price.push(role.word());
        let clause = literal(Some(TextTerm::PayCost.word()), price);
        assert!(offer
            .literal
            .windows(clause.len())
            .any(|words| words == clause));
        let mut branch = game.clone();
        branch.step(slot).unwrap();
        assert_eq!(branch.state.players[0].mana_pool.total(), left);
        let stack = project(&branch).unwrap().admit().unwrap();
        assert_eq!(flashback_nodes(&stack).count(), 1);
        let spell = branch.state.stack_objects.last().unwrap().as_target();
        let Target::StackSpell(stacked) = spell else {
            panic!("expected a spell")
        };
        let mut bounce = branch.clone();
        let arrival = bounce.move_object(stacked, ZoneType::Hand);
        assert_eq!(bounce.state.zones.zone_of(arrival), Some(ZoneType::Exile));

        let mut copied = branch.clone();
        copied
            .copy_stack_object(spell, PlayerId(0), &[], None)
            .unwrap();
        let stack = project(&copied).unwrap().admit().unwrap();
        assert_eq!(flashback_nodes(&stack).count(), 1);
        assert!(matches!(
            &flashback_nodes(&stack).next().unwrap().data,
            NodeData::Object(data) if data.is_copy == 0
        ));

        while !branch.state.stack_objects.is_empty() {
            step_offer(&mut branch, |a| matches!(a, Action::PassPriority { .. }));
        }
        let exile = branch
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0));
        assert_eq!(exile.len(), 1);
        assert_eq!(branch.state[exile[0]].name, "Fire Nation Attacks");
    }
}

#[test]
fn scene_reads_lone_flashback_offers_and_the_announced_spell() {
    for (name, mana, iroh, role) in [
        (
            "Fire Nation Attacks",
            "4R",
            true,
            TextTerm::GrantedFlashback,
        ),
        (
            "Fire Nation Attacks",
            "8R",
            false,
            TextTerm::PrintedFlashback,
        ),
        ("Lightning Bolt", "R", true, TextTerm::GrantedFlashback),
        ("Rockalanche", "5G", false, TextTerm::PrintedFlashback),
    ] {
        let (mut game, object) = flashback_fixture(name, mana, iroh);
        let scene = project(&game).unwrap().admit().unwrap();
        let actions = &game.action_space().unwrap().actions;
        let [offer] = offers(&scene)
            .filter(|offer| {
                matches!(
                    actions[offer.offered.unwrap()],
                    Action::CastSpell { object: card, .. } if card == object
                )
            })
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one flashback offer for {name} with {mana}")
        };
        assert!(offer
            .literal
            .ends_with(&program(&LeaveStack::Exile).unwrap()));
        assert!(offer.literal.contains(&role.word()));
        game.step(offer.offered.unwrap()).unwrap();
        let scene = project(&game).unwrap().admit().unwrap();
        let [node] = flashback_nodes(&scene).collect::<Vec<_>>()[..] else {
            panic!("expected a flashback spell")
        };
        if name == "Rockalanche" {
            assert!(std::ptr::eq(&scene.nodes[scene.ask.holder], node));
            assert!(matches!(&node.data, NodeData::Object(data) if data.stack_depth == 1));
        }
    }
}

#[test]
fn scene_binds_each_force_of_negation_payment_and_keeps_the_hand_private() {
    let mut game =
        priority_fixture(&["Force of Negation", "Counterspell", "Opt", "Lightning Bolt"]);
    let active = PlayerId(0);
    let opponent = PlayerId(1);
    let force = hand_card(&mut game, opponent, "Force of Negation");
    let candidates = ["Counterspell", "Opt"].map(|name| hand_card(&mut game, opponent, name));
    let bolt = hand_card(&mut game, active, "Lightning Bolt");
    game.state.players[0].mana_pool.add(&Mana::parse("R"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == bolt),
    );
    step_offer(
        &mut game,
        |a| matches!(a, Action::ChooseTarget { target: Target::Player(p), .. } if *p == opponent),
    );
    let before = project(&game).unwrap().admit().unwrap();
    assert_eq!(before.viewer, active);
    let [hand] = before
        .nodes
        .iter()
        .filter(|node| {
            matches!(&node.data,
        NodeData::Object(data) if data.zone == ZoneType::Hand as i32 + 1 && data.viewer_owns == 0)
        })
        .collect::<Vec<_>>()[..]
    else {
        panic!("expected one concealed opponent hand")
    };
    assert_eq!(hand.definition, None);
    assert_eq!(hand.count, 3.);
    step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == force),
    );
    step_offer(&mut game, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::StackSpell(_),
                ..
            }
        )
    });
    let scene = project(&game).unwrap().admit().unwrap();
    assert_eq!(scene.viewer, opponent);
    assert!(ask_text(&scene).contains(&AskTerm::ExileFromHand.word()));
    assert_eq!(offers(&scene).count(), 2);
    for offer in offers(&scene) {
        let slot = offer.offered.unwrap();
        let Action::SelectCard { object, .. } = game.action_space().unwrap().actions[slot] else {
            panic!("expected a card payment")
        };
        assert!(candidates.contains(&object));
        assert_eq!(
            scene.nodes[offer.target].definition,
            Some(game.state[object].definition_id.0)
        );
        let mut branch = game.clone();
        branch.step(slot).unwrap();
        while !branch.state.stack_objects.is_empty() {
            step_offer(&mut branch, |a| matches!(a, Action::PassPriority { .. }));
        }
        let exiled = |player| branch.state.zones.zone_objects(ZoneType::Exile, player);
        assert_eq!(
            branch.state[exiled(opponent)[0]].name,
            game.state[object].name
        );
        assert_eq!(branch.state[exiled(active)[0]].name, "Lightning Bolt");
    }
}

/// A behold-and-exile pick is linked to the permanent, not revealed, and a
/// multi-behold cost shows how many distinct picks are still owed.
#[test]
fn scene_projects_behold_exile_and_remaining_picks() {
    let mut game = priority_fixture(&[
        "Champion of the Clachan",
        "Kindle the Inner Flame",
        "Changeling Wayfinder",
    ]);
    let champion = hand_card(&mut game, PlayerId(0), "Champion of the Clachan");
    let wayfinder = hand_card(&mut game, PlayerId(0), "Changeling Wayfinder");
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse("3W"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == champion),
    );
    let scene = project(&game).unwrap().admit().unwrap();
    assert!(ask_text(&scene).contains(&AskTerm::Behold.word()));
    assert!(offers(&scene).count() >= 1);
    assert!(offers(&scene).all(|offer| offer.literal.contains(&AskTerm::ExileLinked.word())));
    assert!(offers(&scene).all(|offer| !offer.literal.contains(&TextTerm::Revealed.word())));
    assert!(!ask_text(&scene).contains(&TextTerm::Revealed.word()));
    let pick = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|a| matches!(a, Action::SelectCard { object, .. } if *object == wayfinder))
        .unwrap();
    assert_eq!(
        game.action_description(pick).as_deref(),
        Some("Exile Changeling Wayfinder to behold")
    );

    // Kindle the Inner Flame's flashback owes three distinct picks.
    let mut game = priority_fixture(&[
        "Kindle the Inner Flame",
        "Changeling Wayfinder",
        "Changeling Wayfinder",
        "Changeling Wayfinder",
    ]);
    for _ in 0..3 {
        hand_card(&mut game, PlayerId(0), "Changeling Wayfinder");
    }
    game.scenario_force_battlefield(PlayerId(0), "Changeling Wayfinder", true)
        .unwrap();
    let kindle = hand_card(&mut game, PlayerId(0), "Kindle the Inner Flame");
    let kindle = game.move_object(kindle, ZoneType::Graveyard);
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse("3R"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == kindle),
    );
    while game.action_space().is_some_and(|space| {
        !space
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { .. }))
    }) {
        game.step(0).unwrap();
    }
    let scene = project(&game).unwrap().admit().unwrap();
    let three = (TokenKind::Integer as u16, 3);
    assert!(
        ask_text(&scene).contains(&three),
        "three picks owed: {:?}",
        ask_text(&scene)
    );
}

#[test]
fn scene_hideaway_shares_the_exiled_card_with_each_controller() {
    use crate::{
        agent::{observation_encoder::ObservationEncoderConfig, observation_rows::InputRows},
        state::player::DecklistDisclosure,
    };

    let [owner, thief] = [PlayerId(0), PlayerId(1)];
    let legends = [
        "Quistis Trepe",
        "Seifer Almasy",
        "Vaan, Street Thief",
        "Reno and Rude",
    ];
    let mut game = priority_fixture(&[
        "Clive's Hideaway",
        "Gray Ogre",
        legends[0],
        legends[1],
        legends[2],
        legends[3],
    ]);
    for name in legends {
        game.scenario_force_battlefield(thief, name, true).unwrap();
    }
    let ogre = hand_card(&mut game, owner, "Gray Ogre");
    let ogre = game.move_object(ogre, ZoneType::Library);
    let physical_ogre = game.state.card_of(ogre).unwrap();
    let definition = game.state[ogre].definition_id.0;
    let hideaway = hand_card(&mut game, owner, "Clive's Hideaway");
    let physical_hideaway = game.state.card_of(hideaway).unwrap();
    game.refresh_priority_actions(owner);
    step_offer(
        &mut game,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == hideaway),
    );
    while !game.state.stack_objects.is_empty() && game.state.suspended_decision.is_none() {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    step_offer(
        &mut game,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
    );
    let exiled = game.state.object_of(physical_ogre);
    let source = game.state.object_of(physical_hideaway);
    let land = game.state.permanent_of(source).unwrap();
    assert_eq!(game.state.zones.zone_of(exiled), Some(ZoneType::Exile));

    let assert_visible = |game: &mut Game, viewer, visible: bool| {
        game.refresh_priority_actions(viewer);
        for card_frames in [false, true] {
            let scene = admitted_scene(game, card_frames);
            assert_eq!(scene.viewer, viewer);
            let [exile] = scene
                .nodes
                .iter()
                .filter(|node| matches!(&node.data, NodeData::Object(data) if data.zone == ZoneType::Exile as i32 + 1))
                .collect::<Vec<_>>()[..]
            else {
                panic!("expected one exiled object");
            };
            assert_eq!(exile.definition, visible.then_some(definition));
            assert!(
                matches!(&exile.data, NodeData::Object(data) if data.face_down == i32::from(visible))
            );
            if !visible {
                assert!(exile.programs.is_empty());
            }
        }
        let observation = Observation::for_player(game, viewer);
        InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
        assert_eq!(
            observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .any(|card| card.zone == ZoneType::Exile && card.face_down),
            visible,
            "exiled observation for {viewer:?}"
        );
    };
    assert_visible(&mut game, owner, true);
    assert_visible(&mut game, thief, false);

    let mut departed = game.clone();
    departed.move_object(source, ZoneType::Graveyard);
    assert_visible(&mut departed, owner, true);
    assert_visible(&mut departed, thief, false);

    gain_control_until_end_of_turn(&mut game, thief, source);
    assert_eq!(
        game.state.permanents[land].as_ref().unwrap().controller,
        thief
    );

    let mut departed = game.clone();
    departed.move_object(source, ZoneType::Graveyard);
    for viewer in [owner, thief] {
        assert_visible(&mut game, viewer, true);
        assert_visible(&mut departed, viewer, true);
        let mut sample = game.clone();
        sample.state.disclosure = DecklistDisclosure::Open;
        sample.determinize(viewer, 17).unwrap();
        assert_eq!(sample.state.zones.zone_of(exiled), Some(ZoneType::Exile));
        assert_visible(&mut sample, viewer, true);
    }

    *game.state.mana_pool_mut(thief) = Mana::parse("RR").into();
    let holder = game.state.priority.holder;
    game.refresh_priority_actions(holder);
    if holder != thief {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    step_offer(
        &mut game,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == land),
    );
    while !game.state.stack_objects.is_empty() && game.state.suspended_decision.is_none() {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    let scene = project(&game).unwrap().admit().unwrap();
    assert_eq!(scene.viewer, thief);
    let observation = Observation::for_player(&game, thief);
    InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    let offer = offers(&scene)
        .find(|offer| scene.nodes[offer.target].definition == Some(definition))
        .unwrap();
    game.step(offer.offered.unwrap()).unwrap();
    while !game.state.stack_objects.is_empty() {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    let ogre = game.state.object_of(physical_ogre);
    let creature = game.state.permanent_of(ogre).unwrap();
    assert_eq!(game.state[ogre].owner, owner);
    assert_eq!(
        game.state.permanents[creature].as_ref().unwrap().controller,
        thief
    );
}

#[test]
fn scene_boiling_rock_rioter_departed_graveyard_target_has_no_live_binding() {
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let opponent = PlayerId(1);
    let mut game = Game::new(
        vec![
            PlayerConfig::new(
                "owner",
                BTreeMap::from([("Mountain".into(), 39), ("Boiling Rock Rioter".into(), 1)]),
            ),
            PlayerConfig::new(
                "opponent",
                BTreeMap::from([("Mountain".into(), 39), ("Gray Ogre".into(), 1)]),
            ),
        ],
        631,
        false,
    );
    game.keep_opening_hands();
    let rioter = game
        .scenario_force_battlefield(owner, "Boiling Rock Rioter", true)
        .unwrap();
    let ogre = game
        .state
        .latest_objects()
        .find(|(_, object)| object.owner == opponent && object.name == "Gray Ogre")
        .unwrap()
        .0;
    let ogre = game.move_object(ogre, ZoneType::Graveyard);
    let definition = game.state[ogre].definition_id.0;
    game.refresh_priority_actions(owner);

    let target = Target::GraveyardCard(ogre);
    for action in [
        Action::ActivateAbility {
            player: owner,
            permanent: rioter,
            ability_index: 0,
        },
        Action::ChooseTarget {
            player: owner,
            target,
        },
        Action::SelectCard {
            player: owner,
            object: game.permanent_object(rioter).unwrap(),
        },
    ] {
        let space = game.action_space().unwrap();
        let index = space
            .actions
            .iter()
            .position(|offer| *offer == action)
            .unwrap_or_else(|| panic!("expected {action:?} in {space:?}"));
        game.step(index).unwrap();
    }
    let [ability] = game.state.stack_objects.as_slice() else {
        panic!("expected one pending Rioter activation");
    };
    assert_eq!(ability.targets(), [target]);

    for zone in [ZoneType::Graveyard, ZoneType::Exile] {
        if zone == ZoneType::Exile {
            game.move_object(ogre, zone);
        }
        for viewer in [owner, opponent] {
            game.refresh_priority_actions(viewer);
            for card_frames in [false, true] {
                let scene = admitted_scene(&game, card_frames);
                assert_eq!(scene.viewer, viewer);
                let edges: Vec<_> = answers(&scene, "target")
                    .filter(|edge| matches!(&scene.nodes[edge.source].data, NodeData::Effect(data) if data.stack_depth == 1))
                    .collect();
                let [edge] = edges.as_slice() else {
                    panic!("expected one target binding for {viewer:?} in {zone:?}, got {edges:?}");
                };
                let node = &scene.nodes[edge.target];
                if zone == ZoneType::Graveyard {
                    assert_eq!(node.definition, Some(definition));
                    assert!(
                        matches!(&node.data, NodeData::Object(data) if data.zone == zone as i32 + 1)
                    );
                } else {
                    assert_eq!(node.definition, None);
                    assert_eq!(
                        node.data,
                        NodeData::Object(ObjectNode {
                            frame: card_frames.then(CardFrame::default),
                            ..Default::default()
                        })
                    );
                    assert!(scene.nodes.iter().any(|node| node.definition == Some(definition)
                        && matches!(&node.data, NodeData::Object(data) if data.zone == zone as i32 + 1)));
                }
            }
        }
    }
}

#[test]
fn every_designation_has_its_own_flag_word() {
    use crate::state::permanent::Designation;
    let words: std::collections::HashSet<_> = Designation::ALL
        .into_iter()
        .map(|designation| super::designation_term(designation).word())
        .collect();
    assert_eq!(words.len(), Designation::ALL.len());
}

#[test]
fn scene_keeps_the_prepared_designation_on_the_phased_out_source() {
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let deck = BTreeMap::from([
        ("Mountain".into(), 32),
        ("Goblin Glasswright".into(), 4),
        ("Gray Ogre".into(), 4),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        652,
        false,
    );
    game.keep_opening_hands();
    let glasswright = game
        .state
        .latest_objects()
        .find(|(_, object)| object.owner == owner && object.name == "Goblin Glasswright")
        .unwrap()
        .0;
    let prepared = game.move_object(glasswright, ZoneType::Battlefield);
    let ogre = game
        .scenario_force_battlefield(owner, "Gray Ogre", true)
        .unwrap();
    let unprepared = game.permanent_object(ogre).unwrap();
    game.refresh_priority_actions(owner);
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(scene.nodes.iter().any(|node| {
            matches!(&node.data, NodeData::Object(data) if data.zone == ZoneType::Exile as i32 + 1 && data.is_token == 1)
        }));
    }
    let phased =
        [prepared, unprepared].map(|object| game.lookup_current_permanent(object).unwrap());
    game.phase_out(phased);
    game.refresh_priority_actions(owner);

    let scene = project(&game).unwrap().admit().unwrap();
    let with_flag = |term: TextTerm| {
        scene
            .nodes
            .iter()
            .filter(|node| {
                matches!(&node.data, NodeData::Object(data) if data.zone == ZoneType::Battlefield as i32 + 1)
                    && node.programs.iter().any(|text| text == &[term.word()])
            })
            .map(|node| node.definition.unwrap())
            .collect::<Vec<_>>()
    };
    let glasswright = game.state[prepared].definition_id.0;
    let ogre = game.state[unprepared].definition_id.0;
    assert_eq!(with_flag(TextTerm::Prepared), [glasswright]);
    let phased = with_flag(TextTerm::PhasedOut);
    assert_eq!(phased.len(), 2);
    assert!(phased.contains(&glasswright) && phased.contains(&ogre));
}

#[test]
fn scene_shows_blockerless_attacker_and_blocker_after_its_attacker_leaves() {
    use crate::{
        flow::{
            combat::{AttackTarget, CombatState},
            turn::PhaseKind,
        },
        state::player::PlayerConfig,
    };
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let defender = PlayerId(1);
    let deck = BTreeMap::from([("Mountain".into(), 36), ("Gray Ogre".into(), 4)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("defender", deck),
        ],
        652,
        false,
    );
    game.keep_opening_hands();
    let attacker = game
        .scenario_force_battlefield(owner, "Gray Ogre", true)
        .unwrap();
    game.state.permanents[attacker].as_mut().unwrap().attacking = true;
    game.state.turn.current_phase = PhaseKind::Combat as usize;
    game.state.turn.current_step = 2;
    game.state.turn.turn_based_actions_complete = true;
    game.state.combat = Some(Box::new(CombatState {
        attack_targets: vec![(attacker, Some(AttackTarget::Player(defender)))],
        ..Default::default()
    }));
    game.refresh_priority_actions(owner);

    assert!(game.make_attacker_blocked(attacker));
    let scene = project(&game).unwrap();
    assert!(scene.nodes.iter().any(|node| matches!(&node.data, NodeData::Object(data) if data.attacking == 1 && data.blocked == 1)));
    let blocks = variant("Edge::Blocks");
    assert!(scene.edges.iter().all(|edge| edge.kind != blocks));

    game.create_token_blocking("token.soldier", defender, attacker)
        .unwrap();
    let scene = project(&game).unwrap();
    assert_eq!(
        scene
            .edges
            .iter()
            .filter(|edge| edge.kind == blocks)
            .count(),
        1
    );
    assert!(scene.nodes.iter().any(|node| matches!(&node.data, NodeData::Object(data) if data.is_token == 1 && data.blocking == 1)));

    let object = game.permanent_object(attacker).unwrap();
    game.remove_permanent_from_combat(attacker);
    game.move_object(object, ZoneType::Graveyard);
    let scene = project(&game).unwrap();
    assert!(scene.edges.iter().all(|edge| edge.kind != blocks));
    assert!(scene.nodes.iter().any(|node| matches!(&node.data, NodeData::Object(data) if data.is_token == 1 && data.blocking == 1)));
}

#[test]
fn scene_prices_iroh_flashback_offers_in_native_order() {
    use crate::{decision::Command, search_state::witness, state::player::PlayerConfig};
    use std::collections::BTreeMap;

    let deck = BTreeMap::from([
        ("Island".into(), 37),
        ("Iroh, Grand Lotus".into(), 1),
        ("Inspiration from Beyond".into(), 1),
        ("Revenge of the Rats".into(), 1),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("caster", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        161,
        false,
    );
    game.keep_opening_hands();
    let caster = game.active_player();
    while !game.can_cast_sorceries(caster) {
        let space = game.action_space().unwrap();
        let pass = space
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }))
            .unwrap();
        game.step(pass).unwrap();
    }
    game.scenario_clear_hand(caster);
    game.scenario_force_battlefield(caster, "Iroh, Grand Lotus", true)
        .unwrap();
    let spells = ["Inspiration from Beyond", "Revenge of the Rats"].map(|name| {
        game.scenario_force_card_in_hand(caster, name).unwrap();
        let object = *game
            .state
            .zones
            .zone_objects(ZoneType::Hand, caster)
            .last()
            .unwrap();
        game.move_object(object, ZoneType::Graveyard)
    });
    *game.state.mana_pool_mut(caster) = Mana::parse("5BBUU").into();
    game.scenario_refresh_priority().unwrap();

    let actions = &game.action_space().unwrap().actions;
    let frame = game.semantic_decision_frame().unwrap();
    let observation = Observation::for_player(&game, caster);
    let exile = program(&LeaveStack::Exile).unwrap();
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(offers(&scene)
            .map(|edge| edge.offered.unwrap())
            .eq(0..actions.len()));
        for (object, costs) in spells.into_iter().zip([&[7, 3][..], &[4]]) {
            let casts: Vec<_> = offers(&scene)
                .filter(|edge| matches!(actions[edge.offered.unwrap()], Action::CastSpell { object: card, .. } if card == object))
                .collect();
            assert_eq!(casts.len(), costs.len());
            for (edge, &cost) in casts.iter().zip(costs) {
                let slot = edge.offered.unwrap();
                assert_eq!(
                    observation.action_space.actions[slot].route_mana_value,
                    Some(cost)
                );
                assert_eq!(edge.target, casts[0].target);
                assert!(edge.literal.contains(&TextTerm::PayCost.word()));
                let amount = number(cost.into());
                assert!(edge
                    .literal
                    .windows(amount.len())
                    .any(|words| words == amount));
                assert!(edge.literal.ends_with(&exile));

                let mut native = game.clone();
                native.step(slot).unwrap();
                native.take_observation_events();
                let mut command = game.clone();
                command
                    .execute_semantic_command(&Command {
                        command_id: "scene-cast-price".into(),
                        expected_revision: frame.revision,
                        offer_id: frame.offers[slot].id.0,
                        object_preconditions: vec![],
                    })
                    .unwrap();
                assert!(witness(&native) == witness(&command), "cast offer {slot}");
                let next = admitted_scene(&command, card_frames);
                assert!(next.nodes.iter().any(|node| node.programs.contains(&exile)));
            }
            if casts.len() == 2 {
                assert_ne!(casts[0].literal, casts[1].literal);
            }
        }
    }
}

#[test]
fn scene_projects_a_double_faced_permanent_under_a_temporary_token_copy() {
    use crate::{
        flow::decision::EffectFrame,
        state::{effect::EffectDuration, player::PlayerConfig},
    };
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let deck = BTreeMap::from([("Island".into(), 36), ("Delver of Secrets".into(), 4)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        609,
        false,
    );
    game.keep_opening_hands();
    let delver = game
        .scenario_force_battlefield(owner, "Delver of Secrets", true)
        .unwrap();
    let zombie = game.create_token("token.zombie", owner).unwrap();
    let object = game.permanent_object(delver).unwrap();
    let mut frame = EffectFrame::new(
        owner,
        vec![Effect::BecomeCopy {
            what: ObjectSelector::This,
            of: ObjectSelector::Selected,
            exceptions: vec![],
            retain_ability: false,
            duration: Some(EffectDuration::EndOfTurn),
        }],
    );
    frame.bind_source(Some(object), Some(object));
    frame.selected.push(game.permanent_object(zombie).unwrap());
    game.run_frame(frame);
    game.refresh_priority_actions(owner);

    assert_eq!(
        game.characteristics(delver).name,
        game.characteristics(zombie).name
    );
    let scene = project(&game).unwrap().admit().unwrap();
    assert!(scene.nodes.iter().any(|node| {
        matches!(&node.data, NodeData::Effect(_))
            && node.programs[0].first() == Some(&TextTerm::Copy.word())
    }));
}

#[test]
fn life_payment_scene_keeps_the_highest_payable_amount() {
    use crate::{
        flow::decision::EffectFrame,
        state::{card::ValueChoiceKind, player::PlayerConfig},
    };
    use std::collections::BTreeMap;

    let chooser = PlayerId(0);
    let deck = BTreeMap::from([("Forest".into(), 40)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("chooser", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        609,
        false,
    );
    game.keep_opening_hands();
    game.scenario_set_life(chooser, i32::MAX);
    game.run_frame(EffectFrame::new(
        chooser,
        vec![Effect::ChooseValue {
            kind: ValueChoiceKind::LifeToPay,
            effects: vec![],
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    let last_group = offers(&scene).last().unwrap();
    assert_eq!(
        last_group.literal.last(),
        Some(&(TokenKind::Integer as u16, i32::MAX)),
    );
}

#[test]
fn anchor_word_scene_offers_each_word() {
    use crate::{
        flow::decision::EffectFrame,
        state::{card::ValueChoiceKind, player::PlayerConfig},
    };
    use std::collections::BTreeMap;

    let chooser = PlayerId(0);
    let deck = BTreeMap::from([("Forest".into(), 40)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("chooser", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        609,
        false,
    );
    game.keep_opening_hands();
    game.run_frame(EffectFrame::new(
        chooser,
        vec![Effect::ChooseValue {
            kind: ValueChoiceKind::AnchorWord(vec!["Abzan".into(), "Mardu".into()]),
            effects: vec![],
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    let words: Vec<_> = offers(&scene).map(|offer| offer.literal.clone()).collect();
    assert_eq!(words.len(), 2);
    assert_ne!(words[0], words[1]);
}

#[test]
fn concealed_manifest_has_the_same_scene_for_different_printings() {
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let deck = BTreeMap::from([
        ("Forest".into(), 20),
        ("Pop Quiz".into(), 20),
        ("Scavenger Regent".into(), 20),
    ]);
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("owner", deck),
        PlayerConfig::new("viewer", BTreeMap::from([("Island".into(), 40)]))
            .with_sideboard(BTreeMap::from([("Combustion Technique".into(), 1)])),
    ]);
    setup.decklists = DecklistMode::Closed;
    let mut root = Game::new(setup, 609, false);
    root.keep_opening_hands();
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    root.scenario_clear_hand(owner);
    let views = ["Forest", "Pop Quiz", "Scavenger Regent"].map(|name| {
        let mut game = root.clone();
        let object = game
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .copied()
            .find(|object| game.state[*object].name == name)
            .unwrap();
        let manifest = game.manifest(object, owner);
        let permanent = game.state.permanent_of(manifest).unwrap();
        game.change_counters(permanent, CounterKind::PlusOnePlusOne, 1);
        let hit = crate::flow::turn::CombatHitSource {
            player: viewer,
            source: game.snapshot_current_permanent(manifest).unwrap(),
        };
        game.state.record_combat_hit_source(hit);
        game.publish_action_space(game.priority_action_space(viewer));
        let scene = admitted_scene(&game, true);
        let [face] = scene
            .nodes
            .iter()
            .filter(|node| matches!(&node.data, NodeData::Object(data) if data.face_down == 1))
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one face-down permanent");
        };
        let hit = answers(&scene, "dealt_combat_damage_to").next().unwrap();
        assert!(scene.nodes[hit.target].programs.iter().any(|entry| entry.first() == Some(&TextTerm::CombatDamageSource.word())));
        assert_eq!(face.definition, None);
        let NodeData::Object(data) = &face.data else {
            unreachable!()
        };
        assert_eq!((data.power, data.toughness), (3, 3));
        let frame = data.frame.as_ref().unwrap();
        assert_eq!(frame.plus_one_counters, 1);
        assert_eq!(frame.mana_value, 0);
        assert_eq!(frame.is_creature, 1);
        assert!(scene
            .nodes
            .iter()
            .all(|node| { !matches!(&node.data, NodeData::Object(data) if data.frame.as_ref().unwrap().outside == 1) }));
        let characteristics = face.programs.last().unwrap();
        assert!(characteristics.contains(&variant("CardType::Creature")));
        assert!(!characteristics.contains(&variant("CardType::Land")));
        assert!(!characteristics.contains(&variant("CardType::Instant")));
        let compact = admitted_scene(&game, false);
        (scene, compact)
    });
    assert_eq!(views[0], views[1]);
    assert_eq!(views[0], views[2]);
}

#[test]
fn scene_effective_facts_follow_layers_and_copy_exceptions() {
    use crate::{
        flow::decision::EffectFrame,
        state::{ability::PaymentCost, card::SourceQuality, effect::CopyException},
    };

    let player = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "Knight of Grace"]);
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let knight = game
        .scenario_force_battlefield(player, "Knight of Grace", true)
        .unwrap();
    let ogre_ref = game.permanent_object(ogre).unwrap();
    let knight_ref = game.permanent_object(knight).unwrap();
    let definition = default_content_pack()
        .definition_id("Knight of Grace")
        .unwrap()
        .0;
    let printed_hexproof = StaticAbility::HexproofFrom(SourceQuality::Color(Color::Black));
    let protection = StaticAbility::Protection(SourceQuality::CardType(
        crate::state::card::CardType::Creature,
    ));
    let hexproof = StaticAbility::HexproofFrom(SourceQuality::subtype("Wizard"));
    let ward = PaymentCost::All(vec![
        PaymentCost::Mana(ManaCost::parse("{3}")),
        PaymentCost::Life(3),
        PaymentCost::Discard,
    ]);
    let copy_exceptions = vec![
        CopyException::SetColors([Color::Blue].into()),
        CopyException::SetName("Gray Ogre".into()),
        CopyException::SetCreatureTypes(vec!["Ally".into()]),
        CopyException::GrantStatic(Box::new(StaticAbility::Ward(ward.clone()))),
        CopyException::GrantStatic(Box::new(protection.clone())),
    ];
    let mut frame = EffectFrame::new(
        player,
        vec![Effect::BecomeCopy {
            what: ObjectSelector::This,
            of: ObjectSelector::Selected,
            exceptions: copy_exceptions,
            retain_ability: false,
            duration: None,
        }],
    );
    frame.bind_source(Some(ogre_ref), Some(ogre_ref));
    frame.selected.push(knight_ref);
    game.run_frame(frame);
    game.apply_continuous(
        None,
        player,
        [Affected::Object(knight_ref)],
        Modification::LoseKeywords(Keywords::of(&[Keyword::Hexproof])),
        EffectDuration::EndOfTurn,
    );
    for modification in [
        Modification::AddSubtypes(vec!["Lesson".into()]),
        Modification::AllCreatureTypes,
        Modification::Firebending(2),
        Modification::Restriction(Restriction::CantBeBlocked),
        Modification::GrantStatic(Box::new(hexproof.clone())),
    ] {
        game.apply_continuous(
            None,
            player,
            [Affected::Object(ogre_ref)],
            modification,
            EffectDuration::EndOfTurn,
        );
    }
    game.refresh_priority_actions(player);

    let check = |game: &Game, after_loss: bool, card_frames| {
        let scene = admitted_scene(game, card_frames);
        let mut copies = scene.nodes.iter().filter(|node| {
            node.definition == Some(definition)
                && matches!(&node.data, NodeData::Object(row) if row.zone == ZoneType::Battlefield as i32 + 1)
        });
        let copy = copies
            .find(|node| {
                node.programs
                    .iter()
                    .any(|p| p.first() == Some(&TextTerm::EffectiveName.word()))
            })
            .unwrap();
        let original = scene
            .nodes
            .iter()
            .find(|node| {
                node.definition == Some(definition)
                    && node
                        .programs
                        .contains(&vec![TextTerm::HexproofFromLost.word()])
            })
            .unwrap();
        assert!(!original
            .programs
            .contains(&program(&printed_hexproof).unwrap()));
        assert!(copy.programs.contains(&vec![
            TextTerm::EffectiveName.word(),
            (TokenKind::Text as u16, name_value("Gray Ogre"))
        ]));
        assert!(copy.programs.contains(&fact(
            TextTerm::EffectiveColors,
            program(&[Color::Blue]).unwrap()
        )));
        let mut subtypes = program(&["Ally", "Lesson"]).unwrap();
        subtypes.extend(program(&CreatureTypes::All).unwrap());
        assert!(copy
            .programs
            .contains(&fact(TextTerm::EffectiveSubtypes, subtypes)));
        assert!(copy
            .programs
            .contains(&fact(TextTerm::GrantedFirebending, number(2))));
        assert!(copy
            .programs
            .contains(&program(&Restriction::CantBeBlocked).unwrap()));
        assert_eq!(
            copy.programs
                .contains(&fact(TextTerm::Ward, program(&ward).unwrap())),
            !after_loss
        );
        assert_eq!(
            copy.programs.contains(&program(&hexproof).unwrap()),
            !after_loss
        );
        assert_eq!(
            copy.programs.contains(&program(&protection).unwrap()),
            !after_loss
        );
        assert!(!copy.programs.contains(&program(&printed_hexproof).unwrap()));
        assert_eq!(
            copy.programs
                .contains(&vec![TextTerm::AbilitiesLost.word()]),
            after_loss
        );
    };
    for card_frames in [false, true] {
        check(&game, false, card_frames);
    }
    game.apply_continuous(
        None,
        player,
        [Affected::Object(ogre_ref)],
        Modification::LoseAllAbilities,
        EffectDuration::EndOfTurn,
    );
    game.apply_continuous(
        None,
        player,
        [Affected::Object(ogre_ref)],
        Modification::Firebending(2),
        EffectDuration::EndOfTurn,
    );
    for card_frames in [false, true] {
        check(&game, true, card_frames);
    }
    // An ability granted after the loss survives it and reaches the scene.
    let granted = crate::state::card::ActivatedAbilityDefinition {
        effects: vec![Effect::untap(ObjectSelector::This)],
        ..Default::default()
    };
    game.apply_continuous(
        None,
        player,
        [Affected::Object(ogre_ref)],
        Modification::GrantActivated(Box::new(granted.clone())),
        EffectDuration::EndOfTurn,
    );
    let survivor = program(&crate::cards::tokens::public_activation(&granted)).unwrap();
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(scene
            .nodes
            .iter()
            .filter(|node| matches!(&node.data, NodeData::Object(_)))
            .any(|node| node.programs.contains(&survivor)));
    }
}

#[test]
fn scene_carries_mana_classes_and_timed_cast_and_death_restrictions() {
    use crate::state::{
        card::{GraveyardMover, ReplacementEffect, ReplacementZone},
        mana::{ManaClass, ManaExpiry, ManaRestriction, SpendEffect},
    };

    let player = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre"]);
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let mut mana = Mana::parse("W");
    for class in [
        ManaExpiry::EndOfCombat.into(),
        ManaRestriction::spell(["Lesson"]).into(),
        ManaClass {
            expiry: ManaExpiry::EndOfTurn,
            restriction: Some(ManaRestriction::ExceptNonartifactSpells),
            effect: Some(SpendEffect::CreatureEntersWithPlusOneCounter {
                without_subtype: "Human".into(),
            }),
        },
    ] {
        mana.add(&Mana::of_class(class, [0, 0, 0, 1, 0, 0]));
    }
    *game.state.mana_pool_mut(player) = mana.clone().into();
    let hand = Modification::CastOnlyFromHand;
    let exile = Modification::Replacement(Box::new(ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::ThisPermanent,
        to: ReplacementZone::Exile,
        counter: None,
    }));
    let affected = game.affected_permanent(ogre).unwrap();
    game.apply_continuous(
        None,
        player,
        [Affected::Player(player)],
        hand.clone(),
        EffectDuration::UntilYourNextTurn,
    );
    game.apply_continuous(
        None,
        player,
        [affected],
        exile.clone(),
        EffectDuration::EndOfTurn,
    );
    game.refresh_priority_actions(player);

    assert_eq!(game.hand_only_until(player), Some(player));
    assert!(game.exiled_if_it_would_die(ogre));
    let scene = project(&game).unwrap().admit().unwrap();
    let affects = links(&scene, EdgeKind::Affects.word());
    let [player_node] = scene
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(index, node)| {
            matches!(&node.data, NodeData::Player(row) if row.is_viewer == 1).then_some(index)
        })
        .collect::<Vec<_>>()[..]
    else {
        panic!("expected one viewer");
    };
    assert!(scene.nodes[player_node]
        .programs
        .contains(&program(&mana).unwrap()));
    let hand_program = program(&(hand, EffectDuration::UntilYourNextTurn)).unwrap();
    let exile_program = program(&(exile, EffectDuration::EndOfTurn)).unwrap();
    assert!(affects.iter().any(|&(from, to)| {
        to == player_node && scene.nodes[from].programs.contains(&hand_program)
    }));
    assert!(affects.iter().any(|&(from, to)| {
        matches!(&scene.nodes[to].data, NodeData::Object(row) if row.zone == ZoneType::Battlefield as i32 + 1)
            && scene.nodes[from].programs.contains(&exile_program)
    }));
}

#[test]
fn cleaved_spell_keeps_its_printed_mana_value_on_the_stack() {
    use crate::{flow::turn::StepKind, state::player::PlayerConfig};
    use std::collections::BTreeMap;

    let deck = BTreeMap::from([("Forest".into(), 36), ("Dig Up".into(), 4)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("a", deck.clone()),
            PlayerConfig::new("b", deck),
        ],
        161,
        false,
    );
    game.keep_opening_hands();
    while game.state.turn.current_step_kind() != StepKind::Main {
        let pass = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }))
            .unwrap();
        game.step(pass).unwrap();
    }

    let caster = game.active_player();
    game.scenario_clear_hand(caster);
    game.scenario_force_card_in_hand(caster, "Dig Up").unwrap();
    *game.state.mana_pool_mut(caster) = Mana::parse("1BBG").into();
    game.scenario_refresh_priority().unwrap();
    let cleave = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| {
            matches!(
                action,
                Action::CastSpell {
                    profile: SpellProfile::Swapped(TextSwap::Cleave),
                    ..
                }
            )
        })
        .unwrap();
    game.step(cleave).unwrap();

    let scene = project(&game).unwrap().admit().unwrap();
    let node = scene
        .nodes
        .iter()
        .find(|node| matches!(&node.data, NodeData::Object(data) if data.stack_depth == 1))
        .unwrap();
    let NodeData::Object(spell) = &node.data else {
        unreachable!()
    };
    assert!(node.programs.contains(&vec![field("cleave")]));
    assert_eq!(spell.frame.as_ref().unwrap().mana_value, 1);
}

#[test]
fn object_keyword_columns_follow_the_observation_flags() {
    use crate::agent::observation::KEYWORD_COUNT;
    let columns = |card_frames| {
        nodes::columns(card_frames)
            .into_iter()
            .find(|(kind, _)| *kind == nodes::NodeKind::Object.word())
            .unwrap()
            .1
    };
    let base = columns(false);
    let columns = columns(true);
    assert_eq!(base.len(), 20);
    assert_eq!(columns.len(), 47);
    assert_eq!(base, columns[..20]);
    for (index, keyword) in Keyword::ALL[..KEYWORD_COUNT].iter().enumerate() {
        let node = NodeData::Object(ObjectNode::with_frame(
            (0, 0),
            CardFrame::new(&CardTypes::default(), false, Keywords::of(&[*keyword]), 0),
        ));
        let start = columns.len() - KEYWORD_COUNT;
        assert_eq!(columns[start + index].0, keyword.name());
        assert_eq!(
            &node.values()[start..],
            &std::array::from_fn::<_, KEYWORD_COUNT, _>(|flag| i32::from(flag == index)),
        );
    }
}

#[test]
fn scene_shows_intervening_flying_grant_when_the_later_removal_expires() {
    use crate::state::{card::CardType, effect::EffectDuration, player::PlayerConfig};
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let deck = BTreeMap::from([("Mountain".into(), 36), ("Gray Ogre".into(), 4)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        613,
        false,
    );
    game.keep_opening_hands();
    let ogre = game
        .scenario_force_battlefield(owner, "Gray Ogre", true)
        .unwrap();
    let affected = game.affected_permanent(ogre).unwrap();
    let flying = Keywords::of(&[Keyword::Flying]);
    for (modification, duration) in [
        (
            Modification::LoseKeywords(flying),
            EffectDuration::Indefinite,
        ),
        (
            Modification::AddKeywords(flying),
            EffectDuration::Indefinite,
        ),
        (
            Modification::LoseKeywords(flying),
            EffectDuration::EndOfTurn,
        ),
    ] {
        game.apply_continuous(None, owner, [affected], modification, duration);
    }
    game.refresh_priority_actions(owner);
    let flying_index = Keyword::ALL
        .iter()
        .position(|&k| k == Keyword::Flying)
        .unwrap();
    let check = |game: &Game, expected_keywords: Keywords, expected_records| {
        let scene = project(game).unwrap().admit().unwrap();
        let affects = links(&scene, variant("Edge::Affects"));
        assert_eq!(affects.len(), expected_records);
        let object = affects[0].1;
        for (effect, target) in affects {
            assert_eq!(target, object);
            assert!(matches!(scene.nodes[effect].data, NodeData::Effect(_)));
        }
        let node = &scene.nodes[object];
        let NodeData::Object(data) = &node.data else {
            panic!("active effects must point to the Ogre");
        };
        assert_eq!(
            data.frame.as_ref().unwrap().keywords[flying_index],
            expected_keywords.has(Keyword::Flying)
        );
        let mut characteristics = vec![TextTerm::EffectiveCharacteristics.word()];
        characteristics.extend(
            program(&(
                CardTypes::new([CardType::Creature]).types,
                expected_keywords,
            ))
            .unwrap(),
        );
        assert!(node.programs.contains(&characteristics));
    };
    check(&game, Keywords::default(), 3);
    game.end_turn_effects();
    check(&game, flying, 2);
}

pub(crate) fn check_trigger_causes(scene: &Scene, event_depths: &[i32]) {
    let ordering = ask_text(scene) == [variant("Rule::Triggers")];
    let occurrences: Vec<_> = if ordering {
        offers(scene).map(|offer| offer.target).collect()
    } else {
        assert_eq!(ask_text(scene), [variant("Rule::Priority")]);
        scene
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(node, row)| {
                matches!(&row.data, NodeData::Effect(a) if a.stack_depth > 0).then_some(node)
            })
            .collect()
    };
    assert_eq!(occurrences.len(), event_depths.len());
    let spell = |depth| {
        scene
            .nodes
            .iter()
            .position(|row| matches!(&row.data, NodeData::Object(s) if s.stack_depth == depth))
            .unwrap()
    };
    let source = spell(if ordering { 2 } else { 5 });
    let expected: Vec<_> = occurrences
        .iter()
        .copied()
        .zip(event_depths.iter().map(|&depth| spell(depth)))
        .collect();
    let mut causes: Vec<_> = answers(scene, "context")
        .map(|edge| (edge.source, edge.target))
        .collect();
    causes.sort_unstable();
    assert_eq!(causes, expected);
    assert_eq!(
        links(scene, variant("Edge::Source")),
        occurrences
            .iter()
            .map(|&node| (node, source))
            .collect::<Vec<_>>()
    );
    assert!(occurrences
        .windows(2)
        .all(|pair| scene.nodes[pair[0]].programs == scene.nodes[pair[1]].programs));
}

fn links(scene: &Scene, kind: (u16, i32)) -> Vec<(usize, usize)> {
    let mut pairs: Vec<_> = scene
        .edges
        .iter()
        .filter(|edge| edge.kind == kind)
        .map(|edge| (edge.source, edge.target))
        .collect();
    pairs.sort_unstable();
    pairs
}

#[test]
fn radiant_restraints_scene_links_the_chosen_player() {
    use crate::{
        flow::{
            decision::EffectFrame,
            proposed_event::{EntryFace, EventBinding, ZoneEntry},
        },
        state::player::PlayerConfig,
    };
    use std::collections::BTreeMap;

    let owner = PlayerId(0);
    let enchanted = PlayerId(1);
    let deck = BTreeMap::from([
        ("Plains".into(), 37),
        ("Radiant Grace".into(), 2),
        ("Gray Ogre".into(), 1),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("owner", deck.clone()),
            PlayerConfig::new("opponent", deck),
        ],
        609,
        false,
    );
    game.keep_opening_hands();
    let host = game
        .scenario_force_battlefield(owner, "Gray Ogre", true)
        .unwrap();
    let host = game.permanent_object(host).unwrap();
    let grace = game
        .state
        .latest_objects()
        .find(|(_, card)| card.owner == owner && card.name == "Radiant Grace")
        .unwrap()
        .0;
    let front = game
        .move_object_with_entry(
            game.latest_appearance(grace).unwrap(),
            ZoneType::Battlefield,
            ZoneEntry {
                attached_to: Some(AttachmentTarget::Permanent(host)),
                ..ZoneEntry::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    let attachment = EdgeKind::Attached.word();
    game.refresh_priority_actions(owner);
    let scene = project(&game).unwrap();
    let pass = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|action| matches!(action, Action::PassPriority { .. }))
        .unwrap();
    let edge = offers(&scene).nth(pass).unwrap();
    assert_eq!(edge.offered, Some(pass));
    assert_eq!(
        (edge.source, edge.target),
        (scene.ask.holder, scene.ask.holder)
    );
    assert_eq!(
        edge.literal,
        [TextTerm::AnswerTerm.word(), TextTerm::PassPriority.word()]
    );
    let [(aura, creature)] = links(&scene, attachment)[..] else {
        panic!("expected one attachment to a creature");
    };
    assert_eq!(
        scene.nodes[aura].definition,
        Some(game.state[front].definition_id.0)
    );
    assert_eq!(
        scene.nodes[creature].definition,
        Some(game.state[host].definition_id.0)
    );

    let grave = game.move_object(front, ZoneType::Graveyard);
    let restraints = default_content_pack()
        .definition_id("Radiant Restraints")
        .unwrap();
    let entry = game.zone_move_proposal(
        grave,
        ZoneType::Battlefield,
        ZoneEntry {
            face: EntryFace::Transformed,
            ..ZoneEntry::default()
        },
    );
    let mut frame = EffectFrame::new(owner, vec![]);
    frame.batch = Some(game.event_batch(EventBinding::None, [entry]));
    game.run_frame(frame);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    let scene = project(&game).unwrap().admit().unwrap();
    assert_eq!(offers(&scene).count(), 2);
    let mut selected = None;
    for (slot, offer) in offers(&scene).enumerate() {
        assert_eq!(offer.offered, Some(slot));
        assert_eq!(offer.source, scene.ask.holder);
        let Action::ChooseTarget {
            target: Target::Player(seat),
            ..
        } = game.action_space().unwrap().actions[slot]
        else {
            panic!("expected an offer to enchant a player");
        };
        assert!(
            matches!(&scene.nodes[offer.target].data, NodeData::Player(player)
            if player.is_viewer == i32::from(seat == owner))
        );
        if seat == enchanted {
            selected = Some(slot);
        }
    }
    game.step(selected.unwrap()).unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let [(aura, player)] = links(&scene, attachment)[..] else {
        panic!("expected one attachment to a player");
    };
    assert_eq!(scene.nodes[aura].definition, Some(restraints.0));
    let viewer = game.action_space().unwrap().player.unwrap();
    assert!(matches!(&scene.nodes[player].data, NodeData::Player(data)
        if data.is_viewer == i32::from(enchanted == viewer)));

    let object = game
        .state
        .zones
        .zone_objects(ZoneType::Battlefield, owner)
        .iter()
        .copied()
        .find(|&object| game.state[object].definition_id == restraints)
        .unwrap();
    game.move_object(object, ZoneType::Graveyard);
    game.refresh_priority_actions(owner);
    assert!(links(&project(&game).unwrap(), attachment).is_empty());
}

pub(crate) fn check_bonus_mana_choice(
    game: &Game,
    source: ObjectId,
    tapped: ObjectId,
    subject: CardDefId,
) {
    let scene = project(game).unwrap();
    let holder = scene.ask.holder;
    let mut expected = vec![variant("Effect::AddMana")];
    expected.extend(program(&Mana::parse("UR")).unwrap());
    assert_eq!(ask_text(&scene), expected);
    assert_eq!(
        scene.nodes[holder].definition,
        Some(game.state[source].definition_id.0)
    );
    let context = |label| {
        let [edge] = answers(&scene, label)
            .filter(|edge| edge.source == holder)
            .collect::<Vec<_>>()[..]
        else {
            panic!("expected one {label} answer")
        };
        edge.target
    };
    assert_eq!(
        scene.nodes[context("context")].definition,
        Some(game.state[tapped].definition_id.0)
    );
    let payment = &scene.nodes[context("payment")];
    assert_eq!(payment.definition, Some(subject.0));
    assert_eq!(
        payment.programs.last(),
        Some(&program(&ManaCost::parse("UR")).unwrap())
    );
    let space = game.action_space().unwrap();
    assert_eq!(offers(&scene).count(), 2);
    for (offer, color) in offers(&scene).zip(["U", "R"]) {
        let Action::ChooseMode { mode, .. } = space.actions[offer.offered.unwrap()] else {
            panic!("native mana choice");
        };
        assert_eq!(["U", "R"][mode], color);
        assert_eq!((offer.source, offer.target), (holder, holder));
        assert_eq!(offer.literal, program(&Mana::parse(color)).unwrap());
    }
}

pub(crate) fn check_trigger_reference(scene: &Scene, definition: CardDefId) {
    let [edge] = answers(scene, "context").collect::<Vec<_>>()[..] else {
        panic!("one visible event subject");
    };
    let (source, cause) = (edge.source, edge.target);
    assert_eq!(offers(scene).next().unwrap().target, source);
    assert!(matches!(&scene.nodes[cause].data, NodeData::Object(card) if card.zone == 0));
    assert_eq!(scene.nodes[cause].definition, Some(definition.0));
}

#[test]
fn two_leaders_keep_a_departed_conniver_in_the_scene() {
    let player = PlayerId(0);
    let mut game = priority_fixture(&[
        "Leader, Super-Genius",
        "Sakashima of a Thousand Faces",
        "Red Room Recruit",
    ]);
    let leader = game
        .scenario_force_battlefield(player, "Leader, Super-Genius", true)
        .unwrap();
    let sakashima = hand_card(&mut game, player, "Sakashima of a Thousand Faces");
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse("3U"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == sakashima),
    );
    for _ in 0..2 {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    step_offer(
        &mut game,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == leader),
    );

    let recruit = hand_card(&mut game, player, "Red Room Recruit");
    let recruit = game.move_object(recruit, ZoneType::Battlefield);
    assert!(game.flush_triggers().is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
    let definition = game.state[recruit].definition_id;
    game.move_object(recruit, ZoneType::Graveyard);
    game.resolve_top_of_stack();
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { candidates, .. } if candidates.len() == 2
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    assert!(ask_text(&scene).contains(&EventWord::Connive.word()));
    assert_eq!(offers(&scene).count(), 2);
    let subject = &scene.nodes[scene.ask.holder];
    assert_eq!(subject.definition, Some(definition.0));
    // The prompt names the past battlefield object, not the new graveyard card.
    assert!(matches!(&subject.data, NodeData::Object(card)
        if card.zone == 0 && (card.power, card.toughness) == (1, 2)));
}

#[test]
fn mill_replacement_order_projects_in_scene() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            ability::{Actor, Effect},
            card::ReplacementEffect,
        },
    };
    let mut game = priority_fixture(&["The Water Crystal"]);
    let crystal = game
        .scenario_force_battlefield(PlayerId(0), "The Water Crystal", true)
        .unwrap();
    let object = game.permanent_object(crystal).unwrap();
    game.state[object]
        .replacement_effects
        .push(ReplacementEffect::ModifyMill {
            who: Actor::AnyPlayer,
            multiplier: 2,
            additional: 0,
        });
    game.process_game_events();
    let opponent = PlayerId(1);
    let mut frame = EffectFrame::new(opponent, vec![Effect::mill(3)]);
    frame.bind_source(Some(object), Some(object));
    game.run_frame(frame);
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { player, candidates }
            if *player == opponent && candidates.len() == 2
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    assert!(ask_text(&scene).contains(&EventWord::Mill.word()));
    assert_eq!(offers(&scene).count(), 2);
    let viewer = opponent;
    let mut frames = game.continuation_frames(viewer);
    game.project_effect_execution(viewer, &mut frames, true)
        .unwrap();
    let mill = (
        crate::scene::TokenKind::Text as u16,
        crate::cards::tokens::name_value("mill"),
    );
    let frame = frames
        .iter()
        .find(|frame| frame.effect_execution.contains(&mill))
        .expect("a frame projects the pending mill");
    assert!(frame
        .effect_execution_summary
        .iter()
        .any(|line| line == "Pending: player 1 mills 3 cards."));
}

/// A destruction stays proposed while a shield counter and a regeneration
/// shield compete to replace it (CR 616.1), and both projections read it.
#[test]
fn destruction_replacement_order_projects_in_scene_and_text() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            ability::{Effect, ObjectSelector},
            card::ReplacementEffect,
            effect::{EffectDuration, Modification},
            permanent::CounterKind,
        },
    };
    let mut game = priority_fixture(&["Gray Ogre"]);
    let ogre = game
        .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(ogre).unwrap();
    assert!(game.change_counters(ogre, CounterKind::Shield, 1));
    let affected = game.affected_permanent(ogre).unwrap();
    game.apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::replacement(ReplacementEffect::Regenerate),
        EffectDuration::EndOfTurn,
    );
    game.process_game_events();
    let mut frame = EffectFrame::new(
        PlayerId(1),
        vec![Effect::Destroy {
            cant_regenerate: false,
            what: ObjectSelector::This,
        }],
    );
    frame.bind_source(Some(object), Some(object));
    game.run_frame(frame);
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { player, candidates }
            if *player == PlayerId(0) && candidates.len() == 2
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    assert!(ask_text(&scene).contains(&EventWord::Destroy.word()));
    assert_eq!(offers(&scene).count(), 2);
    let mut frames = game.continuation_frames(PlayerId(0));
    game.project_effect_execution(PlayerId(0), &mut frames, true)
        .unwrap();
    assert!(frames
        .iter()
        .flat_map(|frame| &frame.effect_execution_summary)
        .any(|line| line.ends_with("would be destroyed.")));
}

#[test]
fn adventure_replacement_order_projects_in_scene() {
    use crate::state::{card::SpellProfile, permission::LeaveStack, stack_object::StackObject};
    let (active, opponent) = (PlayerId(0), PlayerId(1));
    let mut game = priority_fixture(&["Giant Killer", "Steel Hellkite"]);
    let ogre = game
        .scenario_force_battlefield(opponent, "Steel Hellkite", true)
        .unwrap();
    let killer = hand_card(&mut game, active, "Giant Killer");
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse("2W"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Adventure, .. } if *object == killer),
    );
    step_offer(
        &mut game,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ogre),
    );
    // A competing stack-departure replacement orders against the Adventure exile (CR 616.1).
    for item in &mut game.state.stack_objects {
        if let StackObject::Spell(spell) = item {
            spell.leave_stack = LeaveStack::ExileInsteadOfGraveyard;
        }
    }
    for _ in 0..2 {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { candidates, .. } if candidates.len() == 2
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let scene = project(&game).unwrap().admit().unwrap();
    assert_eq!(offers(&scene).count(), 2);
    let viewer = game
        .state
        .suspended_decision
        .as_ref()
        .unwrap()
        .decision
        .player();
    let mut frames = game.continuation_frames(viewer);
    game.project_effect_execution(viewer, &mut frames, true)
        .unwrap();
    let token = (
        crate::scene::TokenKind::Variant as u16,
        crate::cards::tokens::name_value("ReplacementEffect::AdventureExile"),
    );
    assert!(frames
        .iter()
        .any(|frame| frame.effect_execution.contains(&token)));
}

pub(crate) fn check_resolving_ability(game: &Game, stack_slot: usize, definition: CardDefId) {
    let scene = project(game).unwrap().admit().unwrap();
    let [edge] = answers(&scene, "ability").collect::<Vec<_>>()[..] else {
        panic!("one link from the prompt to the ability");
    };
    assert_eq!(edge.source, scene.ask.holder);
    let ability = &scene.nodes[edge.target];
    assert!(matches!(
        &ability.data,
        NodeData::Effect(effect) if effect.stack_depth == (stack_slot + 1) as i32
    ));
    assert_eq!(ability.definition, Some(definition.0));
    assert!(scene.edges.iter().any(|link| {
        link.source == edge.target
            && link.kind == EdgeKind::Source.word()
            && scene.nodes[link.target].definition == ability.definition
    }));
}

pub(crate) fn check_execution_choice(
    game: &Game,
    case: &str,
    choice: i32,
    first: PermanentId,
    second: PermanentId,
) {
    let scene = project(game).unwrap();
    let holder = scene.ask.holder;
    let viewer = game.action_space().unwrap().player.unwrap();
    let words = vocabulary_words();
    let columns: std::collections::HashMap<_, _> = nodes::columns(true).into_iter().collect();
    for node in &scene.nodes {
        let kind = node.data.kind().word();
        assert!(words.contains(&kind));
        for text in &node.programs {
            for missing in crate::agent::record_vocabulary::missing_program_tokens(text) {
                assert!(words.contains(&missing), "{case}: unadmitted {missing:?}");
            }
        }
        assert_eq!(node.data.values().len(), columns[&kind].len());
    }
    assert_eq!(ask_text(&scene)[0], variant("Effect::ChooseOne"));
    let [empty, gain] = offers(&scene).collect::<Vec<_>>()[..] else {
        panic!("two native mode offers")
    };
    for (offer, effects) in [(empty, vec![]), (gain, vec![Effect::gain_life(2)])] {
        assert_eq!(offer.literal, program(&effects).unwrap());
        assert_eq!((offer.source, offer.target), (holder, holder));
    }
    let link = |source, label| {
        let mut matching = answers(&scene, label).filter(|edge| edge.source == source);
        let edge = matching.next().expect("missing public operand");
        assert!(matching.next().is_none());
        edge
    };
    let (node, proposed) = if matches!(case, "counter_cause" | "token_count") {
        (
            link(holder, "resolving").target,
            Some(&ask_text(&scene)[1..]),
        )
    } else {
        (holder, None)
    };
    let resolving = &scene.nodes[node];
    assert!(matches!(&resolving.data, NodeData::Effect(_)));
    let subject = if choice == 0 { first } else { second };
    // Join the exact battlefield occurrence. Both Gray Ogres have the same printing.
    let permanent_node = |id| {
        let ids = [viewer, game.next_player(viewer)]
            .into_iter()
            .flat_map(|seat| game.iter_battlefield_including_phased_out(seat));
        let nodes = scene.nodes
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(&r.data, NodeData::Object(o) if o.zone == crate::state::zone::ZoneType::Battlefield as i32 + 1));
        ids.zip(nodes)
            .find_map(|(p, (node, _))| (p == id).then_some(node))
            .unwrap()
    };
    let mut branch = game.clone();
    let action = branch.action_space().unwrap().actions[empty.offered.unwrap()].clone();
    branch.execute_decision_action(&action).unwrap();
    match case {
        "selected" => {
            assert_eq!(link(node, "selected").target, permanent_node(subject));
            assert_eq!(
                resolving.programs[0],
                program(&[Effect::Tap {
                    what: ObjectSelector::Selected
                }])
                .unwrap()
            );
            assert!(branch.state.permanents[subject].as_ref().unwrap().tapped);
        }
        "iteration" => {
            let edge = link(node, "remaining");
            assert_eq!(edge.target, permanent_node(subject));
            let span = edge.span.as_ref().unwrap();
            assert_eq!(edge.slot, 0);
            assert_eq!(
                resolving.programs[span.text][span.start..span.end],
                program(&[Effect::Tap {
                    what: ObjectSelector::Targets
                }])
                .unwrap()
            );
            assert!(branch.state.permanents[subject].as_ref().unwrap().tapped);
        }
        "completion" => {
            let word = if choice == 0 {
                "GameEvent::Scried"
            } else {
                "GameEvent::Surveilled"
            };
            assert!(resolving
                .programs
                .contains(&vec![(TokenKind::Variant as u16, name_value(word))]));
            assert!(
                matches!(&scene.nodes[link(node, "player").target].data, NodeData::Player(p) if p.is_viewer == 1)
            );
            assert!(branch.drain_events().iter().any(|e| match e {
                GameEvent::Scried { player } => choice == 0 && *player == viewer,
                GameEvent::Surveilled { player } => choice == 1 && *player == viewer,
                _ => false,
            }));
        }
        "counter_cause" => {
            assert_eq!(holder, permanent_node(first));
            let cause = if choice == 0 {
                EventCause::Effect
            } else {
                EventCause::TurnAction
            };
            let mut terms = vec![EventWord::CounterChange.word()];
            terms.extend(program(&(CounterKind::PlusOnePlusOne, 1, cause, false)).unwrap());
            assert_eq!(proposed.unwrap(), terms);
            assert_eq!(
                branch.state.permanents[first]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne),
                1
            );
        }
        "token_count" => {
            assert!(matches!(&scene.nodes[holder].data, NodeData::Player(p) if p.is_viewer == 1));
            let food = default_content_pack().token_id("token.food").unwrap();
            assert_eq!(
                proposed.unwrap(),
                [
                    EventWord::CreateTokens.word(),
                    (TokenKind::DefinitionRef as u16, food.0 as i32),
                    (TokenKind::Integer as u16, choice + 1)
                ]
            );
            assert_eq!(
                branch.iter_battlefield_permanents(viewer).count(),
                (choice + 1) as usize
            );
        }
        "departed_source" => {
            assert_eq!(
                resolving.definition,
                default_content_pack()
                    .definition_id("Gray Ogre")
                    .map(|id| id.0)
            );
            let value = ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
            assert!(resolving
                .programs
                .contains(&program(&(value, 2 + choice)).unwrap()));
            assert_eq!(
                branch.state.players[viewer.0].life - game.state.players[viewer.0].life,
                2 + choice
            );
        }
        _ => panic!("unknown execution witness {case}"),
    }
}

/// A selection from cards already looked at or revealed in the same
/// instruction shows those cards as the chooser's inspected pool, as a
/// `LibraryTop` look does.
#[test]
fn nested_library_selections_show_their_looked_at_pool() {
    use crate::state::{
        ability::EffectValue, card::CardType, player::PlayerConfig, predicate::CardPredicate,
    };
    use std::collections::BTreeMap;

    let looked = |game: &Game| {
        let scene = project(game).unwrap().admit().unwrap();
        assert_eq!(scene.viewer, PlayerId(0));
        answers(&scene, "looked").count()
    };
    let deck = BTreeMap::from([
        ("Gray Ogre".into(), 10),
        ("Lightning Bolt".into(), 10),
        ("Memories Returning".into(), 4),
        ("Mountain".into(), 16),
    ]);
    let new_game = || {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck.clone()),
            ],
            401_2,
            false,
        );
        game.keep_opening_hands();
        game
    };
    let in_hand = |game: &Game, name: &str| {
        game.state
            .latest_objects()
            .find(|(id, object)| {
                object.owner == PlayerId(0)
                    && object.name == name
                    && game.state.zones.zone_of(*id) == Some(ZoneType::Hand)
            })
            .map(|(id, _)| id)
    };

    // Memories Returning: every pick chooses from the publicly revealed pool.
    let mut game = new_game();
    game.scenario_force_card_in_hand(PlayerId(0), "Memories Returning")
        .unwrap();
    let spell = in_hand(&game, "Memories Returning").unwrap();
    game.announce_spell_on_stack(PlayerId(0), spell, Default::default())
        .unwrap();
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(looked(&game), 5, "the caster's first pick");
    step_offer(&mut game, |a| matches!(a, Action::SelectCard { .. }));
    step_offer(&mut game, |a| matches!(a, Action::SelectCard { .. }));
    assert_eq!(game.action_space().unwrap().player, Some(PlayerId(0)));
    assert_eq!(looked(&game), 3, "the caster's second pick");

    // A Choco-shaped look: decline the hand card, then choose lands from
    // the same three privately looked-at cards.
    let mut game = new_game();
    game.scenario_force_card_in_hand(PlayerId(0), "Lightning Bolt")
        .unwrap();
    let vessel = in_hand(&game, "Lightning Bolt").unwrap();
    let rest = || Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard);
    let lands = Effect::select_cards(
        ObjectSelector::Unselected,
        CardPredicate {
            card_type: Some(CardType::Land),
            ..Default::default()
        },
        0,
        ObjectSelector::Unselected.count(),
        vec![rest()],
        vec![rest()],
    );
    game.state[vessel].spell_effects = vec![Effect::select_cards(
        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(3))),
        CardPredicate::default(),
        0,
        1.into(),
        vec![lands.clone()],
        vec![lands],
    )]
    .into();
    game.announce_spell_on_stack(PlayerId(0), vessel, Default::default())
        .unwrap();
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(looked(&game), 3, "the hand pick");
    step_offer(&mut game, |a| matches!(a, Action::Decline { .. }));
    let stage = &game.state.suspended_decision.as_ref().unwrap().decision;
    assert!(matches!(
        stage,
        crate::flow::decision::Decision::SelectObjects {
            from: Some(crate::flow::decision::SelectionDomain::LibraryPool(_)),
            ..
        }
    ));
    assert_eq!(looked(&game), 3, "the land pick");
}

#[test]
fn zenos_scene_links_chosen_permanent() {
    use crate::state::permanent::ValueChoice;
    use std::sync::Arc;

    let mut game = priority_fixture(&["Zenos yae Galvus", "Gray Ogre"]);
    let zenos = game
        .scenario_force_battlefield(PlayerId(0), "Zenos yae Galvus", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let zenos_def = game.state[game.permanent_object(zenos).unwrap()]
        .definition_id
        .0;
    let ogre_obj = game.permanent_object(ogre).unwrap();
    let ogre_def = game.state[ogre_obj].definition_id.0;

    game.refresh_priority_actions(PlayerId(0));
    let before = project(&game).unwrap().admit().unwrap();
    assert_eq!(
        answers(&before, "chosen").count(),
        0,
        "no chosen-permanent edge before Zenos records a choice"
    );

    game.state.permanents[zenos].as_mut().unwrap().chosen =
        Some(Arc::new(ValueChoice::Objects(vec![ogre_obj])));
    let after = project(&game).unwrap().admit().unwrap();
    let edges: Vec<_> = answers(&after, "chosen").collect();
    assert_eq!(
        edges.len(),
        1,
        "Scene emits a chosen edge from Zenos to its chosen creature"
    );
    assert_eq!(after.nodes[edges[0].source].definition, Some(zenos_def));
    assert_eq!(after.nodes[edges[0].target].definition, Some(ogre_def));
}

#[test]
fn every_permanent_entry_choice_changes_scene() {
    use crate::state::{
        mana::Color,
        permanent::{Parity, ValueChoice},
    };
    use std::sync::Arc;

    let mut game = priority_fixture(&["Zenos yae Galvus", "Gray Ogre"]);
    let zenos = game
        .scenario_force_battlefield(PlayerId(0), "Zenos yae Galvus", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let ogre_obj = game.permanent_object(ogre).unwrap();
    game.refresh_priority_actions(PlayerId(0));

    let baseline = project(&game).unwrap().admit().unwrap();
    let base_programs: Vec<_> = baseline.nodes.iter().map(|n| n.programs.clone()).collect();
    let base_edges: Vec<_> = baseline
        .edges
        .iter()
        .map(|e| (e.source, e.target, e.kind, e.label.map(AnswerLabel::word)))
        .collect();

    let witnesses = [
        ValueChoice::Color(Color::Red),
        ValueChoice::CreatureType("Ogre".into()),
        ValueChoice::CardName("Gray Ogre".into()),
        ValueChoice::Opponent(PlayerId(1)),
        ValueChoice::Parity(Parity::Odd),
        ValueChoice::CardType(crate::state::card::CardType::Artifact),
        ValueChoice::BasicLandType("Island".into()),
        ValueChoice::Objects(vec![ogre_obj]),
        ValueChoice::Number(2),
        ValueChoice::AnchorWord("Abzan".into()),
    ];
    for choice in witnesses {
        #[deny(unreachable_patterns)]
        let permanent_carried = match &choice {
            ValueChoice::Color(_)
            | ValueChoice::CreatureType(_)
            | ValueChoice::CardName(_)
            | ValueChoice::Opponent(_)
            | ValueChoice::Parity(_)
            | ValueChoice::CardType(_)
            | ValueChoice::BasicLandType(_)
            | ValueChoice::AnchorWord(_)
            | ValueChoice::Number(_)
            | ValueChoice::Objects(_) => true,
        };
        if !permanent_carried {
            continue;
        }
        game.state.permanents[zenos].as_mut().unwrap().chosen = Some(Arc::new(choice.clone()));
        let scene = project(&game).unwrap().admit().unwrap();
        let programs: Vec<_> = scene.nodes.iter().map(|n| n.programs.clone()).collect();
        let edges: Vec<_> = scene
            .edges
            .iter()
            .map(|e| (e.source, e.target, e.kind, e.label.map(AnswerLabel::word)))
            .collect();
        assert!(
            programs != base_programs || edges != base_edges,
            "EntryChoice::{choice:?} must reach the admitted Scene"
        );
    }
}

#[test]
fn a_counter_put_this_turn_is_a_scene_program_on_the_permanent() {
    let mut game = priority_fixture(&["Gray Ogre"]);
    let ogre = game
        .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
        .unwrap();
    let put = vec![
        TextTerm::CounterPutThisTurn.word(),
        variant("CounterKind::lore"),
    ];
    let has_put = |game: &Game| {
        let mut game = game.clone();
        game.publish_action_space(game.priority_action_space(PlayerId(0)));
        project(&game)
            .unwrap()
            .nodes
            .iter()
            .any(|node| node.programs.contains(&put))
    };
    assert!(!has_put(&game), "no counter was put on the Ogre");
    let object = game.permanent_object(ogre).unwrap();
    game.state
        .turn
        .record_counter_put(object, PlayerId(0), CounterKind::Lore);
    assert!(
        has_put(&game),
        "the Ogre's controller put a lore counter this turn"
    );
    game.state.turn.counters_put_this_turn.clear();
    assert!(
        !has_put(&game),
        "a counter from a prior turn leaves no program"
    );
    game.state
        .turn
        .record_counter_put(object, PlayerId(1), CounterKind::Lore);
    assert!(
        !has_put(&game),
        "an opponent's counter is not the controller's"
    );
    let mut by_opponent = put.clone();
    by_opponent.extend(program(&false).unwrap());
    game.publish_action_space(game.priority_action_space(PlayerId(0)));
    assert!(project(&game)
        .unwrap()
        .nodes
        .iter()
        .any(|node| node.programs.contains(&by_opponent)));
}

#[test]
fn day_and_night_are_turn_programs_with_the_priority_ask() {
    let mut game = priority_fixture(&[]);
    game.scenario_refresh_priority().unwrap();
    let neither = project(&game).unwrap().admit().unwrap();
    assert_eq!(neither.ask.holder, neither.turn);
    assert_eq!(neither.nodes[neither.turn].programs, [ask_text(&neither)]);
    for state in [DayNight::Day, DayNight::Night] {
        game.set_day_night(state);
        let scene = project(&game).unwrap().admit().unwrap();
        assert_eq!(scene.ask.holder, scene.turn);
        assert_eq!(ask_text(&scene), ask_text(&neither));
        assert_eq!(
            scene.nodes[scene.turn].programs[0],
            program(&state).unwrap()
        );
        assert_eq!(
            scene.nodes[scene.turn].data,
            neither.nodes[neither.turn].data
        );
        assert!(offers(&scene).all(|edge| edge.span.as_ref() == Some(&scene.ask.span)));
    }
}

#[test]
fn power_up_counts_both_wonder_man_activations_and_tracks_entry_separately() {
    let actor = PlayerId(0);
    let quicksilver = "Quicksilver, Brash Blur";
    let wonder = "Wonder Man, Hollywood Hero";
    let mut game = priority_fixture(&[quicksilver, wonder]);
    game.scenario_force_battlefield(actor, wonder, true)
        .unwrap();
    let quick = game
        .scenario_force_battlefield(actor, quicksilver, true)
        .unwrap();
    game.state.permanents[quick].as_mut().unwrap().entry_turn = game.state.turn.turn_number;
    game.scenario_refresh_priority().unwrap();
    let definition = default_content_pack().definition_id(quicksilver).unwrap();
    for count in 0..=2 {
        let observation = Observation::for_player(&game, actor);
        let permanent = observation
            .agent_permanents
            .iter()
            .find(|p| p.registry_key == definition.0 as i32)
            .unwrap();
        assert_eq!(permanent.power_up_activations, count);
        if count < 2 {
            assert!(permanent.used_abilities.is_empty());
        }
        let json = observation.to_json();
        assert_eq!(json.contains("\"power_up_activations\""), count > 0);
        let restored: Observation = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.agent_permanents, observation.agent_permanents);

        let scene = project(&game).unwrap().admit().unwrap();
        let node = scene
            .nodes
            .iter()
            .find(|node| node.definition == Some(definition.0))
            .unwrap();
        assert!(node
            .programs
            .contains(&vec![TextTerm::EnteredThisTurn.word()]));
        let activation_program = node
            .programs
            .iter()
            .find(|words| words[0] == TextTerm::PowerUpActivations.word());
        assert_eq!(
            activation_program,
            (count > 0)
                .then(|| vec![
                    TextTerm::PowerUpActivations.word(),
                    (TokenKind::Integer as u16, count as i32),
                ])
                .as_ref()
        );

        if count < 2 {
            game.state.players[actor.0]
                .mana_pool
                .add(&Mana::parse("4R"), None);
            game.scenario_refresh_priority().unwrap();
            step_offer(&mut game, |action| {
                matches!(action,
                Action::ActivateAbility { permanent, .. } if *permanent == quick)
            });
            while !game.state.stack_objects.is_empty() {
                step_offer(&mut game, |action| {
                    matches!(action, Action::PassPriority { .. })
                });
            }
        }
    }
    let entry_turn = game.state.turn.turn_number;
    while game.state.turn.turn_number == entry_turn {
        step_offer(&mut game, |action| {
            matches!(
                action,
                Action::PassPriority { .. } | Action::DeclareAttacker { attack: None, .. }
            )
        });
    }
    let scene = project(&game).unwrap().admit().unwrap();
    let node = scene
        .nodes
        .iter()
        .find(|node| node.definition == Some(definition.0))
        .unwrap();
    assert!(!node
        .programs
        .contains(&vec![TextTerm::EnteredThisTurn.word()]));
    assert!(node.programs.contains(&vec![
        TextTerm::PowerUpActivations.word(),
        (TokenKind::Integer as u16, 2),
    ]));
}

#[test]
fn cant_be_blocked_and_min_blockers_effects_bind_to_their_exact_permanent() {
    let actor = PlayerId(0);
    let ogre = "Gray Ogre";
    let robot = "Relentless X-ATM092";
    let mut game = priority_fixture(&[ogre, ogre, robot]);
    let harnessed = game.scenario_force_battlefield(actor, ogre, true).unwrap();
    game.scenario_force_battlefield(actor, ogre, true).unwrap();
    game.scenario_force_battlefield(actor, robot, true).unwrap();
    game.scenario_refresh_priority().unwrap();
    let pack = default_content_pack();
    let ogre_id = pack.definition_id(ogre).unwrap().0;
    let robot_id = pack.definition_id(robot).unwrap();
    let ogres = |scene: &Scene| {
        scene
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(row, node)| {
                (node.definition == Some(ogre_id)
                    && matches!(&node.data, NodeData::Object(data)
                if data.zone == ZoneType::Battlefield as i32 + 1))
                .then_some((row, node.count))
            })
            .collect::<Vec<_>>()
    };
    let before = project(&game).unwrap().admit().unwrap();
    assert!(matches!(ogres(&before).as_slice(), [(_, 2.0)]));

    let target = game.permanent_object(harnessed).unwrap();
    game.apply_continuous(
        None,
        actor,
        [Affected::Object(target)],
        Modification::Restriction(Restriction::CantBeBlocked),
        EffectDuration::EndOfTurn,
    );
    let scene = project(&game).unwrap().admit().unwrap();
    assert!(matches!(ogres(&scene).as_slice(), [(_, 1.0), (_, 1.0)]));

    game.apply_continuous(
        None,
        actor,
        [Affected::Object(target)],
        Modification::Restriction(Restriction::MinBlockers(4)),
        EffectDuration::EndOfTurn,
    );
    game.scenario_refresh_priority().unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let harness = effect_target(&scene, variant("Restriction::CantBeBlocked"));
    let minimum = effect_target(&scene, variant("Restriction::MinBlockers"));
    assert_eq!(harness.target, minimum.target);
    assert!(ogres(&scene).iter().any(|&(row, _)| row == harness.target));
    assert!(scene.nodes[minimum.source].programs[0].contains(&(TokenKind::Integer as u16, 4)));
    let robot = scene
        .nodes
        .iter()
        .find(|node| node.definition == Some(robot_id.0))
        .unwrap();
    let printed = definition_tokens_unchecked(
        pack.definition(CardDefId(robot.definition.unwrap()))
            .unwrap(),
        pack,
    )
    .unwrap();
    assert!(printed.windows(2).any(|words| words
        == [
            variant("Restriction::MinBlockers"),
            (TokenKind::Integer as u16, 3),
        ]));
    let observation = Observation::for_player(&game, actor);
    assert!(observation
        .agent_permanents
        .iter()
        .any(|p| p.registry_key == robot_id.0 as i32));
    assert!(observation
        .shared_effects
        .unwrap()
        .iter()
        .any(
            |effect| effect.effect.modification == "MinBlockers" && effect.effect.amount == Some(4)
        ));
}

#[test]
fn next_creature_flash_and_power_up_bar_bind_to_the_player() {
    let actor = PlayerId(0);
    let warning = "Scout's Warning";
    let mut game = priority_fixture(&[warning]);
    let card = hand_card(&mut game, actor, warning);
    game.state.players[actor.0]
        .mana_pool
        .add(&Mana::parse("W"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == card),
    );
    while !game.state.stack_objects.is_empty() {
        step_offer(&mut game, |action| {
            matches!(action, Action::PassPriority { .. })
        });
    }
    game.apply_continuous(
        None,
        actor,
        [Affected::Player(actor)],
        Modification::CantActivatePowerUp,
        EffectDuration::EndOfTurn,
    );
    game.scenario_refresh_priority().unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let flash = effect_target(&scene, variant("Modification::NextCreatureCastFlash"));
    let bar = effect_target(&scene, variant("Modification::CantActivatePowerUp"));
    assert_eq!(flash.target, bar.target);
    assert!(
        matches!(&scene.nodes[flash.target].data, NodeData::Player(player) if player.is_viewer == 1)
    );
}

fn effect_target(scene: &Scene, marker: Word) -> &Edge {
    scene
        .edges
        .iter()
        .find(|edge| {
            edge.kind == EdgeKind::Affects.word()
                && matches!(scene.nodes[edge.source].data, NodeData::Effect(_))
                && scene.nodes[edge.source]
                    .programs
                    .iter()
                    .any(|program| program.contains(&marker))
        })
        .expect("the continuous effect attaches to its subject")
}

#[test]
fn brynhildr_scene_carries_put_lore_counter_on_source() {
    use crate::state::{
        ability::Condition,
        permission::{PlayDuration, PlayTerms},
    };

    let mut game = priority_fixture(&["Summon: Brynhildr", "Lightning Bolt"]);
    let saga = game
        .scenario_force_battlefield(PlayerId(0), "Summon: Brynhildr", true)
        .unwrap();
    let saga_obj = game.permanent_object(saga).unwrap();
    let bolt = game
        .state
        .latest_objects()
        .find(|(_, card)| card.owner == PlayerId(0) && card.name == "Lightning Bolt")
        .unwrap()
        .0;
    let exiled = game.move_object(bolt, ZoneType::Exile);
    let mut grant = PlayGrant::new(
        exiled,
        PlayerId(0),
        PlayDuration::WhileInZone,
        PlayTerms {
            condition: Some(Condition::PutCounterOnSourceThisTurn {
                kind: Some(CounterKind::Lore),
            }),
            ..PlayTerms::default()
        },
    );
    grant.source = Some(saga_obj);
    game.state.cast_permissions.grant(grant);
    let field_word = field("put_lore_counter_on_source");
    let has_field = |scene: &Scene| {
        scene
            .nodes
            .iter()
            .any(|node| node.programs.iter().any(|prog| prog.contains(&field_word)))
    };

    game.refresh_priority_actions(PlayerId(0));
    let before = project(&game).unwrap().admit().unwrap();
    assert!(
        !has_field(&before),
        "without a lore counter this turn, put_lore_counter_on_source stays absent"
    );

    game.state
        .turn
        .record_counter_put(saga_obj, PlayerId(0), CounterKind::Lore);
    let after = project(&game).unwrap().admit().unwrap();
    assert!(
        has_field(&after),
        "Scene carries put_lore_counter_on_source when a lore counter was put on the Saga this turn"
    );
}

#[test]
fn scene_reads_free_cast_then_kicker_prices() {
    use crate::flow::game::PendingChoice;
    let player = PlayerId(0);
    let mut game = priority_fixture(&["World War Hulk", "Goblin Bushwhacker"]);
    game.state.players[player.0]
        .mana_pool
        .add(&Mana::parse("3GG"), None);
    let hulk = hand_card(&mut game, player, "World War Hulk");
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == hulk),
    );
    while !game.stack_is_empty() {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    game.state.players[player.0]
        .mana_pool
        .add(&Mana::parse("RR"), None);
    let goblin = hand_card(&mut game, player, "Goblin Bushwhacker");
    game.scenario_refresh_priority().unwrap();
    let mana_value = |offer: &Edge| {
        offer
            .literal
            .windows(2)
            .find_map(|words| (words[0] == field("mana_value")).then_some(words[1].1))
    };
    let priority_quote = |game: &Game| {
        let scene = project(game).unwrap().admit().unwrap();
        let actions = &game.action_space().unwrap().actions;
        let offer = offers(&scene)
            .find(|edge| matches!(actions[edge.offered.unwrap()], Action::CastSpell { object, .. } if object == goblin))
            .unwrap();
        mana_value(offer)
    };
    assert_eq!(priority_quote(&game), None);
    let mut forced_free = game.clone();
    forced_free.state.players[player.0].mana_pool = Default::default();
    forced_free.scenario_refresh_priority().unwrap();
    assert_eq!(priority_quote(&forced_free), Some(0));

    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == goblin),
    );
    let mana_values = |game: &Game| {
        let scene = project(game).unwrap().admit().unwrap();
        offers(&scene).map(mana_value).collect::<Vec<_>>()
    };
    assert!(matches!(
        game.pending_choice,
        Some(PendingChoice::FreeCastChoice { .. })
    ));
    assert_eq!(mana_values(&game), [Some(0), Some(1)]);
    step_offer(&mut game, |a| matches!(a, Action::PayCost { .. }));
    assert!(matches!(
        game.pending_choice,
        Some(PendingChoice::CastCostChoice { .. })
    ));
    assert_eq!(mana_values(&game), [Some(1), Some(0)]);
}

#[test]
fn scene_prices_each_web_slinging_answer() {
    use crate::{
        flow::{game::PendingChoice, zones::TransformCause},
        state::{card::AlternativeCost, predicate::CardPredicate},
    };

    let player = PlayerId(0);
    let scarlet = "Scarlet Spider, Ben Reilly";
    let mut game = priority_fixture(&[scarlet, "Peter Parker", "Gray Ogre"]);
    let peter = game
        .scenario_force_battlefield(player, "Peter Parker", true)
        .unwrap();
    game.transform_permanent(peter, TransformCause::Instruction);
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    game.state.permanents[ogre].as_mut().unwrap().tapped = true;
    let spider = hand_card(&mut game, player, scarlet);
    game.state
        .mana_pool_mut(player)
        .add(&Mana::parse("RGWU"), None);

    for (printed_payable, third_price) in [(true, false), (false, false), (false, true)] {
        let mut game = game.clone();
        if !printed_payable {
            // Both web-slinging prices remain payable.
            game.state[spider].mana_cost = Some(ManaCost::parse("{3}{R}{G}"));
        }
        if third_price {
            let source = game.permanent_object(ogre).unwrap();
            game.state[source].statics = ["{G}{W}{U}", "{W}"]
                .map(|price| StaticAbility::SpellsHaveAlternative {
                    who: crate::state::ability::Actor::You,
                    predicate: CardPredicate::default(),
                    cost: Box::new(AlternativeCost::WebSlinging(ManaCost::parse(price))),
                })
                .into();
        }
        game.scenario_refresh_priority().unwrap();
        step_offer(
            &mut game,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == spider),
        );
        let check = |game: &Game, web: &str, decline: Option<&str>| {
            let scene = project(game).unwrap().admit().unwrap();
            let web = ManaCost::parse(web);
            let instructions = program(&[AlternativeCost::WebSlinging(web.clone())]).unwrap();
            assert!(ask_text(&scene)
                .windows(instructions.len())
                .any(|w| w == instructions));
            let actions = &game.action_space().unwrap().actions;
            for edge in offers(&scene) {
                let (term, price) = match &actions[edge.offered.unwrap()] {
                    Action::PayCost { .. } => (TextTerm::PayCost, Some(web.clone())),
                    Action::Decline { .. } => (TextTerm::Decline, decline.map(ManaCost::parse)),
                    action => panic!("unexpected action {action:?}"),
                };
                let price = price
                    .as_ref()
                    .map(program)
                    .transpose()
                    .unwrap()
                    .unwrap_or_default();
                assert_eq!(edge.literal, literal(Some(term.word()), price));
            }
        };
        check(
            &game,
            "{R}{G}",
            if printed_payable {
                Some("{1}{R}{G}")
            } else if third_price {
                None
            } else {
                Some("{G}{W}{U}")
            },
        );
        step_offer(&mut game, |a| matches!(a, Action::Decline { .. }));
        if printed_payable {
            check(&game, "{G}{W}{U}", Some("{1}{R}{G}"));
        } else {
            if third_price {
                check(&game, "{G}{W}{U}", Some("{W}"));
                step_offer(&mut game, |a| matches!(a, Action::Decline { .. }));
            }
            assert!(!matches!(
                game.pending_choice,
                Some(PendingChoice::CastCostChoice { .. })
            ));
        }
    }
}

#[test]
fn scene_keeps_the_casting_choices_on_the_permanent_it_became() {
    use crate::state::permanent::SpellEntry;
    use std::sync::Arc;

    let owner = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "Hill Giant"]);
    let [sneaked, plain] = ["Gray Ogre", "Hill Giant"].map(|name| {
        let id = game.scenario_force_battlefield(owner, name, true).unwrap();
        game.permanent_object(id).unwrap()
    });
    let permanent = game.state.permanent_of(sneaked).unwrap();
    game.state.permanents[permanent]
        .as_mut()
        .unwrap()
        .spell_entry = Some(Arc::new(SpellEntry {
        kicked: true,
        x: 2,
        payment: Some(Default::default()),
        cast_from: Some(ZoneType::Hand),
        cast_keyword: Some(crate::state::permission::PlayKeyword::Sneak),
    }));
    game.scenario_refresh_priority().unwrap();
    let scene = project(&game).unwrap().admit().unwrap();
    let cast = |object: ObjectId| {
        let definition = game.state[object].definition_id.0;
        scene
            .nodes
            .iter()
            .find_map(|node| match (&node.data, node.definition) {
                (NodeData::Object(o), Some(d)) if d == definition => Some((o.kicked, o.x)),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(cast(sneaked), (1, 2));
    assert_eq!(cast(plain), (0, 0));
    let cast_with = |object: ObjectId| {
        let definition = game.state[object].definition_id.0;
        scene
            .nodes
            .iter()
            .filter(|node| node.definition == Some(definition))
            .flat_map(|node| node.programs.iter())
            .any(|program| program.first() == Some(&TextTerm::CastWith.word()))
    };
    assert!(cast_with(sneaked));
    assert!(!cast_with(plain));

    // The Observation record and its tensor row keep the same choice.
    let obs = crate::agent::observation::Observation::new(&game, &[]);
    let kicked = obs.agent_permanents.iter().filter(|p| p.kicked).count();
    assert_eq!(kicked, 1);
}

#[test]
fn scene_links_a_stacked_sneak_spell_to_the_planeswalker_it_will_attack() {
    use crate::state::game_object::AttackTarget;

    let owner = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "The Theorist, Jace Beleren"]);
    let walker = game
        .scenario_force_battlefield(PlayerId(1), "The Theorist, Jace Beleren", false)
        .unwrap();
    game.state.permanents[walker]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::Loyalty, 3);
    let walker = game.permanent_object(walker).unwrap();
    let ogre = hand_card(&mut game, owner, "Gray Ogre");
    let (ogre_definition, walker_definition) = (
        game.state[ogre].definition_id.0,
        game.state[walker].definition_id.0,
    );
    game.state
        .mana_pool_mut(owner)
        .add(&Mana::parse("2R"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == ogre),
    );
    for item in game.state.stack_objects.iter_mut() {
        if let StackObject::Spell(spell) = item {
            spell.sneak_defender = Some(AttackTarget::Permanent(walker));
        }
    }
    let scene = project(&game).unwrap().admit().unwrap();
    let attacks: Vec<_> = scene
        .edges
        .iter()
        .filter(|edge| edge.kind == EdgeKind::Attacks.word())
        .map(|edge| {
            (
                scene.nodes[edge.source].definition,
                scene.nodes[edge.target].definition,
            )
        })
        .collect();
    assert_eq!(attacks, [(Some(ogre_definition), Some(walker_definition))]);
}

#[test]
fn scene_folds_permanent_history_when_the_roster_cannot_read_it() {
    let cases: [(&str, TextTerm, fn(&mut Game, PermanentId)); 3] = [
        (
            "Varragoth, Bloodsky Sire",
            TextTerm::AttackedThisTurn,
            |game, ogre| {
                let object = game.permanent_object(ogre).unwrap();
                game.state.turn.record_attack(object);
            },
        ),
        (
            "Red Guardian, Super-Soldier",
            TextTerm::HasDealtDamageThisTurn,
            |game, ogre| game.state.record_damage_dealt(ogre),
        ),
        (
            "Captain America, Living Legend",
            TextTerm::TappedThisTurn,
            |game, ogre| {
                assert!(game.state.tap(ogre));
                assert!(game.state.untap(ogre));
            },
        ),
    ];
    let player = PlayerId(0);
    let definition = default_content_pack().definition_id("Gray Ogre").unwrap();
    for (reader, term, record) in cases {
        for reads_history in [false, true] {
            let mut names = vec!["Gray Ogre", "Gray Ogre"];
            if reads_history {
                names.push(reader);
            }
            let mut game = priority_fixture_with_decklists(&names, DecklistMode::Open);
            let ogre = game
                .scenario_force_battlefield(player, "Gray Ogre", true)
                .unwrap();
            game.scenario_force_battlefield(player, "Gray Ogre", true)
                .unwrap();
            record(&mut game, ogre);
            game.scenario_refresh_priority().unwrap();
            for card_frames in [false, true] {
                let scene = admitted_scene(&game, card_frames);
                let ogres: Vec<_> = scene.nodes.iter().filter(|node| {
                    node.definition == Some(definition.0)
                        && matches!(&node.data, NodeData::Object(object) if object.zone == ZoneType::Battlefield as i32 + 1)
                }).collect();
                assert_eq!(
                    ogres.len(),
                    if reads_history { 2 } else { 1 },
                    "{term:?}, reader present: {reads_history}"
                );
                assert_eq!(ogres.iter().map(|node| node.count).sum::<f32>(), 2.);
                assert_eq!(
                    ogres
                        .iter()
                        .filter(|node| node
                            .programs
                            .iter()
                            .any(|program| program.as_slice() == [term.word()]))
                        .count(),
                    usize::from(reads_history),
                    "{term:?}, reader present: {reads_history}",
                );
            }
        }
    }
}

#[test]
fn scene_folds_graveyard_history_when_the_roster_cannot_read_it() {
    use TextTerm::{DiscardedThisTurn, FromBattlefieldThisTurn, PutIntoGraveyardThisTurn};

    let player = PlayerId(0);
    let definition = default_content_pack().definition_id("Gray Ogre").unwrap();
    let arrival = vec![PutIntoGraveyardThisTurn.word()];
    let folded = [(3., vec![])];
    let arrivals = [
        (1., vec![]),
        (1., vec![arrival.clone()]),
        (1., vec![arrival, vec![FromBattlefieldThisTurn.word()]]),
    ];
    let discards = [(2., vec![]), (1., vec![vec![DiscardedThisTurn.word()]])];
    for (roster_card, expected) in [
        ("Island", folded.as_slice()),
        ("Night Nurse, Healer of Heroes", arrivals.as_slice()),
        ("Spider-Islanders", discards.as_slice()),
        ("Norman Osborn", discards.as_slice()),
    ] {
        let names = ["Gray Ogre", "Gray Ogre", "Gray Ogre", roster_card];
        let mut game = priority_fixture_with_decklists(&names, DecklistMode::Open);
        let old = hand_card(&mut game, player, "Gray Ogre");
        game.move_object(old, ZoneType::Graveyard);
        game.state.turn.graveyard_arrivals.clear();
        let permanent = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        game.move_object(
            game.permanent_object(permanent).unwrap(),
            ZoneType::Graveyard,
        );
        let card = hand_card(&mut game, player, "Gray Ogre");
        let discard = game.discard_batch(EventBinding::None, DiscardCause::Cost(player), [card]);
        assert!(game.complete_immediate_batch(discard)[0].committed);
        game.refresh_priority_actions(player);

        for card_frames in [false, true] {
            let scene = admitted_scene(&game, card_frames);
            let ogres: Vec<_> = scene.nodes.iter().filter(|node| {
                node.definition == Some(definition.0)
                    && matches!(&node.data, NodeData::Object(object) if object.zone == ZoneType::Graveyard as i32 + 1)
            }).collect();
            assert_eq!(ogres.len(), expected.len(), "{roster_card}");
            for (count, programs) in expected {
                assert!(
                    ogres
                        .iter()
                        .any(|ogre| ogre.count == *count && ogre.programs == *programs),
                    "{roster_card}, card_frames={card_frames}: missing {count} × {programs:?}"
                );
            }
        }
    }
}

#[test]
fn drawn_this_turn_splits_hand_twins_only_with_recorded_history() {
    let owner = PlayerId(0);
    for reader in [false, true] {
        let roster_card = if reader { "Sylvan Library" } else { "Island" };
        let mut game = priority_fixture_with_decklists(&[roster_card], DecklistMode::Open);
        let held = hand_card(&mut game, owner, "Island");
        let top = game.state.zones.top(ZoneType::Library, owner).unwrap();
        if game.state[top].definition_id != game.state[held].definition_id {
            game.move_object(top, ZoneType::Exile);
        }
        game.draw_cards(owner, 1);
        // Leave both Islands unbound by land-play offers so Scene can fold them.
        game.state.turn.lands_played = 1;
        game.refresh_priority_actions(owner);

        let obs = Observation::for_player(&game, owner);
        let hand: Vec<_> = obs
            .agent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Hand)
            .collect();
        assert_eq!(hand.len(), 2);
        assert_eq!(
            hand.iter().filter(|c| c.drawn_this_turn).count(),
            usize::from(reader)
        );
        let json = obs.to_json();
        assert_eq!(
            json.matches("\"drawn_this_turn\":true").count(),
            usize::from(reader)
        );
        assert_eq!(
            crate::agent::observation_json::parse(&json)
                .unwrap()
                .agent_cards,
            obs.agent_cards
        );

        for card_frames in [false, true] {
            let scene = admitted_scene(&game, card_frames);
            let hand: Vec<_> = scene.nodes.iter().filter(|node| {
                matches!(&node.data, NodeData::Object(object) if object.zone == ZoneType::Hand as i32 + 1)
            }).collect();
            assert_eq!(hand.len(), if reader { 2 } else { 1 });
            assert_eq!(hand.iter().map(|node| node.count).sum::<f32>(), 2.);
            assert_eq!(
                hand.iter()
                    .filter(|node| node
                        .programs
                        .contains(&vec![TextTerm::DrawnThisTurn.word()]))
                    .count(),
                usize::from(reader)
            );
        }
    }
}

#[test]
fn drawn_this_turn_stays_private_in_a_revealed_hand_and_expires() {
    use crate::{flow::turn::PlayerControl, state::ability::PlayerControlDuration};

    let [viewer, owner] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture(&["Telepathy"]);
    game.scenario_force_battlefield(viewer, "Telepathy", true)
        .unwrap();
    game.draw_cards(owner, 1);
    let drawn = game.state.zones.zone_objects(ZoneType::Hand, owner)[0];
    let has_fact = |game: &mut Game, seat, expected| {
        game.refresh_priority_actions(seat);
        let obs = Observation::for_player(game, seat);
        let cards = if seat == owner {
            &obs.agent_cards
        } else {
            &obs.opponent_cards
        };
        let card = cards
            .iter()
            .find(|card| card.zone == ZoneType::Hand)
            .unwrap();
        assert_eq!(card.drawn_this_turn, expected);
        for card_frames in [false, true] {
            let scene = admitted_scene(game, card_frames);
            let card = scene.nodes.iter().find(|node| {
                matches!(&node.data, NodeData::Object(object) if object.zone == ZoneType::Hand as i32 + 1)
            }).unwrap();
            assert_eq!(
                card.programs
                    .contains(&vec![TextTerm::DrawnThisTurn.word()]),
                expected
            );
        }
    };
    has_fact(&mut game, owner, true);
    has_fact(&mut game, viewer, false);
    game.state.turn.player_controls.push(PlayerControl {
        player: owner,
        controller: viewer,
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    has_fact(&mut game, viewer, true);
    game.state.turn.player_controls.clear();

    let mut bounced = game.clone();
    let exiled = bounced.move_object(drawn, ZoneType::Exile);
    bounced.move_object(exiled, ZoneType::Hand);
    has_fact(&mut bounced, owner, false);
    let turn_number = game.state.turn.turn_number;
    while game.state.turn.turn_number == turn_number {
        game.state.turn.advance_step();
    }
    has_fact(&mut game, owner, false);
}

#[test]
fn drawn_this_turn_does_not_split_revealed_opponent_hand_twins() {
    let [viewer, owner] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture(&["Telepathy", "Sylvan Library"]);
    game.scenario_force_battlefield(viewer, "Telepathy", true)
        .unwrap();
    game.scenario_force_battlefield(owner, "Sylvan Library", true)
        .unwrap();
    let held = hand_card(&mut game, owner, "Island");
    loop {
        let top = game.state.zones.top(ZoneType::Library, owner).unwrap();
        if game.state[top].definition_id == game.state[held].definition_id {
            break;
        }
        game.move_object(top, ZoneType::Exile);
    }
    game.draw_cards(owner, 1);
    let hand = game.state.zones.zone_objects(ZoneType::Hand, owner);
    assert_eq!(hand.len(), 2);
    let drawn = hand.iter().copied().find(|&object| object != held).unwrap();
    assert!(game.drawn_this_turn(owner, drawn));
    assert!(!game.interchangeable(held, drawn));
    game.refresh_priority_actions(viewer);

    let mut no_history = game.clone();
    no_history
        .state
        .turn
        .drawn_this_turn
        .retain(|object| *object != drawn);
    for card_frames in [false, true] {
        for root in [&game, &no_history] {
            let scene = admitted_scene(root, card_frames);
            let hand: Vec<_> = scene.nodes.iter().filter(|node| {
                matches!(&node.data, NodeData::Object(object) if object.zone == ZoneType::Hand as i32 + 1)
            }).collect();
            assert_eq!(hand.len(), 1);
            assert_eq!(hand[0].count, 2.);
            assert!(!hand[0]
                .programs
                .contains(&vec![TextTerm::DrawnThisTurn.word()]));
        }
    }
}

/// CR 702.82a: devour is a choice made as the creature enters.
#[test]
fn scene_admits_a_devour_choice() {
    let player = PlayerId(0);
    let mut game = priority_fixture(&["Famished Worldsire", "Forest"]);
    game.scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    hand_card(&mut game, player, "Famished Worldsire");
    *game.state.mana_pool_mut(player) = Mana::parse("GGGGGGGG").into();
    game.scenario_refresh_priority().unwrap();
    step_offer(&mut game, |a| matches!(a, Action::CastSpell { .. }));
    for _ in 0..4 {
        if game.state.suspended_decision.is_some() {
            break;
        }
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    assert_eq!(
        game.decision_context(player).unwrap().stage,
        "as_enters_sacrifice"
    );
    for card_frames in [false, true] {
        admitted_scene(&game, card_frames);
    }
}

#[test]
fn scene_binds_each_graveyard_grant_to_its_own_program() {
    use crate::state::permission::{PlayCost, PlayDuration, PlayTerms};

    let player = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "Hill Giant"]);
    let source = game
        .scenario_force_battlefield(player, "Hill Giant", true)
        .unwrap();
    let source = game.permanent_object(source).unwrap();
    let card = hand_card(&mut game, player, "Gray Ogre");
    let card = game.move_object(card, ZoneType::Graveyard);
    game.state
        .object_counters
        .entry(card)
        .or_default()
        .change(CounterKind::Lore, 2);
    let mut expected = Vec::new();
    for cost in [PlayCost::Normal, PlayCost::WithoutPayingManaCost] {
        let terms = PlayTerms {
            cost,
            ..PlayTerms::default()
        };
        let mut grant = PlayGrant::new(card, player, PlayDuration::WhileInZone, terms);
        grant.source = Some(source);
        let face = game.grant_display_face(&grant).unwrap();
        let data = CastPermissionData::from_grant(&game, &grant, player, face);
        expected.push(
            program(&PlayGrantTerms::of(
                &data,
                game.state.players[player.0].id.0 as i32,
            ))
            .unwrap(),
        );
        game.state.cast_permissions.grant(grant);
    }
    game.refresh_priority_actions(player);
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        let grantees: Vec<_> = answers(&scene, "grantee").collect();
        assert_eq!(grantees.len(), 2);
        let node = &scene.nodes[grantees[0].source];
        assert!(node
            .programs
            .contains(&vec![TextTerm::PutIntoGraveyardThisTurn.word()]));
        assert!(node
            .programs
            .contains(&program(&(CounterKind::Lore, 2)).unwrap()));
        for (edge, terms) in grantees.into_iter().zip(&expected) {
            let span = edge.span.as_ref().unwrap();
            assert_eq!((span.start, span.end), (0, terms.len()));
            assert_eq!(&scene.nodes[edge.source].programs[span.text], terms);
            assert!(scene.edges.iter().any(|link| {
                link.source == edge.source
                    && link.span.as_ref() == Some(span)
                    && link.kind == EdgeKind::Source.word()
                    && scene.nodes[link.target].definition
                        == Some(game.state[source].definition_id.0)
            }));
        }
    }
}

#[test]
fn scene_projects_stack_spell_origin_keywords_and_mana() {
    use crate::{
        agent::effect_execution::ManaSpent,
        state::{
            mana::SpendEffect,
            permission::{PlayDuration, PlayTerms},
        },
    };

    let player = PlayerId(0);
    for (decklists, has_reader, bonus, show_mana) in [
        (DecklistMode::Open, false, false, false),
        (DecklistMode::Open, true, false, true),
        (DecklistMode::Closed, false, false, true),
        (DecklistMode::Open, false, true, true),
    ] {
        let mut names = vec!["Gray Ogre"];
        if has_reader {
            names.push("Toph, Greatest Earthbender");
        }
        let mut game = priority_fixture_with_decklists(&names, decklists);
        let card = hand_card(&mut game, player, "Gray Ogre");
        let characteristics = fact(
            TextTerm::EffectiveCharacteristics,
            program(&(
                &game.state[card].types.types,
                Keywords::of(&[Keyword::SplitSecond]),
            ))
            .unwrap(),
        );
        let card = game.move_object(card, ZoneType::Graveyard);
        game.state.cast_permissions.grant(PlayGrant::new(
            card,
            player,
            PlayDuration::ThisTurn,
            PlayTerms::default(),
        ));
        *game.state.mana_pool_mut(player) = Mana::parse("2R").into();
        game.refresh_priority_actions(player);
        step_offer(
            &mut game,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == card),
        );
        let Some(StackObject::Spell(spell)) = game.state.stack_objects_mut().last_mut() else {
            panic!("expected a cast spell");
        };
        if bonus {
            // Apply a spend rider that has no evergreen keyword column.
            let mut units = spell.spent.mana().to_vec();
            units[0].effect = Some(SpendEffect::SpellGainsKeyword {
                spell: Default::default(),
                keyword: Keyword::SplitSecond,
            });
            spell.spent = PaymentReceipt::NONE;
            spell.spent.record_mana(units);
        }
        let mana = program(&ManaSpent::of(&spell.spent)).unwrap();
        let target = Target::StackSpell(spell.object);
        let cast_from = fact(TextTerm::CastFrom, program(&ZoneType::Graveyard).unwrap());
        game.copy_stack_object(target, player, &[], None).unwrap();
        for card_frames in [false, true] {
            let scene = admitted_scene(&game, card_frames);
            let mut spells = 0;
            for node in &scene.nodes {
                let NodeData::Object(data) = &node.data else {
                    continue;
                };
                if data.stack_depth > 0 {
                    spells += 1;
                    let cast = data.is_copy == 0;
                    assert_eq!(node.programs.contains(&cast_from), cast);
                    assert_eq!(node.programs.contains(&mana), cast && show_mana);
                    assert_eq!(node.programs.contains(&characteristics), cast && bonus);
                }
            }
            assert_eq!(spells, 2);
        }
    }
}

#[test]
fn scene_projects_stack_ability_source_and_paid_power() {
    let [player, opponent] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture(&["Heartfire Immolator", "Hill Giant", "Gray Ogre"]);
    let immolator = game
        .scenario_force_battlefield(player, "Heartfire Immolator", true)
        .unwrap();
    let source = game.permanent_object(immolator).unwrap();
    let target = game
        .scenario_force_battlefield(opponent, "Hill Giant", true)
        .unwrap();
    game.scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    *game.state.mana_pool_mut(player) = Mana::parse("R").into();
    game.refresh_priority_actions(player);
    step_offer(
        &mut game,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == immolator),
    );
    step_offer(
        &mut game,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(chosen), .. } if *chosen == target),
    );
    assert!(game.state.permanent_of(source).is_none());
    let value = ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
    let source_power = program(&(&value, 2)).unwrap();
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(scene.nodes.iter().any(|node| {
            matches!(&node.data, NodeData::Effect(data) if data.stack_depth == 1)
                && node.programs.contains(&source_power)
        }));
    }

    let mut game = priority_fixture(&["Lumen-Class Frigate", "Hill Giant", "Gray Ogre"]);
    let frigate = game
        .scenario_force_battlefield(player, "Lumen-Class Frigate", true)
        .unwrap();
    let giant = game
        .scenario_force_battlefield(player, "Hill Giant", true)
        .unwrap();
    let payer = game.permanent_object(giant).unwrap();
    game.scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    game.refresh_priority_actions(player);
    step_offer(
        &mut game,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == frigate),
    );
    step_offer(
        &mut game,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == payer),
    );
    let Some(StackObject::ActivatedAbility(ability)) = game.state.stack_objects.last() else {
        panic!("expected a station ability");
    };
    let amount = ability
        .effects
        .iter()
        .find_map(Effect::paid_cost_amount)
        .unwrap();
    let paid_power = program(&(&amount, 3)).unwrap();
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(scene.nodes.iter().any(|node| {
            matches!(&node.data, NodeData::Effect(data) if data.stack_depth == 1)
                && node.programs.contains(&paid_power)
        }));
    }
}

#[test]
fn scene_projects_stack_ability_history_after_departure() {
    use crate::flow::proposed_event::ProposedDamageTarget;

    let [player, opponent] = [PlayerId(0), PlayerId(1)];
    let mut game = priority_fixture_with_decklists(&["Steel Hellkite"], DecklistMode::Open);
    let hellkite = game
        .scenario_force_battlefield(player, "Steel Hellkite", true)
        .unwrap();
    let source = game.permanent_object(hellkite).unwrap();
    assert!(
        game.commit_damage(
            Some(source),
            ProposedDamageTarget::Player(opponent),
            1,
            true
        )
        .committed
    );
    *game.state.mana_pool_mut(player) = Mana::parse("2").into();
    game.refresh_priority_actions(player);
    step_offer(
        &mut game,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == hellkite),
    );
    step_offer(&mut game, |a| {
        matches!(a, Action::ChooseMode { mode: 0, .. })
    });
    for departed in [false, true] {
        if departed {
            game.move_object(source, ZoneType::Graveyard);
            game.refresh_priority_actions(player);
        }
        for card_frames in [false, true] {
            let scene = admitted_scene(&game, card_frames);
            let [edge] = answers(&scene, "dealt_combat_damage_to").collect::<Vec<_>>()[..] else {
                panic!("expected one combat-hit edge");
            };
            assert_eq!(
                matches!(&scene.nodes[edge.source].data, NodeData::Effect(data) if data.stack_depth == 1),
                departed
            );
            assert!(
                matches!(&scene.nodes[edge.target].data, NodeData::Player(data) if data.is_viewer == 0)
            );
        }
    }

    let mut game = priority_fixture(&["Venom Connoisseur"]);
    let connoisseur = game
        .scenario_force_battlefield(player, "Venom Connoisseur", true)
        .unwrap();
    let source = game.permanent_object(connoisseur).unwrap();
    let trigger = |game: &mut Game| {
        game.create_token("token.ally", player).unwrap();
        game.process_game_events();
        assert!(game.flush_triggers().is_none());
    };
    trigger(&mut game);
    game.resolve_top_of_stack();
    trigger(&mut game);
    game.move_object(source, ZoneType::Graveyard);
    game.refresh_priority_actions(player);
    let resolved = fact(TextTerm::AbilityResolved, number(1));
    for card_frames in [false, true] {
        let scene = admitted_scene(&game, card_frames);
        assert!(scene.nodes.iter().any(|node| {
            matches!(&node.data, NodeData::Effect(data) if data.stack_depth == 1)
                && node.programs.contains(&resolved)
        }));
    }
}

#[test]
fn every_player_history_bit_emits_a_distinct_scene_fact() {
    use crate::{
        agent::record_vocabulary::PLAYER_HISTORY_WITNESS,
        flow::{
            history_reads::PlayerHistoryFact,
            turn::{Bending, CompletedTurn, PlayerTurnHistory},
        },
        state::ability::HistoryTurn,
    };
    use std::{collections::HashSet, sync::Arc};

    let mut game = priority_fixture(&[]);
    let seat = PlayerId(1);
    let turn = &mut game.state.turn;
    turn.history[seat.0] = PlayerTurnHistory {
        bent: Bending::ALL.iter().fold(0, |bits, &kind| bits | kind as u8),
        ..PLAYER_HISTORY_WITNESS
    };
    let casts = Arc::make_mut(&mut turn.casts);
    casts.unidentified[seat.0] = 1;
    casts.previous = Some(Arc::new(CompletedTurn {
        active_player: PlayerId(0),
        casts: Default::default(),
        unidentified: casts.unidentified,
        history: turn.history,
    }));

    let mut distinct = HashSet::new();
    for when in [HistoryTurn::ThisTurn, HistoryTurn::LastTurn] {
        for &fact in PlayerHistoryFact::ALL {
            let mut programs = Vec::new();
            runtime_facts::player_programs(&game, seat, fact.reader(when), &mut programs).unwrap();
            // The speed trigger's once-per-turn mark is a standing player fact, not a history read.
            programs.retain(|text| text != &vec![TextTerm::SpeedTriggerFired.word()]);
            let expected = match fact {
                PlayerHistoryFact::Bent => Bending::ALL.len(),
                _ => 1,
            };
            assert_eq!(programs.len(), expected, "{fact:?} {when:?}");
            for text in programs {
                assert!(!text.is_empty(), "{fact:?} {when:?}");
                assert_eq!(
                    text.contains(&variant("HistoryTurn::LastTurn")),
                    when == HistoryTurn::LastTurn
                );
                admit_words(text.iter().copied()).unwrap();
                assert!(distinct.insert(text), "{fact:?} {when:?} repeats a program");
            }
        }
    }
}

#[test]
fn scene_player_history_uses_only_the_turn_and_count_read_by_the_roster() {
    use crate::flow::turn::{CompletedTurn, PlayerTurnHistory};
    use std::sync::Arc;

    let mut game = priority_fixture_with_decklists(&["Command the Stage"], DecklistMode::Open);
    let seat = game.active_player();
    game.state.turn.history[seat.0].noncombat_damage_taken = 5;
    game.state.turn.history[seat.0].cards_drawn = 7;
    let mut last_history = [PlayerTurnHistory::default(); 2];
    last_history[seat.0].noncombat_damage_taken = 3;
    Arc::make_mut(&mut game.state.turn.casts).previous = Some(Arc::new(CompletedTurn {
        active_player: seat,
        casts: Default::default(),
        unidentified: [0; 2],
        history: last_history,
    }));
    game.scenario_refresh_priority().unwrap();
    let reading = project(&game).unwrap().admit().unwrap();
    let node = reading
        .nodes
        .iter()
        .find(|node| matches!(&node.data, NodeData::Player(player) if player.active > 0))
        .unwrap();
    assert!(node.programs.contains(&vec![
        variant("TurnCount::NoncombatDamageTaken"),
        variant("HistoryTurn::LastTurn"),
        (TokenKind::Integer as u16, 3),
    ]));
    assert!(node
        .programs
        .contains(&vec![TextTerm::WasActiveLastTurn.word()]));
    assert!(!node.programs.iter().any(|entry| {
        entry
            == &vec![
                variant("TurnCount::NoncombatDamageTaken"),
                (TokenKind::Integer as u16, 5),
            ]
            || entry.first() == Some(&variant("TurnCount::CardsDrawn"))
    }));
    game.pool_history_reads = Default::default();
    let unread = project(&game).unwrap().admit().unwrap();
    assert!(!unread
        .nodes
        .iter()
        .flat_map(|node| &node.programs)
        .any(|entry| { entry.first() == Some(&variant("TurnCount::NoncombatDamageTaken")) }));
}

#[test]
fn scene_player_schedule_and_permanent_use_facts_reach_the_board() {
    use crate::{
        flow::{
            combat::CombatState,
            turn::{AdditionalCombat, ExtraTurn},
        },
        state::{
            ability::AbilityKey,
            card::{ActivatedAbilityDefinition, CardType},
            predicate::CardPredicate,
        },
    };
    let (player, opponent) = (PlayerId(0), PlayerId(1));
    let mut game = priority_fixture(&["Gray Ogre", "Qutrub Forayer"]);
    let ogre = game
        .scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    let creature = game.permanent_object(ogre).unwrap();
    gain_control_until_end_of_turn(&mut game, player, creature);
    assert_eq!(
        game.state.permanents[ogre].as_ref().unwrap().controller,
        player
    );
    let reader = game
        .scenario_force_battlefield(opponent, "Qutrub Forayer", true)
        .unwrap();
    let recipient = game.permanent_object(reader).unwrap();
    let row = game.state.permanents[ogre].as_mut().unwrap();
    row.transforms = 2;
    row.loyalty_activated_this_turn = true;
    let permanent_id = row.id;
    game.state.players[player.0]
        .counters
        .change(CounterKind::Poison, 2);
    game.state.players[player.0].enduring_story = true;
    game.state.players[player.0].speed = 3;
    game.state.mark_speed_trigger_fired(player);
    game.state
        .turn
        .extra_turns
        .extend([ExtraTurn::plain(player), ExtraTurn::plain(player)]);
    let combat = AdditionalCombat {
        attackers: Some(CardPredicate::land()),
        followed_by_main: false,
        after_main: false,
    };
    game.state.turn.additional_combats.extend([
        AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        },
        combat.clone(),
        AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        },
    ]);
    game.state.turn.additional_end_steps = 1;
    game.state.combat = Some(Box::new(CombatState {
        first_strikers: vec![ogre],
        ..Default::default()
    }));
    game.state.cast_permissions.spent_types.push((
        opponent,
        PlayRoute::Static {
            source: creature,
            permanent_id,
            slot: 0,
            kind: Some(CardType::Land),
        },
    ));
    game.state.record_combat_damage_dealt(ogre);
    game.state.permanents[ogre]
        .as_mut()
        .unwrap()
        .history
        .record_taken();
    game.state.turn.damage_pairs.record(creature, recipient);
    game.state.turn.record_crew(creature, recipient);
    game.state.turn.record_attack(creature);
    let hit = crate::flow::turn::CombatHitSource {
        player: opponent,
        source: game.snapshot_current_permanent(creature).unwrap(),
    };
    game.state
        .turn
        .combat_hit_sources
        .extend([hit.clone(), hit]);

    let left = ActivatedAbilityDefinition {
        effects: vec![Effect::tap(ObjectSelector::This)],
        ..Default::default()
    };
    let mut right = left.clone();
    right.effects = vec![Effect::untap(ObjectSelector::This)];
    for mut ability in [left, right] {
        ability.restrictions.once_each_turn = true;
        game.apply_continuous(
            None,
            player,
            [Affected::Object(creature)],
            Modification::GrantActivated(Box::new(ability)),
            EffectDuration::EndOfTurn,
        );
    }
    let view = game.characteristics(ogre);
    assert_eq!(view.activated_abilities.len(), 2);
    let definition = game.state[recipient].definition_id;
    let key = AbilityKey::printed(recipient, definition, 0);
    game.state.turn.ability_resolutions_this_turn.insert(key, 2);
    game.state.turn.ability_uses_this_turn.insert(key, 1);
    let creature_face = game.state[creature].definition_id;
    game.state
        .turn
        .ability_resolutions_this_turn
        .insert(AbilityKey::activated(creature, creature_face, 1), 3);
    let trigger = &default_content_pack()
        .definition(definition)
        .unwrap()
        .printed
        .abilities[0];

    for active in view.activated_abilities.iter() {
        let mut activated = game.clone();
        activated.record_activation(ogre, active);
        // A spent triggered ability counts beside the activated one, and the
        // activated one's ledger entry does not also read as triggered.
        let triggered = AbilityKey::printed(creature, creature_face, 0);
        activated
            .state
            .turn
            .ability_uses_this_turn
            .insert(triggered, 1);
        let observed = crate::agent::observation::Observation::for_player(&mut activated, player);
        let used = observed
            .agent_permanents
            .iter()
            .chain(&observed.opponent_permanents)
            .find(|permanent| {
                permanent.id == activated.state.permanents[ogre].as_ref().unwrap().id.0 as i32
            })
            .unwrap();
        assert_eq!(used.once_each_turn_used, 2);
        activated.scenario_refresh_priority().unwrap();
        for card_frames in [false, true] {
            let scene = admitted_scene(&activated, card_frames);
            let entry = answers(&scene, "entry_controller").next().unwrap();
            let source = entry.source;
            assert!(
                matches!(&scene.nodes[entry.target].data, NodeData::Player(player) if player.is_viewer == 0)
            );
            let programs = &scene.nodes[source].programs;
            for term in [
                TextTerm::Transforms,
                TextTerm::FirstStrikeParticipant,
                TextTerm::LoyaltyActivatedThisTurn,
                TextTerm::DealtCombatDamage,
                TextTerm::DealtDamageThisTurn,
                TextTerm::AttackedThisTurn,
            ] {
                assert!(
                    programs
                        .iter()
                        .any(|entry| entry.first() == Some(&term.word())),
                    "{term:?}"
                );
            }
            let mut spent = fact(
                TextTerm::SpentGraveyardType,
                program(&CardType::Land).unwrap(),
            );
            spent.extend(program(&false).unwrap());
            assert!(programs.contains(&spent));
            let used: Vec<_> = programs
                .iter()
                .filter(|entry| entry.first() == Some(&TextTerm::UsedAbility.word()))
                .collect();
            let mut expected = fact(TextTerm::UsedAbility, number(1));
            expected.extend(program(&crate::cards::tokens::public_activation(active)).unwrap());
            assert_eq!(used, vec![&expected]);
            assert!(!programs
                .iter()
                .any(|entry| entry.first() == Some(&TextTerm::AbilityTriggered.word())));
            for edge_label in ["damaged", "crewed", "dealt_combat_damage_to"] {
                let edges: Vec<_> = answers(&scene, edge_label).collect();
                assert_eq!(edges.len(), 1, "{edge_label}");
                assert_eq!(edges[0].source, source, "{edge_label}");
            }
            let damaged = answers(&scene, "damaged").next().unwrap();
            for (term, count) in [
                (TextTerm::AbilityResolved, 2),
                (TextTerm::AbilityTriggered, 1),
            ] {
                let mut expected = fact(term, number(count));
                expected.extend(program(trigger).unwrap());
                assert!(scene.nodes[damaged.target].programs.contains(&expected));
            }
            let mut counted = fact(TextTerm::AbilityResolved, number(3));
            counted.extend(
                program(&crate::cards::tokens::public_activation(
                    &view.activated_abilities[1],
                ))
                .unwrap(),
            );
            assert!(scene.nodes[source].programs.contains(&counted));
            let hit = answers(&scene, "dealt_combat_damage_to").next().unwrap();
            assert!(matches!(&scene.nodes[hit.target].data, NodeData::Player(_)));
            assert_eq!(
                scene.nodes[hit.target]
                    .programs
                    .iter()
                    .filter(|entry| entry.first() == Some(&TextTerm::CombatDamageSource.word()))
                    .count(),
                1,
            );
            let player = scene
                .nodes
                .iter()
                .find(|node| matches!(&node.data, NodeData::Player(player) if player.is_viewer > 0))
                .unwrap();
            assert!(player
                .programs
                .contains(&fact(TextTerm::ExtraTurn, number(2))));
            assert!(player
                .programs
                .contains(&fact(TextTerm::AdditionalEndSteps, number(1))));
            assert!(player
                .programs
                .contains(&vec![TextTerm::EnduringStory.word()]));
            assert!(player.programs.contains(&fact(TextTerm::Speed, number(3))));
            assert!(player
                .programs
                .contains(&vec![TextTerm::SpeedTriggerFired.word()]));
            assert!(player
                .programs
                .contains(&program(&(CounterKind::Poison, 2)).unwrap()));
            let mut expected = fact(TextTerm::AdditionalCombat, number(1));
            expected.extend(program(&combat).unwrap());
            let plain = fact(TextTerm::AdditionalCombat, number(1));
            let scheduled: Vec<_> = player
                .programs
                .iter()
                .filter(|entry| entry.first() == Some(&TextTerm::AdditionalCombat.word()))
                .collect();
            assert_eq!(scheduled, vec![&plain, &expected, &plain]);
        }
    }
    game.move_object(creature, ZoneType::Exile);
    game.scenario_refresh_priority().unwrap();
    let departed = project(&game).unwrap().admit().unwrap();
    assert_eq!(answers(&departed, "dealt_combat_damage_to").count(), 0);
    assert_eq!(answers(&departed, "damaged").count(), 0);
    assert_eq!(answers(&departed, "crewed").count(), 0);
    assert!(departed.nodes.iter().any(|node| {
        matches!(node.data, NodeData::Player(_))
            && node
                .programs
                .iter()
                .any(|entry| entry.first() == Some(&TextTerm::CombatDamageSource.word()))
    }));
}

#[test]
fn riot_entry_choice_projects_counter_and_haste_offers() {
    let mut game = priority_fixture(&["Spider-Punk", "Mountain", "Mountain"]);
    for _ in 0..2 {
        game.scenario_force_battlefield(PlayerId(0), "Mountain", true)
            .unwrap();
    }
    let punk = hand_card(&mut game, PlayerId(0), "Spider-Punk");
    game.refresh_priority_actions(PlayerId(0));
    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == punk),
    );
    for _ in 0..8 {
        let space = game.action_space().unwrap();
        if space
            .actions
            .iter()
            .any(|a| matches!(a, Action::ChooseMode { .. }))
        {
            break;
        }
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }
    let scene = admitted_scene(&game, false);
    let operands: Vec<_> = offers(&scene).map(|edge| edge.literal.clone()).collect();
    assert_eq!(operands.len(), 2, "counter and haste: {operands:?}");
    assert_ne!(operands[0], operands[1], "each riot offer names its choice");
}

/// CR 702.179d: the speed trigger has no source object, so its stack node has
/// no definition and no Source edge, and a fork projects the same scene.
#[test]
fn scene_projects_the_source_less_speed_trigger_stack_node() {
    let (active, opponent) = (PlayerId(0), PlayerId(1));
    let mut game = priority_fixture(&["Gray Ogre"]);
    game.set_player_speed(active, 1);
    game.change_life(opponent, -1);
    game.process_game_events();
    let _ = game.flush_triggers();
    assert_eq!(game.state.stack_objects.len(), 1);
    game.refresh_priority_actions(active);
    let fork = game.clone();
    let scene = project(&game).unwrap().admit().unwrap();
    let nodes: Vec<_> = scene
        .nodes
        .iter()
        .enumerate()
        .filter(
            |(_, node)| matches!(&node.data, NodeData::Effect(effect) if effect.stack_depth == 1),
        )
        .collect();
    let [(index, node)] = nodes[..] else {
        panic!("one stack ability node");
    };
    assert_eq!(node.definition, None);
    assert!(
        !node.programs.is_empty(),
        "the ChangeSpeed program is shown"
    );
    assert!(scene
        .edges
        .iter()
        .all(|link| !(link.source == index && link.kind == EdgeKind::Source.word())));
    let forked = project(&fork).unwrap().admit().unwrap();
    assert_eq!(format!("{scene:?}"), format!("{forked:?}"));
    let (mut game, mut fork) = (game, fork);
    game.resolve_top_of_stack();
    fork.resolve_top_of_stack();
    assert_eq!(game.state.players[active.0].speed, 2);
    assert_eq!(fork.state.players[active.0].speed, 2);
}

/// CR 614.1a: an optional token replacement is one offer to take and one to
/// decline, with or without a doubler competing (CR 616.1).
#[test]
fn scene_offers_declining_an_optional_token_replacement() {
    for doubler in [false, true] {
        let mut game = priority_fixture(&[
            "Moonlit Meditation",
            "Hill Giant",
            "Dragon Fodder",
            "Doubling Season",
        ]);
        let host = game
            .scenario_force_battlefield(PlayerId(0), "Hill Giant", true)
            .unwrap();
        let aura = game
            .scenario_force_battlefield(PlayerId(0), "Moonlit Meditation", true)
            .unwrap();
        game.state.permanents[aura].as_mut().unwrap().attached_to =
            Some(crate::state::game_object::AttachmentTarget::Permanent(
                game.state.permanents[host].as_ref().unwrap().object,
            ));
        if doubler {
            game.scenario_force_battlefield(PlayerId(0), "Doubling Season", true)
                .unwrap();
        }
        let fodder = hand_card(&mut game, PlayerId(0), "Dragon Fodder");
        game.announce_spell_on_stack(PlayerId(0), fodder, Default::default())
            .unwrap();
        game.resolve_top_of_stack();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());

        let scene = project(&game).unwrap().admit().unwrap();
        let actions = &game.action_space().unwrap().actions;
        assert_eq!(offers(&scene).count(), if doubler { 3 } else { 2 });
        let declined = offers(&scene)
            .filter(|edge| matches!(actions[edge.offered.unwrap()], Action::Decline { .. }))
            .map(|edge| edge.literal.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            declined,
            [literal(Some(TextTerm::Decline.word()), Vec::new())]
        );

        for accept in [false, true] {
            let mut game = game.clone();
            step_offer(&mut game, |action| match action {
                Action::ChooseMode { mode: 0, .. } => accept,
                Action::Decline { .. } => !accept,
                _ => false,
            });
            let creatures = |name: &str| {
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|permanent| game.state[permanent.object].name == name)
                    .count()
            };
            let doubled = if doubler { 2 } else { 1 };
            if accept {
                assert_eq!(creatures("Hill Giant"), 1 + 2 * doubled);
            } else {
                assert_eq!(creatures("Goblin Token"), 2 * doubled);
            }
        }
    }
}

/// Lie in Wait has returned Tarmogoyf and its damage waits on a replacement
/// order, so the frame still holds the power the card left with.
#[test]
fn departed_power_projects_while_damage_replacements_are_ordered() {
    use crate::agent::{observation::Observation, record_vocabulary::missing_program_tokens};
    let mut game = priority_fixture(&[
        "Lie in Wait",
        "Tarmogoyf",
        "Daunting Defender",
        "Twinflame Tyrant",
        "Forest",
        "Forest",
        "Swamp",
    ]);
    let (caster, opponent) = (PlayerId(0), PlayerId(1));
    for land in ["Island", "Swamp", "Forest"] {
        game.scenario_force_battlefield(caster, land, true).unwrap();
    }
    game.scenario_force_battlefield(caster, "Twinflame Tyrant", true)
        .unwrap();
    let defender = game
        .scenario_force_battlefield(opponent, "Daunting Defender", true)
        .unwrap();
    // Creature and land make Tarmogoyf's power 2 there, and 1 once it leaves.
    let [goyf, _] = ["Tarmogoyf", "Forest"].map(|name| {
        let card = hand_card(&mut game, caster, name);
        game.move_object(card, ZoneType::Graveyard)
    });
    let lie = hand_card(&mut game, caster, "Lie in Wait");
    game.process_game_events();
    game.scenario_refresh_priority().unwrap();

    step_offer(
        &mut game,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == lie),
    );
    for target in [Target::GraveyardCard(goyf), Target::Permanent(defender)] {
        step_offer(
            &mut game,
            |a| matches!(a, Action::ChooseTarget { target: t, .. } if *t == target),
        );
    }
    while !matches!(
        game.state.suspended_decision.as_ref().map(|s| &s.decision),
        Some(Decision::OrderReplacement { candidates, .. }) if candidates.len() == 2
    ) {
        step_offer(&mut game, |a| matches!(a, Action::PassPriority { .. }));
    }

    project(&game).unwrap().admit().unwrap();
    let departed = (
        crate::scene::TokenKind::Text as u16,
        crate::cards::tokens::name_value("power as it left the graveyard"),
    );
    for viewer in [caster, opponent] {
        let observation = Observation::for_player(&game, viewer);
        let mut frames = game.continuation_frames(viewer);
        game.project_effect_execution(viewer, &mut frames, true)
            .unwrap();
        for frames in [&observation.continuation, &frames] {
            // Only the player ordering the replacements sees the frame.
            assert_eq!(
                frames
                    .iter()
                    .any(|frame| frame.effect_execution.contains(&departed)),
                viewer == opponent
            );
            for frame in frames {
                assert!(missing_program_tokens(&frame.effect_execution).is_empty());
            }
        }
    }
}

#[test]
fn a_chosen_damage_source_shield_reads_encodes_and_names_its_source() {
    use crate::{
        agent::{observation_encoder::ObservationEncoderConfig, observation_rows::InputRows},
        state::{
            card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
            effect::EffectDuration,
        },
    };

    let player = PlayerId(0);
    let mut game = priority_fixture(&["Gray Ogre", "Knight of Grace"]);
    let ogre = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let knight = game
        .scenario_force_battlefield(PlayerId(1), "Knight of Grace", true)
        .unwrap();
    let sources = [
        game.permanent_object(ogre).unwrap(),
        game.permanent_object(knight).unwrap(),
    ];
    for source in sources {
        game.apply_continuous(
            None,
            player,
            [Affected::Player(player)],
            Modification::Replacement(Box::new(ReplacementEffect::ModifyDamage {
                source: DamageSource::Exact(source),
                recipient: DamageRecipient::Matching {
                    players: Some(crate::state::ability::Actor::You),
                    whose: Default::default(),
                    permanents: None,
                    another: false,
                },
                kind: Default::default(),
                transform: DamageTransform::PreventAll,
            })),
            EffectDuration::EndOfTurn,
        );
    }
    game.refresh_priority_actions(player);

    let scene = admitted_scene(&game, false);
    let shields = scene
        .nodes
        .iter()
        .filter(|node| matches!(node.data, NodeData::Effect(_)))
        .count();
    assert_eq!(shields, 2);
    let observation = Observation::for_player(&game, player);
    InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    let shared = crate::agent::shared_effects::project(&game);
    assert_eq!(
        shared.len(),
        2,
        "shields on different sources stay separate"
    );
}

/// CR 601.2h: Throw's Unattach is paid with the cost, so the announced
/// Equipment stays attached while the Scene asks for Unattach, targets, and
/// damage division, and remains observable on the announcement throughout.
#[test]
fn scene_keeps_announced_unattach_attached_until_payment() {
    use crate::state::game_object::AttachmentTarget;
    let mut game = priority_fixture(&[
        "Captain America, First Avenger",
        "Buster Sword",
        "Hill Giant",
    ]);
    let captain = game
        .scenario_force_battlefield(PlayerId(0), "Captain America, First Avenger", true)
        .unwrap();
    let sword = game
        .scenario_force_battlefield(PlayerId(0), "Buster Sword", true)
        .unwrap();
    let giant = game
        .scenario_force_battlefield(PlayerId(1), "Hill Giant", true)
        .unwrap();
    let host = game.state.permanents[captain].as_ref().unwrap().object;
    game.state.permanents[sword].as_mut().unwrap().attached_to =
        Some(AttachmentTarget::Permanent(host));
    game.state.players[0].mana_pool.add(&Mana::parse("3"), None);
    game.scenario_refresh_priority().unwrap();
    step_offer(
        &mut game,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == captain),
    );
    let sword_object = game.state.permanents[sword].as_ref().unwrap().object;
    let sword_def = Some(game.state[sword_object].definition_id.0);

    // PendingChoice::ActivationUnattach asks with AskTerm::Unattach while still attached.
    let unattach_scene = admitted_scene(&game, false);
    assert!(
        ask_text(&unattach_scene).contains(&AskTerm::Unattach.word()),
        "ask: {:?}",
        ask_text(&unattach_scene)
    );
    assert!(game.state.permanents[sword]
        .as_ref()
        .unwrap()
        .attached_to
        .is_some());

    step_offer(
        &mut game,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == sword_object),
    );

    let assert_announced_unattach = |game: &Game, stage: &str| {
        assert!(
            game.state.permanents[sword]
                .as_ref()
                .unwrap()
                .attached_to
                .is_some(),
            "{stage}: Equipment must remain attached until payment"
        );
        let scene = admitted_scene(game, false);
        let selected: Vec<_> = answers(&scene, "selected").collect();
        let [edge] = selected[..] else {
            panic!("{stage}: expected one announced unattach selection edge, got {selected:?}");
        };
        assert_eq!(edge.source, scene.ask.holder, "{stage}");
        assert_eq!(scene.nodes[edge.target].definition, sword_def, "{stage}");
        let program = game
            .announced_program(game.pending_choice.as_ref().unwrap(), PlayerId(0))
            .unwrap();
        assert_eq!(
            program.remembered,
            vec![game.object_reference(sword_object, PlayerId(0))],
            "{stage}"
        );
    };

    // PendingChoice::ActivatedTarget: announced, not yet paid.
    assert_announced_unattach(&game, "ActivatedTarget");

    // Choose two targets to enter PendingChoice::DivideAmount (Buster Sword MV 3).
    step_offer(&mut game, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    step_offer(
        &mut game,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
    );
    step_offer(&mut game, |a| matches!(a, Action::Decline { .. }));
    assert_announced_unattach(&game, "DivideAmount");

    // Finish dividing damage; payment completes and unattaches the Equipment.
    step_offer(&mut game, |a| {
        matches!(a, Action::ChooseMode { mode: 2, .. })
    });
    assert!(game.state.permanents[sword]
        .as_ref()
        .unwrap()
        .attached_to
        .is_none());
    let stack_scene = admitted_scene(&game, false);
    assert!(
        answers(&stack_scene, "selected")
            .any(|edge| stack_scene.nodes[edge.target].definition == sword_def),
        "stacked activation should keep its unattached Equipment edge"
    );
}
