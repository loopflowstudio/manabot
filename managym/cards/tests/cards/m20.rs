//! Tests for cards filed in `src/m20.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::{now, permanent_of, zone_of};
use crate::support::{
    game::five_color_setup,
    play::{cast, settle, spend_colorless},
};
use managym::{
    agent::action::Action,
    state::{game_object::Target, zone::ZoneType},
};

#[test]
fn spectral_sailor_draw_ability_survives_the_sources_destruction() {
    let mut s = five_color_setup(&["Spectral Sailor", "Lightning Strike"]);
    let sailor = s.force_permanent_on_battlefield(0, "Spectral Sailor");
    s.game_mut().scenario_refresh_priority().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==sailor))
        .unwrap();
    s.step_action(index);
    spend_colorless(&mut s);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(sailor)));
    settle(&mut s);
    assert!(s.game().state.permanents[sailor].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Hand), 1);
}

#[test]
fn agent_of_treachery_steals_and_draws_three_with_three_unowned_permanents() {
    use crate::support::{inspect::permanent, play::resolve_everything};
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre"]);
    s.set_player_mana_pool(0, "30UUUUUUUU");
    let ogres: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    for (stolen, ogre) in ogres.iter().enumerate() {
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(*ogre));
        assert_eq!(permanent(&s, *ogre).controller, PlayerId(0));
        assert_eq!(
            s.battlefield_permanents_named(0, "Gray Ogre").len(),
            stolen + 1
        );
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    // Each of the three Agents triggers.
    s.assert_zone_size(0, ZoneType::Hand, hand + 9);
}

#[test]
fn agent_of_treachery_draws_nothing_with_two_unowned_permanents() {
    use crate::support::play::resolve_everything;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Agent of Treachery", "Gray Ogre"]);
    s.set_player_mana_pool(0, "30UUUUUUUU");
    for _ in 0..2 {
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        cast(&mut s, "Agent of Treachery");
        spend_colorless(&mut s);
        settle_until_target(&mut s, Target::Permanent(ogre));
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);
}

/// Resolve the cast creature, aiming its entry trigger at `target`.
fn settle_until_target(s: &mut crate::support::game::Scenario, target: Target) {
    for _ in 0..20 {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target));
        } else if s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
        {
            return;
        } else {
            s.pass_priority();
        }
    }
    panic!("entry trigger did not settle");
}

#[test]
fn brought_back_returns_only_cards_put_into_the_graveyard_from_the_battlefield_this_turn() {
    use crate::support::{
        game::{move_from_library, set_counters},
        inspect::{card_of, offered_targets, permanent},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Brought Back", "Gray Ogre", "Lightning Strike"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let died = card_of(&s, ogre);
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let left = card_of(&s, other);
    let milled = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    // The second Ogre leaves the battlefield and comes back to its owner's
    // graveyard by another route: graveyard to exile to graveyard is a new
    // object, so it no longer qualifies.
    let left = move_card(&mut s, left, ZoneType::Graveyard);
    let left = move_card(&mut s, left, ZoneType::Exile);
    let left = move_card(&mut s, left, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Brought Back");
    let offered = offered_targets(&s);
    let graveyard = |object| {
        s.game()
            .state
            .live(now(&s, object))
            .map(Target::GraveyardCard)
    };
    assert!(offered.contains(&graveyard(died).unwrap()));
    assert!(!offered.contains(&graveyard(milled).unwrap()));
    assert!(!offered.contains(&graveyard(left).unwrap()));
    assert!(s.choose_target(graveyard(died).unwrap()));
    settle(&mut s);
    let returned = permanent_of(&s, died).expect("returned");
    assert!(permanent(&s, returned).tapped);
    // A new object: no counters and no damage carried over.
    assert_eq!(permanent(&s, returned).counters.iter().count(), 0);
    for object in [milled, left] {
        assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    }
}

/// Brineborn Cutthroat has flash and grows only from spells its controller
/// casts during an opponent's turn.
#[test]
fn brineborn_cutthroat_grows_only_from_spells_cast_on_an_opponents_turn() {
    use crate::support::{
        game::{force_new_card_in_hand, Scenario},
        inspect::counters_of,
        play::{cast_card, castable},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind, player::ManaPayment},
    };
    let bolt = |s: &mut Scenario| {
        let card = force_new_card_in_hand(s, 0, "Lightning Bolt");
        cast_card(s, card);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(s);
    };
    let mut s = five_color_setup(&["Brineborn Cutthroat", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let flashed = force_new_card_in_hand(&mut s, 0, "Brineborn Cutthroat");
    cast_card(&mut s, ogre);
    assert!(castable(&mut s, flashed), "flash");
    settle(&mut s);
    let cutthroat = s.force_permanent_on_battlefield(0, "Brineborn Cutthroat");
    bolt(&mut s);
    assert_eq!(counters_of(&s, cutthroat, CounterKind::PlusOnePlusOne), 0);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    s.pass_priority();
    bolt(&mut s);
    assert_eq!(counters_of(&s, cutthroat, CounterKind::PlusOnePlusOne), 1);
    s.assert_life(1, 14);
}

/// Gnarlback Rhino draws when its controller casts a spell targeting it;
/// not for a spell aimed elsewhere, nor for an opponent's spell targeting it.
#[test]
fn gnarlback_rhino_draws_when_you_cast_a_spell_targeting_it() {
    use crate::support::{game::force_new_card_in_hand, inspect::hand, play::cast_card};
    use managym::state::{game_object::PlayerId, player::ManaPayment};
    let mut s = five_color_setup(&[
        "Gnarlback Rhino",
        "Lightning Bolt",
        "Gray Ogre",
        "Fancy Footwork",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let rhino = s.force_permanent_on_battlefield(0, "Gnarlback Rhino");
    let bolt_at = |s: &mut crate::support::game::Scenario, player: usize, target: Target| {
        let card = force_new_card_in_hand(s, player, "Lightning Bolt");
        cast_card(s, card);
        assert!(s.choose_target(target));
        settle(s);
    };
    bolt_at(&mut s, 0, Target::Player(PlayerId(1)));
    assert!(hand(&s, 0).is_empty());
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let footwork = force_new_card_in_hand(&mut s, 0, "Fancy Footwork");
    cast_card(&mut s, footwork);
    assert!(s.choose_target(Target::Permanent(other)));
    assert!(s.choose_target(Target::Permanent(rhino)));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    s.pass_priority();
    bolt_at(&mut s, 1, Target::Permanent(rhino));
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(hand(&s, 1).is_empty());
}

/// Cryptic Caves' draw ability is offered only while its controller
/// controls five or more lands, Caves included, and sacrifices it.
#[test]
fn cryptic_caves_draws_only_with_five_lands() {
    use crate::support::{
        game::{five_color_setup, force_lands},
        inspect::hand,
        play::{activate, offers_ability, settle},
    };
    let mut s = five_color_setup(&["Cryptic Caves"]);
    let caves = s.force_permanent_on_battlefield(0, "Cryptic Caves");
    let lands = s.zone_size(0, managym::state::zone::ZoneType::Battlefield);
    force_lands(&mut s, 0, "Island", 4usize.saturating_sub(lands));
    force_lands(&mut s, 1, "Island", 5);
    s.set_player_mana_pool(0, "1");
    assert!(!offers_ability(&mut s, caves, 0), "four lands");
    s.force_permanent_on_battlefield(0, "Island");
    assert!(offers_ability(&mut s, caves, 0), "five lands");
    let before = hand(&s, 0).len();
    activate(&mut s, caves, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert!(s.game().state.permanents[caves].is_none(), "sacrificed");
}

#[test]
fn token_producer_rapacious_dragon() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Rapacious Dragon"]);
    enter_and_settle(&mut s, "Rapacious Dragon");
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
}

#[test]
fn foundations_grant_empyrean_eagle() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::card_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Empyrean Eagle", "Wind Drake", "Gray Ogre"]);
    let ally = s.force_permanent_on_battlefield(0, "Wind Drake");
    let enemy = s.force_permanent_on_battlefield(1, "Wind Drake");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ally).pt();
    let source = s.force_permanent_on_battlefield(0, "Empyrean Eagle");
    assert_eq!(
        s.game().characteristics(ally).pt(),
        (base.0 + 1, base.1 + 1)
    );
    assert_eq!(s.game().characteristics(source).power, 2);
    assert_eq!(s.game().characteristics(other).pt(), (2, 2));
    assert_eq!(s.game().characteristics(enemy).pt(), base);
    let card = card_of(&s, source);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ally).pt(), base);
}

#[test]
fn foundations_5e_devout_decree() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, offered_targets, zone_of};
    use crate::support::play::{cast, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Devout Decree",
        "Typhoid Rats",
        "Gray Ogre",
        "Savannah Lions",
    ]);
    let rats = s.force_permanent_on_battlefield(1, "Typhoid Rats");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let card = card_of(&s, rats);
    cast(&mut s, "Devout Decree");
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(rats)));
    assert!(offers.contains(&Target::Permanent(ogre)));
    assert!(!offers.contains(&Target::Permanent(lions)));
    assert!(s.choose_target(Target::Permanent(rats)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    settle(&mut s);
}

/// "{T}: Another target creature with power 2 or less can't be blocked this
/// turn": it offers every other creature with power 2 or less, whoever
/// controls it, and the chosen Ogre is not asked to be blocked.
#[test]
fn foundations_5f_goblin_smuggler() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::offered_targets,
        play::{activate, attack_with, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&["Goblin Smuggler", "Gray Ogre", "Craw Wurm"]);
    let smuggler = s.force_permanent_on_battlefield(0, "Goblin Smuggler");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.force_permanent_on_battlefield(0, "Craw Wurm");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Craw Wurm");
    // Haste: the Smuggler taps the turn it arrives.
    activate(&mut s, smuggler, 0);
    let mut offered = offered_targets(&s);
    offered.sort_by_key(|target| format!("{target:?}"));
    let mut wanted = vec![Target::Permanent(ogre), Target::Permanent(theirs)];
    wanted.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(offered, wanted);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let blocks = crate::walk_block_declaration(&mut s);
    assert!(
        blocks.iter().all(|(_, attackers)| attackers.is_empty()),
        "{blocks:?}"
    );
    assert!(blocks.iter().any(|(who, _)| *who == blocker), "{blocks:?}");
}

/// "Whenever you gain life, put a +1/+1 counter on this creature. As long as
/// you have 25 or more life, this creature has double strike": gaining to 25
/// grants double strike at once, and damage below 25 removes it, with the
/// cached characteristics read before each change.
#[test]
fn foundations_5f_twinblade_paladin() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{counters, keywords},
        play::{activate, cast, settle, spend_colorless},
    };
    use managym::state::{
        card::Keyword,
        game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Twinblade Paladin", "Vampire Neonate", "Lightning Bolt"]);
    let paladin = s.force_permanent_on_battlefield(0, "Twinblade Paladin");
    let neonate = s.force_permanent_on_battlefield(0, "Vampire Neonate");
    clear_summoning_sickness(&mut s, neonate);
    s.game_mut().state.players[0].life = 24;
    assert!(!keywords(&s, paladin).has(Keyword::DoubleStrike));

    activate(&mut s, neonate, 0);
    spend_colorless(&mut s);
    // The drain resolves; the gain's trigger waits on the stack.
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.life(0), 25);
    assert!(keywords(&s, paladin).has(Keyword::DoubleStrike));
    settle(&mut s);
    assert_eq!(counters(&s, paladin), 1);
    assert_eq!(s.game().characteristics(paladin).pt(), (4, 4));

    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(s.life(0), 22);
    assert!(!keywords(&s, paladin).has(Keyword::DoubleStrike));
}

/// Drakuseth's attack trigger deals 4 damage to one target and 3 to each
/// of up to two other targets: the primary target is never offered again,
/// and with 16 creatures a side plus both players each clause is still one
/// short sequence of choices.
#[test]
fn drakuseth_target_relation_keeps_its_secondary_targets_distinct() {
    use crate::support::{
        game::{clear_summoning_sickness, deck, Scenario},
        inspect::offered_targets,
        play::{attack_with, pass_until},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::game_object::PlayerId,
    };
    // Enough Ogres for 16 a side beyond the opening hand.
    let cards = deck(&[
        ("Mountain", 10),
        ("Gray Ogre", 30),
        ("Hill Giant", 2),
        ("Drakuseth, Maw of Flames", 1),
    ]);
    let mut s = Scenario::new(cards.clone(), cards, 161);
    s.advance_to_active_step(0, StepKind::Main);
    let drakuseth = s.force_permanent_on_battlefield(0, "Drakuseth, Maw of Flames");
    clear_summoning_sickness(&mut s, drakuseth);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogres: Vec<_> = (0..16)
        .flat_map(|_| {
            [
                s.force_permanent_on_battlefield(0, "Gray Ogre"),
                s.force_permanent_on_battlefield(1, "Gray Ogre"),
            ]
        })
        .collect();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, drakuseth);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    // Drakuseth, the Giant, 32 Ogres and both players (16 friendly + 16 enemy Ogres fold).
    assert_eq!(
        crate::support::inspect::offered_targets_with_aliases(&s).len(),
        36
    );
    let opponent = Target::Player(PlayerId(1));
    assert!(s.choose_target(opponent));
    let secondary = crate::support::inspect::offered_targets_with_aliases(&s);
    assert_eq!(secondary.len(), 35);
    assert!(!secondary.contains(&opponent));
    assert!(s.choose_target(Target::Permanent(giant)));
    let last = crate::support::inspect::offered_targets_with_aliases(&s);
    assert!(!last.contains(&opponent) && !last.contains(&Target::Permanent(giant)));
    let enemy_ogre_target = offered_targets(&s)
        .into_iter()
        .find(|t| matches!(t, Target::Permanent(id) if ogres.iter().skip(1).step_by(2).any(|o| o == id)))
        .unwrap();
    let Target::Permanent(killed_ogre) = enemy_ogre_target else {
        unreachable!()
    };
    assert!(s.choose_target(enemy_ogre_target));
    let life = s.life(1);
    settle(&mut s);
    assert_eq!(s.life(1), life - 4);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s.game().state.permanents[killed_ogre].is_none());
    let surviving_ogre = ogres
        .iter()
        .skip(1)
        .step_by(2)
        .copied()
        .find(|&o| o != killed_ogre)
        .unwrap();
    assert!(s.game().state.permanents[surviving_ogre].is_some());
}

#[test]
fn angel_of_vitality_replaces_lifelink_before_damage_commits() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, choose_mode, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_setup(&["Healer's Hawk", "Angel of Vitality"]);
    let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    let angel = s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.force_permanent_on_battlefield(0, "Angel of Vitality");
    s.game_mut().state.players[0].life = 24;
    clear_summoning_sickness(&mut s, hawk);
    assert_eq!(s.game().characteristics(angel).pt(), (2, 2));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hawk);
    pass_until(&mut s, ActionSpaceKind::Modal);
    s.assert_life(1, 20);
    for mode in 0..2 {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        branch.assert_life(1, 19);
        branch.assert_life(0, 27);
        assert_eq!(branch.game().characteristics(angel).pt(), (4, 4));
    }
}

#[test]
fn angel_of_vitality_moves_elenda_across_each_life_threshold() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::{flow::turn::StepKind, state::card::Keyword};

    for (life, before, after, had_menace) in [(19, 4, 5, false), (28, 5, 10, true)] {
        let mut s = five_color_setup(&[
            "Elenda, Saint of Dusk",
            "Angel of Vitality",
            "Healer's Hawk",
        ]);
        let elenda = s.force_permanent_on_battlefield(0, "Elenda, Saint of Dusk");
        s.force_permanent_on_battlefield(0, "Angel of Vitality");
        let hawk = s.force_permanent_on_battlefield(0, "Healer's Hawk");
        clear_summoning_sickness(&mut s, hawk);
        s.game_mut().state.players[0].life = life;
        let view = s.game().characteristics(elenda);
        assert_eq!(view.pt(), (before, before));
        assert_eq!(view.keywords.has(Keyword::Menace), had_menace);

        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, hawk);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(0, life + 2);
        s.assert_life(1, 19);
        let view = s.game().characteristics(elenda);
        assert_eq!(view.pt(), (after, after));
        assert!(view.keywords.has(Keyword::Menace));
    }
}

/// Colossus Hammer gives the equipped creature +10/+10 and removes flying,
/// both ending when the Hammer is destroyed.
#[test]
fn colossus_hammer_grows_the_creature_and_takes_its_flying_until_it_leaves() {
    use crate::support::{inspect::keywords, play::equip_hammer};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Colossus Hammer", "Wind Drake"]);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    assert!(keywords(&s, drake).has(Keyword::Flying));
    equip_hammer(&mut s, hammer, drake);
    assert_eq!(s.game().characteristics(drake).pt(), (12, 12));
    assert!(!keywords(&s, drake).has(Keyword::Flying));
    let card = crate::support::inspect::card_of(&s, hammer);
    move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().characteristics(drake).pt(), (2, 2));
    assert!(keywords(&s, drake).has(Keyword::Flying));
}

/// With Devout Decree's lone target gone, there is no scry (CR 608.2b).
#[test]
fn devout_decree_does_not_scry_when_its_target_is_gone() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, library_top, zone_of},
        play::{cast, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Devout Decree", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let top = library_top(&s, 0);
    let decree = cast(&mut s, "Devout Decree");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let target = card_of(&s, ogre);
    move_card(&mut s, target, ZoneType::Graveyard);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(library_top(&s, 0), top);
    assert_eq!(zone_of(&s, decree), Some(ZoneType::Graveyard));
}
