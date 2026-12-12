//! Tests for cards filed in `src/m10.rs`, in card order.
use crate::support::game::{
    clear_summoning_sickness, five_color_setup, force_new_card_in_hand, until_end_of_turn,
};
use crate::support::inspect::counters_of;
use crate::support::play::{cast_card, pass_until, settle, tap_for_mana};
use managym::agent::action::{ActionSpaceKind, ActionType};
use managym::flow::turn::StepKind;
use managym::state::effect::Modification;
use managym::state::game_object::{PlayerId, Target};
use managym::state::permanent::CounterKind;
use managym::state::player::ManaPayment;

/// Elvish Archdruid's mana ability counts the Elves its controller controls
/// as it is activated, itself included, and resolves at once (CR 605.3a).
/// Losing its other abilities keeps that mana ability (CR 605.1a) and ends
/// the lord bonus; losing the Elf type leaves nothing to count.
#[test]
fn elvish_archdruid_adds_green_for_each_elf_off_the_stack() {
    const GREEN: usize = 4;
    for (case, expected_green, token_pt) in [
        ("lord", 3, (2, 2)),
        ("nonmana abilities lost", 3, (1, 1)),
        ("no elf type", 2, (2, 2)),
    ] {
        let mut s = five_color_setup(&["Elvish Archdruid"]);
        s.allow_priority_floats();
        let druid = s.force_permanent_on_battlefield(0, "Elvish Archdruid");
        clear_summoning_sickness(&mut s, druid);
        let elves: Vec<_> = (0..2)
            .map(|_| {
                s.game_mut()
                    .create_token("token.elf_warrior_1_1_g", PlayerId(0))
                    .unwrap()
            })
            .collect();
        let opposing_elf = s
            .game_mut()
            .create_token("token.elf_warrior_1_1_g", PlayerId(1))
            .unwrap();
        match case {
            "nonmana abilities lost" => {
                until_end_of_turn(&mut s, druid, Modification::LoseNonManaAbilities)
            }
            "no elf type" => until_end_of_turn(
                &mut s,
                druid,
                Modification::SetCreatureTypes(vec!["Druid".into()]),
            ),
            _ => {}
        }
        assert_eq!(
            s.game().characteristics(elves[0]).pt(),
            token_pt,
            "{case}: lord bonus"
        );
        assert_eq!(s.game().characteristics(druid).pt(), (2, 2));
        assert_eq!(s.game().characteristics(opposing_elf).pt(), (1, 1));
        assert_eq!(
            s.game().characteristics(druid).activated_abilities.len(),
            1,
            "{case}: the mana ability stays"
        );
        s.set_player_mana_pool(0, "");
        s.game_mut().scenario_refresh_priority().unwrap();
        tap_for_mana(&mut s, druid);
        assert!(
            s.game().state.stack_objects.is_empty(),
            "{case}: off the stack"
        );
        assert_eq!(
            s.game().state.players[0].mana_pool.mana[GREEN],
            expected_green,
            "{case}: green added"
        );
    }
}

/// Mold Adder may grow when an opponent casts a blue or black spell: the
/// controller accepts or declines, a blue-black spell triggers it once, and a
/// red spell or its controller's own blue spell not at all.
#[test]
fn mold_adder_may_grow_when_an_opponent_casts_a_blue_or_black_spell() {
    let mut s = five_color_setup(&[
        "Mold Adder",
        "Consider",
        "Foggy Swamp Spirit Keeper",
        "Lightning Bolt",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let adder = s.force_permanent_on_battlefield(0, "Mold Adder");
    let own = force_new_card_in_hand(&mut s, 0, "Consider");
    cast_card(&mut s, own);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    let consider = force_new_card_in_hand(&mut s, 1, "Consider");
    cast_card(&mut s, consider);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let pending = s.game().clone();
    for accept in [false, true] {
        *s.game_mut() = pending.clone();
        assert!(s.take_action_by_type(if accept {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        settle(&mut s);
        assert_eq!(
            counters_of(&s, adder, CounterKind::PlusOnePlusOne),
            i32::from(accept)
        );
    }
    let keeper = force_new_card_in_hand(&mut s, 1, "Foggy Swamp Spirit Keeper");
    cast_card(&mut s, keeper);
    assert_eq!(s.game().state.stack_objects.len(), 2, "one trigger");
    let mut countered = s.clone();
    countered.set_player_mana_pool(0, "UU");
    crate::counter_pending_spell(&mut countered, keeper, 0);
    assert_eq!(countered.game().state.stack_objects.len(), 1);
    pass_until(&mut countered, ActionSpaceKind::PayOrNot);
    assert!(countered.take_action_by_type(ActionType::PayCost));
    settle(&mut countered);
    assert_eq!(
        counters_of(&countered, adder, CounterKind::PlusOnePlusOne),
        2
    );
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    settle(&mut s);
    assert_eq!(counters_of(&s, adder, CounterKind::PlusOnePlusOne), 2);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
}

#[test]
fn foundations_spell_essence_scatter() {
    crate::check_counterspell("Essence Scatter", "Gray Ogre", "Sol Ring");
    crate::check_counterspell("Essence Scatter", "Solemn Simulacrum", "Sol Ring");
}

#[test]
fn cr_613_5_honor_of_the_pure_reads_the_layer_five_color() {
    use crate::support::game::{five_color_setup, until_end_of_turn};
    use managym::state::{
        effect::Modification,
        mana::{Color, Colors},
    };

    let mut s = five_color_setup(&["Honor of the Pure", "Diregraf Ghoul"]);
    s.force_permanent_on_battlefield(0, "Honor of the Pure");
    let knight = s.force_permanent_on_battlefield(0, "Diregraf Ghoul");
    for (color, pt) in [
        (Color::Black, (2, 2)),
        (Color::White, (3, 3)),
        (Color::Red, (2, 2)),
    ] {
        until_end_of_turn(
            &mut s,
            knight,
            Modification::SetColors(Colors::from_iter([color])),
        );
        assert_eq!(s.game().characteristics(knight).pt(), pt);
    }
}

#[test]
fn cr_613_6_act_of_treason_changes_control_and_grants_haste() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{card_of, keywords, permanent, permanent_of, tapped},
        play::{attack_with, cast, cast_card, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::PlayerId},
    };

    let mut s = five_color_setup(&[
        "Act of Treason",
        "Gray Ogre",
        "Bear Cub",
        "Blanchwood Armor",
        "Basilisk Collar",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let sword = s.force_permanent_on_battlefield(1, "Basilisk Collar");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "4G");
    let aura = force_new_card_in_hand(&mut s, 1, "Blanchwood Armor");
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    let aura = permanent_of(&s, aura).unwrap();
    crate::support::play::activate(&mut s, sword, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    // A legal target need not be tapped or controlled by an opponent.
    s.set_player_mana_pool(0, "2R");
    let mut own = s.clone();
    cast(&mut own, "Act of Treason");
    assert!(own.choose_target(Target::Permanent(cub)));
    spend_colorless(&mut own);
    settle(&mut own);
    assert!(keywords(&own, cub).has(Keyword::Haste));

    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(0));
    for attachment in [aura, sword] {
        assert_eq!(permanent(&s, attachment).controller, PlayerId(1));
        assert_eq!(
            permanent(&s, attachment).attached_object(),
            Some(card_of(&s, ogre))
        );
    }
    assert!(!tapped(&s, ogre));
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
}

/// CR 704.3: after Pyroclasm kills Elvish Archdruid, state-based actions
/// check again and the Elf it was holding at 3/3 dies with 2 damage.
/// Wildborn Preserver stands in for Nettle Sentinel.
#[test]
fn elvish_archdruid_dying_drops_a_damaged_elf_below_lethal() {
    use crate::support::play::{cast, spend_colorless};

    let mut s = five_color_setup(&["Elvish Archdruid", "Wildborn Preserver", "Pyroclasm"]);
    let druid = s.force_permanent_on_battlefield(0, "Elvish Archdruid");
    let elf = s.force_permanent_on_battlefield(0, "Wildborn Preserver");
    assert_eq!(s.game().characteristics(elf).pt(), (3, 3));
    cast(&mut s, "Pyroclasm");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[druid].is_none());
    assert!(s.game().state.permanents[elf].is_none());
}

/// Divination draws its controller two cards.
#[test]
fn divination_draws_two_cards() {
    use crate::support::play::{cast, settle};
    let mut s = five_color_setup(&["Divination"]);
    cast(&mut s, "Divination");
    let hand = s.zone_size(0, managym::state::zone::ZoneType::Hand);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        hand + 2
    );
}

/// Runeclaw Bear is a vanilla 2/2.
#[test]
fn runeclaw_bear_is_a_vanilla_two_two() {
    crate::printed_creature_combat("Runeclaw Bear", 2, 2, &[]);
}

/// Goblin Chieftain has haste itself and gives other Goblin creatures its
/// controller controls +1/+1 and haste, later entrants included; it never
/// helps the opponent's Goblins or non-Goblins.
#[test]
fn goblin_chieftain_pumps_and_hastes_only_your_other_goblins() {
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Goblin Chieftain", "Gray Ogre"]);
    let chief = s.force_permanent_on_battlefield(0, "Goblin Chieftain");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine = s
        .game_mut()
        .create_token("token.goblin_1_1_r", PlayerId(0))
        .unwrap();
    let theirs = s
        .game_mut()
        .create_token("token.goblin_1_1_r", PlayerId(1))
        .unwrap();
    let chars = |s: &crate::support::game::Scenario, id| s.game().characteristics(id);
    assert_eq!(chars(&s, chief).pt(), (2, 2));
    assert!(chars(&s, chief).keywords.has(Keyword::Haste));
    assert_eq!(chars(&s, mine).pt(), (2, 2));
    assert!(chars(&s, mine).keywords.has(Keyword::Haste));
    assert_eq!(chars(&s, theirs).pt(), (1, 1));
    assert!(!chars(&s, theirs).keywords.has(Keyword::Haste));
    assert_eq!(chars(&s, ogre).pt(), (2, 2));
    assert!(!chars(&s, ogre).keywords.has(Keyword::Haste));
}
