//! Time Spiral card behavior.
use crate::support::game::five_color_setup;
use crate::support::play::settle;
use managym::state::game_object::PlayerId;
use managym::state::permission::LeaveStack;
use managym::state::zone::ZoneType;

#[test]
fn foundations_spell_cancel() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{now, zone_of};
    use crate::support::play::{cast, settle, spend_colorless};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Cancel", "Gray Ogre"]);
    let victim = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    cast(&mut s, "Cancel");
    assert!(s.choose_target(Target::StackSpell(now(&s, victim))));
    settle(&mut s);
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
}

#[test]
fn mystical_teachings_finds_instant_or_flash_and_flashbacks() {
    use crate::support::game::{clear_hand, five_color_setup, move_to_hand};
    use crate::support::inspect::{offered_cards, zone_of};
    use crate::support::play::{cast_card, pass_until, select_card, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Mystical Teachings",
        "Lightning Bolt",
        "High Fae Trickster",
        "Gray Ogre",
        "Seismic Rupture",
    ]);
    clear_hand(&mut s, 0);
    let teachings = move_to_hand(&mut s, "Mystical Teachings");
    cast_card(&mut s, teachings);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);

    let names: Vec<_> = offered_cards(&s)
        .into_iter()
        .map(|id| s.game().state[id].name.clone())
        .collect();
    assert!(names.iter().any(|n| n == "Lightning Bolt"));
    assert!(names.iter().any(|n| n == "High Fae Trickster"));
    assert!(!names.iter().any(|n| n == "Gray Ogre"));
    assert!(!names.iter().any(|n| n == "Seismic Rupture"));

    let trickster = offered_cards(&s)
        .into_iter()
        .find(|id| s.game().state[*id].name == "High Fae Trickster")
        .unwrap();
    select_card(&mut s, trickster);
    settle(&mut s);
    assert_eq!(zone_of(&s, trickster), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, teachings), Some(ZoneType::Graveyard));

    // Flashback from graveyard for {5}{B}, then exiled.
    let gy_teachings = crate::support::inspect::now(&s, teachings);
    cast_card(&mut s, gy_teachings);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let bolt = offered_cards(&s)
        .into_iter()
        .find(|id| s.game().state[*id].name == "Lightning Bolt")
        .unwrap();
    select_card(&mut s, bolt);
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, gy_teachings), Some(ZoneType::Exile));
}

#[test]
fn cr_607_4_paradise_plume_links_life_and_mana_to_the_chosen_color() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::permanent_named,
        play::{
            cast, cast_card, choose_entry_value, choose_mode, pass_until, settle, spend_colorless,
            tap_for_mana,
        },
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            game_object::{PlayerId, Target},
            mana::Mana,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Paradise Plume",
        "Lightning Bolt",
        "Giant Growth",
        "Gray Ogre",
    ]);
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    let growth = move_from_library(&mut s, 1, "Giant Growth", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Paradise Plume");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_entry_value(&mut s, "Green");
    settle(&mut s);

    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    let plume = permanent_named(&s, "Paradise Plume");
    tap_for_mana(&mut s, plume);
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("G")
    );

    s.pass_priority();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "red does not trigger the Plume"
    );
    settle(&mut s);
    s.assert_life(0, 17);

    s.pass_priority();
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "green triggers the Plume"
    );
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    decline.assert_life(0, 17);

    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_life(0, 18);
}

/// CR 601.2a: Think Twice moves to the stack as its flashback is announced,
/// before any cost is paid, so its own delve can't exile it.
#[test]
fn think_twice_flashback_moves_to_stack_before_mana_and_cannot_self_exile() {
    use crate::support::game::{five_color_unfunded_setup, plant_in_graveyard};
    use crate::support::inspect::{can_cast, now, offered_cards_with_aliases, top_spell, zone_of};
    use crate::support::play::{cast_card, pay_rest, settle};
    use managym::state::zone::ZoneType;

    let mut s =
        five_color_unfunded_setup(&["Teval, Arbiter of Virtue", "Think Twice", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    s.force_permanent_on_battlefield(0, "Island");
    let twice = plant_in_graveyard(&mut s, 0, "Think Twice");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    // Flashback {2}{U} with one Island and one other graveyard card: one
    // generic short, since Think Twice can't pay for itself.
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, twice));

    plant_in_graveyard(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, twice));
    cast_card(&mut s, twice);
    let spell = now(&s, twice);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    assert_eq!(top_spell(&s).cast_from, ZoneType::Graveyard);
    assert_eq!(
        top_spell(&s).leave_stack,
        managym::state::permission::LeaveStack::Exile,
    );
    let offered = offered_cards_with_aliases(&s);
    assert_eq!(offered.len(), 2, "{offered:?}");
    assert!(!offered.contains(&spell));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, twice), Some(ZoneType::Exile));
}

#[test]
fn think_twice_draws_from_hand_then_graveyard() {
    use crate::support::{
        game::move_from_library,
        inspect::{now, top_spell, zone_of},
        play::choose,
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Think Twice"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let card = move_from_library(&mut s, 0, "Think Twice", ZoneType::Hand);
    for (flashback, price, destination) in
        [(false, 2, ZoneType::Graveyard), (true, 3, ZoneType::Exile)]
    {
        s.set_player_mana_pool(0, if flashback { "2U" } else { "1U" });
        s.game_mut().scenario_refresh_priority().unwrap();
        let object = now(&s, card);
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object: legal, .. } if *legal == object),
        );
        let spell = top_spell(&s);
        assert_eq!((spell.leave_stack == LeaveStack::Exile), flashback);
        assert_eq!(spell.spent.mana().len(), price);
        let size = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
        settle(&mut s);
        assert_eq!(
            s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            size + 1
        );
        assert_eq!(zone_of(&s, card), Some(destination));
    }
}

#[test]
fn think_twice_flashback_pays_the_alternative_cost_and_exiles_on_departure() {
    crate::support::cards::flashback_cast_and_departure("Think Twice", "2U", 2);
}

#[test]
fn paradise_plume_with_no_chosen_color_neither_triggers_nor_adds_colorless() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{permanent, top_spell},
        play::{cast_card, settle, tap_for_mana},
    };
    use managym::state::mana::Mana;

    let mut s = five_color_unfunded_setup(&["Paradise Plume", "Sol Ring"]);
    // Set up the no-choice state directly, as if Plume's text was acquired
    // after the permanent entered.
    let plume = s.force_permanent_on_battlefield(0, "Paradise Plume");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "1");
    cast_card(&mut s, ring);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(top_spell(&s).object, crate::support::inspect::now(&s, ring));
    settle(&mut s);
    s.assert_life(0, 20);
    let empty = Mana::parse("");
    s.allow_priority_floats();
    s.game_mut().scenario_refresh_priority().unwrap();
    tap_for_mana(&mut s, plume);
    assert!(permanent(&s, plume).tapped);
    assert_eq!(s.game().state.players[0].mana_pool.mana(), &empty);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn terramorphic_expanse_sacrifices_for_a_tapped_basic() {
    use crate::support::inspect::{card_of, offered_cards, zone_of};
    use crate::support::play::{activate, resolve_top, select_card};
    let mut s = five_color_setup(&["Terramorphic Expanse"]);
    let land = s.force_permanent_on_battlefield(0, "Terramorphic Expanse");
    let card = card_of(&s, land);
    let before = s.game().state.permanents.iter().flatten().count();
    activate(&mut s, land, 0);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    let basic = offered_cards(&s)[0];
    select_card(&mut s, basic);
    settle(&mut s);
    let entered = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(entered.len(), before);
    assert!(entered.iter().all(|p| p.tapped));
}
