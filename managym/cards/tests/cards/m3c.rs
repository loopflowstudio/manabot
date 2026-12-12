//! Tests for cards filed in `src/m3c.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, move_card, move_from_library},
    inspect::{card_of, permanent_named, zone_of},
    play::{attack_with_group, settle},
};
use managym::{
    flow::turn::StepKind,
    state::{game_object::ObjectKind, zone::ZoneType},
};

#[test]
fn cr_111_11_disa_creates_a_token_with_tarmogoyf_oracle_characteristics() {
    let mut s = five_color_setup(&[
        "Disa the Restless",
        "Tarmogoyf",
        "Gray Ogre",
        "Llanowar Elves",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Disa the Restless");
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    for attacker in [a, b] {
        clear_summoning_sickness(&mut s, attacker);
    }
    move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Graveyard);

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[a, b]);
    s.advance_to_step(StepKind::PostcombatMain);
    s.assert_life(1, 17);
    assert_eq!(s.battlefield_permanents_named(0, "Tarmogoyf").len(), 1);
    let goyf = permanent_named(&s, "Tarmogoyf");
    let token = &s.game().state[card_of(&s, goyf)];
    let catalog = managym::cards::content_pack::default_content_pack();
    let card = catalog
        .definition(catalog.definition_id("Tarmogoyf").unwrap())
        .unwrap();
    assert_eq!(token.kind(), ObjectKind::Token);
    assert_eq!(token.copiable_definition().as_ref(), card.printed.as_ref());
    assert_eq!(s.game().characteristics(goyf).pt(), (2, 3));

    move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(goyf).pt(), (3, 4));
}

#[test]
fn disa_returns_your_lhurgoyf_card_from_a_graveyard_move_except_from_the_battlefield() {
    let mut s = five_color_setup(&["Disa the Restless", "Tarmogoyf"]);
    s.force_permanent_on_battlefield(0, "Disa the Restless");
    let opponents = move_from_library(&mut s, 1, "Tarmogoyf", ZoneType::Graveyard);
    assert!(s.game().state.pending_triggers.is_empty());
    let own = move_from_library(&mut s, 0, "Tarmogoyf", ZoneType::Graveyard);
    assert_eq!(s.game().state.pending_triggers.len(), 1);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, opponents), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, own), Some(ZoneType::Battlefield));

    let goyf = permanent_named(&s, "Tarmogoyf");
    let card = card_of(&s, goyf);
    move_card(&mut s, card, ZoneType::Graveyard);
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Discarding a hand puts each Tarmogoyf onto the battlefield through its own
/// Disa trigger, while the discarded non-Lhurgoyf cards stay in the graveyard.
#[test]
fn disa_returns_each_discarded_lhurgoyf() {
    use crate::support::{
        game::{clear_hand, force_new_card_in_hand},
        play::{cast, choose_mode},
    };
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_setup(&["Disa the Restless", "Tarmogoyf", "Gray Ogre", "Mind Twist"]);
    s.force_permanent_on_battlefield(0, "Disa the Restless");
    clear_hand(&mut s, 0);
    let goyfs = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Tarmogoyf"));
    let ogres = [0, 1].map(|_| force_new_card_in_hand(&mut s, 0, "Gray Ogre"));
    force_new_card_in_hand(&mut s, 0, "Mind Twist");
    s.set_player_mana_pool(0, "4B");
    cast(&mut s, "Mind Twist");
    choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    for goyf in goyfs {
        assert_eq!(zone_of(&s, goyf), Some(ZoneType::Battlefield));
    }
    for ogre in ogres {
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    }
}

#[test]
fn cr_122_1_final_act_exiles_graveyards_and_strips_opponent_counters_only() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::zone_of,
        play::{cast, choose_mode, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Final Act", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let grave = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    for (player, kind, n) in [
        (0, CounterKind::Poison, 2),
        (1, CounterKind::Poison, 3),
        (1, CounterKind::Fire, 4),
    ] {
        s.game_mut().state.players[player].counters.change(kind, n);
    }
    s.set_player_mana_pool(0, "4BB");
    cast(&mut s, "Final Act");
    choose_mode(&mut s, 3);
    choose_mode(&mut s, 4);
    settle(&mut s);
    assert_eq!(zone_of(&s, grave), Some(ZoneType::Exile));
    assert!(s.game().state.players[1].counters.is_empty());
    assert_eq!(
        s.game().state.players[0].counters.get(CounterKind::Poison),
        2
    );
    // Creatures were not a chosen mode.
    assert_eq!(permanent_named(&s, "Llanowar Elves"), elves);
    assert!(s.game().permanent_object(ogre).is_some());
}

/// Final Act performs chosen modes in the order written (CR 700.2): the
/// creature destroyed by the first mode is in the graveyard the fourth exiles.
#[test]
fn final_act_performs_chosen_modes_in_written_order() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, settle},
    };
    let mut s = five_color_setup(&["Final Act", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "4BB");
    cast(&mut s, "Final Act");
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 3);
    settle(&mut s);
    let count = |zone| {
        s.game()
            .state
            .zone_cards(zone, managym::state::game_object::PlayerId(1))
            .count()
    };
    assert_eq!(count(ZoneType::Exile), 1);
    assert_eq!(count(ZoneType::Graveyard), 0);
}
