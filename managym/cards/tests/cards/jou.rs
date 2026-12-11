//! Tests for cards filed in `src/jou.rs`, in card order.

use crate::support::play::temple_scries_one_and_pays_either_color;

/// Journey into Nyx's two Temples enter tapped, scry 1 as they enter (the
/// top card stays or goes to the bottom, as chosen) and pay either of their
/// two colors, and no other.
#[test]
fn temples_enter_tapped_scry_one_and_supply_either_color() {
    for (name, colors) in [("Temple of Epiphany", "UR"), ("Temple of Malady", "BG")] {
        temple_scries_one_and_pays_either_color(name, colors);
    }
}

/// Dictate of Kruphix has flash, and each player draws an additional card in
/// their own draw step, its controller included.
#[test]
fn dictate_of_kruphix_adds_a_draw_to_each_players_draw_step() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast_card, castable},
    };
    use managym::{
        flow::turn::StepKind,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Dictate of Kruphix", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let dictate = force_new_card_in_hand(&mut s, 0, "Dictate of Kruphix");
    cast_card(&mut s, ogre);
    assert!(castable(&mut s, dictate), "flash");
    let mut s = five_color_setup(&["Dictate of Kruphix"]);
    s.force_permanent_on_battlefield(0, "Dictate of Kruphix");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 2);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
}

#[test]
fn banishing_light_exiles_its_target_until_it_leaves_and_binds_both_appearances() {
    crate::support::cards::assert_linked_exile_departure("Banishing Light", false, 0);
}

#[test]
fn banishing_light_returns_an_aura_only_if_its_owner_can_choose_a_legal_host() {
    use crate::support::{
        game::{five_color_setup, move_card, until_end_of_turn},
        inspect::{card_of, offered_targets, permanent, permanent_of, zone_of},
        play::{cast, enter_until_target, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::{AttachmentTarget, PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[
        "Banishing Light",
        "Pacifism",
        "Gray Ogre",
        "Hill Giant",
        "Disenchant",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let aura = s.force_permanent_on_battlefield(1, "Pacifism");
    let card = card_of(&s, aura);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card_of(&s, giant)));
    let light = enter_until_target(&mut s, "Banishing Light");
    assert!(s.choose_target(Target::Permanent(aura)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let light = permanent_of(&s, light).unwrap();
    for legal_hosts in [false, true] {
        let mut branch = s.clone();
        if legal_hosts {
            until_end_of_turn(
                &mut branch,
                ogre,
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            );
        } else {
            for creature in [ogre, giant] {
                let card = card_of(&branch, creature);
                move_card(&mut branch, card, ZoneType::Exile);
            }
        }
        branch.set_player_mana_pool(0, "1W");
        cast(&mut branch, "Disenchant");
        assert!(branch.choose_target(Target::Permanent(light)));
        if legal_hosts {
            pass_until(&mut branch, ActionSpaceKind::ChooseTarget);
            assert_eq!(branch.action_space().player, Some(PlayerId(1)));
            let hosts = offered_targets(&branch);
            assert_eq!(hosts.len(), 2);
            assert!(hosts.contains(&Target::Permanent(giant)));
            assert!(!hosts.contains(&Target::Permanent(land)));
            assert!(branch.choose_target(Target::Permanent(ogre)));
            settle(&mut branch);
            let back = permanent_of(&branch, card).unwrap();
            assert_eq!(
                permanent(&branch, back).attached_object(),
                branch.game().permanent_object(ogre)
            );
        } else {
            settle(&mut branch);
            assert_eq!(zone_of(&branch, card), Some(ZoneType::Exile));
        }
    }
}

#[test]
fn mana_confluence_pays_one_life_for_any_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::can_cast,
        play::{cast_card, settle},
    };

    for spell in [
        "Healer's Hawk",
        "Wind Drake",
        "Typhoid Rats",
        "Raging Goblin",
        "Llanowar Elves",
    ] {
        let mut s = five_color_unfunded_setup(&["Mana Confluence", spell]);
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        for _ in 0..if spell == "Wind Drake" { 3 } else { 1 } {
            s.force_permanent_on_battlefield(0, "Mana Confluence");
        }
        let card = force_new_card_in_hand(&mut s, 0, spell);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, card), "{spell}");
        cast_card(&mut s, card);
        settle(&mut s);
        s.assert_life(0, if spell == "Wind Drake" { 17 } else { 19 });
    }
}
