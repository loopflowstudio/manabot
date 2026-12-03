//! Innistrad: Crimson Vow card behavior.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, move_card, move_from_library, Scenario},
    inspect::{
        card_of, current_object, now, offer_labels, permanent, permanent_of, top_spell, zone_of,
    },
    play::{attack_with, cast, cast_card, resolve_top, settle, spend_colorless},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        card::SpellProfile,
        game_object::{ObjectId, PermanentId, Target},
        zone::ZoneType,
    },
};

fn refresh(s: &mut Scenario) {
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// The `(profile, route)` of every offer that casts `object`. A face with
/// one permitting route leaves its route unnamed.
fn casts(
    s: &Scenario,
    object: ObjectId,
) -> Vec<(
    SpellProfile,
    Option<managym::flow::cast_permission::PlayRoute>,
)> {
    let object = now(s, object);
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match *action {
            Action::CastSpell {
                object: cast,
                profile,
                route,
                ..
            } if cast == object => Some((profile, route)),
            _ => None,
        })
        .collect()
}

fn has_subtype(s: &Scenario, permanent: PermanentId, subtype: &str) -> bool {
    s.game()
        .characteristics(permanent)
        .subtypes
        .iter()
        .any(|t| t == subtype)
}

/// Put player 0's copy of `card` into their graveyard and cast it with
/// disturb onto `host`, leaving the Aura spell on the stack.
fn disturb_onto(s: &mut Scenario, card: &str, host: PermanentId) -> ObjectId {
    let card = move_from_library(s, 0, card, ZoneType::Graveyard);
    refresh(s);
    assert_eq!(casts(s, card), [(SpellProfile::BackFace, None)]);
    cast_card(s, card);
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(s);
    card
}

// Disturb (CR 702.146) -----------------------------------------------------

/// CR 702.146a-b, 712.8e, 712.11: disturb casts the back face from the
/// graveyard for the disturb cost, as an Aura with the front face's mana
/// value. Only disturb casts that face, and only from the graveyard; a
/// "spells only from hand" prohibition stops it.
#[test]
fn drogskol_infantry_disturbs_its_back_face_from_the_graveyard_only() {
    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre", "Drannith Magistrate"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Drogskol Infantry", ZoneType::Hand);
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::Front, None)]);

    move_card(&mut s, card, ZoneType::Graveyard);
    let magistrate = s.force_permanent_on_battlefield(1, "Drannith Magistrate");
    refresh(&mut s);
    assert!(casts(&s, card).is_empty());
    let magistrate = card_of(&s, magistrate);
    move_card(&mut s, magistrate, ZoneType::Graveyard);
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    assert!(offer_labels(&s)
        .iter()
        .any(|label| label.contains("Drogskol Armaments") && label.contains("disturb for {3}{W}")));

    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.mana().len(), 4);
    let stacked = &s.game().state[spell.object];
    assert_eq!(stacked.name, "Drogskol Armaments");
    assert!(stacked.has_subtype("Aura"));
    assert_eq!(stacked.mana_value_with_x(0), 2);

    settle(&mut s);
    let aura = permanent_of(&s, card).expect("the Aura resolves onto the battlefield");
    let object = current_object(&s, card);
    assert_eq!(object.name, "Drogskol Armaments");
    assert!(object.is_transformed());
    assert_eq!(object.mana_value_with_x(0), 2);
    assert_eq!(permanent(&s, aura).attached_to, Some(card_of(&s, ogre)));
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

/// The back face's own replacement exiles it when it would go to a
/// graveyard from the stack or the battlefield (CR 702.146b), front face up.
#[test]
fn disturbed_auras_are_exiled_when_countered_or_left_unattached() {
    let mut s = five_color_setup(&["Drogskol Infantry", "Gray Ogre", "Cancel"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    let cancel = move_from_library(&mut s, 0, "Cancel", ZoneType::Hand);
    let spell = top_spell(&s).object;
    cast_card(&mut s, cancel);
    assert!(s.choose_target(Target::StackSpell(spell)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Drogskol Infantry");

    // A second copy resolves; its host leaves, and the unattached Aura is
    // exiled by the state-based action instead of going to the graveyard.
    let card = disturb_onto(&mut s, "Drogskol Infantry", ogre);
    settle(&mut s);
    assert!(permanent_of(&s, card).is_some());
    let host = card_of(&s, ogre);
    move_card(&mut s, host, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, card).name, "Drogskol Infantry");
}

/// Leaving for a zone other than a graveyard is not replaced: a bounced
/// disturbed Aura returns to hand as the front face, castable only as such.
#[test]
fn a_bounced_disturbed_aura_returns_to_hand_front_face_up() {
    let mut s = five_color_setup(&["Lantern Bearer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = disturb_onto(&mut s, "Lantern Bearer", ogre);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(managym::state::card::Keyword::Flying));
    move_card(&mut s, card, ZoneType::Hand);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert_eq!(current_object(&s, card).name, "Lantern Bearer");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::Front, None)]);
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
}

/// Mirrorhall Mimic enters as a copy that is also a Spirit, returns to the
/// graveyard as itself and disturbs into Ghastly Mimicry, which copies its
/// host as a Spirit token in its controller's upkeep.
#[test]
fn mirrorhall_mimic_copies_as_a_spirit_then_disturbs_into_ghastly_mimicry() {
    let mut s = five_color_setup(&["Mirrorhall Mimic", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mimic = cast(&mut s, "Mirrorhall Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copy = permanent_of(&s, mimic).expect("the copy enters");
    assert_eq!(current_object(&s, mimic).name, "Gray Ogre");
    assert!(has_subtype(&s, copy, "Spirit"));

    move_card(&mut s, mimic, ZoneType::Graveyard);
    assert_eq!(current_object(&s, mimic).name, "Mirrorhall Mimic");
    let card = disturb_onto(&mut s, "Mirrorhall Mimic", ogre);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Ghastly Mimicry");

    s.advance_to_active_step(0, StepKind::Upkeep);
    settle(&mut s);
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 2);
    let token = *ogres.iter().find(|&&p| p != ogre).unwrap();
    assert!(has_subtype(&s, token, "Spirit"));
    assert!(!has_subtype(&s, ogre, "Spirit"));
}

/// Dorothea is sacrificed at end of combat after attacking. Disturbed as
/// Dorothea's Retribution, its host's attacks make a 4/4 flying Spirit
/// token tapped and attacking, sacrificed at end of combat.
#[test]
fn dorothea_sacrifices_after_combat_and_her_retribution_makes_attacking_spirits() {
    let mut s = five_color_setup(&["Dorothea, Vengeful Victim", "Gray Ogre"]);
    let dorothea = s.force_permanent_on_battlefield(0, "Dorothea, Vengeful Victim");
    let card = card_of(&s, dorothea);
    clear_summoning_sickness(&mut s, dorothea);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dorothea);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "20WWUU");
    refresh(&mut s);
    assert_eq!(casts(&s, card), [(SpellProfile::BackFace, None)]);
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(current_object(&s, card).name, "Dorothea's Retribution");

    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    let spirits = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(spirits.len(), 1);
    let spirit = spirits[0];
    assert_eq!(s.game().characteristics(spirit).pt(), (4, 4));
    assert!(permanent(&s, spirit).tapped && permanent(&s, spirit).attacking);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(s.battlefield_permanents_named(0, "Spirit Token").is_empty());
    assert!(permanent_of(&s, card).is_some());
}

/// Each static disturbed Aura changes only its host.
#[test]
fn disturbed_auras_grant_their_printed_bonuses() {
    use managym::state::card::{Keyword, Keywords};
    for (card, pt, keywords) in [
        (
            "Kindly Ancestor",
            (2, 2),
            Keywords::of(&[Keyword::Lifelink]),
        ),
        (
            "Twinblade Geist",
            (2, 2),
            Keywords::of(&[Keyword::DoubleStrike]),
        ),
        ("Binding Geist", (0, 2), Keywords::default()),
    ] {
        let mut s = five_color_setup(&[card, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let other = s.force_permanent_on_battlefield(1, "Gray Ogre");
        disturb_onto(&mut s, card, ogre);
        settle(&mut s);
        let host = s.game().characteristics(ogre);
        assert_eq!((host.pt(), host.keywords), (pt, keywords), "{card}");
        assert_eq!(s.game().characteristics(other).pt(), (2, 2), "{card}");
    }
}

/// Distracting Geist taps a creature the defending player controls when it
/// attacks, and Clever Distraction gives its host the same trigger.
#[test]
fn distracting_geist_and_clever_distraction_tap_a_defending_creature() {
    let mut s = five_color_setup(&["Distracting Geist", "Gray Ogre"]);
    let geist = s.force_permanent_on_battlefield(0, "Distracting Geist");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    disturb_onto(&mut s, "Distracting Geist", ogre);
    settle(&mut s);
    clear_summoning_sickness(&mut s, geist);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(permanent(&s, blocker).tapped);
}

/// Binding Geist's attack gives an opposing creature -2/-0 this turn.
#[test]
fn binding_geist_weakens_an_opposing_creature_when_it_attacks() {
    let mut s = five_color_setup(&["Binding Geist", "Gray Ogre"]);
    let geist = s.force_permanent_on_battlefield(0, "Binding Geist");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, geist);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, geist);
    settle(&mut s);
    assert_eq!(s.game().characteristics(enemy).pt(), (0, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(enemy).pt(), (2, 2));
}

/// Catlike Curiosity's host draws when it deals combat damage to a player.
#[test]
fn catlike_curiosity_draws_on_combat_damage_to_a_player() {
    let mut s = five_color_setup(&["Mischievous Catgeist", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    disturb_onto(&mut s, "Mischievous Catgeist", ogre);
    settle(&mut s);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}
