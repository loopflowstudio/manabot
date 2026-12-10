//! Conflux.
use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    inspect::{card_of, offered_targets, permanent, zone_of},
    play::{attack_with, cast, settle},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{game_object::Target, zone::ZoneType},
};

#[test]
fn progenitus_protection_covers_targets_blocks_damage_and_attachments() {
    let mut s = five_color_setup(&[
        "Progenitus",
        "Hill Giant",
        "Pyroclasm",
        "Fumigate",
        "Confiscate",
        "Kyoshi Battle Fan",
    ]);
    let hydra = s.force_permanent_on_battlefield(0, "Progenitus");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let mut target = s.clone();
    cast(&mut target, "Confiscate");
    assert!(!offered_targets(&target).contains(&Target::Permanent(hydra)));
    assert!(offered_targets(&target).contains(&Target::Permanent(giant)));

    let mut attached = s.clone();
    let aura = attached.force_permanent_on_battlefield(1, "Confiscate");
    let equipment = attached.force_permanent_on_battlefield(1, "Kyoshi Battle Fan");
    let object = card_of(&attached, hydra);
    let aura_card = card_of(&attached, aura);
    for id in [aura, equipment] {
        attached.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
            object,
        ));
    }
    attached.game_mut().scenario_refresh_priority().unwrap();
    attached.pass_priority();
    assert_eq!(zone_of(&attached, aura_card), Some(ZoneType::Graveyard));
    assert!(permanent(&attached, equipment).attached_object().is_none());

    cast(&mut s, "Pyroclasm");
    settle(&mut s);
    assert_eq!(permanent(&s, hydra).damage, 0);
    assert_eq!(permanent(&s, giant).damage, 2);
    let mut wrath = s.clone();
    cast(&mut wrath, "Fumigate");
    settle(&mut wrath);
    assert!(wrath.game().state.permanents[hydra].is_none());
    assert_eq!(zone_of(&wrath, object), Some(ZoneType::Library));
    clear_summoning_sickness(&mut s, hydra);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hydra);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(s.action_space().actions.iter().all(|a| !matches!(
        a,
        Action::DeclareBlocker {
            attacker: Some(_),
            ..
        }
    )));
}

#[test]
fn finality_competes_with_progenitus_own_replacement() {
    use crate::support::{
        game::set_counters,
        inspect::offer_labels,
        play::{choose_mode, pass_until, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, permanent::CounterKind},
    };
    let mut s = five_color_setup(&["Progenitus", "Fumigate"]);
    let hydra = s.force_permanent_on_battlefield(1, "Progenitus");
    let card = card_of(&s, hydra);
    set_counters(&mut s, hydra, CounterKind::Finality, 1);
    cast(&mut s, "Fumigate");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let labels = offer_labels(&s);
    assert_eq!(labels.len(), 2);
    for (word, zone) in [
        ("Exile instead", ZoneType::Exile),
        ("Reveal and shuffle", ZoneType::Library),
    ] {
        let mut branch = s.clone();
        let mode = labels
            .iter()
            .position(|label| label.contains(word))
            .unwrap();
        choose_mode(&mut branch, mode);
        settle(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(zone));
    }
}

#[test]
fn progenitus_ignores_confiscate_and_required_blocks_and_shuffles_past_militant() {
    let mut s = five_color_setup(&[
        "Progenitus",
        "Confiscate",
        "Joraga Invocation",
        "Dryad Militant",
        "Fumigate",
    ]);
    let hydra = s.force_permanent_on_battlefield(0, "Progenitus");
    let card = card_of(&s, hydra);
    s.force_permanent_on_battlefield(1, "Dryad Militant");
    let land = s.force_permanent_on_battlefield(1, "Island");
    cast(&mut s, "Confiscate");
    assert!(!offered_targets(&s).contains(&Target::Permanent(hydra)));
    assert!(s.choose_target(Target::Permanent(land)));
    settle(&mut s);

    let invocation = cast(&mut s, "Joraga Invocation");
    settle(&mut s);
    assert_eq!(zone_of(&s, invocation), Some(ZoneType::Exile));
    assert_eq!(s.game().characteristics(hydra).pt(), (13, 13));
    clear_summoning_sickness(&mut s, hydra);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hydra);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(!s.action_space().actions.iter().any(|action| matches!(
        action, Action::DeclareBlocker { attacker: Some(id), .. } if *id == hydra
    )));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 7);

    s.set_player_mana_pool(0, "3WW");
    cast(&mut s, "Fumigate");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

/// Path to Exile exiles the target and its controller may fetch a basic
/// land tapped; declining leaves their library unshuffled. A target that is
/// illegal on resolution (hexproof-style recheck) fizzles with no search.
#[test]
fn path_to_exile_exiles_and_lets_its_controller_fetch_a_tapped_basic() {
    use crate::support::{
        game::five_color_setup,
        inspect::{library, permanent_of, tapped},
        play::{choose_mode, pass_until, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, state::game_object::PlayerId};
    let mut s = five_color_setup(&["Path to Exile", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Path to Exile");
    assert!(s.choose_target(Target::Permanent(giant)));
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Exile));

    let order = library(&s, 1);
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 1), order, "declining does not shuffle");

    choose_mode(&mut s, 0);
    let found = crate::support::inspect::offered_cards(&s)[0];
    select_card(&mut s, found);
    settle(&mut s);
    let land = permanent_of(&s, found).expect("on the battlefield");
    assert!(tapped(&s, land));
    assert_eq!(
        s.game().state.permanents[land].as_ref().unwrap().controller,
        PlayerId(1)
    );
    assert_eq!(library(&s, 1).len(), order.len() - 1);
}

/// A target that gained hexproof before resolution is illegal: Path to Exile
/// does nothing and its controller is never offered a search.
#[test]
fn path_to_exile_fizzles_against_a_target_that_became_illegal() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{library, permanent_of},
        play::resolve_everything,
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&["Path to Exile", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "W");
    cast(&mut s, "Path to Exile");
    assert!(s.choose_target(Target::Permanent(giant)));
    let order = library(&s, 1);
    until_end_of_turn(
        &mut s,
        giant,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    resolve_everything(&mut s);
    assert!(permanent_of(&s, card_of(&s, giant)).is_some());
    assert_eq!(library(&s, 1), order);
}
