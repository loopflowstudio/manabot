//! Return to Ravnica promos.
use crate::support::{
    game::{five_color_setup, move_to_hand, Scenario},
    inspect::{card_of, top_spell, zone_of},
    play::{cast, choose_mode, pass_until, select_card, settle},
};
use managym::{
    agent::action::ActionSpaceKind,
    state::{
        game_object::{PlayerId, Target},
        payment::{How, Toward},
        zone::ZoneType,
    },
};

fn militants(names: &[&str]) -> Scenario {
    let mut cards = names.to_vec();
    cards.push("Dryad Militant");
    let mut s = five_color_setup(&cards);
    for player in 0..2 {
        s.force_permanent_on_battlefield(player, "Dryad Militant");
    }
    s
}

fn choose_militant(s: &mut Scenario, player: PlayerId, mode: usize) {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(player));
    assert_eq!(s.action_space().actions.len(), 2);
    choose_mode(s, mode);
}

#[test]
fn discard_payment_waits_for_replacement_then_records_one_discard() {
    let mut s = militants(&["Seize the Spoils", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "2R");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast(&mut s, "Seize the Spoils");
    select_card(&mut s, bolt);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
    for mode in 0..2 {
        let mut branch = s.clone();
        choose_militant(&mut branch, PlayerId(0), mode);
        assert_eq!(zone_of(&branch, bolt), Some(ZoneType::Exile));
        // The receipt names the card chosen, as it does a sacrifice.
        let receipt = &top_spell(&branch).spent;
        assert_eq!(
            receipt
                .contributed(How::Discarded, Toward::Printed)
                .collect::<Vec<_>>(),
            [bolt]
        );
        settle(&mut branch);
    }
}

#[test]
fn fizzled_spell_waits_on_stack_for_replacement() {
    let mut s = militants(&["Lightning Bolt", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let target = card_of(&s, ogre);
    s.game_mut().move_object(target, ZoneType::Exile);
    if let [managym::state::stack_object::StackObject::Spell(spell)] =
        s.game_mut().state.stack_objects.as_mut_slice()
    {
        spell.controller = PlayerId(1);
    }
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Stack));
    choose_militant(&mut s, PlayerId(1), 1);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn militant_exiles_both_players_spells_on_resolution_and_countering() {
    use crate::support::{game::move_from_library, inspect::now, play::choose};
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Dryad Militant", "Fumigate", "Counterspell"]);
    let militant = s.force_permanent_on_battlefield(0, "Dryad Militant");
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(0, "3WW");
    s.set_player_mana_pool(1, "UU");
    let fumigate = cast(&mut s, "Fumigate");
    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
    );
    let spell = now(&s, fumigate);
    assert!(s.choose_target(Target::StackSpell(spell)));
    settle(&mut s);
    assert_eq!(zone_of(&s, fumigate), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, counter), Some(ZoneType::Exile));
    assert!(
        s.game().state.permanents[militant].is_some(),
        "Fumigate did not resolve"
    );
}

#[test]
fn both_milled_instants_wait_for_ordering_before_the_batch_commits() {
    use crate::support::game::pin_top;
    let mut s = militants(&["Dread Summons", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "2BB");
    let top = pin_top(&mut s, &["Lightning Bolt", "Lightning Bolt"]);
    cast(&mut s, "Dread Summons");
    choose_mode(&mut s, 2);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_militant(&mut s, PlayerId(0), 0);
    assert!(top
        .iter()
        .all(|o| zone_of(&s, *o) == Some(ZoneType::Library)));
    choose_militant(&mut s, PlayerId(0), 1);
    settle(&mut s);
    assert!(top.iter().all(|o| zone_of(&s, *o) == Some(ZoneType::Exile)));
}

#[test]
fn ward_discard_or_decline_resumes_after_its_own_replacement_choice() {
    use crate::support::{inspect::permanent, play::choose};
    use managym::agent::action::Action;
    let mut s = militants(&["Scavenger Regent", "Lightning Bolt", "Burst Lightning"]);
    let dragon = s.force_permanent_on_battlefield(1, "Scavenger Regent");
    let discard = move_to_hand(&mut s, "Burst Lightning");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(dragon)));
    s.pass_priority();
    s.pass_priority();
    for pay in [false, true] {
        let mut branch = s.clone();
        if pay {
            select_card(&mut branch, discard);
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        choose_militant(&mut branch, PlayerId(0), 0);
        settle(&mut branch);
        assert_eq!(permanent(&branch, dragon).damage, if pay { 3 } else { 0 });
        assert_eq!(
            zone_of(&branch, discard),
            Some(if pay { ZoneType::Exile } else { ZoneType::Hand })
        );
        assert_eq!(zone_of(&branch, bolt), Some(ZoneType::Exile));
    }
}

/// A lone Dryad Militant exiles a resolved Lightning Bolt whether it hit a
/// player or the Militant itself; the Militant is still on the battlefield as
/// the Bolt finishes resolving and only then dies to state-based actions.
#[test]
fn lone_militant_exiles_a_bolt_that_kills_it() {
    for hit_militant in [false, true] {
        let mut s = five_color_setup(&["Dryad Militant", "Lightning Bolt"]);
        let militant = s.force_permanent_on_battlefield(1, "Dryad Militant");
        let militant_card = card_of(&s, militant);
        let bolt = cast(&mut s, "Lightning Bolt");
        let target = if hit_militant {
            Target::Permanent(militant)
        } else {
            Target::Player(PlayerId(1))
        };
        assert!(s.choose_target(target));
        settle(&mut s);
        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
        s.assert_life(1, if hit_militant { 20 } else { 17 });
        assert_eq!(
            zone_of(&s, militant_card),
            Some(if hit_militant {
                ZoneType::Graveyard
            } else {
                ZoneType::Battlefield
            })
        );
    }
}

/// A spell that destroys Dryad Militant goes to its owner's graveyard: the
/// Militant has left the battlefield before the spell finishes resolving.
#[test]
fn militant_destroyed_by_a_spell_does_not_exile_it() {
    let mut s = five_color_setup(&["Dryad Militant", "Luminous Rebuke"]);
    let militant = s.force_permanent_on_battlefield(1, "Dryad Militant");
    let militant_card = card_of(&s, militant);
    s.set_player_mana_pool(0, "4W");
    let rebuke = cast(&mut s, "Luminous Rebuke");
    assert!(s.choose_target(Target::Permanent(militant)));
    settle(&mut s);
    assert_eq!(zone_of(&s, militant_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, rebuke), Some(ZoneType::Graveyard));
}

/// Forge `restInPeace_exilesInsteadOfGraveyard_andStopsWhenGone`: a static
/// graveyard replacement exiles a resolved spell while its source is on the
/// battlefield and stops once it leaves. Dryad Militant stands in for Rest
/// in Peace.
#[test]
fn militant_replacement_stops_when_it_leaves() {
    use crate::support::game::move_card;
    let mut s = five_color_setup(&["Dryad Militant", "Lightning Bolt"]);
    let militant = s.force_permanent_on_battlefield(0, "Dryad Militant");
    let first = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));

    let object = card_of(&s, militant);
    move_card(&mut s, object, ZoneType::Graveyard);
    let second = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    s.assert_life(1, 14);
}

/// CR 700.4 / Oracle text: a cards-only graveyard mover ("card", not "card or
/// token") never redirects tokens, so a creature token still hits the
/// graveyard and triggers "dies" abilities under Dryad Militant and under a
/// cards-only creature graveyard mover (which still exiles a creature card).
#[test]
fn creature_token_dies_under_dryad_militant_and_cards_only_graveyard_movers() {
    use crate::support::game::inject_ability;
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        card::{GraveyardMover, ReplacementEffect, ReplacementZone},
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Dryad Militant", "Gray Ogre", "Lightning Bolt"]);
    let militant = s.force_permanent_on_battlefield(0, "Dryad Militant");
    let watcher = card_of(&s, militant);
    inject_ability(
        &mut s,
        watcher,
        Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::another(CardPredicate::creature())),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );

    let token = s
        .game_mut()
        .create_token("token.saproling", PlayerId(0))
        .unwrap();
    let bolt_token = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(token)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt_token), Some(ZoneType::Exile));
    s.assert_life(0, 21);

    // Replace with a cards-only creature mover (Leyline-of-the-Void-style):
    // a creature card is exiled (no dies trigger), while a creature token
    // still dies and triggers dies.
    s.game_mut().state[watcher].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::all_cards(CardPredicate::creature()),
        to: ReplacementZone::Exile,
        counter: None,
    }];
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.assert_life(0, 21);

    let second_token = s
        .game_mut()
        .create_token("token.saproling", PlayerId(0))
        .unwrap();
    let bolt_second = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(second_token)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt_second), Some(ZoneType::Graveyard));
    s.assert_life(0, 22);
}

#[test]
fn spell_that_destroys_dryad_militant_reaches_the_graveyard_but_lethal_damage_does_not() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    for (removal, destination) in [
        ("Hero's Downfall", ZoneType::Graveyard),
        ("Lightning Bolt", ZoneType::Exile),
    ] {
        let mut s = five_color_setup(&["Dryad Militant", removal]);
        let dryad = s.force_permanent_on_battlefield(1, "Dryad Militant");
        let dying = card_of(&s, dryad);
        let spell = cast(&mut s, removal);
        assert!(s.choose_target(Target::Permanent(dryad)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(destination));
        assert_eq!(zone_of(&s, dying), Some(ZoneType::Graveyard));
    }
}

#[test]
fn instant_discarded_into_exile_still_triggers_and_counts_as_a_nonland() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&[
        "Dryad Militant",
        "Dying to Serve",
        "Esgaroth Garrison",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(1, "Dryad Militant");
    s.force_permanent_on_battlefield(0, "Dying to Serve");
    let discarded = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let garrison = force_new_card_in_hand(&mut s, 0, "Esgaroth Garrison");
    crate::support::play::cast_card(&mut s, garrison);
    crate::support::play::spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, discarded);
    settle(&mut s);
    assert_eq!(zone_of(&s, discarded), Some(ZoneType::Exile));
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Soldier Token")
            .len(),
        1
    );
    assert_eq!(s.battlefield_permanents_named(0, "Zombie Token").len(), 1);
}
