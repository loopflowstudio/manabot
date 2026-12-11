//! CR 707: copy effects and copiable values.

use crate::support::{
    game::{move_to_hand, response_priority_setup},
    inspect::{permanent_of, zone_of},
    play::{cast_card, cast_clone_as, settle},
};
use managym::state::{
    ability::{Actor, Effect, ObjectClause, ObjectSelector, TargetSpec, Whose},
    effect::{EffectDuration, Modification},
    game_object::Target,
    predicate::CardPredicate,
    zone::{ZoneSet, ZoneType},
};

#[test]
fn cr_707_2_clone_does_not_copy_a_resolved_power_modifier() {
    let mut s = response_priority_setup(&["Fumigate", "Clone", "Gray Ogre", "Hill Giant"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let source = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = move_to_hand(&mut s, "Fumigate");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::destroy(ObjectSelector::target(TargetSpec::creature())),
        Effect::ApplyContinuous {
            affected: ObjectSelector::each(ObjectClause::creature_opponent_controls()),
            modification: Modification::pump(-2, 0),
            duration: EffectDuration::EndOfTurn,
        },
    ]
    .into();

    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert!(s.game().permanent_object(target).is_none());
    assert_eq!(s.game().characteristics(source).pt(), (1, 3));

    let clone = cast_clone_as(&mut s, source);
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Battlefield));
    let copy = permanent_of(&s, clone).unwrap();
    assert_eq!(s.game().characteristics(copy).pt(), (3, 3));
    assert_eq!(s.game().characteristics(source).pt(), (1, 3));
}

#[test]
fn cr_707_2_clone_takes_only_the_face_down_characteristics() {
    use crate::support::{game::pin_top, inspect::card_of};
    use managym::state::{card::Keyword, game_object::PlayerId};

    let mut s = response_priority_setup(&["Clone", "Shivan Dragon"]);
    let card = pin_top(&mut s, &["Shivan Dragon"])[0];
    assert!(s.game().state[card].keywords.has(Keyword::Flying));
    let face_down = s.game_mut().manifest(card, PlayerId(0));
    let source = s.game().lookup_current_permanent(face_down).unwrap();
    assert!(s.game().state[face_down].is_face_down());
    assert_eq!(s.game().characteristics(source).pt(), (2, 2));

    let clone = cast_clone_as(&mut s, source);
    let copy = permanent_of(&s, clone).unwrap();
    let view = s.game().characteristics(copy);
    assert!(view.name.is_empty());
    assert_eq!(view.pt(), (2, 2));
    assert!(!view.keywords.has(Keyword::Flying));
    assert!(!s.game().state[card_of(&s, copy)].is_face_down());
}

#[test]
fn cr_707_12_cast_enchantment_copy_keeps_its_linked_play_permission() {
    use crate::support::{
        game::{move_from_library, pin_library_top},
        inspect::{can_cast, card_of, offered_cards},
        play::{resolve_top, select_card},
    };
    use managym::state::{
        ability::{Ability, CastFrom, CastWindow, LinkedExile, PlayerSelector},
        card::{CardType, StaticAbility},
        game_object::ObjectKind,
        mana::ManaSpending,
        permission::{PlayLimit, PlayScope, PlayTerms, StaticPlay},
    };
    use std::sync::Arc;

    let mut s = response_priority_setup(&["Fumigate", "Omniscience", "Gray Ogre", "Hill Giant"]);
    let mine = pin_library_top(&mut s, 0, &["Gray Ogre"])[0];
    let theirs = pin_library_top(&mut s, 1, &["Hill Giant"])[0];
    let enchantment = move_from_library(&mut s, 0, "Omniscience", ZoneType::Exile);
    let printed = &mut s.game_mut().state[enchantment];
    printed.abilities = vec![Ability::enters(vec![Effect::ForPlayer {
        player: PlayerSelector::EachPlayer,
        effects: vec![Effect::exile_linked(
            ObjectSelector::LibraryTop(Box::new(1.into())),
            LinkedExile::WithSource,
        )],
    }])];
    printed.statics = vec![StaticAbility::PlayPermission(Arc::new(StaticPlay {
        who: Actor::AnyPlayer,
        limit: PlayLimit::OnceEachTurn,
        ..StaticPlay::new(
            PlayScope::ExiledWithSource {
                owner: Actor::AnyPlayer,
                this_turn: false,
            },
            PlayTerms {
                own_turn_only: true,
                play_lands: true,
                spending: Some(ManaSpending::AnyColor),
                ..Default::default()
            },
        )
    }))];

    let spell = move_to_hand(&mut s, "Fumigate");
    s.game_mut().state[spell].spell_effects = vec![Effect::MayCast(Box::new(
        CastWindow::new(CastFrom::CopiesOf(ObjectSelector::each(ObjectClause {
            whose: Whose::owned_by(Actor::You),
            ..ObjectClause::new(
                ZoneSet::single(ZoneType::Exile),
                CardPredicate::card_type(CardType::Enchantment),
            )
        })))
        .free(),
    ))]
    .into();

    cast_card(&mut s, spell);
    resolve_top(&mut s);
    let [copy]: [_; 1] = offered_cards(&s).try_into().unwrap();
    select_card(&mut s, copy);
    settle(&mut s);

    assert_eq!(zone_of(&s, enchantment), Some(ZoneType::Exile));
    let [token]: [_; 1] = s
        .battlefield_permanents_named(0, "Omniscience")
        .try_into()
        .unwrap();
    assert_eq!(s.game().state[card_of(&s, token)].kind(), ObjectKind::Token);
    for card in [mine, theirs] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert!(can_cast(&s, card));
    }
}

fn resolve_cube_copy(
    s: &mut crate::support::game::Scenario,
    source: &str,
    donor: managym::state::game_object::PermanentId,
) -> managym::state::game_object::ObjectId {
    use crate::support::play::{cast, choose_mode, resolve_top, spend_colorless};

    let spell = cast(s, source);
    let token_spell = source == "Croaking Counterpart";
    if source == "Altered Ego" {
        choose_mode(s, 0);
    }
    if token_spell {
        assert!(
            s.choose_target(Target::Permanent(donor)),
            "{source}: {:?}",
            s.action_space()
        );
    }
    spend_colorless(s);
    resolve_top(s);
    if !token_spell {
        assert!(
            s.choose_target(Target::Permanent(donor)),
            "{source}: {:?}",
            s.action_space()
        );
    }
    spell
}

/// Copy-as-entry and token-copy spells run the donor's entry text anew (CR 707.5–6).
#[test]
fn cr_707_5_cube_copies_replay_trigger_choice_and_counter_replacements() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters, permanent},
        play::choose_entry_value,
    };
    use managym::{
        flow::decision::Decision,
        state::{
            mana::Color,
            permanent::{CounterKind, ValueChoice},
        },
    };

    for source in [
        "Altered Ego",
        "Croaking Counterpart",
        "Glasspool Mimic",
        "Quicksilver Gargantuan",
    ] {
        for donor in ["Wall of Omens", "Quirion Elves", "Mossborn Hydra"] {
            let mut s = five_color_setup(&[source, donor]);
            let target = s.force_permanent_on_battlefield(0, donor);
            if donor == "Mossborn Hydra" {
                set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 3);
            }
            let spell = resolve_cube_copy(&mut s, source, target);
            let token_spell = source == "Croaking Counterpart";
            if matches!(
                s.game()
                    .state
                    .suspended_decision
                    .as_ref()
                    .map(|d| &d.decision),
                Some(Decision::OrderReplacement { .. })
            ) {
                s.step_action(0);
            }
            if donor == "Quirion Elves" {
                choose_entry_value(&mut s, "Red");
            }
            let hand = s.zone_size(0, ZoneType::Hand);
            settle(&mut s);
            let copy = if token_spell {
                s.battlefield_permanents_named(0, donor)
                    .into_iter()
                    .find(|&id| id != target)
                    .unwrap()
            } else {
                permanent_of(&s, spell).unwrap()
            };
            assert_eq!(s.game().characteristics(copy).name, donor, "{source}");
            match donor {
                "Wall of Omens" => s.assert_zone_size(0, ZoneType::Hand, hand + 1),
                "Quirion Elves" => {
                    assert!(permanent(&s, target).chosen.is_none());
                    assert_eq!(
                        permanent(&s, copy).chosen.as_deref(),
                        Some(&ValueChoice::Color(Color::Red)),
                        "{source}",
                    );
                }
                "Mossborn Hydra" => {
                    assert_eq!(counters(&s, target), 3);
                    assert_eq!(counters(&s, copy), 1, "{source}");
                }
                _ => unreachable!(),
            }
        }
    }
}

/// A token and a printed card can both be a copy donor. CR 707.2–3 takes its
/// underlying values, not its current appearance. CR 111.1 still distinguishes
/// a card entering as a copy from a copy created as a token.
#[test]
fn cr_707_2_cube_copies_read_copiable_values_not_battlefield_state() {
    use crate::support::{
        game::{five_color_setup, set_counters, until_end_of_turn},
        inspect::{card_of, counters, permanent, tapped},
    };
    use managym::state::{
        card::Keyword,
        effect::Modification,
        game_object::{ObjectKind, PlayerId},
        mana::Color,
        permanent::CounterKind,
    };

    for source in [
        "Altered Ego",
        "Croaking Counterpart",
        "Glasspool Mimic",
        "Quicksilver Gargantuan",
    ] {
        for token_donor in [false, true] {
            let mut s = five_color_setup(&[source, "Clone", "Hill Giant", "Pacifism"]);
            let target = if token_donor {
                s.game_mut()
                    .create_token("token.saproling", PlayerId(0))
                    .unwrap()
            } else {
                let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
                let clone = cast_clone_as(&mut s, giant);
                permanent_of(&s, clone).unwrap()
            };
            let old = s.game().characteristics(target);
            s.game_mut().state.permanents[target]
                .as_mut()
                .unwrap()
                .tapped = true;
            set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 2);
            until_end_of_turn(
                &mut s,
                target,
                Modification::SetColors([Color::Blue].into()),
            );
            until_end_of_turn(&mut s, target, Modification::pump(3, 3));
            let object = card_of(&s, target);
            let aura = s.force_permanent_on_battlefield(0, "Pacifism");
            s.game_mut().state.permanents[aura]
                .as_mut()
                .unwrap()
                .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
                object,
            ));
            assert!(tapped(&s, target));

            let spell = resolve_cube_copy(&mut s, source, target);
            let token_spell = source == "Croaking Counterpart";
            settle(&mut s);

            let copy = if token_spell {
                s.battlefield_permanents_named(0, &old.name)
                    .into_iter()
                    .find(|&id| id != target && s.game().characteristics(id).has_subtype("Frog"))
                    .unwrap()
            } else {
                permanent_of(&s, spell).unwrap()
            };
            let values = s.game().characteristics(copy);
            assert_eq!(values.name, old.name);
            assert_eq!(values.types, old.types);
            let expected = match source {
                "Croaking Counterpart" => {
                    assert_eq!(values.colors, [Color::Green].into());
                    assert_eq!(values.subtypes.as_slice(), ["Frog"]);
                    (1, 1)
                }
                "Quicksilver Gargantuan" => (7, 7),
                "Glasspool Mimic" => {
                    assert!(values.has_subtype("Shapeshifter"));
                    assert!(values.has_subtype("Rogue"));
                    old.pt()
                }
                _ => old.pt(),
            };
            if !token_spell {
                assert_eq!(values.colors, old.colors);
            }
            assert_eq!(values.pt(), expected, "{source}");
            assert_eq!(
                values.keywords.has(Keyword::Trample),
                old.keywords.has(Keyword::Trample)
            );
            assert!(!tapped(&s, copy));
            assert_eq!(counters(&s, copy), 0);
            assert_eq!(
                permanent(&s, aura).attached_to,
                Some(managym::state::game_object::AttachmentTarget::Permanent(
                    object
                ))
            );
            assert_eq!(
                s.game().state[card_of(&s, copy)].kind(),
                if token_spell {
                    ObjectKind::Token
                } else {
                    ObjectKind::Card
                }
            );
        }
    }
}

#[test]
fn cr_614_12_copy_entrants_cannot_choose_a_creature_arriving_together() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::{cast, resolve_top, spend_colorless},
    };

    for source in ["Altered Ego", "Glasspool Mimic", "Quicksilver Gargantuan"] {
        let mut s = five_color_setup(&[source, "Rise of the Dark Realms", "Hill Giant"]);
        let copy = plant_in_graveyard(&mut s, 0, source);
        let giant = plant_in_graveyard(&mut s, 1, "Hill Giant");
        cast(&mut s, "Rise of the Dark Realms");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert!(s.game().state.suspended_decision.is_none(), "{source}");
        settle(&mut s);
        assert!(permanent_of(&s, giant).is_some(), "{source}");
        assert_eq!(
            s.battlefield_permanents_named(0, "Hill Giant").len(),
            1,
            "{source}"
        );
        if source == "Quicksilver Gargantuan" {
            let copy = permanent_of(&s, copy).unwrap();
            let view = s.game().characteristics(copy);
            assert_eq!(view.name, source);
            assert_eq!(view.pt(), (7, 7));
        } else {
            assert_eq!(zone_of(&s, copy), Some(ZoneType::Graveyard), "{source}");
        }
    }
}

#[test]
fn cr_707_copy_exceptions_respect_a_noncreature_donors_types() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, choose_mode, spend_colorless},
    };

    for source in ["Glasspool Mimic", "Quicksilver Gargantuan"] {
        let mut s = five_color_setup(&[source, "Chimeric Staff"]);
        let staff = s.force_permanent_on_battlefield(0, "Chimeric Staff");
        let animate = |s: &mut crate::support::game::Scenario, id, x| {
            activate(s, id, 0);
            choose_mode(s, x);
            spend_colorless(s);
            settle(s);
        };
        animate(&mut s, staff, 5);
        assert_eq!(s.game().characteristics(staff).pt(), (5, 5));
        let copy = resolve_cube_copy(&mut s, source, staff);
        settle(&mut s);
        let copy = permanent_of(&s, copy).unwrap();
        let view = s.game().characteristics(copy);
        assert!(view.types.is_artifact());
        assert!(!view.types.is_creature());
        assert!(view.subtypes.is_empty());
        animate(&mut s, copy, 3);
        let view = s.game().characteristics(copy);
        assert_eq!(view.pt(), (3, 3));
        assert_eq!(view.subtypes.as_slice(), ["Construct"]);
    }
}

#[test]
fn cr_107_3_quicksilver_gargantuan_does_not_copy_the_donors_x() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::counters,
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_setup(&["Quicksilver Gargantuan", "Wildwood Scourge"]);
    let hydra = s.force_permanent_on_battlefield(0, "Wildwood Scourge");
    set_counters(&mut s, hydra, CounterKind::PlusOnePlusOne, 4);
    let copy = resolve_cube_copy(&mut s, "Quicksilver Gargantuan", hydra);
    settle(&mut s);
    let copy = permanent_of(&s, copy).unwrap();
    assert_eq!(s.game().characteristics(copy).name, "Wildwood Scourge");
    assert_eq!(s.game().characteristics(copy).pt(), (7, 7));
    assert_eq!(counters(&s, copy), 0);
}
