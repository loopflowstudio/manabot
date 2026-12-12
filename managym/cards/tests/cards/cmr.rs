//! Tests for cards filed in `src/cmr.rs`, in card order.

use crate::support::inspect::permanent_of;
use crate::support::{
    game::{five_color_setup, move_to_hand, pin_top, Scenario},
    inspect::{assert_choice_contract, now, zone_of},
    play::{cast_card, choose, settle, spend_colorless},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        card::{InsetSpell, PrintedCharacteristics, SpellProfile, StaticAbility},
        game_object::{ObjectId, PlayerId, Target},
        mana::ManaCost,
        zone::ZoneType,
    },
};

use std::sync::Arc;

const DECK: [&str; 5] = [
    "Volcanic Torrent",
    "Hill Giant",
    "Gray Ogre",
    "Rending Volley",
    "Drannith Magistrate",
];

/// Cast Volcanic Torrent from hand over `top` (first on top) and resolve
/// cascade's trigger up to its first decision.
fn cascade_over(s: &mut Scenario, top: &[&str]) -> Vec<ObjectId> {
    let torrent = move_to_hand(s, "Volcanic Torrent");
    let pinned = pin_top(s, top);
    cast_card(s, torrent);
    spend_colorless(s);
    while s.action_space().kind == ActionSpaceKind::Priority
        && s.game().state.stack_objects.len() > 1
    {
        s.pass_priority();
    }
    current(s, &pinned)
}

/// The objects those cards are now, in the order given.
fn current(s: &Scenario, objects: &[ObjectId]) -> Vec<ObjectId> {
    objects.iter().map(|object| now(s, *object)).collect()
}

fn bottom(s: &Scenario, count: usize) -> Vec<ObjectId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .iter()
        .take(count)
        .copied()
        .collect()
}

fn sorted(mut objects: Vec<ObjectId>) -> Vec<ObjectId> {
    objects.sort();
    objects
}

/// Cascade passes a land and a nonland of equal mana value, offers the first
/// cheaper card, casts it free and bottoms the rest; the Torrent then counts
/// both spells cast this turn.
#[test]
fn volcanic_torrent_cascades_past_costly_cards_and_counts_spells_cast() {
    let mut s = five_color_setup(&DECK);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let pinned = cascade_over(&mut s, &["Forest", "Volcanic Torrent", "Hill Giant"]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_choice_contract(&s);
    for object in &pinned {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Exile));
        assert!(!s.game().state[*object].is_face_down());
    }
    let hit = pinned[2];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == hit),
    );
    assert_eq!(zone_of(&s, hit), Some(ZoneType::Stack));
    assert_eq!(sorted(bottom(&s, 2)), sorted(current(&s, &pinned[..2])));
    settle(&mut s);
    assert_eq!(zone_of(&s, hit), Some(ZoneType::Battlefield));
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "2 damage kills a 2/2"
    );
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
}

#[test]
fn volcanic_torrent_offers_regent_and_its_free_omen() {
    use crate::support::inspect::top_spell;

    let mut s = five_color_setup(&["Volcanic Torrent", "Scavenger Regent"]);
    let hit = cascade_over(&mut s, &["Scavenger Regent"])[0];
    let offers = &s.action_space().actions;
    assert_eq!(offers.len(), 3);
    assert!(offers
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == hit)));
    assert!(offers.iter().any(|a| matches!(a, Action::Decline { .. })));
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == hit),
    );
    let spell = top_spell(&s);
    assert_eq!(spell.profile, SpellProfile::Omen);
    assert_eq!(spell.x, 0);
    assert!(spell.spent.is_empty());
}

/// Both controls change only the Regent's inset. The physical card must
/// still be the hit, with exactly one cast and the option to decline.
fn assert_only_regent_cascades(
    hand_profiles: &[SpellProfile],
    change: impl Fn(Arc<PrintedCharacteristics>) -> InsetSpell,
) {
    let mut s = five_color_setup(&["Volcanic Torrent", "Scavenger Regent"]);
    let regents: Vec<_> = s
        .game()
        .state
        .latest_objects()
        .filter(|(_, object)| object.name == "Scavenger Regent")
        .map(|(id, _)| id)
        .collect();
    for id in regents {
        let inset = &mut s.game_mut().state[id].inset;
        let Some(InsetSpell::Omen(program)) = inset.take() else {
            unreachable!()
        };
        *inset = Some(change(program));
    }
    let hand = move_to_hand(&mut s, "Scavenger Regent");
    let profiles: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::CastSpell {
                object, profile, ..
            } if *object == hand => Some(*profile),
            _ => None,
        })
        .collect();
    assert_eq!(profiles, hand_profiles);
    let hit = cascade_over(&mut s, &["Scavenger Regent"])[0];
    let offers = &s.action_space().actions;
    assert_eq!(offers.len(), 2);
    assert!(offers
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == hit)));
    assert!(offers.iter().any(|a| matches!(a, Action::Decline { .. })));
}

#[test]
fn volcanic_torrent_excludes_an_equal_value_omen_on_a_cheaper_hit() {
    assert_only_regent_cascades(&[SpellProfile::Front, SpellProfile::Omen], |mut omen| {
        Arc::make_mut(&mut omen).mana_cost = Some(ManaCost::parse("{3}{B}{B}"));
        InsetSpell::Omen(omen)
    });
}

#[test]
fn volcanic_torrent_cannot_cast_a_prepared_inset_from_the_physical_hit() {
    assert_only_regent_cascades(&[SpellProfile::Front], InsetSpell::Prepared);
}

/// Declining the cast bottoms the hit with every other exiled card.
#[test]
fn volcanic_torrent_cascade_may_be_declined() {
    let mut s = five_color_setup(&DECK);
    let pinned = cascade_over(&mut s, &["Mountain", "Gray Ogre"]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(sorted(bottom(&s, 2)), sorted(current(&s, &pinned)));
    assert_eq!(s.game().state.zones.size(ZoneType::Exile, PlayerId(0)), 0);
}

/// A hit with no legal target can't be cast, and cascade stops there anyway;
/// a library with no cheaper nonland is exiled whole and returned.
#[test]
fn volcanic_torrent_cascade_without_a_castable_hit_bottoms_everything() {
    let mut s = five_color_setup(&DECK);
    let pinned = cascade_over(&mut s, &["Rending Volley", "Gray Ogre"]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(bottom(&s, 1), current(&s, &pinned[..1]));
    assert_eq!(zone_of(&s, pinned[1]), Some(ZoneType::Library));
    settle(&mut s);

    let mut s = five_color_setup(&DECK);
    let torrent = move_to_hand(&mut s, "Volcanic Torrent");
    let kept = pin_top(&mut s, &["Island", "Volcanic Torrent"]);
    let removed = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(0))
        .iter()
        .copied()
        .filter(|object| !kept.contains(object))
        .collect::<Vec<_>>();
    for object in removed {
        s.game_mut().state.zones.remove_object(object);
    }
    cast_card(&mut s, torrent);
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(sorted(bottom(&s, 2)), sorted(current(&s, &kept)));
}

/// Cascade's free cast is a cast from exile, which Drannith Magistrate
/// forbids; the hit goes to the bottom.
#[test]
fn volcanic_torrent_cascade_respects_hand_only_casting() {
    let mut s = five_color_setup(&DECK);
    s.force_permanent_on_battlefield(1, "Drannith Magistrate");
    let pinned = cascade_over(&mut s, &["Hill Giant"]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(bottom(&s, 1), current(&s, &pinned));
}

/// Sakashima offers only creatures its controller controls, enters as a
/// copy that keeps the legend-rule exemption (CR 707.9b), so both legendary
/// Rhys stay without a legend-rule choice.
#[test]
fn sakashima_copies_a_legend_you_control_and_both_stay() {
    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "Rhys the Redeemed",
        "Gray Ogre",
    ]);
    let rhys = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    cast_card(&mut s, sakashima);
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseTarget { target, .. } => Some(*target),
            _ => None,
        })
        .collect();
    assert_eq!(offered, vec![Target::Permanent(rhys)]);
    assert!(s.choose_target(Target::Permanent(rhys)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Rhys the Redeemed").len(),
        2
    );
    let copy = permanent_of(&s, sakashima).expect("entered");
    assert!(s
        .game()
        .characteristics(copy)
        .exempt_sbas
        .contains(managym::state::card::StateBasedAction::LegendRule));
    assert!(s
        .game()
        .characteristics(copy)
        .static_abilities
        .contains(&StaticAbility::continuous(
            managym::state::card::StaticScope::you_control(
                managym::state::predicate::CardPredicate::default(),
            ),
            None,
            vec![
                managym::state::effect::Modification::StateBasedActionDoesntApply(
                    managym::state::card::StateBasedAction::LegendRule,
                )
            ],
        )));
}

#[test]
fn countering_the_cascade_hit_keeps_the_bottom_order_and_rng() {
    use crate::support::game::move_from_library;
    let mut s = five_color_setup(&["Volcanic Torrent", "Hill Giant", "Counterspell"]);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let pinned = cascade_over(&mut s, &["Forest", "Volcanic Torrent", "Hill Giant"]);
    let hit = pinned[2];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == hit),
    );
    let order = bottom(&s, 2);
    let rng = s.game().state.rng.get_word_pos();
    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
    );
    let target = now(&s, hit);
    assert!(s.choose_target(Target::StackSpell(target)));
    while !s.game().state.stack_objects.is_empty() {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        s.pass_priority();
    }
    assert_eq!(zone_of(&s, hit), Some(ZoneType::Graveyard));
    assert_eq!(bottom(&s, 2), order);
    assert_eq!(s.game().state.rng.get_word_pos(), rng);
}

#[test]
fn cascade_uses_last_known_mana_value_when_its_spell_is_countered() {
    use crate::support::game::move_from_library;
    let mut s = five_color_setup(&["Volcanic Torrent", "Hill Giant", "Counterspell"]);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let torrent = move_to_hand(&mut s, "Volcanic Torrent");
    let pinned = pin_top(&mut s, &["Forest", "Volcanic Torrent", "Hill Giant"]);
    cast_card(&mut s, torrent);
    spend_colorless(&mut s);
    let torrent_on_stack = now(&s, torrent);
    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
    );
    assert!(s.choose_target(Target::StackSpell(torrent_on_stack)));
    // Resolve Counterspell so Volcanic Torrent leaves the stack before cascade resolves.
    while s.action_space().kind == ActionSpaceKind::Priority
        && !s.game().state.stack_objects.is_empty()
    {
        s.pass_priority();
    }
    assert_eq!(zone_of(&s, torrent), Some(ZoneType::Graveyard));
    let hit = now(&s, pinned[2]);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == hit),
    );
    settle(&mut s);
    assert!(permanent_of(&s, hit).is_some());
}

#[test]
fn sakashima_copies_a_clone_of_a_token_and_passes_on_the_exception() {
    use crate::support::{
        game::set_counters,
        inspect::{card_of, counters_of, tapped},
        play::{cast_clone_as, resolve_top},
    };
    use managym::state::{card::StateBasedAction, permanent::CounterKind};

    let mut s = five_color_setup(&["Sakashima of a Thousand Faces", "Clone"]);
    let token = s
        .game_mut()
        .create_token("token.soldier", PlayerId(0))
        .unwrap();
    let clone = cast_clone_as(&mut s, token);
    let clone = permanent_of(&s, clone).unwrap();
    set_counters(&mut s, clone, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[clone]
        .as_mut()
        .unwrap()
        .tapped = true;

    let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    cast_card(&mut s, sakashima);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(clone)));
    settle(&mut s);
    let sakashima = permanent_of(&s, sakashima).unwrap();
    let next = cast_clone_as(&mut s, sakashima);
    for copy in [sakashima, permanent_of(&s, next).unwrap()] {
        assert!(s.game().state[card_of(&s, copy)].is_card());
        let face = s.game().characteristics(copy);
        assert_eq!(face.name, "Soldier Token");
        assert_eq!(face.pt(), (2, 2));
        assert_eq!(counters_of(&s, copy, CounterKind::PlusOnePlusOne), 0);
        assert!(!tapped(&s, copy));
        assert!(face.exempt_sbas.contains(StateBasedAction::LegendRule));
    }
}

#[test]
fn sakashima_and_clone_cannot_copy_a_simultaneous_entrant() {
    use crate::support::{game::plant_in_graveyard, play::resolve_top};
    let mut s = five_color_setup(&[
        "Rise of the Dark Realms",
        "Sakashima of a Thousand Faces",
        "Clone",
        "Gray Ogre",
    ]);
    let sakashima = plant_in_graveyard(&mut s, 0, "Sakashima of a Thousand Faces");
    let clone = plant_in_graveyard(&mut s, 0, "Clone");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let rise = move_to_hand(&mut s, "Rise of the Dark Realms");
    cast_card(&mut s, rise);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(permanent_of(&s, sakashima).is_some());
    assert!(permanent_of(&s, ogre).is_some());
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Graveyard));
}

#[test]
fn sakashima_inherits_entry_triggers_and_replacements() {
    use crate::support::{inspect::tapped, play::resolve_top};
    for (name, draws, enters_tapped) in [
        ("Wall of Omens", true, false),
        ("Wolf Cove Villager", false, true),
    ] {
        let mut s = five_color_setup(&["Sakashima of a Thousand Faces", name]);
        let target = s.force_permanent_on_battlefield(0, name);
        let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
        cast_card(&mut s, sakashima);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        let hand = s.zone_size(0, ZoneType::Hand);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + usize::from(draws));
        assert_eq!(
            tapped(&s, permanent_of(&s, sakashima).unwrap()),
            enters_tapped
        );
    }
}

#[test]
fn sakashima_copies_printed_cost_and_types_not_animation_or_the_original_x() {
    use crate::support::{
        game::{animate, set_counters},
        inspect::card_of,
        play::{choose_mode, resolve_top},
    };
    use managym::state::{card::CardType, permanent::CounterKind};

    let mut s = five_color_setup(&[
        "Sakashima of a Thousand Faces",
        "Wildwood Scourge",
        "Sol Ring",
    ]);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    animate(&mut s, ring);
    set_counters(&mut s, ring, CounterKind::PlusOnePlusOne, 1);

    let scourge = move_to_hand(&mut s, "Wildwood Scourge");
    cast_card(&mut s, scourge);
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    settle(&mut s);
    let scourge = permanent_of(&s, scourge).unwrap();
    assert_eq!(s.game().characteristics(scourge).pt(), (2, 2));

    for target in [ring, scourge] {
        let mut line = s.clone();
        let copy = move_to_hand(&mut line, "Sakashima of a Thousand Faces");
        cast_card(&mut line, copy);
        spend_colorless(&mut line);
        resolve_top(&mut line);
        assert!(line.choose_target(Target::Permanent(target)));
        settle(&mut line);
        if target == ring {
            let copy = permanent_of(&line, copy).unwrap();
            let face = line.game().characteristics(copy);
            assert!(face.types.types.contains(&CardType::Artifact));
            assert!(!face.types.is_creature());
            assert_eq!(face.name, "Sol Ring");
            assert_eq!(
                line.game().state[card_of(&line, copy)].mana_value_with_x(0),
                1
            );
        } else {
            assert_eq!(
                zone_of(&line, copy),
                Some(ZoneType::Graveyard),
                "copied X is zero, not the 2 originally paid"
            );
        }
    }
}

#[test]
fn volcanic_torrent_counts_a_cast_prepared_copy_but_not_a_stack_copy() {
    use crate::support::{
        inspect::{permanent, top_spell},
        play::{cast, enter_and_settle},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&[
        "Volcanic Torrent",
        "Hill Giant",
        "Fork",
        "Scathing Shadelock",
        "Pacifism",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let shadelock = enter_and_settle(&mut s, "Scathing Shadelock");
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    settle(&mut s);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let prepared = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .find(|&id| s.game().state[id].name == "Venomous Words")
        .unwrap();
    s.set_player_mana_pool(0, "10BBBRRRR");
    cast_card(&mut s, prepared);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(permanent_of(&s, shadelock).unwrap())));
    }
    let stacked = top_spell(&s).object;
    cast(&mut s, "Fork");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::StackSpell(stacked)));
    }
    settle(&mut s);

    assert_eq!(
        s.game()
            .characteristics(permanent_of(&s, shadelock).unwrap())
            .power,
        8
    );
    cascade_over(&mut s, &["Pacifism"]);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    // Add toughness after cascade offers a choice so the marked damage is visible.
    crate::support::game::until_end_of_turn(
        &mut s,
        giant,
        managym::state::effect::Modification::pump(0, 8),
    );
    settle(&mut s);
    assert_eq!(
        permanent(&s, giant).damage,
        3,
        "inset, Fork, and Torrent only"
    );
}

#[test]
fn akromas_will_first_mode_grants_flying_vigilance_and_double_strike() {
    use crate::support::{
        inspect::keywords,
        play::{cast_owned, choose_mode, settle, spend_colorless},
    };
    use managym::state::card::Keyword;
    let mut s = crate::support::game::five_color_setup(&["Akroma's Will", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_owned(&mut s, "Akroma's Will");
    choose_mode(&mut s, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    for keyword in [Keyword::Flying, Keyword::Vigilance, Keyword::DoubleStrike] {
        assert!(keywords(&s, ogre).has(keyword));
    }
}

#[test]
fn jeskas_will_exile_mode_exiles_the_top_three_cards() {
    use crate::support::play::{cast_owned, choose_mode, settle, spend_colorless};
    use managym::state::zone::ZoneType;
    let mut s = crate::support::game::five_color_setup(&["Jeska's Will"]);
    cast_owned(&mut s, "Jeska's Will");
    let library = s.zone_size(0, ZoneType::Library);
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 3);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 3);
}
