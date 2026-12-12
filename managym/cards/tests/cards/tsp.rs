//! Time Spiral card behavior.
use crate::support::game::move_card;
use crate::support::game::{clear_summoning_sickness, force_lands};
use crate::support::game::{
    five_color_setup, force_new_card_in_hand, player_effect, set_counters, Scenario,
};
use crate::support::inspect::{
    card_of, counters_of, mode_labels, now, permanent, permanent_named, zone_of,
};
use crate::support::play::castable;
use crate::support::play::{cast_card, choose, settle, tap_for_mana};
use managym::agent::action::Action;
use managym::flow::turn::StepKind;
use managym::state::{
    ability::{Actor, TurnStep},
    card::SpellProfile,
    card::{ReplacementEffect, Skipped},
    effect::{EffectDuration, Modification},
    game_object::{PlayerId, Target},
    mana::Mana,
    permanent::CounterKind,
    permission::LeaveStack,
    zone::ZoneType,
};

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
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Graveyard));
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

mod swarmyard {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, set_counters, until_end_of_turn, Scenario,
        },
        inspect::{counters_of, mode_labels, now, observed, permanent, permanent_of, tapped},
        play::{
            activate, attack_with, bolt, cast, choose, flicker_permanent, offers_ability,
            pass_until, resolve_top, settle, spend_colorless,
        },
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::turn::StepKind;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        game_object::{PermanentId, Target},
        permanent::CounterKind,
    };

    /// Giant Spider for the player, a Swarmyard to protect it with.
    fn board(extra: &[&str]) -> (Scenario, PermanentId, PermanentId) {
        let mut names = vec!["Swarmyard", "Giant Spider", "Lightning Bolt"];
        names.extend(extra);
        let mut s = five_color_setup(&names);
        let yard = s.force_permanent_on_battlefield(0, "Swarmyard");
        let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
        (s, yard, spider)
    }

    fn regenerate(s: &mut Scenario, yard: PermanentId, target: PermanentId) {
        activate(s, yard, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        resolve_top(s);
    }

    fn day_of_judgment(s: &mut Scenario) {
        s.set_player_mana_pool(0, "WWWW");
        cast(s, "Day of Judgment");
    }

    fn alive(s: &Scenario, id: PermanentId) -> bool {
        s.game().state.permanents[id].is_some()
    }

    /// CR 701.19a: lethal damage is a destruction the shield replaces. The
    /// permanent is tapped and healed, the shield is spent, and the next
    /// lethal damage destroys it.
    #[test]
    fn a_shield_saves_once_from_lethal_damage() {
        let (mut s, yard, spider) = board(&[]);
        regenerate(&mut s, yard, spider);
        assert!(observed_text(&s, spider).contains("Regenerate"));
        // 3 damage on a 2/4 is not lethal; the second Bolt makes it so.
        bolt(&mut s, spider);
        bolt(&mut s, spider);
        settle(&mut s);
        assert!(alive(&s, spider));
        assert!(tapped(&s, spider));
        assert_eq!(permanent(&s, spider).damage, 0);
        assert!(!observed_text(&s, spider).contains("Regenerate"));
        bolt(&mut s, spider);
        bolt(&mut s, spider);
        settle(&mut s);
        assert!(!alive(&s, spider));
    }

    fn observed_text(s: &Scenario, id: PermanentId) -> String {
        format!("{:?}", observed(s, id))
    }

    /// CR 701.19a, 616.1f: two shields replace two destructions, one each.
    #[test]
    fn two_shields_survive_two_mass_destroys() {
        let (mut s, yard, spider) = board(&["Day of Judgment"]);
        let other = s.force_permanent_on_battlefield(0, "Swarmyard");
        regenerate(&mut s, yard, spider);
        regenerate(&mut s, other, spider);
        for _ in 0..2 {
            day_of_judgment(&mut s);
            settle(&mut s);
            assert!(alive(&s, spider));
        }
        day_of_judgment(&mut s);
        settle(&mut s);
        assert!(!alive(&s, spider));
    }

    /// CR 514.2, 400.7: the shield ends at cleanup and does not follow the
    /// card to a new object.
    #[test]
    fn a_shield_ends_with_the_turn_and_with_the_object() {
        let (mut s, yard, spider) = board(&["Day of Judgment", "Unsummon"]);
        regenerate(&mut s, yard, spider);
        let card = permanent(&s, spider).object;
        flicker_permanent(&mut s, spider);
        settle(&mut s);
        let returned = permanent_of(&s, now(&s, card)).unwrap();
        day_of_judgment(&mut s);
        settle(&mut s);
        assert!(!alive(&s, returned));

        let (mut s, yard, spider) = board(&["Day of Judgment"]);
        regenerate(&mut s, yard, spider);
        // Through cleanup into the opponent's turn.
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Main);
        day_of_judgment(&mut s);
        settle(&mut s);
        assert!(!alive(&s, spider));
    }

    /// CR 701.19a, 704.5h: deathtouch damage destroys, so a shield answers it.
    #[test]
    fn a_shield_answers_deathtouch() {
        let (mut s, yard, spider) = board(&["Typhoid Rats"]);
        let rats = s.force_permanent_on_battlefield(1, "Typhoid Rats");
        clear_summoning_sickness(&mut s, spider);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, spider);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        regenerate(&mut s, yard, spider);
        s.advance_to_step(StepKind::PostcombatMain);
        assert!(alive(&s, spider) && tapped(&s, spider));
        assert!(!alive(&s, rats));
    }

    /// CR 506.4: a regenerated attacker is out of combat and deals no damage.
    #[test]
    fn a_regenerated_attacker_leaves_combat() {
        let (mut s, yard, spider) = board(&[]);
        clear_summoning_sickness(&mut s, spider);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, spider);
        regenerate(&mut s, yard, spider);
        bolt(&mut s, spider);
        bolt(&mut s, spider);
        s.advance_to_step(StepKind::PostcombatMain);
        assert!(alive(&s, spider) && tapped(&s, spider));
        assert_eq!(s.life(1), 20);
    }

    /// CR 616.1: a shield counter and a regeneration shield both apply to an
    /// effect's destruction, so the controller chooses and keeps the other.
    #[test]
    fn a_shield_counter_and_regeneration_are_a_choice() {
        for (wanted, counters, regenerated) in [
            ("Remove a shield counter", 0, false),
            ("Regenerate", 1, true),
        ] {
            let (mut s, yard, spider) = board(&["Day of Judgment"]);
            regenerate(&mut s, yard, spider);
            set_counters(&mut s, spider, CounterKind::Shield, 1);
            day_of_judgment(&mut s);
            spend_colorless(&mut s);
            resolve_top(&mut s);
            let labels = mode_labels(&s);
            let mode = labels
                .iter()
                .position(|label| label.contains(wanted))
                .unwrap_or_else(|| panic!("{wanted} not offered in {labels:?}"));
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
            );
            settle(&mut s);
            assert!(alive(&s, spider));
            assert_eq!(counters_of(&s, spider, CounterKind::Shield), counters);
            assert_eq!(tapped(&s, spider), regenerated);
        }
    }

    /// CR 701.19: only destruction. Zero toughness and exile ignore it, and
    /// CR 702.12b: an indestructible permanent leaves it unspent.
    #[test]
    fn a_shield_replaces_destruction_only() {
        let (mut s, yard, spider) = board(&["Day of Judgment"]);
        regenerate(&mut s, yard, spider);
        until_end_of_turn(
            &mut s,
            spider,
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
        );
        day_of_judgment(&mut s);
        settle(&mut s);
        assert!(!tapped(&s, spider));
        assert!(observed_text(&s, spider).contains("Regenerate"));
        until_end_of_turn(
            &mut s,
            spider,
            Modification::ModifyPt {
                power: 0,
                toughness: -4,
            },
        );
        s.pass_priority();
        assert!(!alive(&s, spider));
    }

    /// Swarmyard names four creature types.
    #[test]
    fn swarmyard_targets_only_its_creature_types() {
        let (mut s, yard, spider) = board(&["Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        assert!(offers_ability(&mut s, yard, 0));
        activate(&mut s, yard, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(!s.choose_target(Target::Permanent(ogre)));
            assert!(s.choose_target(Target::Permanent(spider)));
        }
        resolve_top(&mut s);
        assert!(observed_text(&s, spider).contains("Regenerate"));
        assert!(!observed_text(&s, ogre).contains("Regenerate"));
    }
}

/// CR 614.4: regeneration has to be set up before the destroy spell resolves.
/// In response it saves the creature; afterwards there is nothing to save.
#[test]
fn cr_614_4_regeneration_must_precede_the_destruction() {
    use crate::support::inspect::can_activate;
    use crate::support::play::{activate, cast, resolve_top};
    use managym::state::game_object::Target;

    for in_response in [true, false] {
        let mut s = five_color_setup(&["Swarmyard", "Giant Spider", "Day of Judgment"]);
        let yard = s.force_permanent_on_battlefield(0, "Swarmyard");
        let spider = s.force_permanent_on_battlefield(0, "Giant Spider");
        s.set_player_mana_pool(0, "WWWW");
        cast(&mut s, "Day of Judgment");
        crate::support::play::spend_colorless(&mut s);
        if in_response {
            activate(&mut s, yard, 0);
            assert!(s.choose_target(Target::Permanent(spider)));
            resolve_top(&mut s);
        }
        settle(&mut s);
        assert_eq!(s.game().state.permanents[spider].is_some(), in_response);
        if !in_response {
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!can_activate(&s, yard), "no Spider is left to target");
        }
    }
}

fn enchant_with_haze(s: &mut Scenario, player: usize) {
    let card = force_new_card_in_hand(s, 0, "Paradox Haze");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, card);
    assert!(s.choose_target(Target::Player(PlayerId(player))));
    settle(s);
}

/// The upkeep steps `player`'s next turn takes, and the Haze triggers put
/// on the stack during them.
fn haze_upkeeps(s: &mut Scenario, player: usize) -> (u32, usize) {
    s.advance_to_active_step(player, StepKind::Upkeep);
    // `peak` is the most the stack held during the upkeep under way.
    let (mut steps, mut triggers, mut peak) = (1, 0, 0);
    let mut pending = 0;
    loop {
        let turn = &s.game().state.turn;
        let upkeep = turn.current_step_kind() == StepKind::Upkeep;
        if !upkeep || turn.additional_upkeep_steps < pending {
            triggers += std::mem::take(&mut peak);
            if !upkeep {
                return (steps, triggers);
            }
            steps += 1;
        }
        pending = turn.additional_upkeep_steps;
        peak = peak.max(s.game().state.stack_objects.len());
        // Passes, or orders two Haze triggers.
        s.step_action(0);
    }
}

#[test]
fn paradox_haze_adds_an_upkeep_for_the_enchanted_player_alone() {
    for enchanted in [0, 1] {
        let mut s = five_color_setup(&["Paradox Haze"]);
        enchant_with_haze(&mut s, enchanted);
        assert_eq!(haze_upkeeps(&mut s, 1), (1 + enchanted as u32, enchanted));
        assert_eq!(
            haze_upkeeps(&mut s, 0),
            (2 - enchanted as u32, 1 - enchanted)
        );
    }
}

/// Oracle ruling (2006-09-25): two Hazes both trigger when the first upkeep
/// begins, and the player gets two additional upkeep steps.
#[test]
fn paradox_haze_twice_adds_two_upkeeps_and_never_a_third() {
    let mut s = five_color_setup(&["Paradox Haze"]);
    enchant_with_haze(&mut s, 1);
    enchant_with_haze(&mut s, 1);
    for _ in 0..2 {
        assert_eq!(haze_upkeeps(&mut s, 1), (3, 2));
        haze_upkeeps(&mut s, 0);
    }
}

/// Oracle ruling (2006-09-25): "at the beginning of your upkeep" abilities
/// trigger at the beginning of each additional upkeep as well. The draw
/// step still comes once.
#[test]
fn paradox_haze_upkeep_triggers_fire_in_every_upkeep() {
    let mut s = five_color_setup(&["Paradox Haze", "Phyrexian Arena"]);
    enchant_with_haze(&mut s, 0);
    s.force_permanent_on_battlefield(0, "Phyrexian Arena");
    s.advance_to_active_step(1, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::Main);
    // Two Arena triggers and one draw step.
    s.assert_life(0, 18);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3);
}

/// Oracle ruling (2006-09-25): Paradox Haze targets a player as it's cast
/// and enters attached to that player.
#[test]
fn paradox_haze_enters_attached_to_the_player_it_targeted() {
    let mut s = five_color_setup(&["Paradox Haze"]);
    let card = force_new_card_in_hand(&mut s, 0, "Paradox Haze");
    cast_card(&mut s, card);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Battlefield));
    let haze = permanent_named(&s, "Paradox Haze");
    assert_eq!(
        s.game().state.permanents[haze]
            .as_ref()
            .unwrap()
            .attached_player(),
        Some(PlayerId(1))
    );
}

const CAVERNS: &str = "Gemstone Caverns";

fn caverns_opening(starting: &str, other: &str) -> Scenario {
    let deck = |name: &str| [(name.to_string(), 40)].into_iter().collect();
    Scenario::opening(deck(starting), deck(other), 7)
}

/// Both players keep seven.
fn keep_both_hands(s: &mut Scenario) {
    for _ in 0..2 {
        choose(s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    }
}

fn first_offered_card(s: &mut Scenario) {
    choose(s, |a| matches!(a, Action::SelectCard { .. }));
}

fn caverns_in_play(s: &Scenario) -> usize {
    s.battlefield_permanents_named(1, CAVERNS).len()
}

#[test]
fn gemstone_caverns_begins_with_a_luck_counter_and_exiles_a_card() {
    let mut s = caverns_opening("Mountain", CAVERNS);
    keep_both_hands(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    first_offered_card(&mut s);
    let caverns = s.battlefield_permanents_named(1, CAVERNS)[0];
    assert_eq!(counters_of(&s, caverns, CounterKind::Luck), 1);

    // A fork taken mid-stage makes the same exile.
    let mut fork = s.clone();
    for s in [&mut s, &mut fork] {
        first_offered_card(s);
        assert_eq!(s.zone_size(1, ZoneType::Exile), 1);
        assert_eq!(s.zone_size(1, ZoneType::Hand), 5);
    }
    assert_eq!(
        s.game().state.deterministic_hash(),
        fork.game().state.deterministic_hash()
    );
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.opening().is_none());
}

#[test]
fn gemstone_caverns_declined_keeps_all_seven_cards() {
    let mut s = caverns_opening("Mountain", CAVERNS);
    keep_both_hands(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.game().state.opening().is_none());
    assert_eq!(caverns_in_play(&s), 0);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 7);
    assert_eq!(s.zone_size(1, ZoneType::Exile), 0);
}

#[test]
fn gemstone_caverns_offers_the_starting_player_nothing() {
    let mut s = caverns_opening(CAVERNS, "Mountain");
    keep_both_hands(&mut s);
    assert!(s.game().state.opening().is_none());
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7);
}

/// Oracle ruling (2021-03-19): the "opening hand" is the hand left after
/// every mulligan. Kept as the only card, Caverns has nothing to exile.
#[test]
fn gemstone_caverns_alone_after_mulligans_has_nothing_to_exile() {
    let mut s = caverns_opening("Mountain", CAVERNS);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    for bottomed in 1..=6 {
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
        for _ in 0..bottomed {
            first_offered_card(&mut s);
        }
    }
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    first_offered_card(&mut s);
    assert_eq!(caverns_in_play(&s), 1);
    assert!(s.game().state.opening().is_none());
    assert_eq!(s.zone_size(1, ZoneType::Exile), 0);
}

/// Oracle ruling (2021-03-19): a second Caverns begins on the battlefield
/// too; the legend rule waits for the first upkeep and neither can be
/// tapped before it.
#[test]
fn gemstone_caverns_twice_waits_for_priority_to_apply_the_legend_rule() {
    let mut s = caverns_opening("Mountain", CAVERNS);
    keep_both_hands(&mut s);
    for _ in 0..2 {
        first_offered_card(&mut s);
        first_offered_card(&mut s);
    }
    assert_eq!(caverns_in_play(&s), 2);
    assert_eq!(s.zone_size(1, ZoneType::Exile), 2);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(s.zone_size(1, ZoneType::Hand), 3);
    // The first state-based check, before anyone has priority (CR 704.5j).
    assert_eq!(s.game().state.turn.current_step_kind(), StepKind::Upkeep);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    first_offered_card(&mut s);
    assert_eq!(caverns_in_play(&s), 1);
}

#[test]
fn gemstone_caverns_adds_any_color_only_with_a_luck_counter() {
    let mut s = five_color_setup(&[CAVERNS]);
    let caverns = s.force_permanent_on_battlefield(0, CAVERNS);
    s.set_player_mana_pool(0, "0");
    s.allow_priority_floats();
    let mut plain = s.clone();
    tap_for_mana(&mut plain, caverns);
    assert_eq!(
        plain.game().state.players[0].mana_pool.mana(),
        &Mana::parse("C")
    );

    set_counters(&mut s, caverns, CounterKind::Luck, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(&mut s, |a| {
        matches!(a, Action::ActivateAbility { permanent, .. } | Action::TapForMana { permanent, .. }
            if *permanent == caverns)
    });
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 5, "{labels:?}");
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 3, .. }));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("R")
    );
    assert!(permanent(&s, caverns).tapped);
}

/// Oracle ruling (2006-09-25): if the enchanted player skips their upkeep
/// step, the ability won't trigger.
#[test]
fn paradox_haze_does_not_trigger_for_a_skipped_upkeep() {
    let mut s = five_color_setup(&["Paradox Haze"]);
    enchant_with_haze(&mut s, 1);
    player_effect(
        &mut s,
        1,
        Modification::replacement(ReplacementEffect::Skip {
            who: Actor::You,
            what: Skipped::Step(TurnStep::Upkeep),
        }),
        EffectDuration::Indefinite,
    );
    s.advance_to_active_step(0, StepKind::End);
    while s.active_player() == 0 {
        s.pass_priority();
    }
    // Their first priority of the turn is already past the upkeep.
    assert_eq!(s.current_step(), StepKind::Draw);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.turn.additional_upkeep_steps, 0);
}

/// A token copy of Paradox Haze enters attached to a chosen player (CR 303.4f)
/// and gives its own additional upkeep.
#[test]
fn paradox_haze_copied_adds_two_upkeeps() {
    let mut s = five_color_setup(&["Paradox Haze", "Extravagant Replication"]);
    enchant_with_haze(&mut s, 0);
    let replication = s.force_permanent_on_battlefield(0, "Extravagant Replication");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    for _ in 0..20 {
        if s.battlefield_permanents_named(0, "Paradox Haze").len() == 2 {
            break;
        }
        s.step_action(0);
    }
    assert_eq!(s.battlefield_permanents_named(0, "Paradox Haze").len(), 2);
    let replication = card_of(&s, replication);
    move_card(&mut s, replication, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Main);
    let (steps, _) = haze_upkeeps(&mut s, 0);
    assert_eq!(steps, 3);
}

// Suspend (CR 702.62) through Living End.
use crate::support::{game::move_to_hand, play::spend_colorless};
use managym::{
    agent::action::ActionSpaceKind,
    state::{game_object::ObjectId, mana::Color},
};

const LIVING_END: &str = "Living End";

fn offered(s: &Scenario, wanted: fn(&Action) -> bool) -> Option<usize> {
    s.action_space().actions.iter().position(wanted)
}

fn suspend_offer(s: &Scenario) -> Option<usize> {
    offered(s, |a| matches!(a, Action::Suspend { .. }))
}

fn cast_offer(s: &Scenario) -> Option<usize> {
    offered(s, |a| matches!(a, Action::CastSpell { .. }))
}

/// The "you may cast it" choice of the last-counter trigger.
fn free_cast_offer(s: &Scenario) -> Option<usize> {
    offered(s, |a| matches!(a, Action::SelectCard { .. }))
}

fn time_counters(s: &Scenario, card: ObjectId) -> i32 {
    s.game()
        .state
        .object_counters
        .get(&now(s, card))
        .map_or(0, |counters| counters.get(CounterKind::Time))
}

/// Living End alone in hand with exactly its suspend cost floating.
fn ready(names: &[&str]) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(names);
    let card = move_to_hand(&mut s, LIVING_END);
    s.set_player_mana_pool(0, "2BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, card)
}

fn suspend(s: &mut Scenario) {
    let index = suspend_offer(s).expect("suspend offered");
    s.step_action(index);
    spend_colorless(s);
}

/// Pass until the cast of the last counter is offered.
fn reach_the_free_cast(s: &mut Scenario) {
    s.advance_until(
        |s| free_cast_offer(s).is_some(),
        "free cast never offered".into(),
    );
}

#[test]
fn living_end_is_black_by_its_color_indicator_and_cannot_be_cast_from_hand() {
    let (s, card) = ready(&[LIVING_END]);
    assert_eq!(
        s.game().state[now(&s, card)].colors(),
        [Color::Black].into_iter().collect()
    );
    assert_eq!(cast_offer(&s), None);
    assert!(suspend_offer(&s).is_some());
}

#[test]
fn suspend_exiles_the_card_face_up_without_using_the_stack() {
    let (mut s, card) = ready(&["Living End"]);
    suspend(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(time_counters(&s, card), 3);
    assert!(s.game().state.stack_objects.is_empty());
    s.pass_priority();
    let theirs = managym::agent::observation::Observation::new(s.game(), &[]);
    assert!(theirs.to_json().contains(LIVING_END));
}

#[test]
fn suspend_needs_the_timing_the_card_could_be_cast_with() {
    let (mut s, _) = ready(&[LIVING_END]);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "2BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(suspend_offer(&s), None);
}

#[test]
fn suspend_counts_down_on_its_owners_upkeeps_then_living_end_swaps_creatures() {
    let (mut s, card) = ready(&[LIVING_END, "Gray Ogre", "Llanowar Elves"]);
    suspend(&mut s);
    let mine = crate::support::game::move_to_hand(&mut s, "Gray Ogre");
    let mine = crate::support::game::move_card(&mut s, mine, ZoneType::Graveyard);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Gray Ogre");

    let mut seen = vec![3];
    s.advance_until(
        |s| {
            let left = time_counters(s, card);
            if seen.last() != Some(&left) {
                assert_eq!(s.active_player(), 0, "ticked on the opponent's turn");
                seen.push(left);
            }
            left == 0
        },
        "counters never ran out".into(),
    );
    assert_eq!(seen, [3, 2, 1, 0]);
    reach_the_free_cast(&mut s);
    let cast = free_cast_offer(&s).unwrap();
    s.step_action(cast);
    settle(&mut s);

    assert_eq!(zone_of(&s, mine), Some(ZoneType::Battlefield));
    let battlefield = |player: usize| {
        let zones = &s.game().state.zones;
        let mut names: Vec<String> = zones
            .zone_objects(ZoneType::Battlefield, PlayerId(player))
            .iter()
            .map(|&object| s.game().state[object].name.clone())
            .filter(|name| name != "Mountain")
            .collect();
        names.sort();
        names
    };
    assert_eq!(battlefield(0), ["Gray Ogre"]);
    assert!(battlefield(1).is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn a_declined_suspend_cast_leaves_the_card_exiled_and_no_longer_suspended() {
    let (mut s, card) = ready(&[LIVING_END]);
    suspend(&mut s);
    reach_the_free_cast(&mut s);
    let decline = offered(&s, |a| matches!(a, Action::Decline { .. })).expect("may");
    s.step_action(decline);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(time_counters(&s, card), 0);
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| {
            assert_eq!(free_cast_offer(s), None, "offered again");
            s.game().state.turn.turn_number >= turn + 3
        },
        "game stalled".into(),
    );
}

fn top_ability(s: &Scenario) -> Target {
    Target::StackAbility(s.game().state.stack_objects.last().unwrap().id())
}

fn stifle(s: &mut Scenario) {
    let ability = top_ability(s);
    let card = crate::support::game::force_new_card_in_hand(s, 0, "Stifle");
    s.set_player_mana_pool(0, "U");
    cast_card(s, card);
    assert!(s.choose_target(ability));
    // Resolve Stifle itself.
    s.pass_priority();
    s.pass_priority();
}

fn reach_a_trigger(s: &mut Scenario) {
    s.advance_until(
        |s| !s.game().state.stack_objects.is_empty(),
        "no suspend trigger".into(),
    );
}

#[test]
fn suspend_is_not_offered_while_casting_is_forbidden() {
    let (mut s, _) = ready(&[LIVING_END]);
    player_effect(
        &mut s,
        0,
        Modification::CantCastOrActivateNonmana,
        EffectDuration::EndOfTurn,
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(suspend_offer(&s), None);
}

#[test]
fn a_countered_suspend_trigger_removes_no_counter_or_ends_the_chance_to_cast() {
    let (mut s, card) = ready(&[LIVING_END, "Stifle"]);
    suspend(&mut s);
    reach_a_trigger(&mut s);
    stifle(&mut s);
    assert_eq!(time_counters(&s, card), 3, "countered upkeep trigger");

    // The last counter's trigger is countered instead of resolving.
    s.advance_until(
        |s| {
            time_counters(s, card) == 0
                && !s.game().state.stack_objects.is_empty()
                && s.action_space().kind == ActionSpaceKind::Priority
        },
        "last counter never removed".into(),
    );
    stifle(&mut s);
    let turn = s.game().state.turn.turn_number;
    s.advance_until(
        |s| {
            assert_eq!(free_cast_offer(s), None);
            s.game().state.turn.turn_number >= turn + 3
        },
        "game stalled".into(),
    );
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn two_suspended_cards_each_tick() {
    let (mut s, first) = ready(&[LIVING_END]);
    suspend(&mut s);
    let second = move_to_hand(&mut s, LIVING_END);
    s.set_player_mana_pool(0, "2BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    suspend(&mut s);
    s.advance_until(
        |s| time_counters(s, first) == 2 && time_counters(s, second) == 2,
        "both never ticked".into(),
    );
}

#[test]
fn living_end_does_not_return_a_creature_exiled_as_it_is_sacrificed() {
    let (mut s, _) = ready(&[LIVING_END, "Gray Ogre"]);
    suspend(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Finality, 1);
    let card = crate::support::inspect::card_of(&s, ogre);
    reach_the_free_cast(&mut s);
    let cast = free_cast_offer(&s).unwrap();
    s.step_action(cast);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

/// The graveyard exile, the sacrifices and the returns each happen all at
/// once: Grim Haruspex sees the creature sacrificed beside it die, and
/// neither sacrificed creature is returned.
#[test]
fn living_end_sacrifices_every_creature_at_once() {
    let (mut s, _) = ready(&[LIVING_END, "Grim Haruspex", "Gray Ogre", "Llanowar Elves"]);
    suspend(&mut s);
    let haruspex = s.force_permanent_on_battlefield(0, "Grim Haruspex");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let haruspex = crate::support::inspect::card_of(&s, haruspex);
    let ogre = crate::support::inspect::card_of(&s, ogre);
    let elves = move_to_hand(&mut s, "Llanowar Elves");
    let elves = crate::support::game::move_card(&mut s, elves, ZoneType::Graveyard);
    reach_the_free_cast(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    let cast = free_cast_offer(&s).unwrap();
    s.step_action(cast);
    let spell = crate::support::inspect::top_spell(&s).object;
    assert_eq!(s.game().state[spell].mana_value_with_x(0), 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(zone_of(&s, haruspex), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Battlefield));
}

/// CR 118.6a: a flashback cost equal to a missing mana cost can't be paid.
#[test]
fn living_end_cannot_be_flashed_back_for_its_missing_mana_cost() {
    let mut s = five_color_setup(&[LIVING_END, "Iroh, Grand Lotus"]);
    s.force_permanent_on_battlefield(0, "Iroh, Grand Lotus");
    let card = move_to_hand(&mut s, LIVING_END);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    s.set_player_mana_pool(0, "6BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(cast_offer(&s), None);
}

fn graced(names: &[&str], life: i32) -> Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().scenario_set_life(PlayerId(0), life);
    crate::support::play::cast(&mut s, "Angel's Grace");
    settle(&mut s);
    s
}

fn bolt_yourself(s: &mut Scenario) {
    crate::support::play::cast(s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(s);
}

#[test]
fn angels_grace_stops_damage_at_one_each_time() {
    let mut s = graced(&["Angel's Grace", "Lightning Bolt"], 2);
    bolt_yourself(&mut s);
    s.assert_life(0, 1);
    bolt_yourself(&mut s);
    s.assert_life(0, 1);
}

#[test]
fn angels_grace_leaves_life_loss_alone_and_damage_below_one_still_counts() {
    let mut s = graced(
        &["Angel's Grace", "Lightning Bolt", "Shredder's Revenge"],
        1,
    );
    crate::support::play::cast(&mut s, "Shredder's Revenge");
    crate::support::play::choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_life(0, -1);
    bolt_yourself(&mut s);
    s.assert_life(0, -4);
    assert!(!s.game().is_game_over(), "can't lose this turn");
    // CR 104.3b: once the effect ends, the player loses.
    s.advance_until(|s| s.game().is_game_over(), "never lost".into());
    s.assert_winner(1);
}

#[test]
fn angels_grace_does_not_shrink_the_damage_lifelink_sees() {
    let mut s = five_color_setup(&["Angel's Grace", "Vampire Nighthawk"]);
    s.game_mut().scenario_set_life(PlayerId(0), 1);
    let hawk = s.force_permanent_on_battlefield(1, "Vampire Nighthawk");
    s.advance_until(
        |s| s.active_player() == 1 && s.action_space().kind == ActionSpaceKind::DeclareAttacker,
        "never attacked".into(),
    );
    crate::support::play::attack_with(&mut s, hawk);
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::Priority
                && s.action_space().player == Some(PlayerId(0))
        },
        "no response window".into(),
    );
    let grace = crate::support::game::force_new_card_in_hand(&mut s, 0, "Angel's Grace");
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, grace);
    settle(&mut s);
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(0, 1);
    s.assert_life(1, 22);
}

#[test]
fn angels_grace_has_split_second() {
    let mut s = five_color_setup(&["Angel's Grace", "Lightning Bolt"]);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    crate::support::play::cast(&mut s, "Angel's Grace");
    assert!(!crate::support::inspect::can_cast(&s, bolt));
    settle(&mut s);
    assert!(crate::support::inspect::can_cast(&s, bolt));
}

#[test]
fn angels_grace_lets_a_face_down_creature_turn_face_up() {
    let mut s = five_color_setup(&["Angel's Grace", "Grim Haruspex"]);
    let haruspex = move_to_hand(&mut s, "Grim Haruspex");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast_profile(&mut s, haruspex, SpellProfile::FaceDown);
    spend_colorless(&mut s);
    settle(&mut s);
    s.set_player_mana_pool(0, "WB");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast(&mut s, "Angel's Grace");
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::TurnFaceUp { .. })));
}

#[test]
fn empty_the_warrens_storm_counts_both_players_spells() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Empty the Warrens", "Dark Ritual"]);
    cast(&mut s, "Dark Ritual");
    settle(&mut s);
    cast(&mut s, "Dark Ritual");
    settle(&mut s);
    cast(&mut s, "Empty the Warrens");
    settle(&mut s);
    let goblins = s
        .game()
        .state
        .zones
        .zone_objects(
            ZoneType::Battlefield,
            managym::state::game_object::PlayerId(0),
        )
        .iter()
        .filter(|&&object| s.game().state[object].name == "Goblin Token")
        .count();
    assert_eq!(goblins, 6);
}

#[test]
fn smallpox_costs_each_player_a_life_card_creature_and_land() {
    use crate::support::play::{cast_owned, spend_colorless};
    let mut s = five_color_setup(&["Smallpox", "Gray Ogre", "Craw Wurm", "Forest"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(1, "Forest");
    for player in [0, 1] {
        crate::support::game::force_new_card_in_hand(&mut s, player, "Craw Wurm");
    }
    cast_owned(&mut s, "Smallpox");
    let hands = [
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        s.zone_size(1, managym::state::zone::ZoneType::Hand),
    ];
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (19, 19));
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(0, "Forest").is_empty());
    assert!(s.battlefield_permanents_named(1, "Forest").is_empty());
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        hands[0] - 1
    );
    assert_eq!(
        s.zone_size(1, managym::state::zone::ZoneType::Hand),
        hands[1] - 1
    );
}

fn with_teferi(spells: &[&str]) -> Scenario {
    let mut names = vec!["Teferi, Mage of Zhalfir"];
    names.extend_from_slice(spells);
    let mut s = five_color_setup(&names);
    let teferi = s.force_permanent_on_battlefield(0, "Teferi, Mage of Zhalfir");
    clear_summoning_sickness(&mut s, teferi);
    s
}

#[test]
fn teferi_cr_307_5_opponent_casts_instants_only_at_sorcery_timing() {
    let mut s = with_teferi(&["Think Twice"]);
    force_lands(&mut s, 1, "Island", 2);
    let twice = force_new_card_in_hand(&mut s, 1, "Think Twice");
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.pass_priority();
    assert!(
        !castable(&mut s, twice),
        "an instant can't be cast on the controller's turn"
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        castable(&mut s, twice),
        "own main phase with an empty stack is sorcery timing"
    );
}

#[test]
fn teferi_the_controller_is_unrestricted_and_casts_owned_creature_cards_at_instant_speed() {
    let mut s = with_teferi(&["Gray Ogre", "Think Twice"]);
    force_lands(&mut s, 0, "Mountain", 3);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert!(castable(&mut s, ogre), "creature cards you own have flash");
}

#[test]
fn teferi_opposing_teferis_restrict_both_players_to_sorcery_timing() {
    let mut s = with_teferi(&["Think Twice"]);
    let rival = s.force_permanent_on_battlefield(1, "Teferi, Mage of Zhalfir");
    clear_summoning_sickness(&mut s, rival);
    force_lands(&mut s, 0, "Island", 2);
    force_lands(&mut s, 1, "Island", 2);
    let mine = force_new_card_in_hand(&mut s, 0, "Think Twice");
    let theirs = force_new_card_in_hand(&mut s, 1, "Think Twice");
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.pass_priority();
    assert!(!castable(&mut s, mine), "the rival Teferi restricts me too");
    assert!(!castable(&mut s, theirs));
    s.advance_to_active_step(0, StepKind::Main);
    assert!(
        castable(&mut s, mine),
        "my own main phase is sorcery timing"
    );
}

/// 2021-03-19: the last-counter cast of Suspend happens during resolution,
/// where an opponent of Teferi can't cast at all; the card stays exiled.
#[test]
fn teferi_suspend_cast_on_the_last_counter_is_locked_out_and_the_card_stays_exiled() {
    let (mut s, card) = ready(&[LIVING_END, "Teferi, Mage of Zhalfir"]);
    suspend(&mut s);
    let rival = s.force_permanent_on_battlefield(1, "Teferi, Mage of Zhalfir");
    clear_summoning_sickness(&mut s, rival);
    s.advance_until(
        |s| {
            assert!(free_cast_offer(s).is_none(), "cast offered under Teferi");
            time_counters(s, card) == 0
        },
        "counters never ran out".into(),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert!(free_cast_offer(&s).is_none());
}

/// 2021-03-19: cascade's free cast is a resolution cast, so it is skipped.
#[test]
fn teferi_cascade_finds_nothing_castable_under_an_opposing_teferi() {
    let mut s = five_color_setup(&["Volcanic Torrent", "Hill Giant", "Teferi, Mage of Zhalfir"]);
    let rival = s.force_permanent_on_battlefield(1, "Teferi, Mage of Zhalfir");
    clear_summoning_sickness(&mut s, rival);
    let torrent = crate::support::game::move_to_hand(&mut s, "Volcanic Torrent");
    let giant = crate::support::game::pin_top(&mut s, &["Hill Giant"])[0];
    cast_card(&mut s, torrent);
    crate::support::play::spend_colorless(&mut s);
    while s.game().state.stack_objects.len() > 1
        || s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority
    {
        assert!(
            free_cast_offer(&s).is_none(),
            "cascade offered a cast under Teferi"
        );
        s.pass_priority();
    }
    assert_ne!(zone_of(&s, now(&s, giant)), Some(ZoneType::Battlefield));
    assert_ne!(zone_of(&s, now(&s, giant)), Some(ZoneType::Stack));
}

#[test]
fn teferi_without_teferi_a_creature_card_waits_for_sorcery_timing() {
    let mut s = five_color_setup(&["Gray Ogre"]);
    force_lands(&mut s, 0, "Mountain", 3);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    assert!(!castable(&mut s, ogre));
}

/// 2021-03-19: split second stops casting, and so stops Teferi's instant-speed
/// suspend, even though suspending is a special action.
#[test]
fn teferi_suspend_is_not_offered_while_a_split_second_spell_is_on_the_stack() {
    let (mut s, _) = ready(&[LIVING_END, "Teferi, Mage of Zhalfir", "Angel's Grace"]);
    let teferi = s.force_permanent_on_battlefield(0, "Teferi, Mage of Zhalfir");
    clear_summoning_sickness(&mut s, teferi);
    s.set_player_mana_pool(0, "WB");
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::cast(&mut s, "Angel's Grace");
    s.set_player_mana_pool(0, "2BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(suspend_offer(&s), None);
    settle(&mut s);
    s.set_player_mana_pool(0, "2BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(suspend_offer(&s).is_some());
}
