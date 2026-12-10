//! Mirage card behavior.

#[test]
fn foundations_5d_pacifism() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::{card_of, permanent_named};
    use crate::support::play::{cast, settle};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Pacifism", "Gray Ogre", "Hill Giant"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let free = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [ours, target, free] {
        crate::support::game::clear_summoning_sickness(&mut s, id);
    }
    cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    let aura = permanent_named(&s, "Pacifism");
    let source = card_of(&s, aura);
    let mut removed = s.clone();
    move_card(&mut removed, source, ZoneType::Graveyard);
    for (branch, allowed) in [(&mut s, false), (&mut removed, true)] {
        branch.advance_to_active_step(0, StepKind::DeclareAttackers);
        branch.declare_attack();
        branch.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
            "blockers".into(),
        );
        let mut blockers = Vec::new();
        while branch.action_space().kind == ActionSpaceKind::DeclareBlocker {
            for action in &branch.action_space().actions {
                if let Action::DeclareBlocker {
                    blocker,
                    attacker: Some(_),
                    ..
                } = action
                {
                    blockers.push(*blocker);
                }
            }
            branch.decline_block();
        }
        assert!(blockers.contains(&free));
        assert_eq!(blockers.contains(&target), allowed);
        branch.advance_until(
            |s| s.active_player() == 1 && s.action_space().kind == ActionSpaceKind::DeclareAttacker,
            "attacker declaration".into(),
        );
        let mut attackers = Vec::new();
        while branch.action_space().kind == ActionSpaceKind::DeclareAttacker {
            for action in &branch.action_space().actions {
                if let Action::DeclareAttacker {
                    permanent,
                    attack: Some(_),
                    ..
                } = action
                {
                    attackers.push(*permanent);
                }
            }
            branch.decline_attack();
        }
        assert!(attackers.contains(&free));
        assert_eq!(attackers.contains(&target), allowed);
    }
}

#[test]
fn cr_701_24g_gravebane_zombie_stays_above_the_shuffled_colossus() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, now, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    for reverse in [false, true] {
        let mut s = five_color_setup(&[
            "Gravebane Zombie",
            "Darksteel Colossus",
            "Black Sun's Zenith",
            "Melek, Izzet Paragon",
        ]);
        let names = ["Gravebane Zombie", "Darksteel Colossus"];
        let first = s.force_permanent_on_battlefield(1, names[usize::from(reverse)]);
        let second = s.force_permanent_on_battlefield(1, names[usize::from(!reverse)]);
        let (zombie, colossus) = if reverse {
            (second, first)
        } else {
            (first, second)
        };
        let zombie = card_of(&s, zombie);
        let colossus = card_of(&s, colossus);
        let owner = PlayerId(1);
        s.force_permanent_on_battlefield(owner.0, "Melek, Izzet Paragon");
        s.game_mut().scenario_refresh_priority().unwrap();
        let library = s.game().state.zones.zone_objects(ZoneType::Library, owner);
        let revealed = *library.last().unwrap();
        let revealed_card = s.game().state.card_of(revealed).unwrap();
        let library_before: Vec<_> = library
            .iter()
            .map(|&object| s.game().state.card_of(object).unwrap())
            .collect();
        assert_eq!(
            s.game().state.players[owner.0].known_library.public.get(&0),
            Some(&s.game().state[revealed].definition_id)
        );
        s.set_player_mana_pool(0, "BB11");
        cast(&mut s, "Black Sun's Zenith");
        let snapshot = s.snapshot();
        s.restore(&snapshot);
        assert_eq!(
            s.game().state.zones.top(ZoneType::Library, owner),
            Some(revealed)
        );
        choose_mode(&mut s, 11);
        settle(&mut s);

        assert_eq!(zone_of(&s, zombie), Some(ZoneType::Library));
        assert_eq!(zone_of(&s, colossus), Some(ZoneType::Library));
        let top = s.game().state.zones.top(ZoneType::Library, owner).unwrap();
        assert_eq!(s.game().state[top].name, "Gravebane Zombie");
        assert!(s.game().state.object(revealed).is_err());
        let renewed = s.game().state.object_of(revealed_card);
        assert_eq!(zone_of(&s, renewed), Some(ZoneType::Library));
        let arrivals = [now(&s, zombie), now(&s, colossus)];
        let shuffled: Vec<_> = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .copied()
            .filter(|object| !arrivals.contains(object))
            .map(|object| s.game().state.card_of(object).unwrap())
            .collect();
        assert_ne!(shuffled, library_before);
        assert_eq!(
            s.game().state.players[1].known_library.public.get(&0),
            Some(&s.game().state[top].definition_id)
        );
    }
}

#[test]
fn cr_704_4_maro_reads_its_controllers_hand_in_each_zone() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::card_of,
    };
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Maro", "Bear Cub"]);
    let on_board = s.force_permanent_on_battlefield(0, "Maro");
    let in_hand = move_to_hand(&mut s, "Maro");
    assert_eq!(s.game().object_pt(in_hand), (1, 1));
    assert_eq!(s.game().characteristics(on_board).pt(), (1, 1));

    s.game_mut().draw_cards(PlayerId(0), 2);
    assert_eq!(s.game().object_pt(in_hand), (3, 3));
    assert_eq!(s.game().object_pt(card_of(&s, on_board)), (3, 3));
    assert_eq!(s.game().characteristics(on_board).pt(), (3, 3));
}

/// Quirion Elves taps for {G} or for one mana of the color chosen as it
/// entered.
#[test]
fn quirion_elves_taps_for_green_or_its_chosen_color() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::permanent_of,
        play::{activate, cast, choose_entry_value, resolve_top, settle},
    };
    use managym::state::mana::Mana;
    for (index, expected) in [(0, "G"), (1, "R")] {
        let mut s = five_color_setup(&["Quirion Elves"]);
        s.set_player_mana_pool(0, "1G");
        let spell = cast(&mut s, "Quirion Elves");
        resolve_top(&mut s);
        choose_entry_value(&mut s, "Red");
        settle(&mut s);
        let elves = permanent_of(&s, spell).expect("entered");
        clear_summoning_sickness(&mut s, elves);
        s.set_player_mana_pool(0, "");
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, elves, index);
        settle(&mut s);
        let pool = &s.game().state.players[0].mana_pool;
        assert_eq!(pool.total(), 1);
        let want: managym::state::mana::ManaPool = Mana::parse(expected).into();
        assert_eq!(pool.mana, want.mana, "ability {index}");
    }
}

#[test]
fn maro_survives_an_empty_hand_during_balins_resolution() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{card_of, hand, zone_of},
        play::{cast, choose_mode, resolve_top, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Maro", "Balin, Loremaster"]);
    let maro = s.force_permanent_on_battlefield(0, "Maro");
    let permanent_card = card_of(&s, maro);
    let discard = force_new_card_in_hand(&mut s, 0, "Mountain");
    cast(&mut s, "Balin, Loremaster");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(zone_of(&s, permanent_card), Some(ZoneType::Battlefield));
    assert_eq!(s.game().characteristics(maro).pt(), (1, 1));
}
