#[test]
fn cr_713_8c_false_demise_returns_both_meld_cards_under_its_control() {
    use crate::support::{
        cards::meld_chittering_host,
        game::five_color_setup,
        inspect::{permanent, permanent_of, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Graf Rats",
        "Midnight Scavengers",
        "False Demise",
        "Day of Judgment",
    ]);
    let (host, cards) = meld_chittering_host(&mut s, 1);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "4UWW");
    let demise = cast(&mut s, "False Demise");
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, demise), Some(ZoneType::Graveyard));
    assert!(s
        .battlefield_permanents_named(1, "Chittering Host")
        .is_empty());
    for card in cards {
        assert_eq!(
            permanent(&s, permanent_of(&s, card).unwrap()).controller,
            PlayerId(0)
        );
    }
}

#[test]
fn force_of_will_pays_life_and_exiles_a_blue_card_instead_of_mana() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::inspect::{now, offer_labels, zone_of};
    use crate::support::play::{cast_card, choose, settle};
    use managym::agent::action::Action;
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Force of Will", "Counterspell", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    let victim = move_to_hand(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "RRR");
    cast_card(&mut s, victim);
    let force = move_to_hand(&mut s, "Force of Will");
    let blue = move_to_hand(&mut s, "Counterspell");
    cast_card(&mut s, force);
    if offer_labels(&s)
        .iter()
        .any(|label| label.starts_with("Pay 1 life and exile"))
    {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    let spell = now(&s, victim);
    s.choose_target(Target::StackSpell(spell));
    settle(&mut s);
    s.assert_life(0, 19);
    assert_eq!(zone_of(&s, blue), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
}

#[test]
fn force_of_will_cannot_exile_itself_to_pay() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::play::castable;

    let mut s = five_color_unfunded_setup(&["Force of Will", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    let victim = move_to_hand(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "RRR");
    crate::support::play::cast_card(&mut s, victim);
    let force = move_to_hand(&mut s, "Force of Will");
    assert!(!castable(&mut s, force));
}

#[test]
fn force_of_will_alternative_cost_takes_taxes_and_keeps_mana_value_five() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::inspect::{now, stack_spell_card};
    use crate::support::play::{cast_card, castable, choose, spend_colorless};
    use managym::agent::action::Action;
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Force of Will",
        "Counterspell",
        "Gray Ogre",
        "Thalia, Guardian of Thraben",
    ]);
    clear_hand(&mut s, 0);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let victim = move_to_hand(&mut s, "Gray Ogre");
    s.set_player_mana_pool(0, "RRR");
    cast_card(&mut s, victim);
    let force = move_to_hand(&mut s, "Force of Will");
    move_to_hand(&mut s, "Counterspell");
    assert!(!castable(&mut s, force));
    s.set_player_mana_pool(0, "R");
    assert!(castable(&mut s, force));
    cast_card(&mut s, force);
    if s.action_space()
        .actions
        .iter()
        .any(|action| matches!(action, Action::PayCost { .. }))
    {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    let spell = now(&s, victim);
    s.choose_target(Target::StackSpell(spell));
    spend_colorless(&mut s);
    let force = stack_spell_card(&s, "Force of Will");
    assert_eq!(
        s.game().state[force]
            .mana_cost
            .as_ref()
            .unwrap()
            .mana_value_at(0),
        5
    );
}
