//! Tests for cards filed in `src/clb.rs`, in card order.

use crate::support::{
    game::{five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{card_of, offer_labels, permanent_named, tapped, top_spell},
    play::{cast_card, choose, settle, tap_for_mana},
};
use managym::{
    agent::action::Action,
    state::{
        card::Keyword,
        game_object::PlayerId,
        mana::{Color, SpendEffect},
        player::ManaPayment,
    },
};

#[test]
fn carnelian_orb_gives_haste_only_to_a_dragon_its_mana_paid_for() {
    for auto in [false, true] {
        // Six mana for Shivan Dragon from the Orb and five Mountains: the
        // payment has no choice in it, so both settings spend the Orb's mana.
        let mut s = five_color_unfunded_setup(&[
            "Carnelian Orb of Dragonkind",
            "Shivan Dragon",
            "Gray Ogre",
        ]);
        let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
        for _ in 0..5 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let dragon = force_new_card_in_hand(&mut s, 0, "Shivan Dragon");
        cast_card(&mut s, dragon);
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), 6, "auto={auto}");
        let from_orb: Vec<_> = spell
            .spent
            .mana()
            .iter()
            .filter(|unit| unit.source.unwrap().object == card_of(&s, orb))
            .collect();
        let [unit] = from_orb[..] else {
            panic!("one unit came from the Orb, auto={auto}")
        };
        assert_eq!(unit.color, Color::Red as u8);
        assert!(matches!(
            unit.effect,
            Some(SpendEffect::SpellGainsKeyword {
                keyword: Keyword::Haste,
                ..
            })
        ));
        // The spell has haste on the stack, and the Dragon keeps it this turn.
        assert!(spell.spent.keywords_gained().has(Keyword::Haste));
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context
                .pending
                .iter()
                .any(|line| line.contains("it gains haste until end of turn")),
            "{:?}",
            context.pending
        );
        settle(&mut s);
        let dragon = permanent_named(&s, "Shivan Dragon");
        assert!(s
            .game()
            .characteristics(dragon)
            .keywords
            .has(Keyword::Haste));

        // The same forced payment for a non-Dragon: the unit is spent, its
        // rider does not apply, and nothing gains haste.
        let mut s = five_color_unfunded_setup(&["Carnelian Orb of Dragonkind", "Gray Ogre"]);
        let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, ogre);
        let spell = top_spell(&s);
        assert!(tapped(&s, orb));
        assert_eq!(spell.spent.total(), 3);
        assert!(spell.spent.mana().iter().all(|unit| unit.effect.is_none()));
        settle(&mut s);
        let ogre = permanent_named(&s, "Gray Ogre");
        assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Haste));
    }
}

#[test]
fn carnelian_orb_mana_floated_first_is_a_distinct_unit_the_player_may_keep() {
    // Tapped at priority, the Orb's unit waits in the pool with its rider.
    let mut s =
        five_color_unfunded_setup(&["Carnelian Orb of Dragonkind", "Shivan Dragon", "Gray Ogre"]);
    let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
    let mountains: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(0, "Mountain"))
        .collect();
    s.allow_priority_floats();
    tap_for_mana(&mut s, orb);
    assert!(tapped(&s, orb));
    // A Mountain's unit floats beside it.
    tap_for_mana(&mut s, mountains[0]);

    // Gray Ogre costs three and four red are available. The Orb's floating
    // unit could pay any pip the other Mountains' mana pays, with its rider
    // kept or spent, so their mana is not committed as it is made: which red
    // units pay is the player's choice at spending, and the Orb's is its own
    // class.
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    tap_for_mana(&mut s, mountains[1]);
    let last = mountains[2];
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == last),
    );
    // The spell is on the stack from its announcement (CR 601.2a); spend
    // until it is cast (CR 601.2i).
    while s.game().state.turn.casts.this_turn[0].is_empty() {
        let labels = offer_labels(&s);
        assert!(
            labels.iter().any(|label| label.contains("haste")),
            "{labels:?}"
        );
        let plain = labels
            .iter()
            .position(|label| label.starts_with("Spend") && !label.contains("haste"))
            .unwrap_or_else(|| panic!("an ordinary red unit is offered: {labels:?}"));
        s.step_action(plain);
    }
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 3);
    assert!(spell
        .spent
        .mana()
        .iter()
        .all(|unit| unit.source.unwrap().object != card_of(&s, orb)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    settle(&mut s);
    let ogre = permanent_named(&s, "Gray Ogre");
    assert!(!s.game().characteristics(ogre).keywords.has(Keyword::Haste));
}

/// Floated beside ordinary red, the Orb's unit is the automatic payer's
/// first choice for a Dragon, which its rider gives haste, and its last for
/// any other spell, which would waste the rider.
#[test]
fn automatic_payment_spends_the_orbs_unit_first_on_a_dragon_and_last_otherwise() {
    for (name, cost, on_receipt) in [("Shivan Dragon", 6, true), ("Gray Ogre", 3, false)] {
        let mut s = five_color_unfunded_setup(&[
            "Carnelian Orb of Dragonkind",
            "Shivan Dragon",
            "Gray Ogre",
        ]);
        let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
        s.allow_priority_floats();
        tap_for_mana(&mut s, orb);
        // Exactly the spell's cost in ordinary red as well: one unit is left.
        s.game_mut().state.players[0].mana_pool.add(
            &managym::state::mana::Mana {
                mana: [0, 0, 0, cost, 0, 0],
                ..Default::default()
            },
            None,
        );
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let card = force_new_card_in_hand(&mut s, 0, name);
        cast_card(&mut s, card);
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), u16::from(cost), "{name}");
        let from_orb = spell.spent.mana().iter().any(|unit| {
            unit.source
                .is_some_and(|origin| origin.object == card_of(&s, orb))
        });
        assert_eq!(from_orb, on_receipt, "{name}");
        let left = &s.game().state.players[0].mana_pool;
        assert_eq!(left.total(), 1, "{name}");
        // The unit left is the Orb's own class unless the Dragon took it.
        assert_eq!(left.classes().is_empty(), on_receipt, "{name}");
    }
}

#[test]
fn carnelian_orb_haste_can_come_from_alternative_or_additional_payment() {
    use crate::support::game::move_to_hand;
    use managym::state::{
        ability::Condition,
        card::{AdditionalCost, AlternativeCost},
        mana::ManaCost,
    };

    for alternative in [false, true] {
        let mut s = five_color_unfunded_setup(&["Carnelian Orb of Dragonkind", "Shivan Dragon"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
        let dragon = move_to_hand(&mut s, "Shivan Dragon");
        if alternative {
            s.game_mut().state[dragon]
                .alternative_costs
                .push(AlternativeCost::pay_mana(
                    ManaCost::parse("{R}"),
                    Condition::YourTurn,
                ));
        } else {
            s.game_mut().state[dragon]
                .additional_costs
                .push(AdditionalCost::Kicker(
                    managym::state::ability::PaymentCost::Mana(ManaCost::parse("{R}")),
                ));
            s.set_player_mana_pool(0, "4RR");
        }
        cast_card(&mut s, dragon);
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), if alternative { 1 } else { 7 });
        assert!(tapped(&s, orb));
        settle(&mut s);
        let dragon = permanent_named(&s, "Shivan Dragon");
        assert!(crate::support::inspect::keywords(&s, dragon).has(Keyword::Haste));
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
        assert!(!crate::support::inspect::keywords(&s, dragon).has(Keyword::Haste));
    }
}

#[test]
fn carnelian_orb_does_not_give_haste_to_later_dragons() {
    use crate::support::game::{move_to_hand, until_end_of_turn};
    use managym::state::effect::Modification;

    let mut s = five_color_unfunded_setup(&[
        "Carnelian Orb of Dragonkind",
        "Gray Ogre",
        "Clone Legion",
        "Shivan Dragon",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let orb = s.force_permanent_on_battlefield(0, "Carnelian Orb of Dragonkind");
    s.force_permanent_on_battlefield(1, "Shivan Dragon");
    s.set_player_mana_pool(0, "2");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    cast_card(&mut s, ogre);
    assert!(tapped(&s, orb));
    settle(&mut s);
    let ogre = permanent_named(&s, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddSubtypes(vec!["Dragon".into()]),
    );
    assert!(s.game().characteristics(ogre).has_subtype("Dragon"));
    assert!(!crate::support::inspect::keywords(&s, ogre).has(Keyword::Haste));

    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "6UU");
    let legion = move_to_hand(&mut s, "Clone Legion");
    cast_card(&mut s, legion);
    assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))));
    assert!(tapped(&s, orb));
    assert!(!top_spell(&s).spent.keywords_gained().has(Keyword::Haste));
    settle(&mut s);
    let [dragon] = s.battlefield_permanents_named(0, "Shivan Dragon")[..] else {
        panic!("Clone Legion copies the opponent's Dragon");
    };
    assert!(!crate::support::inspect::keywords(&s, dragon).has(Keyword::Haste));
}

mod ancient_copper_dragon {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, resolve_everything},
    };
    use managym::flow::turn::StepKind;

    const DRAGON: &str = "Ancient Copper Dragon";

    /// CR 706.2: the d20 result (1..=20) is the number of Treasures created,
    /// and the same seed rolls the same result.
    #[test]
    fn combat_damage_to_a_player_rolls_a_d20_for_that_many_treasures() {
        let mut counts = Vec::new();
        for _ in 0..2 {
            let mut s = five_color_setup(&[DRAGON]);
            let dragon = s.force_permanent_on_battlefield(0, DRAGON);
            clear_summoning_sickness(&mut s, dragon);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, dragon);
            resolve_everything(&mut s);
            s.advance_to_active_step(0, StepKind::Main);
            counts.push(s.battlefield_permanents_named(0, "Treasure Token").len());
        }
        assert!((1..=20).contains(&counts[0]), "rolled {}", counts[0]);
        assert_eq!(counts[0], counts[1]);
    }
}
