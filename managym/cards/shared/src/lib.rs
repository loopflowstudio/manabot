//! Printed objects and printed shapes used in more than one set file.

use managym_state::payment::How;
use managym_state::predicate::CardPredicate;
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue, HistoryTurn,
        ObjectProperty, ObjectSelector, PaymentCost, PlayerSelector, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject, TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryUnless, InsetSpell,
        PrintedCharacteristics, ReplacementEffect, StaticAbility,
    },
    effect::Modification,
    mana::{Mana, ManaCost},
};

/// Threshold (CR 207.2c) checks the controller's graveyard.
pub fn threshold() -> Condition {
    Condition::at_least(
        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
        7,
    )
}

/// The printed Food ability on tokens and Food cards.
pub fn food_ability() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{2}"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::gain_life(3)],
        ..Default::default()
    }
}

/// A tapped dual land that gains its controller 1 life on entry.
pub fn gain_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\nWhen this land enters, you gain 1 life.\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(1)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A Gate of the ten-card cycle: enters tapped and taps for either of its
/// guild's two colors. The Gatecrash five are filed in `gtc.rs`.
pub fn guildgate(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Gate".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A slow land of the ten-card cycle: enters tapped unless its controller
/// controls two or more other lands, and taps for either of its two colors.
/// The Midnight Hunt five are filed in `mid.rs`, the Crimson Vow five in `vow.rs`.
pub fn slow_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let [first, second] = colors;
    let text_box = format!(
        "This land enters tapped unless you control two or more other lands.\n{{T}}: Add {{{first}}} or {{{second}}}."
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
                        .count(),
                    2,
                )),
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A Temple of the ten-card cycle: enters tapped, scries 1 on entering and
/// taps for either of two colors. The other five are filed in `bng.rs` and
/// `jou.rs`.
pub fn temple(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\nWhen this land enters, scry 1. (Look at the top card of your library. You may put that card on the bottom.)\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                program: vec![Effect::Scry { count: 1 }].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Lightning Bolt's printed characteristics, also used as a prepared inset.
pub fn lightning_bolt_printed() -> PrintedCharacteristics {
    let text_box = "Lightning Bolt deals 3 damage to any target.";

    PrintedCharacteristics {
        name: "Lightning Bolt".into(),
        mana_cost: Some(ManaCost::parse("{R}")),
        types: CardTypes::new([CardType::Instant]),
        spell_effects: vec![Effect::deal_damage(
            3,
            ObjectSelector::Target(TargetSpec::any_target()),
        )],
        targeting: vec![TargetRequirement::one(TargetSpec::any_target())],
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// Seething Song's printed characteristics, also used as a prepared inset.
pub fn seething_song_printed() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Seething Song".into(),
        mana_cost: Some(ManaCost::parse("{2}{R}")),
        types: CardTypes::new([CardType::Instant]),
        spell_effects: vec![Effect::add_mana(Mana::parse("RRRRR"))],
        text_box: "Add {R}{R}{R}{R}{R}.".into(),
        ..Default::default()
    }
}

/// Swords to Plowshares's printed characteristics, also used as a prepared inset.
pub fn swords_to_plowshares_printed() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Swords to Plowshares".into(),
        mana_cost: Some(ManaCost::parse("{W}")),
        types: CardTypes::new([CardType::Instant]),
        spell_effects: vec![
            Effect::exile(ObjectSelector::Target(TargetSpec::creature())),
            Effect::ForPlayer {
                player: PlayerSelector::TargetController,
                effects: vec![Effect::gain_life(
                    ObjectSelector::Target(TargetSpec::creature())
                        .property(ObjectProperty::Power, Aggregate::Sum),
                )],
            },
        ],
        text_box: "Exile target creature. Its controller gains life equal to its power.".into(),
        ..Default::default()
    }
}

/// Disa's named token uses the card's Oracle characteristics (CR 111.11).
pub fn tarmogoyf_printed() -> PrintedCharacteristics {
    let card_types = ObjectSelector::graveyard(Actor::AnyPlayer, CardPredicate::default())
        .property(ObjectProperty::CardTypes, Aggregate::Distinct);
    PrintedCharacteristics {
        name: "Tarmogoyf".into(),
        mana_cost: Some(ManaCost::parse("{1}{G}")),
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Lhurgoyf".into()],
        statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
            power: Some(card_types.clone()),
            toughness: Some(card_types.plus(1)),
        }])],
        text_box: "Tarmogoyf's power is equal to the number of card types among cards in all graveyards and its toughness is equal to that number plus 1.".into(),
        ..Default::default()
    }
}

/// Printed creature characteristics with a prepared inset spell.
pub fn enters_prepared(spell: PrintedCharacteristics) -> PrintedCharacteristics {
    PrintedCharacteristics {
        types: CardTypes::new([CardType::Creature]),
        replacement_effects: vec![ReplacementEffect::EntersPrepared],
        inset: Some(InsetSpell::Prepared(spell.into())),
        ..Default::default()
    }
}

/// Innistrad Werewolf upkeep triggers and printed text, front face then back.
pub fn werewolf_upkeeps() -> [(Ability, &'static str); 2] {
    let upkeep = |aggregate, op, count| Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::AnyPlayer),
        intervening_if: Some(Condition::compare(
            EffectValue::TurnHistory {
                who: PlayerSelector::EachPlayer,
                count: TurnCount::SpellsCast,
                turn: HistoryTurn::LastTurn,
                aggregate,
            },
            op,
            count,
        )),
        program: vec![Effect::transform_this()].into(),
    };
    [
        (
            upkeep(Aggregate::Sum, CompareOp::Eq, 0),
            "At the beginning of each upkeep, if no spells were cast last turn, transform this creature.",
        ),
        (
            upkeep(Aggregate::Max, CompareOp::Ge, 2),
            "At the beginning of each upkeep, if a player cast two or more spells last turn, transform this creature.",
        ),
    ]
}
