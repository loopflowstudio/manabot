//! Magic 2010.
use managym_state::ability::{
    Ability, Actor, Effect, EffectValue, ObjectSelector, PaymentCost, PlayerSelector, TargetSpec,
    TriggerCondition,
};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
    PrintedCharacteristics, StaticAbility, StaticScope,
};
use managym_state::effect::{EffectDuration, Modification};
use managym_state::mana::{Color, Mana, ManaCost};
use managym_state::payment::How;
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        elvish_archdruid(),
        mold_adder(),
        essence_scatter(),
        runeclaw_bear(),
        honor_of_the_pure(),
        act_of_treason(),
        divination(),
    ]
}

fn elvish_archdruid() -> CardDefinition {
    let text_box =
        "Other Elf creatures you control get +1/+1.\n{T}: Add {G} for each Elf you control.";
    let elf = CardPredicate {
        subtype: Some("Elf".into()),
        ..Default::default()
    };
    CardDefinition {
        key: "m10.elvish_archdruid",
        scryfall_id: "544bc214-e32d-4370-a15f-62812a0420be",
        printed: PrintedCharacteristics {
            name: "Elvish Archdruid".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..elf.clone()
                }),
                None,
                vec![Modification::pump(1, 1)],
            )],
            // A mana ability whose amount is read as it is activated (CR
            // 605.1a, 605.3a): characteristics finalize it to concrete mana.
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("G"),
                    amount: EffectValue::BattlefieldMatching { predicate: elf },
                    until_end_of_combat: false,
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mold_adder() -> CardDefinition {
    let text_box = "Whenever an opponent casts a blue or black spell, you may put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "m10.mold_adder",
        scryfall_id: "a216a729-6283-4c2b-90fe-ec8f3b9c570f",
        printed: PrintedCharacteristics {
            name: "Mold Adder".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fungus".into(), "Snake".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::Opponent,
                    CardPredicate {
                        colors_any: vec![Color::Blue, Color::Black],
                        ..Default::default()
                    },
                ),
                intervening_if: None,
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    if_declined: vec![],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn essence_scatter() -> CardDefinition {
    CardDefinition {
        key: "m10.essence_scatter",
        scryfall_id: "c231101e-6620-46fc-a0ad-a53291d12dc2",
        printed: PrintedCharacteristics {
            name: "Essence Scatter".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::CounterSpell {
                what: ObjectSelector::Target(TargetSpec::SpellMatching {
                    predicate: CardPredicate::creature(),
                }),
                exile: false,
            }],
            text_box: "Counter target creature spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn runeclaw_bear() -> CardDefinition {
    CardDefinition {
        key: "m10.runeclaw_bear",
        scryfall_id: "268bd9d5-4da1-4cbf-83f9-47f7aac1cfc3",
        printed: PrintedCharacteristics {
            name: "Runeclaw Bear".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bear".into()],
            power: Some(2),
            toughness: Some(2),

            ..Default::default()
        },
        ..Default::default()
    }
}

fn honor_of_the_pure() -> CardDefinition {
    let text_box = "White creatures you control get +1/+1.";
    CardDefinition {
        key: "m10.honor_of_the_pure",
        scryfall_id: "35a40f09-d16a-43c7-b4fd-244f45883a47",
        printed: PrintedCharacteristics {
            name: "Honor of the Pure".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::YouControl(CardPredicate {
                    colors_any: vec![Color::White],
                    ..CardPredicate::creature()
                }),
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn act_of_treason() -> CardDefinition {
    let text_box = "Gain control of target creature until end of turn. Untap that creature. It gains haste until end of turn. (It can attack and {T} this turn.)";
    let creature = ObjectSelector::Target(TargetSpec::Creature);
    CardDefinition {
        key: "m10.act_of_treason",
        scryfall_id: "8b63bee5-d8e5-4c2f-8514-8c86d025f7c9",
        printed: PrintedCharacteristics {
            name: "Act of Treason".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::GainControl {
                    player: PlayerSelector::You,
                    what: creature.clone(),
                    duration: EffectDuration::EndOfTurn,
                },
                Effect::untap(creature.clone()),
                Effect::until_end_of_turn(
                    creature,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn divination() -> CardDefinition {
    let text_box = "Draw two cards.";
    CardDefinition {
        key: "m10.divination",
        scryfall_id: "3102cec9-1cdc-4946-a2dd-caf04eaa8b97",
        printed: PrintedCharacteristics {
            name: "Divination".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::draw_cards(2.into())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
