//! Marvel’s Spider-Man.
use managym_state::{
    ability::{
        Ability, Aggregate, Condition, Effect, ObjectClause, ObjectProperty, ObjectSelector, PaymentCost,
        StackAbilityKind, TargetSpec,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition,
        CardType, CardTypes, Keyword, Keywords, EntryScope, PrintedCharacteristics,
        ReplacementEffect, StaticAbility,
    },
    mana::{Color, ManaCost},
    payment::{How, Toward},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        supportive_parents(),
        spider_man_web_slinger(),
        spider_sense(),
        scarlet_spider_ben_reilly(),
        peter_parker(),
    ]
}

fn supportive_parents() -> CardDefinition {
    let text_box = "Tap two untapped creatures you control: Add one mana of any color.";
    CardDefinition {
        key: "spm.supportive_parents",
        scryfall_id: "d3fe8a5b-4166-46cc-b910-71cd1a19ae1b",
        printed: PrintedCharacteristics {
            name: "Supportive Parents".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::creature(), 2)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_man_web_slinger() -> CardDefinition {
    let text_box = "Web-slinging {W} (You may cast this spell for {W} if you also return a tapped creature you control to its owner's hand.)";
    CardDefinition {
        key: "spm.spider_man_web_slinger",
        scryfall_id: "897418bc-df8c-4c97-b6bf-7c9133a8a577",
        printed: PrintedCharacteristics {
            name: "Spider-Man, Web-Slinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{W}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_sense() -> CardDefinition {
    let text_box = "Web-slinging {U} (You may cast this spell for {U} if you also return a tapped creature you control to its owner's hand.)\nCounter target instant spell, sorcery spell, or triggered ability.";
    CardDefinition {
        key: "spm.spider_sense",
        scryfall_id: "4499a25b-f4a5-4f2c-9ebd-bc68c7840b39",
        printed: PrintedCharacteristics {
            name: "Spider-Sense".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{U}"))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec {
                    objects: ObjectClause::spell_matching(CardPredicate {
                        card_types_any: vec![CardType::Instant, CardType::Sorcery],
                        ..Default::default()
                    }),
                    ..TargetSpec::ability_matching(StackAbilityKind::Triggered)
                }),
                exile_if: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scarlet_spider_ben_reilly() -> CardDefinition {
    let text_box = "Web-slinging {R}{G} (You may cast this spell for {R}{G} if you also return a tapped creature you control to its owner's hand.)\nTrample\nSensational Save — If Scarlet Spider was cast using web-slinging, he enters with X +1/+1 counters on him, where X is the mana value of the returned creature.";
    CardDefinition {
        key: "spm.scarlet_spider_ben_reilly",
        scryfall_id: "ee771581-f867-48d7-9ddb-897a1ffcdf0a",
        printed: PrintedCharacteristics {
            name: "Scarlet Spider, Ben Reilly".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{R}{G}"))],
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: ObjectSelector::Paid(How::Returned)
                    .property(ObjectProperty::ManaValue, Aggregate::Sum),
                condition: Some(Condition::PaidToward(Toward::WebSlinging)),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn peter_parker() -> CardDefinition {
    let front_text = "When Peter Parker enters, create a 2/1 green Spider creature token with reach.\n{1}{G}{W}{U}: Transform Peter Parker. Activate only as a sorcery.";
    let back_text = "Vigilance, reach\nEach legendary spell you cast that's one or more colors has web-slinging {G}{W}{U}. (You may cast a spell for its web-slinging cost if you also return a tapped creature you control to its owner's hand.)";
    CardDefinition {
        key: "spm.peter_parker",
        scryfall_id: "3ce33422-5dba-4a42-8375-dd8ccc692a7b",
        printed: PrintedCharacteristics {
            name: "Peter Parker".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Hero".into()],
            power: Some(0),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.spider_2_1_g_reach",
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{1}{G}{W}{U}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: front_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Amazing Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Reach]),
            statics: vec![StaticAbility::SpellsHave {
                predicate: CardPredicate {
                    supertype: Some("Legendary".into()),
                    colors_any: Color::COLORS.to_vec(),
                    ..Default::default()
                },
                cost: AdditionalCost::WebSlinging(ManaCost::parse("{G}{W}{U}")),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}
