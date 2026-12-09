//! Lorwyn.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Effect, Modes, ObjectClause, ObjectSelector, PlayerSelector, TargetRequirement,
        TargetSpec, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword,
        Keywords, PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        imperious_perfect(),
        silvergill_adept(),
        austere_command(),
        crib_swap(),
        nameless_inversion(),
        springleaf_drum(),
    ]
}

fn imperious_perfect() -> CardDefinition {
    let text_box = "Other Elves you control get +1/+1.\n{G}, {T}: Create a 1/1 green Elf Warrior creature token.";
    CardDefinition {
        key: "lrw.imperious_perfect",
        scryfall_id: "706fce74-fed9-4bf7-949d-7df6bef29238",
        printed: PrintedCharacteristics {
            name: "Imperious Perfect".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Elf")),
                None,
                vec![Modification::pump(1, 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{G}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::create_tokens("token.elf_warrior_1_1_g", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silvergill_adept() -> CardDefinition {
    CardDefinition {
        key: "lrw.silvergill_adept",
        scryfall_id: "9e07a38a-2d88-4b01-9634-f24cbc8d96d6",
        printed: PrintedCharacteristics {
            name: "Silvergill Adept".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Reveal(CardPredicate::subtype("Merfolk")),
                PaymentCost::Mana(ManaCost::parse("{3}")),
            ]))],
            abilities: vec![Ability::when_enters(TriggerSubject::This, vec![Effect::draw_cards(1.into())])],
            text_box: "As an additional cost to cast this spell, reveal a Merfolk card from your hand or pay {3}.
When this creature enters, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn austere_command() -> CardDefinition {
    let text_box = "Choose two —\n• Destroy all artifacts.\n• Destroy all enchantments.\n• Destroy all creatures with mana value 3 or less.\n• Destroy all creatures with mana value 4 or greater.";
    let destroy_all = |predicate: CardPredicate| {
        vec![Effect::destroy(ObjectSelector::each(
            ObjectClause::permanent(predicate),
        ))]
    };
    CardDefinition {
        key: "lrw.austere_command",
        scryfall_id: "8ee73fe8-d52b-43bb-ab91-5545192be676",
        printed: PrintedCharacteristics {
            name: "Austere Command".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            // Chosen modes resolve in printed order (CR 700.2d).
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    destroy_all(CardPredicate::card_type(CardType::Artifact)),
                    destroy_all(CardPredicate::card_type(CardType::Enchantment)),
                    destroy_all(CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::creature()
                    }),
                    destroy_all(CardPredicate {
                        min_mana_value: Some(4),
                        ..CardPredicate::creature()
                    }),
                ],
                min: 2,
                up_to: Some(2.into()),
                unchosen: false,
                unchosen_this_turn: false,
                when_kicked: None,
                costs: Vec::new(),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crib_swap() -> CardDefinition {
    let text_box = "Changeling (This card is every creature type.)\nExile target creature. Its controller creates a 1/1 colorless Shapeshifter creature token with changeling.";
    CardDefinition {
        key: "lrw.crib_swap",
        scryfall_id: "a9044585-4d44-42fb-ad7b-e0e224fbc502",
        printed: PrintedCharacteristics {
            name: "Crib Swap".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Kindred, CardType::Instant]),
            subtypes: vec!["Shapeshifter".into()],
            keywords: Keywords::of(&[Keyword::Changeling]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::exile(
                        ObjectSelector::Target(TargetSpec::creature()),
                    )],
                },
                // The controller as the creature last existed on the battlefield.
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::create_tokens(
                        "token.shapeshifter_1_1_changeling",
                        1,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn nameless_inversion() -> CardDefinition {
    let text_box = "Changeling (This card is every creature type.)\nTarget creature gets +3/-3 and loses all creature types until end of turn.";
    let creature = || ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "lrw.nameless_inversion",
        scryfall_id: "94b4e4d2-2358-48d2-9a2a-3d17afea28f5",
        printed: PrintedCharacteristics {
            name: "Nameless Inversion".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Kindred, CardType::Instant]),
            subtypes: vec!["Shapeshifter".into()],
            keywords: Keywords::of(&[Keyword::Changeling]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::creature()),
                effects: vec![
                    Effect::until_end_of_turn(creature(), Modification::pump(3, -3)),
                    Effect::until_end_of_turn(creature(), Modification::SetCreatureTypes(vec![])),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn springleaf_drum() -> CardDefinition {
    CardDefinition {
        key: "lrw.springleaf_drum",
        scryfall_id: "fa8b09d0-fbd2-4441-9d87-02450412e0db",
        printed: PrintedCharacteristics {
            name: "Springleaf Drum".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::tap(CardPredicate::creature(), 1),
                ],
                effects: vec![Effect::one_mana_of_any_color(None)],
                ..Default::default()
            }],
            text_box: "{T}, Tap an untapped creature you control: Add one mana of any color."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
