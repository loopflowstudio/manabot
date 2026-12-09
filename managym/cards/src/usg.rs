//! Urza's Saga.
use managym_state::{
    ability::{Effect, EffectValue, ObjectSelector, PlayerSelector, TargetRequirement, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, DamageRecipient,
        DamageSource, DamageTransform, Keyword, Keywords, PrintedCharacteristics,
        ReplacementEffect, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        annul(),
        blanchwood_armor(),
        confiscate(),
        duress(),
        fog_bank(),
        chimeric_staff(),
        telepathy(),
    ]
}

fn confiscate() -> CardDefinition {
    let permanent = TargetSpec::permanent(CardPredicate::default());
    CardDefinition {
        key: "usg.confiscate",
        scryfall_id: "7cba6d4a-58d0-42d6-b49b-65c72b86007f",
        printed: PrintedCharacteristics {
            name: "Confiscate".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::Control],
            )],
            spell_effects: vec![Effect::enchant(permanent.clone())],
            targeting: vec![TargetRequirement::one(permanent)],
            text_box: "Enchant permanent\nYou control enchanted permanent.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fog_bank() -> CardDefinition {
    CardDefinition {
        key: "usg.fog_bank",
        scryfall_id: "6ade0d30-5a57-439e-95e8-5f865880031f",
        printed: PrintedCharacteristics {
            name: "Fog Bank".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Defender, Keyword::Flying]),
            replacement_effects: vec![
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::This,
                    combat: Some(true),
                    transform: DamageTransform::PreventAll,
                },
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::This,
                    recipient: DamageRecipient::any(),
                    combat: Some(true),
                    transform: DamageTransform::PreventAll,
                },
            ],
            text_box: "Defender (This creature can't attack.)\nFlying\nPrevent all combat damage that would be dealt to and dealt by this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn duress() -> CardDefinition {
    let text_box = "Target opponent reveals their hand. You choose a noncreature, nonland card from it. That player discards that card.";
    CardDefinition {
        key: "usg.duress",
        scryfall_id: "ca367f49-0f4a-4b7f-8104-851893fbcd8a",
        printed: PrintedCharacteristics {
            spell_effects: vec![Effect::RevealHandDiscardChosen {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                predicate: CardPredicate {
                    none_of: vec![
                        CardPredicate::card_type(CardType::Land),
                        CardPredicate::card_type(CardType::Creature),
                    ],
                    ..Default::default()
                },
                optional: false,
            }],
            name: "Duress".into(),
            types: CardTypes::new([CardType::Sorcery]),
            mana_cost: Some(ManaCost::parse("{B}")),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blanchwood_armor() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +1/+1 for each Forest you control.";
    let bonus = ObjectSelector::each_you_control(CardPredicate::subtype("Forest")).count();
    CardDefinition {
        key: "usg.blanchwood_armor",
        scryfall_id: "9b5f3776-74f4-4626-833b-e1b0921d3cbc",
        printed: PrintedCharacteristics {
            name: "Blanchwood Armor".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::ModifyPt {
                    power: bonus.clone(),
                    toughness: bonus,
                }],
            )],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chimeric_staff() -> CardDefinition {
    let text_box =
        "{X}: This artifact becomes an X/X Construct artifact creature until end of turn.";
    CardDefinition {
        key: "usg.chimeric_staff",
        scryfall_id: "a27c228b-8339-49d1-af0c-05e7d7ba4c9d",
        printed: PrintedCharacteristics {
            name: "Chimeric Staff".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{X}"),
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddTypes(vec![CardType::Artifact, CardType::Creature]),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetCreatureTypes(vec!["Construct".into()]),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetBasePt {
                            power: Some(EffectValue::X),
                            toughness: Some(EffectValue::X),
                        },
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn telepathy() -> CardDefinition {
    CardDefinition {
        key: "usg.telepathy",
        scryfall_id: "51729f36-0a0c-47fb-a3bf-22afc78df7a4",
        printed: PrintedCharacteristics {
            name: "Telepathy".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::controller_has(
                Modification::SeesOpponentsHands,
            )],
            text_box: "Your opponents play with their hands revealed.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn annul() -> CardDefinition {
    CardDefinition {
        key: "usg.annul",
        scryfall_id: "3f8c73ff-be92-41ca-93a7-76f9823adb38",
        printed: PrintedCharacteristics {
            name: "Annul".into(),
            types: CardTypes::new([CardType::Instant]),
            mana_cost: Some(ManaCost::parse("{U}")),
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                    ..Default::default()
                })),
                exile_if: None,
            }],
            text_box: "Counter target artifact or enchantment spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
