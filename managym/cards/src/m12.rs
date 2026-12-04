//! Magic 2012.
use std::sync::Arc;

use managym_state::ability::Actor;
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::permission::{PlayScope, PlayTerms, StaticPlay};
use managym_state::{
    ability::{
        Ability, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
        PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        EntryChoiceKind, Keyword, Keywords, PrintedCharacteristics, ReplacementEffect,
        StaticAbility, StaticContinuous, StaticScope,
    },
    effect::{EffectDuration, Modification},
    mana::ManaCost,
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        adaptive_automaton(),
        rune_scarred_demon(),
        swiftfoot_boots(),
        sundial_of_the_infinite(),
        visions_of_beyond(),
        warstorm_surge(),
        angelic_destiny(),
        jade_mage(),
        sorin_s_thirst(),
        garruks_horde(),
        master_thief(),
        rusted_sentinel(),
    ]
}

fn rusted_sentinel() -> CardDefinition {
    CardDefinition {
        key: "m12.rusted_sentinel",
        scryfall_id: "cba5fc44-4b9a-418b-a4e0-26d2c3a1eca4",
        printed: PrintedCharacteristics {
            name: "Rusted Sentinel".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Golem".into()],
            power: Some(3),
            toughness: Some(4),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: "This creature enters tapped.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sundial_of_the_infinite() -> CardDefinition {
    let text_box = "{1}, {T}: End the turn. Activate only during your turn. (Exile all spells and abilities from the stack. Discard down to your maximum hand size. Damage wears off, and \"this turn\" and \"until end of turn\" effects end.)";
    CardDefinition {
        key: "m12.sundial_of_the_infinite",
        scryfall_id: "36d3da9c-cb7a-4cea-b6e6-6722bd16c73c",
        printed: PrintedCharacteristics {
            name: "Sundial of the Infinite".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                effects: vec![Effect::EndTheTurn],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn visions_of_beyond() -> CardDefinition {
    let text_box =
        "Draw a card. If a graveyard has twenty or more cards in it, draw three cards instead.";
    let draw = |count| Effect::draw_cards(EffectValue::Fixed(count));
    CardDefinition {
        key: "m12.visions_of_beyond",
        scryfall_id: "75657d26-b0f8-4892-8684-533c103c921d",
        printed: PrintedCharacteristics {
            name: "Visions of Beyond".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            // The condition is read once, before any card is drawn.
            spell_effects: vec![Effect::If {
                condition: Condition::AnyGraveyardAtLeast { count: 20 },
                then: vec![draw(3)],
                otherwise: vec![draw(1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn warstorm_surge() -> CardDefinition {
    let text_box =
        "Whenever a creature you control enters, it deals damage equal to its power to any target.";
    CardDefinition {
        key: "m12.warstorm_surge",
        scryfall_id: "b16443df-52c6-4c9d-a7ff-89a37e593a0a",
        printed: PrintedCharacteristics {
            name: "Warstorm Surge".into(),
            mana_cost: Some(ManaCost::parse("{5}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate::creature()),
                },
                // The creature is the source of the damage, not this enchantment.
                effects: vec![Effect::DealDamage {
                    amount: ObjectSelector::Triggering
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Target(TargetSpec::any_target()),
                    by: Some(ObjectSelector::Triggering),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swiftfoot_boots() -> CardDefinition {
    let text_box = "Equipped creature has hexproof and haste. (It can't be the target of spells or abilities your opponents control. It can attack and {T} no matter when it came under your control.)\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "m12.swiftfoot_boots",
        scryfall_id: "8b82753b-284c-44ba-9d48-d28913f02a5f",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::Hexproof,
                    Keyword::Haste,
                ]))],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            name: "Swiftfoot Boots".into(),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            mana_cost: Some(ManaCost::parse("{2}")),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rune_scarred_demon() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, search your library for a card, put it into your hand, then shuffle.";
    CardDefinition {
        key: "m12.rune_scarred_demon",
        scryfall_id: "509e0f81-0591-4b28-978e-a2f1c46b7427",
        printed: PrintedCharacteristics {
            name: "Rune-Scarred Demon".into(),
            mana_cost: Some(ManaCost::parse("{5}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Demon".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::search_for_card(ZoneType::Hand)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn angelic_destiny() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +4/+4, has flying and first strike, and is an Angel in addition to its other types.\nWhen enchanted creature dies, return this card to its owner's hand.";
    CardDefinition {
        key: "m12.angelic_destiny",
        scryfall_id: "a0cd7438-fde2-4e26-9c34-52c476a971e9",
        printed: PrintedCharacteristics {
            name: "Angelic Destiny".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::AttachSourceTo {
                what: ObjectSelector::Target(TargetSpec::creature()),
            }],
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::Attached,
                condition: None,
                characteristic_defining: false,
                modifications: vec![
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(4),
                        toughness: EffectValue::Fixed(4),
                    },
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Flying,
                        Keyword::FirstStrike,
                    ])),
                    Modification::AddSubtypes(vec!["Angel".into()]),
                ],
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::Attached,
                },
                intervening_if: None,
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn adaptive_automaton() -> CardDefinition {
    let text_box = "As this creature enters, choose a creature type.\nThis creature is the chosen type in addition to its other types.\nOther creatures you control of the chosen type get +1/+1.";
    CardDefinition {
        key: "m12.adaptive_automaton",
        scryfall_id: "79e42ead-df6e-4181-ae2b-a2abfc3f1d7c",
        printed: PrintedCharacteristics {
            name: "Adaptive Automaton".into(),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{3}")),
            subtypes: vec!["Construct".into()],
            power: Some(2),
            toughness: Some(2),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::CreatureType,
                look_at_opponent_hand: false,
            }],
            statics: vec![
                StaticAbility::HasChosenCreatureType,
                StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::OtherYouControl(
                        CardPredicate::creature().with_source(SourceRelation::ChosenSubtype),
                    ),
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::ModifyPt {
                        power: 1.into(),
                        toughness: 1.into(),
                    }],
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jade_mage() -> CardDefinition {
    CardDefinition {
        key: "m12.jade_mage",
        scryfall_id: "32d6c8d3-04a1-4b35-b7d1-18bed82beaf4",
        printed: PrintedCharacteristics {
            name: "Jade Mage".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Shaman".into()],
            power: Some(2),
            toughness: Some(1),

            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}"),
                effects: vec![Effect::create_tokens("token.saproling", 1)],
                ..Default::default()
            }],
            text_box: "{2}{G}: Create a 1/1 green Saproling creature token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sorin_s_thirst() -> CardDefinition {
    CardDefinition {
        key: "m12.sorin_s_thirst",
        scryfall_id: "1f14a435-811d-4057-93a9-ce74aa852a09",
        printed: PrintedCharacteristics {
            name: "Sorin's Thirst".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}")),
            types: CardTypes::new([CardType::Instant]),

            spell_effects: vec![
                Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::creature())),
                Effect::gain_life(2),
            ],
            text_box: "Sorin's Thirst deals 2 damage to target creature and you gain 2 life."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garruks_horde() -> CardDefinition {
    let text_box = "Trample\nPlay with the top card of your library revealed.\nYou may cast creature spells from the top of your library. (Do this only any time you could cast that creature spell. You still pay the spell's costs.)";
    CardDefinition {
        key: "m12.garruks_horde",
        scryfall_id: "563c6959-9131-40a6-97ec-12baf6fb7ca0",
        printed: PrintedCharacteristics {
            name: "Garruk's Horde".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Beast".into()],
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![
                StaticAbility::RevealLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        predicate: CardPredicate::creature(),
                        ..PlayTerms::default()
                    },
                ))),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn master_thief() -> CardDefinition {
    let text_box = "When this creature enters, gain control of target artifact for as long as you control this creature.";
    CardDefinition {
        key: "m12.master_thief",
        scryfall_id: "77c273d3-ef0f-40c6-baf5-e39279d10509",
        printed: PrintedCharacteristics {
            name: "Master Thief".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::GainControl {
                player: PlayerSelector::You,
                what: ObjectSelector::Target(TargetSpec::permanent(CardPredicate::card_type(
                    CardType::Artifact,
                ))),
                duration: EffectDuration::WhileYouControlSource,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
