//! Innistrad: Midnight Hunt.
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue, ObjectSelector, PaymentCost,
        PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnCount,
        TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes,
        EntryUnless, Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, SacrificeCost,
        StaticAbility, StaticScope,
    },
    effect::{CopyException, Modification},
    mana::{Color, Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        cathar_commando(),
        consider(),
        croaking_counterpart(),
        eaten_alive(),
        join_the_dance(),
        stromkirk_bloodthief(),
        bloodtithe_collector(),
        slow_land(
            "mid.deserted_beach",
            "38367ee5-154b-44cb-8974-422038d039df",
            "Deserted Beach",
            ["W", "U"],
        ),
        slow_land(
            "mid.haunted_ridge",
            "b200e822-be36-4e59-bd0e-9d0188a68df8",
            "Haunted Ridge",
            ["B", "R"],
        ),
        slow_land(
            "mid.overgrown_farmland",
            "84a76e0f-49fc-4087-8859-98f4a4deacdf",
            "Overgrown Farmland",
            ["G", "W"],
        ),
        slow_land(
            "mid.rockfall_vale",
            "eaff0a1e-b65a-422f-8f9f-65fac037047d",
            "Rockfall Vale",
            ["R", "G"],
        ),
        slow_land(
            "mid.shipwreck_marsh",
            "7579824a-6e46-442b-95ff-03fea4adbba6",
            "Shipwreck Marsh",
            ["U", "B"],
        ),
        search_party_captain(),
        bramble_armor(),
    ]
}

fn croaking_counterpart() -> CardDefinition {
    let target = TargetSpec::Permanent {
        predicate: CardPredicate::creature().and_not(CardPredicate::subtype("Frog")),
    };
    CardDefinition {
        key: "mid.croaking_counterpart",
        scryfall_id: "9847b22f-6660-4654-91a9-e0adb8606bab",
        printed: PrintedCharacteristics {
            name: "Croaking Counterpart".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::Target(target),
                tapped_and_attacking: false,
                exceptions: vec![
                    CopyException::SetCreatureTypes(vec!["Frog".into()]),
                    CopyException::SetColors([Color::Green].into_iter().collect()),
                    CopyException::SetBasePt {
                        power: Some(1.into()),
                        toughness: Some(1.into()),
                    },
                ],
            }],
            statics: vec![StaticAbility::Flashback { mana: ManaCost::parse("{3}{G}{U}"), extra: Vec::new() }],
            text_box: "Create a token that's a copy of target non-Frog creature, except it's a 1/1 green Frog.\nFlashback {3}{G}{U} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "if an opponent lost life this turn" (CR 603.4): any loss, damage included.
fn opponent_lost_life() -> Option<Condition> {
    Some(Condition::this_turn_at_least(
        PlayerSelector::EachOpponent,
        TurnCount::LifeLost,
        1,
    ))
}

fn stromkirk_bloodthief() -> CardDefinition {
    let text_box = "At the beginning of your end step, if an opponent lost life this turn, put a +1/+1 counter on target Vampire you control.";
    let vampire = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::subtype("Vampire"),
    };
    CardDefinition {
        key: "mid.stromkirk_bloodthief",
        scryfall_id: "fa819123-bf13-44ea-9a6e-06c8ab023e44",
        printed: PrintedCharacteristics {
            name: "Stromkirk Bloodthief".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: opponent_lost_life(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(vampire.clone()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(vampire),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloodtithe_collector() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, if an opponent lost life this turn, each opponent discards a card.";
    CardDefinition {
        key: "mid.bloodtithe_collector",
        scryfall_id: "57d5e536-7774-4949-8127-727ae4d8fc80",
        printed: PrintedCharacteristics {
            name: "Bloodtithe Collector".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Noble".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: opponent_lost_life(),
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::discard()],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn consider() -> CardDefinition {
    let text_box = "Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\nDraw a card.";
    CardDefinition {
        key: "mid.consider",
        scryfall_id: "a211d505-4d40-4914-a9da-220770d6ddbc",
        printed: PrintedCharacteristics {
            name: "Consider".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::Surveil { count: 1 },
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn join_the_dance() -> CardDefinition {
    let text_box = "Create two 1/1 white Human creature tokens.\nFlashback {3}{G}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    CardDefinition {
        key: "mid.join_the_dance",
        scryfall_id: "56b30a99-601b-40b9-b012-30fa4be5fd3c",
        printed: PrintedCharacteristics {
            name: "Join the Dance".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::create_tokens("token.human", 2)],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{3}{G}{W}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cathar_commando() -> CardDefinition {
    let text_box = "Flash\n{1}, Sacrifice this creature: Destroy target artifact or enchantment.";
    let artifact_or_enchantment = CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    };
    CardDefinition {
        key: "mid.cathar_commando",
        scryfall_id: "98cbc1c2-b76e-4da3-aa43-00e10b2ce532",
        printed: PrintedCharacteristics {
            name: "Cathar Commando".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::Permanent {
                        predicate: artifact_or_enchantment,
                    },
                ))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn eaten_alive() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, sacrifice a creature or pay {3}{B}.\nExile target creature or planeswalker.";
    CardDefinition {
        key: "mid.eaten_alive",
        scryfall_id: "e7975a3c-570a-4bff-a60d-d274f758b93f",
        printed: PrintedCharacteristics {
            name: "Eaten Alive".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::creature(),
                    another: false,
                }),
                PaymentCost::Mana(ManaCost::parse("{3}{B}")),
            ]))],
            spell_effects: vec![Effect::exile(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                        ..Default::default()
                    },
                },
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn slow_land(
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
                EntryUnless::Condition(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 2,
                    predicate: CardPredicate::card_type(CardType::Land),
                }),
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

fn search_party_captain() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast for each creature you attacked with this turn.\nWhen this creature enters, draw a card.";
    CardDefinition {
        key: "mid.search_party_captain",
        scryfall_id: "cb9006c1-2e6f-4bca-a1c4-3cf2a8b6e964",
        printed: PrintedCharacteristics {
            name: "Search Party Captain".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::CostsLess {
                amount: EffectValue::CreaturesAttackedThisTurn,
                condition: None,
            }],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bramble_armor() -> CardDefinition {
    let text_box = "When this Equipment enters, attach it to target creature you control.\nEquipped creature gets +2/+1.\nEquip {4} ({4}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "mid.bramble_armor",
        scryfall_id: "621b58aa-c809-4baf-b2c8-3a46969598d7",
        printed: PrintedCharacteristics {
            name: "Bramble Armor".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::AttachSourceTo {
                what: ObjectSelector::Target(TargetSpec::CreatureYouControl),
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{4}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(2, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
