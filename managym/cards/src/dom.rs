//! Dominaria.
use std::sync::Arc;

use managym_state::ability::{Actor, EffectValue, ObjectClause};
use managym_state::permission::{PlayLimit, PlayScope, PlayTerms, StaticPlay};
use managym_state::zone::ZoneType;
use managym_state::{
    ability::{
        Ability, Condition, Effect, ObjectSelector, TargetRequirement, TargetSpec, TriggerSubject,
    },
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, Restriction, SourceQuality, StaticAbility, StaticRestriction,
        StaticScope,
    },
    effect::Modification,
    mana::{Color, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        tempest_djinn(),
        danitha_capashen_paragon(),
        traxos_scourge_of_kroog(),
        tetsuko_umezawa_fugitive(),
        knight_of_malice(),
        knight_of_grace(),
        adamant_will(),
        ghitu_lavarunner(),
        grow_from_the_ashes(),
        lyra_dawnbringer(),
        tatyova_benthic_druid(),
        run_amok(),
        muldrotha(),
        yargle_glutton_of_urborg(),
    ]
}

fn grow_from_the_ashes() -> CardDefinition {
    let text_box = "Kicker {2} (You may pay an additional {2} as you cast this spell.)\nSearch your library for a basic land card, put it onto the battlefield, then shuffle. If this spell was kicked, instead search your library for two basic land cards, put them onto the battlefield, then shuffle.";
    let search = |count: i32| {
        vec![Effect::search_library(
            CardPredicate::basic_land(),
            count.into(),
            vec![Effect::put_onto_battlefield(
                ObjectSelector::Selected,
                false,
            )],
        )]
    };
    CardDefinition {
        key: "dom.grow_from_the_ashes",
        scryfall_id: "51d4d1c2-671c-498c-a232-7d076e3dc3bb",
        printed: PrintedCharacteristics {
            name: "Grow from the Ashes".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::kicker(ManaCost::parse("{2}"))],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: search(2),
                otherwise: search(1),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn run_amok() -> CardDefinition {
    let text_box = "Target attacking creature gets +3/+3 and gains trample until end of turn.";
    let attacking = || {
        TargetSpec::permanent(CardPredicate {
            attacking: true,
            ..CardPredicate::creature()
        })
    };
    CardDefinition {
        key: "dom.run_amok",
        scryfall_id: "d3f2aa2c-deec-4927-a2d6-f5dce5967e26",
        printed: PrintedCharacteristics {
            name: "Run Amok".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(attacking()),
                3,
                3,
                Keyword::Trample,
            ),
            targeting: vec![TargetRequirement::one(attacking())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tatyova_benthic_druid() -> CardDefinition {
    CardDefinition {
        key: "dom.tatyova_benthic_druid",
        scryfall_id: "93657aaa-7a0f-49ad-b026-6f79b3bd6768",
        printed: PrintedCharacteristics {
            name: "Tatyova, Benthic Druid".into(),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Merfolk".into(), "Druid".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{3}{G}{U}")),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::gain_life(1), Effect::draw_cards(1.into())],
            )],
            text_box:
                "Landfall — Whenever a land you control enters, you gain 1 life and draw a card."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lyra_dawnbringer() -> CardDefinition {
    let text_box = "Flying\nFirst strike (This creature deals combat damage before creatures without first strike.)\nLifelink (Damage dealt by this creature also causes you to gain that much life.)\nOther Angels you control get +1/+1 and have lifelink.";
    CardDefinition {
        key: "dom.lyra_dawnbringer",
        scryfall_id: "93be6799-7b9d-44d4-84dc-2961692b5a85",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Angel")),
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                ],
            )],
            name: "Lyra Dawnbringer".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Angel".into()],
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink, Keyword::FirstStrike]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ghitu_lavarunner() -> CardDefinition {
    let text_box = "As long as there are two or more instant and/or sorcery cards in your graveyard, this creature gets +1/+0 and has haste. (It can attack and {T} as soon as it comes under your control.)";
    CardDefinition {
        key: "dom.ghitu_lavarunner",
        scryfall_id: "c448ba82-a502-459f-9ebc-fc9e85674e6c",
        printed: PrintedCharacteristics {
            name: "Ghitu Lavarunner".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(2),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::graveyard(Actor::You, CardPredicate::instant_or_sorcery())
                        .count(),
                    2,
                )),
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn adamant_will() -> CardDefinition {
    let text_box = "Target creature gets +2/+2 and gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)";
    CardDefinition {
        key: "dom.adamant_will",
        scryfall_id: "3dfb8817-ca3c-44ba-92f2-e9d6294cd25d",
        printed: PrintedCharacteristics {
            name: "Adamant Will".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                2,
                2,
                Keyword::Indestructible,
            ),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn muldrotha() -> CardDefinition {
    let text_box = "During each of your turns, you may play a land and cast a permanent spell of each permanent type from your graveyard. (If a card has multiple permanent types, choose one as you play it.)";
    CardDefinition {
        key: "dom.muldrotha_the_gravetide",
        scryfall_id: "c654737d-34ac-42ff-ae27-3a3bbb930fc1",
        printed: PrintedCharacteristics {
            name: "Muldrotha, the Gravetide".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elemental".into(), "Avatar".into()],
            power: Some(6),
            toughness: Some(6),
            statics: vec![managym_state::card::StaticAbility::PlayPermission(
                Arc::new(StaticPlay {
                    limit: PlayLimit::OncePerPermanentTypeEachTurn,
                    ..StaticPlay::new(
                        PlayScope::Zone {
                            zone: ZoneType::Graveyard,
                            owner: Actor::You,
                        },
                        PlayTerms {
                            play_lands: true,
                            own_turn_only: true,
                            ..PlayTerms::default()
                        },
                    )
                }),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn knight_of_grace() -> CardDefinition {
    let text_box = "First strike (This creature deals combat damage before creatures without first strike.)\nHexproof from black (This creature can't be the target of black spells or abilities your opponents control.)\nThis creature gets +1/+0 as long as any player controls a black permanent.";
    CardDefinition {
        key: "dom.knight_of_grace",
        scryfall_id: "7bbbddc0-f8b3-4255-bd82-d50f829ca009",
        printed: PrintedCharacteristics {
            name: "Knight of Grace".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            statics: vec![
                StaticAbility::HexproofFrom(SourceQuality::Color(Color::Black)),
                StaticAbility::continuous(
                    StaticScope::This,
                    Some(Condition::at_least(
                        ObjectSelector::each(ObjectClause::permanent(CardPredicate {
                            colors_any: vec![Color::Black],
                            ..Default::default()
                        }))
                        .count(),
                        1,
                    )),
                    vec![Modification::pump(1, 0)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn knight_of_malice() -> CardDefinition {
    let text_box = "First strike (This creature deals combat damage before creatures without first strike.)\nHexproof from white (This creature can't be the target of white spells or abilities your opponents control.)\nThis creature gets +1/+0 as long as any player controls a white permanent.";
    CardDefinition {
        key: "dom.knight_of_malice",
        scryfall_id: "b45266f0-eb4f-4a06-bc64-8c2d774b4cc5",
        printed: PrintedCharacteristics {
            name: "Knight of Malice".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            statics: vec![
                StaticAbility::HexproofFrom(SourceQuality::Color(Color::White)),
                StaticAbility::continuous(
                    StaticScope::This,
                    Some(Condition::at_least(
                        ObjectSelector::each(ObjectClause::permanent(CardPredicate {
                            colors_any: vec![Color::White],
                            ..Default::default()
                        }))
                        .count(),
                        1,
                    )),
                    vec![Modification::pump(1, 0)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tempest_djinn() -> CardDefinition {
    let text_box = "Flying\nThis creature gets +1/+0 for each basic Island you control.";
    CardDefinition {
        key: "dom.tempest_djinn",
        scryfall_id: "3acc883b-3aea-4d0b-ae0f-00d4a08c47c1",
        printed: PrintedCharacteristics {
            name: "Tempest Djinn".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Djinn".into()],
            power: Some(0),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Island".into()),
                        ..CardPredicate::basic_land()
                    })
                    .count(),
                    toughness: EffectValue::Fixed(0),
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn yargle_glutton_of_urborg() -> CardDefinition {
    CardDefinition {
        key: "dom.yargle_glutton_of_urborg",
        scryfall_id: "645cfc1b-76f2-4823-9fb0-03cb009f8b32",
        printed: PrintedCharacteristics {
            name: "Yargle, Glutton of Urborg".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Frog".into(), "Spirit".into()],
            power: Some(9),
            toughness: Some(3),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tetsuko_umezawa_fugitive() -> CardDefinition {
    CardDefinition {
        key: "dom.tetsuko_umezawa_fugitive",
        scryfall_id: "16185c50-f7b8-4cea-a129-dfad8e9df781",
        printed: PrintedCharacteristics {
            name: "Tetsuko Umezawa, Fugitive".into(),
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(1),
            toughness: Some(3),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::you_control(CardPredicate {
                    any_of: vec![
                        CardPredicate {
                            max_power: Some(1),
                            ..Default::default()
                        },
                        CardPredicate {
                            max_toughness: Some(1),
                            ..Default::default()
                        },
                    ],
                    ..CardPredicate::creature()
                }),
                kind: Restriction::CantBeBlocked,
                unless: None,
            })],
            text_box: "Creatures you control with power or toughness 1 or less can't be blocked."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn danitha_capashen_paragon() -> CardDefinition {
    use managym_state::cost_modification::{CostModification, CostSubject};
    let text_box = "First strike, vigilance, lifelink\nAura and Equipment spells you cast cost {1} less to cast.";
    CardDefinition {
        key: "dom.danitha_capashen_paragon",
        scryfall_id: "b2a2b53c-0bf2-4d3d-91c2-57a484ae4f6b",
        printed: PrintedCharacteristics {
            name: "Danitha Capashen, Paragon".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike, Keyword::Vigilance, Keyword::Lifelink]),
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate {
                    subtypes_any: vec!["Aura".into(), "Equipment".into()],
                    ..Default::default()
                }),
                1,
            )
            .into()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn traxos_scourge_of_kroog() -> CardDefinition {
    use managym_state::{ability::TriggerCondition, card::ReplacementEffect};
    let text_box = "Trample\nTraxos, Scourge of Kroog enters tapped and doesn't untap during your untap step.\nWhenever you cast a historic spell, untap Traxos. (Artifacts, legendaries, and Sagas are historic.)";
    let historic = CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate {
                supertype: Some("Legendary".into()),
                ..Default::default()
            },
            CardPredicate::subtype("Saga"),
        ],
        ..Default::default()
    };
    CardDefinition {
        key: "dom.traxos_scourge_of_kroog",
        scryfall_id: "dab80216-3df7-4e4f-8732-16dd6cac6bcf",
        printed: PrintedCharacteristics {
            name: "Traxos, Scourge of Kroog".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Construct".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, historic),
                intervening_if: None,
                program: vec![Effect::untap(ObjectSelector::This)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
