//! Kaldheim.
use managym_state::ability::{
    Ability, Actor, Condition, Effect, EffectValue, ObjectSelector, PaymentCost, Per,
    TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
};
use managym_state::card::{
    ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition, CardType,
    CardTypes, Keyword, Keywords, PrintedCharacteristics, Restriction, SacrificeCost,
    StaticAbility, StaticScope,
};
use managym_state::effect::{EffectDuration, Modification};
use managym_state::mana::ManaCost;
use managym_state::payment::How;
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;
use managym_state::zone::ZoneType;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        fynn_the_fangbearer(),
        immersturm_predator(),
        koma_cosmos_serpent(),
        seize_the_spoils(),
        axgard_cavalry(),
        goldvein_pick(),
        youthful_valkyrie(),
        snakeskin_veil(),
        dwarven_reinforcements(),
        rune_of_flight(),
        varragoth_bloodsky_sire(),
    ]
}

fn koma_cosmos_serpent() -> CardDefinition {
    let text_box = "This spell can't be countered.\nAt the beginning of each upkeep, create a 3/3 blue Serpent creature token named Koma's Coil.\nSacrifice another Serpent: Choose one —\n• Tap target permanent. Its activated abilities can't be activated this turn.\n• Koma gains indestructible until end of turn.";
    let target = TargetSpec::permanent(CardPredicate::default());
    // "Choose one" of an activated ability is chosen as it is activated
    // (CR 700.2a), so each mode is its own ability with the shared cost.
    let mode = |effects: Vec<Effect>| ActivatedAbilityDefinition {
        costs: vec![PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::subtype("Serpent"),
            another: true,
            attached_to_source: false,
        })],
        effects,
        ..Default::default()
    };
    CardDefinition {
        key: "khm.koma_cosmos_serpent",
        scryfall_id: "2de25ea4-284a-4c16-b823-048ff00c6a03",
        printed: PrintedCharacteristics {
            name: "Koma, Cosmos Serpent".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Serpent".into()],
            power: Some(6),
            toughness: Some(6),
            statics: vec![StaticAbility::CantBeCountered],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::AnyPlayer),
                program: vec![Effect::create_tokens("token.komas_coil", 1)].into(),
            }],
            activated_abilities: vec![
                mode(vec![
                    Effect::Tap {
                        what: ObjectSelector::Target(target.clone()),
                    },
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::Target(target),
                        modification: Modification::Restriction(Restriction::CantActivateAbilities),
                        duration: EffectDuration::EndOfTurn,
                    },
                ]),
                mode(vec![Effect::ApplyContinuous {
                    affected: ObjectSelector::This,
                    modification: Modification::AddKeywords(Keywords::of(&[
                        Keyword::Indestructible,
                    ])),
                    duration: EffectDuration::EndOfTurn,
                }]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn immersturm_predator() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature becomes tapped, exile up to one target card from a graveyard and put a +1/+1 counter on this creature.\nSacrifice another creature: This creature gains indestructible until end of turn. Tap it.";
    let card = TargetSpec::graveyard_card(CardPredicate::default());
    CardDefinition {
        key: "khm.immersturm_predator",
        scryfall_id: "0d83d2d9-b9d0-47f5-989b-f2c726401ade",
        printed: PrintedCharacteristics {
            name: "Immersturm Predator".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Dragon".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: None,
                    per: managym_state::ability::Per::Object,
                    first_this_turn: false,
                },
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, card.clone()),
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(card)),
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ],
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::creature(),
                    another: true,
                    attached_to_source: false,
                })],
                effects: vec![
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::This,
                        modification: Modification::AddKeywords(Keywords::of(&[
                            Keyword::Indestructible,
                        ])),
                        duration: EffectDuration::EndOfTurn,
                    },
                    Effect::Tap {
                        what: ObjectSelector::This,
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn seize_the_spoils() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, discard a card.\nDraw two cards and create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    CardDefinition {
        key: "khm.seize_the_spoils",
        scryfall_id: "b3b7a69c-75d2-49a6-ab56-ef608d0b0208",
        printed: PrintedCharacteristics {
            name: "Seize the Spoils".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Discard)],
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(2)),
                Effect::create_tokens("token.treasure", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fynn_the_fangbearer() -> CardDefinition {
    CardDefinition {
        key: "khm.fynn_the_fangbearer",
        scryfall_id: "7d7a8a90-13c1-4b0c-ab2e-fc8d91ccefd9",
        printed: PrintedCharacteristics {
            name: "Fynn, the Fangbearer".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::DealsCombatDamage {
                    subject: managym_state::ability::TriggerSubject::you_control(CardPredicate { keyword: Some(Keyword::Deathtouch), ..CardPredicate::creature() }),
                    to: Some(Actor::Opponent),
                    per: managym_state::ability::Per::Object,
                },
                program: vec![Effect::GivePlayerCounters {
                    player: managym_state::ability::PlayerSelector::EachOpponent,
                    kind: managym_state::permanent::CounterKind::Poison, count: 2,
                }].into(),
            }],
            text_box: "Deathtouch (Any amount of damage this deals to a creature is enough to destroy it.)\nWhenever a creature you control with deathtouch deals combat damage to a player, that player gets two poison counters. (A player with ten or more poison counters loses the game.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn snakeskin_veil() -> CardDefinition {
    let text_box = "Put a +1/+1 counter on target creature you control. It gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)";
    CardDefinition {
        key: "khm.snakeskin_veil",
        scryfall_id: "e692c208-c171-4964-9207-43c2cbc62845",
        printed: PrintedCharacteristics {
            name: "Snakeskin Veil".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn youthful_valkyrie() -> CardDefinition {
    let text_box =
        "Flying\nWhenever another Angel you control enters, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "khm.youthful_valkyrie",
        scryfall_id: "ffe93b27-f8ae-4abf-8ade-90f503f132c2",
        printed: PrintedCharacteristics {
            name: "Youthful Valkyrie".into(),
            subtypes: vec!["Angel".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Angel")),
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn goldvein_pick() -> CardDefinition {
    let text_box = "Equipped creature gets +1/+1.\nWhenever equipped creature deals combat damage to a player, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "khm.goldvein_pick",
        scryfall_id: "9bf5e4ad-a6e9-4b7c-a1ec-8246d3a3b6ca",
        printed: PrintedCharacteristics {
            name: "Goldvein Pick".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Attached,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.treasure", 1)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn axgard_cavalry() -> CardDefinition {
    let text_box =
        "{T}: Target creature gains haste until end of turn. (It can attack and {T} this turn.)";
    CardDefinition {
        key: "khm.axgard_cavalry",
        scryfall_id: "2411c341-a470-4484-9248-7c1d3ca12978",
        printed: PrintedCharacteristics {
            name: "Axgard Cavalry".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dwarf".into(), "Berserker".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dwarven_reinforcements() -> CardDefinition {
    CardDefinition {
        key: "khm.dwarven_reinforcements",
        scryfall_id: "40bcc7cb-65dd-4bc6-8606-a162fa6c65f7",
        printed: PrintedCharacteristics {
            name: "Dwarven Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Sorcery]),

            statics: vec![StaticAbility::Foretell(ManaCost::parse("{1}{R}"))],
            spell_effects: vec![Effect::create_tokens("token.dwarf_berserker", 2)],
            text_box: "Create two 2/1 red Dwarf Berserker creature tokens.\nForetell {1}{R} (During your turn, you may pay {2} and exile this card from your hand face down. Cast it on a later turn for its foretell cost.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rune_of_flight() -> CardDefinition {
    use managym_state::{
        ability::{Condition, TargetSpec},
        card::{Keyword, Keywords},
        predicate::CardPredicate,
    };

    let permanent = TargetSpec::permanent(CardPredicate::default());
    let add_flying = Modification::AddKeywords(Keywords::of(&[Keyword::Flying]));
    let equipped_has_flying =
        StaticAbility::continuous(StaticScope::Attached, None, vec![add_flying.clone()]);
    let text_box = "Enchant permanent\nWhen this Aura enters, draw a card.\nAs long as enchanted permanent is a creature, it has flying.\nAs long as enchanted permanent is an Equipment, it has \"Equipped creature has flying.\"";
    CardDefinition {
        key: "khm.rune_of_flight",
        scryfall_id: "d5c1a271-2107-462a-9d4a-9c7fbcfa8d77",
        printed: PrintedCharacteristics {
            name: "Rune of Flight".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into(), "Rune".into()],
            targeting: vec![TargetRequirement::one(permanent.clone())],
            spell_effects: vec![Effect::enchant(permanent)],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    Some(Condition::attached_matches(CardPredicate::creature())),
                    vec![add_flying],
                ),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    Some(Condition::attached_matches(CardPredicate::subtype(
                        "Equipment",
                    ))),
                    vec![Modification::GrantStatic(Box::new(equipped_has_flying))],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn varragoth_bloodsky_sire() -> CardDefinition {
    use managym_state::ability::{LibraryEnd, PlayerSelector};

    let text_box = "Deathtouch\nBoast — {1}{B}: Target player searches their library for a card, then shuffles and puts that card on top. (Activate only if this creature attacked this turn and only once each turn.)";
    let player = || PlayerSelector::Target(Box::new(TargetSpec::player()));
    CardDefinition {
        key: "khm.varragoth_bloodsky_sire",
        scryfall_id: "efa8dbf0-4e5a-452b-826f-5813e8cd9d85",
        printed: PrintedCharacteristics {
            name: "Varragoth, Bloodsky Sire".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Demon".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{B}"),
                restrictions: ActivationRestrictions {
                    once_each_turn: true,
                    condition: Some(Condition::SourceMatches(CardPredicate {
                        attacked_this_turn: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::player()),
                    effects: vec![Effect::ForPlayer {
                        player: player(),
                        effects: vec![Effect::select_cards(
                            ObjectSelector::Zone(ZoneType::Library),
                            CardPredicate::default(),
                            1,
                            EffectValue::Fixed(1),
                            vec![Effect::shuffle_and_place(
                                ObjectSelector::Selected,
                                LibraryEnd::Top,
                            )],
                            vec![Effect::ShuffleLibrary],
                        )],
                    }],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
