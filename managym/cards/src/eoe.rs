//! Edge of Eternities cards. Station is an activated ability whose cost taps
//! another creature and whose effect reads that creature's power from the
//! activation's receipt; a Spacecraft's "N+" lines are static abilities
//! conditioned on its charge counters.
use managym_state::cost_modification::{CostModification, CostSubject};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerSelector, TargetSpec, TriggerCondition,
        TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        CombatRule, Keyword, Keywords, PrintedCharacteristics, StaticAbility, StaticKeywordGrant,
        StaticScope, StaticTypeGrant,
    },
    effect::Modification,
    mana::ManaCost,
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        plasma_bolt(),
        bygone_colossus(),
        lumen_class_frigate(),
        virulent_silencer(),
        the_dominion_bracelet(),
        unravel(),
        tapestry_warden(),
    ]
}

fn lumen_class_frigate() -> CardDefinition {
    let text_box = "Station (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 12+.)\n2+ | Other creatures you control get +1/+1.\n12+ | Flying, lifelink";
    let charged = |count| {
        Some(Condition::at_least(
            ObjectSelector::This.property(
                ObjectProperty::Counters(CounterKind::Charge),
                Aggregate::Sum,
            ),
            count,
        ))
    };
    CardDefinition {
        key: "eoe.lumen_class_frigate",
        scryfall_id: "0cc59b5a-65fa-47cc-8ac7-b7c3f533a782",
        printed: PrintedCharacteristics {
            name: "Lumen-Class Frigate".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            power: Some(3),
            toughness: Some(5),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::other_you_control(CardPredicate::creature()),
                    charged(2),
                    vec![Modification::pump(1, 1)],
                ),
                StaticAbility::TypeGrant(StaticTypeGrant {
                    scope: StaticScope::This,
                    types: vec![CardType::Creature],
                    subtypes: Vec::new(),
                    condition: charged(12),
                }),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: charged(12),
                    keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::station()],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::Charge,
                    EffectValue::StationAmount,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn virulent_silencer() -> CardDefinition {
    CardDefinition {
        key: "eoe.virulent_silencer",
        scryfall_id: "4120fcfc-3547-4774-a15d-b9cccac04e76",
        printed: PrintedCharacteristics {
            name: "Virulent Silencer".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Assassin".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate {
                        none_of: vec![CardPredicate::token()],
                        card_types_any: vec![CardType::Artifact],
                        ..CardPredicate::creature()
                    }),
                    to: Some(Actor::Opponent),
                    per: Per::Object,
                },
                program: vec![Effect::GivePlayerCounters {
                    player: PlayerSelector::EachOpponent,
                    kind: CounterKind::Poison,
                    count: 2,
                }].into(),
            }],
            text_box: "Whenever a nontoken artifact creature you control deals combat damage to a player, that player gets two poison counters. (A player with ten or more poison counters loses the game.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_dominion_bracelet() -> CardDefinition {
    use managym_state::ability::{PlayerControlDuration, TargetSpec};
    let text_box = r#"Equipped creature gets +1/+1 and has "{15}, Exile The Dominion Bracelet: You control target opponent during their next turn. This ability costs {X} less to activate, where X is this creature's power. Activate only as a sorcery." (You see all cards that player could see and make all decisions for them.)
Equip {1}"#;
    CardDefinition {
        key: "eoe.the_dominion_bracelet",
        scryfall_id: "f5360880-2849-45d6-b1aa-08c7e01083af",
        printed: PrintedCharacteristics {
            name: "The Dominion Bracelet".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 1)],
                ),
                StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                    restrictions: ActivationRestrictions::sorcery(),
                    mana_cost: ManaCost::parse("{15}"),
                    cost_modifications: vec![CostModification::reduce(
                        CostSubject::This,
                        ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    )],
                    costs: vec![PaymentCost::grantor(How::Exiled)],
                    effects: vec![Effect::ControlPlayer {
                        what: ObjectSelector::Target(TargetSpec::opponent()),
                        duration: PlayerControlDuration::NextTurn,
                    }],
                    ..Default::default()
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unravel() -> CardDefinition {
    let text_box = "Counter target spell. If the amount of mana spent to cast that spell was less than its mana value, you draw a card.";
    let that_spell = || Box::new(ObjectSelector::Target(TargetSpec::spell()));
    CardDefinition {
        key: "eoe.unravel",
        scryfall_id: "e8978214-c853-453d-872d-af56bdaaa3d7",
        printed: PrintedCharacteristics {
            name: "Unravel".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            // Both amounts are the countered spell's as it last existed on
            // the stack (CR 608.2h).
            spell_effects: vec![
                Effect::Counter {
                    what: ObjectSelector::Target(TargetSpec::spell()),
                    exile_if: None,
                },
                Effect::If {
                    condition: Condition::compare(
                        that_spell().property(ObjectProperty::ManaSpent, Aggregate::Sum),
                        CompareOp::Lt,
                        that_spell().property(ObjectProperty::ManaValue, Aggregate::Sum),
                    ),
                    then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    otherwise: vec![],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bygone_colossus() -> CardDefinition {
    use managym_state::permission::{PlayScope, StaticPlay};
    use managym_state::zone::ZoneType;
    CardDefinition {
        key: "eoe.bygone_colossus",
        scryfall_id: "4bb8f2ef-4398-4a07-9130-5005356a3b4a",
        printed: PrintedCharacteristics {
            name: "Bygone Colossus".into(),
            mana_cost: Some(ManaCost::parse("{9}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Giant".into()],
            power: Some(9),
            toughness: Some(9),
            statics: vec![StaticAbility::PlayPermission(std::sync::Arc::new(StaticPlay::warp(
                PlayScope::ThisCard(ZoneType::Hand),
                ManaCost::parse("{3}"),
            )))],
            text_box: "Warp {3} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn plasma_bolt() -> CardDefinition {
    let text_box = "Plasma Bolt deals 2 damage to any target.\nVoid — Plasma Bolt deals 3 damage instead if a nonland permanent left the battlefield this turn or a spell was warped this turn.";
    let target = || ObjectSelector::Target(TargetSpec::any_target());
    CardDefinition {
        key: "eoe.plasma_bolt",
        scryfall_id: "a1a1834b-76c2-4496-b8c5-18b69ab34c4c",
        printed: PrintedCharacteristics {
            name: "Plasma Bolt".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::If {
                condition: Condition::AnyOf(vec![
                    Condition::PermanentLeftThisTurn {
                        who: Actor::AnyPlayer,
                        nonland: true,
                    },
                    Condition::WarpedThisTurn {
                        who: Actor::AnyPlayer,
                    },
                ]),
                then: vec![Effect::deal_damage(3, target())],
                otherwise: vec![Effect::deal_damage(2, target())],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tapestry_warden() -> CardDefinition {
    CardDefinition {
        key: "eoe.tapestry_warden",
        scryfall_id: "7cbbab6c-43ae-4e50-97ce-532a3316591a",
        printed: PrintedCharacteristics {
            name: "Tapestry Warden".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: [CombatRule::AssignDamageWithToughnessWhenGreater, CombatRule::StationWithToughnessWhenGreater]
                .map(|rule| StaticAbility::CombatRule {
                    scope: StaticScope::you_control(CardPredicate::creature()),
                    rule,
                    condition: None,
                })
                .into(),
            text_box: "Vigilance\nEach creature you control with toughness greater than its power assigns combat damage equal to its toughness rather than its power.\nEach creature you control with toughness greater than its power stations permanents using its toughness rather than its power.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
