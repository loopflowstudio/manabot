//! Commander 2016.
//!
//! Partner has no rules effect outside Commander and is not modeled.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
        Per, SpellTargetFilter, TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ishai_ojutai_dragonspeaker(),
        kraum_ludevics_opus(),
        thrasios_triton_hero(),
        bruse_tarl_boorish_herder(),
        conquerors_flail(),
    ]
}

fn ishai_ojutai_dragonspeaker() -> CardDefinition {
    let text_box = "Flying\nWhenever an opponent casts a spell, put a +1/+1 counter on Ishai.\nPartner (You can have two commanders if both have partner.)";
    CardDefinition {
        key: "c16.ishai_ojutai_dragonspeaker",
        scryfall_id: "e2f04b83-da9d-4bb1-99ce-2ff78503c635",
        printed: PrintedCharacteristics {
            name: "Ishai, Ojutai Dragonspeaker".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bird".into(), "Monk".into()],
            keywords: Keywords::of(&[Keyword::Flying]),
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kraum_ludevics_opus() -> CardDefinition {
    let text_box = "Flying, haste\nWhenever an opponent casts their second spell each turn, draw a card.\nPartner (You can have two commanders if both have partner.)";
    CardDefinition {
        key: "c16.kraum_ludevics_opus",
        scryfall_id: "557fcd17-6cb3-414a-b2b1-ea9ae32e5aec",
        printed: PrintedCharacteristics {
            name: "Kraum, Ludevic's Opus".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Zombie".into(), "Horror".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    who: Actor::Opponent,
                    predicate: CardPredicate::default(),
                    nth: Some(2),
                    targets: SpellTargetFilter::Any,
                    owner: Default::default(),
                    cast_from: None,
                    cast_outside_hand: false,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thrasios_triton_hero() -> CardDefinition {
    let text_box = "{4}: Scry 1, then reveal the top card of your library. If it's a land card, put it onto the battlefield tapped. Otherwise, draw a card.\nPartner (You can have two commanders if both have partner.)";
    CardDefinition {
        key: "c16.thrasios_triton_hero",
        scryfall_id: "21e27b91-c7f1-4709-aa0d-8b5d81b22a0a",
        printed: PrintedCharacteristics {
            name: "Thrasios, Triton Hero".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![
                    Effect::Scry { count: 1 },
                    Effect::RevealLibraryTop,
                    Effect::If {
                        condition: Condition::CardsThisWayMatch(CardPredicate {
                            card_types_any: vec![CardType::Land],
                            ..Default::default()
                        }),
                        then: vec![Effect::Move {
                            what: ObjectSelector::LibraryTop(Box::new(1.into())),
                            to: ZoneType::Battlefield,
                            with_counter: None,
                            entry_modifications: vec![],
                            unrevealed: false,
                            face_down: false,
                            library_end: None,
                            tapped: true,
                            transformed: false,
                            attacking: false,
                            under: None,
                            linked: None,
                            attacking_player: None,
                            attach_to: None,
                        }],
                        otherwise: vec![Effect::draw_cards(EffectValue::Fixed(1))],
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

fn bruse_tarl_boorish_herder() -> CardDefinition {
    let text_box = "Whenever Bruse Tarl enters or attacks, target creature you control gains double strike and lifelink until end of turn.\nPartner (You can have two commanders if both have partner.)";
    CardDefinition {
        key: "c16.bruse_tarl_boorish_herder",
        scryfall_id: "125b552b-45ea-4e0b-94a9-8131c97a04c0",
        printed: PrintedCharacteristics {
            name: "Bruse Tarl, Boorish Herder".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::DoubleStrike,
                        Keyword::Lifelink,
                    ])),
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn conquerors_flail() -> CardDefinition {
    let text_box = "Equipped creature gets +1/+1 for each color among permanents you control.\nAs long as this Equipment is attached to a creature, your opponents can't cast spells during your turn.\nEquip {2}";
    let colors = ObjectSelector::each_you_control(CardPredicate::default())
        .property(ObjectProperty::Colors, Aggregate::Distinct);
    CardDefinition {
        key: "c16.conquerors_flail",
        scryfall_id: "1644f535-9281-4a88-8fac-916bc0021d1d",
        printed: PrintedCharacteristics {
            name: "Conqueror's Flail".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::ModifyPt {
                        power: colors.clone(),
                        toughness: colors,
                    }],
                ),
                StaticAbility::PlayerHas {
                    who: Actor::Opponent,
                    modification: Box::new(Modification::CantCast(Box::default())),
                    condition: Some(Condition::AllOf(vec![
                        Condition::attached_matches(CardPredicate::creature()),
                        Condition::YourTurn,
                    ])),
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
