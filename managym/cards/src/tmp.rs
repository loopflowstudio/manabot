//! Tempest.
use managym_state::{
    ability::{Ability, Effect, ObjectSelector, PaymentCost, TargetSpec, TriggerSubject},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope, Keyword,
        PrintedCharacteristics, ReplacementEffect, SacrificeCost,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        goblin_bombardment(),
        overrun(),
        rolling_thunder(),
        lobotomy(),
        unstable_shapeshifter(),
        root_maze(),
    ]
}

fn goblin_bombardment() -> CardDefinition {
    CardDefinition {
        key: "tmp.goblin_bombardment",
        scryfall_id: "179e954f-1d90-4ef4-b800-25845cc338e2",
        printed: PrintedCharacteristics {
            name: "Goblin Bombardment".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::creature(),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::any_target()),
                )],
                ..Default::default()
            }],
            text_box: "Sacrifice a creature: This enchantment deals 1 damage to any target.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unstable_shapeshifter() -> CardDefinition {
    CardDefinition {
        key: "tmp.unstable_shapeshifter",
        scryfall_id: "84e8cbd4-f49d-420d-a027-3be64ca58989",
        printed: PrintedCharacteristics {
            name: "Unstable Shapeshifter".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(0),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another(CardPredicate::creature()),
                vec![Effect::BecomeCopy {
                    what: ObjectSelector::This,
                    of: ObjectSelector::Triggering,
                    exceptions: vec![],
                    retain_ability: true,
                    duration: None,
                }],
            )],
            text_box: "Whenever another creature enters, this creature becomes a copy of that creature, except it has this ability.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
fn overrun() -> CardDefinition {
    let text_box = "Creatures you control get +3/+3 and gain trample until end of turn. (Each of those creatures can deal excess combat damage to the player or planeswalker it's attacking.)";
    CardDefinition {
        key: "tmp.overrun",
        scryfall_id: "0ad7a961-d3a1-471a-8472-8407d1057de0",
        printed: PrintedCharacteristics {
            name: "Overrun".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                3,
                3,
                Keyword::Trample,
            ),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rolling_thunder() -> CardDefinition {
    use managym_state::{
        ability::{EffectValue, TargetRequirement, TargetSpec},
        card::CardTypes,
    };

    CardDefinition {
        key: "tmp.rolling_thunder",
        scryfall_id: "0bb07402-d526-4938-89a3-9174d5b5a4de",
        printed: PrintedCharacteristics {
            name: "Rolling Thunder".into(),
            mana_cost: Some(ManaCost::parse("{X}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 0,
                    max: TargetRequirement::ANY_NUMBER,
                    division: Some(EffectValue::X),
                    ..TargetRequirement::one(TargetSpec::any_target())
                },
                effects: vec![Effect::deal_damage(
                    EffectValue::TargetDivision,
                    ObjectSelector::Targets(TargetSpec::any_target()),
                )],
            }],
            text_box:
                "Rolling Thunder deals X damage divided as you choose among any number of targets."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lobotomy() -> CardDefinition {
    use managym_state::{
        ability::{EffectValue, PlayerSelector, TargetSpec},
        zone::ZoneType,
    };

    let text_box = "Target player reveals their hand, then you choose a card other than a basic land card from it. Search that player's graveyard, hand, and library for all cards with the same name as the chosen card and exile them. Then that player shuffles.";
    let hand = ObjectSelector::ZoneOf {
        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
        zone: ZoneType::Hand,
    };
    let search = Effect::SearchAndExileNamed {
        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
        named: ObjectSelector::Selected,
    };
    CardDefinition {
        key: "tmp.lobotomy",
        scryfall_id: "ee7ba92d-d327-4b1c-be40-708c5abb27df",
        printed: PrintedCharacteristics {
            name: "Lobotomy".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Reveal { what: hand.clone() },
                Effect::select_cards(
                    hand,
                    CardPredicate {
                        any_of: vec![CardPredicate::nonland(), CardPredicate::nonbasic()],
                        ..Default::default()
                    },
                    1,
                    EffectValue::Fixed(1),
                    vec![search.clone()],
                    vec![search],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn root_maze() -> CardDefinition {
    let text_box = "Artifacts and lands enter tapped.";
    CardDefinition {
        key: "tmp.root_maze",
        scryfall_id: "99a12b74-f191-4362-81ab-77590ae5e68f",
        printed: PrintedCharacteristics {
            name: "Root Maze".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::EntersTapped {
                on: EntryScope::all(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Land],
                    ..Default::default()
                }),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
