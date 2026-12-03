//! Tempest.
use managym_state::{
    ability::{Effect, ObjectSelector, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword,
        PrintedCharacteristics, SacrificeCost,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![goblin_bombardment(), overrun(), rolling_thunder()]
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
                sacrifice: Some(SacrificeCost {
                    predicate: CardPredicate::creature(),
                    another: false,
                    or_mana: None,
                }),
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::AnyTarget),
                )],
                ..Default::default()
            }],
            text_box: "Sacrifice a creature: This enchantment deals 1 damage to any target.".into(),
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
                    ..TargetRequirement::one(TargetSpec::AnyTarget)
                },
                effects: vec![Effect::deal_damage(
                    EffectValue::TargetDivision,
                    ObjectSelector::Targets(TargetSpec::AnyTarget),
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
