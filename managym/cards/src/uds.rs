//! Urza's Destiny.

use managym_state::{
    ability::{
        Ability, CompareOp, Condition, Effect, ObjectSelector, PlayerSelector, TargetSpec,
        TriggerCondition,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![emperor_crocodile(), splinter()]
}

fn emperor_crocodile() -> CardDefinition {
    let text_box = "When you control no other creatures, sacrifice this creature.";
    CardDefinition {
        key: "uds.emperor_crocodile",
        scryfall_id: "9ccba208-1e24-45bb-a556-a3eb936efb10",
        printed: PrintedCharacteristics {
            name: "Emperor Crocodile".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Crocodile".into()],
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::State(Condition::compare(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()).count(),
                    CompareOp::Eq,
                    0,
                )),
                intervening_if: None,
                effects: vec![Effect::sacrifice_this()],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn splinter() -> CardDefinition {
    let text_box = "Exile target artifact. Search its controller's graveyard, hand, and library for all cards with the same name as that artifact and exile them. Then that player shuffles.";
    let artifact = ObjectSelector::Target(TargetSpec::Permanent {
        predicate: CardPredicate::card_type(CardType::Artifact),
    });
    CardDefinition {
        key: "uds.splinter",
        scryfall_id: "eb32175c-f2e6-460b-b4bf-dd85cac3eb4f",
        printed: PrintedCharacteristics {
            name: "Splinter".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::exile(artifact.clone()),
                Effect::SearchAndExileNamed {
                    player: PlayerSelector::TargetController,
                    named: artifact,
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
