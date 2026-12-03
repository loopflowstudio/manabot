//! Urza's Destiny.

use managym_state::{
    ability::{Effect, ObjectSelector, PlayerSelector, TargetSpec},
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![splinter()]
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
