//! Conflux.
use managym_state::{
    ability::{Effect, ObjectSelector, PlayerSelector, TargetSpec},
    card::{
        CardDefinition, CardType, CardTypes, GraveyardMover, PrintedCharacteristics, Redirect,
        ReplacementEffect, SourceQuality, StaticAbility,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![path_to_exile(), progenitus()]
}

fn path_to_exile() -> CardDefinition {
    let text_box = "Exile target creature. Its controller may search their library for a basic land card, put that card onto the battlefield tapped, then shuffle.";
    CardDefinition {
        key: "con.path_to_exile",
        scryfall_id: "29b7a8b1-b98e-483a-87a4-73bd831c03d4",
        printed: PrintedCharacteristics {
            name: "Path to Exile".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::exile(ObjectSelector::Target(TargetSpec::creature())),
                // Declining leaves the library unshuffled.
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::choose_one(vec![
                        vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            1.into(),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        vec![],
                    ])],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn progenitus() -> CardDefinition {
    let text_box = "Protection from everything\nIf Progenitus would be put into a graveyard from anywhere, reveal Progenitus and shuffle it into its owner's library instead.";
    CardDefinition {
        key: "con.progenitus",
        scryfall_id: "bcc764b0-3046-4bde-b424-c0f4e1a6169b",
        printed: PrintedCharacteristics {
            name: "Progenitus".into(),
            mana_cost: Some(ManaCost::parse("{W}{W}{U}{U}{B}{B}{R}{R}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Hydra".into(), "Avatar".into()],
            power: Some(10),
            toughness: Some(10),
            replacement_effects: vec![ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::This,
                to: Redirect::OwnerLibrary {
                    end: None,
                    reveal: true,
                },
            }],
            statics: vec![StaticAbility::Protection(SourceQuality::Everything)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
