//! Mirage.

use managym_state::{
    ability::{Effect, TargetSpec},
    card::{
        CardDefinition, CardType, CardTypes, PrintedCharacteristics, Restriction, StaticAbility,
        StaticRestriction, StaticScope,
    },
    mana::ManaCost,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![pacifism(), maro(), gravebane_zombie()]
}

fn pacifism() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature can't attack or block.";
    CardDefinition {
        key: "mir.pacifism",
        scryfall_id: "c891df1b-bae6-4d6d-85ee-42901c149f98",
        printed: PrintedCharacteristics {
            name: "Pacifism".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::CantAttackOrBlock,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn maro() -> CardDefinition {
    use managym_state::{
        card::{LayerCount, LayerValue},
        effect::Modification,
    };

    CardDefinition {
        key: "mir.maro",
        scryfall_id: "bcfec2de-cff3-4015-9a43-a58be525a2da",
        printed: PrintedCharacteristics {
            name: "Maro".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into()],
            power: Some(0),
            toughness: Some(0),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(LayerValue::count(LayerCount::CardsInHand)),
                toughness: Some(LayerValue::count(LayerCount::CardsInHand)),
            }])],
            text_box:
                "Maro's power and toughness are each equal to the number of cards in your hand."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gravebane_zombie() -> CardDefinition {
    use managym_state::{
        ability::LibraryEnd,
        card::{GraveyardMover, Redirect, ReplacementEffect},
    };

    CardDefinition {
        key: "mir.gravebane_zombie",
        scryfall_id: "6e16f8bc-3200-4a0a-b298-c7e7b4e8376c",
        printed: PrintedCharacteristics {
            name: "Gravebane Zombie".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into()],
            power: Some(3),
            toughness: Some(2),
            replacement_effects: vec![ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::ThisPermanent,
                to: Redirect::OwnerLibrary {
                    end: Some(LibraryEnd::Top),
                    reveal: false,
                },
            }],
            text_box: "If this creature would die, put it on top of its owner's library instead."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
