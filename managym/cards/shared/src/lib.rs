//! Printed objects and printed shapes used in more than one set file.

use managym_state::{
    ability::{
        Ability, Effect, ObjectSelector, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, InsetSpell,
        PrintedCharacteristics, ReplacementEffect,
    },
    mana::{Mana, ManaCost},
};

/// A Gate of the ten-card cycle: enters tapped and taps for either of its
/// guild's two colors. The Gatecrash five are filed in `gtc.rs`.
pub fn guildgate(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Gate".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A Temple of the ten-card cycle: enters tapped, scries 1 on entering and
/// taps for either of two colors. The other five are filed in `bng.rs` and
/// `jou.rs`.
pub fn temple(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\nWhen this land enters, scry 1. (Look at the top card of your library. You may put that card on the bottom.)\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Scry { count: 1 }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Lightning Bolt's printed characteristics, also used as a prepared inset.
pub fn lightning_bolt_printed() -> PrintedCharacteristics {
    let text_box = "Lightning Bolt deals 3 damage to any target.";

    PrintedCharacteristics {
        name: "Lightning Bolt".into(),
        mana_cost: Some(ManaCost::parse("{R}")),
        types: CardTypes::new([CardType::Instant]),
        spell_effects: vec![Effect::deal_damage(
            3,
            ObjectSelector::Target(TargetSpec::AnyTarget),
        )],
        targeting: vec![TargetRequirement::one(TargetSpec::AnyTarget)],
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// Printed creature characteristics with a prepared inset spell.
pub fn enters_prepared(spell: PrintedCharacteristics) -> PrintedCharacteristics {
    PrintedCharacteristics {
        types: CardTypes::new([CardType::Creature]),
        replacement_effects: vec![ReplacementEffect::EntersPrepared],
        inset: Some(InsetSpell::Prepared(spell.into())),
        ..Default::default()
    }
}
