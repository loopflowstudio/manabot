//! Betrayers of Kamigawa.
use managym_state::{
    ability::{
        Ability, Effect, ObjectSelector, PaymentCost, Per, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope,
        PrintedCharacteristics, ReplacementEffect,
    },
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![orb_of_dreams(), umezawas_jitte()]
}

fn orb_of_dreams() -> CardDefinition {
    let text_box = "Permanents enter tapped.";
    CardDefinition {
        key: "bok.orb_of_dreams",
        scryfall_id: "5fbe52a3-f85e-4b3a-a345-413b64d69c49",
        printed: PrintedCharacteristics {
            name: "Orb of Dreams".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersTapped {
                on: EntryScope::all(CardPredicate::default()),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Remove a charge counter from this: Choose one" is three abilities sharing
/// the counter cost; the mode is the ability the player activates (CR 700.2).
fn umezawas_jitte() -> CardDefinition {
    let text_box = "Whenever equipped creature deals combat damage, put two charge counters on Umezawa's Jitte.\nRemove a charge counter from Umezawa's Jitte: Choose one —\n• Equipped creature gets +2/+2 until end of turn.\n• Target creature gets -1/-1 until end of turn.\n• You gain 2 life.\nEquip {2}";
    let remove_charge = || {
        vec![PaymentCost::RemoveCounters {
            from: ObjectSelector::This,
            kind: Some(CounterKind::Charge),
            count: 1,
        }]
    };
    let creature = TargetSpec::permanent(CardPredicate::creature());
    CardDefinition {
        key: "bok.umezawas_jitte",
        scryfall_id: "3b6e5956-f795-451b-bb24-56462d1ced27",
        printed: PrintedCharacteristics {
            name: "Umezawa's Jitte".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Attached,
                    to: None,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::Charge,
                    2,
                )]
                .into(),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: remove_charge(),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Attached,
                        Modification::pump(2, 2),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: remove_charge(),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(creature.clone()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(creature),
                            Modification::pump(-1, -1),
                        )],
                    }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: remove_charge(),
                    effects: vec![Effect::gain_life(2)],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::equip(ManaCost::parse("{2}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
