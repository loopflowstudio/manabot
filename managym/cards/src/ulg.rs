//! Urza's Legacy.
use managym_state::{
    ability::{
        Ability, Actor, DamageKind, DamageRecipientFilter, Effect, ObjectSelector, Per, TargetSpec,
        TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, ReplacementEffect, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::{Color, Mana, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![no_mercy(), rancor(), treetop_village()]
}

fn no_mercy() -> CardDefinition {
    CardDefinition {
        key: "ulg.no_mercy",
        scryfall_id: "4e2fc29c-0223-4b03-864f-eb9149abc921",
        printed: PrintedCharacteristics {
            name: "No Mercy".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Any,
                    source: TriggerSubject::any(CardPredicate::creature()),
                    to: DamageRecipientFilter::Player(Actor::You),
                    per: Per::Object,
                    min_amount: None,
                },
                intervening_if: None,
                program: vec![Effect::destroy(ObjectSelector::Triggering)].into(),
            }],
            text_box: "Whenever a creature deals damage to you, destroy it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rancor() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +2/+0 and has trample.\nWhen this Aura is put into a graveyard from the battlefield, return it to its owner's hand.";
    CardDefinition {
        key: "ulg.rancor",
        scryfall_id: "59e256c2-38df-4012-9308-ce17dd889e5f",
        printed: PrintedCharacteristics {
            name: "Rancor".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    Modification::pump(2, 0),
                ],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::return_to_hand(ObjectSelector::This)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn treetop_village() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {G}.\n{1}{G}: This land becomes a 3/3 green Ape creature with trample until end of turn. It's still a land. (It can deal excess combat damage to the player or planeswalker it's attacking.)";
    CardDefinition {
        key: "ulg.treetop_village",
        scryfall_id: "02212bd8-0c0f-4e8e-99f1-a8477476c03a",
        printed: PrintedCharacteristics {
            name: "Treetop Village".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                effects: [
                    Modification::BecomeCreature,
                    Modification::base_pt(Some(3), Some(3)),
                    Modification::AddSubtypes(vec!["Ape".into()]),
                    Modification::SetColors([Color::Green].into_iter().collect()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ]
                .into_iter()
                .map(|modification| Effect::until_end_of_turn(ObjectSelector::This, modification))
                .collect(),
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
