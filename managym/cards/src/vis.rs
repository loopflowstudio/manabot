//! Visions.
use managym_state::{
    ability::{
        Ability, Effect, EffectValue, ObjectSelector, PlayerSelector, TargetSpec, TriggerCondition,
        TriggerSubject,
    },
    card::{CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics},
    effect::{EffectDuration, Modification},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![man_o_war(), prosperity(), emerald_charm()]
}

fn emerald_charm() -> CardDefinition {
    let permanent = ObjectSelector::Target(TargetSpec::Permanent {
        predicate: CardPredicate::default(),
    });
    let non_aura = ObjectSelector::Target(TargetSpec::Permanent {
        predicate: CardPredicate {
            not_subtypes: vec!["Aura".into()],
            ..CardPredicate::card_type(CardType::Enchantment)
        },
    });
    CardDefinition {
        key: "vis.emerald_charm",
        scryfall_id: "e9c9199b-61b3-4794-878b-f065058f50f3",
        printed: PrintedCharacteristics {
            name: "Emerald Charm".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::Untap { what: permanent }],
                    vec![Effect::Destroy { what: non_aura }],
                    vec![Effect::ApplyContinuous {
                        affected: ObjectSelector::Target(TargetSpec::Creature),
                        modification: Modification::LoseKeywords(Keywords::of(&[Keyword::Flying])),
                        duration: EffectDuration::EndOfTurn,
                    }],
                ],
            }],
            text_box: "Choose one —\n• Untap target permanent.\n• Destroy target non-Aura enchantment.\n• Target creature loses flying until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn man_o_war() -> CardDefinition {
    let text_box = "When this creature enters, return target creature to its owner's hand.";

    CardDefinition {
        key: "vis.man_o_war",
        scryfall_id: "4dbf9bf9-75cd-4b25-a3a1-43b7e029700b",
        printed: PrintedCharacteristics {
            name: "Man-o'-War".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::Creature,
                ))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn prosperity() -> CardDefinition {
    let text_box = "Each player draws X cards.";
    CardDefinition {
        key: "vis.prosperity",
        scryfall_id: "3fa5e806-3cf2-4241-b45d-a05d2b715efd",
        printed: PrintedCharacteristics {
            name: "Prosperity".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::DrawCards {
                    count: EffectValue::X,
                },
                Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::DrawCards {
                        count: EffectValue::X,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
