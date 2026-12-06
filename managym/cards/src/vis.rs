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
    let permanent = ObjectSelector::Target(TargetSpec::permanent(CardPredicate::default()));
    let non_aura = ObjectSelector::Target(TargetSpec::permanent(
        CardPredicate::card_type(CardType::Enchantment).and_not(CardPredicate::subtype("Aura")),
    ));
    CardDefinition {
        key: "vis.emerald_charm",
        scryfall_id: "e9c9199b-61b3-4794-878b-f065058f50f3",
        printed: PrintedCharacteristics {
            name: "Emerald Charm".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::Untap { what: permanent }],
                vec![Effect::Destroy { what: non_aura }],
                vec![Effect::ApplyContinuous {
                    affected: ObjectSelector::Target(TargetSpec::creature()),
                    modification: Modification::LoseKeywords(Keywords::of(&[Keyword::Flying])),
                    duration: EffectDuration::EndOfTurn,
                }],
            ])],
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
                    per: managym_state::ability::Per::Object,
                },
                program: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::creature(),
                ))]
                .into(),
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
                Effect::draw_cards(EffectValue::X),
                Effect::DrawCards {
                    who: PlayerSelector::EachOpponent,
                    count: EffectValue::X,
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
