use managym_state::cost_modification::{CostChange, CostModification, CostSubject};
use managym_state::{
    ability::{
        Ability, Actor, Effect, LibraryEnd, ObjectSelector, TriggerCondition, TriggerSubject,
    },
    card::{CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![vile_entomber(), tireless_provisioner(), carth_the_lion()]
}

fn tireless_provisioner() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, create a Food token or a Treasure token. (Food is an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\" Treasure is an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";

    CardDefinition {
        key: "mh2.tireless_provisioner",
        scryfall_id: "5c5be54d-660e-42ab-b5ea-5e1cf3bad0bc",
        printed: PrintedCharacteristics {
            name: "Tireless Provisioner".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Scout".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                },
                effects: vec![Effect::choose_one(vec![
                    vec![Effect::create_tokens("token.food", 1)],
                    vec![Effect::create_tokens("token.treasure", 1)],
                ])],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vile_entomber() -> CardDefinition {
    let text_box = "Deathtouch (Any amount of damage this deals to a creature is enough to destroy it.)\nWhen this creature enters, search your library for a card, put that card into your graveyard, then shuffle.";
    CardDefinition {
        key: "mh2.vile_entomber",
        scryfall_id: "d890ae71-da2b-44fa-8cfa-9c3016c9f696",
        printed: PrintedCharacteristics {
            name: "Vile Entomber".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::search_for_card(ZoneType::Graveyard)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn carth_the_lion() -> CardDefinition {
    use managym_state::card::StaticAbility;
    let planeswalker = CardPredicate::card_type(CardType::Planeswalker);
    let text_box = "Whenever Carth enters or a planeswalker you control dies, look at the top seven cards of your library. You may reveal a planeswalker card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.\nPlaneswalkers' loyalty abilities you activate cost an additional [+1] to activate.";
    CardDefinition {
        key: "mh2.carth_the_lion",
        scryfall_id: "e09e9b65-ff0e-4efe-b96a-ede69c96e2ea",
        printed: PrintedCharacteristics {
            name: "Carth the Lion".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(5),
            statics: vec![StaticAbility::CostModification(std::sync::Arc::new(
                CostModification {
                    subject: CostSubject::Activated {
                        source: planeswalker.clone(),
                        equip: false,
                    },
                    who: Actor::You,
                    target: None,
                    condition: None,
                    change: CostChange::Loyalty(1),
                },
            ))],
            abilities: [
                TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                TriggerCondition::dies(TriggerSubject::you_control(planeswalker.clone())),
            ]
            .into_iter()
            .map(|condition| Ability::Triggered {
                condition,
                intervening_if: None,
                effects: vec![Effect::look_at_top(
                    7,
                    planeswalker.clone(),
                    0,
                    1,
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                    LibraryEnd::BottomRandom,
                )],
            })
            .collect(),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
