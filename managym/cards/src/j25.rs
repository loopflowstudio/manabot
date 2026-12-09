//! Foundations Jumpstart.
use managym_state::{
    ability::{
        Ability, Actor, CopyTargets, Effect, ObjectSelector, SpellTargetFilter,
        SpellTargetQuantifier, TriggerCondition, TriggerSubject,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![frontline_heroism()]
}

fn frontline_heroism() -> CardDefinition {
    let soldier = Effect::create_tokens("token.soldier_haste", 1);
    CardDefinition {
        key: "j25.frontline_heroism",
        scryfall_id: "e78eda51-255a-4421-9b6f-025a432e9df9",
        printed: PrintedCharacteristics {
            name: "Frontline Heroism".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::when_enters(TriggerSubject::This, vec![soldier.clone()]),
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        owner: Default::default(),
                        who: Actor::You,
                        predicate: CardPredicate::default(),
                        nth: None,
                        targets: SpellTargetFilter::Matches {
                            quantifier: SpellTargetQuantifier::Only,
                            player: None,
                            permanent: Some(TriggerSubject::you_control(CardPredicate::creature())),
                        },
                        cast_from: None,
                        cast_outside_hand: false,
                    },
                    intervening_if: None,
                    program: vec![
                        soldier,
                        Effect::CopySpell {
                            what: ObjectSelector::Triggering,
                            exceptions: Vec::new(),
                            targets: CopyTargets::Set(ObjectSelector::CreatedThisWay),
                        },
                    ].into(),
                },
            ],
            text_box: "When this enchantment enters, create a 1/1 red Soldier creature token with haste.\nWhenever you cast a spell that targets only a single creature you control, create a 1/1 red Soldier creature token with haste, then copy that spell. The copy targets that token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
