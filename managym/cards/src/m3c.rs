//! Modern Horizons 3 Commander.

use managym_state::{
    ability::{Ability, Actor, Effect, ObjectSelector, Per, TriggerCondition, TriggerSubject},
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![disa_the_restless()]
}

fn disa_the_restless() -> CardDefinition {
    CardDefinition {
        key: "m3c.disa_the_restless",
        scryfall_id: "c976edeb-0fa1-4647-a16c-870d8a3c30c6",
        printed: PrintedCharacteristics {
            name: "Disa the Restless".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scout".into()],
            power: Some(5),
            toughness: Some(6),

            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::PutIntoGraveyard {
                        whose: Actor::You,
                        predicate: CardPredicate {
                            subtype: Some("Lhurgoyf".into()),
                            ..CardPredicate::permanent()
                        },
                        except_from: Some(ZoneType::Battlefield), per: managym_state::ability::Per::Object, },
                    intervening_if: None,
                    program: vec![Effect::put_onto_battlefield(ObjectSelector::Triggering, false)].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Batch,
                    },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.tarmogoyf", 1)].into(),
                },
            ],
            text_box: "Whenever a Lhurgoyf permanent card is put into your graveyard from anywhere other than the battlefield, put it onto the battlefield.\nWhenever one or more creatures you control deal combat damage to a player, create a Tarmogoyf token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
