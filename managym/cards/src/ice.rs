//! Ice Age.
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectClause, ObjectSelector, PaymentCost,
        PlayerSelector, TriggerCondition, TurnStep,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        mystic_remora(),
        pyroclasm(),
        lost_order_of_jarkeld(),
        brainstorm(),
    ]
}

fn pyroclasm() -> CardDefinition {
    let text_box = "Pyroclasm deals 2 damage to each creature.";

    CardDefinition {
        key: "ice.pyroclasm",
        scryfall_id: "88040748-ad76-4b9a-bd4e-87e5980e9816",
        printed: PrintedCharacteristics {
            name: "Pyroclasm".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::deal_damage(
                2,
                ObjectSelector::each(ObjectClause::creature()),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mystic_remora() -> CardDefinition {
    let text_box = "Cumulative upkeep {1} (At the beginning of your upkeep, put an age counter on this permanent, then sacrifice it unless you pay its upkeep cost for each age counter on it.)\nWhenever an opponent casts a noncreature spell, you may draw a card unless that player pays {4}.";
    let you_may_draw = Effect::choose_one(vec![
        vec![Effect::draw_cards(EffectValue::Fixed(1))],
        vec![],
    ]);
    CardDefinition {
        key: "ice.mystic_remora",
        scryfall_id: "58e93dff-b774-4765-b7bd-d3957e42ff4a",
        printed: PrintedCharacteristics {
            name: "Mystic Remora".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    program: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::Age, 1),
                        Effect::CumulativeUpkeep {
                            each: ManaCost::parse("{1}"),
                        },
                    ]
                    .into(),
                },
                // The caster decides whether to pay; unpaid, the caster's
                // opponent (this ability's controller, 1v1) may draw.
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::casts(
                        Actor::Opponent,
                        CardPredicate::noncreature(),
                    ),
                    program: vec![Effect::ForPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        effects: vec![Effect::OptionalPayment {
                            cost: PaymentCost::Mana(ManaCost::parse("{4}")),
                            if_paid: vec![],
                            if_declined: vec![Effect::ForPlayer {
                                player: PlayerSelector::TriggeringPlayersOpponents,
                                effects: vec![you_may_draw],
                            }],
                        }],
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn brainstorm() -> CardDefinition {
    use managym_state::{ability::LibraryEnd, zone::ZoneType};

    let put_on_top = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        CardPredicate::default(),
        1,
        EffectValue::Fixed(1),
        vec![Effect::put_in_library(
            ObjectSelector::Selected,
            LibraryEnd::Top,
        )],
        vec![],
    );
    CardDefinition {
        key: "ice.brainstorm",
        scryfall_id: "8d42d7aa-7f53-4cfc-842a-086aab2448d1",
        printed: PrintedCharacteristics {
            name: "Brainstorm".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(3)),
                put_on_top.clone(),
                put_on_top,
            ],
            text_box: "Draw three cards, then put two cards from your hand on top of your library in any order.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lost_order_of_jarkeld() -> CardDefinition {
    use managym_state::{
        ability::{BoundController, ObjectSelector},
        card::{EntryChoiceKind, ReplacementEffect, StaticAbility, StaticContinuous, StaticScope},
        effect::Modification,
    };

    let size = ObjectSelector::each_controlled_by(
        BoundController::ChosenPlayer,
        CardPredicate::creature(),
    )
    .count()
    .plus(1);
    let text_box = "As this creature enters, choose an opponent.\nLost Order of Jarkeld's power and toughness are each equal to 1 plus the number of creatures the chosen player controls.";
    CardDefinition {
        key: "ice.lost_order_of_jarkeld",
        scryfall_id: "0f8fe1e5-69d2-401f-97cb-3cc01064bad3",
        printed: PrintedCharacteristics {
            name: "Lost Order of Jarkeld".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(1),
            toughness: Some(1),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::Opponent,
                look_at_opponent_hand: false,
            }],
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: None,
                characteristic_defining: true,
                modifications: vec![Modification::SetBasePt {
                    power: Some(size.clone()),
                    toughness: Some(size),
                }],
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
