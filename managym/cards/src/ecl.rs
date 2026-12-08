//! Lorwyn Eclipsed.
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue,
        ObjectSelector, PaymentCost, PlayerSelector, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics,
    },
    effect::Modification,
    mana::ManaCost,
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        appeal_to_eirdu(),
        blighted_blackthorn(),
        gutsplitter_gang(),
        dream_seizer(),
        scuzzback_scrounger(),
        sting_slinger(),
        cinder_strike(),
        bogslithers_embrace(),
        wild_unraveling(),
        chaos_spewer(),
    ]
}

fn appeal_to_eirdu() -> CardDefinition {
    let text_box = "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nOne or two target creatures each get +2/+1 until end of turn.";
    CardDefinition {
        key: "ecl.appeal_to_eirdu",
        scryfall_id: "68ce9752-21f9-48e9-bf48-7f76f1cecbc5",
        printed: PrintedCharacteristics {
            name: "Appeal to Eirdu".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Convoke],
            spell_effects: vec![Effect::ForEachTarget {
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::pump(2, 1),
                )],
            }],
            targeting: vec![TargetRequirement {
                max: 2,
                ..TargetRequirement::one(TargetSpec::creature())
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Blight N" as an instruction: the resolving player chooses a creature they
/// control and puts N -1/-1 counters on it (CR 701.68a).
fn blight(count: i32) -> Effect {
    Effect::PutCounters {
        on: ObjectSelector::chosen(CardPredicate::creature()),
        kind: CounterKind::MinusOneMinusOne,
        amount: EffectValue::Fixed(count),
    }
}

/// "You may blight N. If you do, [effects]."
fn may_blight(count: u16, if_paid: Vec<Effect>, if_declined: Vec<Effect>) -> Effect {
    Effect::OptionalPayment {
        cost: PaymentCost::Blight(count),
        if_paid,
        if_declined,
    }
}

fn first_main_trigger(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
        intervening_if: None,
        program: program.into(),
    }
}

fn blighted_blackthorn() -> CardDefinition {
    let text_box = "Whenever this creature enters or attacks, you may blight 2. If you do, you draw a card and lose 1 life. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.blighted_blackthorn",
        scryfall_id: "3515531a-45d6-4fe0-96a3-7ca1ce545068",
        printed: PrintedCharacteristics {
            name: "Blighted Blackthorn".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Treefolk".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(7),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    },
                    TriggerCondition::attacks(TriggerSubject::This, managym_state::ability::Per::Object),
                ]),
                intervening_if: None,
                program: vec![may_blight(
                    2,
                    vec![
                        Effect::draw_cards(EffectValue::Fixed(1)),
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: EffectValue::Fixed(1),
                        },
                    ],
                    vec![],
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gutsplitter_gang() -> CardDefinition {
    let text_box = "At the beginning of your first main phase, you may blight 2. If you don't, you lose 3 life. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.gutsplitter_gang",
        scryfall_id: "9ff74349-693d-4373-a194-9796316dd1f1",
        printed: PrintedCharacteristics {
            name: "Gutsplitter Gang".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Berserker".into()],
            power: Some(6),
            toughness: Some(6),
            abilities: vec![first_main_trigger(vec![may_blight(
                2,
                vec![],
                vec![Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(3),
                }],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dream_seizer() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you may blight 1. If you do, each opponent discards a card. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.dream_seizer",
        scryfall_id: "3573f425-9251-4c17-9619-15278ce5d8fb",
        printed: PrintedCharacteristics {
            name: "Dream Seizer".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Faerie".into(), "Rogue".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![may_blight(
                1,
                vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::discard()],
                }],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scuzzback_scrounger() -> CardDefinition {
    let text_box = "At the beginning of your first main phase, you may blight 1. If you do, create a Treasure token. (To blight 1, put a -1/-1 counter on a creature you control. A Treasure token is an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    CardDefinition {
        key: "ecl.scuzzback_scrounger",
        scryfall_id: "0ea4a895-19c0-47af-ad9c-5db88ea9ae05",
        printed: PrintedCharacteristics {
            name: "Scuzzback Scrounger".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![first_main_trigger(vec![may_blight(
                1,
                vec![Effect::create_tokens("token.treasure", 1)],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sting_slinger() -> CardDefinition {
    let text_box = "{1}{R}, {T}, Blight 1: This creature deals 2 damage to each opponent. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.sting_slinger",
        scryfall_id: "386c5f73-fb8f-46c8-ad45-56e2c19b7d1f",
        printed: PrintedCharacteristics {
            name: "Sting-Slinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Blight(1)],
                effects: vec![Effect::DealDamageToPlayer {
                    by: Some(ObjectSelector::This),
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(2),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cinder_strike() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may blight 1. (You may put a -1/-1 counter on a creature you control.)\nCinder Strike deals 2 damage to target creature. It deals 4 damage to that creature instead if this spell's additional cost was paid.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "ecl.cinder_strike",
        scryfall_id: "6fb6faa4-236c-4cae-9140-0981c44d2392",
        printed: PrintedCharacteristics {
            name: "Cinder Strike".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Kicker(PaymentCost::Blight(1))],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![Effect::deal_damage(4, target())],
                otherwise: vec![Effect::deal_damage(2, target())],
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bogslithers_embrace() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, blight 1 or pay {3}. (To blight 1, put a -1/-1 counter on a creature you control.)\nExile target creature.";
    CardDefinition {
        key: "ecl.bogslithers_embrace",
        scryfall_id: "4beca2e7-9c6d-493b-b15f-69e483a8dfff",
        printed: PrintedCharacteristics {
            name: "Bogslither's Embrace".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Blight(1),
                PaymentCost::Mana(ManaCost::parse("{3}")),
            ]))],
            spell_effects: vec![Effect::exile(ObjectSelector::Target(TargetSpec::creature()))],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wild_unraveling() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, blight 2 or pay {1}. (To blight 2, put two -1/-1 counters on a creature you control.)\nCounter target spell.";
    CardDefinition {
        key: "ecl.wild_unraveling",
        scryfall_id: "01522fec-9136-4fa6-91a3-370a8bb08b42",
        printed: PrintedCharacteristics {
            name: "Wild Unraveling".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Blight(2),
                PaymentCost::Mana(ManaCost::parse("{1}")),
            ]))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chaos_spewer() -> CardDefinition {
    let text_box = "When this creature enters, you may pay {2}. If you don't, blight 2. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.chaos_spewer",
        scryfall_id: "b5918fa5-1d13-447b-8838-633b6b61e791",
        printed: PrintedCharacteristics {
            name: "Chaos Spewer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warlock".into()],
            power: Some(5),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                if_paid: vec![],
                if_declined: vec![blight(2)],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
