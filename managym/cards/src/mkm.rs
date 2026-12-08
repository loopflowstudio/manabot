//! Murders at Karlov Manor.
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue, ObjectSelector, PaymentCost,
        PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnCount,
        TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, PrintedCharacteristics,
        Restriction, StaticAbility, StaticScope,
    },
    effect::{MaxHandSize, Modification},
    mana::ManaCost,
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        make_your_move(),
        escape_tunnel(),
        proft_s_eidetic_memory(),
        warleaders_call(),
        undercity_sewers(),
    ]
}

fn proft_s_eidetic_memory() -> CardDefinition {
    let text_box = "When Proft's Eidetic Memory enters, draw a card.\nYou have no maximum hand size.\nAt the beginning of combat on your turn, if you've drawn more than one card this turn, put X +1/+1 counters on target creature you control, where X is the number of cards you've drawn this turn minus one.";

    CardDefinition {
        key: "mkm.proft_s_eidetic_memory",
        scryfall_id: "af5b29b3-974c-4200-8df8-b072c11e1600",
        printed: PrintedCharacteristics {
            name: "Proft's Eidetic Memory".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::controller_has(Modification::MaxHandSize(
                MaxHandSize::Unlimited,
            ))],
            abilities: vec![
                Ability::enters(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: Some(Condition::this_turn_at_least(
                        PlayerSelector::You,
                        TurnCount::CardsDrawn,
                        2,
                    )),
                    program: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature_you_control()),
                        CounterKind::PlusOnePlusOne,
                        EffectValue::this_turn_count(PlayerSelector::You, TurnCount::CardsDrawn)
                            .minus(1)
                            .non_negative(),
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn make_your_move() -> CardDefinition {
    CardDefinition {
        key: "mkm.make_your_move",
        scryfall_id: "73475d29-2673-4614-86d3-404232426aa8",
        printed: PrintedCharacteristics {
            name: "Make Your Move".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate {
                    any_of: vec![
                        CardPredicate {
                            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                            ..Default::default()
                        },
                        CardPredicate {
                            min_power: Some(4),
                            ..CardPredicate::creature()
                        },
                    ],
                    ..Default::default()
                }),
            ))],
            text_box: "Destroy target artifact, enchantment, or creature with power 4 or greater."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn warleaders_call() -> CardDefinition {
    let text_box = "Creatures you control get +1/+1.\nWhenever a creature you control enters, this enchantment deals 1 damage to each opponent.";
    CardDefinition {
        key: "mkm.warleaders_call",
        scryfall_id: "b3e8f8bd-1c8b-4a7c-96c4-57a247ce9ccc",
        printed: PrintedCharacteristics {
            name: "Warleader's Call".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::creature()),
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::when_enters(
                TriggerSubject::matching(Actor::You, CardPredicate::creature(), false),
                vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: None,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn escape_tunnel() -> CardDefinition {
    let small = || {
        TargetSpec::permanent(CardPredicate {
            max_power: Some(2),
            ..CardPredicate::creature()
        })
    };
    let costs = || {
        vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ]
    };
    CardDefinition {
        key: "mkm.escape_tunnel",
        scryfall_id: "93ddde4f-d35e-4128-8f43-d0eadbd715de",
        printed: PrintedCharacteristics {
            name: "Escape Tunnel".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: costs(),
                    effects: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        1.into(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: costs(),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(small()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(small()),
                            Modification::Restriction(Restriction::CantBeBlocked),
                        )],
                    }],
                    ..Default::default()
                },
            ],
            text_box: "{T}, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.\n{T}, Sacrifice this land: Target creature with power 2 or less can't be blocked this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn undercity_sewers() -> CardDefinition {
    CardDefinition {
        key: "mkm.undercity_sewers",
        scryfall_id: "2b5801fb-2026-4f25-98bc-ebb2f99684b9",
        printed: PrintedCharacteristics {
            name: "Undercity Sewers".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Island".into(), "Swamp".into()],
            replacement_effects: vec![managym_state::card::ReplacementEffect::enters_tapped()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::surveil(1)],
            )],
            text_box: "({T}: Add {U} or {B}.)\nThis land enters tapped.\nWhen this land enters, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
