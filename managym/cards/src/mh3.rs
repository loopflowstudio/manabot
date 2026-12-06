use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectClause, ObjectSelector, StackAbilityKind,
        TargetSpec, TriggerCondition, TurnStep,
    },
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, EntryChoiceKind, GraveyardMover,
        PrintedCharacteristics, Redirect, ReplacementEffect, StaticAbility,
    },
    effect::{MaxHandSize, Modification},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![necrodominance(), consign_to_memory()]
}

fn consign_to_memory() -> CardDefinition {
    let text_box = "Replicate {1} (When you cast this spell, copy it for each time you paid its replicate cost. You may choose new targets for the copies.)\nCounter target triggered ability or colorless spell.";
    CardDefinition {
        key: "mh3.consign_to_memory",
        scryfall_id: "bc95af55-d1dd-4fe6-adb0-3ad6db20d986",
        printed: PrintedCharacteristics {
            name: "Consign to Memory".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Replicate(ManaCost::parse("{1}"))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec {
                    objects: ObjectClause::spell_matching(CardPredicate::colorless()),
                    ..TargetSpec::ability_matching(StackAbilityKind::Triggered)
                }),
                exile_if: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn necrodominance() -> CardDefinition {
    let text_box = "Skip your draw step.\nAt the beginning of your end step, you may pay any amount of life. If you do, draw that many cards.\nYour maximum hand size is five.\nIf a card or token would be put into your graveyard from anywhere, exile it instead.";
    CardDefinition {
        key: "mh3.necrodominance",
        scryfall_id: "ffc0109c-f939-4424-820e-d6e60cacd794",
        printed: PrintedCharacteristics {
            name: "Necrodominance".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![
                StaticAbility::SkipStep(TurnStep::Draw),
                StaticAbility::controller_has(Modification::MaxHandSize(MaxHandSize::Set(5))),
            ],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                program: vec![Effect::ChooseValue {
                    kind: EntryChoiceKind::LifeToPay,
                    effects: vec![Effect::draw_cards(EffectValue::ChosenNumber)],
                }]
                .into(),
            }],
            replacement_effects: vec![ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::cards_or_tokens_owned_by(Actor::You),
                to: Redirect::Exile,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
