//! Command-zone abilities granted by planeswalker ultimates (CR 114).
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Effect, ObjectProperty, ObjectSelector, PlayerSelector,
        TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        EmblemDefinition, Keyword, Keywords, PrintedCharacteristics, StaticAbility,
        StaticContinuous, StaticScope,
    },
    effect::Modification,
    mana::Color,
    predicate::CardPredicate,
};
use std::sync::OnceLock;

pub fn emblem_catalog() -> &'static [EmblemDefinition] {
    static EMBLEMS: OnceLock<Vec<EmblemDefinition>> = OnceLock::new();
    EMBLEMS.get_or_init(|| {
        vec![
            cast_trigger(
                "emblem.chandra_chill_of_compliance",
                "Emblem — Chandra, Chill of Compliance",
                "Whenever you cast a spell, draw a card.",
                Actor::You,
                Effect::draw_cards(1.into()),
            ),
            anthem(
                "emblem.ajani_resolute",
                "Emblem — Ajani Resolute",
                "Creatures you control get +2/+2.",
                &[],
            ),
            cast_trigger(
                "emblem.chandra_torch_of_defiance",
                "Emblem — Chandra, Torch of Defiance",
                "Whenever you cast a spell, this emblem deals 5 damage to any target.",
                Actor::You,
                Effect::deal_damage(5, ObjectSelector::Target(TargetSpec::any_target())),
            ),
            chandra_dressed_to_kill(),
            sephiroth(),
            cast_trigger(
                "emblem.kaito_cunning_infiltrator",
                "Emblem — Kaito, Cunning Infiltrator",
                "Whenever a player casts a spell, you create a 2/1 blue Ninja creature token.",
                Actor::AnyPlayer,
                Effect::create_tokens("token.ninja_2_1_u", 1),
            ),
            anthem(
                "emblem.vivien_reid",
                "Emblem — Vivien Reid",
                "Creatures you control get +2/+2 and have vigilance, trample, and indestructible.",
                &[
                    Keyword::Vigilance,
                    Keyword::Trample,
                    Keyword::Indestructible,
                ],
            ),
        ]
    })
}

fn anthem(
    key: &'static str,
    label: &'static str,
    text: &str,
    keywords: &[Keyword],
) -> EmblemDefinition {
    let mut modifications = vec![Modification::ModifyPt {
        power: 2.into(),
        toughness: 2.into(),
    }];
    if !keywords.is_empty() {
        modifications.push(Modification::AddKeywords(Keywords::of(keywords)));
    }
    EmblemDefinition {
        key,
        label,
        printed: PrintedCharacteristics {
            text_box: text.into(),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::you_control(CardPredicate::creature()),
                condition: None,
                characteristic_defining: false,
                modifications,
            })],
            ..Default::default()
        },
    }
}

fn cast_trigger(
    key: &'static str,
    label: &'static str,
    text: &str,
    who: Actor,
    effect: Effect,
) -> EmblemDefinition {
    EmblemDefinition {
        key,
        label,
        printed: PrintedCharacteristics {
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(who, CardPredicate::default()),
                intervening_if: None,
                program: vec![effect].into(),
            }],
            ..Default::default()
        },
    }
}

fn sephiroth() -> EmblemDefinition {
    let opponent = TargetSpec::opponent();
    EmblemDefinition {
        key: "emblem.sephiroth",
        label: "Emblem — Sephiroth, One-Winged Angel",
        printed: PrintedCharacteristics {
            text_box: "Whenever a creature dies, target opponent loses 1 life and you gain 1 life."
                .into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::any(CardPredicate::creature())),
                intervening_if: None,
                program: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::Target(Box::new(opponent)),
                        amount: 1.into(),
                    },
                    Effect::gain_life(1),
                ]
                .into(),
            }],
            ..Default::default()
        },
    }
}

/// "Whenever you cast a red spell, this emblem deals X damage to any target,
/// where X is the amount of mana spent to cast that spell" (CR 601.2h).
fn chandra_dressed_to_kill() -> EmblemDefinition {
    EmblemDefinition {
        key: "emblem.chandra_dressed_to_kill",
        label: "Emblem — Chandra, Dressed to Kill",
        printed: PrintedCharacteristics {
            text_box: "Whenever you cast a red spell, this emblem deals X damage to any target, where X is the amount of mana spent to cast that spell.".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate {
                        colors_any: vec![Color::Red],
                        ..Default::default()
                    },
                ),
                intervening_if: None,
                program: vec![Effect::deal_damage(
                    ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum),
                    ObjectSelector::Target(TargetSpec::any_target()),
                )].into(),
            }],
            ..Default::default()
        },
    }
}
