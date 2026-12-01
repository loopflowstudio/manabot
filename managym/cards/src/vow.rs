//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue, ObjectProperty,
        ObjectSelector, Per, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, BlockRestriction, CardDefinition, CardType,
        CardTypes, Keyword, Keywords, PrintedCharacteristics, SacrificeCost, StaticAbility,
    },
    effect::Modification,
    mana::{Color, Colors, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        falkenrath_forebear(),
        restless_bloodseeker(),
    ]
}

fn halana_and_alena_partners() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)\nFirst strike (This creature deals combat damage before creatures without first strike.)\nAt the beginning of combat on your turn, put X +1/+1 counters on another target creature you control, where X is Halana and Alena's power. That creature gains haste until end of turn.";
    CardDefinition {
        key: "vow.halana_and_alena_partners",
        scryfall_id: "608fa232-f5fe-4c58-9efe-fb780f454b19",
        printed: PrintedCharacteristics {
            name: "Halana and Alena, Partners".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Ranger".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(TargetSpec::CreatureYouControl),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn undying_malice() -> CardDefinition {
    let text_box = "Until end of turn, target creature gains \"When this creature dies, return it to the battlefield tapped under its owner's control with a +1/+1 counter on it.\"";
    CardDefinition {
        key: "vow.undying_malice",
        scryfall_id: "8eb38041-043a-4b18-9d9a-f1283684e8f1",
        printed: PrintedCharacteristics {
            name: "Undying Malice".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::Creature),
                Modification::GrantTriggered(Box::new(Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::return_to_owner(
                        ObjectSelector::This,
                        true,
                        Some(CounterKind::PlusOnePlusOne.into()),
                    )],
                })),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A Blood token (CR 111.10g): what "Blood token" names in a cost or count.
fn blood_token() -> CardPredicate {
    CardPredicate {
        subtype: Some("Blood".into()),
        token: Some(true),
        ..Default::default()
    }
}

/// "Sacrifice two Blood tokens" as an activation cost.
fn sacrifice_two_blood() -> Option<SacrificeCost> {
    Some(SacrificeCost {
        predicate: blood_token(),
        another: false,
        or_mana: None,
        count: 2,
    })
}

fn create_blood() -> Effect {
    Effect::create_tokens("token.blood", 1)
}

fn falkenrath_forebear() -> CardDefinition {
    let text_box = "Flying\nThis creature can't block.\nWhenever this creature deals combat damage to a player, create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")\n{B}, Sacrifice two Blood tokens: Return this card from your graveyard to the battlefield.";
    CardDefinition {
        key: "vow.falkenrath_forebear",
        scryfall_id: "451559d0-b62d-4757-8eb5-f6b0e240899c",
        printed: PrintedCharacteristics {
            name: "Falkenrath Forebear".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::default()),
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                effects: vec![create_blood()],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{B}"),
                sacrifice: sacrifice_two_blood(),
                effects: vec![Effect::return_to_battlefield(ObjectSelector::This, false)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn restless_bloodseeker() -> CardDefinition {
    let blood_text = "At the beginning of your end step, if you gained life this turn, create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
    let text_box = format!(
        "{blood_text}\nSacrifice two Blood tokens: Transform this creature. Activate only as a sorcery."
    );
    let back_text =
        format!("{blood_text}\n{{4}}{{B}}: Each opponent loses 2 life and you gain 2 life.");
    let end_step_blood = Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(Condition::Compare {
            left: Box::new(EffectValue::LifeGainedThisTurn(PlayerSelector::You)),
            op: CompareOp::Gt,
            right: Box::new(EffectValue::Fixed(0)),
        }),
        effects: vec![create_blood()],
    };
    CardDefinition {
        key: "vow.restless_bloodseeker",
        scryfall_id: "71f67ac0-7901-4248-9cb7-2200fb8f893e",
        printed: PrintedCharacteristics {
            name: "Restless Bloodseeker".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![end_step_blood.clone()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                sacrifice: sacrifice_two_blood(),
                sorcery_timing: true,
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            text_box,
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Bloodsoaked Reveler".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Black])),
            abilities: vec![end_step_blood],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{B}"),
                effects: vec![Effect::DrainLife {
                    amount: EffectValue::Fixed(2),
                }],
                ..Default::default()
            }],
            text_box: back_text,
            ..Default::default()
        })),
    }
}
