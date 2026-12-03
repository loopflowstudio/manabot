//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
        EffectValue, ObjectProperty, ObjectSelector, Per, PlayerSelector, Scope, TargetRequirement,
        TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        CardDefinition, CardType, CardTypes, EntryCopyScope, GraveyardMover, Keyword, Keywords,
        PrintedCharacteristics, Redirect, ReplacementEffect, StaticAbility, StaticScope,
    },
    effect::{CopyException, Modification},
    mana::{Color, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        distracting_geist(),
        drogskol_infantry(),
        kindly_ancestor(),
        twinblade_geist(),
        binding_geist(),
        lantern_bearer(),
        mirrorhall_mimic(),
        mischievous_catgeist(),
        dorothea_vengeful_victim(),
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

// Disturb ------------------------------------------------------------------

const DISTURB_REMINDER: &str =
    "(You may cast this card from your graveyard transformed for its disturb cost.)";

/// A disturb front face's printed line: "Disturb {cost} (reminder)".
fn disturb_line(cost: &str) -> String {
    format!("Disturb {cost} {DISTURB_REMINDER}")
}

/// The back face of a disturb card (CR 702.146): an "Enchant creature" Aura
/// with a color indicator, exiled instead of put into a graveyard from
/// anywhere. `rules` is the text between the enchant and exile lines.
fn disturbed_aura(
    name: &str,
    colors: &[Color],
    statics: Vec<StaticAbility>,
    abilities: Vec<Ability>,
    rules: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Enchantment]),
        subtypes: vec!["Aura".into()],
        color_override: Some(colors.iter().copied().collect()),
        spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
        statics,
        abilities,
        replacement_effects: vec![ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            to: Redirect::Exile,
        }],
        text_box: format!(
            "Enchant creature\n{rules}\nIf {name} would be put into a graveyard from anywhere, exile it instead."
        ),
        ..Default::default()
    }
}

/// "Enchanted creature [gets/has] ...": one continuous effect on the
/// enchanted creature.
fn enchanted(modifications: Vec<Modification<EffectValue>>) -> Vec<StaticAbility> {
    vec![StaticAbility::continuous(
        StaticScope::Attached,
        None,
        modifications,
    )]
}

/// A front-face Spirit creature with disturb.
fn disturb_spirit(
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    disturb: &str,
    rest: PrintedCharacteristics,
) -> PrintedCharacteristics {
    let mut statics = rest.statics;
    statics.push(StaticAbility::Disturb(ManaCost::parse(disturb)));
    let rules = if rest.text_box.is_empty() {
        disturb_line(disturb)
    } else {
        format!("{}\n{}", rest.text_box, disturb_line(disturb))
    };
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([CardType::Creature]),
        subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
        power: Some(power),
        toughness: Some(toughness),
        statics,
        text_box: rules,
        ..rest
    }
}

/// "Whenever this creature attacks, tap target creature defending player
/// controls." In a two-player game the defending player is the attacking
/// creature's controller's opponent (CR 506.2).
fn attacks_tap_defender() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            effects: vec![Effect::tap(ObjectSelector::Target(
                TargetSpec::CreatureOpponentControls,
            ))],
        }],
    }
}

fn distracting_geist() -> CardDefinition {
    let trigger = "Whenever this creature attacks, tap target creature defending player controls.";
    CardDefinition {
        key: "vow.distracting_geist",
        scryfall_id: "a7fc0939-6286-44de-a727-c83bfd3fa752",
        printed: disturb_spirit(
            "Distracting Geist",
            "{2}{W}",
            &["Spirit"],
            (2, 1),
            "{4}{W}",
            PrintedCharacteristics {
                abilities: vec![attacks_tap_defender()],
                text_box: trigger.into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Clever Distraction",
            &[Color::White],
            enchanted(vec![Modification::GrantTriggered(Box::new(
                attacks_tap_defender(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

fn drogskol_infantry() -> CardDefinition {
    CardDefinition {
        key: "vow.drogskol_infantry",
        scryfall_id: "f88e269e-ff3d-4775-8520-5b7a6dddf23d",
        printed: disturb_spirit(
            "Drogskol Infantry",
            "{1}{W}",
            &["Spirit", "Soldier"],
            (2, 2),
            "{3}{W}",
            PrintedCharacteristics::default(),
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Drogskol Armaments",
            &[Color::White],
            enchanted(vec![Modification::pump(2, 2)]),
            vec![],
            "Enchanted creature gets +2/+2.",
        ))),
        ..Default::default()
    }
}

fn kindly_ancestor() -> CardDefinition {
    CardDefinition {
        key: "vow.kindly_ancestor",
        scryfall_id: "25193485-7f41-4b05-9a69-4c112679f97c",
        printed: disturb_spirit(
            "Kindly Ancestor",
            "{2}{W}",
            &["Spirit"],
            (2, 3),
            "{1}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Lifelink]),
                text_box: "Lifelink".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Ancestor's Embrace",
            &[Color::White],
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Lifelink,
            ]))]),
            vec![],
            "Enchanted creature has lifelink.",
        ))),
        ..Default::default()
    }
}

fn twinblade_geist() -> CardDefinition {
    CardDefinition {
        key: "vow.twinblade_geist",
        scryfall_id: "f1deb24b-3d8f-4251-a901-85eeb891f26f",
        printed: disturb_spirit(
            "Twinblade Geist",
            "{1}{W}",
            &["Spirit", "Warrior"],
            (1, 1),
            "{2}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::DoubleStrike]),
                text_box: "Double strike".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Twinblade Invocation",
            &[Color::White],
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::DoubleStrike,
            ]))]),
            vec![],
            "Enchanted creature has double strike.",
        ))),
        ..Default::default()
    }
}

fn binding_geist() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::CreatureOpponentControls);
    CardDefinition {
        key: "vow.binding_geist",
        scryfall_id: "730e4629-dc54-415d-9493-88885788ca19",
        printed: disturb_spirit(
            "Binding Geist",
            "{2}{U}",
            &["Spirit"],
            (3, 1),
            "{1}{U}",
            PrintedCharacteristics {
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::CreatureOpponentControls),
                        effects: vec![Effect::until_end_of_turn(
                            target(),
                            Modification::pump(-2, 0),
                        )],
                    }],
                }],
                text_box: "Whenever this creature attacks, target creature an opponent controls gets -2/-0 until end of turn.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Spectral Binding",
            &[Color::Blue],
            enchanted(vec![Modification::pump(-2, 0)]),
            vec![],
            "Enchanted creature gets -2/-0.",
        ))),
        ..Default::default()
    }
}

fn lantern_bearer() -> CardDefinition {
    CardDefinition {
        key: "vow.lantern_bearer",
        scryfall_id: "a4d3652a-6774-4b16-aa8b-cb11d72ec7aa",
        printed: disturb_spirit(
            "Lantern Bearer",
            "{U}",
            &["Spirit"],
            (1, 1),
            "{2}{U}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Flying]),
                text_box: "Flying".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Lanterns' Lift",
            &[Color::Blue],
            enchanted(vec![
                Modification::pump(1, 1),
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            ]),
            vec![],
            "Enchanted creature gets +1/+1 and has flying.",
        ))),
        ..Default::default()
    }
}

fn mirrorhall_mimic() -> CardDefinition {
    let spirit = || vec![CopyException::AddSubtypes(vec!["Spirit".into()])];
    CardDefinition {
        key: "vow.mirrorhall_mimic",
        scryfall_id: "823ad188-bd56-476d-9853-bed90bfad582",
        printed: disturb_spirit(
            "Mirrorhall Mimic",
            "{3}{U}",
            &["Spirit"],
            (0, 0),
            "{3}{U}{U}",
            PrintedCharacteristics {
                replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                    on: EntryCopyScope::This {
                        scope: Scope::Battlefield,
                        predicate: CardPredicate::creature(),
                    },
                    exceptions: spirit(),
                    additional_counters: None,
                }],
                text_box: "You may have this creature enter as a copy of any creature on the battlefield, except it's a Spirit in addition to its other types.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Ghastly Mimicry",
            &[Color::Blue],
            vec![],
            vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                effects: vec![Effect::CreateTokenCopy {
                    count: EffectValue::Fixed(1),
                    of: ObjectSelector::Attached,
                    exceptions: vec![CopyException::AddSubtypes(vec!["Spirit".into()])],
                }],
            }],
            "At the beginning of your upkeep, create a token that's a copy of enchanted creature, except it's a Spirit in addition to its other types.",
        ))),
        ..Default::default()
    }
}

/// "Whenever this creature deals combat damage to a player, draw a card."
fn combat_damage_draws() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
    }
}

fn mischievous_catgeist() -> CardDefinition {
    let trigger = "Whenever this creature deals combat damage to a player, draw a card.";
    CardDefinition {
        key: "vow.mischievous_catgeist",
        scryfall_id: "a3ff628a-ef8e-45c4-84e7-a33ec28f025a",
        printed: disturb_spirit(
            "Mischievous Catgeist",
            "{1}{U}",
            &["Cat", "Spirit"],
            (1, 1),
            "{2}{U}",
            PrintedCharacteristics {
                abilities: vec![combat_damage_draws()],
                text_box: trigger.into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Catlike Curiosity",
            &[Color::Blue],
            enchanted(vec![Modification::GrantTriggered(Box::new(
                combat_damage_draws(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

/// "Sacrifice [what] at end of combat": a delayed trigger at the beginning
/// of this turn's end of combat step (CR 511.2) for the remembered object.
fn sacrifice_at_end_of_combat(remember: ObjectSelector) -> Effect {
    Effect::CreateDelayedTrigger {
        remember: Some(remember),
        event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::EndOfCombat,
            Actor::AnyPlayer,
        ))),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        effects: vec![Effect::Sacrifice {
            who: PlayerSelector::You,
            what: ObjectSelector::Remembered,
            optional: false,
        }],
    }
}

fn dorothea_vengeful_victim() -> CardDefinition {
    let retribution = Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        effects: vec![
            Effect::CreateToken {
                token: "token.spirit_4_4_w_flying".into(),
                count: EffectValue::Fixed(1),
                tapped_and_attacking: true,
                tapped: false,
            },
            sacrifice_at_end_of_combat(ObjectSelector::CreatedThisWay),
        ],
    };
    CardDefinition {
        key: "vow.dorothea_vengeful_victim",
        scryfall_id: "8c927707-abb5-4a9d-ac53-25df182d6e9b",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..disturb_spirit(
                "Dorothea, Vengeful Victim",
                "{W}{U}",
                &["Spirit"],
                (4, 4),
                "{1}{W}{U}",
                PrintedCharacteristics {
                    keywords: Keywords::of(&[Keyword::Flying]),
                    abilities: vec![Ability::Triggered {
                        condition: TriggerCondition::AnyOf(vec![
                            TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                            TriggerCondition::Blocks {
                                subject: TriggerSubject::This,
                                attacker: None,
                            },
                        ]),
                        intervening_if: None,
                        effects: vec![sacrifice_at_end_of_combat(ObjectSelector::This)],
                    }],
                    text_box: "Flying\nWhen Dorothea attacks or blocks, sacrifice it at end of combat.".into(),
                    ..Default::default()
                },
            )
        },
        back_face: Some(Box::new(disturbed_aura(
            "Dorothea's Retribution",
            &[Color::White, Color::Blue],
            enchanted(vec![Modification::GrantTriggered(Box::new(retribution))]),
            vec![],
            "Enchanted creature has \"Whenever this creature attacks, create a 4/4 white Spirit creature token with flying that's tapped and attacking. Sacrifice that token at end of combat.\"",
        ))),
        ..Default::default()
    }
}
