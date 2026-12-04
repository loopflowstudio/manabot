//! Eldritch Moon.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, CompareOp, Condition, Effect, EffectValue, ObjectSelector, PlayerSelector,
        TargetRequirement, TargetSpec, TriggerCondition, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        MeldResultDefinition, PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::{EffectDuration, Modification},
    mana::{Colors, Mana, ManaCost},
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        cemetery_recruitment(),
        harmless_offering(),
        imprisoned_in_the_moon(),
        mirrorwing_dragon(),
        midnight_scavengers(),
        graf_rats(),
        splendid_reclamation(),
    ]
}

fn harmless_offering() -> CardDefinition {
    let permanent = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };
    CardDefinition {
        key: "emn.harmless_offering",
        scryfall_id: "f8f3cc4f-7943-4025-b332-b40653b13014",
        printed: PrintedCharacteristics {
            name: "Harmless Offering".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Opponent),
                    effects: vec![],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(permanent.clone()),
                    effects: vec![Effect::GainControl {
                        player: PlayerSelector::TargetClause(0),
                        what: ObjectSelector::Target(permanent),
                        duration: EffectDuration::Indefinite,
                    }],
                },
            ],
            text_box: "Target opponent gains control of target permanent you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mirrorwing_dragon() -> CardDefinition {
    let text_box = "Flying\nWhenever a player casts an instant or sorcery spell that targets only this creature, that player copies that spell for each other creature they control that the spell could target. Each copy targets a different one of those creatures.";
    CardDefinition {
        key: "emn.mirrorwing_dragon",
        scryfall_id: "4b7e33a8-765b-4909-a5c6-5fe8f8774a51",
        printed: PrintedCharacteristics {
            name: "Mirrorwing Dragon".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::SpellTargetsOnlyThis {
                    predicate: CardPredicate::instant_or_sorcery(),
                },
                intervening_if: None,
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::CopySpell {
                        what: ObjectSelector::Triggering,
                        exceptions: Vec::new(),
                        targets: managym_state::ability::CopyTargets::Each(
                            ObjectSelector::each_other_you_control(CardPredicate::creature()),
                        ),
                    }],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn imprisoned_in_the_moon() -> CardDefinition {
    let text_box = "Enchant creature, land, or planeswalker\nEnchanted permanent is a colorless land with \"{T}: Add {C}\" and loses all other card types and abilities.";
    let enchantable = TargetSpec::Permanent {
        predicate: CardPredicate {
            card_types_any: vec![CardType::Creature, CardType::Land, CardType::Planeswalker],
            ..Default::default()
        },
    };
    CardDefinition {
        key: "emn.imprisoned_in_the_moon",
        scryfall_id: "7990ebba-e9f2-4ba4-a352-e26ec81d4bed",
        printed: PrintedCharacteristics {
            name: "Imprisoned in the Moon".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            // One effect across layers 4, 5 and 6; the loss precedes the grant
            // it keeps.
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::SetTypes {
                        types: vec![CardType::Land],
                        subtypes: vec![],
                    },
                    Modification::SetColors(Colors::new()),
                    Modification::LoseAllAbilities,
                    Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                        costs: vec![PaymentCost::source(How::Tapped)],
                        effects: vec![Effect::add_mana(Mana::parse("C"))],
                        ..Default::default()
                    })),
                ],
            )],
            spell_effects: vec![Effect::enchant(enchantable.clone())],
            targeting: vec![TargetRequirement::one(enchantable)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cemetery_recruitment() -> CardDefinition {
    let text_box = "Return target creature card from your graveyard to your hand. If it's a Zombie card, draw a card.";
    CardDefinition {
        key: "emn.cemetery_recruitment",
        scryfall_id: "3a23adea-9f4a-409c-a37d-323eee781273",
        printed: PrintedCharacteristics {
            name: "Cemetery Recruitment".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                    predicate: CardPredicate::creature(),
                })),
                // "it": the card this returned, as it is in the hand.
                Effect::If {
                    condition: Condition::compare(
                        EffectValue::Objects {
                            of: Box::new(ObjectSelector::Moved),
                            predicate: Some(CardPredicate {
                                subtype: Some("Zombie".into()),
                                ..Default::default()
                            }),
                            in_zone: Some(ZoneType::Hand),
                        },
                        CompareOp::Ge,
                        1,
                    ),
                    then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    otherwise: vec![],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn midnight_scavengers() -> CardDefinition {
    let text_box = "When this creature enters, you may return target creature card with mana value 3 or less from your graveyard to your hand.\n(Melds with Graf Rats.)";
    let creature = TargetSpec::GraveyardCardYouOwn {
        predicate: CardPredicate {
            max_mana_value: Some(3),
            ..CardPredicate::creature()
        },
    };
    CardDefinition {
        key: "emn.midnight_scavengers",
        scryfall_id: "5a57187c-f0ec-40de-b725-786f787b00a2",
        printed: PrintedCharacteristics {
            name: "Midnight Scavengers".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(creature.clone()),
                effects: vec![Effect::SelectCards {
                    from: ObjectSelector::Target(creature),
                    predicate: CardPredicate::default(),
                    max_mana_value: None,
                    min: 0,
                    max: 1.into(),
                    distinct_names: false,
                    may: false,
                    effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    if_declined: vec![],
                }],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn graf_rats() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, if you both own and control this creature and a creature named Midnight Scavengers, exile them, then meld them into Chittering Host.";
    CardDefinition {
        key: "emn.graf_rats",
        scryfall_id: "3dedaff6-bd69-4fe3-a301-f7ea7c2f2861",
        printed: PrintedCharacteristics {
            name: "Graf Rats".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rat".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(Condition::OwnsMeldPair {
                    partner: SCAVENGERS.into(),
                }),
                effects: vec![
                    Effect::ExileMeldPair {
                        partner: SCAVENGERS.into(),
                    },
                    Effect::MeldExiled {
                        fronts: ["Graf Rats".into(), SCAVENGERS.into()],
                        result: HOST.into(),
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

const SCAVENGERS: &str = "Midnight Scavengers";
const HOST: &str = "Chittering Host";

pub fn chittering_host() -> MeldResultDefinition {
    let text_box = "Haste\nMenace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters, other creatures you control get +1/+0 and gain menace until end of turn.";
    MeldResultDefinition {
        key: "",
        scryfall_id: "70b94f21-4f01-46f8-ad50-e2bb0b68ea33",
        printed: PrintedCharacteristics {
            name: HOST.into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Eldrazi".into(), "Horror".into()],
            power: Some(5),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Haste, Keyword::Menace]),
            abilities: vec![Ability::enters(Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::each_other_you_control(CardPredicate::creature()),
                1,
                0,
                Keyword::Menace,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
    }
}

fn splendid_reclamation() -> CardDefinition {
    CardDefinition {
        key: "emn.splendid_reclamation",
        scryfall_id: "7e17e172-3a46-4957-b711-edc53f70a284",
        printed: PrintedCharacteristics {
            name: "Splendid Reclamation".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::put_onto_battlefield(
                ObjectSelector::graveyard(Actor::You, CardPredicate::card_type(CardType::Land)),
                true,
            )],
            text_box: "Return all land cards from your graveyard to the battlefield tapped.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
