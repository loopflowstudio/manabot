//! The Brothers' War.
use managym_state::card::ReplacementEffect;
use managym_state::{
    ability::{
        Ability, Actor, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue,
        ObjectSelector, PaymentCost, Per, PlayerSelector, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, CardDefinition,
        CardType, CardTypes, Keyword, Keywords, ManaAbility, PrintedCharacteristics, StaticAbility,
    },
    effect::{EffectDuration, Modification},
    mana::{Mana, ManaCost},
    payment::How,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        deadly_riposte(),
        demolition_field(),
        bushwhack(),
        cityscape_leveler(),
        giant_cindermaw(),
        goblin_firebomb(),
        obliterating_bolt(),
        loran_of_the_third_path(),
    ]
}

fn demolition_field() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{2}, {T}, Sacrifice this land: Destroy target nonbasic land an opponent controls. That land's controller may search their library for a basic land card, put it onto the battlefield, then shuffle. You may search your library for a basic land card, put it onto the battlefield, then shuffle.";
    let may_search_basic = || Effect::OptionalPayment {
        cost: PaymentCost::Mana(ManaCost::default()),
        if_paid: vec![Effect::search_library(
            CardPredicate::basic_land(),
            1.into(),
            vec![Effect::put_onto_battlefield(
                ObjectSelector::Selected,
                false,
            )],
        )],
        if_declined: vec![],
    };
    CardDefinition {
        key: "bro.demolition_field",
        scryfall_id: "d9c88546-13c9-4d7e-a618-cb2ccd1dbc0f",
        printed: PrintedCharacteristics {
            name: "Demolition Field".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![
                    Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent_opponent_controls(CardPredicate::nonbasic_land()),
                    )),
                    Effect::ForPlayer {
                        player: PlayerSelector::TargetController,
                        effects: vec![may_search_basic()],
                    },
                    may_search_basic(),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Unearth `cost` (CR 702.84a): "Return this card from your graveyard to the
/// battlefield. It gains haste. Exile it at the beginning of the next end step
/// or if it would leave the battlefield. Unearth only as a sorcery." The
/// returned object is `Moved`; its haste and exile replacement are records on
/// that exact incarnation, and the delayed trigger remembers it.
fn unearth(cost: &str) -> ActivatedAbilityDefinition {
    let returned = |modification| Effect::ApplyContinuous {
        affected: ObjectSelector::Moved,
        modification,
        duration: EffectDuration::Indefinite,
    };
    ActivatedAbilityDefinition {
        zone: ActivationZone::Graveyard,
        restrictions: ActivationRestrictions::sorcery(),
        mana_cost: ManaCost::parse(cost),
        effects: vec![
            Effect::move_to(ObjectSelector::This, ZoneType::Battlefield),
            returned(Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))),
            returned(Modification::ExileIfWouldLeave),
            Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                remember: Some(ObjectSelector::Moved),
                event: DelayedEvent::EndStep { your_turn: false },
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
            },
        ],
        ..Default::default()
    }
}

fn cityscape_leveler() -> CardDefinition {
    let text_box = "Trample\nWhen you cast this spell and whenever this creature attacks, destroy up to one target nonland permanent. Its controller creates a tapped Powerstone token.\nUnearth {8}";
    let nonland = TargetSpec::permanent(CardPredicate::nonland());
    // The token's creator is the target's controller as it last existed, so
    // an indestructible or already-destroyed permanent's controller still
    // gets one.
    let level = || {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, nonland.clone()),
            effects: vec![
                Effect::destroy(ObjectSelector::Target(nonland.clone())),
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::CreateToken {
                        token: "token.powerstone".into(),
                        count: EffectValue::Fixed(1),
                        tapped_and_attacking: false,
                        tapped: true,
                        base_pt: None,
                    }],
                },
            ],
        }]
    };
    CardDefinition {
        key: "bro.cityscape_leveler",
        scryfall_id: "67a87278-4c82-4056-8354-253d86b0ef3d",
        printed: PrintedCharacteristics {
            name: "Cityscape Leveler".into(),
            mana_cost: Some(ManaCost::parse("{8}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(8),
            toughness: Some(8),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::YouCastThis,
                    program: level().into(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    program: level().into(),
                },
            ],
            activated_abilities: vec![unearth("{8}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn giant_cindermaw() -> CardDefinition {
    let text_box = "Trample (This creature can deal excess combat damage to the player or planeswalker it's attacking.)\nPlayers can't gain life.";

    CardDefinition {
        key: "bro.giant_cindermaw",
        scryfall_id: "1349465f-d29f-4d4b-a653-f4388574c336",
        printed: PrintedCharacteristics {
            name: "Giant Cindermaw".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dinosaur".into(), "Beast".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::PlayerHas {
                who: Actor::AnyPlayer,
                modification: Box::new(Modification::CantGainLife),
                condition: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn goblin_firebomb() -> CardDefinition {
    let text_box = "Flash\n{7}, {T}, Sacrifice this artifact: Destroy target permanent.";
    CardDefinition {
        key: "bro.goblin_firebomb",
        scryfall_id: "0ba00d0f-0ea5-417c-a792-06b3b9d1c8f1",
        printed: PrintedCharacteristics {
            name: "Goblin Firebomb".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flash]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{7}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate::default()),
                ))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bushwhack() -> CardDefinition {
    let text_box = "Choose one —\n• Search your library for a basic land card, reveal it, put it into your hand, then shuffle.\n• Target creature you control fights target creature you don't control. (Each deals damage equal to its power to the other.)";
    CardDefinition {
        key: "bro.bushwhack",
        scryfall_id: "712a0640-d9c8-46fc-b38b-bf20a40fa902",
        printed: PrintedCharacteristics {
            name: "Bushwhack".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
                vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                        effects: vec![],
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(
                            TargetSpec::creature_opponent_controls(),
                        ),
                        effects: vec![Effect::fight_last_target()],
                    },
                ],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn deadly_riposte() -> CardDefinition {
    let text_box = "Deadly Riposte deals 3 damage to target tapped creature and you gain 2 life.";
    CardDefinition {
        key: "bro.deadly_riposte",
        scryfall_id: "38eca0ae-d400-4afb-9a45-7100f4cd7149",
        printed: PrintedCharacteristics {
            name: "Deadly Riposte".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(
                    3,
                    ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                        tapped: true,
                        ..CardPredicate::creature()
                    })),
                ),
                Effect::gain_life(2),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn obliterating_bolt() -> CardDefinition {
    let text_box = "Obliterating Bolt deals 4 damage to target creature or planeswalker. If that creature or planeswalker would die this turn, exile it instead.";
    let target = || {
        ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
            card_types_any: vec![CardType::Creature, CardType::Planeswalker],
            ..Default::default()
        }))
    };
    CardDefinition {
        key: "bro.obliterating_bolt",
        scryfall_id: "7f886411-8216-4fb7-9172-a408c39043ee",
        printed: PrintedCharacteristics {
            name: "Obliterating Bolt".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::deal_damage(4, target()),
                Effect::until_end_of_turn(
                    target(),
                    Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn loran_of_the_third_path() -> CardDefinition {
    use managym_state::ability::{
        Ability, PlayerSelector, TargetRequirement, TargetSpec, TriggerSubject,
    };
    use managym_state::card::{ActivatedAbilityDefinition, Keyword, Keywords};
    use managym_state::payment::How;
    let text_box = "Vigilance\nWhen Loran enters, destroy up to one target artifact or enchantment.\n{T}: You and target opponent each draw a card.";
    let target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    CardDefinition {
        key: "bro.loran_of_the_third_path",
        scryfall_id: "59faa45d-868b-4bc7-934c-0e077642e129",
        printed: PrintedCharacteristics {
            name: "Loran of the Third Path".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Artificer".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, target.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(target))],
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::draw_cards(1.into()),
                    Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                        effects: vec![Effect::draw_cards(1.into())],
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
