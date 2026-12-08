//! Ixalan.
use managym_state::ability::PaymentCost;
use managym_state::ability::{
    Ability, BoundController, Condition, Effect, ObjectSelector, PlayerSelector, TargetRequirement,
    TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryChoiceKind, Keyword,
    Keywords, PrintedCharacteristics, ReplacementEffect, Restriction, StaticAbility,
    StaticRestriction, StaticScope,
};
use managym_state::effect::Modification;
use managym_state::mana::ManaCost;
use managym_state::payment::How;
use managym_state::permanent::CounterKind;
use managym_state::predicate::{CardPredicate, SourceRelation};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        sorcerous_spyglass(),
        new_horizons(),
        storm_fleet_spy(),
        pirate_s_cutlass(),
        dive_down(),
        rivers_rebuke(),
        bishops_soldier(),
        crushing_canopy(),
        settle_the_wreckage(),
        captain_lannery_storm(),
    ]
}

fn storm_fleet_spy() -> CardDefinition {
    let text_box = "Raid — When this creature enters, if you attacked this turn, draw a card.";
    CardDefinition {
        key: "xln.storm_fleet_spy",
        scryfall_id: "f7c33ef4-60bb-4f95-92a5-7abedaac6767",
        printed: PrintedCharacteristics {
            name: "Storm Fleet Spy".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pirate".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::attacked_this_turn()),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bishops_soldier() -> CardDefinition {
    let text_box =
        "Lifelink (Damage dealt by this creature also causes you to gain that much life.)";
    CardDefinition {
        key: "xln.bishops_soldier",
        scryfall_id: "d954677c-2de6-440a-90d0-bab2e0c8b4af",
        printed: PrintedCharacteristics {
            name: "Bishop's Soldier".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rivers_rebuke() -> CardDefinition {
    CardDefinition {
        key: "xln.rivers_rebuke",
        scryfall_id: "fda8ef30-bbfa-4857-9750-0dd0def8b13f",
        printed: PrintedCharacteristics {
            name: "River's Rebuke".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::return_to_hand(ObjectSelector::each_controlled_by(
                BoundController::TargetPlayer,
                CardPredicate::nonland(),
            ))],
            text_box: "Return all nonland permanents target player controls to their owner's hand."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dive_down() -> CardDefinition {
    let text_box = "Target creature you control gets +0/+3 and gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)";
    CardDefinition {
        key: "xln.dive_down",
        scryfall_id: "b33e493e-1aef-43b3-9716-52158b002430",
        printed: PrintedCharacteristics {
            name: "Dive Down".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature_you_control()),
                0,
                3,
                Keyword::Hexproof,
            ),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pirate_s_cutlass() -> CardDefinition {
    let text_box = "When this Equipment enters, attach it to target Pirate you control.\nEquipped creature gets +2/+1.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "xln.pirate_s_cutlass",
        scryfall_id: "b3e7e871-19cf-486d-bacb-1499fe066974",
        printed: PrintedCharacteristics {
            name: "Pirate's Cutlass".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::attach(
                ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate::subtype(
                    "Pirate",
                ))),
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(2, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sorcerous_spyglass() -> CardDefinition {
    let text_box = "As this artifact enters, look at an opponent's hand, then choose any card name.\nActivated abilities of sources with the chosen name can't be activated unless they're mana abilities.";
    CardDefinition {
        key: "xln.sorcerous_spyglass",
        scryfall_id: "85506a24-8d60-475c-9f43-65994caca7d4",
        printed: PrintedCharacteristics {
            name: "Sorcerous Spyglass".into(),
            types: CardTypes::new([CardType::Artifact]),
            mana_cost: Some(ManaCost::parse("{2}")),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::CardName,
                look_at_opponent_hand: true,
            }],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::all(CardPredicate {
                    source_relation: Some(SourceRelation::ChosenName),
                    ..Default::default()
                }),
                kind: Restriction::CantActivateNonmanaAbilities,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn new_horizons() -> CardDefinition {
    let land = TargetSpec::permanent(CardPredicate {
        card_type: Some(CardType::Land),
        ..Default::default()
    });
    let text_box = "Enchant land\nWhen this Aura enters, put a +1/+1 counter on target creature you control.\nEnchanted land has \"{T}: Add two mana of any one color.\"";
    CardDefinition {
        key: "xln.new_horizons",
        scryfall_id: "15b12c75-1248-4c81-90cf-28e341a885cf",
        printed: PrintedCharacteristics {
            name: "New Horizons".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(land.clone())],
            targeting: vec![TargetRequirement::one(land)],
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            statics: vec![StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 2.into(),
                    chosen_color: false,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crushing_canopy() -> CardDefinition {
    let flying_creature = TargetSpec::permanent(CardPredicate {
        keyword: Some(Keyword::Flying),
        ..CardPredicate::creature()
    });
    let enchantment = TargetSpec::permanent(CardPredicate::card_type(CardType::Enchantment));
    CardDefinition {
        key: "xln.crushing_canopy",
        scryfall_id: "a66b0e45-e585-44f3-8d2b-e887330ba138",
        printed: PrintedCharacteristics {
            name: "Crushing Canopy".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::destroy(ObjectSelector::Target(flying_creature))],
                vec![Effect::destroy(ObjectSelector::Target(enchantment))],
            ])],
            text_box: "Choose one —\n• Destroy target creature with flying.\n• Destroy target enchantment.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn settle_the_wreckage() -> CardDefinition {
    let text_box = "Exile all attacking creatures target player controls. That player may search their library for that many basic land cards, put those cards onto the battlefield tapped, then shuffle.";
    CardDefinition {
        key: "xln.settle_the_wreckage",
        scryfall_id: "9cbd346e-098a-4cf6-a72f-468376fd2e8f",
        printed: PrintedCharacteristics {
            name: "Settle the Wreckage".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::exile(ObjectSelector::each_controlled_by(
                    BoundController::TargetPlayer,
                    CardPredicate {
                        attacking: true,
                        ..CardPredicate::creature()
                    },
                )),
                // "That many" counts every exiled creature, tokens included.
                // Not searching leaves their library unshuffled.
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                    effects: vec![Effect::choose_one(vec![
                        vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            ObjectSelector::Moved.count(),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        vec![],
                    ])],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn captain_lannery_storm() -> CardDefinition {
    use managym_state::ability::Per;
    let text_box = "Haste\nWhenever Captain Lannery Storm attacks, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nWhenever you sacrifice a Treasure, Captain Lannery Storm gets +1/+0 until end of turn.";
    CardDefinition {
        key: "xln.captain_lannery_storm",
        scryfall_id: "5ab86a8a-7a0a-473e-9a97-da2fe0ab866c",
        printed: PrintedCharacteristics {
            name: "Captain Lannery Storm".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Pirate".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.treasure", 1)].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::you_control(CardPredicate::subtype("Treasure")),
                    },
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, 0),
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
