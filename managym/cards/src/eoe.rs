//! Edge of Eternities cards. Station is an activated ability whose cost taps
//! another creature and whose effect reads that creature's power from the
//! activation's receipt; a Spacecraft's "N+" lines are static abilities
//! conditioned on its charge counters.
use std::sync::Arc;

use managym_state::cost_modification::{CostModification, CostSubject, CostTarget};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue, Modes, ObjectClause,
        ObjectProperty, ObjectSelector, PaymentCost, Per, PlayerSelector, SpellTargetFilter,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerProgram, TriggerSubject, TurnCount,
        TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        CombatRule, Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, Restriction,
        StaticAbility, StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    effect::Modification,
    mana::{Color, Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    permission::{PlayScope, StaticPlay},
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        beyond_the_quiet(),
        dual_sun_adepts(),
        exosuit_savior(),
        honor(),
        radiant_strike(),
        reroute_systems(),
        starfighter_pilot(),
        cloudsculpt_technician(),
        drill_too_deep(),
        dark_endurance(),
        gravblade_heavy(),
        gravkill(),
        gravpack_monoist(),
        hullcarver(),
        illvoi_galeblade(),
        mechan_navigator(),
        monoist_sentry(),
        shattered_wings(),
        plasma_bolt(),
        fungal_colossus(),
        all_fates_scroll(),
        brightspear_zealot(),
        cosmogrand_zenith(),
        illvoi_infiltrator(),
        illvoi_operative(),
        sunstar_lightsmith(),
        station_monitor(),
        tannuk_memorial_ensign(),
        terrasymbiosis(),
        decode_transmissions(),
        insatiable_skittermaw(),
        tragic_trajectory(),
        temporal_intervention(),
        voidforged_titan(),
        flight_deck_coordinator(),
        dawnstrike_vanguard(),
        frontline_war_rager(),
        bygone_colossus(),
        timeline_culler(),
        tannuk_steadfast_second(),
        astelli_reclaimer(),
        knight_luminary(),
        eusocial_engineering(),
        germinating_wurm(),
        red_tiger_mechan(),
        sinister_cryologist(),
        nova_hellkite(),
        weftblade_enhancer(),
        lumen_class_frigate(),
        galvanizing_sawship(),
        wedgelight_rammer(),
        pinnacle_kill_ship(),
        atmospheric_greenhouse(),
        warmaker_gunship(),
        uthros_scanship(),
        debris_field_crusher(),
        the_eternity_elevator(),
        uthros_titanic_godcore(),
        virulent_silencer(),
        the_dominion_bracelet(),
        unravel(),
        tapestry_warden(),
    ]
}

fn charge_count() -> EffectValue {
    ObjectSelector::This.property(
        ObjectProperty::Counters(CounterKind::Charge),
        Aggregate::Sum,
    )
}

fn charge_threshold(count: i32) -> Condition {
    Condition::at_least(charge_count(), count)
}

// CR 702.184: the striation supplies P/T in layer 7b, not in the
// copiable base characteristics or in another zone.
fn stationed_creature(
    count: i32,
    power: i32,
    toughness: i32,
    keywords: &[Keyword],
) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::This,
        Some(charge_threshold(count)),
        vec![
            Modification::BecomeCreature,
            Modification::SetBasePt {
                power: Some(power.into()),
                toughness: Some(toughness.into()),
            },
            Modification::AddKeywords(Keywords::of(keywords)),
        ],
    )
}

fn charged_ability(count: i32, ability: ActivatedAbilityDefinition) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::This,
        Some(charge_threshold(count)),
        vec![Modification::GrantActivated(Box::new(ability))],
    )
}

fn station() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::station()],
        restrictions: ActivationRestrictions::sorcery(),
        effects: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::Charge,
            EffectValue::StationAmount,
        )],
        ..Default::default()
    }
}

fn lumen_class_frigate() -> CardDefinition {
    let text_box = "Station (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 12+.)\n2+ | Other creatures you control get +1/+1.\n12+ | Flying, lifelink";
    CardDefinition {
        key: "eoe.lumen_class_frigate",
        scryfall_id: "0cc59b5a-65fa-47cc-8ac7-b7c3f533a782",
        printed: PrintedCharacteristics {
            name: "Lumen-Class Frigate".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::other_you_control(CardPredicate::creature()),
                    Some(charge_threshold(2)),
                    vec![Modification::pump(1, 1)],
                ),
                stationed_creature(12, 3, 5, &[Keyword::Flying, Keyword::Lifelink]),
            ],
            activated_abilities: vec![station()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn virulent_silencer() -> CardDefinition {
    CardDefinition {
        key: "eoe.virulent_silencer",
        scryfall_id: "4120fcfc-3547-4774-a15d-b9cccac04e76",
        printed: PrintedCharacteristics {
            name: "Virulent Silencer".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Assassin".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate {
                        none_of: vec![CardPredicate::token()],
                        card_types_any: vec![CardType::Artifact],
                        ..CardPredicate::creature()
                    }),
                    to: Some(Actor::Opponent),
                    per: Per::Object,
                },
                program: vec![Effect::GivePlayerCounters {
                    player: PlayerSelector::EachOpponent,
                    kind: CounterKind::Poison,
                    count: 2,
                }].into(),
            }],
            text_box: "Whenever a nontoken artifact creature you control deals combat damage to a player, that player gets two poison counters. (A player with ten or more poison counters loses the game.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_dominion_bracelet() -> CardDefinition {
    use managym_state::ability::{PlayerControlDuration, TargetSpec};
    let text_box = r#"Equipped creature gets +1/+1 and has "{15}, Exile The Dominion Bracelet: You control target opponent during their next turn. This ability costs {X} less to activate, where X is this creature's power. Activate only as a sorcery." (You see all cards that player could see and make all decisions for them.)
Equip {1}"#;
    CardDefinition {
        key: "eoe.the_dominion_bracelet",
        scryfall_id: "f5360880-2849-45d6-b1aa-08c7e01083af",
        printed: PrintedCharacteristics {
            name: "The Dominion Bracelet".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 1)],
                ),
                StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                    restrictions: ActivationRestrictions::sorcery(),
                    mana_cost: ManaCost::parse("{15}"),
                    cost_modifications: vec![CostModification::reduce(
                        CostSubject::This,
                        ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    )],
                    costs: vec![PaymentCost::grantor(How::Exiled)],
                    effects: vec![Effect::ControlPlayer {
                        what: ObjectSelector::Target(TargetSpec::opponent()),
                        duration: PlayerControlDuration::NextTurn,
                    }],
                    ..Default::default()
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unravel() -> CardDefinition {
    let text_box = "Counter target spell. If the amount of mana spent to cast that spell was less than its mana value, you draw a card.";
    let that_spell = || Box::new(ObjectSelector::Target(TargetSpec::spell()));
    CardDefinition {
        key: "eoe.unravel",
        scryfall_id: "e8978214-c853-453d-872d-af56bdaaa3d7",
        printed: PrintedCharacteristics {
            name: "Unravel".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            // Both amounts are the countered spell's as it last existed on
            // the stack (CR 608.2h).
            spell_effects: vec![
                Effect::Counter {
                    what: ObjectSelector::Target(TargetSpec::spell()),
                    exile_if: None,
                },
                Effect::If {
                    condition: Condition::compare(
                        that_spell().property(ObjectProperty::ManaSpent, Aggregate::Sum),
                        CompareOp::Lt,
                        that_spell().property(ObjectProperty::ManaValue, Aggregate::Sum),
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

fn printed_warp(cost: &str) -> StaticAbility {
    StaticAbility::PlayPermission(Arc::new(StaticPlay::warp(
        PlayScope::ThisCard(ZoneType::Hand),
        ManaCost::parse(cost),
    )))
}

fn bygone_colossus() -> CardDefinition {
    CardDefinition {
        key: "eoe.bygone_colossus",
        scryfall_id: "4bb8f2ef-4398-4a07-9130-5005356a3b4a",
        printed: PrintedCharacteristics {
            name: "Bygone Colossus".into(),
            mana_cost: Some(ManaCost::parse("{9}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Giant".into()],
            power: Some(9),
            toughness: Some(9),
            statics: vec![printed_warp("{3}")],
            text_box: "Warp {3} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn void_condition() -> Condition {
    Condition::AnyOf(vec![
        Condition::PermanentLeftThisTurn {
            who: Actor::AnyPlayer,
            nonland: true,
        },
        Condition::WarpedThisTurn {
            who: Actor::AnyPlayer,
        },
    ])
}

fn end_step_if(condition: Condition, effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(condition),
        program: effects.into(),
    }
}

fn plasma_bolt() -> CardDefinition {
    let text_box = "Plasma Bolt deals 2 damage to any target.\nVoid — Plasma Bolt deals 3 damage instead if a nonland permanent left the battlefield this turn or a spell was warped this turn.";
    let target = || ObjectSelector::Target(TargetSpec::any_target());
    CardDefinition {
        key: "eoe.plasma_bolt",
        scryfall_id: "a1a1834b-76c2-4496-b8c5-18b69ab34c4c",
        printed: PrintedCharacteristics {
            name: "Plasma Bolt".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::If {
                condition: void_condition(),
                then: vec![Effect::deal_damage(3, target())],
                otherwise: vec![Effect::deal_damage(2, target())],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tapestry_warden() -> CardDefinition {
    CardDefinition {
        key: "eoe.tapestry_warden",
        scryfall_id: "7cbbab6c-43ae-4e50-97ce-532a3316591a",
        printed: PrintedCharacteristics {
            name: "Tapestry Warden".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: [CombatRule::AssignDamageWithToughnessWhenGreater, CombatRule::StationWithToughnessWhenGreater]
                .map(|rule| StaticAbility::CombatRule {
                    scope: StaticScope::you_control(CardPredicate::creature()),
                    rule,
                    condition: None,
                })
                .into(),
            text_box: "Vigilance\nEach creature you control with toughness greater than its power assigns combat damage equal to its toughness rather than its power.\nEach creature you control with toughness greater than its power stations permanents using its toughness rather than its power.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn timeline_culler() -> CardDefinition {
    CardDefinition {
        key: "eoe.timeline_culler",
        scryfall_id: "33410410-72f2-49c4-9e63-a72202cd075a",
        printed: PrintedCharacteristics {
            name: "Timeline Culler".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Drix".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: [ZoneType::Hand, ZoneType::Graveyard]
                .into_iter()
                .map(|zone| {
                    let mut play = StaticPlay::warp(PlayScope::ThisCard(zone), ManaCost::parse("{B}"));
                    play.terms.additional_costs.push(PaymentCost::Life(2));
                    StaticAbility::PlayPermission(Arc::new(play))
                })
                .collect(),
            text_box: "Haste\nYou may cast this card from your graveyard using its warp ability.\nWarp—{B}, Pay 2 life. (You may cast this card from your hand or graveyard for its warp cost. If you do, exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tannuk_steadfast_second() -> CardDefinition {
    let mut warp = StaticPlay::warp(
        PlayScope::Zone {
            zone: ZoneType::Hand,
            owner: Actor::You,
        },
        ManaCost::parse("{2}{R}"),
    );
    warp.terms.predicate = CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate {
                colors_any: vec![Color::Red],
                ..CardPredicate::creature()
            },
        ],
        ..CardPredicate::default()
    };
    CardDefinition {
        key: "eoe.tannuk_steadfast_second",
        scryfall_id: "44607ed3-9523-40ac-9f61-0edd011cf762",
        printed: PrintedCharacteristics {
            name: "Tannuk, Steadfast Second".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kavu".into(), "Pilot".into()],
            power: Some(3),
            toughness: Some(5),
            supertypes: vec!["Legendary".into()],
            statics: vec![
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::other_you_control(CardPredicate::creature()),
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Haste]),
                }),
                StaticAbility::PlayPermission(Arc::new(warp)),
            ],
            text_box: "Other creatures you control have haste.\nArtifact cards and red creature cards in your hand have warp {2}{R}. (You may cast a card from your hand for its warp cost. Exile that permanent at the beginning of the next end step, then you may cast it from exile on a later turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn astelli_reclaimer() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate {
        none_of: vec![CardPredicate::creature(), CardPredicate::land()],
        ..CardPredicate::permanent()
    });
    CardDefinition {
        key: "eoe.astelli_reclaimer",
        scryfall_id: "4fb36405-cd28-432f-b0a4-e74ff8be928d",
        printed: PrintedCharacteristics {
            name: "Astelli Reclaimer".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Angel".into(), "Warrior".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![printed_warp("{2}{W}")],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    max_mana_value: Some(Box::new(EffectValue::ManaSpentToCast { color: None })),
                    ..TargetRequirement::one(target.clone())
                },
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::Target(target), false)],
            }])],
            text_box: "Flying\nWhen this creature enters, return target noncreature, nonland permanent card with mana value X or less from your graveyard to the battlefield, where X is the amount of mana spent to cast this creature.\nWarp {2}{W}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn knight_luminary() -> CardDefinition {
    let text_box = "When this creature enters, create a 1/1 white Human Soldier creature token.\nWarp {1}{W} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.knight_luminary",
        scryfall_id: "34334971-c1b7-4506-a6dd-77f66b3ae4e7",
        printed: PrintedCharacteristics {
            name: "Knight Luminary".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.human_soldier",
                1,
            )])],
            statics: vec![printed_warp("{1}{W}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn eusocial_engineering() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, create a 2/2 colorless Robot artifact creature token.\nWarp {1}{G} (You may cast this card from your hand for its warp cost. Exile this enchantment at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.eusocial_engineering",
        scryfall_id: "011bd7d8-6d60-482a-91b7-d3f0aad13b71",
        printed: PrintedCharacteristics {
            name: "Eusocial Engineering".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::land()),
                vec![Effect::create_tokens("token.robot_2_2", 1)],
            )],
            statics: vec![printed_warp("{1}{G}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn germinating_wurm() -> CardDefinition {
    let text_box = "When this creature enters, you gain 2 life.\nWarp {1}{G} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.germinating_wurm",
        scryfall_id: "fcde173a-6314-4904-bddd-68b2ab1e4867",
        printed: PrintedCharacteristics {
            name: "Germinating Wurm".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Plant".into(), "Wurm".into()],
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::enters(vec![Effect::gain_life(2)])],
            statics: vec![printed_warp("{1}{G}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn red_tiger_mechan() -> CardDefinition {
    let text_box = "Haste\nWarp {1}{R} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.red_tiger_mechan",
        scryfall_id: "b7b2fa48-cd2d-42ea-afd8-8cbd7a1bcdab",
        printed: PrintedCharacteristics {
            name: "Red Tiger Mechan".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Cat".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![printed_warp("{1}{R}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sinister_cryologist() -> CardDefinition {
    let text_box = "When this creature enters, target creature an opponent controls gets -3/-0 until end of turn.\nWarp {U} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.sinister_cryologist",
        scryfall_id: "e8fbe740-05ec-4ced-bb9d-3084c8c2b631",
        printed: PrintedCharacteristics {
            name: "Sinister Cryologist".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                Modification::pump(-3, 0),
            )])],
            statics: vec![printed_warp("{U}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn nova_hellkite() -> CardDefinition {
    let text_box = "Flying, haste\nWhen this creature enters, it deals 1 damage to target creature an opponent controls.\nWarp {2}{R} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.nova_hellkite",
        scryfall_id: "424af0d0-398c-4d78-9ad5-2171bf1bcbd1",
        printed: PrintedCharacteristics {
            name: "Nova Hellkite".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![Ability::enters(vec![Effect::deal_damage(
                1,
                ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
            )])],
            statics: vec![printed_warp("{2}{R}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn weftblade_enhancer() -> CardDefinition {
    let text_box = "When this creature enters, put a +1/+1 counter on each of up to two target creatures.\nWarp {2}{W} (You may cast this card from your hand for its warp cost. Exile this creature at the beginning of the next end step, then you may cast it from exile on a later turn.)";
    CardDefinition {
        key: "eoe.weftblade_enhancer",
        scryfall_id: "8d72b00c-5043-4630-949a-fc17eeb962bc",
        printed: PrintedCharacteristics {
            name: "Weftblade Enhancer".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Drix".into(), "Artificer".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, TargetSpec::creature()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Targets(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    EffectValue::Fixed(1),
                )],
            }])],
            statics: vec![printed_warp("{2}{W}")],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_eternity_elevator() -> CardDefinition {
    CardDefinition {
        key: "eoe.the_eternity_elevator",
        scryfall_id: "1bb90ab9-43b9-4991-806a-0afc4d8caf5f",
        printed: PrintedCharacteristics {
            name: "The Eternity Elevator".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![tap_for(Effect::add_mana(Mana::parse("CCC"))), station()],
            statics: vec![charged_ability(20, tap_for(Effect::AddOneColorManaValue {
                amount: charge_count(),
                chosen_color: false,
                restriction: None,
                creature_purposes: vec![],
            }))],
            text_box: r#"{T}: Add {C}{C}{C}.
Station (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery.)
20+ | {T}: Add X mana of any one color, where X is the number of charge counters on The Eternity Elevator."#.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn uthros_titanic_godcore() -> CardDefinition {
    CardDefinition {
        key: "eoe.uthros_titanic_godcore",
        scryfall_id: "11da39d6-cfa6-498d-91b1-11454cc7e5a3",
        printed: PrintedCharacteristics {
            name: "Uthros, Titanic Godcore".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Planet".into()],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![tap_for(Effect::add_mana(Mana::parse("U"))), station()],
            statics: vec![charged_ability(12, ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                ..tap_for(Effect::AddMana {
                    mana: Mana::parse("U"),
                    amount: ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact)).count(),
                    until_end_of_combat: false,
                })
            })],
            text_box: r#"This land enters tapped.
{T}: Add {U}.
Station (Tap another creature you control: Put charge counters equal to its power on this Planet. Station only as a sorcery.)
12+ | {U}, {T}: Add {U} for each artifact you control."#.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tap_for(effect: Effect) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![effect],
        ..Default::default()
    }
}

fn galvanizing_sawship() -> CardDefinition {
    CardDefinition {
        key: "eoe.galvanizing_sawship",
        scryfall_id: "5bbce9fb-401f-4e78-acd5-9d3b506687fd",
        printed: PrintedCharacteristics {
            name: "Galvanizing Sawship".into(),
            mana_cost: Some(ManaCost::parse("{5}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(3, 6, 5, &[Keyword::Flying, Keyword::Haste])],
            text_box: "Station (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 3+.)\n3+ | Flying, haste".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wedgelight_rammer() -> CardDefinition {
    CardDefinition {
        key: "eoe.wedgelight_rammer",
        scryfall_id: "2cb0984f-dc8b-4bb3-a4fd-8d6d4ae20198",
        printed: PrintedCharacteristics {
            name: "Wedgelight Rammer".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(9, 3, 4, &[Keyword::Flying, Keyword::FirstStrike])],
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.robot_2_2", 1)])],
            text_box: "When this Spacecraft enters, create a 2/2 colorless Robot artifact creature token.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 9+.)\n9+ | Flying, first strike".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pinnacle_kill_ship() -> CardDefinition {
    CardDefinition {
        key: "eoe.pinnacle_kill_ship",
        scryfall_id: "bf784de8-5ae2-4c07-92bb-a5b7f593b773",
        printed: PrintedCharacteristics {
            name: "Pinnacle Kill-Ship".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(7, 7, 7, &[Keyword::Flying])],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![Effect::deal_damage(10, ObjectSelector::Targets(TargetSpec::creature()))],
                }])],
            text_box: "When this Spacecraft enters, it deals 10 damage to up to one target creature.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 7+.)\n7+ | Flying".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn atmospheric_greenhouse() -> CardDefinition {
    CardDefinition {
        key: "eoe.atmospheric_greenhouse",
        scryfall_id: "bf05e378-7a0c-49e3-8c6e-c0fd56796434",
        printed: PrintedCharacteristics {
            name: "Atmospheric Greenhouse".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(8, 5, 4, &[Keyword::Flying, Keyword::Trample])],
            abilities: vec![Ability::enters(vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Creature)),
                    CounterKind::PlusOnePlusOne,
                    1,
                )])],
            text_box: "When this Spacecraft enters, put a +1/+1 counter on each creature you control.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 8+.)\n8+ | Flying, trample".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn warmaker_gunship() -> CardDefinition {
    CardDefinition {
        key: "eoe.warmaker_gunship",
        scryfall_id: "9e5957f4-1cae-4989-8b40-27fc6e2fcf5e",
        printed: PrintedCharacteristics {
            name: "Warmaker Gunship".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(6, 4, 3, &[Keyword::Flying])],
            abilities: vec![Ability::enters(vec![Effect::deal_damage(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact)).count(),
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                )])],
            text_box: "When this Spacecraft enters, it deals damage equal to the number of artifacts you control to target creature an opponent controls.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 6+.)\n6+ | Flying".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn uthros_scanship() -> CardDefinition {
    CardDefinition {
        key: "eoe.uthros_scanship",
        scryfall_id: "1f93887f-35c5-472f-83d0-54227b3bd1d2",
        printed: PrintedCharacteristics {
            name: "Uthros Scanship".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station()],
            statics: vec![stationed_creature(8, 4, 4, &[Keyword::Flying])],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(2.into()), Effect::discard()])],
            text_box: "When this Spacecraft enters, draw two cards, then discard a card.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 8+.)\n8+ | Flying".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn debris_field_crusher() -> CardDefinition {
    CardDefinition {
        key: "eoe.debris_field_crusher",
        scryfall_id: "ea713f35-6442-4388-8839-2714374fb4b6",
        printed: PrintedCharacteristics {
            name: "Debris Field Crusher".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Spacecraft".into()],
            activated_abilities: vec![station(), ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}"),
                effects: vec![Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(2, 0))],
                ..Default::default()
            }],
            statics: vec![stationed_creature(8, 1, 5, &[Keyword::Flying])],
            abilities: vec![Ability::enters(vec![Effect::deal_damage(3, ObjectSelector::Target(TargetSpec::any_target()))])],
            text_box: "When this Spacecraft enters, it deals 3 damage to any target.\nStation (Tap another creature you control: Put charge counters equal to its power on this Spacecraft. Station only as a sorcery. It's an artifact creature at 8+.)\n8+ | Flying\n{1}{R}: This Spacecraft gets +2/+0 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn decode_transmissions() -> CardDefinition {
    let draw_and_lose_life = |player| {
        vec![
            Effect::draw_cards(EffectValue::Fixed(2)),
            Effect::LoseLife {
                player,
                amount: EffectValue::Fixed(2),
            },
        ]
    };
    CardDefinition {
        key: "eoe.decode_transmissions",
        scryfall_id: "cecb4936-14ca-49f9-b209-6519cab54b30",
        printed: PrintedCharacteristics {
            name: "Decode Transmissions".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::If {
                condition: void_condition(),
                then: draw_and_lose_life(PlayerSelector::EachOpponent),
                otherwise: draw_and_lose_life(PlayerSelector::You),
            }],
            text_box: "You draw two cards and lose 2 life.\nVoid — If a nonland permanent left the battlefield this turn or a spell was warped this turn, instead you draw two cards and each opponent loses 2 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn insatiable_skittermaw() -> CardDefinition {
    CardDefinition {
        key: "eoe.insatiable_skittermaw",
        scryfall_id: "e9d30cca-ea33-418f-bba3-5103f1dbd751",
        printed: PrintedCharacteristics {
            name: "Insatiable Skittermaw".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into(), "Horror".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![end_step_if(void_condition(), vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                EffectValue::Fixed(1),
            )])],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nVoid — At the beginning of your end step, if a nonland permanent left the battlefield this turn or a spell was warped this turn, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tragic_trajectory() -> CardDefinition {
    let pump = |amount| {
        Effect::until_end_of_turn(
            ObjectSelector::Target(TargetSpec::creature()),
            Modification::pump(amount, amount),
        )
    };

    CardDefinition {
        key: "eoe.tragic_trajectory",
        scryfall_id: "78c8bc60-1378-4028-8ab1-3286e459bffb",
        printed: PrintedCharacteristics {
            name: "Tragic Trajectory".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::If {
                condition: void_condition(),
                then: vec![pump(-10)],
                otherwise: vec![pump(-2)],
            }],
            text_box: "Target creature gets -2/-2 until end of turn.\nVoid — That creature gets -10/-10 until end of turn instead if a nonland permanent left the battlefield this turn or a spell was warped this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn temporal_intervention() -> CardDefinition {
    CardDefinition {
        key: "eoe.temporal_intervention",
        scryfall_id: "79f9525a-4cb7-411e-b7b5-2113e93bcbc3",
        printed: PrintedCharacteristics {
            name: "Temporal Intervention".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![CostModification::reduce(CostSubject::This, 2)
                .when(void_condition())
                .into()],
            spell_effects: vec![Effect::RevealHandDiscardChosen {
                target: TargetSpec::opponent(),
                predicate: CardPredicate::nonland(),
                optional: false,
            }],
            text_box: "Void — This spell costs {2} less to cast if a nonland permanent left the battlefield this turn or a spell was warped this turn.\nTarget opponent reveals their hand. You choose a nonland card from it. That player discards that card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn voidforged_titan() -> CardDefinition {
    CardDefinition {
        key: "eoe.voidforged_titan",
        scryfall_id: "6119c016-01b2-44f3-9550-6988324c1d1f",
        printed: PrintedCharacteristics {
            name: "Voidforged Titan".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Warrior".into()],
            power: Some(5),
            toughness: Some(4),
            abilities: vec![end_step_if(void_condition(), vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::LoseLife { player: PlayerSelector::You, amount: EffectValue::Fixed(1) },
            ])],
            text_box: "Void — At the beginning of your end step, if a nonland permanent left the battlefield this turn or a spell was warped this turn, you draw a card and lose 1 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn two_tapped_creatures() -> Condition {
    Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate {
            tapped: true,
            ..CardPredicate::creature()
        })
        .count(),
        2,
    )
}

fn flight_deck_coordinator() -> CardDefinition {
    CardDefinition {
        key: "eoe.flight_deck_coordinator",
        scryfall_id: "88cc6328-a035-4f74-b786-390e5c7c324c",
        printed: PrintedCharacteristics {
            name: "Flight-Deck Coordinator".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![end_step_if(two_tapped_creatures(), vec![Effect::gain_life(2)])],
            text_box: "At the beginning of your end step, if you control two or more tapped creatures, you gain 2 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dawnstrike_vanguard() -> CardDefinition {
    CardDefinition {
        key: "eoe.dawnstrike_vanguard",
        scryfall_id: "5a041722-9483-469f-9c17-7f0253b0db50",
        printed: PrintedCharacteristics {
            name: "Dawnstrike Vanguard".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![end_step_if(two_tapped_creatures(), vec![plus_one(ObjectSelector::each_other_you_control(CardPredicate::creature()))])],
            text_box: "Lifelink\nAt the beginning of your end step, if you control two or more tapped creatures, put a +1/+1 counter on each creature you control other than this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn frontline_war_rager() -> CardDefinition {
    CardDefinition {
        key: "eoe.frontline_war_rager",
        scryfall_id: "fa232943-818b-4944-be60-2d80c806bf62",
        printed: PrintedCharacteristics {
            name: "Frontline War-Rager".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kavu".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![end_step_if(two_tapped_creatures(), vec![plus_one(ObjectSelector::This)])],
            text_box: "At the beginning of your end step, if you control two or more tapped creatures, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn two_spells_cast() -> Condition {
    Condition::this_turn_at_least(PlayerSelector::You, TurnCount::SpellsCast, 2)
}

fn on_second_spell(program: impl Into<TriggerProgram>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::Casts {
            who: Actor::You,
            predicate: CardPredicate::default(),
            nth: Some(2),
            targets: SpellTargetFilter::Any,
            owner: Actor::AnyPlayer,
            cast_from: None,
            cast_outside_hand: false,
        },
        intervening_if: None,
        program: program.into(),
    }
}

fn plus_one(what: ObjectSelector) -> Effect {
    Effect::put_counters(what, CounterKind::PlusOnePlusOne, 1)
}

fn brightspear_zealot() -> CardDefinition {
    CardDefinition {
        key: "eoe.brightspear_zealot",
        scryfall_id: "e7f7541a-5910-4f33-8c1d-3507ce3a426e",
        printed: PrintedCharacteristics {
            name: "Brightspear Zealot".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(two_spells_cast()),
                vec![Modification::pump(2, 0)],
            )],
            text_box: "Vigilance\nThis creature gets +2/+0 as long as you've cast two or more spells this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cosmogrand_zenith() -> CardDefinition {
    CardDefinition {
        key: "eoe.cosmogrand_zenith",
        scryfall_id: "b3c1e5e3-4e6b-456a-958c-7a75c38f8183",
        printed: PrintedCharacteristics {
            name: "Cosmogrand Zenith".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![on_second_spell(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::create_tokens("token.human_soldier", 2)],
                    vec![plus_one(ObjectSelector::each(ObjectClause::creature_you_control()))],
                ],
                ..Default::default()
            }))],
            text_box: "Whenever you cast your second spell each turn, choose one —\n• Create two 1/1 white Human Soldier creature tokens.\n• Put a +1/+1 counter on each creature you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn illvoi_infiltrator() -> CardDefinition {
    CardDefinition {
        key: "eoe.illvoi_infiltrator",
        scryfall_id: "2db4ed41-0426-4d7f-bb43-e43392bed83b",
        printed: PrintedCharacteristics {
            name: "Illvoi Infiltrator".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into(), "Rogue".into()],
            power: Some(1),
            toughness: Some(3),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantBeBlocked,
                unless: Some(Condition::not(two_spells_cast())),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: "This creature can't be blocked if you've cast two or more spells this turn.\nWhenever this creature deals combat damage to a player, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn illvoi_operative() -> CardDefinition {
    CardDefinition {
        key: "eoe.illvoi_operative",
        scryfall_id: "d0ae9fc7-1802-4806-9996-1f1f458ff6a7",
        printed: PrintedCharacteristics {
            name: "Illvoi Operative".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![on_second_spell(vec![plus_one(ObjectSelector::This)])],
            text_box: "Whenever you cast your second spell each turn, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sunstar_lightsmith() -> CardDefinition {
    CardDefinition {
        key: "eoe.sunstar_lightsmith",
        scryfall_id: "5f60b09d-9814-4a36-a57d-59b0e04c1c2f",
        printed: PrintedCharacteristics {
            name: "Sunstar Lightsmith".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Artificer".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![on_second_spell(vec![plus_one(ObjectSelector::This), Effect::draw_cards(1.into())])],
            text_box: "Whenever you cast your second spell each turn, put a +1/+1 counter on this creature and draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn station_monitor() -> CardDefinition {
    CardDefinition {
        key: "eoe.station_monitor",
        scryfall_id: "ba9f6d16-ee3e-4fbb-b78a-6292188eb61f",
        printed: PrintedCharacteristics {
            name: "Station Monitor".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Lizard".into(), "Artificer".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![on_second_spell(vec![Effect::create_tokens("token.drone", 1)])],
            text_box: "Whenever you cast your second spell each turn, create a 1/1 colorless Drone artifact creature token with flying and \"This token can block only creatures with flying.\"".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tannuk_memorial_ensign() -> CardDefinition {
    CardDefinition {
        key: "eoe.tannuk_memorial_ensign",
        scryfall_id: "52498b7b-0389-4e7b-b29f-7ac86aab9229",
        printed: PrintedCharacteristics {
            name: "Tannuk, Memorial Ensign".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Kavu".into(), "Pilot".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::land()),
                vec![
                    Effect::deal_damage(1, ObjectSelector::Players(PlayerSelector::EachOpponent)),
                    Effect::OnNthResolutionThisTurn {
                        n: 2,
                        effect: Box::new(Effect::draw_cards(1.into())),
                    },
                ],
            )],
            text_box: "Landfall — Whenever a land you control enters, Tannuk deals 1 damage to each opponent. If this is the second time this ability has resolved this turn, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn terrasymbiosis() -> CardDefinition {
    CardDefinition {
        key: "eoe.terrasymbiosis",
        scryfall_id: "26008c7d-5dbe-4da2-b475-4dd307e7bc68",
        printed: PrintedCharacteristics {
            name: "Terrasymbiosis".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutsCountersOn {
                    players: false,
                    who: Actor::You,
                    kind: Some(CounterKind::PlusOnePlusOne),
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::MayOnceEachTurn {
                    effects: vec![Effect::draw_cards(EffectValue::TriggeringAmount)],
                }].into(),
            }],
            text_box: "Whenever you put one or more +1/+1 counters on a creature you control, you may draw that many cards. Do this only once each turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn differently_named_lands() -> EffectValue {
    EffectValue::DistinctPermanentNames(Box::new(CardPredicate::land()))
}

fn fungal_colossus() -> CardDefinition {
    CardDefinition {
        key: "eoe.fungal_colossus",
        scryfall_id: "9dc9559f-cece-4c85-807c-158291666007",
        printed: PrintedCharacteristics {
            name: "Fungal Colossus".into(),
            mana_cost: Some(ManaCost::parse("{6}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fungus".into(), "Beast".into()],
            power: Some(5), toughness: Some(5),
            statics: vec![CostModification::reduce(CostSubject::This, differently_named_lands()).into()],
            text_box: "This spell costs {X} less to cast, where X is the number of differently named lands you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn all_fates_scroll() -> CardDefinition {
    CardDefinition {
        key: "eoe.all_fates_scroll",
        scryfall_id: "3a5ed010-cb17-45df-b169-ebc807dae534",
        printed: PrintedCharacteristics {
            name: "All-Fates Scroll".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["W", "U", "B", "R", "G"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{7}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(differently_named_lands())],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add one mana of any color.\n{7}, {T}, Sacrifice this artifact: Draw X cards, where X is the number of differently named lands you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn beyond_the_quiet() -> CardDefinition {
    CardDefinition {
        key: "eoe.beyond_the_quiet",
        scryfall_id: "ce503869-8130-4afe-9691-4e90376b4bc4",
        printed: PrintedCharacteristics {
            name: "Beyond the Quiet".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::exile(ObjectSelector::each(
                ObjectClause::permanent(creature_or_spacecraft()),
            ))],
            text_box: "Exile all creatures and Spacecraft.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dual_sun_adepts() -> CardDefinition {
    CardDefinition {
        key: "eoe.dual_sun_adepts",
        scryfall_id: "c7e8c830-77ae-437f-8e28-ce61c5fde6b6",
        printed: PrintedCharacteristics {
            name: "Dual-Sun Adepts".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Mana(ManaCost::parse("{5}"))],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature_you_control()),
                    Modification::pump(1, 1),
                )],
                ..Default::default()
            }],
            text_box: "Double strike\n{5}: Creatures you control get +1/+1 until end of turn."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn exosuit_savior() -> CardDefinition {
    let target = TargetSpec::permanent_you_control(CardPredicate::permanent());
    CardDefinition {
        key: "eoe.exosuit_savior",
        scryfall_id: "826c0455-a6ce-43ad-bd5c-0a5df169da90",
        printed: PrintedCharacteristics {
            name: "Exosuit Savior".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
power: Some(2), toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
abilities: vec![Ability::enters(vec![Effect::TargetClause {
    requirement: TargetRequirement { another: true, ..TargetRequirement::up_to(1, target.clone()) },
    effects: vec![Effect::return_to_hand(ObjectSelector::Target(target))],
}])],
            text_box: "Flying\nWhen this creature enters, return up to one other target permanent you control to its owner's hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn honor() -> CardDefinition {
    CardDefinition {
        key: "eoe.honor",
        scryfall_id: "d0b4e925-1d59-41a1-bc06-9982695d778f",
        printed: PrintedCharacteristics {
            name: "Honor".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                plus_one(ObjectSelector::Target(TargetSpec::creature())),
                Effect::draw_cards(1.into()),
            ],
            text_box: "Put a +1/+1 counter on target creature.\nDraw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn radiant_strike() -> CardDefinition {
    CardDefinition {
        key: "eoe.radiant_strike",
        scryfall_id: "8c38e4cb-918b-4493-872b-66c90dcfd339",
        printed: PrintedCharacteristics {
            name: "Radiant Strike".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate {
                        any_of: vec![
                            CardPredicate::card_type(CardType::Artifact),
                            CardPredicate {
                                tapped: true,
                                ..CardPredicate::creature()
                            },
                        ],
                        ..Default::default()
                    },
                ))),
                Effect::gain_life(3),
            ],
            text_box: "Destroy target artifact or tapped creature. You gain 3 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn reroute_systems() -> CardDefinition {
    CardDefinition {
        key: "eoe.reroute_systems",
        scryfall_id: "3bbdba38-2b99-4226-98e3-6d2580345d6d",
        printed: PrintedCharacteristics {
            name: "Reroute Systems".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal(Modes {
    modes: vec![
        vec![Effect::until_end_of_turn(
            ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                card_types_any: vec![CardType::Artifact, CardType::Creature],
                ..Default::default()
            })),
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
        )],
        vec![Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
            tapped: true, ..CardPredicate::creature()
        })))],
    ],
    ..Default::default()
})],
            text_box: "Choose one —\n• Target artifact or creature gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)\n• Reroute Systems deals 2 damage to target tapped creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn starfighter_pilot() -> CardDefinition {
    CardDefinition {
        key: "eoe.starfighter_pilot",
        scryfall_id: "1e571246-aadc-4d1f-a284-9a529e150fe0",
        printed: PrintedCharacteristics {
            name: "Starfighter Pilot".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pilot".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![on_becoming_tapped(vec![Effect::Surveil { count: 1.into() }])],
            text_box: "Whenever this creature becomes tapped, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn creature_or_spacecraft() -> CardPredicate {
    CardPredicate {
        any_of: vec![
            CardPredicate::creature(),
            CardPredicate::subtype("Spacecraft"),
        ],
        ..Default::default()
    }
}

fn on_becoming_tapped(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::BecomesTapped {
            subject: TriggerSubject::This,
            toward: None,
            per: Per::Object,
            first_this_turn: false,
        },
        intervening_if: None,
        program: effects.into(),
    }
}

fn while_controlling_an_artifact(modifications: Vec<Modification<EffectValue>>) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact)).count(),
            1,
        )),
        modifications,
    )
}

fn cloudsculpt_technician() -> CardDefinition {
    CardDefinition {
        key: "eoe.cloudsculpt_technician",
        scryfall_id: "51077a54-15cf-4088-8e84-088d72e8e861",
        printed: PrintedCharacteristics {
            name: "Cloudsculpt Technician".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into(), "Artificer".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![while_controlling_an_artifact(vec![Modification::pump(
                1, 0,
            )])],
            text_box: "Flying\nAs long as you control an artifact, this creature gets +1/+0."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn drill_too_deep() -> CardDefinition {
    CardDefinition {
        key: "eoe.drill_too_deep",
        scryfall_id: "b9d3b6e8-47c8-49e3-b204-8b659e127bde",
        printed: PrintedCharacteristics {
            name: "Drill Too Deep".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate {
                            any_of: vec![CardPredicate::subtype("Spacecraft"), CardPredicate::subtype("Planet")],
                            ..Default::default()
                        })),
                        CounterKind::Charge,
                        5,
                    )],
                    vec![Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                        CardPredicate::card_type(CardType::Artifact),
                    )))],
                ],
                ..Default::default()
            })],
            text_box: "Choose one —\n• Put five charge counters on target Spacecraft or Planet you control.\n• Destroy target artifact.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dark_endurance() -> CardDefinition {
    CardDefinition {
        key: "eoe.dark_endurance",
        scryfall_id: "fac87b49-a0cd-42d5-b30a-efc6d5526fc3",
        printed: PrintedCharacteristics {
            name: "Dark Endurance".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![CostModification::reduce(CostSubject::This, 1)
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate {
                        blocking: true,
                        ..CardPredicate::creature()
                    },
                    per_counter: None,
                })
                .into()],
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                2,
                0,
                Keyword::Indestructible,
            ),
            text_box: "This spell costs {1} less to cast if it targets a blocking creature.\nTarget creature gets +2/+0 and gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gravblade_heavy() -> CardDefinition {
    CardDefinition {
        key: "eoe.gravblade_heavy",
        scryfall_id: "b3872341-d711-407b-85e4-46ccb99988e1",
        printed: PrintedCharacteristics {
            name: "Gravblade Heavy".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            statics: vec![while_controlling_an_artifact(vec![
                Modification::pump(1, 0),
                Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
            ])],
            text_box:
                "As long as you control an artifact, this creature gets +1/+0 and has deathtouch."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gravkill() -> CardDefinition {
    CardDefinition {
        key: "eoe.gravkill",
        scryfall_id: "cfa6c57f-a193-48cc-9764-d8348548a111",
        printed: PrintedCharacteristics {
            name: "Gravkill".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::exile(ObjectSelector::Target(
                TargetSpec::permanent(creature_or_spacecraft()),
            ))],
            text_box: "Exile target creature or Spacecraft.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gravpack_monoist() -> CardDefinition {
    CardDefinition {
        key: "eoe.gravpack_monoist",
        scryfall_id: "2a968f01-36ef-4cf6-b1db-630c9cde2064",
        printed: PrintedCharacteristics {
            name: "Gravpack Monoist".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scout".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::CreateToken {
                    token: "token.robot_2_2".into(),
                    count: 1.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }].into(),
            }],
            text_box: "Flying\nWhen this creature dies, create a tapped 2/2 colorless Robot artifact creature token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hullcarver() -> CardDefinition {
    CardDefinition {
        key: "eoe.hullcarver",
        scryfall_id: "817b5b18-beb5-48c8-aa45-0515ff9ca5da",
        printed: PrintedCharacteristics {
            name: "Hullcarver".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Assassin".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            text_box: "Deathtouch".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn illvoi_galeblade() -> CardDefinition {
    CardDefinition {
        key: "eoe.illvoi_galeblade",
        scryfall_id: "769f7d13-a312-4d79-8639-6ae248452448",
        printed: PrintedCharacteristics {
            name: "Illvoi Galeblade".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Jellyfish".into(), "Warrior".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Flash]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::Mana(ManaCost::parse("{2}")),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            text_box: "Flash\nFlying\n{2}, Sacrifice this creature: Draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mechan_navigator() -> CardDefinition {
    CardDefinition {
        key: "eoe.mechan_navigator",
        scryfall_id: "a1fe1d39-42c8-41d0-8bf0-46973e4b07d4",
        printed: PrintedCharacteristics {
            name: "Mechan Navigator".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Pilot".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![on_becoming_tapped(vec![
                Effect::draw_cards(1.into()),
                Effect::discard(),
            ])],
            text_box: "Whenever this creature becomes tapped, draw a card, then discard a card."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn monoist_sentry() -> CardDefinition {
    CardDefinition {
        key: "eoe.monoist_sentry",
        scryfall_id: "acc503e2-5c3a-4200-beb0-7d193d6c869e",
        printed: PrintedCharacteristics {
            name: "Monoist Sentry".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into()],
            power: Some(4),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Defender]),
            text_box: "Defender".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shattered_wings() -> CardDefinition {
    CardDefinition {
        key: "eoe.shattered_wings",
        scryfall_id: "bbece737-bd4f-4dc8-bf5c-f77930246ab1",
        printed: PrintedCharacteristics {
            name: "Shattered Wings".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                    any_of: vec![
                        CardPredicate::card_type(CardType::Artifact),
                        CardPredicate::card_type(CardType::Enchantment),
                        CardPredicate {
                            keyword: Some(Keyword::Flying),
                            ..CardPredicate::creature()
                        },
                    ],
                    ..Default::default()
                }))),
                Effect::Surveil { count: 1.into() },
            ],
            text_box: "Destroy target artifact, enchantment, or creature with flying. Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
