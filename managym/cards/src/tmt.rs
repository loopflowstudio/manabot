//! Teenage Mutant Ninja Turtles.
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue, ObjectClause, ObjectSelector, Per,
        PlayerQuantity, PlayerSelector, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        michelangelo_game_master(),
        leonardo_big_brother(),
        leonardo_cutting_edge(),
        splinter_hamato_yoshi(),
        oroku_saki_shredder_rising(),
        shredder_unrelenting(),
        raphael_the_nightwatcher(),
        foot_ninjas(),
        donatellos_technique(),
        jennikas_technique(),
        kitsunes_technique(),
        splinters_technique(),
        new_generations_technique(),
    ]
}

fn michelangelo_game_master() -> CardDefinition {
    let text_box = "Disappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, put a +1/+1 counter on Michelangelo.";
    CardDefinition {
        key: "tmt.michelangelo_game_master",
        scryfall_id: "2e914c3d-2eed-48bf-af9a-a8998fd5111d",
        printed: PrintedCharacteristics {
            name: "Michelangelo, Game Master".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mutant".into(), "Ninja".into(), "Turtle".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::PermanentLeftThisTurn {
                    who: Actor::You,
                    nonland: false,
                }),
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A spell with Sneak: `sneak` is its alternative cost (CR 702.190a).
fn technique(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    sneak: &str,
    card_type: CardType,
    rules: &str,
    spell_effects: Vec<Effect>,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([card_type]),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse(sneak))],
            spell_effects,
            text_box: format!(
                "Sneak {sneak} (You may cast this spell for {sneak} if you also return an unblocked attacker you control to hand during the declare blockers step.)\n{rules}"
            )
            .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foot_ninjas() -> CardDefinition {
    CardDefinition {
        key: "tmt.foot_ninjas",
        scryfall_id: "abb1ab9c-b067-4b75-8e5b-a893b7948df1",
        printed: PrintedCharacteristics {
            name: "Foot Ninjas".into(),
            mana_cost: Some(ManaCost::parse("{4}{W/B}{W/B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Ninja".into()],
            power: Some(5),
            toughness: Some(5),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{3}{W/B}"))],
            abilities: vec![Ability::enters(vec![Effect::gain_life(3)])],
            text_box: "Sneak {3}{W/B} (You may cast this spell for {3}{W/B} if you also return an unblocked attacker you control to hand during the declare blockers step. It enters tapped and attacking.)\nWhen this creature enters, you gain 3 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn donatellos_technique() -> CardDefinition {
    technique(
        "tmt.donatellos_technique",
        "e570082f-8129-44d2-b471-ec7f46a98dbd",
        "Donatello's Technique",
        "{2}{U}",
        "{U}",
        CardType::Sorcery,
        "Draw two cards.",
        vec![Effect::draw_cards(2.into())],
    )
}

fn jennikas_technique() -> CardDefinition {
    technique(
        "tmt.jennikas_technique",
        "df559199-c8b9-455b-aa07-0a042348de96",
        "Jennika's Technique",
        "{2}{R}",
        "{R}",
        CardType::Instant,
        "Jennika's Technique deals 2 damage to each creature.",
        vec![Effect::deal_damage(
            2,
            ObjectSelector::each(ObjectClause::creature()),
        )],
    )
}

fn kitsunes_technique() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    technique(
        "tmt.kitsunes_technique",
        "9ca5327e-df90-483c-875f-73a23781f56d",
        "Kitsune's Technique",
        "{4}{U}{U}",
        "{1}{U}",
        CardType::Instant,
        "Target opponent mills half their library, rounded up.",
        vec![Effect::MillCards {
            count: EffectValue::player(
                PlayerSelector::Target(Box::new(opponent.clone())),
                PlayerQuantity::CardsInLibrary,
            )
            .div_up(2),
            target: Some(opponent),
            player: None,
        }],
    )
}

fn splinters_technique() -> CardDefinition {
    technique(
        "tmt.splinters_technique",
        "fd3a5465-074a-4688-b79b-68e232076581",
        "Splinter's Technique",
        "{3}{B}",
        "{1}{B}",
        CardType::Sorcery,
        "Search your library for a card, put that card into your hand, then shuffle.",
        vec![Effect::search_for_card(ZoneType::Hand)],
    )
}

fn new_generations_technique() -> CardDefinition {
    technique(
        "tmt.new_generations_technique",
        "f1616a07-e4a1-4574-b341-d6b31d76b3c5",
        "New Generation's Technique",
        "{3}{G}",
        "{2}{G}",
        CardType::Sorcery,
        "Search your library for up to two basic land cards, put them onto the battlefield tapped, then shuffle.",
        vec![Effect::search_library(
            CardPredicate::basic_land(),
            2.into(),
            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
        )],
    )
}

/// A legendary creature with Sneak (CR 702.190a); `rules` is the text after the
/// Sneak reminder and the keyword lines it follows.
fn sneak_creature(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    sneak: &str,
    subtypes: &[&str],
    pt: (i32, i32),
    rules: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(cost));
    printed.types = CardTypes::new([CardType::Creature]);
    printed.supertypes = vec!["Legendary".into()];
    printed.subtypes = subtypes.iter().map(|s| s.to_string()).collect();
    printed.power = Some(pt.0);
    printed.toughness = Some(pt.1);
    printed
        .additional_costs
        .push(AdditionalCost::Sneak(ManaCost::parse(sneak)));
    printed.text_box = format!(
        "Sneak {sneak} (You may cast this spell for {sneak} if you also return an unblocked attacker you control to hand during the declare blockers step. He enters tapped and attacking.)\n{rules}"
    )
    .into();
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn leonardo_big_brother() -> CardDefinition {
    let others = ObjectSelector::each_other_you_control(CardPredicate::creature()).count();
    sneak_creature(
        "tmt.leonardo_big_brother",
        "e802838f-cc8c-4313-8c3b-32a6a7248e64",
        "Leonardo, Big Brother",
        "{2}{W}",
        "{W}",
        &["Mutant", "Ninja", "Turtle"],
        (1, 3),
        "Leonardo gets +1/+0 for each other creature you control.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: others,
                    toughness: 0.into(),
                }],
            )],
            ..Default::default()
        },
    )
}

fn leonardo_cutting_edge() -> CardDefinition {
    sneak_creature(
        "tmt.leonardo_cutting_edge",
        "74c11ee3-19d1-4ad5-a727-1d74c565d6a5",
        "Leonardo, Cutting Edge",
        "{1}{W}",
        "{W}",
        &["Mutant", "Ninja", "Turtle"],
        (1, 1),
        "Lifelink\nWhenever you gain life, put a +1/+1 counter on Leonardo.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            ..Default::default()
        },
    )
}

fn splinter_hamato_yoshi() -> CardDefinition {
    sneak_creature(
        "tmt.splinter_hamato_yoshi",
        "9ea9d072-aa98-405e-a475-26f93cc37e53",
        "Splinter, Hamato Yoshi",
        "{1}{B}",
        "{B}",
        &["Mutant", "Ninja", "Rat"],
        (1, 3),
        "Menace (This creature can't be blocked except by two or more creatures.)\nOther Ninjas you control get +1/+1.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Ninja")),
                None,
                vec![Modification::pump(1, 1)],
            )],
            ..Default::default()
        },
    )
}

fn oroku_saki_shredder_rising() -> CardDefinition {
    sneak_creature(
        "tmt.oroku_saki_shredder_rising",
        "e65ff1f4-a061-4c31-a78e-92af6e7bc56f",
        "Oroku Saki, Shredder Rising",
        "{2}{B}",
        "{1}{B}",
        &["Human", "Ninja"],
        (3, 1),
        "Whenever Oroku Saki deals combat damage to a player, you draw a card and lose 1 life.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(1.into()),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 1.into(),
                    },
                ]
                .into(),
            }],
            ..Default::default()
        },
    )
}

fn shredder_unrelenting() -> CardDefinition {
    let grant = || {
        Effect::another_target(
            TargetSpec::permanent_you_control(CardPredicate::creature()),
            |spec| {
                vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(spec),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                )]
            },
        )
    };
    sneak_creature(
        "tmt.shredder_unrelenting",
        "88a48867-5c65-483c-92b0-f70c53ea2a9e",
        "Shredder, Unrelenting",
        "{4}{B}",
        "{3}{B}",
        &["Human", "Ninja"],
        (6, 4),
        "Deathtouch\nWhenever Shredder enters or attacks, another target creature you control gains deathtouch until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![
                Ability::enters(vec![grant()]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![grant()].into(),
                },
            ],
            ..Default::default()
        },
    )
}

fn raphael_the_nightwatcher() -> CardDefinition {
    sneak_creature(
        "tmt.raphael_the_nightwatcher",
        "6af50b50-3776-4383-b493-7c5dd732c965",
        "Raphael, the Nightwatcher",
        "{2}{R}{R}",
        "{1}{R}{R}",
        &["Mutant", "Ninja", "Turtle"],
        (2, 3),
        "Attacking creatures you control have double strike.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate {
                    attacking: true,
                    ..CardPredicate::creature()
                }),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::DoubleStrike,
                ]))],
            )],
            ..Default::default()
        },
    )
}
