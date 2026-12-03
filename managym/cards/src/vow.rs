//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Effect, EffectValue, ObjectProperty, ObjectSelector,
        PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics},
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        diver_skaab(),
        overcharged_amalgam(),
        repository_skaab(),
        stitched_assistant(),
        fell_stinger(),
        graf_reaver(),
        mindleech_ghoul(),
        rot_tide_gargantua(),
        skull_skaab(),
    ]
}

const EXPLOIT: &str = "Exploit (When this creature enters, you may sacrifice a creature.)";

/// A Zombie creature with exploit and the rest of its printed abilities.
fn exploit_zombie(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    keywords: &[Keyword],
    abilities: Vec<Ability>,
    text_box: String,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|&subtype| subtype.into()).collect(),
            power: Some(power),
            toughness: Some(toughness),
            keywords: Keywords::of(keywords),
            abilities: std::iter::once(Ability::exploit())
                .chain(abilities)
                .collect(),
            text_box,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diver_skaab() -> CardDefinition {
    let target = TargetSpec::Creature;
    exploit_zombie(
        "vow.diver_skaab",
        "38b5fdf4-3884-436f-8066-bc7593e72b02",
        "Diver Skaab",
        "{3}{U}{U}",
        &["Zombie"],
        (3, 5),
        &[],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(target.clone()),
            effects: vec![Effect::OwnerPutsIntoLibrary {
                target,
                top: true,
                if_top: Vec::new(),
            }],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, target creature's owner puts it on their choice of the top or bottom of their library."),
    )
}

fn overcharged_amalgam() -> CardDefinition {
    exploit_zombie(
        "vow.overcharged_amalgam",
        "dbbcd63d-6c25-47a6-a76c-ac53bf12949c",
        "Overcharged Amalgam",
        "{2}{U}{U}",
        &["Zombie", "Horror"],
        (3, 3),
        &[Keyword::Flash, Keyword::Flying],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::SpellOrAbility),
            effects: vec![Effect::CounterStackObject {
                what: ObjectSelector::Target(TargetSpec::SpellOrAbility),
            }],
        }])],
        format!("Flash\nFlying\n{EXPLOIT}\nWhen this creature exploits a creature, counter target spell, activated ability, or triggered ability."),
    )
}

fn repository_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.repository_skaab",
        "7cc22c2a-535a-46b5-817c-da5850abd669",
        "Repository Skaab",
        "{3}{U}",
        &["Zombie"],
        (3, 3),
        &[],
        vec![Ability::when_exploits(vec![Effect::return_to_hand(
            ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                predicate: CardPredicate::instant_or_sorcery(),
            }),
        )])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, return target instant or sorcery card from your graveyard to your hand."),
    )
}

fn stitched_assistant() -> CardDefinition {
    exploit_zombie(
        "vow.stitched_assistant",
        "c1debb8c-d5e0-49e5-ab27-2d50e6f9d8d2",
        "Stitched Assistant",
        "{2}{U}",
        &["Zombie"],
        (3, 2),
        &[],
        vec![Ability::when_exploits(vec![
            Effect::Scry { count: 1 },
            Effect::draw_cards(EffectValue::Fixed(1)),
        ])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, scry 1, then draw a card. (To scry 1, look at the top card of your library, then you may put that card on the bottom.)"),
    )
}

fn fell_stinger() -> CardDefinition {
    let player = PlayerSelector::Target(Box::new(TargetSpec::Player));
    exploit_zombie(
        "vow.fell_stinger",
        "27347849-6c07-42c0-bee4-74f93d7ad511",
        "Fell Stinger",
        "{2}{B}",
        &["Zombie", "Scorpion"],
        (3, 2),
        &[Keyword::Deathtouch],
        vec![Ability::when_exploits(vec![
            Effect::DrawCards {
                who: player.clone(),
                count: 2.into(),
            },
            Effect::LoseLife {
                player,
                amount: 2.into(),
            },
        ])],
        format!("Deathtouch\n{EXPLOIT}\nWhen this creature exploits a creature, target player draws two cards and loses 2 life."),
    )
}

fn graf_reaver() -> CardDefinition {
    exploit_zombie(
        "vow.graf_reaver",
        "0bb2103b-3462-4439-a1e1-243a15c5f318",
        "Graf Reaver",
        "{1}{B}",
        &["Zombie", "Warrior"],
        (3, 3),
        &[],
        vec![
            Ability::when_exploits(vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate::card_type(CardType::Planeswalker),
                },
            ))]),
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                effects: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::You,
                    amount: 1.into(),
                }],
            },
        ],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, destroy target planeswalker.\nAt the beginning of your upkeep, this creature deals 1 damage to you."),
    )
}

fn mindleech_ghoul() -> CardDefinition {
    exploit_zombie(
        "vow.mindleech_ghoul",
        "f5c4e00d-128a-4ddb-9e1b-3ee93121b262",
        "Mindleech Ghoul",
        "{1}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::SelectCards {
                may: false,
                distinct_names: false,
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: CardPredicate::default(),
                max_mana_value: None,
                min: 1,
                max: EffectValue::Fixed(1),
                effects: vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Exile)],
                if_declined: vec![],
            }],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent exiles a card from their hand."),
    )
}

fn rot_tide_gargantua() -> CardDefinition {
    exploit_zombie(
        "vow.rot_tide_gargantua",
        "1eafefd0-3a9e-400e-8c75-0825aeb2ded1",
        "Rot-Tide Gargantua",
        "{3}{B}{B}",
        &["Zombie", "Kraken"],
        (5, 4),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::sacrifice(CardPredicate::creature())],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent sacrifices a creature of their choice."),
    )
}

fn skull_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.skull_skaab",
        "268fd7e7-0105-4c39-a3ea-77ed32214ff3",
        "Skull Skaab",
        "{U}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::Exploits {
                subject: TriggerSubject::you_control(CardPredicate::creature()),
                sacrificed: CardPredicate::creature().and_not(CardPredicate::token()),
            },
            effects: vec![Effect::create_tokens("token.zombie", 1)],
        }],
        format!("{EXPLOIT}\nWhenever a creature you control exploits a nontoken creature, create a 2/2 black Zombie creature token."),
    )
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
