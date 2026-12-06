//! Marvel Super Heroes.
use managym_state::{
    ability::{
        Ability, Aggregate, CompareOp, Condition, Effect, EffectValue, Modes, ObjectProperty,
        ObjectSelector, PaymentCost, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, WhenKicked,
    },
    effect::Modification,
    payment::Toward,
    permanent::CounterKind,
    zone::ZoneType,
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword,
        Keywords, PrintedCharacteristics, StaticAbility,
    },
    cost_modification::{CostModification, CostSubject},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ironheart_clever_champion(),
        quicksilver_brash_blur(),
        monica_rambeau(),
        construct_a_cosmic_cube(),
    ]
    .into_iter()
    .chain(teamwork_cards())
    .chain(power_up_cards())
    .collect()
}

fn power_up_cards() -> Vec<CardDefinition> {
    let mut cards = vec![wonder_man_hollywood_hero(), hulk_gamma_goliath(), kang_the_conqueror()];
    cards.extend(simple_power_ups());
    cards
}

fn power_up() -> ActivationRestrictions {
    ActivationRestrictions { power_up: true, ..Default::default() }
}

struct PowerUpCard {
    key: &'static str,
    id: &'static str,
    name: &'static str,
    cost: &'static str,
    types: &'static [CardType],
    legendary: bool,
    subtypes: &'static [&'static str],
    pt: (i32, i32),
    keywords: &'static [Keyword],
    power_up_cost: &'static str,
    effects: Vec<Effect>,
    text: &'static str,
}

impl PowerUpCard {
    fn define(self) -> CardDefinition {
        CardDefinition {
            key: self.key,
            scryfall_id: self.id,
            printed: PrintedCharacteristics {
                name: self.name.into(),
                mana_cost: Some(ManaCost::parse(self.cost)),
                types: CardTypes::new(self.types.iter().copied()),
                supertypes: if self.legendary { vec!["Legendary".into()] } else { vec![] },
                subtypes: self.subtypes.iter().map(|s| s.to_string()).collect(),
                power: Some(self.pt.0),
                toughness: Some(self.pt.1),
                keywords: Keywords::of(self.keywords),
                activated_abilities: vec![ActivatedAbilityDefinition {
                    restrictions: power_up(),
                    mana_cost: ManaCost::parse(self.power_up_cost),
                    effects: self.effects,
                    ..Default::default()
                }],
                text_box: self.text.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

fn counters(n: i32) -> Effect {
    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, n)
}

fn simple_power_ups() -> Vec<CardDefinition> {
    const CREATURE: &[CardType] = &[CardType::Creature];
    const ARTIFACT_CREATURE: &[CardType] = &[CardType::Artifact, CardType::Creature];
    vec![
        PowerUpCard {
            key: "msh.bold_biochemist", id: "10644127-3da0-484e-9afc-de26d9c34390",
            name: "Bold Biochemist", cost: "{1}{U}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Scientist"], pt: (1, 3), keywords: &[],
            power_up_cost: "{5}{U}",
            effects: vec![counters(1), Effect::draw_cards(2.into())],
            text: "Power-up — {5}{U}: Put a +1/+1 counter on this creature and draw two cards. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.pet_avengers", id: "108a0b92-2134-4776-a2f7-da92050f1b21",
            name: "Pet Avengers", cost: "{3}{G}", types: CREATURE, legendary: false,
            subtypes: &["Dragon", "Cat", "Dog", "Bird", "Frog", "Hero"], pt: (4, 4),
            keywords: &[Keyword::Reach], power_up_cost: "{6}{G}",
            effects: vec![counters(1), Effect::create_tokens("token.hero_3_2_w_vigilance", 1)],
            text: "Reach\nPower-up — {6}{G}: Put a +1/+1 counter on this creature and create a 3/2 white Hero creature token with vigilance. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.ultron_drone", id: "149a0a3b-c470-414c-a7de-d773b8b4cc82",
            name: "Ultron Drone", cost: "{3}", types: ARTIFACT_CREATURE, legendary: false,
            subtypes: &["Robot", "Villain"], pt: (2, 3), keywords: &[],
            power_up_cost: "{6}",
            effects: vec![counters(2), Effect::create_tokens("token.robot_villain_2_2", 1)],
            text: "Power-up — {6}: Put two +1/+1 counters on this creature and create a 2/2 colorless Robot Villain artifact creature token. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.brave_brawler", id: "2242b5c3-42ef-4be0-a61f-65c93e56fcab",
            name: "Brave Brawler", cost: "{1}{W}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Warrior", "Hero"], pt: (2, 1), keywords: &[Keyword::Lifelink],
            power_up_cost: "{4}{W}", effects: vec![counters(2)],
            text: "Lifelink\nPower-up — {4}{W}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.volcanic_villain", id: "4f48ba40-9934-40fd-a251-e15a68e772d2",
            name: "Volcanic Villain", cost: "{2}{R}", types: CREATURE, legendary: false,
            subtypes: &["Elemental", "Villain"], pt: (3, 2), keywords: &[Keyword::Haste],
            power_up_cost: "{5}{R}", effects: vec![counters(2)],
            text: "Haste\nPower-up — {5}{R}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.serpent_specialist", id: "72727c2a-08a9-47bc-a5eb-cda52e21684b",
            name: "Serpent Specialist", cost: "{G}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Snake", "Villain"], pt: (1, 1), keywords: &[Keyword::Deathtouch],
            power_up_cost: "{3}{G}", effects: vec![counters(2)],
            text: "Deathtouch\nPower-up — {3}{G}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.aerial_doombot", id: "e727ec1c-dc3b-4f1a-8a62-18549f118b89",
            name: "Aerial Doombot", cost: "{U}", types: ARTIFACT_CREATURE, legendary: false,
            subtypes: &["Robot", "Villain"], pt: (1, 1), keywords: &[Keyword::Flying],
            power_up_cost: "{5}{U}", effects: vec![counters(3)],
            text: "Flying\nPower-up — {5}{U}: Put three +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.ninja_of_the_hand", id: "6b8116d8-2cc6-449b-a8b4-8a5166553497",
            name: "Ninja of the Hand", cost: "{2}{B}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Ninja", "Villain"], pt: (2, 2), keywords: &[Keyword::Deathtouch],
            power_up_cost: "{4}{B}",
            effects: vec![
                Effect::ForPlayer { player: PlayerSelector::EachOpponent, effects: vec![Effect::discard()] },
                counters(1),
            ],
            text: "Deathtouch\nPower-up — {4}{B}: Each opponent discards a card. Put a +1/+1 counter on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.captain_marvel_earths_protector", id: "824e1378-b09e-4de1-ae48-4fc026220ab6",
            name: "Captain Marvel, Earth's Protector", cost: "{3}{W}{W}", types: CREATURE, legendary: true,
            subtypes: &["Human", "Kree", "Hero"], pt: (5, 4),
            keywords: &[Keyword::Flash, Keyword::Flying, Keyword::Lifelink],
            power_up_cost: "{5}{W}{W}",
            effects: vec![
                counters(1),
                Effect::put_counters(ObjectSelector::This, CounterKind::Indestructible, 1),
            ],
            text: "Flash\nFlying, lifelink\nPower-up — {5}{W}{W}: Put a +1/+1 counter and an indestructible counter on Captain Marvel. (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
        },
        PowerUpCard {
            key: "msh.hercules_prince_of_power", id: "d610d9fe-f8ae-473f-9325-e2f28f7e8a69",
            name: "Hercules, Prince of Power", cost: "{2}{G}", types: CREATURE, legendary: true,
            subtypes: &["Demigod", "Warrior", "Hero"], pt: (3, 3), keywords: &[],
            power_up_cost: "{4}{G}",
            effects: vec![
                counters(1),
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Vigilance,
                        Keyword::Indestructible,
                        Keyword::Haste,
                    ])),
                ),
            ],
            text: "Power-up — {4}{G}: Put a +1/+1 counter on Hercules. He gains vigilance, indestructible, and haste until end of turn. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)",
        },
    ]
    .into_iter()
    .map(PowerUpCard::define)
    .collect()
}

fn wonder_man_hollywood_hero() -> CardDefinition {
    CardDefinition {
        key: "msh.wonder_man_hollywood_hero",
        scryfall_id: "1ee52395-9523-4da1-9108-8ab79229fc7a",
        printed: PrintedCharacteristics {
            name: "Wonder Man, Hollywood Hero".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Performer".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::ExtraPowerUpActivation],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{5}{R}{R}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2)],
                ..Default::default()
            }],
            text_box: "Flying\nEach power-up ability of permanents you control can be activated an additional time.\nPower-up — {5}{R}{R}: Put two +1/+1 counters on Wonder Man. (Activate each power-up ability only . . . once? Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hulk_gamma_goliath() -> CardDefinition {
    CardDefinition {
        key: "msh.hulk_gamma_goliath",
        scryfall_id: "682b9f91-18bb-4113-9d5c-a381c191def9",
        printed: PrintedCharacteristics {
            name: "Hulk, Gamma Goliath".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Gamma".into(), "Berserker".into(), "Hero".into()],
            power: Some(6),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            statics: vec![CostModification::reduce(
                CostSubject::other_power_up(CardPredicate::creature()),
                3,
            )
            .into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{6}{R}{G}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 5)],
                ..Default::default()
            }],
            text_box: "Reach, trample\nPower-up abilities of other creatures you control cost {3} less to activate.\nPower-up — {6}{R}{G}: Put five +1/+1 counters on Hulk. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kang_the_conqueror() -> CardDefinition {
    CardDefinition {
        key: "msh.kang_the_conqueror",
        scryfall_id: "55b486ad-53bd-4255-9f8e-286b300e7e43",
        printed: PrintedCharacteristics {
            name: "Kang the Conqueror".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{5}{U}{U}{U}"),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::TakeExtraTurn {
                        during: vec![Effect::ForPlayer {
                            player: PlayerSelector::EachPlayer,
                            effects: vec![Effect::until_end_of_turn(
                                ObjectSelector::You,
                                Modification::CantActivatePowerUp,
                            )],
                        }],
                    },
                ],
                ..Default::default()
            }],
            text_box: "Flying\nPower-up — {5}{U}{U}{U}: Put a +1/+1 counter on Kang. Take an extra turn after this one. During that turn, power-up abilities can't be activated. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ironheart_clever_champion() -> CardDefinition {
    let text_box = "Improvise (Your artifacts can help cast this spell. Each artifact you tap after you're done activating mana abilities pays for {1}.)\nFlying\nNoncreature spells you cast have improvise.";
    CardDefinition {
        key: "msh.ironheart_clever_champion",
        scryfall_id: "395e477a-861f-4661-b329-6c1ad5343ed5",
        printed: PrintedCharacteristics {
            name: "Ironheart, Clever Champion".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            additional_costs: vec![AdditionalCost::Improvise],
            statics: vec![StaticAbility::SpellsHave {
                predicate: CardPredicate::noncreature(),
                cost: AdditionalCost::Improvise,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quicksilver_brash_blur() -> CardDefinition {
    use managym_state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        permanent::CounterKind,
    };
    CardDefinition {
        key: "msh.quicksilver_brash_blur",
        scryfall_id: "2d5819ca-165d-4f4c-9500-3ac206994880",
        printed: PrintedCharacteristics {
            name: "Quicksilver, Brash Blur".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mutant".into(), "Hero".into()],
            power: Some(1), toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![StaticAbility::BeginOnBattlefield],
            activated_abilities: vec![ActivatedAbilityDefinition {
 restrictions: ActivationRestrictions { power_up: true, ..Default::default() }, mana_cost: ManaCost::parse("{4}{R}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne,1), Effect::put_counters(ObjectSelector::This,CounterKind::DoubleStrike,1)],
                ..Default::default()
            }],
            text_box: "If Quicksilver, Brash Blur is in your opening hand, you may begin the game with him on the battlefield.\nHaste\nPower-up — {4}{R}: Put a +1/+1 counter and a double strike counter on Quicksilver. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        }, ..Default::default()
    }
}

fn construct_a_cosmic_cube() -> CardDefinition {
    use managym_state::{
        ability::{
            Ability, Actor, Effect, ObjectSelector, PlayerControlDuration, TargetSpec,
            TriggerCondition,
        },
        permanent::CounterKind,
    };
    let text_box = "Whenever you draw your second card each turn, create a 2/1 black Villain creature token with menace and put a plan counter on this enchantment.\nWhen the seventh plan counter is put on this enchantment, sacrifice it. When you do, you control target opponent during their next turn. (You see all cards that player could see and make all decisions for them.)";
    CardDefinition {
        key: "msh.construct_a_cosmic_cube",
        scryfall_id: "448de757-ac16-4529-b851-1a1331b821a5",
        printed: PrintedCharacteristics {
            name: "Construct a Cosmic Cube".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Plan".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    },
                    program: vec![
                        Effect::create_tokens("token.villain", 1),
                        Effect::put_counters(ObjectSelector::This, CounterKind::Plan, 1),
                    ]
                    .into(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::NthCounter {
                        kind: CounterKind::Plan,
                        nth: 7,
                    },
                    program: vec![
                        Effect::sacrifice_this(),
                        Effect::if_you_do(vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::ControlPlayer {
                                what: ObjectSelector::Target(TargetSpec::opponent()),
                                duration: PlayerControlDuration::NextTurn,
                            }]
                            .into(),
                        }]),
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn monica_rambeau() -> CardDefinition {
    let rules_text = "Flying, prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\n{2}{R}{W}{W}: Transform Monica Rambeau. Activate only as a sorcery.";
    let other_face_text = "Flying, hexproof, prowess\nWhenever you cast a noncreature spell, put a +1/+1 counter on each other creature you control.";
    use managym_state::{
        ability::{Ability, Actor, Effect, ObjectSelector, TriggerCondition},
        card::ActivatedAbilityDefinition,
        permanent::CounterKind,
    };
    let noncreature_trigger = |effect| Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: None,
        program: vec![effect].into(),
    };
    let prowess = noncreature_trigger(Effect::until_end_of_turn(
        ObjectSelector::This,
        managym_state::effect::Modification::pump(1, 1),
    ));
    CardDefinition {
        key: "msh.monica_rambeau",
        scryfall_id: "3f995518-b12a-4623-9ab3-b79a5cef3cba",
        printed: PrintedCharacteristics {
            name: "Monica Rambeau".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![prowess.clone()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{2}{R}{W}{W}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: rules_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Photon, Living Light".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elemental".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Hexproof]),
            abilities: vec![
                prowess,
                noncreature_trigger(Effect::put_counters(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )),
            ],
            text_box: other_face_text.into(),
            ..Default::default()
        })),
    }
}

const TEAMWORK_REMINDER: &str = "(As an additional cost to cast this spell, you may tap any number of creatures you control with total power";

fn teamwork_text(n: u8, rest: &str) -> String {
    format!("Teamwork {n} {TEAMWORK_REMINDER} {n} or more.)\n{rest}")
}

fn teamwork_cards() -> Vec<CardDefinition> {
    vec![
        agent_maria_hill(),
        atlantis_attacks(),
        cruel_alliance(),
        earths_mightiest_heroes(),
        go_nuts(),
        helicarrier_strike(),
        hulk_smash(),
        murdocks_crusade(),
        repulsor_blast(),
        team_tactics(),
        too_evil_to_stay_dead(),
        we_say_thee_nay(),
        widows_bite(),
    ]
}

/// A Teamwork spell: its cost, types and Teamwork N, around `body`.
fn teamwork_spell(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    types: CardTypes,
    teamwork: u8,
    text: &str,
    body: impl FnOnce(&mut PrintedCharacteristics),
) -> CardDefinition {
    let mut printed = PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(cost)),
        types,
        additional_costs: vec![AdditionalCost::Teamwork(teamwork)],
        text_box: teamwork_text(teamwork, text).into(),
        ..Default::default()
    };
    body(&mut printed);
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

/// "Choose one. If this spell was cast using teamwork, choose both instead."
fn choose_one_or_both(modes: Vec<Vec<Effect>>) -> Effect {
    Effect::Modal(Modes {
        modes,
        when_kicked: Some(WhenKicked::ChooseAll),
        ..Default::default()
    })
}

/// "[Mode one]. If this spell was cast using teamwork, instead [mode two]."
fn teamwork_instead(unkicked: Vec<Effect>, kicked: Vec<Effect>) -> Effect {
    Effect::Modal(Modes {
        modes: vec![unkicked, kicked],
        when_kicked: Some(WhenKicked::Instead),
        ..Default::default()
    })
}

fn on_target(spec: TargetSpec, effects: Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: TargetRequirement::one(spec),
        effects,
    }
}

fn if_teamwork(then: Vec<Effect>, otherwise: Vec<Effect>) -> Effect {
    Effect::If {
        condition: Condition::Kicked,
        then,
        otherwise,
    }
}

fn instant() -> CardTypes {
    CardTypes::new([CardType::Instant])
}

fn sorcery() -> CardTypes {
    CardTypes::new([CardType::Sorcery])
}

fn agent_maria_hill() -> CardDefinition {
    CardDefinition {
        key: "msh.agent_maria_hill",
        scryfall_id: "9e327c67-1cf1-4d82-903c-b41c8e7cf747",
        printed: PrintedCharacteristics {
            name: "Agent Maria Hill".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Spy".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: Some(Toward::Teamwork),
                },
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::draw_cards(1.into()),
                ]
                .into(),
            }],
            text_box: "Whenever Agent Maria Hill becomes tapped to pay a teamwork cost, put a +1/+1 counter on her and draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn atlantis_attacks() -> CardDefinition {
    let permanents = TargetSpec::permanent(CardPredicate::nonland());
    teamwork_spell(
        "msh.atlantis_attacks",
        "40bc4380-055d-4913-93cb-280c9c1d1a87",
        "Atlantis Attacks",
        "{5}{U}{U}",
        sorcery(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Target player creates a 6/5 blue Leviathan creature token with hexproof.\n• Return one or two target nonland permanents to their owners' hands.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    TargetSpec::player(),
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        effects: vec![Effect::create_tokens("token.leviathan_6_5_u_hexproof", 1)],
                    }],
                )],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 1,
                        max: 2,
                        ..TargetRequirement::one(permanents.clone())
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(permanents))],
                }],
            ])];
        },
    )
}

fn cruel_alliance() -> CardDefinition {
    let small = TargetSpec::permanent(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    let any = TargetSpec::creature();
    teamwork_spell(
        "msh.cruel_alliance",
        "d895d5a1-d382-438b-8551-e142bb5142af",
        "Cruel Alliance",
        "{2}{B}",
        sorcery(),
        2,
        "Exile target creature with mana value 3 or less. If this spell was cast using teamwork, instead exile target creature and you gain 3 life.",
        |printed| {
            printed.spell_effects = vec![teamwork_instead(
                vec![on_target(
                    small.clone(),
                    vec![Effect::exile(ObjectSelector::Target(small))],
                )],
                vec![on_target(
                    any.clone(),
                    vec![
                        Effect::exile(ObjectSelector::Target(any)),
                        Effect::gain_life(3),
                    ],
                )],
            )];
        },
    )
}

fn earths_mightiest_heroes() -> CardDefinition {
    let from_top = || ObjectSelector::LibraryTop(Box::new(8.into()));
    let pick = |max: i32| {
        Effect::select_cards(
            from_top(),
            CardPredicate::creature(),
            0,
            EffectValue::Fixed(max),
            vec![
                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
            ],
            vec![Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard)],
        )
    };
    teamwork_spell(
        "msh.earths_mightiest_heroes",
        "b3534144-0738-4bbc-8d77-c78e28ce42eb",
        "Earth's Mightiest Heroes",
        "{4}{G}{G}",
        sorcery(),
        5,
        "Reveal the top eight cards of your library. You may put a creature card from among them onto the battlefield. If this spell was cast using teamwork, put any number of creature cards from among them onto the battlefield instead. Put the rest into your graveyard.",
        |printed| {
            printed.spell_effects = vec![
                Effect::Reveal { what: from_top() },
                if_teamwork(vec![pick(8)], vec![pick(1)]),
            ];
        },
    )
}

/// "Target creature you control deals damage equal to its power to target
/// creature an opponent controls" and "fights", as one mode's two clauses.
fn mine_acts_on_theirs(act: impl FnOnce(ObjectSelector, ObjectSelector) -> Effect) -> Vec<Effect> {
    let mine = TargetSpec::creature_you_control();
    let theirs = TargetSpec::creature_opponent_controls();
    vec![
        on_target(
            mine.clone(),
            vec![Effect::Remember {
                what: ObjectSelector::Target(mine),
            }],
        ),
        on_target(
            theirs.clone(),
            vec![Effect::If {
                condition: Condition::compare(
                    ObjectSelector::Remembered.count(),
                    CompareOp::Ge,
                    1,
                ),
                then: vec![act(ObjectSelector::Remembered, ObjectSelector::Target(theirs))],
                otherwise: Vec::new(),
            }],
        ),
    ]
}

fn go_nuts() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.go_nuts",
        "152a7b5b-2d95-45d3-8fd9-0ca1d5a79f8b",
        "Go Nuts!",
        "{G}",
        sorcery(),
        3,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Put a +1/+1 counter on target creature.\n• Target creature you control fights target creature an opponent controls.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    creature.clone(),
                    vec![Effect::put_counters(
                        ObjectSelector::Target(creature),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                )],
                mine_acts_on_theirs(|first, second| Effect::Fight { first, second }),
            ])];
        },
    )
}

fn helicarrier_strike() -> CardDefinition {
    let combatant = TargetSpec::permanent(CardPredicate {
        in_combat: true,
        ..CardPredicate::creature()
    });
    teamwork_spell(
        "msh.helicarrier_strike",
        "6e518842-ce44-4af2-8f38-89869828294a",
        "Helicarrier Strike",
        "{W}",
        instant(),
        2,
        "Helicarrier Strike deals 2 damage to target attacking or blocking creature. If this spell was cast using teamwork, it deals 4 damage to that creature instead.",
        |printed| {
            let hit = |amount| vec![Effect::deal_damage(amount, ObjectSelector::Target(combatant.clone()))];
            printed.spell_effects = vec![on_target(
                combatant.clone(),
                vec![if_teamwork(hit(4), hit(2))],
            )];
        },
    )
}

fn hulk_smash() -> CardDefinition {
    let artifact = TargetSpec::permanent(
        CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature()),
    );
    teamwork_spell(
        "msh.hulk_smash",
        "0d01bc37-ebf4-4f08-9beb-fef8787f8e7a",
        "HULK SMASH!",
        "{1}{R}",
        instant(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Destroy target noncreature artifact.\n• Target creature you control deals damage equal to its power to target creature an opponent controls.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    artifact.clone(),
                    vec![Effect::destroy(ObjectSelector::Target(artifact))],
                )],
                mine_acts_on_theirs(|source, victim| Effect::DealDamage {
                    amount: source.clone().property(ObjectProperty::Power, Aggregate::Sum),
                    what: victim,
                    by: Some(source),
                }),
            ])];
        },
    )
}

fn murdocks_crusade() -> CardDefinition {
    let big = TargetSpec::permanent(CardPredicate {
        min_toughness: Some(4),
        ..CardPredicate::creature()
    });
    let enchantment = TargetSpec::permanent(CardPredicate {
        min_mana_value: Some(4),
        ..CardPredicate::card_type(CardType::Enchantment)
    });
    teamwork_spell(
        "msh.murdocks_crusade",
        "98df64ca-39c3-47e6-8143-4106c8e9cf59",
        "Murdock's Crusade",
        "{1}{W}",
        sorcery(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Street Justice — Exile target creature with toughness 4 or greater.\n• Legal Justice — Exile target enchantment with mana value 4 or greater.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    big.clone(),
                    vec![Effect::exile(ObjectSelector::Target(big))],
                )],
                vec![on_target(
                    enchantment.clone(),
                    vec![Effect::exile(ObjectSelector::Target(enchantment))],
                )],
            ])];
        },
    )
}

fn repulsor_blast() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.repulsor_blast",
        "837265b0-fc15-4d96-9d6b-fd1c78534262",
        "Repulsor Blast",
        "{3}{R}",
        sorcery(),
        2,
        "Repulsor Blast deals 5 damage to target creature. If this spell was cast using teamwork, it also deals 2 damage to that creature's controller.",
        |printed| {
            printed.spell_effects = vec![on_target(
                creature.clone(),
                vec![
                    Effect::deal_damage(5, ObjectSelector::Target(creature)),
                    if_teamwork(
                        vec![Effect::ForPlayer {
                            player: PlayerSelector::TargetController,
                            effects: vec![Effect::deal_damage(2, ObjectSelector::You)],
                        }],
                        Vec::new(),
                    ),
                ],
            )];
        },
    )
}

fn team_tactics() -> CardDefinition {
    let creature = TargetSpec::creature();
    let gains = |keyword| {
        Effect::until_end_of_turn(
            ObjectSelector::Target(TargetSpec::creature()),
            Modification::AddKeywords(Keywords::of(&[keyword])),
        )
    };
    teamwork_spell(
        "msh.team_tactics",
        "db1c7a71-3d01-4f2a-9b25-2a19bb0d1a56",
        "Team Tactics",
        "{1}{R}",
        instant(),
        1,
        "Target creature gains double strike until end of turn. If this spell was cast using teamwork, that creature also gains trample until end of turn.",
        |printed| {
            printed.spell_effects = vec![on_target(
                creature,
                vec![
                    gains(Keyword::DoubleStrike),
                    if_teamwork(vec![gains(Keyword::Trample)], Vec::new()),
                ],
            )];
        },
    )
}

fn too_evil_to_stay_dead() -> CardDefinition {
    let cheap = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(4),
        ..CardPredicate::creature()
    });
    let any = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let revive = |spec: TargetSpec| {
        vec![on_target(
            spec.clone(),
            vec![Effect::put_onto_battlefield(ObjectSelector::Target(spec), false)],
        )]
    };
    teamwork_spell(
        "msh.too_evil_to_stay_dead",
        "f471e9ce-73bb-4090-98f2-f591c7cf4efe",
        "Too Evil to Stay Dead",
        "{2}{B}",
        sorcery(),
        4,
        "Choose target creature card in your graveyard with mana value 4 or less. If this spell was cast using teamwork, instead choose target creature card in your graveyard. Return the chosen card to the battlefield.",
        |printed| {
            printed.spell_effects = vec![teamwork_instead(revive(cheap), revive(any))];
        },
    )
}

fn we_say_thee_nay() -> CardDefinition {
    let counter = |tax: &str| Effect::CounterUnlessPays {
        x: None,
        cost: PaymentCost::Mana(ManaCost::parse(tax)),
        exile_if: None,
    };
    let mut card = teamwork_spell(
        "msh.we_say_thee_nay",
        "13b70321-75bd-4d44-b9f6-5f062a5dda0f",
        "We Say Thee Nay!",
        "{1}{U}",
        instant(),
        2,
        "Counter target spell unless its controller pays {2}. Counter that spell unless its controller pays {4} instead if this spell was cast using teamwork.",
        |printed| {
            printed.subtypes = vec!["Arcane".into()];
            printed.targeting = vec![TargetRequirement::one(TargetSpec::spell())];
            printed.spell_effects = vec![if_teamwork(vec![counter("{4}")], vec![counter("{2}")])];
        },
    );
    card.printed.types = CardTypes::new([CardType::Instant]);
    card
}

fn widows_bite() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.widows_bite",
        "dbee18af-9ade-4251-81a1-f6e7ffbf480f",
        "Widow's Bite",
        "{1}{B}",
        instant(),
        3,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Target creature gains deathtouch until end of turn.\n• Target creature gets -2/-2 until end of turn.",
        |printed| {
            let on_creature = |modification| {
                vec![on_target(
                    creature.clone(),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(creature.clone()),
                        modification,
                    )],
                )]
            };
            printed.spell_effects = vec![choose_one_or_both(vec![
                on_creature(Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch]))),
                on_creature(Modification::pump(-2, -2)),
            ])];
        },
    )
}
