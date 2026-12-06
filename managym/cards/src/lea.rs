//! Limited Edition Alpha.
use managym_cards_shared::{lightning_bolt_printed, swords_to_plowshares_printed};
use managym_state::{
    ability::{
        CopyTargets, Effect, EffectValue, ObjectSelector, PlayerSelector, Scope, TargetSpec,
    },
    card::{
        ActivatedAbilityDefinition, BlockRestriction, CardDefinition, CardType, CardTypes, Keyword,
        Keywords, ManaAbility, PrintedCharacteristics, ReplacementEffect, Restriction,
        StaticAbility, StaticRestriction, StaticScope,
    },
    effect::{CopyException, Modification},
    mana::{Color, Mana, ManaCost},
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        juggernaut(),
        unsummon(),
        giant_growth(),
        disenchant(),
        fire_elemental(),
        ancestral_recall(),
        clone(),
        counterspell(),
        craw_wurm(),
        dark_ritual(),
        forest(),
        giant_spider(),
        gray_ogre(),
        hill_giant(),
        island(),
        lightning_bolt(),
        llanowar_elves(),
        mountain(),
        plains(),
        savannah_lions(),
        serra_angel(),
        shivan_dragon(),
        sol_ring(),
        swamp(),
        swords_to_plowshares(),
        wall_of_stone(),
        war_mammoth(),
        howling_mine(),
        fork(),
        copy_artifact(),
        mind_twist(),
    ]
}

fn dark_ritual() -> CardDefinition {
    CardDefinition {
        key: "lea.dark_ritual",
        scryfall_id: "ebb6664d-23ca-456e-9916-afcd6f26aa7f",
        printed: PrintedCharacteristics {
            name: "Dark Ritual".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::add_mana(Mana::parse("BBB"))],
            text_box: "Add {B}{B}{B}.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mind_twist() -> CardDefinition {
    CardDefinition {
        key: "lea.mind_twist",
        scryfall_id: "eee9e106-a248-49d2-b8c8-6bbcd56ce739",
        printed: PrintedCharacteristics {
            name: "Mind Twist".into(),
            mana_cost: Some(ManaCost::parse("{X}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::discard_at_random(
                ObjectSelector::TargetPlayersZone {
                    spec: Box::new(TargetSpec::player()),
                    zone: ZoneType::Hand,
                },
                EffectValue::X,
            )],
            text_box: "Target player discards X cards at random.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fork() -> CardDefinition {
    CardDefinition {
        key: "lea.fork",
        scryfall_id: "e6b43916-fe2d-417a-a550-d7c795023297",
        printed: PrintedCharacteristics {
            name: "Fork".into(),
            mana_cost: Some(ManaCost::parse("{R}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::CopySpell {
                what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate::instant_or_sorcery())),
                exceptions: vec![CopyException::SetColors([Color::Red].into_iter().collect())],
                targets: CopyTargets::MayChooseNew,
            }],
            text_box: "Copy target instant or sorcery spell, except that the copy is red. You may choose new targets for the copy.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swords_to_plowshares() -> CardDefinition {
    CardDefinition {
        key: "lea.swords_to_plowshares",
        scryfall_id: "386ea9eb-abc1-4862-aa2d-8fb808d79490",
        printed: swords_to_plowshares_printed(),
        ..Default::default()
    }
}

fn copy_artifact() -> CardDefinition {
    CardDefinition {
        key: "lea.copy_artifact",
        scryfall_id: "fd5ed955-1193-4e6a-a3e2-f54c1f9bf063",
        printed: PrintedCharacteristics {
            name: "Copy Artifact".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This {
                    scope: Scope::BATTLEFIELD,
                    predicate: CardPredicate::card_type(CardType::Artifact),
                },
                exceptions: vec![CopyException::AddTypes(vec![CardType::Enchantment])],
                additional_counters: None,
            }],
            text_box: "You may have this enchantment enter as a copy of any artifact on the battlefield, except it's an enchantment in addition to its other types.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ancestral_recall() -> CardDefinition {
    let text_box = "Target player draws three cards.";

    CardDefinition {
        key: "lea.ancestral_recall",
        scryfall_id: "70e7ddf2-5604-41e7-bb9d-ddd03d3e9d0b",
        printed: PrintedCharacteristics {
            name: "Ancestral Recall".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::DrawCards {
                who: PlayerSelector::Target(Box::new(TargetSpec::player())),
                count: 3.into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn counterspell() -> CardDefinition {
    let text_box = "Counter target spell.";

    CardDefinition {
        key: "lea.counterspell",
        scryfall_id: "0df55e3f-14de-46ef-b6b1-616618724d9e",
        printed: PrintedCharacteristics {
            name: "Counterspell".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn craw_wurm() -> CardDefinition {
    let text_box = "";

    CardDefinition {
        key: "lea.craw_wurm",
        scryfall_id: "bfed1a95-bd67-4e16-a781-81866028af2f",
        printed: PrintedCharacteristics {
            name: "Craw Wurm".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wurm".into()],
            power: Some(6),
            toughness: Some(4),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn forest() -> CardDefinition {
    let text_box = "({T}: Add {G}.)";

    CardDefinition {
        key: "lea.forest",
        scryfall_id: "6f1c8cb0-38eb-408b-94e8-16db83999b3b",
        printed: PrintedCharacteristics {
            name: "Forest".into(),
            types: CardTypes::new([CardType::Land]),
            supertypes: vec!["basic".into()],
            subtypes: vec!["Forest".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn giant_spider() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)";

    CardDefinition {
        key: "lea.giant_spider",
        scryfall_id: "77636b4c-faea-4bf5-b88c-dd5bb88dc930",
        printed: PrintedCharacteristics {
            name: "Giant Spider".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gray_ogre() -> CardDefinition {
    let text_box = "";

    CardDefinition {
        key: "lea.gray_ogre",
        scryfall_id: "73ae5276-b607-4f23-a9d2-e8cc7b8e3693",
        printed: PrintedCharacteristics {
            name: "Gray Ogre".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Ogre".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hill_giant() -> CardDefinition {
    let text_box = "";

    CardDefinition {
        key: "lea.hill_giant",
        scryfall_id: "0ddb98e8-13fe-4786-83f7-b72c56db135a",
        printed: PrintedCharacteristics {
            name: "Hill Giant".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Giant".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn island() -> CardDefinition {
    let text_box = "({T}: Add {U}.)";

    CardDefinition {
        key: "lea.island",
        scryfall_id: "90a57c0e-fa61-45ef-955d-d296403967d5",
        printed: PrintedCharacteristics {
            name: "Island".into(),
            types: CardTypes::new([CardType::Land]),
            supertypes: vec!["basic".into()],
            subtypes: vec!["Island".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("U"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lightning_bolt() -> CardDefinition {
    CardDefinition {
        key: "lea.lightning_bolt",
        scryfall_id: "d573ef03-4730-45aa-93dd-e45ac1dbaf4a",
        printed: lightning_bolt_printed(),
        ..Default::default()
    }
}

fn llanowar_elves() -> CardDefinition {
    let text_box = "{T}: Add {G}.";

    CardDefinition {
        key: "lea.llanowar_elves",
        scryfall_id: "d4f1cc9e-4f99-4c26-ac1b-8ef069fa8ceb",
        printed: PrintedCharacteristics {
            name: "Llanowar Elves".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(1),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mountain() -> CardDefinition {
    let text_box = "({T}: Add {R}.)";

    CardDefinition {
        key: "lea.mountain",
        scryfall_id: "eace2c85-976c-425e-9800-5a6ccbd91b56",
        printed: PrintedCharacteristics {
            name: "Mountain".into(),
            types: CardTypes::new([CardType::Land]),
            supertypes: vec!["basic".into()],
            subtypes: vec!["Mountain".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("R"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn plains() -> CardDefinition {
    let text_box = "({T}: Add {W}.)";

    CardDefinition {
        key: "lea.plains",
        scryfall_id: "b1623d57-4729-4796-b3f7-f1837a05c6ed",
        printed: PrintedCharacteristics {
            name: "Plains".into(),
            types: CardTypes::new([CardType::Land]),
            supertypes: vec!["basic".into()],
            subtypes: vec!["Plains".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("W"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn savannah_lions() -> CardDefinition {
    let text_box = "";

    CardDefinition {
        key: "lea.savannah_lions",
        scryfall_id: "d05b92bd-797e-413f-a8b0-32e0937a1ee0",
        printed: PrintedCharacteristics {
            name: "Savannah Lions".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into()],
            power: Some(2),
            toughness: Some(1),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn serra_angel() -> CardDefinition {
    let text_box = "Flying\nVigilance (Attacking doesn't cause this creature to tap.)";

    CardDefinition {
        key: "lea.serra_angel",
        scryfall_id: "f8ac5006-91bd-4803-93da-f87cf196dd2f",
        printed: PrintedCharacteristics {
            name: "Serra Angel".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Angel".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shivan_dragon() -> CardDefinition {
    let text_box = "Flying\n{R}: This creature gets +1/+0 until end of turn.";

    CardDefinition {
        key: "lea.shivan_dragon",
        scryfall_id: "fefbf149-f988-4f8b-9f53-56f5878116a6",
        printed: PrintedCharacteristics {
            name: "Shivan Dragon".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 0),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swamp() -> CardDefinition {
    let text_box = "({T}: Add {B}.)";

    CardDefinition {
        key: "lea.swamp",
        scryfall_id: "6176936d-72e2-4205-8871-4c5a4f1cb2d8",
        printed: PrintedCharacteristics {
            name: "Swamp".into(),
            types: CardTypes::new([CardType::Land]),
            supertypes: vec!["basic".into()],
            subtypes: vec!["Swamp".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("B"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wall_of_stone() -> CardDefinition {
    let text_box = "Defender (This creature can't attack.)";

    CardDefinition {
        key: "lea.wall_of_stone",
        scryfall_id: "140e567c-6e4a-42b0-8084-d6c9695ae802",
        printed: PrintedCharacteristics {
            name: "Wall of Stone".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(8),
            keywords: Keywords::of(&[Keyword::Defender]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn war_mammoth() -> CardDefinition {
    let text_box = "Trample";

    CardDefinition {
        key: "lea.war_mammoth",
        scryfall_id: "c8d6081e-f686-4263-a0a2-21c0d9af5fdb",
        printed: PrintedCharacteristics {
            name: "War Mammoth".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elephant".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sol_ring() -> CardDefinition {
    let text_box = "{T}: Add {C}{C}.";
    CardDefinition {
        key: "lea.sol_ring",
        scryfall_id: "c4300d24-1cae-4dd5-be7e-38cc677cf5bd",
        printed: PrintedCharacteristics {
            name: "Sol Ring".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("CC"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn clone() -> CardDefinition {
    let text_box = "You may have this creature enter as a copy of any creature on the battlefield.";
    CardDefinition {
        key: "lea.clone",
        scryfall_id: "f00d33dd-4eb2-4446-9813-1923d8e2d2f3",
        printed: PrintedCharacteristics {
            name: "Clone".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(0),
            toughness: Some(0),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This {
                    scope: Scope::BATTLEFIELD,
                    predicate: CardPredicate::creature(),
                },
                exceptions: vec![],
                additional_counters: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_elemental() -> CardDefinition {
    CardDefinition {
        key: "lea.fire_elemental",
        scryfall_id: "da237992-2919-4e37-8f56-2164095f59b5",
        printed: PrintedCharacteristics {
            name: "Fire Elemental".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into()],
            power: Some(5),
            toughness: Some(4),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn disenchant() -> CardDefinition {
    CardDefinition {
        key: "lea.disenchant",
        scryfall_id: "2722d7e2-61c6-4934-9c21-875ee78fd06c",
        printed: PrintedCharacteristics {
            name: "Disenchant".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                    ..Default::default()
                }),
            ))],
            text_box: "Destroy target artifact or enchantment.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn giant_growth() -> CardDefinition {
    CardDefinition {
        key: "lea.giant_growth",
        scryfall_id: "367dbefe-3366-408e-9fcf-7dc00f8cc201",
        printed: PrintedCharacteristics {
            name: "Giant Growth".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(3, 3),
            )],
            text_box: "Target creature gets +3/+3 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unsummon() -> CardDefinition {
    let text_box = "Return target creature to its owner's hand.";
    CardDefinition {
        key: "lea.unsummon",
        scryfall_id: "8512f2c1-6361-4b79-843f-80b6bceeeb99",
        printed: PrintedCharacteristics {
            name: "Unsummon".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                TargetSpec::creature(),
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn juggernaut() -> CardDefinition {
    let text_box =
        "This creature attacks each combat if able.\nThis creature can't be blocked by Walls.";
    CardDefinition {
        key: "lea.juggernaut",
        scryfall_id: "dcd6a291-5282-4f49-8203-d9b416083c48",
        printed: PrintedCharacteristics {
            name: "Juggernaut".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Juggernaut".into()],
            power: Some(5),
            toughness: Some(3),
            statics: vec![
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::This,
                    kind: Restriction::AttacksEachCombat,
                    unless: None,
                }),
                StaticAbility::BlockRestriction(BlockRestriction::CantBeBlockedBy(
                    CardPredicate::subtype("Wall"),
                )),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn howling_mine() -> CardDefinition {
    use managym_state::ability::{
        Ability, Actor, Condition, PlayerSelector, TriggerCondition, TurnStep,
    };

    let text_box = "At the beginning of each player's draw step, if this artifact is untapped, that player draws an additional card.";
    CardDefinition {
        key: "lea.howling_mine",
        scryfall_id: "51f8f6e1-a451-4262-90d3-5107caf54175",
        printed: PrintedCharacteristics {
            name: "Howling Mine".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Draw, Actor::AnyPlayer),
                intervening_if: Some(Condition::Not(Box::new(Condition::SourceTapped))),
                program: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
