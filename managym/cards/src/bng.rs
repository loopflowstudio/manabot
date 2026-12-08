//! Born of the Gods.
use managym_cards_shared::temple;
use managym_state::{
    ability::{
        DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue, ObjectSelector,
        PlayerSelector, TargetRequirement, TargetSpec,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    effect::Modification,
    mana::ManaCost,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        searing_blood(),
        temple_of_enlightenment(),
        temple_of_malice(),
        temple_of_plenty(),
        arbiter_of_the_ideal(),
    ]
}

fn searing_blood() -> CardDefinition {
    let text_box = "Searing Blood deals 2 damage to target creature. When that creature dies this turn, Searing Blood deals 3 damage to the creature's controller.";
    CardDefinition {
        key: "bng.searing_blood",
        scryfall_id: "bb43fd07-d281-447d-88bf-c53498c2cf20",
        printed: PrintedCharacteristics {
            name: "Searing Blood".into(),
            mana_cost: Some(ManaCost::parse("{R}{R}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            // The watcher is created before the damage, so a creature this
            // damage kills is still watched as it dies.
            spell_effects: vec![
                Effect::CreateDelayedTrigger {
                    intervening_if: None,
                    x: None,
                    remember: Some(ObjectSelector::Target(TargetSpec::creature())),
                    event: DelayedEvent::Dies,
                    frequency: DelayedFrequency::Once,
                    expiry: DelayedExpiry::ThisTurn,
                    program: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::TriggeringPlayer,
                        amount: EffectValue::Fixed(3),
                    }]
                    .into(),
                },
                Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::creature())),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn temple_of_enlightenment() -> CardDefinition {
    temple(
        "bng.temple_of_enlightenment",
        "c657a645-f454-4eaf-be0d-15c9989fa4ef",
        "Temple of Enlightenment",
        ["W", "U"],
    )
}

fn temple_of_malice() -> CardDefinition {
    temple(
        "bng.temple_of_malice",
        "52f50818-aede-4667-883a-e0339d86d870",
        "Temple of Malice",
        ["B", "R"],
    )
}

fn temple_of_plenty() -> CardDefinition {
    temple(
        "bng.temple_of_plenty",
        "b0830054-b140-49c3-90cb-24e2502757be",
        "Temple of Plenty",
        ["G", "W"],
    )
}

fn arbiter_of_the_ideal() -> CardDefinition {
    use managym_state::{
        ability::{Ability, Condition, TriggerCondition, TriggerSubject},
        card::{Keyword, Keywords},
        permanent::CounterKind,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let text_box = "Flying\nInspired — Whenever this creature becomes untapped, reveal the top card of your library. If it's an artifact, creature, or land card, you may put it onto the battlefield with a manifestation counter on it. That permanent is an enchantment in addition to its other types.";
    CardDefinition {
        key: "bng.arbiter_of_the_ideal",
        scryfall_id: "32e58ba3-4202-4f91-b27f-7528d27c1d5c",
        printed: PrintedCharacteristics {
            name: "Arbiter of the Ideal".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Sphinx".into()],
            keywords: Keywords::of(&[Keyword::Flying]),
            power: Some(4),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesUntapped {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                program: vec![
                    Effect::RevealLibraryTop,
                    Effect::If {
                        condition: Condition::CardsThisWayMatch(CardPredicate {
                            card_types_any: vec![
                                CardType::Artifact,
                                CardType::Creature,
                                CardType::Land,
                            ],
                            ..Default::default()
                        }),
                        then: vec![Effect::choose_one(vec![
                            vec![Effect::Move {
                                what: ObjectSelector::LibraryTop(Box::new(1.into())),
                                to: ZoneType::Battlefield,
                                with_counter: Some(CounterKind::Manifestation.into()),
                                entry_modifications: vec![Modification::AddTypes(vec![
                                    CardType::Enchantment,
                                ])],
                                unrevealed: false,
                                face_down: false,
                                library_end: None,
                                tapped: false,
                                transformed: false,
                                attacking: false,
                                under: None,
                                linked: None,
                                attacking_player: None,
                                attach_to: None,
                            }],
                            vec![],
                        ])],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
