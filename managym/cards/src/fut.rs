//! Future Sight.
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectSelector, PlayerSelector, TriggerCondition,
        TurnStep,
    },
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, LayerValue, ManaAbility,
        PrintedCharacteristics, SourceQuality, StaticAbility, StaticKeywordGrant, StaticScope,
    },
    effect::Modification,
    mana::{Color, Mana, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        thornweald_archer(),
        rites_of_flourishing(),
        scout_s_warning(),
        akroma_s_memorial(),
        tarmogoyf(),
        muraganda_petroglyphs(),
        dryad_arbor(),
    ]
}

fn akroma_s_memorial() -> CardDefinition {
    let text_box = "Creatures you control have flying, first strike, vigilance, trample, haste, and protection from black and from red.";
    let creatures = StaticScope::YouControl(CardPredicate::creature());
    CardDefinition {
        key: "fut.akroma_s_memorial",
        scryfall_id: "d2cb3bdf-dff5-4285-ad67-ae7ca84c9fbc",
        printed: PrintedCharacteristics {
            name: "Akroma's Memorial".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: creatures.clone(),
                    condition: None,
                    keywords: Keywords::of(&[
                        Keyword::Flying,
                        Keyword::FirstStrike,
                        Keyword::Vigilance,
                        Keyword::Trample,
                        Keyword::Haste,
                    ]),
                }),
                StaticAbility::continuous(
                    creatures,
                    None,
                    [Color::Black, Color::Red]
                        .into_iter()
                        .map(|color| {
                            Modification::GrantStatic(Box::new(StaticAbility::Protection(
                                SourceQuality::Color(color),
                            )))
                        })
                        .collect(),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scout_s_warning() -> CardDefinition {
    let text_box =
        "The next creature card you play this turn can be played as though it had flash.\nDraw a card.";
    CardDefinition {
        key: "fut.scout_s_warning",
        scryfall_id: "e6639e3d-b0c4-4c08-83d5-f3fc58fac9b2",
        printed: PrintedCharacteristics {
            name: "Scout's Warning".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(ObjectSelector::You, Modification::NextCreatureCastFlash),
                Effect::DrawCards {
                    count: EffectValue::Fixed(1),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rites_of_flourishing() -> CardDefinition {
    let text_box = "At the beginning of each player's draw step, that player draws an additional card.\nEach player may play an additional land on each of their turns.";
    CardDefinition {
        key: "fut.rites_of_flourishing",
        scryfall_id: "811458c7-dcdc-43ef-8c3e-a90e21ce315e",
        printed: PrintedCharacteristics {
            name: "Rites of Flourishing".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Draw, Actor::AnyPlayer),
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::DrawCards {
                        count: EffectValue::Fixed(1),
                    }],
                }],
            }],
            statics: vec![StaticAbility::AdditionalLandPlayEachPlayer],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thornweald_archer() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)\nDeathtouch (Any amount of damage this deals to a creature is enough to destroy it.)";
    CardDefinition {
        key: "fut.thornweald_archer",
        scryfall_id: "783a50a0-9394-4d97-856f-21eb126a0018",
        printed: PrintedCharacteristics {
            name: "Thornweald Archer".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Archer".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Deathtouch]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tarmogoyf() -> CardDefinition {
    CardDefinition {
        key: "fut.tarmogoyf",
        scryfall_id: "b6876d9e-0908-43ac-8542-09c7aa02b5ba",
        printed: tarmogoyf_printed(),
        ..Default::default()
    }
}

/// Disa's named token uses the card's Oracle characteristics (CR 111.11).
pub(super) fn tarmogoyf_printed() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Tarmogoyf".into(),
        mana_cost: Some(ManaCost::parse("{1}{G}")),
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Lhurgoyf".into()],
        statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
            power: Some(LayerValue::GraveyardCardTypes { offset: 0 }),
            toughness: Some(LayerValue::GraveyardCardTypes { offset: 1 }),
        }])],
        text_box: "Tarmogoyf's power is equal to the number of card types among cards in all graveyards and its toughness is equal to that number plus 1.".into(),
        ..Default::default()
    }
}

fn muraganda_petroglyphs() -> CardDefinition {
    CardDefinition {
        key: "fut.muraganda_petroglyphs",
        scryfall_id: "4091524c-569c-4668-b18a-7f869b1169f3",
        printed: PrintedCharacteristics {
            name: "Muraganda Petroglyphs".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::All(CardPredicate {
                    no_abilities: true,
                    ..CardPredicate::creature()
                }),
                None,
                vec![Modification::pump(2, 2)],
            )],
            text_box: "Creatures with no abilities get +2/+2.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dryad_arbor() -> CardDefinition {
    CardDefinition {
        key: "fut.dryad_arbor",
        scryfall_id: "8cee476d-42e1-4997-87af-73e18f542167",
        printed: PrintedCharacteristics {
            name: "Dryad Arbor".into(),
            types: CardTypes::new([CardType::Land, CardType::Creature]),
            subtypes: vec!["Forest".into(), "Dryad".into()],
            color_override: Some([Color::Green].into()),
            mana_abilities: vec![ManaAbility { mana: Mana::parse("G") }],
            power: Some(1),
            toughness: Some(1),
            text_box: "(This land isn't a spell, it's affected by summoning sickness, and it has \"{T}: Add {G}.\")".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
