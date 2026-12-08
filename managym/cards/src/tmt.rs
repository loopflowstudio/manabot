//! Teenage Mutant Ninja Turtles.
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue, ObjectClause, ObjectSelector,
        PlayerQuantity, PlayerSelector, TargetSpec, TriggerCondition, TurnStep,
    },
    card::{AdditionalCost, CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        michelangelo_game_master(),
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
