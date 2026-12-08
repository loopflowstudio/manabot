//! Return to Ravnica.
use managym_cards_shared::guildgate;
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Effect, ObjectSelector, PlayerSelector, TargetSpec, TriggerCondition,
        TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, Restriction, StaticAbility,
    },
    effect::Modification,
    mana::{Mana, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        desecration_demon(),
        rogues_passage(),
        guttersnipe(),
        azorius_guildgate(),
        fencing_ace(),
        golgari_guildgate(),
        izzet_guildgate(),
        rakdos_guildgate(),
        selesnya_guildgate(),
        chromatic_lantern(),
    ]
}

fn desecration_demon() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of each combat, any opponent may sacrifice a creature of their choice. If a player does, tap this creature and put a +1/+1 counter on it.";
    CardDefinition {
        key: "rtr.desecration_demon",
        scryfall_id: "8242fade-754c-4404-b3fb-f3cccf84b3b6",
        printed: PrintedCharacteristics {
            name: "Desecration Demon".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Demon".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::AnyPlayer),
                intervening_if: None,
                program: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::may_sacrifice(CardPredicate::creature(), false)],
                    },
                    Effect::if_you_do(vec![
                        Effect::Tap {
                            what: ObjectSelector::This,
                        },
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ]),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fencing_ace() -> CardDefinition {
    let text_box =
        "Double strike (This creature deals both first-strike and regular combat damage.)";

    CardDefinition {
        key: "rtr.fencing_ace",
        scryfall_id: "a42d3066-f4ec-4d28-83ab-e48141206c72",
        printed: PrintedCharacteristics {
            name: "Fencing Ace".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn azorius_guildgate() -> CardDefinition {
    guildgate(
        "rtr.azorius_guildgate",
        "984e37df-0734-493a-a958-f519a0c98580",
        "Azorius Guildgate",
        ["W", "U"],
    )
}

fn golgari_guildgate() -> CardDefinition {
    guildgate(
        "rtr.golgari_guildgate",
        "8fe2fd1a-f7d3-48b4-bad8-be5ee45d6121",
        "Golgari Guildgate",
        ["B", "G"],
    )
}

fn izzet_guildgate() -> CardDefinition {
    guildgate(
        "rtr.izzet_guildgate",
        "6951d84f-2d3c-4203-8d31-e08f4bc707f0",
        "Izzet Guildgate",
        ["U", "R"],
    )
}

fn rakdos_guildgate() -> CardDefinition {
    guildgate(
        "rtr.rakdos_guildgate",
        "207048f5-268b-4cdb-b4e7-c8282cac1b28",
        "Rakdos Guildgate",
        ["B", "R"],
    )
}

fn selesnya_guildgate() -> CardDefinition {
    guildgate(
        "rtr.selesnya_guildgate",
        "ff61d4e4-3c8c-48f7-a994-ec2317bbd9a0",
        "Selesnya Guildgate",
        ["G", "W"],
    )
}

fn guttersnipe() -> CardDefinition {
    let text_box = "Whenever you cast an instant or sorcery spell, this creature deals 2 damage to each opponent.";
    CardDefinition {
        key: "rtr.guttersnipe",
        scryfall_id: "9d8590ea-512c-4e09-97cc-7f07d0706f2b",
        printed: PrintedCharacteristics {
            name: "Guttersnipe".into(),
            subtypes: vec!["Goblin".into(), "Shaman".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::instant_or_sorcery()),
                intervening_if: None,
                program: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rogues_passage() -> CardDefinition {
    CardDefinition {
        key: "rtr.rogues_passage",
        scryfall_id: "f416e36a-15cb-43c8-b27f-82f65a95ddef",
        printed: PrintedCharacteristics {
            name: "Rogue's Passage".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
                ..Default::default()
            }],
            text_box: "{T}: Add {C}.\n{4}, {T}: Target creature can't be blocked this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chromatic_lantern() -> CardDefinition {
    let text_box = "Lands you control have \"{T}: Add one mana of any color.\"\n{T}: Add one mana of any color.";
    CardDefinition {
        key: "rtr.chromatic_lantern",
        scryfall_id: "57f4e0f0-13d1-43ed-8d95-13cff94a26e7",
        printed: PrintedCharacteristics {
            name: "Chromatic Lantern".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::GrantsAnyColorManaAbility(CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
