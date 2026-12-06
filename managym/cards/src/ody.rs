//! Odyssey.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::permission::{PlayCost, PlayDuration, PlayTerms};
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectSelector, PlayerSelector, TargetRequirement,
        TargetSpec, TriggerCondition,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, ManaAbility,
        PrintedCharacteristics, StaticAbility,
    },
    mana::{Mana, ManaCost},
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        zombify(),
        entomb(),
        standstill(),
        tarnished_citadel(),
        recoup(),
        syncopate(),
    ]
}

fn entomb() -> CardDefinition {
    let text_box =
        "Search your library for a card, put that card into your graveyard, then shuffle.";
    CardDefinition {
        key: "ody.entomb",
        scryfall_id: "f60a2091-fb97-4f04-911b-fce9b6351044",
        printed: PrintedCharacteristics {
            name: "Entomb".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::search_library(
                CardPredicate::default(),
                EffectValue::Fixed(1),
                vec![Effect::move_to(
                    ObjectSelector::Selected,
                    ZoneType::Graveyard,
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn standstill() -> CardDefinition {
    let text_box = "When a player casts a spell, sacrifice this enchantment. If you do, each of that player's opponents draws three cards.";
    CardDefinition {
        key: "ody.standstill",
        scryfall_id: "3ede3f6f-e642-4fe4-aa37-0f01cdf4d149",
        printed: PrintedCharacteristics {
            name: "Standstill".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::AnyPlayer, CardPredicate::default()),
                program: vec![
                    Effect::sacrifice_this(),
                    Effect::if_you_do(vec![Effect::DrawCards {
                        who: PlayerSelector::TriggeringPlayersOpponents,
                        count: 3.into(),
                    }]),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tarnished_citadel() -> CardDefinition {
    let text_box =
        "{T}: Add {C}.\n{T}: Add one mana of any color. This land deals 3 damage to you.";
    CardDefinition {
        key: "ody.tarnished_citadel",
        scryfall_id: "30375d24-ccfe-47a2-babd-1bda0a6298fe",
        printed: PrintedCharacteristics {
            name: "Tarnished Citadel".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::any_color_mana(),
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::You,
                        amount: EffectValue::Fixed(3),
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zombify() -> CardDefinition {
    let text_box = "Return target creature card from your graveyard to the battlefield.";
    CardDefinition {
        key: "ody.zombify",
        scryfall_id: "513a2a6f-9ae6-42cb-b75f-6b45fc35f36e",
        printed: PrintedCharacteristics {
            name: "Zombify".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(TargetSpec::graveyard_card_you_own(
                    CardPredicate::creature(),
                )),
                false,
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn recoup() -> CardDefinition {
    let text_box = "Target sorcery card in your graveyard gains flashback until end of turn. The flashback cost is equal to its mana cost. (Mana cost includes color.)\nFlashback {3}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    CardDefinition {
        key: "ody.recoup",
        scryfall_id: "431145f8-64e9-4e7d-998a-21fe55f49e01",
        printed: PrintedCharacteristics {
            name: "Recoup".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::GrantPlay {
                what: ObjectSelector::Target(TargetSpec::graveyard_card_you_own(
                    CardPredicate::card_type(CardType::Sorcery),
                )),
                until: PlayDuration::ThisTurn,
                terms: Box::new(PlayTerms::flashback(PlayCost::OwnManaCost)),
            }],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{3}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn syncopate() -> CardDefinition {
    let text_box = "Counter target spell unless its controller pays {X}. If that spell is countered this way, exile it instead of putting it into its owner's graveyard.";
    CardDefinition {
        key: "ody.syncopate",
        scryfall_id: "b7850794-4c85-4844-a461-650cd4eaec93",
        printed: PrintedCharacteristics {
            name: "Syncopate".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::CounterUnlessPays {
                x: None,
                cost: PaymentCost::Mana(ManaCost::parse("{X}")),
                exile_if: Some(CardPredicate::default()),
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
