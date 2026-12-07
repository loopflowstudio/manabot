//! Bloomburrow.
use managym_state::effect::Modification;
use managym_state::{
    ability::{
        Ability, Actor, CompareOp, Condition, Effect, EffectValue, ObjectSelector, PaymentCost,
        PlayerSelector, TargetSpec, TriggerCondition, TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition,
        CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        three_tree_mascot(),
        bakersbane_duo(),
        diresight(),
        feed_the_cycle(),
        lunar_convocation(),
        savor(),
        bark_knuckle_boxer(),
    ]
}

fn bakersbane_duo() -> CardDefinition {
    CardDefinition {
        key: "blb.bakersbane_duo",
        scryfall_id: "5309354f-1ff4-4fa9-9141-01ea2f7588ab",
        printed: PrintedCharacteristics {
            name: "Bakersbane Duo".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Squirrel".into(), "Raccoon".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield { subject: managym_state::ability::TriggerSubject::This, per: managym_state::ability::Per::Object, },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.food", 1)].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Expend(4),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1))].into(),
                },
            ],
            text_box: "When this creature enters, create a Food token.\nWhenever you expend 4, this creature gets +1/+1 until end of turn. (You expend 4 as you spend your fourth total mana to cast spells during a turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lunar_convocation() -> CardDefinition {
    let you_did = |quantity| Condition::Compare {
        left: Box::new(EffectValue::this_turn_count(PlayerSelector::You, quantity)),
        op: CompareOp::Gt,
        right: Box::new(EffectValue::Fixed(0)),
    };
    let gained = || you_did(TurnCount::LifeGained);
    let end_step = |condition, effect| Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(condition),
        program: vec![effect].into(),
    };
    CardDefinition {
        key: "blb.lunar_convocation",
        scryfall_id: "a9ee50d4-c878-457b-964d-29c039ce9852",
        printed: PrintedCharacteristics {
            name: "Lunar Convocation".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                end_step(gained(), Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(1),
                }),
                end_step(Condition::AllOf(vec![gained(), you_did(TurnCount::LifeLost)]), Effect::create_tokens("token.bat", 1)),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(2)],
                mana_cost: ManaCost::parse("{1}{B}"),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            text_box: "At the beginning of your end step, if you gained life this turn, each opponent loses 1 life.\nAt the beginning of your end step, if you gained and lost life this turn, create a 1/1 black Bat creature token with flying.\n{1}{B}, Pay 2 life: Draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn savor() -> CardDefinition {
    let text_box = "Target creature gets -2/-2 until end of turn. Create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")";

    CardDefinition {
        key: "blb.savor",
        scryfall_id: "1397f689-dca1-4d35-864b-92c5606afb9a",
        printed: PrintedCharacteristics {
            name: "Savor".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::pump(-2, -2),
                ),
                Effect::create_tokens("token.food", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diresight() -> CardDefinition {
    let text_box = "Surveil 2, then draw two cards. You lose 2 life. (To surveil 2, look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)";
    CardDefinition {
        key: "blb.diresight",
        scryfall_id: "fada29c0-5293-40a4-b36d-d073ee99e650",
        printed: PrintedCharacteristics {
            name: "Diresight".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Surveil { count: 2 },
                Effect::draw_cards(EffectValue::Fixed(2)),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(2),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn feed_the_cycle() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, forage or pay {B}. (To forage, exile three cards from your graveyard or sacrifice a Food.)\nDestroy target creature or planeswalker.";
    CardDefinition {
        key: "blb.feed_the_cycle",
        scryfall_id: "7e017ff8-2936-4a1b-bece-00004cfbad06",
        printed: PrintedCharacteristics {
            name: "Feed the Cycle".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Forage,
                PaymentCost::Mana(ManaCost::parse("{B}")),
            ]))],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                    ..Default::default()
                }),
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn three_tree_mascot() -> CardDefinition {
    use managym_state::{
        card::{Keyword, Keywords},
        mana::Mana,
    };
    CardDefinition {
key: "blb.three_tree_mascot",
scryfall_id: "aaced75b-6e07-457c-8ea2-f74d99710d15",
printed: PrintedCharacteristics {
name: "Three Tree Mascot".into(),
mana_cost: Some(ManaCost::parse("{2}")),
types: CardTypes::new([CardType::Artifact, CardType::Creature]),
subtypes: vec!["Shapeshifter".into()],
power: Some(2),
toughness: Some(1),
keywords: Keywords::of(&[Keyword::Changeling]),
activated_abilities: vec![ActivatedAbilityDefinition {
 restrictions: ActivationRestrictions::once_each_turn(), mana_cost: ManaCost::parse("{1}"),
effects: vec![Effect::mana_choice(["W", "U", "B", "R", "G"].map(Mana::parse))],
..Default::default()
}],
text_box: "Changeling (This card is every creature type.)\n{1}: Add one mana of any color. Activate only once each turn.".into(),
..Default::default()
},
..Default::default()
}
}

fn bark_knuckle_boxer() -> CardDefinition {
    let text_box = "Whenever you expend 4, this creature gains indestructible until end of turn. (You expend 4 as you spend your fourth total mana to cast spells during a turn.)";
    CardDefinition {
        key: "blb.bark_knuckle_boxer",
        scryfall_id: "582637a9-6aa0-4824-bed7-d5fc91bda35e",
        printed: PrintedCharacteristics {
            name: "Bark-Knuckle Boxer".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Raccoon".into(), "Berserker".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Expend(4),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
