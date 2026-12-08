//! Magic 2011.
use managym_state::{
    ability::{
        Ability, Effect, LinkedExile, ObjectSelector, TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, CardDefinition, CardType, CardTypes, Keyword,
        Keywords, PrintedCharacteristics,
    },
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

fn diminish() -> CardDefinition {
    CardDefinition {
        key: "m11.diminish",
        scryfall_id: "298a8e4c-2bcf-4302-bef8-f126fe865f08",
        printed: PrintedCharacteristics {
            name: "Diminish".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::base_pt(Some(1), Some(1)),
            )],
            text_box: "Target creature has base power and toughness 1/1 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        diminish(),
        primeval_titan(),
        CardDefinition {
            key: "m11.ajanis_pridemate",
            scryfall_id: "f70d1452-6b61-4c63-841f-4256ac498e9f",
            printed: PrintedCharacteristics {
                name: "Ajani's Pridemate".into(),
                mana_cost: Some(ManaCost::parse("{1}{W}")),
                types: CardTypes::new([CardType::Creature]),
                subtypes: vec!["Cat".into(), "Soldier".into()],
                power: Some(2),
                toughness: Some(2),
                abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                ))],
                text_box: "Whenever you gain life, put a +1/+1 counter on this creature.".into(),
                ..Default::default()
            },
            ..Default::default()
        },
        reassembling_skeleton(),
        hoarding_dragon(),
        redirect(),
    ]
}

fn reassembling_skeleton() -> CardDefinition {
    let rules_text = "{1}{B}: Return this card from your graveyard to the battlefield tapped.";
    CardDefinition {
        key: "m11.reassembling_skeleton",
        scryfall_id: "a2ec6120-2de0-4166-be85-2d773fa7ebbb",
        printed: PrintedCharacteristics {
            name: "Reassembling Skeleton".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Skeleton".into(), "Warrior".into()],
            power: Some(1),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{1}{B}"),
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, true)],
                ..Default::default()
            }],
            text_box: rules_text.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hoarding_dragon() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you may search your library for an artifact card, exile it, then shuffle.\nWhen this creature dies, you may put the exiled card into its owner's hand.";
    CardDefinition {
        key: "m11.hoarding_dragon",
        scryfall_id: "1f8b6932-e62d-4d38-bd0e-9ab8d4a56762",
        printed: PrintedCharacteristics {
            name: "Hoarding Dragon".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![Effect::choose_one(vec![
                    vec![Effect::search_library(
                        CardPredicate {
                            card_type: Some(CardType::Artifact),
                            ..Default::default()
                        },
                        1.into(),
                        vec![Effect::exile_linked(
                            ObjectSelector::Selected,
                            LinkedExile::WithSource,
                        )],
                    )],
                    vec![],
                ])]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::choose_one(vec![
                        vec![Effect::return_to_hand(ObjectSelector::ExiledWithSource)],
                        vec![],
                    ])]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn redirect() -> CardDefinition {
    use managym_state::ability::TargetSpec;

    CardDefinition {
        key: "m11.redirect",
        scryfall_id: "60bae44b-c6f2-40bf-a427-aee5cfbdfea9",
        printed: PrintedCharacteristics {
            name: "Redirect".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::ChangeTarget {
                what: ObjectSelector::Target(TargetSpec::spell()),
                may_keep: true,
            }],
            text_box: "You may choose new targets for target spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn primeval_titan() -> CardDefinition {
    use managym_state::ability::{Per, TriggerCondition};
    use managym_state::card::CardType;
    let text_box = "Trample\nWhenever this creature enters or attacks, you may search your library for up to two land cards, put them onto the battlefield tapped, then shuffle.";
    // "You may search": declining skips the search and its shuffle.
    let search = || {
        vec![Effect::choose_one(vec![
            vec![Effect::search_library(
                CardPredicate::card_type(CardType::Land),
                2.into(),
                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
            )],
            vec![],
        ])]
    };
    CardDefinition {
        key: "m11.primeval_titan",
        scryfall_id: "feee9327-b937-46ba-a2aa-6c015ab6cdd5",
        printed: PrintedCharacteristics {
            name: "Primeval Titan".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Giant".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                program: search().into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
