use super::describe_value;
use crate::state::ability::Actor;
use crate::{
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, rules_tokens_unchecked, TokenKind},
    },
    state::{
        ability::{
            Aggregate, ArithmeticOp, EffectValue, ObjectProperty, ObjectSelector, PlayerQuantity,
            PlayerSelector, TurnCount,
        },
        mana::Color,
        permanent::CounterKind,
        predicate::CardPredicate,
        subtype::SubtypeCategory,
        zone::ZoneType,
    },
};

// The match requires a witness when a variant is added. Unused card program
// forms are serialized without requiring a row in the live vocabulary.
macro_rules! witnesses {
    ($kind:ident {
        $($variant:ident $(($($tuple:tt)*))? $({$($fields:tt)*})? => $value:expr, $text:expr;)+
    }) => {{
        let token = |value: &$kind| match value {
            $($kind::$variant $(($($tuple)*))? $({$($fields)*})? =>
                concat!(stringify!($kind), "::", stringify!($variant)),)+
        };
        [$({
            let value = $value;
            let name = token(&value);
            assert_eq!(name, concat!(stringify!($kind), "::", stringify!($variant)));
            (value, name, $text)
        }),+]
    }};
}

fn tokens(value: &EffectValue) -> Vec<(u16, i32)> {
    rules_tokens_unchecked(value, default_content_pack()).unwrap()
}

fn assert_witness(value: &EffectValue, token: &str, text: &str) {
    assert!(
        tokens(value).contains(&(TokenKind::Variant as u16, name_value(token))),
        "{token} in {value:?}"
    );
    assert_eq!(describe_value(value), text, "{value:?}");
}

pub(crate) fn effect_value_witnesses() -> [(EffectValue, &'static str, &'static str); 29] {
    use EffectValue::*;
    use ObjectSelector::{Moved, This};

    witnesses!(EffectValue {
        ChosenNumber => ChosenNumber, "the chosen number";
        CounteredThisWay => CounteredThisWay, "the number of spells and abilities countered this way";
        DistinctPermanentNames(..) => DistinctPermanentNames(Box::new(CardPredicate::land())),
            "the number of differently named lands you control";
        MostPermanentsSharingName(..) => MostPermanentsSharingName(Box::new(CardPredicate::land())),
            "the greatest number of lands you control with the same name";
        PermanentsEnteredThisTurn { .. } => PermanentsEnteredThisTurn { predicate: Box::new(CardPredicate::land()), another: false },
            "the number of lands that entered the battlefield under your control this turn";
        AttackedThisTurn(..) => AttackedThisTurn(Box::new(CardPredicate::creature())),
            "the number of creatures you attacked with this turn";
        SharedCardTypesWithExiledWithSource => SharedCardTypesWithExiledWithSource,
            "the number of card types it shares with cards exiled with this";
        Fixed(..) => Fixed(7), "7";
        X => X, "the announced value of X";
        TargetDivision => TargetDivision, "the divided amount";
        ExcessDamage => ExcessDamage, "the excess damage dealt this way";
        TriggeringAmount => TriggeringAmount, "the amount of the triggering event (damage dealt or life lost)";
        LifeLostThisWay => LifeLostThisWay, "the life lost this way";
        CardsDrawnThisWay => CardsDrawnThisWay, "the number of cards drawn this way";
        CountersRemovedThisWay => CountersRemovedThisWay, "the number of counters removed this way";
        CountersMovedThisWay => CountersMovedThisWay, "the number of counters moved this way";
        CoinsHeads => CoinsHeads, "the number of coins that came up heads";
        DieResult => DieResult, "the result";
        ManaSpentToCast { .. } => ManaSpentToCast { color: None }, "the amount of mana spent to cast it";
        StationAmount => StationAmount, "the tapped creature’s contribution to station";
        TurnHistory { .. } => EffectValue::this_turn_count(PlayerSelector::EachPlayer, TurnCount::CreaturesDied),
            "the number of creatures that died this turn";
        ColorsSpentToCast => ColorsSpentToCast, "the number of colors of mana spent to cast it";
        SpellsCastBeforeTriggering { .. } => SpellsCastBeforeTriggering {
                who: Actor::You,
                spells: Box::default(),
            },
            "the number of spells you cast before the triggering spell this turn";
        Objects { .. } => Objects { of: Box::new(Moved), in_zone: Some(ZoneType::Graveyard) },
            "the number of cards put into a graveyard this way";
        Property { .. } => This.property(ObjectProperty::Power, Aggregate::Sum), "this permanent's power";
        Arithmetic { .. } => X.negated(), "minus the announced value of X";
        Player { .. } => EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
            "the number of cards in your hand";
        GraveyardsAtLeast { .. } => GraveyardsAtLeast { cards: 7 },
            "the number of graveyards with 7 or more cards in them";
        Devotion { .. } => Devotion {
                who: PlayerSelector::You,
                colors: [Color::Red].into_iter().collect(),
            },
            "your devotion to red";
    })
}

#[test]
fn every_effect_value_reaches_tokens_and_description() {
    for (value, token, text) in effect_value_witnesses() {
        assert_witness(&value, token, text);
    }
}

#[test]
fn every_arithmetic_operator_reaches_tokens_and_description() {
    use ArithmeticOp::*;

    for (op, token, text) in witnesses!(ArithmeticOp {
        Add => Add, "7 plus 3";
        Sub => Sub, "7 minus 3";
        Mul => Mul, "7 times 3";
        DivDown => DivDown, "7 divided by 3, rounded down";
        DivUp => DivUp, "7 divided by 3, rounded up";
        Min => Min, "7, to a maximum of 3";
        Max => Max, "7, to a minimum of 3";
        Pow => Pow, "7 to the power of 3";
        Rem => Rem, "the remainder of 7 divided by 3";
    }) {
        let value = EffectValue::Arithmetic {
            op,
            left: Box::new(7.into()),
            right: Box::new(3.into()),
        };
        assert_witness(&value, token, text);
    }
    assert_eq!(
        describe_value(&EffectValue::Fixed(7).div_down(2)),
        "half of 7, rounded down"
    );
    assert_eq!(
        describe_value(&EffectValue::Fixed(7).div_up(2)),
        "half of 7, rounded up"
    );
}

#[test]
fn every_object_property_reaches_tokens_and_description() {
    use ObjectProperty::*;

    for (property, token, noun) in witnesses!(ObjectProperty {
        Power => Power, "power";
        Toughness => Toughness, "toughness";
        ManaValue => ManaValue, "mana value";
        AnnouncedX => AnnouncedX, "announced X";
        ManaSpent => ManaSpent, "mana spent to cast";
        ColorsSpent => ColorsSpent, "number of colors of mana spent to cast";
        ManaSymbols(..) => ManaSymbols(Color::Blue), "number of blue mana symbols in the mana cost";
        Colors => Colors, "number of colors";
        BasicLandTypes => BasicLandTypes, "number of basic land types";
        CardTypes => CardTypes, "number of card types";
        Subtypes(..) => Subtypes(SubtypeCategory::Creature), "number of creature types";
        Keywords(..) => Keywords(None), "number of keywords";
        Counters(..) => Counters(CounterKind::PlusOnePlusOne), "number of +1/+1 counters";
        TotalCounters => TotalCounters, "number of counters";
        CounterKinds => CounterKinds, "number of kinds of counters";
    }) {
        let value = ObjectSelector::This.property(property, Aggregate::Sum);
        let expected = if matches!(property, ManaSpent | ColorsSpent) {
            format!("the {noun} this")
        } else if matches!(property, Power | Toughness) {
            format!("this permanent's {noun}")
        } else {
            format!("the {noun} of this")
        };
        assert_witness(&value, token, &expected);
    }
}

#[test]
fn every_aggregate_reaches_tokens_and_description() {
    use Aggregate::*;
    use ObjectProperty::{Keywords, ManaValue, Power, Subtypes};

    for (aggregate, token, (property, text)) in witnesses!(Aggregate {
        Sum => Sum, (Power, "the total power of creatures you control");
        Max => Max, (Power, "the greatest power of creatures you control");
        Min => Min, (Power, "the least power among creatures you control");
        Distinct => Distinct, (ManaValue, "the number of different mana values among creatures you control");
        MostCommon => MostCommon, (Subtypes(SubtypeCategory::Creature), "the largest number of creatures you control sharing the same creature type");
    }) {
        let value = ObjectSelector::each_you_control(CardPredicate::creature())
            .property(property, aggregate);
        assert_witness(&value, token, text);
    }
    let keywords = ObjectSelector::each_you_control(CardPredicate::creature())
        .property(Keywords(None), Distinct);
    assert_eq!(
        describe_value(&keywords),
        "the number of different keywords among creatures you control"
    );
}

#[test]
fn every_player_quantity_reaches_tokens_and_description() {
    use PlayerQuantity::*;

    for (quantity, token, text) in witnesses!(PlayerQuantity {
        LifeTotal => LifeTotal, "each opponent's life total";
        StartingLife => StartingLife, "each opponent's starting life total";
        CardsInHand => CardsInHand, "the number of cards in each opponent's hand";
        CardsInLibrary => CardsInLibrary, "the number of cards in each opponent's library";
        CardsInGraveyard => CardsInGraveyard, "the number of cards in each opponent's graveyard";
        ExtraTurnsBegun => ExtraTurnsBegun, "the number of extra turns each opponent has begun";
        TurnsTaken => TurnsTaken, "the number of turns each opponent has taken";
        Speed => Speed, "each opponent's speed";
    }) {
        let value = EffectValue::player(PlayerSelector::EachOpponent, quantity);
        assert_witness(&value, token, text);
    }
}

#[test]
fn nested_value_preserves_grouping_and_selector_in_both_outputs() {
    let power = ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
    let value = power.plus(3).times(2);
    assert_eq!(
        describe_value(&value),
        "(this permanent's power plus 3) times 2"
    );
    assert_eq!(
        describe_value(
            &ObjectSelector::Triggering.property(ObjectProperty::Toughness, Aggregate::Sum)
        ),
        "that creature's toughness"
    );
    let variants: Vec<_> = tokens(&value)
        .into_iter()
        .filter_map(|(kind, value)| (kind == TokenKind::Variant as u16).then_some(value))
        .collect();
    assert_eq!(
        variants,
        [
            "EffectValue::Arithmetic",
            "ArithmeticOp::Mul",
            "EffectValue::Arithmetic",
            "ArithmeticOp::Add",
            "EffectValue::Property",
            "ObjectSelector::This",
            "ObjectProperty::Power",
            "Aggregate::Sum",
            "EffectValue::Fixed",
            "EffectValue::Fixed",
        ]
        .map(name_value)
    );
}

#[test]
fn describes_batch_etb_and_second_main_phase() {
    use managym_state::{
        ability::{Actor, Per, TriggerCondition, TriggerSubject, TurnStep},
        predicate::CardPredicate,
    };
    let batch_etb = TriggerCondition::EntersTheBattlefield {
        subject: TriggerSubject::you_control(CardPredicate::token()),
        per: Per::Batch,
    };
    let batch_text = super::condition_description(&batch_etb, "enchanted creature");
    assert!(
        batch_text.starts_with("Whenever one or more")
            && batch_text.ends_with("enter the battlefield"),
        "got: {batch_text}"
    );
    let second_main = TriggerCondition::beginning_of(TurnStep::SecondMain, Actor::You);
    let second_main_text = super::condition_description(&second_main, "enchanted creature");
    assert_eq!(
        second_main_text,
        "At the beginning of your second main phase"
    );
}
