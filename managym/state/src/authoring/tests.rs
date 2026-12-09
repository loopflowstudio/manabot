use std::collections::BTreeSet;

use super::*;
use crate::{
    ability::{Ability, Effect, TriggerProgram},
    card::{
        CardDefinition, InsetSpell, PrintedCharacteristics, StaticAbility, StaticContinuous,
        StaticScope,
    },
    catalog_bin::{CatalogBin, Reader},
    permission::PlayCost,
    predicate::CardPredicate,
};

const BOLT: &str = r#"{"effect": "DealDamage", "amount": 3, "what": {"select": "Target", "players": "AnyPlayer", "zones": ["Battlefield"], "card_types_any": ["Creature", "Planeswalker", "Battle"]}}"#;
const COUNTER: &str = r#"{"effect": "Counter", "what": {"select": "Target", "zones": ["Stack"]}}"#;

fn read<T: Authoring>(text: &str) -> T {
    T::from_str(text).unwrap_or_else(|error| panic!("{text}: {error}"))
}

fn rejects<T: Authoring + std::fmt::Debug>(text: &str) -> String {
    T::from_str(text).expect_err(text).to_string()
}

fn binary<T: CatalogBin>(value: &T) -> T {
    let mut bytes = Vec::new();
    1usize.encode(&mut bytes);
    value.encode(&mut bytes);
    let mut rows = Reader::new(bytes.leak()).rows::<T>();
    rows.pop().expect("one row")
}

fn card(body: &str) -> CardDefinition {
    read(&format!(
        r#"{{"key": "tst.card", "scryfall_id": "00000000-0000-0000-0000-000000000000", "name": "Card", {body}}}"#
    ))
}

#[test]
fn effects_have_one_flat_shape() {
    for text in [BOLT, COUNTER] {
        let effect: Effect = read(text);
        assert_eq!(effect.to_json().to_string(), text);
        assert_eq!(binary(&effect), effect);
    }
}

#[test]
fn a_card_survives_json_and_the_catalog_unchanged() {
    let card = card(&format!(
        r#""mana_cost": "{{X}}{{2}}{{W/U}}{{2/R}}{{G/P}}{{R}}", "types": ["Creature"], "subtypes": ["Wizard"], "power": 0, "toughness": 3, "keywords": ["flying", "first_strike"], "spell_effects": [{BOLT}, {COUNTER}], "abilities": [{{"Triggered": {{"condition": {{"when": "Trains", "subject": "This"}}, "program": [{COUNTER}]}}}}], "inset": {{"Adventure": {{"name": "Side", "mana_cost": "{{0}}", "types": ["Instant"]}}}}, "back_face": {{"name": "Back", "types": ["Land"]}}"#
    ));
    card.validate().unwrap();
    assert!(matches!(
        &card.printed.abilities[0],
        Ability::Triggered {
            program: TriggerProgram::Effects(effects),
            ..
        } if effects.len() == 1
    ));
    assert!(matches!(card.printed.inset, Some(InsetSpell::Adventure(_))));

    let written = card.to_json().pretty();
    assert_eq!(read::<CardDefinition>(&written), card, "{written}");
    assert_eq!(binary(&card), card);

    let authored = Authored {
        notes: vec!["CR 702.1".to_string()],
        definition: card,
    };
    assert_eq!(
        read::<Authored<CardDefinition>>(&authored.to_json().pretty()),
        authored
    );
}

#[test]
fn a_variant_holding_nothing_is_its_name() {
    for cost in [
        PlayCost::Sneak(None),
        PlayCost::Sneak(Some(ManaCost::parse("{1}"))),
    ] {
        let text = cost.to_json().to_string();
        assert_eq!(read::<PlayCost>(&text), cost);
        assert_eq!(binary(&cost), cost);
    }
    assert_eq!(PlayCost::Sneak(None).to_json().to_string(), r#""Sneak""#);
}

#[test]
fn defaults_are_omitted_and_read_back() {
    assert_eq!(read::<CardPredicate>("{}"), CardPredicate::default());
    assert_eq!(CardPredicate::default().to_json().to_string(), "{}");
    let creatures = r#"{"card_type": "Creature"}"#;
    assert_eq!(
        read::<CardPredicate>(creatures).to_json().to_string(),
        creatures
    );
}

#[test]
fn mana_is_written_one_way() {
    for text in [
        r#""{0}""#,
        r#""{X}{X}{R}""#,
        r#""{15}{W}{W}""#,
        r#""{B/G}{2/W}""#,
    ] {
        let cost: ManaCost = read(text);
        assert_eq!(cost.to_json().to_string(), text);
        assert_eq!(binary(&cost), cost);
    }
    for text in [
        r#""""#,
        r#""R""#,
        r#""{R}{1}""#,
        r#""{0}{R}""#,
        r#""{Q}""#,
        r#""{2/P}""#,
    ] {
        rejects::<ManaCost>(text);
    }
    let mana: Mana = read(r#""{R}{R}""#);
    assert_eq!(mana.to_json().to_string(), r#""{R}{R}""#);
    rejects::<Mana>(r#""{2}""#);
    rejects::<Mana>(r#""{R}{W}""#);
}

#[test]
fn mistakes_are_reported_where_they_are() {
    let unknown = r#"{"name": "A", "spell_effects": [{"effect": "Counter", "what": {"select": "Target", "zone": ["Stack"]}}]}"#;
    assert_eq!(
        rejects::<PrintedCharacteristics>(unknown),
        r#"spell_effects[0].what: unknown field "zone""#
    );
    assert_eq!(
        rejects::<PrintedCharacteristics>(r#"{"name": "A", "name": "B"}"#),
        r#"duplicate field "name""#
    );
    assert_eq!(
        rejects::<Effect>(r#"{"effect": "DealDamage", "amount": 3}"#),
        r#"missing field "what""#
    );
    assert!(rejects::<PrintedCharacteristics>(r#"{"power": null}"#).contains("null"));
    assert!(rejects::<Effect>(r#""Nonsense""#).contains("Nonsense"));
    rejects::<CardPredicate>(r#"{"card_types_any": ["Creature", 3]}"#);
    rejects::<PrintedCharacteristics>(r#"{"keywords": ["flying", "flying"]}"#);
}

#[test]
fn validation_rejects_what_the_shape_allows() {
    let broken = |card: CardDefinition| card.validate().expect_err("invalid");

    let ward = StaticAbility::Ward(crate::ability::PaymentCost::Life(2));
    let mut doubled = card(r#""types": ["Creature"]"#);
    doubled.printed.statics = vec![ward.clone()];
    doubled.printed.abilities = ward.keyword_triggers();
    assert!(broken(doubled).contains("triggers"));

    let mut defining = card(r#""types": ["Creature"]"#);
    defining.printed.statics = vec![StaticAbility::Continuous(StaticContinuous {
        scope: StaticScope::AttackingEnchantedPlayer,
        condition: None,
        characteristic_defining: true,
        modifications: Vec::new(),
    })];
    assert!(broken(defining).contains("characteristic-defining"));

    let mut unnamed = card("\"types\": [\"Land\"]");
    unnamed.printed.name.clear();
    assert!(broken(unnamed).contains("name"));

    let mut modal = card(r#""types": ["Land"]"#);
    modal.printed.modal_back = true;
    assert!(broken(modal).contains("back_face"));

    let mut keyed = card(r#""types": ["Land"]"#);
    keyed.key = "no_set";
    assert!(broken(keyed).contains("<set>.<card>"));
}

#[test]
#[should_panic(expected = "ends inside row 0")]
fn a_short_catalog_names_its_row() {
    let mut bytes = Vec::new();
    1usize.encode(&mut bytes);
    Reader::new(bytes.leak()).rows::<BTreeSet<u8>>();
}
