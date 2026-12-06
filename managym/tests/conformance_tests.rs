// Card-shell conformance tripwire: every registered real card must match
// its Scryfall snapshot in tests/fixtures/scryfall_cards.json (refresh with
// `uv run scripts/refresh_card_fixture.py`).
//
// What is compared per card: mana cost, colors, type line (supertypes,
// types, subtypes — subtypes verbatim even when mechanically inert),
// printed power/toughness ("*" = characteristic-defining, i.e. `power_cda`),
// engine-supported keyword flags, ward/kicker presence, and the text box
// against oracle text.
//
// Text normalization (deliberate, documented):
// - Reminder text — any "(...)" span — is stripped from BOTH sides, so a
//   registration may include or omit reminder text freely. Exception: when
//   the oracle text is nothing but reminder text (basic lands), only the
//   parentheses are removed, since the registration prints the rules text.
// - Whitespace: lines are trimmed, internal runs of spaces collapsed, empty
//   lines dropped. Newlines between ability paragraphs are preserved.
//
// Sanctioned shell deviations (documented in
// experiments/reports/milestone-1-two-deck-slice.md) are allowlisted explicitly below.
//
// Printed card faces and meld results must have a Scryfall snapshot entry.
// The catalog flags rules fixtures and records token and emblem kinds.

use std::collections::{BTreeSet, HashMap};

use managym::cards::content_pack::{default_content_pack, DefinitionKind};
use managym::state::ability::EffectValue;
use managym::state::card::{
    AdditionalCost, CardType, Keyword, PrintedCharacteristics, StaticAbility,
};
use managym::state::mana::{Color, ManaCost};

/// Registered rules fixtures that are not real Magic cards
/// (`managym/src/cards/fixtures.rs`), including both faces of each.
const NOT_REAL_CARDS: &[&str] = &[
    "Crossroads of Destiny",
    "Kelp Hollow",
    "Kelp Warden",
    "Tidal Errand",
    "Tidal Haven",
    "Thornwood Arbor",
];

/// name -> engine mana-cost rendering accepted in place of the Scryfall
/// cost. Suki: hybrid {G/W} pips are registered as {G}{W} (no hybrid-mana
/// support — sanctioned, see wave doc Stage-3 deviations).
fn sanctioned_cost_deviations() -> HashMap<&'static str, &'static str> {
    HashMap::from([("Suki, Kyoshi Warrior", "{2}{G/W}{G/W}")])
}

#[derive(serde::Deserialize)]
struct FixtureCard {
    name: String,
    mana_cost: Option<String>,
    type_line: String,
    power: Option<String>,
    toughness: Option<String>,
    loyalty: Option<String>,
    keywords: Vec<String>,
    oracle_text: Option<String>,
    colors: Vec<String>,
}

fn fixture() -> HashMap<String, FixtureCard> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/scryfall_cards.json"
    );
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read Scryfall fixture {path}: {e}"));
    serde_json::from_str(&text).expect("fixture JSON is malformed")
}

fn render_mana_cost(cost: &ManaCost) -> String {
    let mut out = "{X}".repeat(usize::from(cost.x));
    let generic = cost.cost[Color::Generic as usize];
    if generic > 0 {
        out.push_str(&format!("{{{generic}}}"));
    }
    for color in [
        Color::White,
        Color::Blue,
        Color::Black,
        Color::Red,
        Color::Green,
        Color::Colorless,
    ] {
        for _ in 0..cost.cost[color as usize] {
            out.push_str(&format!("{{{}}}", color.symbol()));
        }
    }
    for pip in &cost.hybrid {
        out.push_str(&format!("{{{}/{}}}", pip[0].symbol(), pip[1].symbol()));
    }
    for color in cost.monocolored_hybrid() {
        out.push_str(&format!("{{2/{}}}", color.symbol()));
    }
    out
}

/// Sort the braced pip tokens (generic-count tokens first) so that pip
/// ordering differences between Scryfall and the engine don't matter.
fn canonical_cost(cost: &str) -> Vec<String> {
    let mut tokens: Vec<String> = cost
        .trim_matches(['{', '}'])
        .split("}{")
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect();
    tokens.sort_by_key(|t| (t.parse::<u32>().is_err(), t.clone()));
    tokens
}

fn render_type_line(def: &PrintedCharacteristics) -> String {
    let mut words: Vec<String> = def
        .supertypes
        .iter()
        .map(|s| {
            // Engine stores supertypes lowercase; Scryfall capitalizes.
            let mut chars = s.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect();
    // Printed type order (Kindred, Enchantment, Artifact, Land, then the
    // permanent and spell types), as in "Legendary Artifact Creature".
    let printed = |card_type: &CardType| match card_type {
        CardType::Kindred => (0, "Kindred"),
        CardType::Enchantment => (1, "Enchantment"),
        CardType::Artifact => (2, "Artifact"),
        CardType::Land => (3, "Land"),
        CardType::Creature => (4, "Creature"),
        CardType::Planeswalker => (5, "Planeswalker"),
        CardType::Battle => (6, "Battle"),
        CardType::Instant => (7, "Instant"),
        CardType::Sorcery => (8, "Sorcery"),
    };
    let mut types: Vec<_> = def.types.types.iter().map(printed).collect();
    types.sort_unstable();
    words.extend(types.into_iter().map(|(_, word)| word.to_string()));
    let mut line = words.join(" ");
    if !def.subtypes.is_empty() {
        line.push_str(" \u{2014} ");
        line.push_str(&def.subtypes.join(" "));
    }
    line
}

/// Strip reminder text and normalize whitespace; see module docs.
fn normalize_text(text: &str) -> String {
    let stripped = strip_parentheticals(text);
    let candidate = normalize_whitespace(&stripped);
    if candidate.is_empty() && !normalize_whitespace(text).is_empty() {
        // All-reminder oracle text (basic lands): keep the content, drop
        // only the parentheses.
        return normalize_whitespace(&text.replace(['(', ')'], ""));
    }
    candidate
}

fn strip_parentheticals(text: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    for ch in text.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn normalize_whitespace(text: &str) -> String {
    text.lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render the fixed offset of an additive CDA as part of its printed P/T.
fn engine_pt(printed: Option<i32>, cda: Option<&EffectValue>) -> Option<String> {
    match cda {
        Some(EffectValue::Arithmetic {
            op: managym::state::ability::ArithmeticOp::Add,
            left,
            right,
        }) => {
            let offset: i32 = [left, right]
                .into_iter()
                .filter_map(|term| match term.as_ref() {
                    EffectValue::Fixed(value) => Some(*value),
                    _ => None,
                })
                .sum();
            Some(if offset == 0 {
                "*".to_owned()
            } else {
                format!("{offset}+*")
            })
        }
        Some(_) => Some("*".to_owned()),
        None => printed.map(|value| value.to_string()),
    }
}

#[test]
fn every_registered_real_card_matches_scryfall() {
    let registry = default_content_pack();
    let fixture = fixture();
    let cost_exceptions = sanctioned_cost_deviations();
    let mut failures: Vec<String> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();

    for (_, row) in registry.rows() {
        let def = &row.definition;
        let name = def.name.as_str();
        if matches!(row.kind, DefinitionKind::Token | DefinitionKind::Emblem) {
            continue;
        }
        if row.fixture {
            assert!(
                !fixture.contains_key(name),
                "{name} is marked not-a-real-card but has a fixture entry"
            );
            continue;
        }
        seen.insert(name);
        let Some(fx) = fixture.get(name) else {
            failures.push(format!(
                "{name}: no Scryfall fixture entry. New card registrations must be \
                 snapshotted: run `uv run scripts/refresh_card_fixture.py`. Register invented \
                 cards as rules fixtures in `src/cards/fixtures.rs`."
            ));
            continue;
        };
        assert_eq!(fx.name, name, "fixture keyed by a different name");

        // Mana cost. Compared as a canonicalized pip multiset — Scryfall
        // prints pips in color-wheel order ({G}{W}), the engine renders
        // WUBRG; ordering is cosmetic.
        let engine_cost = def
            .mana_cost
            .as_ref()
            .map(render_mana_cost)
            .unwrap_or_default();
        let scryfall_cost = fx.mana_cost.clone().unwrap_or_default();
        let cost_ok = canonical_cost(&engine_cost) == canonical_cost(&scryfall_cost)
            || cost_exceptions
                .get(name)
                .is_some_and(|allowed| *allowed == scryfall_cost);
        if !cost_ok {
            failures.push(format!(
                "{name}: mana cost {engine_cost:?} != Scryfall {scryfall_cost:?}"
            ));
        }

        // Colors.
        let engine_colors: BTreeSet<String> = def
            .colors()
            .iter()
            .map(|c| c.symbol().to_string())
            .collect();
        let scryfall_colors: BTreeSet<String> = fx.colors.iter().cloned().collect();
        if engine_colors != scryfall_colors {
            failures.push(format!(
                "{name}: colors {engine_colors:?} != Scryfall {scryfall_colors:?}"
            ));
        }

        // Type line (types, supertypes, subtypes — subtypes verbatim).
        let engine_type_line = render_type_line(def);
        if engine_type_line != fx.type_line {
            failures.push(format!(
                "{name}: type line {engine_type_line:?} != Scryfall {:?}",
                fx.type_line
            ));
        }

        // Printed power/toughness ("*" = CDA).
        let cda = def.pt_cda();
        let power = engine_pt(def.power, cda.and_then(|(power, _)| power));
        if power != fx.power {
            failures.push(format!(
                "{name}: power {power:?} != Scryfall {:?}",
                fx.power
            ));
        }
        let toughness = engine_pt(def.toughness, cda.and_then(|(_, toughness)| toughness));
        if toughness != fx.toughness {
            failures.push(format!(
                "{name}: toughness {toughness:?} != Scryfall {:?}",
                fx.toughness
            ));
        }

        let loyalty = def.loyalty.map(|n| n.to_string());
        if loyalty != fx.loyalty {
            failures.push(format!(
                "{name}: loyalty {loyalty:?} != Scryfall {:?}",
                fx.loyalty
            ));
        }

        // Engine-supported keyword flags.
        let kw = |k: &str| {
            fx.keywords.iter().any(|f| f == k)
                // Scryfall omits the Protection tag when the quality is chosen.
                || (k == "Protection"
                    && fx.oracle_text.as_ref().is_some_and(|text| {
                        text.contains("protection from the chosen color")
                    }))
        };
        let qualified_hexproof = def
            .statics
            .iter()
            .any(|a| matches!(a, StaticAbility::HexproofFrom(_)));
        let checks = [
            ("Changeling", def.keywords.has(Keyword::Changeling)),
            ("Flying", def.keywords.has(Keyword::Flying)),
            ("Reach", def.keywords.has(Keyword::Reach)),
            ("Haste", def.keywords.has(Keyword::Haste)),
            ("Flash", def.keywords.has(Keyword::Flash)),
            ("Vigilance", def.keywords.has(Keyword::Vigilance)),
            ("Trample", def.keywords.has(Keyword::Trample)),
            ("First strike", def.keywords.has(Keyword::FirstStrike)),
            ("Double strike", def.keywords.has(Keyword::DoubleStrike)),
            ("Deathtouch", def.keywords.has(Keyword::Deathtouch)),
            ("Lifelink", def.keywords.has(Keyword::Lifelink)),
            ("Defender", def.keywords.has(Keyword::Defender)),
            ("Menace", def.keywords.has(Keyword::Menace)),
            ("Daybound", def.keywords.has(Keyword::Daybound)),
            ("Nightbound", def.keywords.has(Keyword::Nightbound)),
            (
                "Hexproof",
                def.keywords.has(Keyword::Hexproof) || qualified_hexproof,
            ),
            ("Hexproof from", qualified_hexproof),
            (
                "Protection",
                def.statics
                    .iter()
                    .any(|a| matches!(a, StaticAbility::Protection(_))),
            ),
            ("Ward", def.ward().is_some()),
            (
                "Kicker",
                def.additional_costs
                    .iter()
                    .any(|cost| matches!(cost, AdditionalCost::Kicker(_))),
            ),
        ];
        for (keyword, has) in checks {
            if kw(keyword) != has {
                failures.push(format!(
                    "{name}: keyword {keyword}: engine={has}, Scryfall={}",
                    kw(keyword)
                ));
            }
        }

        // Text box vs oracle text (normalized; see module docs).
        let engine_text = normalize_text(&def.text_box);
        let oracle_text = normalize_text(fx.oracle_text.as_deref().unwrap_or(""));
        if engine_text != oracle_text {
            failures.push(format!(
                "{name}: text box does not match oracle text\n  engine: {engine_text:?}\n  oracle: {oracle_text:?}"
            ));
        }
    }

    // Fixture entries for cards that are no longer registered are stale.
    for name in fixture.keys() {
        if !seen.contains(name.as_str()) {
            failures.push(format!(
                "{name}: fixture entry has no matching registration (stale? \
                 rerun `uv run scripts/refresh_card_fixture.py`)"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} conformance failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// NOT_REAL_CARDS must track actual registrations, so the list can't rot.
#[test]
fn not_real_cards_match_registered_fixtures() {
    let registry = default_content_pack();
    let fixtures: BTreeSet<_> = registry
        .rows()
        .filter(|(_, row)| row.fixture)
        .map(|(_, row)| row.definition.name.as_str())
        .collect();
    assert_eq!(fixtures, NOT_REAL_CARDS.iter().copied().collect());
}

#[test]
fn naming_catalog_matches_printed_names_and_fixture_back_faces() {
    let registry = default_content_pack();
    let printed = fixture();
    // These two rules-fixture names have rows in recorded name choices.
    let mut expected = BTreeSet::from(["Kelp Warden", "Tidal Haven"]);
    for name in printed.keys() {
        expected.insert(name.as_str());
        let id = registry.definition_id(name).expect("registered printing");
        if let Some(inset) = &registry.definition(id).unwrap().inset {
            expected.insert(&inset.characteristics().name);
        }
    }
    let names = registry.name_candidates();
    assert_eq!(
        names
            .iter()
            .map(|row| row.name.as_str())
            .collect::<Vec<_>>(),
        expected.into_iter().collect::<Vec<_>>()
    );
    assert!(std::sync::Arc::ptr_eq(&names, &registry.name_candidates()));
}
