// Oracle text and keyword conformance for every registered printed face.
// Refresh tests/fixtures/scryfall_cards/*.jsonl with
// `uv run python scripts/refresh_card_fixture.py`. Printing structure and
// shell fields are checked by tests/infra/test_check_scryfall.py.
//
// Reminder text is stripped from both sides. When Oracle text is nothing but
// reminder text (basic lands), only its parentheses are removed. Whitespace
// is collapsed within lines; newlines between ability paragraphs stay.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use managym::cards::content_pack::{default_content_pack, DefinitionKind};
use managym::state::card::{
    AdditionalCost, InsetSpell, Keyword, PrintedCharacteristics, StaticAbility,
};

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

#[derive(serde::Deserialize)]
struct FixturePrinting {
    id: String,
    set: String,
    layout: String,
    keywords: Vec<String>,
    #[serde(flatten)]
    face: FixtureFace,
    #[serde(default)]
    card_faces: Vec<FixtureFace>,
}

#[derive(serde::Deserialize)]
struct FixtureFace {
    name: String,
    oracle_text: Option<String>,
}

impl FixturePrinting {
    fn faces(&self) -> &[FixtureFace] {
        if self.card_faces.is_empty() {
            std::slice::from_ref(&self.face)
        } else {
            &self.card_faces
        }
    }
}

fn fixture() -> HashMap<String, FixturePrinting> {
    let directory = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/scryfall_cards"
    ));
    let mut printings = HashMap::new();
    let paths: BTreeSet<_> = std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
        .map(|entry| entry.expect("Scryfall snapshot directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    for path in paths {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        for (line, row) in text.lines().enumerate() {
            let label = || format!("{}:{}", path.display(), line + 1);
            let printing: FixturePrinting =
                serde_json::from_str(row).unwrap_or_else(|error| panic!("{}: {error}", label()));
            let id = printing.id.clone();
            assert!(!id.is_empty(), "{}: expected a printing ID", label());
            assert_eq!(
                path.file_stem().and_then(|set| set.to_str()),
                Some(printing.set.as_str()),
                "{}: printing {id} belongs to {}",
                label(),
                printing.set
            );
            assert!(
                printings.insert(id.clone(), printing).is_none(),
                "{}: duplicate printing ID {id}",
                label()
            );
        }
    }
    printings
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

/// Scryfall tags the whole printing and can tag keywords mentioned in other
/// abilities. Attribute each tag only where a face prints the keyword itself.
fn face_keywords<'a>(keywords: &'a [String], text: &str) -> BTreeSet<&'a str> {
    let keywords: Vec<_> = keywords
        .iter()
        .map(|keyword| (keyword.as_str(), keyword.to_ascii_lowercase()))
        .collect();
    let mut printed = BTreeSet::new();
    for line in strip_parentheticals(text).lines() {
        let line = line.to_ascii_lowercase();
        for ability in line.split(',').map(str::trim_start) {
            let mut matches = keywords
                .iter()
                .filter(|(_, lower)| {
                    ability.strip_prefix(lower.as_str()).is_some_and(|tail| {
                        tail.chars()
                            .next()
                            .is_none_or(|c| !c.is_alphanumeric() && c != '_')
                    })
                })
                .peekable();
            if matches.peek().is_none() {
                break;
            }
            printed.extend(matches.map(|(keyword, _)| *keyword));
        }
    }
    printed
}

fn same_text(engine: &str, oracle: &str, token_name: Option<&str>) -> bool {
    engine == oracle
        || token_name.is_some_and(|name| {
            // Some token printings use their own name where the creator says "this token".
            engine
                .strip_suffix(" on this token.")
                .is_some_and(|prefix| oracle.strip_suffix(&format!(" on {name}.")) == Some(prefix))
        })
}

fn check_face(
    def: &PrintedCharacteristics,
    face: Option<&FixtureFace>,
    printing: &FixturePrinting,
    failures: &mut Vec<String>,
) {
    let name = def.name.as_str();
    let Some(face) = face else {
        failures.push(format!(
            "{name}: no matching face in {}",
            printing.face.name
        ));
        return;
    };
    let text = face.oracle_text.as_deref().unwrap_or_default();
    let keywords = face_keywords(&printing.keywords, text);
    let kw = |k: &str| {
        keywords.contains(k)
            // Scryfall omits the Protection tag when the quality is chosen.
            || (k == "Protection" && text.contains("protection from the chosen color"))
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

    let engine = normalize_text(&def.text_box);
    let oracle = normalize_text(text);
    let token_name = matches!(printing.layout.as_str(), "token" | "double_faced_token")
        .then_some(face.name.as_str());
    if !same_text(&engine, &oracle, token_name) {
        failures.push(format!(
            "{name}: text box does not match oracle text\n  engine: {engine:?}\n  oracle: {oracle:?}"
        ));
    }
}

#[test]
fn every_registered_printed_face_matches_scryfall_text_and_keywords() {
    let registry = default_content_pack();
    let fixture = fixture();
    let mut failures = Vec::new();

    for (id, row) in registry.rows() {
        if row.fixture || row.kind == DefinitionKind::Emblem {
            continue;
        }
        let def = &row.definition;
        let name = def.name.as_str();
        let card = registry
            .definition(registry.card_of_face(id))
            .expect("registered card");
        if row.kind == DefinitionKind::Token && card.scryfall_id.is_none() {
            continue;
        }
        let Some(printing) = card.scryfall_id.and_then(|id| fixture.get(id)) else {
            failures.push(format!(
                "{name}: no Scryfall fixture entry for {:?}. Rerun `uv run python scripts/refresh_card_fixture.py`.",
                card.scryfall_id
            ));
            continue;
        };
        let faces = printing.faces();
        let face = if row.kind == DefinitionKind::Token {
            let mut matches = faces.iter().filter(|face| {
                face.name == name || name.strip_suffix(" Token") == Some(face.name.as_str())
            });
            let face = matches.next();
            if matches.next().is_some() {
                failures.push(format!(
                    "{name}: ambiguous token face in {}",
                    printing.face.name
                ));
                continue;
            }
            face
        } else {
            let index = usize::from(row.kind == DefinitionKind::BackFace);
            faces.get(index).filter(|face| face.name == name)
        };
        check_face(def, face, printing, &mut failures);
        if let Some(inset) = &def.inset {
            if !matches!(inset, InsetSpell::Cleave(_) | InsetSpell::Overload(_)) {
                let spell = inset.characteristics();
                let face = faces.get(1).filter(|face| face.name == spell.name);
                check_face(spell, face, printing, &mut failures);
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{} conformance failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn whole_printing_keywords_belong_only_to_the_face_that_prints_them() {
    let tags = [
        "Flying",
        "Ward",
        "First strike",
        "Hexproof",
        "Hexproof from",
    ]
    .map(str::to_owned);
    assert_eq!(
        face_keywords(&tags, "Flying, first strike\nWard {2} (Reminder, text.)"),
        BTreeSet::from(["First strike", "Flying", "Ward"])
    );
    assert_eq!(
        face_keywords(
            &tags,
            "Hexproof from black\nOther creatures have flying, first strike."
        ),
        BTreeSet::from(["Hexproof", "Hexproof from"])
    );
}

#[test]
fn token_text_accepts_only_the_matching_self_reference() {
    let engine = "Put a +1/+1 counter on this token.";
    let oracle = "Put a +1/+1 counter on Pridemate.";
    assert!(same_text(engine, oracle, Some("Pridemate")));
    assert!(!same_text(engine, oracle, None));
    assert!(!same_text(engine, oracle, Some("Other")));
    assert!(!same_text(
        engine,
        "Put two +1/+1 counters on Pridemate.",
        Some("Pridemate")
    ));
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
    for printing in printed.values() {
        if !matches!(
            printing.layout.as_str(),
            "token" | "double_faced_token" | "flip"
        ) {
            expected.extend(printing.faces().iter().map(|face| face.name.as_str()));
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
