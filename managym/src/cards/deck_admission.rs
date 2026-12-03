//! Construction admission for submitted development decks. A submitted deck
//! needs only the installed world: its cards are supported when the world
//! defines them ([`crate::world`]). Set restrictions belong to deck making, not
//! admission. Content eligibility comes from the world's descriptor rows; this
//! module never infers rules from names.

use serde::{Deserialize, Serialize};

use super::{world_pool, ContentError, ContentPool, Eligibility, PoolDefinition};
use crate::state::{deck::Deck, player::PlayerConfig};

pub const DEVELOPMENT_RULESET: &str = "development-v1";
/// Operational allocation bound, not a tournament construction rule.
pub const MAX_SETUP_CARDS: usize = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeckSection {
    Main,
    Sideboard,
}

impl DeckSection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Sideboard => "sideboard",
        }
    }
}

/// One actionable problem with a submitted deck. `line` is the 1-based source
/// line when the deck came from a decklist; admission of counts alone has none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, eq, module = "managym"))]
#[serde(deny_unknown_fields)]
pub struct DeckIssue {
    pub line: Option<usize>,
    pub section: Option<DeckSection>,
    pub card_name: Option<String>,
    pub code: String,
    pub message: String,
}

impl DeckIssue {
    pub(crate) fn format(message: impl Into<String>) -> Self {
        Self {
            line: None,
            section: None,
            card_name: None,
            code: "format".into(),
            message: message.into(),
        }
    }

    pub(crate) fn positive_count(name: &str, section: DeckSection) -> Self {
        Self {
            section: Some(section),
            card_name: Some(name.to_owned()),
            code: "count".into(),
            ..Self::format("quantity must be positive")
        }
    }

    pub(crate) fn setup_limit() -> Self {
        Self::format(format!(
            "setup exceeds the {MAX_SETUP_CARDS}-card resource limit (main plus sideboard)"
        ))
    }
}

/// The world's construction rules ([`DEVELOPMENT_RULESET`]).
fn construction_issues(deck: &Deck) -> Vec<DeckIssue> {
    let mut issues = Vec::new();
    if deck.main.is_empty() {
        issues.push(DeckIssue {
            section: Some(DeckSection::Main),
            ..DeckIssue::format("development-v1 requires a nonempty main deck")
        });
    }
    let mut total = 0usize;
    for (section, objects) in [
        (DeckSection::Main, &deck.main),
        (DeckSection::Sideboard, &deck.sideboard),
    ] {
        for (name, count) in objects {
            if *count == 0 {
                issues.push(DeckIssue::positive_count(name, section));
            }
            total = total.saturating_add(*count);
        }
    }
    if total > MAX_SETUP_CARDS {
        issues.push(DeckIssue::setup_limit());
    }
    issues
}

/// Return actionable construction/content issues without allocating a game.
/// Env setup invokes this same admission for every deck submitted to the world.
pub fn admit_deck(deck: &Deck) -> Vec<DeckIssue> {
    check_decks(std::slice::from_ref(deck)).remove(0)
}

/// Each deck's issues in this world, in input order; an empty entry admits.
/// One cheap upfront check for a batch: the world is read once, no game is
/// allocated, and game creation still admits every deck again.
pub fn check_decks(decks: &[Deck]) -> Vec<Vec<DeckIssue>> {
    decks
        .iter()
        .map(|deck| admit_in_world(world_pool(), deck))
        .collect()
}

/// Admission against the world's descriptor, whose rows mark tokens and every
/// other non-deck definition ineligible; tests substitute descriptors to reach
/// ambiguous names.
pub(crate) fn admit_in_world(pool: &ContentPool, deck: &Deck) -> Vec<DeckIssue> {
    let mut issues = construction_issues(deck);
    for (section, objects) in [
        (DeckSection::Main, &deck.main),
        (DeckSection::Sideboard, &deck.sideboard),
    ] {
        for name in objects.keys() {
            if let Err(mut issue) = deck_definition(pool, name) {
                issue.section = Some(section);
                issues.push(issue);
            }
        }
    }
    issues
}

/// Resolve a single deck entry independently of any construction limits.
pub(crate) fn deck_definition<'a>(
    pool: &'a ContentPool,
    name: &str,
) -> Result<&'a PoolDefinition, DeckIssue> {
    let rows: Vec<_> = pool
        .definitions
        .iter()
        .filter(|row| row.registry_name == name)
        .collect();
    let (code, reason) = match (rows.as_slice(), named_definition(&rows)) {
        ([], _) => ("unknown", "card is not defined in this world"),
        (_, None) => ("ambiguous", "card name identifies multiple definitions"),
        (_, Some(row)) if row.eligibility == Eligibility::Eligible => return Ok(row),
        (_, Some(row)) => (
            "unsupported",
            row.reason
                .as_deref()
                .unwrap_or("card is not supported in this world"),
        ),
    };
    Err(DeckIssue {
        card_name: Some(name.to_owned()),
        code: code.into(),
        ..DeckIssue::format(format!("{name}: {reason}"))
    })
}

/// The definition a deck entry names among the rows sharing its name. A deck
/// entry names a card, so the one eligible row wins whatever tokens print the
/// same name. With no eligible row, every row is unsupported: the first names
/// the entry when all share its reason, as tokens sharing a printed name do.
/// `None` when the name is ambiguous.
pub(crate) fn named_definition<'a>(rows: &[&'a PoolDefinition]) -> Option<&'a PoolDefinition> {
    let mut eligible = rows
        .iter()
        .filter(|row| row.eligibility == Eligibility::Eligible);
    match (eligible.next(), eligible.next()) {
        (Some(&card), None) => Some(card),
        (Some(_), Some(_)) => None,
        (None, _) => {
            let (&first, rest) = rows.split_first()?;
            rest.iter()
                .all(|row| row.reason == first.reason)
                .then_some(first)
        }
    }
}

/// Why a player's submitted deck fails development admission, or `None` when it
/// passes. Game creation and training-deck replacement share this rejection.
pub fn development_rejection(player: &PlayerConfig) -> Option<String> {
    let issues = admit_deck(&player.deck);
    (!issues.is_empty()).then(|| {
        issues
            .iter()
            .map(|issue| issue.message.as_str())
            .collect::<Vec<_>>()
            .join("; ")
    })
}

/// Admit every deck submitted to the world ([`PlayerConfig::submitted`]);
/// other decks are fixed setups or tests and run as given on the catalog.
pub fn admit_submitted(player_configs: &[PlayerConfig]) -> Result<(), ContentError> {
    for player in player_configs.iter().filter(|player| player.submitted) {
        if let Some(message) = development_rejection(player) {
            return Err(ContentError(message));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn novel_decks_admit_against_the_world_without_an_authored_setup() {
        let main = BTreeMap::from([("Forest".into(), 10), ("Mountain".into(), 10)]);
        let sideboard = [
            "Island",
            "Accumulate Wisdom",
            "Cat-Gator",
            "Lightning Strike",
            "Suki, Kyoshi Warrior",
            "Water Tribe Rallier",
        ]
        .map(|name| (name.into(), 1))
        .into();
        let deck = Deck::new(main.clone(), sideboard);
        assert!(admit_deck(&deck).is_empty());
        let unsupported = Deck::new(main, BTreeMap::from([("Ally Token".into(), 1)]));
        let checked = check_decks(&[deck, unsupported.clone()]);
        assert!(checked[0].is_empty());
        assert_eq!(checked[1], admit_deck(&unsupported));
        let issues = &checked[1];
        assert!(issues
            .iter()
            .any(|issue| issue.card_name.as_deref() == Some("Ally Token")
                && issue.code == "unsupported"
                && issue.section == Some(DeckSection::Sideboard)));
    }

    #[test]
    fn development_construction_is_not_tournament_legality() {
        let deck = Deck::new(
            BTreeMap::from([("Forest".into(), 8)]),
            BTreeMap::from([("Island".into(), 20)]),
        );
        assert!(construction_issues(&deck).is_empty());
    }

    #[test]
    fn empty_zero_and_overflowing_allocations_reject() {
        assert!(!construction_issues(&Deck::default()).is_empty());
        let deck = Deck::new(
            BTreeMap::from([("Forest".into(), 0)]),
            BTreeMap::from([("Island".into(), usize::MAX), ("Mountain".into(), 2)]),
        );
        let issues = construction_issues(&deck);
        assert!(issues.iter().any(|issue| issue.code == "count"));
        assert!(issues
            .iter()
            .any(|issue| issue.message.contains("resource limit")));
    }
}
