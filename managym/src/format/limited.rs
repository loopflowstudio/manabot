//! Limited construction and free-order card selection before a game.
//!
//! `CardPool` holds only the cards available; `Limited` holds only the rules.
//! Both read counts over the card axis: index `i` is `CardDefId(i)`, so a row
//! has one entry per catalog definition. `Limited::available` is the one
//! stateless authority over a pool row and a deck row: the copies of each card
//! that may still be added and whether stopping is legal. `Limited::legal` and
//! the name-keyed `Limited::issues` share its pool rule, and `LimitedBuild` is
//! one deck being built from a pool, committing each selection through it.
//! World admission owns card eligibility; this module adds pool multiplicity
//! and the 40-card minimum. A build's size cap bounds an episode, not Limited
//! deck legality.

use std::collections::BTreeMap;

use crate::cards::{
    deck_admission::{admit_deck, DeckIssue},
    ContentError,
};
use crate::state::deck::Deck;

pub use super::{basic_lands, basics, card_count, Available};
use super::{card_id, card_name, check_cap, check_supported, CopyLimits, DeckRules, FixedList};

pub const LIMITED_MIN_CARDS: usize = 40;
pub const DEFAULT_BUILD_CAP: usize = 60;

/// Cards available to a build: supported names with positive counts, held
/// both by name and as a count row over the card axis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym"))]
pub struct CardPool {
    cards: BTreeMap<String, usize>,
    counts: Vec<u32>,
}

/// The Limited construction rules, independent of any pool.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct Limited;

/// One deck being built from one pool; selections commit.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(module = "managym.format"))]
pub struct LimitedBuild {
    pool: CardPool,
    max_cards: usize,
    deck: Vec<u32>,
}

pub(super) fn pool_count_issue(id: usize, available: u32) -> DeckIssue {
    let name = card_name(id);
    let message = if available == 0 {
        format!("{name}: not in the pool")
    } else {
        format!("{name}: deck exceeds the pool count of {available}")
    };
    DeckIssue {
        card_name: Some(name.to_owned()),
        code: "pool_count".into(),
        ..DeckIssue::format(message)
    }
}

fn reject(issues: &[DeckIssue]) -> Result<(), ContentError> {
    if issues.is_empty() {
        Ok(())
    } else {
        Err(ContentError(
            issues
                .iter()
                .map(|i| i.message.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        ))
    }
}

fn names(row: &[u32]) -> BTreeMap<String, usize> {
    (0..row.len())
        .filter(|&i| row[i] > 0)
        .map(|i| (card_name(i).to_owned(), row[i] as usize))
        .collect()
}

// ---------------------------------------------------------------------------
// Pools and rules
// ---------------------------------------------------------------------------

impl CardPool {
    /// Admit named counts; an empty pool is legitimate.
    pub fn new(cards: BTreeMap<String, usize>) -> Result<Self, ContentError> {
        if !cards.is_empty() {
            reject(&admit_deck(&Deck::new(cards.clone(), BTreeMap::new())))?;
        }
        let mut counts = vec![0u32; card_count()];
        for (name, &count) in &cards {
            let id = card_id(name).expect("admitted names are defined");
            counts[id] = u32::try_from(count)
                .map_err(|_| ContentError(format!("{name}: count is too large")))?;
        }
        Ok(Self { cards, counts })
    }

    /// A pool from a count row over the card axis.
    pub fn from_counts(counts: &[u32]) -> Result<Self, ContentError> {
        check_supported(counts)?;
        Self::new(names(counts))
    }

    pub fn cards(&self) -> &BTreeMap<String, usize> {
        &self.cards
    }

    pub fn counts(&self) -> &[u32] {
        &self.counts
    }
}

impl Limited {
    fn rules(pool: &[u32]) -> DeckRules<'_> {
        DeckRules {
            limits: CopyLimits::Pool(pool),
            min_cards: LIMITED_MIN_CARDS,
        }
    }

    /// Construction issues of a finished main deck, independent of any cap.
    pub fn issues(&self, pool: &CardPool, deck: &BTreeMap<String, usize>) -> Vec<DeckIssue> {
        // Preserve the diagnostics of the published name-map form.
        let mut issues = if deck.is_empty() {
            Vec::new()
        } else {
            admit_deck(&Deck::new(deck.clone(), BTreeMap::new()))
        };
        let mut row = vec![0u32; card_count()];
        for (name, &count) in deck {
            if let Some(id) = card_id(name) {
                row[id] = u32::try_from(count).unwrap_or(u32::MAX);
            }
        }
        let rules = Self::rules(pool.counts());
        issues.extend(
            rules
                .excess(&row)
                .map(|(id, limit)| rules.copy_issue(id, limit)),
        );
        issues.extend(rules.minimum_issue(super::total(&row)));
        issues
    }

    /// Construction issues across the main deck and sideboard.
    pub fn deck_issues(&self, pool: &CardPool, deck: &Deck) -> Vec<DeckIssue> {
        Self::rules(pool.counts()).issues(deck, None)
    }

    /// Whether a deck row passes the Limited rules, with no cap. Fails only
    /// for a malformed row or a pool holding an unsupported card.
    pub fn legal(&self, pool: &[u32], deck: &[u32]) -> Result<bool, ContentError> {
        check_supported(pool)?;
        Self::rules(pool).legal(deck)
    }

    /// Non-basics offer their unclipped pool remainder, and basics offer the
    /// slots left. At the cap all offers are zero. Unreachable rows fail.
    pub fn available(
        &self,
        pool: &[u32],
        deck: &[u32],
        max_cards: usize,
    ) -> Result<Available, ContentError> {
        check_cap(max_cards, LIMITED_MIN_CARDS)?;
        self.available_at_cap(pool, deck, max_cards)
    }

    pub(crate) fn available_at_cap(
        &self,
        pool: &[u32],
        deck: &[u32],
        max_cards: usize,
    ) -> Result<Available, ContentError> {
        check_supported(pool)?;
        Self::rules(pool).available(deck, max_cards)
    }

    pub fn build(&self, pool: CardPool, max_cards: usize) -> Result<LimitedBuild, ContentError> {
        check_cap(max_cards, LIMITED_MIN_CARDS)?;
        Ok(LimitedBuild {
            pool,
            max_cards,
            deck: vec![0; card_count()],
        })
    }
}

/// Limited legality over a fixed list when the player's pool is unknown.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct SetLimited(FixedList);

impl SetLimited {
    pub fn new(cards: &[String]) -> Result<Self, ContentError> {
        FixedList::new(cards, LIMITED_MIN_CARDS, None, None, &[], true).map(Self)
    }

    pub fn rules(&self) -> &FixedList {
        &self.0
    }
}

impl LimitedBuild {
    pub fn available(&self) -> Available {
        Limited
            .available_at_cap(self.pool.counts(), &self.deck, self.max_cards)
            .expect("a build only commits available cards")
    }

    /// The cards that can still be selected, with their remaining copies.
    pub fn available_cards(&self) -> BTreeMap<String, usize> {
        names(&self.available().copies)
    }

    /// Commit one copy of an available card; otherwise leave the deck unchanged.
    pub fn select(&mut self, card: &str) -> Result<(), ContentError> {
        match card_id(card) {
            Some(id) if self.available().copies[id] > 0 => {
                self.deck[id] += 1;
                Ok(())
            }
            _ => Err(ContentError(format!("{card}: not available"))),
        }
    }

    pub fn deck(&self) -> BTreeMap<String, usize> {
        names(&self.deck)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::axis;

    fn pool(cards: &[(&str, usize)]) -> CardPool {
        CardPool::new(cards.iter().map(|&(n, c)| (n.into(), c)).collect()).unwrap()
    }

    fn row(cards: &[(&str, u32)]) -> Vec<u32> {
        let mut row = vec![0; card_count()];
        for &(name, count) in cards {
            row[card_id(name).unwrap()] = count;
        }
        row
    }

    fn id(name: &str) -> usize {
        card_id(name).unwrap()
    }

    #[test]
    fn builds_use_pool_counts_and_stop_only_at_legal_decks() {
        let elves = pool(&[("Llanowar Elves", 6)]);
        let mut build = Limited.build(elves.clone(), 60).unwrap();
        assert_eq!(build.available_cards()["Llanowar Elves"], 6);
        for _ in 0..6 {
            build.select("Llanowar Elves").unwrap();
        }
        assert!(build.select("Llanowar Elves").is_err());
        assert!(!build.available_cards().contains_key("Llanowar Elves"));
        assert_eq!(build.deck()["Llanowar Elves"], 6);
        for _ in 0..33 {
            build.select("Forest").unwrap();
        }
        assert!(!build.available().can_stop);
        build.select("Forest").unwrap();
        let next = build.available();
        assert!(next.can_stop && next.copies[id("Forest")] == 20);
        assert!(Limited.issues(&elves, &build.deck()).is_empty());
        for _ in 0..20 {
            build.select("Forest").unwrap();
        }
        let capped = build.available();
        assert!(capped.can_stop && capped.copies.iter().all(|&n| n == 0));
        assert!(build.select("Forest").is_err());
        assert_eq!(build.deck()["Forest"], 54);
        // The cap bounds a build, not legality.
        let large = BTreeMap::from([("Forest".into(), 61)]);
        assert!(Limited.issues(&elves, &large).is_empty());
        assert!(Limited
            .legal(elves.counts(), &row(&[("Forest", 61)]))
            .unwrap());
        assert!(Limited
            .available(elves.counts(), &row(&[("Forest", 61)]), 60)
            .is_err());
        let over = BTreeMap::from([("Llanowar Elves".into(), 7), ("Forest".into(), 40)]);
        assert!(!Limited.issues(&elves, &over).is_empty());
        let over = row(&[("Llanowar Elves", 7), ("Forest", 40)]);
        assert!(!Limited.legal(elves.counts(), &over).unwrap());
        assert!(Limited.available(elves.counts(), &over, 60).is_err());
    }

    #[test]
    fn rows_and_names_agree_on_every_step_of_a_build() {
        let pool = pool(&[("Llanowar Elves", 3), ("Island", 2)]);
        let mut build = Limited.build(pool.clone(), 45).unwrap();
        let picks = ["Llanowar Elves", "Island", "Island", "Llanowar Elves"]
            .into_iter()
            .chain(std::iter::repeat_n("Forest", 41));
        for pick in picks {
            let available = build.available();
            let by_name = build.available_cards();
            assert_eq!(names(&available.copies), by_name);
            assert_eq!(
                available.can_stop,
                Limited.legal(pool.counts(), &build.deck).unwrap()
            );
            assert_eq!(
                available.can_stop,
                Limited.issues(&pool, &build.deck()).is_empty()
            );
            build.select(pick).unwrap();
        }
        // A basic in the pool is still unlimited; the cap stops everything.
        assert_eq!(build.deck()["Island"], 2);
        assert!(build.available().copies.iter().all(|&n| n == 0));
        assert_eq!(
            CardPool::from_counts(pool.counts()).unwrap(),
            pool,
            "counts round-trip"
        );
    }

    #[test]
    fn rejects_bad_pools_caps_and_decks_and_allows_an_empty_pool() {
        for name in ["Not a Card", "Ally"] {
            assert!(CardPool::new(BTreeMap::from([(name.into(), 1)])).is_err());
        }
        assert!(CardPool::new(BTreeMap::from([("Forest".into(), 0)])).is_err());
        let unsupported = (0..card_count()).find(|&i| !axis().eligible[i]).unwrap();
        let mut token = vec![0; card_count()];
        token[unsupported] = 1;
        assert!(CardPool::from_counts(&token).is_err());
        assert!(CardPool::from_counts(&[1]).is_err());
        let empty = pool(&[]);
        assert!(Limited.build(empty.clone(), 39).is_err());
        assert!(Limited.available(empty.counts(), &row(&[]), 39).is_err());
        let start = Limited.available(empty.counts(), &row(&[]), 60).unwrap();
        assert!(!start.can_stop);
        assert_eq!(start.copies[id("Llanowar Elves")], 0);
        assert!(basics()[id("Forest")] && !basics()[id("Llanowar Elves")]);
        assert!(basic_lands().contains(&"Forest".to_owned()));
        for deck in [row(&[("Llanowar Elves", 1)]), token.clone(), vec![0; 3]] {
            assert!(Limited.available(empty.counts(), &deck, 60).is_err());
        }
        assert!(!Limited.legal(empty.counts(), &token).unwrap());
        assert!(Limited.legal(&token, &row(&[("Forest", 40)])).is_err());
        let forty = row(&[("Forest", 40)]);
        assert!(
            Limited
                .available(empty.counts(), &forty, 60)
                .unwrap()
                .can_stop
        );
    }
}
