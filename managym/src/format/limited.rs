//! Limited construction and free-order card selection before a game.
//!
//! `CardPool` holds one player's available cards; `Limited` holds the rules
//! (40+ main deck, basics free, no copy limit), optionally scoped to a set's
//! legal card list. Both read counts over the card axis: index `i` is
//! `CardDefId(i)`, so a row has one entry per catalog definition.
//! `Limited::available` is the one stateless authority over a deck row (and
//! optional pool row): the copies of each card that may still be added and
//! whether stopping is legal. `Limited::legal` and `Limited::deck_issues` share
//! the same rule, and `LimitedBuild` is one deck being built from a pool,
//! committing each selection through it. World admission owns card eligibility;
//! a build's size cap bounds an episode, not Limited deck legality.

use std::collections::BTreeMap;

use crate::cards::{
    deck_admission::{admit_deck, DeckIssue},
    ContentError,
};
use crate::state::deck::Deck;

pub use super::{basic_lands, basics, card_count, Available};
use super::{card_id, card_name, check_cap, check_supported, eligible, legal_card_mask, DeckRules};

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

/// The Limited construction rules, optionally scoped to a set's legal card list.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct Limited {
    set: Option<Vec<bool>>,
}

/// One deck being built from one pool; selections commit.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(module = "managym.format"))]
pub struct LimitedBuild {
    pool: CardPool,
    max_cards: usize,
    deck: Vec<u32>,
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
    /// Limited rules scoped to a set's legal card list (plus world basics).
    pub fn new(cards: &[String]) -> Result<Self, ContentError> {
        legal_card_mask(cards, true).map(|set| Self { set: Some(set) })
    }

    pub fn has_set(&self) -> bool {
        self.set.is_some()
    }

    pub(crate) fn card_mask(&self) -> &[bool] {
        self.set.as_deref().unwrap_or_else(|| eligible())
    }

    pub fn cards(&self) -> Vec<bool> {
        self.card_mask().to_vec()
    }

    pub fn unlimited(&self) -> Vec<bool> {
        self.cards()
    }

    pub(crate) fn build_cap(&self, max_cards: Option<usize>) -> Result<usize, ContentError> {
        let cap = max_cards.unwrap_or(DEFAULT_BUILD_CAP);
        check_cap(cap, LIMITED_MIN_CARDS)?;
        Ok(cap)
    }

    fn check_pool(&self, pool: &[u32]) -> Result<(), ContentError> {
        check_supported(pool)?;
        if let Some(set) = &self.set {
            if let Some(id) = (0..pool.len()).find(|&i| pool[i] > 0 && !set[i]) {
                return Err(ContentError(format!(
                    "{}: not legal in this format",
                    card_name(id)
                )));
            }
        }
        Ok(())
    }

    fn rules<'a>(
        &'a self,
        pool: Option<&'a [u32]>,
        pool_parameter: &str,
    ) -> Result<DeckRules<'a>, ContentError> {
        if let Some(pool) = pool {
            self.check_pool(pool)?;
        } else if !self.has_set() {
            return Err(ContentError(format!(
                "Limited() without cards requires {pool_parameter}; pass {pool_parameter} or construct Limited(cards)"
            )));
        }
        Ok(DeckRules::Limited {
            cards: self.card_mask(),
            pool,
        })
    }

    /// Construction issues of a finished main deck, independent of any cap.
    pub fn issues(
        &self,
        deck: &BTreeMap<String, usize>,
        pool: Option<&CardPool>,
    ) -> Result<Vec<DeckIssue>, ContentError> {
        self.deck_issues(&Deck::new(deck.clone(), BTreeMap::new()), pool)
    }

    /// Construction issues across the main deck and sideboard.
    pub fn deck_issues(
        &self,
        deck: &Deck,
        pool: Option<&CardPool>,
    ) -> Result<Vec<DeckIssue>, ContentError> {
        Ok(self.rules(pool.map(CardPool::counts), "pool")?.issues(deck))
    }

    /// Whether a deck row passes the Limited rules, with no cap. Fails only
    /// for a malformed row, a missing pool on unscoped `Limited()`, or a pool
    /// holding an unsupported or out-of-set card.
    pub fn legal(&self, deck: &[u32], pool: Option<&[u32]>) -> Result<bool, ContentError> {
        self.rules(pool, "pools")?.legal(deck)
    }

    /// Copies that may still be added and whether stopping is legal. With a
    /// pool, non-basics offer their pool remainder up to the slots left.
    /// Basics and legal set cards without a pool offer all slots left.
    pub fn available(
        &self,
        deck: &[u32],
        max_cards: Option<usize>,
        pool: Option<&[u32]>,
    ) -> Result<Available, ContentError> {
        let cap = self.build_cap(max_cards)?;
        self.available_at_cap(deck, cap, pool)
    }

    pub(crate) fn available_at_cap(
        &self,
        deck: &[u32],
        max_cards: usize,
        pool: Option<&[u32]>,
    ) -> Result<Available, ContentError> {
        self.rules(pool, "pools")?.available(deck, max_cards)
    }

    pub fn build(&self, pool: CardPool, max_cards: usize) -> Result<LimitedBuild, ContentError> {
        check_cap(max_cards, LIMITED_MIN_CARDS)?;
        self.check_pool(pool.counts())?;
        Ok(LimitedBuild {
            pool,
            max_cards,
            deck: vec![0; card_count()],
        })
    }
}

impl LimitedBuild {
    pub fn available(&self) -> Available {
        // The format already admitted this pool when it opened the build.
        DeckRules::Limited {
            cards: eligible(),
            pool: Some(self.pool.counts()),
        }
        .available(&self.deck, self.max_cards)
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
    fn limited_pool_bounds_hare_apparent() {
        let limited = Limited::default();
        let pool = pool(&[("Hare Apparent", 2)]);
        let next = limited
            .available(&row(&[("Hare Apparent", 1)]), None, Some(pool.counts()))
            .unwrap();
        assert_eq!(next.copies[id("Hare Apparent")], 1);
        assert!(!limited
            .legal(
                &row(&[("Hare Apparent", 3), ("Plains", 37)]),
                Some(pool.counts()),
            )
            .unwrap());
    }

    #[test]
    fn builds_use_pool_counts_and_stop_only_at_legal_decks() {
        let limited = Limited::default();
        let elves = pool(&[("Llanowar Elves", 6)]);
        let mut build = limited.build(elves.clone(), 60).unwrap();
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
        assert!(limited
            .issues(&build.deck(), Some(&elves))
            .unwrap()
            .is_empty());
        for _ in 0..20 {
            build.select("Forest").unwrap();
        }
        let capped = build.available();
        assert!(capped.can_stop && capped.copies.iter().all(|&n| n == 0));
        assert!(build.select("Forest").is_err());
        assert_eq!(build.deck()["Forest"], 54);
        // The cap bounds a build, not legality.
        let large = BTreeMap::from([("Forest".into(), 61)]);
        assert!(limited.issues(&large, Some(&elves)).unwrap().is_empty());
        assert!(limited
            .legal(&row(&[("Forest", 61)]), Some(elves.counts()))
            .unwrap());
        assert!(limited
            .available(&row(&[("Forest", 61)]), Some(60), Some(elves.counts()))
            .is_err());
        let over = BTreeMap::from([("Llanowar Elves".into(), 7), ("Forest".into(), 40)]);
        assert!(!limited.issues(&over, Some(&elves)).unwrap().is_empty());
        let over = row(&[("Llanowar Elves", 7), ("Forest", 40)]);
        assert!(!limited.legal(&over, Some(elves.counts())).unwrap());
        assert!(limited
            .available(&over, Some(60), Some(elves.counts()))
            .is_err());
    }

    #[test]
    fn rows_and_names_agree_on_every_step_of_a_build() {
        let limited = Limited::default();
        let pool = pool(&[("Llanowar Elves", 3), ("Island", 2)]);
        let mut build = limited.build(pool.clone(), 45).unwrap();
        let picks = ["Llanowar Elves", "Island", "Island", "Llanowar Elves"]
            .into_iter()
            .chain(std::iter::repeat_n("Forest", 41));
        for pick in picks {
            let available = build.available();
            let by_name = build.available_cards();
            assert_eq!(names(&available.copies), by_name);
            assert_eq!(
                available,
                limited
                    .available(&build.deck, Some(45), Some(pool.counts()))
                    .unwrap()
            );
            assert_eq!(
                available.can_stop,
                limited.legal(&build.deck, Some(pool.counts())).unwrap()
            );
            assert_eq!(
                available.can_stop,
                limited
                    .issues(&build.deck(), Some(&pool))
                    .unwrap()
                    .is_empty()
            );
            build.select(pick).unwrap();
        }
        // A basic in the pool is still unlimited; the cap stops everything.
        assert_eq!(build.deck()["Island"], 2);
        assert!(build.available().copies.iter().all(|&n| n == 0));
        let almost_full = row(&[("Forest", 44)]);
        let offers = limited
            .available(&almost_full, Some(45), Some(pool.counts()))
            .unwrap();
        assert_eq!(offers.copies[id("Llanowar Elves")], 1);
        assert_eq!(
            CardPool::from_counts(pool.counts()).unwrap(),
            pool,
            "counts round-trip"
        );
    }

    #[test]
    fn rejects_bad_pools_caps_and_decks_and_allows_an_empty_pool() {
        let limited = Limited::default();
        for name in ["Not a Card", "Ally Token"] {
            assert!(CardPool::new(BTreeMap::from([(name.into(), 1)])).is_err());
        }
        assert!(CardPool::new(BTreeMap::from([("Forest".into(), 0)])).is_err());
        let unsupported = (0..card_count()).find(|&i| !axis().eligible[i]).unwrap();
        let mut token = vec![0; card_count()];
        token[unsupported] = 1;
        assert!(CardPool::from_counts(&token).is_err());
        assert!(CardPool::from_counts(&[1]).is_err());
        let empty = pool(&[]);
        assert!(limited.build(empty.clone(), 39).is_err());
        assert!(limited
            .available(&row(&[]), Some(39), Some(empty.counts()))
            .is_err());
        let start = limited
            .available(&row(&[]), Some(60), Some(empty.counts()))
            .unwrap();
        assert!(!start.can_stop);
        assert_eq!(start.copies[id("Llanowar Elves")], 0);
        assert!(basics()[id("Forest")] && !basics()[id("Llanowar Elves")]);
        assert!(basic_lands().contains(&"Forest".to_owned()));
        for deck in [row(&[("Llanowar Elves", 1)]), token.clone(), vec![0; 3]] {
            assert!(limited
                .available(&deck, Some(60), Some(empty.counts()))
                .is_err());
        }
        assert!(!limited.legal(&token, Some(empty.counts())).unwrap());
        assert!(limited
            .legal(&row(&[("Forest", 40)]), Some(&token))
            .is_err());
        let forty = row(&[("Forest", 40)]);
        assert!(
            limited
                .available(&forty, Some(60), Some(empty.counts()))
                .unwrap()
                .can_stop
        );
        // Unscoped Limited requires a pool.
        assert!(limited.available(&forty, None, None).is_err());
        assert!(limited.legal(&forty, None).is_err());
        assert!(limited
            .issues(&BTreeMap::from([("Forest".into(), 40)]), None)
            .is_err());
    }

    #[test]
    fn set_scoped_limited_works_with_and_without_a_pool() {
        let set = Limited::new(&["Llanowar Elves".into()]).unwrap();
        let legal_pool = pool(&[("Llanowar Elves", 2)]);
        let bad_pool = pool(&[("Giant Growth", 1)]);
        assert!(set.build(legal_pool.clone(), 60).is_ok());
        assert!(set.build(bad_pool.clone(), 60).is_err());
        assert!(set
            .legal(&row(&[("Forest", 40)]), Some(bad_pool.counts()))
            .is_err());
        assert!(set
            .available(&row(&[]), None, Some(bad_pool.counts()))
            .is_err());
        assert!(set
            .issues(&BTreeMap::from([("Forest".into(), 40)]), Some(&bad_pool))
            .is_err());
        // With a pool, pool counts limit non-basics; without a pool, set cards are uncapped.
        let with_pool = set
            .available(&row(&[]), None, Some(legal_pool.counts()))
            .unwrap();
        assert_eq!(with_pool.copies[id("Llanowar Elves")], 2);
        let without_pool = set.available(&row(&[]), None, None).unwrap();
        assert_eq!(without_pool.copies[id("Llanowar Elves")], 60);
        assert_eq!(without_pool.copies[id("Giant Growth")], 0);
        let issues = set
            .issues(
                &BTreeMap::from([("Forest".into(), 39), ("Giant Growth".into(), 1)]),
                Some(&legal_pool),
            )
            .unwrap();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, "format_card");
    }
}
