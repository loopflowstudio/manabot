//! Constructed deck legality over a caller's card list and the copy limits
//! supplied by the format and the cards it admits.

use super::{
    axis, check_cap, format_card_id, legal_card_mask, limited::DEFAULT_BUILD_CAP, Available,
    DeckRules,
};
use crate::{
    cards::{
        deck_admission::{DeckIssue, MAX_SETUP_CARDS},
        ContentError,
    },
    state::{card::DeckCopyLimit, deck::Deck},
};

pub const CONSTRUCTED_MIN_CARDS: usize = 60;
pub const CONSTRUCTED_MAX_COPIES: u32 = 4;
pub const CONSTRUCTED_MAX_SIDEBOARD: usize = 15;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct Constructed {
    pub(super) limits: Vec<Option<u32>>,
    pub(super) min_cards: usize,
    max_copies: u32,
    pub(super) max_sideboard: Option<usize>,
}

impl Constructed {
    pub fn new(
        cards: &[String],
        min_cards: usize,
        max_copies: u32,
        max_sideboard: Option<usize>,
        unlimited: &[String],
        include_basics: bool,
    ) -> Result<Self, ContentError> {
        if !(1..=MAX_SETUP_CARDS).contains(&min_cards) {
            return Err(ContentError(format!(
                "min_cards must be in 1..={MAX_SETUP_CARDS}"
            )));
        }
        if !(1..=i32::MAX as u32).contains(&max_copies) {
            return Err(ContentError(format!(
                "max_copies must be in 1..={}",
                i32::MAX
            )));
        }
        let axis = axis();
        let mut limits = legal_card_mask(cards, include_basics)?
            .into_iter()
            .zip(&axis.basics)
            .zip(&axis.deck_copy_limits)
            .map(|((legal, &basic), &exception)| {
                card_copy_limit(legal, basic, exception, max_copies)
            })
            .collect::<Vec<_>>();
        for name in unlimited {
            let id = format_card_id(name)?;
            if limits[id] == Some(0) {
                return Err(ContentError(format!(
                    "{name}: unlimited cards must be legal in this format"
                )));
            }
            limits[id] = None;
        }
        Ok(Self {
            limits,
            min_cards,
            max_copies,
            max_sideboard,
        })
    }

    pub fn cards(&self) -> Vec<bool> {
        self.limits.iter().map(|&limit| limit != Some(0)).collect()
    }

    pub fn unlimited(&self) -> Vec<bool> {
        self.limits.iter().map(Option::is_none).collect()
    }

    pub fn min_cards(&self) -> usize {
        self.min_cards
    }

    pub fn max_copies(&self) -> u32 {
        self.max_copies
    }

    pub fn max_sideboard(&self) -> Option<usize> {
        self.max_sideboard
    }

    pub fn issues(&self, deck: &Deck) -> Vec<DeckIssue> {
        DeckRules::Constructed(self).issues(deck)
    }

    pub fn legal(&self, deck: &[u32]) -> Result<bool, ContentError> {
        DeckRules::Constructed(self).legal(deck)
    }

    pub fn available(
        &self,
        deck: &[u32],
        max_cards: Option<usize>,
    ) -> Result<Available, ContentError> {
        self.available_at_cap(deck, self.build_cap(max_cards)?)
    }

    pub(crate) fn build_cap(&self, max_cards: Option<usize>) -> Result<usize, ContentError> {
        let cap = max_cards.unwrap_or_else(|| self.min_cards.max(DEFAULT_BUILD_CAP));
        check_cap(cap, self.min_cards)?;
        Ok(cap)
    }

    pub(crate) fn available_at_cap(
        &self,
        deck: &[u32],
        cap: usize,
    ) -> Result<Available, ContentError> {
        DeckRules::Constructed(self).available(deck, cap)
    }
}

fn card_copy_limit(
    legal: bool,
    basic: bool,
    exception: Option<DeckCopyLimit>,
    max_copies: u32,
) -> Option<u32> {
    match (legal, basic, exception) {
        (false, _, _) => Some(0),
        (true, true, _) | (true, false, Some(DeckCopyLimit::Unlimited)) => None,
        (true, false, Some(DeckCopyLimit::Max(limit))) => Some(limit.get()),
        (true, false, None) => Some(max_copies),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{card_count, card_id};

    #[test]
    fn printed_copy_limit_applies_only_to_legal_cards() {
        let seven = Some(DeckCopyLimit::Max(7.try_into().unwrap()));
        for default in [1, 4] {
            assert_eq!(card_copy_limit(true, false, seven, default), Some(7));
            assert_eq!(card_copy_limit(false, false, seven, default), Some(0));
        }
    }

    #[test]
    fn constructed_derives_hare_apparent_copy_limit() {
        let hare = card_id("Hare Apparent").unwrap();
        let elves = card_id("Llanowar Elves").unwrap();
        let format = Constructed::new(
            &["Hare Apparent".into(), "Llanowar Elves".into()],
            60,
            1,
            Some(15),
            &[],
            false,
        )
        .unwrap();
        let mut row = vec![0; card_count()];
        row[hare] = 10;
        let next = format.available(&row, None).unwrap();
        assert_eq!(next.copies[hare], 50);
        assert_eq!(next.copies[elves], 1);
        assert!(format.unlimited()[hare]);
        assert!(!format.unlimited()[elves]);
        row[hare] += next.copies[hare];
        assert!(format.legal(&row).unwrap());
    }

    #[test]
    fn constructed_offers_respect_copy_limits_and_slots() {
        let elves = card_id("Llanowar Elves").unwrap();
        let forest = card_id("Forest").unwrap();
        let format =
            Constructed::new(&["Llanowar Elves".into()], 60, 4, Some(15), &[], true).unwrap();
        let mut row = vec![0; card_count()];
        row[elves] = 3;
        assert_eq!(format.available(&row, None).unwrap().copies[elves], 1);
        row[elves] = 4;
        assert_eq!(format.available(&row, None).unwrap().copies[elves], 0);
        row[elves] = 5;
        row[forest] = 55;
        assert!(!format.legal(&row).unwrap());
        assert!(format
            .available(&row, None)
            .unwrap_err()
            .0
            .contains("copy limit of 4"));

        row[elves] = 0;
        row[forest] = 59;
        assert_eq!(format.available(&row, None).unwrap().copies[elves], 1);
        row[forest] = 61;
        assert!(format.legal(&row).unwrap());
        assert!(format.available(&row, None).is_err());
    }
}
