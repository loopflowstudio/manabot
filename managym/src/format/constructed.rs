//! Constructed deck legality over a caller's card list. Each legal card has
//! a finite copy limit unless the format exempts it from that limit.

use super::FixedList;
use crate::cards::{deck_admission::MAX_SETUP_CARDS, ContentError};

pub const CONSTRUCTED_MIN_CARDS: usize = 60;
pub const CONSTRUCTED_MAX_COPIES: u32 = 4;
pub const CONSTRUCTED_MAX_SIDEBOARD: usize = 15;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct Constructed(FixedList);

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
        FixedList::new(
            cards,
            min_cards,
            Some(max_copies),
            max_sideboard,
            unlimited,
            include_basics,
        )
        .map(Self)
    }

    pub fn rules(&self) -> &FixedList {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{card_count, card_id};

    #[test]
    fn constructed_offers_respect_copy_limits_and_slots() {
        let elves = card_id("Llanowar Elves").unwrap();
        let forest = card_id("Forest").unwrap();
        let format =
            Constructed::new(&["Llanowar Elves".into()], 60, 4, Some(15), &[], true).unwrap();
        let rules = format.rules();
        let mut row = vec![0; card_count()];
        row[elves] = 3;
        assert_eq!(rules.available(&row, None).unwrap().copies[elves], 1);
        row[elves] = 4;
        assert_eq!(rules.available(&row, None).unwrap().copies[elves], 0);
        row[elves] = 5;
        row[forest] = 55;
        assert!(!rules.legal(&row).unwrap());
        assert!(rules
            .available(&row, None)
            .unwrap_err()
            .0
            .contains("copy limit of 4"));

        row[elves] = 0;
        row[forest] = 59;
        assert_eq!(rules.available(&row, None).unwrap().copies[elves], 1);
        row[forest] = 61;
        assert!(rules.legal(&row).unwrap());
        assert!(rules.available(&row, None).is_err());
    }
}
