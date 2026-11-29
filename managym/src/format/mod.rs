//! Deck construction rules over the catalog's card axis. Pool-based and
//! fixed-list formats supply copy limits to the same row checks and offers.
//! World admission supplies deck-entry eligibility independently of format.

use std::{collections::BTreeMap, sync::OnceLock};

use crate::{
    cards::{
        content_pack::default_content_pack,
        deck_admission::{deck_definition, DeckIssue, DeckSection, MAX_SETUP_CARDS},
        world_pool, ContentError, Eligibility,
    },
    state::{card::CardDefId, deck::Deck},
};

pub mod constructed;
pub mod limited;

/// What a deck may do next: per card, the copies that can still be added
/// (all zero at the cap), and whether the deck as it stands is legal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Available {
    pub copies: Vec<u32>,
    pub can_stop: bool,
}

struct Axis {
    /// Deck entries the world supports; tokens, back faces and fixtures are not.
    eligible: Vec<bool>,
    /// Eligible basic lands from printed characteristics, never a name allowlist.
    basics: Vec<bool>,
}

fn axis() -> &'static Axis {
    static AXIS: OnceLock<Axis> = OnceLock::new();
    AXIS.get_or_init(|| {
        let catalog = default_content_pack();
        let mut eligible = vec![false; catalog.len()];
        for row in &world_pool().definitions {
            eligible[row.card_def_id.0 as usize] = row.eligibility == Eligibility::Eligible;
        }
        let basics = catalog
            .definition_entries()
            .map(|(id, card)| {
                eligible[id.0 as usize]
                    && card.supertypes.iter().any(|s| s == "basic")
                    && card.types.is_land()
            })
            .collect();
        Axis { eligible, basics }
    })
}

/// Entries on the card axis: one per catalog definition.
pub fn card_count() -> usize {
    default_content_pack().len()
}

/// Which cards the installed world supports for deck entry, over the card axis.
pub fn eligible() -> &'static [bool] {
    &axis().eligible
}

/// Which cards a pool does not limit, over the card axis.
pub fn basics() -> &'static [bool] {
    &axis().basics
}

/// Names of the basic lands, in name order.
pub fn basic_lands() -> Vec<String> {
    let mut names = default_content_pack()
        .definitions()
        .zip(basics())
        .filter(|(_, basic)| **basic)
        .map(|(card, _)| card.name.clone())
        .collect::<Vec<_>>();
    names.sort();
    names
}

fn card_name(id: usize) -> &'static str {
    default_content_pack()
        .definition(CardDefId(id as u32))
        .expect("card-axis index")
        .name
        .as_str()
}

fn card_id(name: &str) -> Option<usize> {
    default_content_pack()
        .definition_id(name)
        .map(|id| id.0 as usize)
}

fn check_len(row: &[u32]) -> Result<(), ContentError> {
    if row.len() == card_count() {
        Ok(())
    } else {
        Err(ContentError(format!(
            "a count row has {} entries; the card axis has {}",
            row.len(),
            card_count()
        )))
    }
}

/// A row may hold only cards the world supports for deck entry.
fn check_supported(row: &[u32]) -> Result<(), ContentError> {
    check_len(row)?;
    match (0..row.len()).find(|&i| row[i] > 0 && !axis().eligible[i]) {
        Some(i) => Err(ContentError(format!(
            "{}: not supported for deck entry",
            card_name(i)
        ))),
        None => Ok(()),
    }
}

fn total(row: &[u32]) -> usize {
    row.iter().map(|&n| n as usize).sum()
}

/// Both forms borrow their format's limits. A missing copy limit means
/// unlimited; a limit of zero offers no copies.
enum DeckRules<'a> {
    Pool {
        pool: &'a [u32],
        set: Option<&'a FixedList>,
    },
    Fixed(&'a FixedList),
}

pub(crate) fn check_cap(max_cards: usize, min_cards: usize) -> Result<(), ContentError> {
    if (min_cards..=MAX_SETUP_CARDS).contains(&max_cards) {
        Ok(())
    } else {
        Err(ContentError(format!(
            "build size cap must be in {min_cards}..={MAX_SETUP_CARDS}"
        )))
    }
}

impl DeckRules<'_> {
    fn min_cards(&self) -> usize {
        match self {
            Self::Pool { .. } => limited::LIMITED_MIN_CARDS,
            Self::Fixed(list) => list.min_cards,
        }
    }

    fn is_format_illegal(&self, id: usize) -> bool {
        match self {
            Self::Pool {
                set: Some(list), ..
            }
            | Self::Fixed(list) => list.limits[id] == Some(0),
            Self::Pool { set: None, .. } => false,
        }
    }

    fn limit(&self, id: usize) -> Option<u32> {
        match self {
            Self::Pool {
                set: Some(list), ..
            } if list.limits[id] == Some(0) => Some(0),
            Self::Pool { .. } if basics()[id] => None,
            Self::Pool { pool, .. } => Some(pool[id]),
            Self::Fixed(list) => list.limits[id],
        }
    }

    fn first_excess(&self, deck: &[u32]) -> Option<(usize, u32)> {
        deck.iter().enumerate().find_map(|(id, &count)| {
            let limit = self.limit(id)?;
            (count > limit).then_some((id, limit))
        })
    }

    fn copy_issue(&self, id: usize, limit: u32, section: Option<DeckSection>) -> DeckIssue {
        let name = card_name(id);
        let (code, message) = if self.is_format_illegal(id) {
            ("format_card", format!("{name}: not legal in this format"))
        } else {
            match (self, limit) {
                (Self::Pool { .. }, 0) => ("pool_count", format!("{name}: not in the pool")),
                (Self::Pool { .. }, _) => (
                    "pool_count",
                    format!("{name}: deck exceeds the pool count of {limit}"),
                ),
                (Self::Fixed(_), 0) => ("format_card", format!("{name}: not legal in this format")),
                (Self::Fixed(_), _) => (
                    "copy_limit",
                    format!("{name}: deck exceeds the copy limit of {limit}"),
                ),
            }
        };
        DeckIssue {
            section,
            card_name: Some(name.to_owned()),
            code: code.into(),
            ..DeckIssue::format(message)
        }
    }

    fn legal(&self, deck: &[u32]) -> Result<bool, ContentError> {
        check_len(deck)?;
        // Unsupported cards have a zero limit in both an admitted pool and a fixed list.
        Ok((self.min_cards()..=MAX_SETUP_CARDS).contains(&total(deck))
            && self.first_excess(deck).is_none())
    }

    fn available(&self, deck: &[u32], max_cards: usize) -> Result<Available, ContentError> {
        check_supported(deck)?;
        if let Some((id, limit)) = self.first_excess(deck) {
            return Err(ContentError(self.copy_issue(id, limit, None).message));
        }
        let size = total(deck);
        if size > max_cards {
            return Err(ContentError(format!(
                "deck of {size} cards exceeds the build's size cap of {max_cards}"
            )));
        }
        let slots = (max_cards - size) as u32;
        let copies = if slots == 0 {
            vec![0; deck.len()]
        } else {
            let offer_ceiling = match self {
                Self::Pool { .. } => u32::MAX,
                Self::Fixed(_) => slots,
            };
            deck.iter()
                .enumerate()
                .map(|(id, &count)| match self.limit(id) {
                    Some(limit) => (limit - count).min(offer_ceiling),
                    None => slots,
                })
                .collect()
        };
        Ok(Available {
            copies,
            can_stop: size >= self.min_cards(),
        })
    }

    fn issues(&self, deck: &Deck) -> Vec<DeckIssue> {
        let mut issues = Vec::new();
        // Keep copy violations in card-axis order, even for sparse named decks.
        let mut counts = BTreeMap::new();
        let mut sizes = [0usize; 2];
        for (i, (section, cards)) in [
            (DeckSection::Main, &deck.main),
            (DeckSection::Sideboard, &deck.sideboard),
        ]
        .into_iter()
        .enumerate()
        {
            for (name, &count) in cards {
                sizes[i] = sizes[i].saturating_add(count);
                if count == 0 {
                    issues.push(DeckIssue::positive_count(name, section));
                }
                let definition = match deck_definition(world_pool(), name) {
                    Ok(definition) => definition,
                    Err(issue) => {
                        issues.push(DeckIssue {
                            section: Some(section),
                            ..issue
                        });
                        continue;
                    }
                };
                let id = definition.card_def_id.0 as usize;
                if count > 0 && self.is_format_illegal(id) {
                    issues.push(self.copy_issue(id, 0, Some(section)));
                } else {
                    counts.entry(id).or_insert([0; 2])[i] = count;
                }
            }
        }
        for (id, [main, sideboard]) in counts {
            let Some(limit) = self.limit(id) else {
                continue;
            };
            if main.saturating_add(sideboard) > limit as usize {
                let section = match (main, sideboard) {
                    (0, _) => Some(DeckSection::Sideboard),
                    (_, 0) => Some(DeckSection::Main),
                    _ => None,
                };
                issues.push(self.copy_issue(id, limit, section));
            }
        }
        let [main, sideboard] = sizes;
        if main < self.min_cards() {
            let format = match self {
                Self::Pool { .. } => "Limited",
                Self::Fixed(_) => "format",
            };
            issues.push(DeckIssue {
                section: Some(DeckSection::Main),
                ..DeckIssue::format(format!(
                    "{format} requires at least {} main-deck cards",
                    self.min_cards()
                ))
            });
        }
        if let Self::Fixed(list) = self {
            if let Some(cap) = list.max_sideboard.filter(|&cap| sideboard > cap) {
                issues.push(DeckIssue {
                    section: Some(DeckSection::Sideboard),
                    ..DeckIssue::format(format!("sideboard exceeds its size cap of {cap} cards"))
                });
            }
        }
        if main.saturating_add(sideboard) > MAX_SETUP_CARDS {
            issues.push(DeckIssue::setup_limit());
        }
        issues
    }
}

/// Construction rules over a fixed legal card list, shared by Constructed
/// and set-level Limited.
#[derive(Clone, Debug)]
pub struct FixedList {
    limits: Vec<Option<u32>>,
    min_cards: usize,
    max_copies: Option<u32>,
    max_sideboard: Option<usize>,
}

impl FixedList {
    fn new(
        cards: &[String],
        min_cards: usize,
        max_copies: Option<u32>,
        max_sideboard: Option<usize>,
        unlimited: &[String],
        include_basics: bool,
    ) -> Result<Self, ContentError> {
        let mut limits = vec![Some(0); card_count()];
        for name in cards {
            let id = format_card_id(name)?;
            limits[id] = if basics()[id] { None } else { max_copies };
        }
        if include_basics {
            for (limit, &basic) in limits.iter_mut().zip(basics()) {
                if basic {
                    *limit = None;
                }
            }
        }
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

    pub fn allows(&self, id: usize) -> bool {
        self.limits[id] != Some(0)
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

    pub fn max_copies(&self) -> Option<u32> {
        self.max_copies
    }

    pub fn max_sideboard(&self) -> Option<usize> {
        self.max_sideboard
    }

    pub fn issues(&self, deck: &Deck) -> Vec<DeckIssue> {
        DeckRules::Fixed(self).issues(deck)
    }

    pub fn legal(&self, deck: &[u32]) -> Result<bool, ContentError> {
        DeckRules::Fixed(self).legal(deck)
    }

    pub fn available(
        &self,
        deck: &[u32],
        max_cards: Option<usize>,
    ) -> Result<Available, ContentError> {
        let cap = self.build_cap(max_cards)?;
        self.available_at_cap(deck, cap)
    }

    pub(crate) fn build_cap(&self, max_cards: Option<usize>) -> Result<usize, ContentError> {
        let cap = max_cards.unwrap_or_else(|| self.min_cards.max(limited::DEFAULT_BUILD_CAP));
        check_cap(cap, self.min_cards)?;
        Ok(cap)
    }

    pub(crate) fn available_at_cap(
        &self,
        deck: &[u32],
        cap: usize,
    ) -> Result<Available, ContentError> {
        DeckRules::Fixed(self).available(deck, cap)
    }
}

fn format_card_id(name: &str) -> Result<usize, ContentError> {
    deck_definition(world_pool(), name)
        .map(|definition| definition.card_def_id.0 as usize)
        .map_err(|issue| ContentError(issue.message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::limited::{CardPool, Limited};

    #[test]
    fn fixed_lists_can_cover_the_world_and_offer_unlimited_copies() {
        let names: Vec<_> = world_pool()
            .definitions
            .iter()
            .filter(|definition| definition.eligibility == Eligibility::Eligible)
            .map(|definition| definition.registry_name.clone())
            .collect();
        assert!(names.len() > MAX_SETUP_CARDS);
        let format = Limited::new(&names).unwrap();
        assert_eq!(format.cards(), axis().eligible);
        assert_eq!(format.unlimited(), axis().eligible);
        assert!(CardPool::new(names.into_iter().map(|name| (name, 1)).collect()).is_err());

        let elves = card_id("Llanowar Elves").unwrap();
        let mut row = vec![0; card_count()];
        row[elves] = 39;
        let next = format.available(&row, None, None).unwrap();
        assert_eq!(next.copies[elves], 21);
        assert!(!next.can_stop);
        row[elves] = 60;
        assert!(format.legal(&row, None).unwrap());
        assert!(format.available(&row, None, None).unwrap().can_stop);
    }
}
