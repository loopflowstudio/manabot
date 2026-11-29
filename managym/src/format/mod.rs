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
    state::deck::Deck,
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
    names: Vec<String>,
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
        let (names, basics) = catalog
            .definition_entries()
            .map(|(id, card)| {
                let basic = eligible[id.0 as usize]
                    && card.supertypes.iter().any(|s| s == "basic")
                    && card.types.is_land();
                (card.name.clone(), basic)
            })
            .unzip();
        Axis {
            names,
            eligible,
            basics,
        }
    })
}

/// Entries on the card axis: one per catalog definition.
pub fn card_count() -> usize {
    axis().names.len()
}

/// Which cards a pool does not limit, over the card axis.
pub fn basics() -> &'static [bool] {
    &axis().basics
}

/// Names of the basic lands, in name order.
pub fn basic_lands() -> Vec<String> {
    let axis = axis();
    let mut names = (0..axis.names.len())
        .filter(|&i| axis.basics[i])
        .map(|i| axis.names[i].clone())
        .collect::<Vec<_>>();
    names.sort();
    names
}

fn card_name(id: usize) -> &'static str {
    &axis().names[id]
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

/// Finite zero is a card outside the list or absent from a known pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyLimit {
    Finite(u32),
    Unlimited,
}

enum CopyLimits<'a> {
    Pool(&'a [u32]),
    Fixed(&'a [CopyLimit]),
}

struct DeckRules<'a> {
    limits: CopyLimits<'a>,
    min_cards: usize,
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
    fn limit(&self, id: usize) -> CopyLimit {
        match self.limits {
            CopyLimits::Pool(_) if basics()[id] => CopyLimit::Unlimited,
            CopyLimits::Pool(pool) => CopyLimit::Finite(pool[id]),
            CopyLimits::Fixed(limits) => limits[id],
        }
    }

    fn excess<'a>(&'a self, deck: &'a [u32]) -> impl Iterator<Item = (usize, u32)> + 'a {
        deck.iter()
            .enumerate()
            .filter_map(|(id, &count)| match self.limit(id) {
                CopyLimit::Finite(limit) if count > limit => Some((id, limit)),
                _ => None,
            })
    }

    fn copy_issue(&self, id: usize, limit: u32) -> DeckIssue {
        if matches!(self.limits, CopyLimits::Pool(_)) {
            return limited::pool_count_issue(id, limit);
        }
        let name = card_name(id);
        let (code, message) = if limit == 0 {
            ("format_card", format!("{name}: not legal in this format"))
        } else {
            (
                "copy_limit",
                format!("{name}: deck exceeds the copy limit of {limit}"),
            )
        };
        DeckIssue {
            card_name: Some(name.to_owned()),
            code: code.into(),
            ..DeckIssue::format(message)
        }
    }

    fn minimum_issue(&self, size: usize) -> Option<DeckIssue> {
        (size < self.min_cards).then(|| {
            let format = match self.limits {
                CopyLimits::Pool(_) => "Limited",
                CopyLimits::Fixed(_) => "format",
            };
            DeckIssue::format(format!(
                "{format} requires at least {} main-deck cards",
                self.min_cards
            ))
        })
    }

    fn legal(&self, deck: &[u32]) -> Result<bool, ContentError> {
        check_len(deck)?;
        Ok((self.min_cards..=MAX_SETUP_CARDS).contains(&total(deck))
            && check_supported(deck).is_ok()
            && self.excess(deck).next().is_none())
    }

    fn available(&self, deck: &[u32], max_cards: usize) -> Result<Available, ContentError> {
        check_supported(deck)?;
        if let Some((id, limit)) = self.excess(deck).next() {
            return Err(ContentError(self.copy_issue(id, limit).message));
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
            let offer_ceiling = match self.limits {
                CopyLimits::Pool(_) => u32::MAX,
                CopyLimits::Fixed(_) => slots,
            };
            deck.iter()
                .enumerate()
                .map(|(id, &count)| match self.limit(id) {
                    CopyLimit::Finite(limit) => (limit - count).min(offer_ceiling),
                    CopyLimit::Unlimited => slots,
                })
                .collect()
        };
        Ok(Available {
            copies,
            can_stop: size >= self.min_cards,
        })
    }

    fn issues(&self, deck: &Deck, max_sideboard: Option<usize>) -> Vec<DeckIssue> {
        let mut issues = Vec::new();
        let (main, main_size) = self.section_counts(&deck.main, DeckSection::Main, &mut issues);
        let (sideboard, sideboard_size) =
            self.section_counts(&deck.sideboard, DeckSection::Sideboard, &mut issues);
        issues.extend(main.iter().zip(&sideboard).enumerate().filter_map(
            |(id, (&main, &sideboard))| {
                let CopyLimit::Finite(limit) = self.limit(id) else {
                    return None;
                };
                if main.saturating_add(sideboard) <= limit {
                    return None;
                }
                let mut issue = self.copy_issue(id, limit);
                issue.section = match (main > 0, sideboard > 0) {
                    (true, false) => Some(DeckSection::Main),
                    (false, true) => Some(DeckSection::Sideboard),
                    _ => None,
                };
                Some(issue)
            },
        ));
        issues.extend(self.minimum_issue(main_size).map(|issue| DeckIssue {
            section: Some(DeckSection::Main),
            ..issue
        }));
        if let Some(cap) = max_sideboard.filter(|&cap| sideboard_size > cap) {
            issues.push(DeckIssue {
                section: Some(DeckSection::Sideboard),
                ..DeckIssue::format(format!("sideboard exceeds its size cap of {cap} cards"))
            });
        }
        if main_size.saturating_add(sideboard_size) > MAX_SETUP_CARDS {
            issues.push(DeckIssue::setup_limit());
        }
        issues
    }

    fn section_counts(
        &self,
        cards: &BTreeMap<String, usize>,
        section: DeckSection,
        issues: &mut Vec<DeckIssue>,
    ) -> (Vec<u32>, usize) {
        let mut row = vec![0u32; card_count()];
        let mut size = 0usize;
        for (name, &count) in cards {
            if count == 0 {
                issues.push(DeckIssue::positive_count(name, section));
            }
            match deck_definition(world_pool(), name) {
                Ok(definition) => {
                    let id = definition.card_def_id.0 as usize;
                    size = size.saturating_add(count);
                    if count > 0
                        && matches!(self.limits, CopyLimits::Fixed(_))
                        && self.limit(id) == CopyLimit::Finite(0)
                    {
                        issues.push(DeckIssue {
                            section: Some(section),
                            ..self.copy_issue(id, 0)
                        });
                    } else {
                        row[id] = u32::try_from(count).unwrap_or(u32::MAX);
                    }
                }
                Err(mut issue) => {
                    issue.section = Some(section);
                    issues.push(issue);
                }
            }
        }
        (row, size)
    }
}

/// Construction rules over a fixed legal card list, shared by Constructed
/// and set-level Limited.
#[derive(Clone, Debug)]
pub struct FixedList {
    limits: Vec<CopyLimit>,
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
        let mut limits = vec![CopyLimit::Finite(0); card_count()];
        let default_limit = max_copies.map_or(CopyLimit::Unlimited, CopyLimit::Finite);
        for name in cards {
            let id = format_card_id(name)?;
            limits[id] = if basics()[id] {
                CopyLimit::Unlimited
            } else {
                default_limit
            };
        }
        if include_basics {
            for (limit, &basic) in limits.iter_mut().zip(basics()) {
                if basic {
                    *limit = CopyLimit::Unlimited;
                }
            }
        }
        for name in unlimited {
            let id = format_card_id(name)?;
            if limits[id] == CopyLimit::Finite(0) {
                return Err(ContentError(format!(
                    "{name}: unlimited cards must be legal in this format"
                )));
            }
            limits[id] = CopyLimit::Unlimited;
        }
        Ok(Self {
            limits,
            min_cards,
            max_copies,
            max_sideboard,
        })
    }

    fn rules(&self) -> DeckRules<'_> {
        DeckRules {
            limits: CopyLimits::Fixed(&self.limits),
            min_cards: self.min_cards,
        }
    }

    pub fn cards(&self) -> Vec<bool> {
        self.limits
            .iter()
            .map(|&limit| limit != CopyLimit::Finite(0))
            .collect()
    }

    pub fn unlimited(&self) -> Vec<bool> {
        self.limits
            .iter()
            .map(|&limit| limit == CopyLimit::Unlimited)
            .collect()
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
        self.rules().issues(deck, self.max_sideboard)
    }

    pub fn legal(&self, deck: &[u32]) -> Result<bool, ContentError> {
        self.rules().legal(deck)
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
        self.rules().available(deck, cap)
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
    use crate::format::limited::{CardPool, SetLimited};

    #[test]
    fn fixed_lists_can_cover_the_world_and_offer_unlimited_copies() {
        let names: Vec<_> = world_pool()
            .definitions
            .iter()
            .filter(|definition| definition.eligibility == Eligibility::Eligible)
            .map(|definition| definition.registry_name.clone())
            .collect();
        assert!(names.len() > MAX_SETUP_CARDS);
        let format = SetLimited::new(&names).unwrap();
        let rules = format.rules();
        assert_eq!(rules.cards(), axis().eligible);
        assert_eq!(rules.unlimited(), axis().eligible);
        assert!(CardPool::new(names.into_iter().map(|name| (name, 1)).collect()).is_err());

        let elves = card_id("Llanowar Elves").unwrap();
        let mut row = vec![0; card_count()];
        row[elves] = 39;
        let next = rules.available(&row, None).unwrap();
        assert_eq!(next.copies[elves], 21);
        assert!(!next.can_stop);
        row[elves] = 60;
        assert!(rules.legal(&row).unwrap());
        assert!(rules.available(&row, None).unwrap().can_stop);
    }
}
