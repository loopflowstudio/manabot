//! Deck construction rules over the catalog's card axis. Pool-based and
//! fixed-list formats supply copy limits to the same row checks and offers.
//! World admission supplies deck-entry eligibility independently of format.

use std::{collections::BTreeMap, sync::OnceLock};

use self::constructed::Constructed;
use crate::{
    cards::{
        content_pack::default_content_pack,
        deck_admission::{deck_definition, DeckIssue, DeckSection, MAX_SETUP_CARDS},
        world_pool, ContentError, Eligibility,
    },
    state::{
        card::{CardDefId, ObjectDefinition, StaticAbility},
        deck::Deck,
        subtype::is_basic_land_type,
    },
};

pub mod collation;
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
    /// The basic land station (MTR 7.3): eligible non-snow basic lands with a
    /// basic land type, from printed characteristics, never a name allowlist.
    /// Wastes and snow basics are basic but come only from a Limited pool.
    basics: Vec<bool>,
    /// Every eligible basic land (CR 100.2a), Wastes included, and cards whose
    /// printed ability lifts the Constructed cap (CR 113.6n).
    unlimited: Vec<bool>,
}

fn axis() -> &'static Axis {
    static AXIS: OnceLock<Axis> = OnceLock::new();
    AXIS.get_or_init(|| {
        let catalog = default_content_pack();
        let mut eligible = vec![false; catalog.len()];
        for row in &world_pool().definitions {
            eligible[row.card_def_id.0 as usize] = row.eligibility == Eligibility::Eligible;
        }
        let (basics, unlimited) = catalog
            .definition_entries()
            .map(|(id, card)| {
                if !eligible[id.0 as usize] {
                    return (false, false);
                }
                let supertype = |name: &str| card.supertypes.iter().any(|s| s == name);
                let basic_land = supertype("basic") && card.types.is_land();
                let station = basic_land
                    && !supertype("snow")
                    && card.subtypes.iter().any(|s| is_basic_land_type(s));
                let unlimited =
                    basic_land || card.statics.contains(&StaticAbility::AnyNumberInDeck);
                (station, unlimited)
            })
            .unzip();
        Axis {
            eligible,
            basics,
            unlimited,
        }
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

/// Front-face deck cards in the installed catalog's unique name order.
pub(crate) fn eligible_cards() -> impl Iterator<Item = &'static ObjectDefinition> {
    default_content_pack()
        .definitions()
        .zip(eligible())
        .filter_map(|(card, &eligible)| eligible.then_some(card))
}

/// The basic land station over the card axis: cards a Limited pool does not
/// limit and `include_basics` admits (MTR 7.3).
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
    Limited {
        cards: &'a [bool],
        pool: Option<&'a [u32]>,
    },
    Constructed(&'a Constructed),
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
            Self::Limited { .. } => limited::LIMITED_MIN_CARDS,
            Self::Constructed(format) => format.min_cards,
        }
    }

    fn is_format_illegal(&self, id: usize) -> bool {
        match self {
            Self::Limited { cards, .. } => !cards[id],
            Self::Constructed(format) => format.limits[id] == Some(0),
        }
    }

    fn limit(&self, id: usize) -> Option<u32> {
        match self {
            Self::Limited { cards, .. } if !cards[id] => Some(0),
            Self::Limited {
                pool: Some(pool), ..
            } if !basics()[id] => Some(pool[id]),
            Self::Limited { .. } => None,
            Self::Constructed(format) => format.limits[id],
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
            match self {
                Self::Limited { pool: Some(_), .. } if limit == 0 => {
                    ("pool_count", format!("{name}: not in the pool"))
                }
                Self::Limited { pool: Some(_), .. } => (
                    "pool_count",
                    format!("{name}: deck exceeds the pool count of {limit}"),
                ),
                _ => (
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
            deck.iter()
                .enumerate()
                .map(|(id, &count)| match self.limit(id) {
                    Some(limit) => (limit - count).min(slots),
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
                Self::Limited { .. } => "Limited",
                Self::Constructed(_) => "format",
            };
            issues.push(DeckIssue {
                section: Some(DeckSection::Main),
                ..DeckIssue::format(format!(
                    "{format} requires at least {} main-deck cards",
                    self.min_cards()
                ))
            });
        }
        if let Self::Constructed(format) = self {
            if let Some(cap) = format.max_sideboard.filter(|&cap| sideboard > cap) {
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

fn legal_card_mask(cards: &[String], include_basics: bool) -> Result<Vec<bool>, ContentError> {
    let basics = basics();
    let mut mask = if include_basics {
        basics.to_vec()
    } else {
        vec![false; card_count()]
    };
    for name in cards {
        let id = format_card_id(name)?;
        if !include_basics && basics[id] {
            return Err(ContentError(format!(
                "{name}: basic lands are forbidden with include_basics=False"
            )));
        }
        mask[id] = true;
    }
    Ok(mask)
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
