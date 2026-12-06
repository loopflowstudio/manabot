//! Seeded Play Booster packs and sealed pools from a set's collation.
//!
//! Pack `i` of a seed is drawn from its own RNG stream keyed by `(seed, i)`,
//! so `open_packs(seed, n)` is a prefix of `open_packs(seed, m)` for `n < m`:
//! a draft is `open_packs(seed, seats * rounds)` and a pod can grow without
//! reshuffling. Foils are ordinary cards here.

use std::{
    collections::{BTreeMap, HashMap},
    sync::OnceLock,
};

use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{card_count, limited::CardPool};
use crate::{
    cards::{content_pack::default_content_pack, deck_admission::MAX_SETUP_CARDS, ContentError},
    state::collation::{Booster, CollationCard, SetCollation, Sheet},
};

/// Most packs one call opens.
pub const MAX_PACKS: usize = 100_000;
/// Monocolor retries before a balanced sheet draws one card per needed color.
const BALANCE_ATTEMPTS: usize = 64;
const ALL_COLORS: u8 = 0b11111;

/// One set's chosen booster with every card resolved to the card axis.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "managym.format"))]
pub struct BoosterCollation {
    collation: &'static SetCollation,
    arena: bool,
    /// Card axis index per collation card.
    axis: Vec<usize>,
}

impl BoosterCollation {
    /// Set codes `of_set` opens: those with every card defined.
    pub fn sets() -> Vec<&'static str> {
        default_content_pack()
            .collations()
            .iter()
            .filter(|collation| collation.unadmitted().next().is_none())
            .map(|collation| collation.set)
            .collect()
    }

    /// Opens a complete set's paper booster, or its Arena booster.
    pub fn of_set(set: &str, arena: bool) -> Result<Self, ContentError> {
        let collation = default_content_pack()
            .collation(set)
            .ok_or_else(|| ContentError(format!("unknown collation set {set:?}")))?;
        let missing: Vec<_> = collation.unadmitted().collect();
        if !missing.is_empty() {
            let shown = missing
                .iter()
                .take(5)
                .copied()
                .collect::<Vec<_>>()
                .join(", ");
            return Err(ContentError(format!(
                "{set:?} collation has {} cards without a definition, e.g. {shown}",
                missing.len()
            )));
        }
        check(collation, arena).map_err(|message| ContentError(format!("{set:?}: {message}")))?;
        let axis = collation
            .cards
            .iter()
            .map(|card| axis_index(card.key.expect("admitted")))
            .collect();
        Ok(Self {
            collation,
            arena,
            axis,
        })
    }

    pub fn set(&self) -> &'static str {
        self.collation.set
    }

    pub fn arena(&self) -> bool {
        self.arena
    }

    pub fn pack_size(&self) -> usize {
        self.collation.booster(self.arena).pack_size()
    }

    /// Cards a pack can hold, over the card axis.
    pub fn card_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; card_count()];
        for &index in &self.axis {
            mask[index] = true;
        }
        mask
    }

    /// Packs `0..count` of `seed`.
    pub fn open_packs(&self, seed: u64, count: usize) -> Result<Vec<CardPool>, ContentError> {
        if count > MAX_PACKS {
            return Err(ContentError(format!("count must be at most {MAX_PACKS}")));
        }
        (0..count as u64)
            .map(|index| CardPool::from_counts(&self.pack_counts(seed, index)))
            .collect()
    }

    /// Packs `0..packs` of `seed`, merged into one pool.
    pub fn open_sealed(&self, seed: u64, packs: usize) -> Result<CardPool, ContentError> {
        if packs == 0 || packs.saturating_mul(self.pack_size()) > MAX_SETUP_CARDS {
            return Err(ContentError(format!(
                "packs must be from 1 to {} for {}-card packs",
                MAX_SETUP_CARDS / self.pack_size(),
                self.pack_size()
            )));
        }
        let mut counts = vec![0; card_count()];
        for index in 0..packs as u64 {
            for (total, count) in counts.iter_mut().zip(self.pack_counts(seed, index)) {
                *total += count;
            }
        }
        CardPool::from_counts(&counts)
    }

    fn pack_counts(&self, seed: u64, index: u64) -> Vec<u32> {
        let mut counts = vec![0; card_count()];
        for card in draw_pack(self.collation, self.arena, seed, index) {
            counts[self.axis[card]] += 1;
        }
        counts
    }
}

/// Card names per pack for packs `0..count` of any checked-in set, complete or
/// not: the validator samples `fin` through the one sampler with this.
pub fn pack_names(
    set: &str,
    arena: bool,
    seed: u64,
    count: usize,
) -> Result<Vec<BTreeMap<String, usize>>, ContentError> {
    if count > MAX_PACKS {
        return Err(ContentError(format!("count must be at most {MAX_PACKS}")));
    }
    let collation = default_content_pack()
        .collation(set)
        .ok_or_else(|| ContentError(format!("unknown collation set {set:?}")))?;
    check(collation, arena).map_err(|message| ContentError(format!("{set:?}: {message}")))?;
    Ok((0..count as u64)
        .map(|index| {
            let mut names = BTreeMap::new();
            for card in draw_pack(collation, arena, seed, index) {
                *names.entry(collation.cards[card].name.clone()).or_default() += 1;
            }
            names
        })
        .collect())
}

fn axis_index(key: &str) -> usize {
    static AXIS: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    AXIS.get_or_init(|| {
        default_content_pack()
            .definition_entries()
            .filter(|(_, definition)| !definition.key.is_empty())
            .map(|(id, definition)| (definition.key, id.0 as usize))
            .collect()
    })[key]
}

/// The collation card indexes of pack `index` under `seed`.
pub fn draw_pack(collation: &SetCollation, arena: bool, seed: u64, index: u64) -> Vec<usize> {
    let booster = collation.booster(arena);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(index);
    let total: u64 = booster.variants.iter().map(|variant| variant.weight).sum();
    let mut pick = rng.gen_range(0..total);
    let variant = booster
        .variants
        .iter()
        .find(|variant| match pick.checked_sub(variant.weight) {
            Some(rest) => {
                pick = rest;
                false
            }
            None => true,
        })
        .expect("pick is below the total weight");
    let mut pack = Vec::with_capacity(booster.pack_size());
    for &(sheet, count) in &variant.draws {
        pack.extend(draw_sheet(
            &booster.sheets[sheet],
            &collation.cards,
            count as usize,
            &mut rng,
        ));
    }
    pack
}

/// `count` cards from one sheet: every card (weights are copies) when fixed,
/// else weighted draws, without replacement unless the sheet allows duplicates.
pub fn draw_sheet(
    sheet: &Sheet,
    cards: &[CollationCard],
    count: usize,
    rng: &mut impl Rng,
) -> Vec<usize> {
    if sheet.fixed {
        return sheet
            .cards
            .iter()
            .flat_map(|&(card, copies)| std::iter::repeat(card).take(copies as usize))
            .collect();
    }
    if !sheet.balance_colors {
        let mut weights: Vec<_> = sheet.cards.iter().map(|&(_, weight)| weight).collect();
        return weighted(sheet, &mut weights, count, rng);
    }
    let mut weights: [_; 3] = std::array::from_fn(|_| vec![0; sheet.cards.len()]);
    let (mut sizes, mut totals) = ([0; 3], [0u128; 3]);
    let (mut required, mut mono_colors) = (0, 0);
    for (slot, &(card, weight)) in sheet.cards.iter().enumerate() {
        let mask = cards[card].colors & ALL_COLORS;
        let arity = mask.count_ones().min(2) as usize;
        required |= mask;
        if arity == 1 {
            mono_colors |= mask;
        }
        weights[arity][slot] = weight;
        sizes[arity] += 1;
        totals[arity] += u128::from(weight);
    }
    let [mut colorless, mut mono, mut multi] = weights;
    let [n_colorless, n_mono, n_multi] = sizes;
    let [w_colorless, w_mono, w_multi] = totals;
    let colors = required.count_ones() as usize;
    let spare = if count > colors {
        count - colors
    } else {
        count
    };
    let (min, cap) = if sheet.allow_duplicates {
        (0, spare)
    } else {
        let min = count.saturating_sub(n_mono + n_multi);
        (min, spare.min(n_colorless).max(min))
    };
    let colorless_count = draw_count(min, cap, count, w_colorless, totals.iter().sum(), rng);
    let mut drawn = weighted(sheet, &mut colorless, colorless_count, rng);
    let rem = count - colorless_count;

    // Once there is room for full coverage, leave enough monocolor slots to
    // supply the colors that even a single multicolor card cannot cover.
    let spare = if rem >= colors {
        rem - colors.saturating_sub(2)
    } else {
        rem
    };
    let (min, cap) = if sheet.allow_duplicates {
        (0, spare)
    } else {
        let min = rem.saturating_sub(n_mono);
        (min, spare.min(n_multi).max(min))
    };
    let multi_count = draw_count(min, cap, rem, w_multi, w_mono + w_multi, rng);
    let multicolor = weighted(sheet, &mut multi, multi_count, rng);
    let covered = multicolor
        .iter()
        .fold(0, |mask, &card| mask | cards[card].colors & ALL_COLORS);
    drawn.extend(multicolor);

    let mono_count = rem - multi_count;
    let needed = mono_colors & !covered;
    let coverage = colors
        .min(rem)
        .saturating_sub(covered.count_ones() as usize)
        .min(mono_count)
        .min(needed.count_ones() as usize);
    if coverage == 0 {
        drawn.extend(weighted(sheet, &mut mono, mono_count, rng));
        return drawn;
    }
    let mut remaining = mono.clone();
    for _ in 0..BALANCE_ATTEMPTS {
        let monocolor = weighted(sheet, &mut remaining, mono_count, rng);
        let covered = monocolor
            .iter()
            .fold(0, |colors, &card| colors | cards[card].colors)
            & needed;
        if covered.count_ones() as usize >= coverage {
            drawn.extend(monocolor);
            return drawn;
        }
        remaining.copy_from_slice(&mono);
    }
    // Fallback: one card per needed color first, then the rest by weight.
    let mut colors: Vec<_> = (0..5)
        .map(|bit| 1 << bit)
        .filter(|bit| needed & bit != 0)
        .collect();
    if coverage < colors.len() {
        colors.shuffle(rng);
    }
    for color in colors.into_iter().take(coverage) {
        let mut of_color: Vec<u64> = sheet
            .cards
            .iter()
            .zip(&mono)
            .map(|(&(card, _), &weight)| {
                if cards[card].colors & color != 0 {
                    weight
                } else {
                    0
                }
            })
            .collect();
        for index in weighted(sheet, &mut of_color, 1, rng) {
            let slot = sheet
                .cards
                .iter()
                .position(|&(card, _)| card == index)
                .unwrap();
            if !sheet.allow_duplicates {
                mono[slot] = 0;
            }
            drawn.push(index);
        }
    }
    drawn.extend(weighted(sheet, &mut mono, mono_count - coverage, rng));
    drawn
}

/// Share the expected count across the optional slots, after the mandatory ones.
fn draw_count(
    min: usize,
    cap: usize,
    count: usize,
    group_weight: u128,
    total_weight: u128,
    rng: &mut impl Rng,
) -> usize {
    let target = (count as u128 * group_weight).saturating_sub(min as u128 * total_weight);
    let trials = (cap - min) as u128 * total_weight;
    min + (min..cap)
        .filter(|_| target > 0 && (target >= trials || rng.gen_range(0..trials) < target))
        .count()
}

fn weighted(sheet: &Sheet, weights: &mut [u64], count: usize, rng: &mut impl Rng) -> Vec<usize> {
    let mut drawn = Vec::with_capacity(count);
    for _ in 0..count {
        let total: u64 = weights.iter().sum();
        if total == 0 {
            break;
        }
        let mut pick = rng.gen_range(0..total);
        let slot = weights
            .iter()
            .position(|&weight| match pick.checked_sub(weight) {
                Some(rest) => {
                    pick = rest;
                    false
                }
                None => true,
            })
            .expect("pick is below the total weight");
        if !sheet.allow_duplicates {
            weights[slot] = 0;
        }
        drawn.push(sheet.cards[slot].0);
    }
    drawn
}

/// Every layout has one pack size and every sheet can supply its draws.
fn check(collation: &SetCollation, arena: bool) -> Result<(), String> {
    let booster: &Booster = collation.booster(arena);
    let size = booster.pack_size();
    for variant in &booster.variants {
        let total: usize = variant.draws.iter().map(|&(_, n)| n as usize).sum();
        if variant.weight == 0 || total != size {
            return Err(format!("a pack layout holds {total} cards, not {size}"));
        }
        for &(sheet, count) in &variant.draws {
            let sheet = &booster.sheets[sheet];
            let feasible = if sheet.fixed {
                sheet.cards.iter().map(|&(_, copies)| copies).sum::<u64>() == u64::from(count)
            } else if sheet.allow_duplicates {
                !sheet.cards.is_empty()
            } else {
                sheet.cards.len() >= count as usize
            };
            if !feasible || sheet.cards.iter().any(|&(_, weight)| weight == 0) {
                return Err(format!("a sheet cannot supply {count} cards"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collations() -> &'static [SetCollation] {
        default_content_pack().collations()
    }

    #[test]
    fn every_checked_in_booster_is_feasible_and_prefix_stable() {
        for collation in collations() {
            for arena in [false, true] {
                check(collation, arena).unwrap_or_else(|e| panic!("{} {e}", collation.set));
                let size = collation.booster(arena).pack_size();
                for index in 0..50 {
                    let pack = draw_pack(collation, arena, 7, index);
                    assert_eq!(pack.len(), size, "{} pack {index}", collation.set);
                    assert_eq!(pack, draw_pack(collation, arena, 7, index));
                }
                assert_ne!(
                    draw_pack(collation, arena, 7, 0),
                    draw_pack(collation, arena, 8, 0)
                );
            }
        }
    }

    #[test]
    fn pack_sizes_follow_the_product() {
        let size = |set: &str, arena| {
            default_content_pack()
                .collation(set)
                .unwrap()
                .booster(arena)
                .pack_size()
        };
        assert_eq!((size("vow", false), size("vow", true)), (15, 14));
        for set in ["fdn", "fin", "fra", "hob", "tla"] {
            assert_eq!(size(set, true), 14, "{set}");
        }
    }

    #[test]
    fn balanced_sheets_cover_every_color_they_hold() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut balanced = 0;
        for collation in collations() {
            for booster in [&collation.paper, &collation.arena] {
                for sheet in booster.sheets.iter().filter(|sheet| sheet.balance_colors) {
                    balanced += 1;
                    let count = booster
                        .variants
                        .iter()
                        .flat_map(|variant| &variant.draws)
                        .filter(|&&(index, _)| std::ptr::eq(&booster.sheets[index], sheet))
                        .map(|&(_, count)| count as usize)
                        .max()
                        .unwrap();
                    let required = sheet
                        .cards
                        .iter()
                        .fold(0, |c, &(card, _)| c | collation.cards[card].colors);
                    for _ in 0..200 {
                        let drawn = draw_sheet(sheet, &collation.cards, count, &mut rng);
                        let colors = drawn
                            .iter()
                            .fold(0, |c, &card| c | collation.cards[card].colors);
                        assert_eq!(colors & required & ALL_COLORS, required & ALL_COLORS);
                    }
                }
            }
        }
        assert!(balanced > 0);
    }

    #[test]
    fn balanced_commons_keep_each_cards_sheet_rate() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let trials = 8192;
        for (set, counts) in [("fra", [5, 6]), ("tla", [6, 7])] {
            let collation = default_content_pack().collation(set).unwrap();
            let cards = &collation.cards;
            let sheet = collation
                .arena
                .sheets
                .iter()
                .find(|s| s.balance_colors)
                .unwrap();
            assert!(sheet.cards.iter().all(|&(_, weight)| weight == 1));
            for count in counts {
                let mut hits = vec![0; cards.len()];
                for _ in 0..trials {
                    let drawn = draw_sheet(sheet, cards, count, &mut rng);
                    assert_eq!(drawn.len(), count);
                    let mut colored_count = 0;
                    let mut colors = 0;
                    for card in drawn {
                        hits[card] += 1;
                        let mask = cards[card].colors & ALL_COLORS;
                        colored_count += usize::from(mask != 0);
                        colors |= mask;
                    }
                    let expected = if count == 5 { colored_count.min(5) } else { 5 };
                    assert!(colors.count_ones() as usize >= expected, "{set} {count}");
                }
                let expected = count as f64 / sheet.cards.len() as f64;
                for &(card, _) in &sheet.cards {
                    let observed = hits[card] as f64 / f64::from(trials);
                    assert!(
                        (observed - expected).abs() < 0.01,
                        "{set} {count} commons: {} appears at {observed}, expected {expected}",
                        cards[card].name
                    );
                }
            }
        }
    }

    #[test]
    fn fixed_sheets_emit_every_card_once_per_copy() {
        let fra = default_content_pack().collation("fra").unwrap();
        let sheet = fra.paper.sheets.iter().find(|sheet| sheet.fixed).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut drawn = draw_sheet(sheet, &fra.cards, 2, &mut rng);
        drawn.sort_unstable();
        let mut copies: Vec<_> = sheet
            .cards
            .iter()
            .flat_map(|&(c, n)| vec![c; n as usize])
            .collect();
        copies.sort_unstable();
        assert_eq!(drawn, copies);
    }

    #[test]
    fn sets_lists_only_sets_that_open() {
        assert_eq!(
            BoosterCollation::sets(),
            ["fdn", "fra", "hob", "tla", "vow"]
        );
    }

    #[test]
    fn pack_names_match_opened_pools_and_reach_incomplete_sets() {
        let booster = BoosterCollation::of_set("fdn", true).unwrap();
        let pools = booster.open_packs(3, 4).unwrap();
        let names = pack_names("fdn", true, 3, 4).unwrap();
        for (pool, pack) in pools.iter().zip(&names) {
            assert_eq!(pool.cards().len(), pack.len());
            assert!(pack
                .iter()
                .all(|(name, n)| pool.cards()[name.as_str()] == *n));
        }
        assert_eq!(pack_names("fin", true, 1, 2).unwrap().len(), 2);
    }

    #[test]
    fn incomplete_and_unknown_sets_are_rejected() {
        let error = BoosterCollation::of_set("fin", true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("without a definition"), "{error}");
        assert!(BoosterCollation::of_set("zzz", false).is_err());
    }

    #[test]
    fn complete_sets_open_pools_a_limited_deck_can_use() {
        for set in ["fdn", "tla", "fra", "vow", "hob"] {
            let booster = BoosterCollation::of_set(set, true).unwrap();
            let packs = booster.open_packs(7, 24).unwrap();
            assert!(packs
                .iter()
                .all(|pack| pack.cards().values().sum::<usize>() == booster.pack_size()));
            assert_eq!(booster.open_packs(7, 6).unwrap(), packs[..6]);
            let sealed = booster.open_sealed(7, 6).unwrap();
            assert_eq!(
                sealed.cards().values().sum::<usize>(),
                6 * booster.pack_size()
            );
        }
        let booster = BoosterCollation::of_set("fdn", true).unwrap();
        assert!(booster.open_sealed(7, 0).is_err());
        assert!(booster.open_sealed(7, 1_000).is_err());
        assert!(booster.open_packs(7, MAX_PACKS + 1).is_err());
    }
}
