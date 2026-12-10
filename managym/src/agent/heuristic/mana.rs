//! Estimate which printed costs the visible pool and untapped sources can cover.

use super::{knowledge::profile, value, Board};
use crate::state::card::Keyword;
use crate::state::mana::{Color, ManaCost};

#[derive(Default)]
pub(super) struct Mana {
    pub(super) total: i32,
    colors: [i32; 6],
    flexible: Vec<u8>,
}

impl Mana {
    pub(super) fn visible(board: &Board<'_>, own: bool) -> Self {
        let player = if own {
            &board.raw.agent
        } else {
            &board.raw.opponent
        };
        let mut available = Self {
            total: player.mana.iter().sum(),
            colors: player.mana,
            flexible: Vec::new(),
        };
        for p in board.permanents(own).iter().filter(|p| {
            !p.tapped
                && !p.abilities_lost
                && (!value::is_creature(p)
                    || !p.is_summoning_sick
                    || p.keywords.has(Keyword::Haste))
        }) {
            let colors = profile(p.registry_key, 0).map_or(0, |p| p.mana_colors);
            if colors != 0 || p.card_types.is_land {
                available.total += 1;
                match colors.count_ones() {
                    0 => {}
                    1 => available.colors[colors.trailing_zeros() as usize] += 1,
                    _ => available.flexible.push(colors),
                }
            }
        }
        available
    }

    pub(super) fn fits(&self, first: Price<'_>, second: Price<'_>) -> bool {
        if first.total + second.total > self.total {
            return false;
        }
        let costs = [first.cost, first.kicker, second.cost, second.kicker];
        let fixed: [i32; 6] = std::array::from_fn(|color| {
            costs
                .iter()
                .flatten()
                .map(|cost| {
                    i32::from(cost.cost[color])
                        + i32::from(cost.phyrexian.get(color).copied().unwrap_or_default())
                })
                .sum()
        });
        let hybrid = || {
            costs
                .iter()
                .flatten()
                .flat_map(|cost| cost.hybrid.iter())
                .map(|[a, b]| a.bit() | b.bit())
        };
        if hybrid().next().is_none() && fixed.iter().zip(self.colors).all(|(&n, have)| n <= have) {
            return true;
        }
        // Hall's condition for the pip-to-source matching. All pips whose
        // payment colors lie in a subset must fit sources offering that subset.
        // There are at most 63 subsets, regardless of the number of sources.
        let mut colors = hybrid().fold(0, |all, pip| all | pip);
        for (i, (&want, have)) in fixed.iter().zip(self.colors).enumerate() {
            if want > have {
                colors |= 1 << i;
            }
        }
        // A color with only fixed demand and enough fixed output cannot
        // constrain any remaining matching once those fixed pips are paid.
        let mut subset = colors;
        while subset != 0 {
            let mut balance = self.flexible.iter().filter(|&&m| m & subset != 0).count() as i32;
            for (i, (&want, have)) in fixed.iter().zip(self.colors).enumerate() {
                if subset & (1 << i) != 0 {
                    balance += have - want;
                }
            }
            if balance < hybrid().filter(|&pip| pip & subset == pip).count() as i32 {
                return false;
            }
            subset = (subset - 1) & colors;
        }
        true
    }

    pub(super) fn color_capacity(&self, color: Color) -> i32 {
        self.colors[color as usize]
            + self
                .flexible
                .iter()
                .filter(|&&source| source & color.bit() != 0)
                .count() as i32
    }
}

#[derive(Clone, Copy)]
pub(super) struct Price<'a> {
    pub(super) cost: Option<&'a ManaCost>,
    pub(super) kicker: Option<&'a ManaCost>,
    pub(super) total: i32,
}

impl<'a> Price<'a> {
    pub(super) fn printed(cost: &'a ManaCost) -> Self {
        Self {
            cost: Some(cost),
            kicker: None,
            total: i32::from(cost.mana_value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_mana_cannot_spend_one_flexible_source_twice() {
        let red = ManaCost::parse("{R}");
        let blue = ManaCost::parse("{U}");
        let hybrid = ManaCost::parse("{U/R}");
        let mut mana = Mana {
            total: 2,
            colors: [0, 0, 0, 0, 0, 1],
            flexible: vec![Color::Red.bit() | Color::Blue.bit()],
        };
        assert!(!mana.fits(Price::printed(&red), Price::printed(&blue)));
        assert!(!mana.fits(Price::printed(&red), Price::printed(&hybrid)));
        mana.colors[Color::Blue as usize] += 1;
        assert!(mana.fits(Price::printed(&red), Price::printed(&hybrid)));
    }
}
