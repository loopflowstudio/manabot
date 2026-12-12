//! Estimate which printed costs the visible pool and untapped sources can cover.

use super::{
    knowledge::{mana_bits, profile},
    value,
};
use crate::agent::observation::PermanentData;
use crate::state::card::{ActivatedAbilityDefinition, ActivationZone, Keyword};
use crate::state::mana::{Color, Mana as ManaOutput, ManaCost};

pub(super) fn battlefield_activations(
    p: &PermanentData,
) -> impl Iterator<Item = &ActivatedAbilityDefinition> {
    let abilities = if p.abilities_lost {
        p.remaining_activations.as_slice()
    } else {
        profile(p.registry_key, 0)
            .map(|prof| prof.printed.activated_abilities.as_slice())
            .unwrap_or_default()
    };
    abilities
        .iter()
        .filter(|a| a.zone == ActivationZone::Battlefield)
}

pub(super) fn permanent_mana_colors(p: &PermanentData) -> u8 {
    if p.abilities_lost {
        battlefield_activations(p)
            .filter(|ability| ability.taps_source() && ability.mana_cost.mana_value == 0)
            .filter_map(|ability| ability.mana_choices())
            .flatten()
            .fold(0, |bits, mana| bits | mana_bits(&mana))
    } else {
        profile(p.registry_key, 0).map_or(0, |prof| prof.mana_colors)
    }
}

pub(super) fn can_pay_tap_cost(p: &PermanentData) -> bool {
    !p.tapped && (!value::is_creature(p) || !p.is_summoning_sick || p.keywords.has(Keyword::Haste))
}

pub(super) fn fixed_mana_output(p: &PermanentData) -> Option<ManaOutput> {
    if !can_pay_tap_cost(p) {
        return None;
    }
    let mana = if p.abilities_lost {
        let mut abilities = battlefield_activations(p).filter(|a| a.is_mana_ability());
        let ability = abilities.next()?;
        if abilities.next().is_some() || !ability.is_simple_mana_tap() {
            return None;
        }
        let [mana] = <[ManaOutput; 1]>::try_from(ability.mana_choices()?).ok()?;
        mana
    } else {
        let [ability] = profile(p.registry_key, 0)?
            .printed
            .mana_abilities
            .as_slice()
        else {
            return None;
        };
        ability.mana.clone()
    };
    mana.classes().is_empty().then_some(mana)
}

#[derive(Default)]
pub(super) struct Mana {
    pub(super) total: i32,
    colors: [i32; 6],
    flexible: Vec<u8>,
}

impl Mana {
    pub(super) fn visible(pool: [i32; 6], permanents: &[PermanentData]) -> Self {
        let mut available = Self {
            total: pool.iter().sum(),
            colors: pool,
            flexible: Vec::new(),
        };
        for p in permanents.iter().filter(|p| can_pay_tap_cost(p)) {
            let colors = permanent_mana_colors(p);
            if colors != 0 || p.card_types.is_land && !p.abilities_lost {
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
