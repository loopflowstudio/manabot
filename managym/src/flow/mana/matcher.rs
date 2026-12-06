//! Boolean feasibility for payments funded by independent single-unit taps.
//! Each permanent contributes one unit, however many mana modes or help
//! options that tap has. Concrete steps and receipts still use the engine.

use super::*;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Unit {
    color: usize,
    restriction: Option<ManaRestriction>,
}

impl Unit {
    fn from_output(output: &Mana) -> Option<Self> {
        if output.total() != 1 {
            return None;
        }
        pooled_units(output)
            .next()
            .map(|(color, restriction, _)| Self {
                color,
                restriction: restriction.cloned(),
            })
    }
}

fn pooled_units(pool: &Mana) -> impl Iterator<Item = (usize, Option<&ManaRestriction>, u8)> {
    std::iter::once((None, &pool.mana))
        .chain(
            pool.classes()
                .iter()
                .map(|(class, amounts)| (class.restriction.as_ref(), amounts)),
        )
        .flat_map(|(restriction, amounts)| {
            amounts
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, count)| count > 0)
                .map(move |(color, count)| (color, restriction, count))
        })
}

#[derive(Debug, Default, PartialEq, Eq, Hash)]
struct TapSupply {
    ordinary: ManaTypeSet,
    restricted: Vec<Unit>,
    convoke: ManaTypeSet,
    keyword: bool,
    waterbend: bool,
    /// An omitted option can complete a payment the indexed subset cannot.
    incomplete: bool,
}

impl TapSupply {
    fn from_source<'a>(
        source: &ManaSource,
        keep_tap: bool,
        abilities: impl Iterator<Item = &'a ManaActivation>,
    ) -> Self {
        let mut supply = Self::default();
        if keep_tap && source.untapped {
            supply.convoke = source.convoke_colors;
            supply.keyword = source.keyword;
            supply.waterbend = source.waterbend;
            if let Some(fixed) = &source.fixed {
                supply.include_output(fixed);
            }
        }
        for ability in abilities {
            if ability.tap_source && (!keep_tap || !source.untapped) {
                continue;
            }
            if single_unit_tap(ability) {
                for output in ability.outputs.iter() {
                    supply.include_output(output);
                }
            } else {
                supply.incomplete = true;
            }
        }
        supply.restricted.sort_unstable();
        supply.restricted.dedup();
        supply
    }

    fn include_output(&mut self, output: &Mana) {
        if let Some(unit) = Unit::from_output(output) {
            if unit.restriction.is_none() {
                self.ordinary.insert(ManaTypeSet::bit(unit.color));
            } else {
                self.restricted.push(unit);
            }
        } else {
            self.incomplete = true;
        }
    }

    fn pays(&self, pip: &Pip<'_>) -> bool {
        (match pip.help {
            Taps::None => false,
            Taps::Convoke => !self.convoke.intersection(pip.colors).is_empty(),
            Taps::Keyword => self.keyword,
            Taps::Any => self.waterbend,
        }) || !self.ordinary.intersection(pip.colors).is_empty()
            || self
                .restricted
                .iter()
                .any(|unit| pip.accepts(unit.color, unit.restriction.as_ref()))
    }
}

pub(super) fn single_unit_tap(ability: &ManaActivation) -> bool {
    ability.is_free_tap()
        && ability.counter_cost.is_none()
        && !ability.facts.counters
        && !ability.facts.life
        && !ability.facts.exhaust_closes_reuse
        && !ability.facts.unverified_suffix
        && !ability.outputs.is_empty()
        && ability.outputs.iter().all(|output| output.total() == 1)
}

/// Immutable totals and identity-to-class lookup for one source projection.
/// Source order matters to witness selection, but not to these counts.
#[derive(Debug)]
pub(super) struct SupplyIndex {
    classes: Vec<(TapSupply, u32)>,
    incomplete: bool,
    by_permanent: FastHashMap<PermanentId, usize>,
}

impl SupplyIndex {
    pub(super) fn all(sources: &[ManaSource]) -> Self {
        Self::projected(
            sources
                .iter()
                .map(|source| (source, true, source.abilities.iter())),
        )
    }

    pub(super) fn projected<'a>(
        sources: impl Iterator<
            Item = (
                &'a ManaSource,
                bool,
                impl Iterator<Item = &'a ManaActivation>,
            ),
        >,
    ) -> Self {
        let mut groups = FastHashMap::default();
        let mut by_permanent = FastHashMap::default();
        for (source, keep_tap, abilities) in sources {
            let supply = TapSupply::from_source(source, keep_tap, abilities);
            if supply == TapSupply::default() {
                continue;
            }
            let next = groups.len();
            let (class, count) = groups.entry(supply).or_insert((next, 0));
            *count += 1;
            by_permanent.insert(source.permanent, *class);
        }
        let mut classes: Vec<_> = (0..groups.len())
            .map(|_| (TapSupply::default(), 0))
            .collect();
        let mut incomplete = false;
        for (supply, (class, count)) in groups {
            incomplete |= supply.incomplete;
            classes[class] = (supply, count);
        }
        Self {
            classes,
            incomplete,
            by_permanent,
        }
    }

    /// The pinned tap's output is already in the pool. Only its own tap is
    /// removed: unsupported non-tap abilities might still be usable, so that
    /// class stays incomplete even after excluding its last tap.
    pub(super) fn payable(
        &self,
        pool: &Mana,
        demand: &Demand<'_>,
        excluded: Option<PermanentId>,
    ) -> Option<bool> {
        if demand.total == 0 {
            return Some(demand.life_payable);
        }
        let exclude = excluded.and_then(|id| self.by_permanent.get(&id).copied());
        let incomplete = self.incomplete;
        if !demand.life_payable {
            return (!incomplete).then_some(false);
        }
        if let [pip] = demand.pips.as_slice() {
            let available_pool = pooled_units(pool)
                .filter(|&(color, restriction, _)| pip.accepts(color, restriction))
                .map(|(_, _, count)| u32::from(count))
                .sum::<u32>();
            let mut remaining = pip.count.saturating_sub(available_pool);
            for (class, (supply, count)) in self.classes.iter().enumerate() {
                if remaining == 0 {
                    break;
                }
                if supply.pays(pip) {
                    remaining =
                        remaining.saturating_sub(*count - u32::from(exclude == Some(class)));
                }
            }
            return (remaining == 0 || !incomplete).then_some(remaining == 0);
        }
        let mut flow = Flow::new(demand);
        for (index, (supply, count)) in self.classes.iter().enumerate() {
            let count = *count - u32::from(exclude == Some(index));
            flow.supply(demand, count, |pip| supply.pays(pip));
        }
        for (color, restriction, count) in pooled_units(pool) {
            flow.supply(demand, count.into(), |pip| pip.accepts(color, restriction));
        }
        let paid = flow.covers(demand);
        (paid || !incomplete).then_some(paid)
    }
}

struct Pip<'a> {
    purpose: &'a SpendingContext,
    colors: ManaTypeSet,
    help: Taps,
    count: u32,
}

impl Pip<'_> {
    fn accepts(&self, color: usize, restriction: Option<&ManaRestriction>) -> bool {
        self.colors.contains(color) && restriction.is_none_or(|r| r.allows(self.purpose))
    }
}

pub(super) struct Demand<'a> {
    pips: Vec<Pip<'a>>,
    total: u32,
    life_payable: bool,
}

impl<'a> Demand<'a> {
    pub(super) fn new(mut life: LifeBudget, obligations: &'a [Obligation]) -> Option<Self> {
        let mut pips = Vec::new();
        let mut total = 0_u32;
        let mut life_payable = true;
        for obligation in obligations {
            match obligation {
                Obligation::Pay { cost, taps } => {
                    if cost.monocolored_hybrid.is_some() {
                        return None;
                    }
                    let start = pips.len();
                    let mut push = |colors, help, count: u8| {
                        if count != 0 {
                            pips.push(Pip {
                                purpose: &cost.purpose,
                                colors,
                                help,
                                count: count.into(),
                            });
                        }
                    };
                    for color in Color::MANA_TYPES {
                        push(
                            ManaTypeSet::of(color),
                            if *taps == Taps::Convoke && color != Color::Colorless {
                                Taps::Convoke
                            } else {
                                Taps::None
                            },
                            cost.cost[color as usize],
                        );
                    }
                    push(
                        ManaTypeSet::ANY,
                        if *taps == Taps::Convoke {
                            Taps::None
                        } else {
                            *taps
                        },
                        cost.generic(),
                    );
                    for &pair in &cost.hybrid {
                        push(ManaTypeSet::hybrid(pair), Taps::None, 1);
                    }
                    let amount = pips[start..].iter().map(|pip| pip.count).sum::<u32>();
                    total += amount;
                    // A concrete pool stores u8 counts per color and mana class.
                    // Below that cap any matching can be executed without losing
                    // one of its assigned units to saturation.
                    if amount != u32::from(cost.mana_value) || total > u32::from(u8::MAX) {
                        return None;
                    }
                }
                Obligation::PayLife(amount) => match life.pay(*amount) {
                    Some(remaining) => life = remaining,
                    None => life_payable = false,
                },
                _ => return None,
            }
        }
        // Combine duplicate hybrid pips (including oppositely spelled pairs)
        // and the same demand across identical adjacent cost tiers.
        let mut unique: Vec<Pip<'a>> = Vec::new();
        for pip in pips {
            if let Some(prev) = unique.iter_mut().find(|prev| {
                prev.colors == pip.colors && prev.help == pip.help && prev.purpose == pip.purpose
            }) {
                prev.count += pip.count;
            } else {
                unique.push(pip);
            }
        }
        Some(Self {
            pips: unique,
            total,
            life_payable,
        })
    }

    /// No mana may be activated to make an otherwise unpaid life-only cost
    /// affordable. For mana demands on mixed boards, an omitted source may
    /// have a life rider, so consult the index before giving up.
    pub(super) fn without_taps(&self, pool: &Mana) -> Option<bool> {
        if self.total == 0 {
            return Some(self.life_payable);
        }
        if self.life_payable && self.pips.len() == 1 {
            let pip = &self.pips[0];
            let pooled = pooled_units(pool)
                .filter(|&(color, restriction, _)| pip.accepts(color, restriction))
                .map(|(_, _, count)| u32::from(count))
                .sum::<u32>();
            if pooled >= pip.count {
                return Some(true);
            }
        }
        None
    }
}

/// Capacitated bipartite max flow. The residual graph has a source, one node
/// per demand and supply class, and a sink. No nodes represent individual
/// permanents or individual units.
struct Flow {
    heads: Vec<usize>,
    edges: Vec<Edge>,
}

#[derive(Clone, Copy)]
struct Edge {
    to: usize,
    next: usize,
    spare: u32,
}

impl Flow {
    const END: usize = usize::MAX;
    const SOURCE: usize = 0;
    const SINK: usize = 1;

    fn new(demand: &Demand<'_>) -> Self {
        let mut flow = Self {
            heads: vec![Self::END; 2 + demand.pips.len()],
            edges: Vec::new(),
        };
        for (i, pip) in demand.pips.iter().enumerate() {
            flow.connect(i + 2, Self::SINK, pip.count);
        }
        flow
    }

    fn connect(&mut self, from: usize, to: usize, capacity: u32) {
        for (a, b, spare) in [(from, to, capacity), (to, from, 0)] {
            let edge = self.edges.len();
            self.edges.push(Edge {
                to: b,
                next: self.heads[a],
                spare,
            });
            self.heads[a] = edge;
        }
    }

    fn supply(&mut self, demand: &Demand<'_>, count: u32, accepts: impl Fn(&Pip<'_>) -> bool) {
        if count == 0 {
            return;
        }
        let node = self.heads.len();
        for (i, pip) in demand.pips.iter().enumerate() {
            if accepts(pip) {
                if self.heads.len() == node {
                    self.heads.push(Self::END);
                    self.connect(Self::SOURCE, node, count);
                }
                self.connect(node, i + 2, count.min(pip.count));
            }
        }
    }

    fn covers(mut self, demand: &Demand<'_>) -> bool {
        let mut remaining = demand.total;
        let mut level = vec![usize::MAX; self.heads.len()];
        let mut queue = Vec::with_capacity(self.heads.len());
        let mut next = self.heads.clone();
        while remaining > 0 {
            queue.clear();
            queue.push(Self::SOURCE);
            level.fill(usize::MAX);
            level[Self::SOURCE] = 0;
            let mut i = 0;
            while let Some(&node) = queue.get(i) {
                i += 1;
                let mut edge = self.heads[node];
                while edge != Self::END {
                    let step = self.edges[edge];
                    if step.spare > 0 && level[step.to] == usize::MAX {
                        level[step.to] = level[node] + 1;
                        queue.push(step.to);
                    }
                    edge = step.next;
                }
            }
            if level[Self::SINK] == usize::MAX {
                return false;
            }
            next.copy_from_slice(&self.heads);
            while remaining > 0 {
                let paid = self.augment(Self::SOURCE, remaining, &level, &mut next);
                if paid == 0 {
                    break;
                }
                remaining -= paid;
            }
        }
        true
    }

    fn augment(&mut self, node: usize, limit: u32, level: &[usize], next: &mut [usize]) -> u32 {
        if node == Self::SINK {
            return limit;
        }
        while next[node] != Self::END {
            let edge = next[node];
            let step = self.edges[edge];
            if step.spare > 0 && level[step.to] == level[node] + 1 {
                let paid = self.augment(step.to, limit.min(step.spare), level, next);
                if paid > 0 {
                    self.edges[edge].spare -= paid;
                    self.edges[edge ^ 1].spare += paid;
                    return paid;
                }
            }
            next[node] = step.next;
        }
        0
    }
}

#[cfg(test)]
mod tests;
