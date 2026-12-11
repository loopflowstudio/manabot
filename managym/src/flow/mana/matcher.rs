//! Match payments funded by independent taps.
//! A permanent can contribute its fixed bundle or one of its tap modes.
//! Concrete steps and receipts still use the engine.

use super::*;
use smallvec::SmallVec;

/// Pips in one demand; costs rarely name more than a few kinds of mana.
type Pips<'a> = SmallVec<[Pip<'a>; 8]>;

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

/// Match only floating mana to a single concrete cost. A colored pip can
/// take its own color first without reducing the best hybrid match. Generic
/// pips can use any eligible units that remain after matching the hybrids.
pub(super) fn unfunded(cost: &ManaCost, pool: &Mana) -> ManaCost {
    let mut available = [0_u32; 6];
    for (color, restriction, count) in pooled_units(pool) {
        if restriction.is_none_or(|r| r.allows(&cost.purpose)) {
            available[color] += u32::from(count);
        }
    }
    let mut remaining = cost.clone();
    for (owed, amount) in remaining.cost.iter_mut().zip(&mut available) {
        let paid = u32::from(*owed).min(*amount);
        *owed -= paid as u8;
        *amount -= paid;
    }
    for (owed, amount) in remaining.phyrexian.iter_mut().zip(&mut available) {
        let paid = u32::from(*owed).min(*amount);
        *owed -= paid as u8;
        *amount -= paid;
    }
    let mut surplus = available.iter().sum::<u32>();
    if surplus != 0 && !cost.hybrid.is_empty() {
        let mut flow = Flow::new(&cost.hybrid, |_| 1, 0);
        for (color, amount) in available.into_iter().enumerate() {
            flow.supply(amount, false, |pair| {
                ManaTypeSet::hybrid(*pair).contains(color)
            });
        }
        let total = cost.hybrid.len() as u32;
        surplus -= total - flow.unpaid(total);
        remaining.hybrid = flow.unfunded_pips().copied().collect();
    }
    let generic = surplus.min(u32::from(remaining.generic()));
    surplus -= generic;
    remaining.phyrexian_any = remaining
        .phyrexian_any
        .saturating_sub(surplus.min(255) as u8);
    remaining.set_generic(remaining.generic() - generic as u8);
    remaining
}

#[derive(Debug, Default, PartialEq, Eq, Hash)]
struct TapSupply {
    ordinary: ManaTypeSet,
    restricted: Vec<Unit>,
    convoke: ManaTypeSet,
    keyword: bool,
    waterbend: bool,
    /// An omitted tap can complete a payment the indexed subset cannot.
    incomplete: bool,
}

impl TapSupply {
    fn from_source<'a>(
        source: &ManaSource,
        abilities: impl Iterator<Item = &'a ManaActivation> + Clone,
        payment_pool: Option<&mut Cow<'_, Mana>>,
    ) -> Self {
        let mut supply = Self {
            convoke: source.convoke_colors,
            keyword: source.keyword,
            waterbend: source.waterbend,
            ..Self::default()
        };
        let abilities = abilities.filter(|ability| ability.tap_source);
        let proving_payment = payment_pool.is_some();
        if let Some(fixed) = &source.fixed {
            match (fixed.total(), payment_pool) {
                (1, _) => supply.include_colors(fixed),
                // Committing the bundle gives up every other use of this tap.
                (2.., Some(pool)) => {
                    pool.to_mut().add(fixed);
                    return Self {
                        incomplete: source.waterbend
                            || source.keyword
                            || !source.convoke_colors.is_empty()
                            || abilities.clone().next().is_some(),
                        ..Self::default()
                    };
                }
                _ => supply.incomplete = true,
            }
        }
        let mut filters = false;
        for ability in abilities.clone() {
            if !fixed_fee_tap(ability) {
                supply.incomplete = true;
                continue;
            }
            let single_unit = ability.outputs.iter().all(|out| out.total() == 1);
            supply.incomplete |= !single_unit;
            if ability.cost.mana_value > 0 {
                filters = true;
            } else if single_unit || proving_payment {
                // One unit of any free mode suffices for a proof. An ordered
                // witness can only use modes it can execute as single units.
                for output in ability.outputs.iter() {
                    supply.include_colors(output);
                }
            }
        }
        supply.restricted.sort_unstable();
        supply.restricted.dedup();
        if filters && !supply.incomplete {
            // Taking the free alternative leaves the fee unspent and offers
            // the same unit from the same tap, without a later output stage.
            supply.incomplete = abilities.filter(|a| a.cost.mana_value > 0).any(|a| {
                a.outputs.iter().any(|output| {
                    let unit = Unit::from_output(output).unwrap();
                    !supply.ordinary.contains(unit.color)
                        && supply.restricted.binary_search(&unit).is_err()
                })
            });
        }
        supply
    }

    fn include_colors(&mut self, output: &Mana) {
        for (color, restriction, _) in pooled_units(output) {
            match restriction {
                None => self.ordinary.insert(ManaTypeSet::bit(color)),
                Some(_) => self.restricted.push(Unit {
                    color,
                    restriction: restriction.cloned(),
                }),
            }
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

fn pays_with(output: &Mana, pip: &Pip<'_>) -> bool {
    pooled_units(output).any(|(color, restriction, _)| pip.accepts(color, restriction))
}

/// An independent tap whose only other cost is a fixed mana fee (possibly zero).
/// Its output has no other resource effects. Only use this on independent projections.
fn fixed_fee_tap(ability: &ManaActivation) -> bool {
    ability.tap_source
        && ability.chosen.is_none()
        && !ability.limited
        && ability.source_departure.is_none()
        && ability.life_cost == 0
        && ability.life_delta == 0
        && ability.graveyard_exile == 0
        && ability.counter_cost.is_none()
        && !ability.facts.counters
        && !ability.facts.life
        && !ability.facts.sacrifices
        && !ability.facts.funded_tap_cost
        && !ability.facts.exhaust_closes_reuse
        && !ability.facts.unverified_suffix
        && ability.cost.monocolored_hybrid.is_none()
        && !ability.outputs.is_empty()
}

fn fixed_fee_unit_tap(ability: &ManaActivation) -> bool {
    fixed_fee_tap(ability) && ability.outputs.iter().all(|output| output.total() == 1)
}

/// A non-tapping ability whose mana is bounded by a shared set of chosen taps.
fn counted_unit_cost(ability: &ManaActivation) -> Option<&ChosenObjects> {
    let cost = ability.chosen.as_ref()?;
    (cost.how == How::Tapped
        && cost.remaining > 0
        && ability.cost.mana_value == 0
        && ability.source_departure.is_none()
        && ability.life_cost == 0
        && ability.life_delta == 0
        && ability.graveyard_exile == 0
        && !ability.facts.life
        && !ability.facts.unverified_suffix
        && ability.outputs.iter().all(|out| out.total() == 1))
    .then_some(cost)
}

#[derive(Debug)]
struct CountedMana {
    capacity: u32,
    units: Vec<Unit>,
}

impl CountedMana {
    fn pays(&self, pip: &Pip<'_>) -> bool {
        self.units
            .iter()
            .any(|unit| pip.accepts(unit.color, unit.restriction.as_ref()))
    }
}

/// Immutable totals and identity-to-class lookup for one source projection.
#[derive(Debug)]
pub(super) struct SupplyIndex {
    classes: Vec<(TapSupply, u32)>,
    incomplete_non_taps: bool,
    counted_mana: CountedMana,
    /// Untapped sources and their class, sorted by permanent.
    untapped: Vec<(PermanentId, usize)>,
}

/// Classes found linearly on small boards; hashed once a board has many.
enum Groups {
    Few(Vec<(TapSupply, u32)>),
    Many(FastHashMap<TapSupply, (usize, u32)>),
}

impl Groups {
    const FEW: usize = 16;

    fn add(&mut self, supply: TapSupply) -> usize {
        match self {
            Self::Few(classes) => {
                if let Some(class) = classes.iter().position(|(known, _)| *known == supply) {
                    classes[class].1 += 1;
                    return class;
                }
                if classes.len() < Self::FEW {
                    classes.push((supply, 1));
                    return classes.len() - 1;
                }
                let mut many: FastHashMap<_, _> = std::mem::take(classes)
                    .into_iter()
                    .enumerate()
                    .map(|(class, (known, count))| (known, (class, count)))
                    .collect();
                let class = many.len();
                many.insert(supply, (class, 1));
                *self = Self::Many(many);
                class
            }
            Self::Many(groups) => {
                let next = groups.len();
                let (class, count) = groups.entry(supply).or_insert((next, 0));
                *count += 1;
                *class
            }
        }
    }

    fn into_classes(self) -> Vec<(TapSupply, u32)> {
        match self {
            Self::Few(classes) => classes,
            Self::Many(groups) => {
                let mut classes: Vec<_> = (0..groups.len())
                    .map(|_| (TapSupply::default(), 0))
                    .collect();
                for (supply, (class, count)) in groups {
                    classes[class] = (supply, count);
                }
                classes
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CountedTaps<'a> {
    pub(super) candidates: &'a [PermanentId],
    pub(super) count: usize,
    pub(super) selected: Option<PermanentId>,
}

impl SupplyIndex {
    pub(super) fn all(sources: &[ManaSource]) -> Self {
        Self::projected(
            sources
                .iter()
                .map(|source| (source, true, source.abilities.iter())),
        )
    }

    pub(super) fn projected<'a, A>(sources: impl Iterator<Item = (&'a ManaSource, bool, A)>) -> Self
    where
        A: Iterator<Item = &'a ManaActivation> + Clone,
    {
        Self::build(sources, None)
    }

    /// This projection has no reserved or counted tap candidates. Fold fixed
    /// bundles into its pool only after the mutating taps have been excluded.
    pub(super) fn projected_payable<'a, A>(
        sources: impl Iterator<Item = (&'a ManaSource, bool, A)>,
        pool: &Mana,
        demand: &Demand<'_>,
    ) -> Option<bool>
    where
        A: Iterator<Item = &'a ManaActivation> + Clone,
    {
        let mut pool = Cow::Borrowed(pool);
        let index = Self::build(sources, Some(&mut pool));
        index.payable(&pool, demand, [None; 3], None)
    }

    fn build<'a, A>(
        sources: impl Iterator<Item = (&'a ManaSource, bool, A)>,
        mut payment_pool: Option<&mut Cow<'_, Mana>>,
    ) -> Self
    where
        A: Iterator<Item = &'a ManaActivation> + Clone,
    {
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::supply_index();
        let mut groups = Groups::Few(Vec::new());
        let mut untapped = Vec::new();
        let mut incomplete_non_taps = false;
        let mut candidates = FastHashSet::default();
        let mut cheapest = usize::MAX;
        let mut units = Vec::new();
        for (source, keep_tap, abilities) in sources {
            for ability in abilities.clone().filter(|ability| !ability.tap_source) {
                if let Some(cost) = counted_unit_cost(ability) {
                    candidates.extend(cost.candidates.iter().copied());
                    cheapest = cheapest.min(cost.remaining);
                    units.extend(ability.outputs.iter().filter_map(Unit::from_output));
                } else {
                    incomplete_non_taps = true;
                }
            }
            if !keep_tap || !source.untapped {
                continue;
            }
            let supply = TapSupply::from_source(source, abilities, payment_pool.as_deref_mut());
            untapped.push((source.permanent, groups.add(supply)));
        }
        let classes = groups.into_classes();
        // A permanent listed twice keeps its last class.
        untapped.sort_by_key(|&(id, _)| id);
        untapped.dedup_by(|later, earlier| {
            let same = later.0 == earlier.0;
            if same {
                *earlier = *later;
            }
            same
        });
        // Every counted activation consumes at least the cheapest number of
        // distinct taps. Allow any output from any of those activations and
        // ignore competition with ordinary taps: this can only add supply.
        let capacity = candidates
            .iter()
            .filter(|&&id| untapped.binary_search_by_key(&id, |&(id, _)| id).is_ok())
            .count()
            / cheapest;
        units.sort_unstable();
        units.dedup();
        Self {
            classes,
            incomplete_non_taps,
            counted_mana: CountedMana {
                capacity: u32::try_from(capacity).unwrap_or(u32::MAX),
                units,
            },
            untapped,
        }
    }

    fn class_of(&self, id: PermanentId) -> Option<usize> {
        self.untapped
            .binary_search_by_key(&id, |&(id, _)| id)
            .ok()
            .map(|at| self.untapped[at].1)
    }

    /// Reserved taps add no supply, indexed or otherwise. Abilities that
    /// do not consume their own tap might still be usable.
    pub(super) fn payable(
        &self,
        pool: &Mana,
        demand: &Demand<'_>,
        excluded: [Option<PermanentId>; 3],
        counted: Option<CountedTaps<'_>>,
    ) -> Option<bool> {
        let excluded =
            std::array::from_fn(|i| excluded[i].filter(|id| !excluded[..i].contains(&Some(*id))));
        let mut eligible = Vec::new();
        let mut remaining_taps = 0;
        let mut pinned = None;
        if let Some(counted) = counted {
            let mut remaining = counted.count;
            if let Some(id) = counted.selected {
                if remaining == 0
                    || excluded.contains(&Some(id))
                    || !counted.candidates.contains(&id)
                {
                    return Some(false);
                }
                let Some(class) = self.class_of(id) else {
                    return Some(false);
                };
                remaining -= 1;
                pinned = Some(class);
            }
            if remaining > 0 {
                eligible = self.eligible_counts(counted.candidates, excluded);
                let available = eligible.iter().map(|&count| count as usize).sum::<usize>();
                if available < counted.count {
                    return Some(false);
                }
                remaining_taps = u32::try_from(remaining).ok()?;
            }
        }
        let [first, second, third] = excluded.map(|id| id.and_then(|id| self.class_of(id)));
        self.covers(
            pool,
            demand,
            [first, second, third, pinned],
            &eligible,
            remaining_taps,
        )
    }

    /// `payable` for a demand with no mana and no life: only the counted
    /// taps matter. Walks `candidates` lazily and stops once enough are
    /// eligible and any selected tap has been seen.
    pub(super) fn counted_taps_suffice(
        &self,
        candidates: impl Iterator<Item = PermanentId>,
        count: usize,
        selected: Option<PermanentId>,
        excluded: [Option<PermanentId>; 3],
    ) -> bool {
        if selected.is_some_and(|id| count == 0 || excluded.contains(&Some(id))) {
            return false;
        }
        // A lone selected tap is checked without counting the others.
        let needed = if selected.is_some() && count == 1 {
            0
        } else {
            count
        };
        let mut eligible = 0;
        let mut found = selected.is_none();
        for id in candidates {
            let usable = !excluded.contains(&Some(id)) && self.class_of(id).is_some();
            if Some(id) == selected {
                if !usable {
                    return false;
                }
                found = true;
            }
            eligible += usize::from(usable);
            if found && eligible >= needed {
                return true;
            }
        }
        found && eligible >= needed
    }

    /// Realize a single mana-only cost. No spending choices are needed in
    /// the witness: once the pool covers the cost, the engine chooses units.
    /// An uncovered cost is definitive only when no supply was omitted.
    pub(super) fn plan(
        &self,
        sources: &[ManaSource],
        pool: &Mana,
        demand: &Demand<'_>,
    ) -> Option<Option<Vec<PaymentStep>>> {
        let incomplete = || self.counted_mana.capacity != 0 || self.incomplete(|_, count| count);
        if !demand.life_payable {
            return (!incomplete()).then_some(None);
        }
        let mut flow = Flow::new(&demand.pips, |pip| pip.count, 0);
        for (color, restriction, count) in pooled_units(pool) {
            flow.supply(count.into(), false, |pip| pip.accepts(color, restriction));
        }
        // Make a maximum assignment from the pool first. The next pass can
        // reroute it through other pips, but never displaces a pooled unit.
        let remaining = flow.unpaid(demand.total);
        if remaining == 0 {
            return Some(Some(vec![PaymentStep::Spend]));
        }
        let mut nodes = vec![None; self.classes.len()];
        for (index, (supply, count)) in self.classes.iter().enumerate().rev() {
            nodes[index] = flow.supply(*count, false, |pip| supply.pays(pip));
        }
        if flow.unpaid(remaining) != 0 {
            return (!incomplete()).then_some(None);
        }
        let mut assignments: Vec<Vec<_>> = nodes
            .into_iter()
            .map(|node| {
                node.into_iter()
                    .flat_map(|node| flow.assigned(node))
                    .collect()
            })
            .collect();
        let mut unpaid = remaining;
        let mut path = Vec::with_capacity(unpaid as usize + 1);
        for source in sources {
            let Some(class) = self.class_of(source.permanent) else {
                continue;
            };
            let assigned = &mut assignments[class];
            let Some((pip, count)) = assigned.last_mut() else {
                continue;
            };
            let pip = &demand.pips[*pip];
            if source
                .fixed
                .as_ref()
                .is_some_and(|out| out.total() == 1 && pays_with(out, pip))
            {
                path.push(PaymentStep::Fixed(source.permanent));
            } else {
                let (kind, mode) = source
                    .abilities
                    .iter()
                    .filter(|ability| fixed_fee_unit_tap(ability) && ability.cost.mana_value == 0)
                    .find_map(|ability| {
                        ability
                            .outputs
                            .iter()
                            .position(|out| pays_with(out, pip))
                            .map(|mode| (ability.kind, mode))
                    })
                    .expect("a matched tap can produce its assigned unit");
                path.extend([
                    kind.step(source.permanent),
                    PaymentStep::Spend,
                    PaymentStep::Output(mode),
                ]);
            }
            *count -= 1;
            if *count == 0 {
                assigned.pop();
            }
            unpaid -= 1;
            if unpaid == 0 {
                break;
            }
        }
        debug_assert_eq!(unpaid, 0);
        path.push(PaymentStep::Spend);
        Some(Some(path))
    }

    fn incomplete(&self, available: impl Fn(usize, u32) -> u32) -> bool {
        self.incomplete_non_taps
            || self
                .classes
                .iter()
                .enumerate()
                .any(|(class, (supply, count))| supply.incomplete && available(class, *count) != 0)
    }

    fn eligible_counts(
        &self,
        candidates: &[PermanentId],
        excluded: [Option<PermanentId>; 3],
    ) -> Vec<u32> {
        let mut eligible = vec![0; self.classes.len()];
        for &id in candidates {
            if !excluded.contains(&Some(id)) {
                if let Some(class) = self.class_of(id) {
                    eligible[class] += 1;
                }
            }
        }
        eligible
    }

    /// An eligible member of a class can stand in for any other member of
    /// that class in the matcher. Unknown results still need exact search
    /// for the actual member, not its class representative.
    pub(super) fn counted_choices(
        &self,
        pool: &Mana,
        demand: &Demand<'_>,
        candidates: &[PermanentId],
        count: usize,
    ) -> Vec<Option<bool>> {
        let eligible = self.eligible_counts(candidates, [None; 3]);
        let available = eligible.iter().map(|&count| count as usize).sum::<usize>();
        if count == 0 || available < count {
            return vec![Some(false); candidates.len()];
        }
        let Ok(remaining) = u32::try_from(count - 1) else {
            return vec![None; candidates.len()];
        };
        let mut by_class = vec![None; self.classes.len()];
        candidates
            .iter()
            .map(|id| {
                let Some(class) = self.class_of(*id) else {
                    return Some(false);
                };
                *by_class[class].get_or_insert_with(|| {
                    self.covers(
                        pool,
                        demand,
                        [None, None, None, Some(class)],
                        &eligible,
                        remaining,
                    )
                })
            })
            .collect()
    }

    fn covers(
        &self,
        pool: &Mana,
        demand: &Demand<'_>,
        excluded: [Option<usize>; 4],
        eligible: &[u32],
        remaining_taps: u32,
    ) -> Option<bool> {
        let Some(outputs) = demand.outputs else {
            return self.covers_mode(pool, demand, excluded, eligible, remaining_taps, None);
        };
        let mut exact = true;
        for output in outputs {
            match self.covers_mode(
                pool,
                demand,
                excluded,
                eligible,
                remaining_taps,
                Some(output),
            ) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => exact = false,
            }
        }
        exact.then_some(false)
    }

    fn covers_mode(
        &self,
        pool: &Mana,
        demand: &Demand<'_>,
        excluded: [Option<usize>; 4],
        eligible: &[u32],
        remaining_taps: u32,
        late_output: Option<&Mana>,
    ) -> Option<bool> {
        if demand.total == 0 {
            return Some(demand.life_payable);
        }
        let available =
            |class, count| count - excluded.iter().filter(|id| **id == Some(class)).count() as u32;
        let incomplete = || self.incomplete(available);
        let funds = |pip: &Pip<'_>| {
            pooled_units(pool).chain(
                late_output
                    .filter(|_| !pip.fee)
                    .into_iter()
                    .flat_map(pooled_units),
            )
        };
        if !demand.life_payable {
            return (!incomplete()).then_some(false);
        }
        if let [pip] = demand.pips.as_slice() {
            if remaining_taps == 0 {
                let available_pool = funds(pip)
                    .filter(|&(color, restriction, _)| pip.accepts(color, restriction))
                    .map(|(_, _, count)| u32::from(count))
                    .sum::<u32>();
                let life = if pip.life { demand.life_capacity } else { 0 };
                let mut remaining = pip.count.saturating_sub(available_pool + life);
                for (class, (supply, count)) in self.classes.iter().enumerate() {
                    if remaining == 0 {
                        break;
                    }
                    if supply.pays(pip) {
                        remaining = remaining.saturating_sub(available(class, *count));
                    }
                }
                if remaining == 0 {
                    return Some(true);
                }
                let counted = &self.counted_mana;
                return (!incomplete() && (remaining > counted.capacity || !counted.pays(pip)))
                    .then_some(false);
            }
        }
        let mut flow = Flow::new(&demand.pips, |pip| pip.count, remaining_taps);
        flow.supply(demand.life_capacity, false, |pip| pip.life);
        for (index, (supply, count)) in self.classes.iter().enumerate() {
            let count = available(index, *count);
            let eligible = if remaining_taps == 0 {
                0
            } else {
                eligible[index] - u32::from(excluded[3] == Some(index))
            };
            // Within one supply class, only the eligible members have an
            // edge to the counted cost. Both groups keep their mana edges.
            flow.supply(eligible, true, |pip| supply.pays(pip));
            flow.supply(count - eligible, false, |pip| supply.pays(pip));
        }
        for (color, restriction, count) in pooled_units(pool) {
            flow.supply(count.into(), false, |pip| pip.accepts(color, restriction));
        }
        for (color, restriction, count) in late_output.into_iter().flat_map(pooled_units) {
            flow.supply(count.into(), false, |pip| {
                !pip.fee && pip.accepts(color, restriction)
            });
        }
        let unpaid = flow.unpaid(demand.total.checked_add(remaining_taps)?);
        if unpaid == 0 {
            return Some(true);
        }
        if incomplete() {
            return None;
        }
        // This extra supply is for rejection only. A match could be using
        // creatures twice, or assigning a color the actual taps cannot make.
        let counted = &self.counted_mana;
        if flow
            .supply(counted.capacity, false, |pip| counted.pays(pip))
            .is_some()
            && flow.unpaid(unpaid) == 0
        {
            return None;
        }
        Some(false)
    }
}

struct Pip<'a> {
    purpose: &'a SpendingContext,
    colors: ManaTypeSet,
    help: Taps,
    fee: bool,
    life: bool,
    count: u32,
}

impl Pip<'_> {
    fn accepts(&self, color: usize, restriction: Option<&ManaRestriction>) -> bool {
        self.colors.contains(color) && restriction.is_none_or(|r| r.allows(self.purpose))
    }
}

pub(super) struct Demand<'a> {
    outputs: Option<&'a [Mana]>,
    pips: Pips<'a>,
    total: u32,
    life_payable: bool,
    life_capacity: u32,
    life_eligible: u32,
}

impl<'a> Demand<'a> {
    pub(super) fn new(
        mut life: CostBudget,
        obligations: &'a [Obligation],
        policy: SourcePolicy,
        life_colors: u8,
    ) -> Option<Self> {
        // AutomaticPrefix restricts only the prefix before the first Spend.
        // A fixed-only projection would miss later activations on saved callers.
        if policy == SourcePolicy::AutomaticPrefix
            && !matches!(obligations, [Obligation::Pay { taps: Taps::None, .. }, rest @ ..]
                if rest.iter().all(|owed| matches!(owed, Obligation::PayLife(_))))
        {
            return None;
        }
        let life_allowed = policy == SourcePolicy::All;
        let mut outputs: Option<&[Mana]> = None;
        let has_output = obligations
            .iter()
            .any(|owed| matches!(owed, Obligation::Output { .. }));
        let mut pips = Pips::new();
        let mut total = 0_u32;
        let mut life_payable = true;
        let mut life_eligible = 0;
        let mut include = |cost: &'a ManaCost, taps, fee| {
            if cost.monocolored_hybrid.is_some() {
                return None;
            }
            let before = total;
            let phyrexian = cost.has_phyrexian();
            // Fixed colors and generic mana are already distinct in a single
            // cost. Only alternate symbols or later costs can repeat a pip.
            let may_repeat = !pips.is_empty() || phyrexian || !cost.hybrid.is_empty();
            let mut push = |colors, help, count: u8, life: bool| {
                if count == 0 {
                    return;
                }
                let count = u32::from(count);
                total += count;
                if life {
                    life_eligible += count;
                }
                if may_repeat {
                    if let Some(prev) = pips.iter_mut().find(|prev| {
                        prev.colors == colors
                            && prev.help == help
                            && prev.purpose == &cost.purpose
                            && prev.fee == fee
                            && prev.life == life
                    }) {
                        prev.count += count;
                        return;
                    }
                }
                pips.push(Pip {
                    purpose: &cost.purpose,
                    colors,
                    help,
                    fee,
                    life,
                    count,
                });
            };
            for color in Color::MANA_TYPES {
                let help = if taps == Taps::Convoke && color != Color::Colorless {
                    Taps::Convoke
                } else {
                    Taps::None
                };
                push(
                    ManaTypeSet::of(color),
                    help,
                    cost.cost[color as usize],
                    life_allowed && color != Color::Colorless && life_colors & color.bit() != 0,
                );
                if phyrexian && color != Color::Colorless {
                    push(
                        ManaTypeSet::of(color),
                        help,
                        cost.phyrexian[color as usize],
                        life_allowed,
                    );
                }
            }
            push(
                ManaTypeSet::ANY,
                if taps == Taps::Convoke {
                    Taps::None
                } else {
                    taps
                },
                cost.generic(),
                false,
            );
            push(
                ManaTypeSet::ANY,
                Taps::None,
                cost.phyrexian_any,
                life_allowed,
            );
            for &pair in &cost.hybrid {
                push(
                    ManaTypeSet::hybrid(pair),
                    Taps::None,
                    1,
                    life_allowed && life_colors & (pair[0].bit() | pair[1].bit()) != 0,
                );
            }
            let amount = total - before;
            // A concrete pool stores u8 counts per color and mana class.
            // Below that cap any matching can be executed without losing
            // one of its assigned units to saturation.
            if amount != u32::from(cost.mana_value) || total > u32::from(u8::MAX) {
                return None;
            }
            Some(())
        };
        for obligation in obligations {
            match obligation {
                Obligation::Pay { cost, taps } => include(
                    cost,
                    if policy == SourcePolicy::FixedOnly {
                        Taps::None
                    } else {
                        *taps
                    },
                    has_output && outputs.is_none(),
                )?,
                Obligation::PayLife(cost) => {
                    life_payable &= cost.permits(life_colors);
                    match life.pay(cost.amount) {
                        Some(remaining) => life = remaining,
                        None => life_payable = false,
                    }
                }
                Obligation::Output {
                    choices,
                    life_cost,
                    life_delta,
                } if outputs.is_none() && !choices.is_empty() => {
                    outputs = Some(choices);
                    life_payable &= life_cost.permits(life_colors);
                    match life.activate(life_cost.amount, *life_delta) {
                        Some(remaining) => life = remaining,
                        None => life_payable = false,
                    }
                }
                Obligation::Choose(ChosenObjects { remaining: 0, .. }) => {}
                _ => return None,
            }
        }
        // Fees and callers can sit on opposite sides of life gained or paid
        // by production. A single life node cannot enforce that order.
        if has_output && life_eligible != 0 {
            return None;
        }
        let life_capacity = life_eligible.min(life.most_payable() / LifePayment::LIFE);
        Some(Self {
            outputs,
            pips,
            total,
            life_payable,
            life_capacity,
            life_eligible,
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
            let life = if pip.life { self.life_capacity } else { 0 };
            if pooled + life >= pip.count {
                return Some(true);
            }
        }
        None
    }

    /// A saved production can still fund its caller. Leave it and classed
    /// pools to the matcher so the shortfall check takes constant time.
    pub(super) fn exceeds_taps(&self, pool: &Mana, ceiling: u64) -> bool {
        // A source omitted by the matcher could increase the life budget.
        let owed = u64::from(self.total - self.life_eligible);
        self.outputs.is_none()
            && ceiling < owed
            && pool.classes.is_none()
            && ceiling + u64::from(pool.total()) < owed
    }
}

/// Capacitated bipartite max flow. The residual graph has a source, one node
/// per demand and supply class, and a sink. No nodes represent individual
/// permanents or individual units.
struct Flow<'a, P> {
    pips: &'a [P],
    heads: SmallVec<[usize; 16]>,
    edges: SmallVec<[Edge; 64]>,
    counted: Option<usize>,
}

#[derive(Clone, Copy)]
struct Edge {
    to: usize,
    next: usize,
    spare: u32,
}

impl<'a, P> Flow<'a, P> {
    const END: usize = usize::MAX;
    const SOURCE: usize = 0;
    const SINK: usize = 1;

    fn new(pips: &'a [P], amount: impl Fn(&P) -> u32, counted: u32) -> Self {
        let counted_node = (counted != 0).then_some(2 + pips.len());
        let mut flow = Self {
            pips,
            heads: smallvec::smallvec![Self::END; 2 + pips.len() + usize::from(counted_node.is_some())],
            edges: SmallVec::new(),
            counted: counted_node,
        };
        for (i, pip) in pips.iter().enumerate() {
            flow.connect(i + 2, Self::SINK, amount(pip));
        }
        if let Some(node) = counted_node {
            flow.connect(node, Self::SINK, counted);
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

    fn supply(&mut self, count: u32, counted: bool, accepts: impl Fn(&P) -> bool) -> Option<usize> {
        if count == 0 {
            return None;
        }
        let node = self.heads.len();
        if let Some(cost) = self.counted.filter(|_| counted) {
            self.heads.push(Self::END);
            self.connect(Self::SOURCE, node, count);
            self.connect(node, cost, count);
        }
        for (i, pip) in self.pips.iter().enumerate() {
            if accepts(pip) {
                if self.heads.len() == node {
                    self.heads.push(Self::END);
                    self.connect(Self::SOURCE, node, count);
                }
                self.connect(node, i + 2, count);
            }
        }
        (self.heads.len() > node).then_some(node)
    }

    fn unfunded_pips(&self) -> impl Iterator<Item = &P> {
        // The first edge pair for each pip connects it to the sink.
        self.pips
            .iter()
            .zip(self.edges.chunks_exact(2))
            .filter_map(|(pip, edges)| (edges[0].spare != 0).then_some(pip))
    }

    fn assigned(&self, node: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        std::iter::successors(Some(self.heads[node]), |&edge| {
            let next = self.edges[edge].next;
            (next != Self::END).then_some(next)
        })
        .filter_map(|edge| {
            let to = self.edges[edge].to;
            let count = self.edges[edge ^ 1].spare;
            (to >= 2 && count > 0).then(|| (to - 2, count))
        })
    }

    fn unpaid(&mut self, mut remaining: u32) -> u32 {
        if self.heads[Self::SOURCE] == Self::END {
            return remaining;
        }
        let mut level: SmallVec<[usize; 16]> = smallvec::smallvec![usize::MAX; self.heads.len()];
        let mut queue: SmallVec<[usize; 16]> = SmallVec::with_capacity(self.heads.len());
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
                break;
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
        remaining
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
