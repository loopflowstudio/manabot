//! Which fixed sources the automatic payer taps. `PaymentModel::choose_taps`
//! starts from
//! the first witness (`plan`, `FixedOnly`), drops every tap the cost does not
//! need (`is_surplus`) and then, among the payments with no surplus tap,
//! prefers in order:
//! 1. the most follow-up costs kept affordable (`Game::payment_followups`),
//! 2. the most distinct hand costs among them,
//! 3. the most instant-timing hand costs,
//! 4. the least reluctant sources (`Reluctance`): the fewest taps of the
//!    most reluctant kind, then of the next kind down, so a basic land pays
//!    before a land with another ability, a mana rock or a creature,
//! 5. the fewest taps whose output has a color, keeping colored sources,
//! 6. deterministic color/output class (smaller total output, restricted/classed
//!    mana before ordinary, WUBRGC order `W < U < B < R < G < C`), then source
//!    order (`PermanentId`), so permuting interchangeable basics never changes
//!    which color an automatic payment taps.
//!
//! The kind of a source is a tiebreak, never an avoidance: a reluctant
//! source is tapped whenever that keeps a follow-up another payment loses.
//! Mana already in the pool is part of every candidate, so it is spent
//! before any source is tapped for the same mana.
//!
//! Legality stays with `PaymentModel`: a candidate is a set of untapped fixed
//! sources whose outputs, with the pool, satisfy `Mana::can_pay`, the
//! witness's own acceptance test. The preference is arithmetic only. A
//! follow-up is affordable when the pool the payment leaves plus the fixed
//! outputs still untapped pay it, which is the direct answer
//! (`PaymentModel::direct`) to a `FixedOnly` question; debug builds assert
//! the two agree. Mana abilities that must be activated are not counted
//! towards a follow-up. Targets and nonmana costs are not fully checked.
//! Options may be affordable under different spending remainders; the score does not promise
//! they all survive the eventual unit choice or are playable.
//!
//! Work per payment is bounded, never a subset enumeration over sources:
//! - Saved obligations (a non-empty tail): prune only. At most one
//!   `is_surplus` search per tap of the witness, none when the pool holds no
//!   more than the cost. No follow-up or source kind is read.
//! - Otherwise no search runs at all. Pruning is at most one check per tap.
//!   Kinds and follow-ups are read only when an untapped source could
//!   replace a tap. The kind-preferred payment (`Chooser::preferred`) is one
//!   pass that drops surplus sources from the most reluctant down: at most
//!   one check per untapped fixed source, and none when no untapped source
//!   is less reluctant than a tap of the pruned witness. It is the least
//!   reluctant payment when every source adds one mana; with larger outputs
//!   it is a payment with no surplus tap, used only when it is less
//!   reluctant than the pruned witness. The bound and the scores of those
//!   two payments cost at most
//!   `FOLLOWUPS + 2 * (SPEND_STATES + LEFTOVERS * FOLLOWUPS)` checks. The
//!   search over classes of sources with equal output and reluctance then
//!   spends at most `CHECKS` further checks and keeps the best payment seen
//!   when they run out (`TapChoice::exhausted`). A check is one
//!   `Mana::can_pay`, `is_surplus` without a tail, or pooled-unit spending
//!   state.

use crate::state::card::ActivatedAbilityDefinition;
use std::collections::HashSet;

use super::{
    Color, Mana, ManaCost, Obligation, PaymentModel, PaymentQuery, PaymentStep, SourcePolicy,
    SourceReservation,
};

/// The most follow-up costs one payment is judged against.
pub(crate) const FOLLOWUPS: usize = 64;

/// What a payment's source choice is judged against
/// (`Game::payment_followups`): distinct hand costs with partial cast checks,
/// then battlefield ability costs with source reservations, at most
/// `FOLLOWUPS` together. Bit `i` of `hand` marks cost `i` as a hand cost and
/// of `instant` as one castable at instant timing. `tapping[i]` is the index
/// in the model's sources of the permanent an ability taps as its own cost:
/// that source cannot pay for it, and a payment tapping it loses the ability.
#[derive(Clone, Debug, Default)]
pub(crate) struct PaymentProbe {
    pub followups: Vec<ManaCost>,
    pub hand: u64,
    pub instant: u64,
    pub tapping: Vec<Option<usize>>,
}

impl PaymentProbe {
    /// The source follow-up `index` taps for itself, if any.
    pub(super) fn tapped_by(&self, index: usize) -> Option<usize> {
        self.tapping.get(index).copied().flatten()
    }
}

/// How reluctantly a mana source is tapped, the least reluctant first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reluctance {
    /// A noncreature basic land with at most one way to tap for mana
    /// and no other battlefield options.
    #[default]
    BasicLand,
    /// A noncreature nonbasic land with at most one way to tap for mana
    /// and no other battlefield options.
    Land,
    /// A noncreature land with multiple mana taps or another kind of battlefield activation.
    UtilityLand,
    /// A permanent that is neither a land nor a creature.
    Permanent,
    /// A creature, a land that is currently one included.
    Creature,
}

impl Reluctance {
    const TIERS: usize = 5;

    /// Rank a noncreature land by its battlefield options. Its fixed
    /// output, if present, counts as one way to tap for mana.
    pub(crate) fn for_land<'a>(
        is_basic: bool,
        has_fixed_output: bool,
        battlefield_activations: impl IntoIterator<Item = &'a ActivatedAbilityDefinition>,
    ) -> Self {
        let mut has_mana_tap = has_fixed_output;
        for ability in battlefield_activations {
            if has_mana_tap || ability.plain_mana_tap().is_none() {
                return Self::UtilityLand;
            }
            has_mana_tap = true;
        }
        if is_basic {
            Self::BasicLand
        } else {
            Self::Land
        }
    }
}

/// A source's place in the kind preference: its reluctance, then whether its
/// output has a color.
type Kind = (Reluctance, bool);

/// The sources a payment taps, compared so that the smaller is preferred:
/// taps at each reluctance from the most reluctant down, then taps whose
/// output has a color.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Kinds {
    tiers: [u16; Reluctance::TIERS],
    colored: u16,
}

impl Kinds {
    fn tap(&mut self, kind: Kind, count: usize) {
        self.tiers[Reluctance::TIERS - 1 - kind.0 as usize] += count as u16;
        self.colored += u16::from(kind.1) * count as u16;
    }
}

fn colored(output: &Mana) -> bool {
    std::iter::once(&output.mana)
        .chain(output.classes().iter().map(|(_, amounts)| amounts))
        .any(|amounts| amounts[..Color::Colorless as usize].iter().any(|n| *n > 0))
}

/// Deterministic total order on fixed mana outputs among sources of equal
/// reluctance and coloredness: shared `OutputTiebreak` order (smaller total
/// output first, restricted/classed outputs before ordinary ones, then combined
/// WUBRGC totals `W < U < B < R < G < C`), breaking remaining ties by ordinary
/// vs classed breakdown and `ManaClass` details.
pub(super) fn cmp_mana_output(a: &Mana, b: &Mana) -> std::cmp::Ordering {
    OutputTiebreak::of(a)
        .cmp(&OutputTiebreak::of(b))
        .then_with(|| b.classes().len().cmp(&a.classes().len()))
        .then_with(|| b.mana.cmp(&a.mana))
        .then_with(|| {
            for ((ac, aa), (bc, ba)) in a.classes().iter().zip(b.classes()) {
                let ord = ac.cmp(bc).then_with(|| ba.cmp(aa));
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            std::cmp::Ordering::Equal
        })
}

/// Deterministic output-class tiebreak for a set of tapped fixed sources,
/// smaller preferred: smaller total mana, more restricted/classed taps first,
/// then higher WUBRGC totals (`W < U < B < R < G < C`), matching `ClassSearch`
/// visitation order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct OutputTiebreak {
    total: u16,
    classed: std::cmp::Reverse<u16>,
    colors: std::cmp::Reverse<[u16; 6]>,
}

impl OutputTiebreak {
    fn of(output: &Mana) -> Self {
        let mut tiebreak = Self::default();
        tiebreak.tap(output, 1);
        tiebreak
    }

    fn tap(&mut self, output: &Mana, count: usize) {
        let count = count as u16;
        self.total += output.total() * count;
        if !output.classes().is_empty() {
            self.classed.0 += count;
        }
        for (slot, &amount) in self.colors.0.iter_mut().zip(&output.mana) {
            *slot += u16::from(amount) * count;
        }
        for (_, amounts) in output.classes() {
            for (slot, &amount) in self.colors.0.iter_mut().zip(amounts) {
                *slot += u16::from(amount) * count;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct TapRank {
    kinds: Kinds,
    tiebreak: OutputTiebreak,
}

impl TapRank {
    fn tap(&mut self, kind: Kind, output: &Mana, count: usize) {
        self.kinds.tap(kind, count);
        self.tiebreak.tap(output, count);
    }
}

/// Checks the search over source classes may spend on one payment.
pub(super) const CHECKS: usize = 1024;
/// Pooled-unit spending states read to find what one payment leaves floating.
const SPEND_STATES: usize = 32;
/// Distinct floating remainders one payment is scored with.
const LEFTOVERS: usize = 8;

/// The fixed sources to tap, as ascending indices into the model's sources,
/// and what choosing them cost.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TapChoice {
    pub taps: Vec<usize>,
    /// Arithmetic checks: no payment search runs for any of them.
    pub checks: usize,
    /// `is_surplus` questions asked with saved obligations, each a search.
    pub searches: usize,
    /// Follow-up costs read; zero when the choice never needed them.
    pub followups: usize,
    /// The class search ran out of `CHECKS` and kept the best payment seen.
    pub exhausted: bool,
    /// Some payment taps less reluctant sources than the pruned witness.
    pub preferred: bool,
    pub stage: Stage,
}

/// Where a choice ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Saved obligations: pruned only.
    #[default]
    Tail,
    /// Nothing tapped, or no untapped source could replace a tap.
    NoReplacement,
    /// The follow-ups were read and there are none.
    NoFollowups,
    /// The kind-preferred payment, or the pruned witness when no payment is
    /// less reluctant, keeps every follow-up any payment could.
    WitnessAtBound,
    /// The class search ran.
    ClassSearch,
}

/// Follow-ups a payment leaves affordable, compared in preference order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Kept {
    all: u32,
    hand: u32,
    instant: u32,
}

#[derive(Default)]
struct Budget {
    used: usize,
    limit: Option<usize>,
    exhausted: bool,
}

impl Budget {
    fn take(&mut self) -> bool {
        if self.limit.is_some_and(|limit| self.used >= limit) {
            self.exhausted = true;
            return false;
        }
        self.used += 1;
        true
    }
}

fn is_surplus_fixed(pool: &Mana, output: &Mana, cost: &ManaCost) -> bool {
    let mut remaining = pool.clone();
    remaining.spend(output);
    remaining.can_pay(cost)
}

/// Untapped fixed sources with one output and reluctance, in source order. A
/// source some follow-up taps for itself is a class of its own.
struct Class<'a> {
    output: &'a Mana,
    kind: Kind,
    members: Vec<usize>,
}

struct Chooser<'a> {
    /// Fixed outputs indexed by source; `None` when tapped or non-fixed.
    outputs: Vec<Option<&'a Mana>>,
    /// Debug-only reference back to `PaymentModel` for authority assertions.
    authority: Option<&'a PaymentModel<'a>>,
    pool: &'a Mana,
    cost: &'a ManaCost,
    probe: PaymentProbe,
    /// Every untapped fixed source.
    fixed: Vec<usize>,
    /// Parallel to `outputs`; empty until the kinds are read.
    reluctance: Vec<Reluctance>,
}

impl<'a> Chooser<'a> {
    fn output(&self, index: usize) -> &'a Mana {
        self.outputs[index].expect("a fixed source has an output")
    }

    fn kind(&self, index: usize) -> Kind {
        (self.reluctance[index], colored(self.output(index)))
    }

    fn cmp_source(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.kind(a)
            .cmp(&self.kind(b))
            .then_with(|| cmp_mana_output(self.output(a), self.output(b)))
    }

    fn rank(&self, taps: &[usize]) -> TapRank {
        let mut rank = TapRank::default();
        for &index in taps {
            rank.tap(self.kind(index), self.output(index), 1);
        }
        rank
    }

    fn cmp_tap_outputs(&self, a: &[usize], b: &[usize]) -> std::cmp::Ordering {
        let mut oa: Vec<&Mana> = a.iter().map(|&index| self.output(index)).collect();
        let mut ob: Vec<&Mana> = b.iter().map(|&index| self.output(index)).collect();
        oa.sort_unstable_by(|x, y| cmp_mana_output(x, y));
        ob.sort_unstable_by(|x, y| cmp_mana_output(x, y));
        for (x, y) in oa.iter().zip(&ob) {
            let ord = cmp_mana_output(x, y);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        oa.len().cmp(&ob.len())
    }

    /// The payment the kind and color/output preference picks when no follow-up
    /// matters, or `None` when it is no better than `taps`, the pruned witness.
    /// Every usable source starts tapped and each surplus one is dropped,
    /// the most reluctant / highest output-order first and the later of equals
    /// first: the reverse of a greedy choice, exact when every source adds one
    /// mana.
    fn preferred(&self, taps: &[usize], budget: &mut Budget) -> Option<Vec<usize>> {
        let worst = taps
            .iter()
            .copied()
            .max_by(|&a, &b| self.cmp_source(a, b))?;
        let mut order: Vec<usize> = self
            .fixed
            .iter()
            .copied()
            .filter(|index| self.output(*index).usable_total(self.cost) > 0)
            .collect();
        if !order
            .iter()
            .any(|&index| !taps.contains(&index) && self.cmp_source(index, worst).is_lt())
        {
            return None;
        }
        order.sort_unstable_by(|&a, &b| self.cmp_source(b, a).then_with(|| b.cmp(&a)));
        let owed = u16::from(self.cost.mana_value);
        let mut chosen = order.clone();
        let mut pooled = self.pooled(&chosen);
        for index in order {
            if pooled.usable_total(self.cost) <= owed {
                break;
            }
            budget.take();
            let output = self.output(index);
            if is_surplus_fixed(&pooled, output, self.cost) {
                chosen.retain(|kept| *kept != index);
                pooled.spend(output);
            }
        }
        chosen.sort_unstable();
        self.rank(&chosen)
            .cmp(&self.rank(taps))
            .then_with(|| self.cmp_tap_outputs(&chosen, taps))
            .is_lt()
            .then_some(chosen)
    }

    fn pooled(&self, taps: &[usize]) -> Mana {
        let mut pooled = self.pool.clone();
        for index in taps {
            pooled.add(self.output(*index));
        }
        pooled
    }

    /// `leftover` with the output of every fixed source left untapped,
    /// except `reserved`, which a follow-up taps for itself.
    fn supply(&self, leftover: &Mana, taps: &[usize], reserved: Option<usize>) -> Mana {
        let mut supply = leftover.clone();
        for index in &self.fixed {
            if !taps.contains(index) && reserved != Some(*index) {
                supply.add(self.output(*index));
            }
        }
        supply
    }

    /// The pools paying the cost from `pooled` can leave, at most
    /// `LEFTOVERS` of them from `SPEND_STATES` spending states. The player
    /// chooses the units, so a follow-up counts when any of them pays it, across
    /// the enumerated remainders. Never empty: when the states run out first, the
    /// empty pool is a lower bound of every remainder.
    fn leftovers(&self, pooled: &Mana, budget: &mut Budget) -> Vec<Mana> {
        if pooled.total() == u16::from(self.cost.mana_value) {
            return vec![Mana::default()];
        }
        let mut found = Vec::new();
        let mut visited = HashSet::new();
        let mut pending = vec![(pooled.clone(), self.cost.clone())];
        let mut states = 0;
        while let Some((pool, remaining)) = pending.pop() {
            if states == SPEND_STATES || found.len() == LEFTOVERS || !budget.take() {
                break;
            }
            states += 1;
            if !visited.insert((pool.clone(), remaining.clone())) {
                continue;
            }
            if remaining.mana_value == 0 {
                if !found.contains(&pool) {
                    found.push(pool);
                }
                continue;
            }
            for choice in pool.spending_choices(&remaining) {
                let mut next = pool.clone();
                next.spend(&choice.unit);
                if next.can_pay(&choice.remaining) {
                    pending.push((next, choice.remaining));
                }
            }
        }
        if found.is_empty() {
            found.push(Mana::default());
        }
        found
    }

    /// Bit `i` is set when follow-up `i` is affordable after tapping `taps`,
    /// which pool `pooled`. `None` when the budget ran out first.
    fn affordable(&self, taps: &[usize], pooled: &Mana, budget: &mut Budget) -> Option<u64> {
        let leftovers = self.leftovers(pooled, budget);
        let supplies: Vec<Mana> = leftovers
            .iter()
            .map(|leftover| self.supply(leftover, taps, None))
            .collect();
        let mut set = 0;
        for (i, followup) in self.probe.followups.iter().enumerate() {
            let reserved = self.probe.tapped_by(i);
            if reserved.is_some_and(|source| taps.contains(&source)) {
                continue;
            }
            for (leftover, supply) in leftovers.iter().zip(&supplies) {
                if !budget.take() {
                    return None;
                }
                let pays = match reserved {
                    None => supply.can_pay(followup),
                    Some(_) => self.supply(leftover, taps, reserved).can_pay(followup),
                };
                if let Some(model) = self.authority {
                    debug_assert_eq!(
                        pays,
                        self.authority(model, leftover, taps, reserved, followup),
                        "follow-up arithmetic differs from the payment model"
                    );
                }
                if pays {
                    set |= 1 << i;
                    break;
                }
            }
        }
        Some(set)
    }

    /// The payment model's own answer to what `affordable` computes; debug
    /// builds only.
    fn authority(
        &self,
        model: &PaymentModel<'_>,
        leftover: &Mana,
        taps: &[usize],
        reserved: Option<usize>,
        followup: &ManaCost,
    ) -> bool {
        model.tapped(taps.iter().copied().chain(reserved)).payable(
            PaymentQuery::new(leftover, &[Obligation::mana(followup.clone())])
                .with_policy(SourcePolicy::FixedOnly),
        )
    }

    /// Follow-ups no payment of this cost can keep are outside this set: the
    /// whole supply must pay the follow-up and hold its mana beside the cost's.
    fn bound(&self, budget: &mut Budget) -> u64 {
        let owed = u16::from(self.cost.mana_value);
        let mut set = 0;
        for (i, followup) in self.probe.followups.iter().enumerate() {
            budget.take();
            let supply = self.supply(self.pool, &[], self.probe.tapped_by(i));
            if supply.total() >= owed + u16::from(followup.mana_value) && supply.can_pay(followup) {
                set |= 1 << i;
            }
        }
        set
    }

    fn kept(&self, set: u64) -> Kept {
        Kept {
            all: set.count_ones(),
            hand: (set & self.probe.hand).count_ones(),
            instant: (set & self.probe.instant).count_ones(),
        }
    }

    /// Sources that can pay towards the cost, by output and reluctance, the
    /// least reluctant class first and the earlier in source order among
    /// equals. Members of a class are interchangeable for every question
    /// asked here, so a payment is a count per class and taps each class's
    /// earliest sources.
    fn classes(&self) -> Vec<Class<'_>> {
        let mut classes: Vec<(bool, Class)> = Vec::new();
        for index in &self.fixed {
            let output = self.output(*index);
            if output.usable_total(self.cost) == 0 {
                continue;
            }
            let kind = self.kind(*index);
            let own = self.probe.tapping.contains(&Some(*index));
            match classes.iter_mut().find(|(single, class)| {
                !own && !single && class.kind == kind && class.output == output
            }) {
                Some((_, class)) => class.members.push(*index),
                None => classes.push((
                    own,
                    Class {
                        output,
                        kind,
                        members: vec![*index],
                    },
                )),
            }
        }
        classes.sort_by(|(_, a), (_, b)| {
            a.kind
                .cmp(&b.kind)
                .then_with(|| cmp_mana_output(a.output, b.output))
        });
        classes.into_iter().map(|(_, class)| class).collect()
    }
}

/// Depth-first over tap counts per class, earlier classes first and more of
/// each first, so the first of equally good payments is the one nearest the
/// class order.
struct ClassSearch<'a, 'b> {
    chooser: &'a Chooser<'b>,
    classes: Vec<Class<'a>>,
    /// Usable mana the classes from each position on can still add.
    ahead: Vec<u16>,
    counts: Vec<usize>,
    bound: Kept,
    /// The kind-and-output preferred payment's rank: no payment beats it when
    /// every source adds one mana.
    floor: TapRank,
    best: Kept,
    best_rank: TapRank,
    /// True once the class search itself has visited a payment at `bound` with
    /// `kinds <= floor.kinds`: classes are visited in canonical preference
    /// order, so no later branch can beat its tiebreak.
    found_optimal: bool,
    taps: Vec<usize>,
    budget: Budget,
}

impl ClassSearch<'_, '_> {
    /// `rank.kinds` counts the taps chosen so far. Taps only add to it, so once
    /// the best payment keeps every follow-up a branch past its kinds holds
    /// nothing better.
    fn visit(&mut self, position: usize, pooled: Mana, tapped: usize, rank: TapRank) {
        if self.found_optimal
            || (self.best == self.bound
                && (self.best_rank <= self.floor || rank.kinds > self.best_rank.kinds))
        {
            return;
        }
        if !self.budget.take() {
            return;
        }
        let cost = self.chooser.cost;
        // A payment that already pays the cost makes every further tap
        // surplus, so the remaining classes stay untapped.
        if pooled.can_pay(cost) {
            self.candidate(position, &pooled, rank);
            return;
        }
        // Any further tap strictly increases `kinds`, so a branch already at
        // `best_rank.kinds` cannot improve on a bound-achieving payment.
        if self.best == self.bound && rank.kinds >= self.best_rank.kinds {
            return;
        }
        // Every tap of a payment without surplus pays at least one mana.
        let owed = usize::from(cost.mana_value);
        if position == self.classes.len()
            || tapped == owed
            || pooled.usable_total(cost) + self.ahead[position] < u16::from(cost.mana_value)
        {
            return;
        }
        let most = self.classes[position].members.len().min(owed - tapped);
        for count in (0..=most).rev() {
            let mut next = pooled.clone();
            for _ in 0..count {
                next.add(self.classes[position].output);
            }
            let mut next_rank = rank;
            next_rank.tap(
                self.classes[position].kind,
                self.classes[position].output,
                count,
            );
            self.counts[position] = count;
            self.visit(position + 1, next, tapped + count, next_rank);
        }
        self.counts[position] = 0;
    }

    fn candidate(&mut self, position: usize, pooled: &Mana, rank: TapRank) {
        let chooser = self.chooser;
        let owed = u16::from(chooser.cost.mana_value);
        if pooled.usable_total(chooser.cost) > owed {
            for class in (0..position).filter(|class| self.counts[*class] > 0) {
                if !self.budget.take()
                    || is_surplus_fixed(pooled, self.classes[class].output, chooser.cost)
                {
                    return;
                }
            }
        }
        let mut taps: Vec<usize> = (0..position)
            .flat_map(|class| &self.classes[class].members[..self.counts[class]])
            .copied()
            .collect();
        taps.sort_unstable();
        let Some(set) = chooser.affordable(&taps, pooled, &mut self.budget) else {
            return;
        };
        let kept = chooser.kept(set);
        let better = kept > self.best
            || (kept == self.best
                && rank
                    .cmp(&self.best_rank)
                    .then_with(|| chooser.cmp_tap_outputs(&taps, &self.taps))
                    .is_lt());
        if better {
            self.best = kept;
            self.best_rank = rank;
            self.taps = taps;
        }
        if kept == self.bound && rank.kinds <= self.floor.kinds {
            self.found_optimal = true;
        }
    }
}

impl Chooser<'_> {
    fn choose_without_tail(
        &mut self,
        mut taps: Vec<usize>,
        mut budget: Budget,
        searches: usize,
        reluctance: impl FnOnce() -> Vec<Reluctance>,
        followups: impl FnOnce() -> PaymentProbe,
    ) -> TapChoice {
        let choice = |taps: Vec<usize>, budget: Budget, followups: usize, stage: Stage| TapChoice {
            taps,
            checks: budget.used,
            searches,
            followups,
            exhausted: budget.exhausted,
            preferred: false,
            stage,
        };

        // Another payment needs an untapped source that can pay towards the
        // cost; with none, or nothing tapped, the pruned witness is the only
        // payment without surplus.
        let replaceable = self
            .fixed
            .iter()
            .any(|index| !taps.contains(index) && self.output(*index).usable_total(self.cost) > 0);
        if taps.is_empty() || !replaceable {
            return choice(taps, budget, 0, Stage::NoReplacement);
        }
        self.reluctance = reluctance();
        debug_assert_eq!(self.reluctance.len(), self.outputs.len());
        let preferred = self.preferred(&taps, &mut budget);
        let choice = |taps, budget, followups, stage| TapChoice {
            preferred: preferred.is_some(),
            ..choice(taps, budget, followups, stage)
        };
        self.probe = followups();
        self.probe.followups.truncate(FOLLOWUPS);
        let read = self.probe.followups.len();
        if read == 0 {
            let taps = preferred.clone().unwrap_or(taps);
            return choice(taps, budget, 0, Stage::NoFollowups);
        }
        let bound = self.bound(&mut budget);
        let score = |taps: &[usize], budget: &mut Budget| {
            self.affordable(taps, &self.pooled(taps), budget)
                .expect("no limit is set before the class search")
        };
        // The kind-and-output preferred payment is scored first: at the bound
        // nothing beats it. Short of the bound it stays the floor of the search
        // and the pruned witness competes with it.
        let floor = self.rank(preferred.as_deref().unwrap_or(&taps));
        let mut best = score(preferred.as_deref().unwrap_or(&taps), &mut budget);
        if best == bound {
            let taps = preferred.clone().unwrap_or(taps);
            return choice(taps, budget, read, Stage::WitnessAtBound);
        }
        if let Some(preferred) = &preferred {
            let witness = score(&taps, &mut budget);
            if self.kept(witness) > self.kept(best) {
                best = witness;
            } else {
                taps.clone_from(preferred);
            }
        }

        budget.limit = Some(budget.used + CHECKS);
        let classes = self.classes();
        let mut ahead = vec![0; classes.len() + 1];
        for (position, class) in classes.iter().enumerate().rev() {
            ahead[position] = ahead[position + 1]
                + class.output.usable_total(self.cost) * class.members.len() as u16;
        }
        let best_rank = self.rank(&taps);
        let mut search = ClassSearch {
            chooser: self,
            counts: vec![0; classes.len()],
            classes,
            ahead,
            bound: self.kept(bound),
            floor,
            best: self.kept(best),
            best_rank,
            found_optimal: false,
            taps,
            budget,
        };
        search.visit(0, self.pool.clone(), 0, TapRank::default());
        debug_assert!(
            self.pooled(&search.taps).can_pay(self.cost),
            "the chosen sources pay the cost"
        );
        choice(search.taps, search.budget, read, Stage::ClassSearch)
    }
}

/// Pure-arithmetic fixed-source tap chooser shared by the automatic payer and
/// viewer-safe heuristics. Uses no `Game` state: returns `None` when `pool`
/// plus the provided fixed outputs cannot cover `cost` on their own.
pub(crate) fn choose_fixed_taps(
    pool: &Mana,
    cost: &ManaCost,
    outputs: &[Option<Mana>],
    reluctance: Vec<Reluctance>,
    probe: PaymentProbe,
) -> Option<TapChoice> {
    if pool.can_pay(cost) {
        return Some(TapChoice {
            stage: Stage::NoReplacement,
            ..TapChoice::default()
        });
    }
    let fixed: Vec<usize> = outputs
        .iter()
        .enumerate()
        .filter_map(|(i, output)| output.is_some().then_some(i))
        .collect();
    let mut chooser = Chooser {
        outputs: outputs.iter().map(Option::as_ref).collect(),
        authority: None,
        pool,
        cost,
        probe: PaymentProbe::default(),
        fixed,
        reluctance: Vec::new(),
    };
    let mut taps: Vec<usize> = chooser
        .fixed
        .iter()
        .copied()
        .filter(|&index| chooser.output(index).usable_total(cost) > 0)
        .collect();
    let mut pooled = chooser.pooled(&taps);
    if !pooled.can_pay(cost) {
        return None;
    }
    let mut budget = Budget::default();
    let owed = u16::from(cost.mana_value);
    for position in (0..taps.len()).rev() {
        if pooled.usable_total(cost) <= owed {
            break;
        }
        budget.take();
        let output = chooser.output(taps[position]);
        if is_surplus_fixed(&pooled, output, cost) {
            taps.remove(position);
            pooled.spend(output);
        }
    }
    taps.sort_unstable();
    Some(chooser.choose_without_tail(taps, budget, 0, || reluctance, || probe))
}

impl PaymentModel<'_> {
    /// This board after tapping `taps`.
    pub(super) fn tapped(&self, taps: impl Iterator<Item = usize>) -> PaymentModel<'_> {
        let mut after = self.clone();
        for index in taps {
            after.reserve(SourceReservation::tap(self.sources[index].permanent));
        }
        after
    }

    /// The fixed sources to tap for `cost` in place of `witness`'s, the first
    /// `FixedOnly` witness for it from `pool`. `tail` is the saved callers'
    /// obligations; `reluctance`, parallel to the sources, and `followups`
    /// are each asked at most once, and only when another payment exists to
    /// prefer.
    pub(super) fn choose_taps(
        &self,
        pool: &Mana,
        cost: &ManaCost,
        tail: &[Obligation],
        witness: &[PaymentStep],
        reluctance: impl FnOnce() -> Vec<Reluctance>,
        followups: impl FnOnce() -> PaymentProbe,
    ) -> TapChoice {
        let outputs: Vec<Option<&Mana>> = self
            .sources
            .iter()
            .map(|source| source.untapped.then_some(source.fixed.as_ref()).flatten())
            .collect();
        let fixed: Vec<usize> = outputs
            .iter()
            .enumerate()
            .filter_map(|(index, output)| output.is_some().then_some(index))
            .collect();
        let mut chooser = Chooser {
            outputs,
            authority: Some(self),
            pool,
            cost,
            probe: PaymentProbe::default(),
            fixed,
            reluctance: Vec::new(),
        };
        let mut taps: Vec<usize> = witness
            .iter()
            .filter_map(|step| match step {
                PaymentStep::Fixed(id) => self
                    .sources
                    .iter()
                    .position(|source| source.permanent == *id),
                _ => None,
            })
            .collect();
        let mut budget = Budget::default();
        let mut searches = 0;

        // Drop surplus taps, the latest first so the earlier sources stay.
        // Without a tail one pass is exact: a tap the cost needs from a
        // larger pool it needs from a smaller one. With a tail each answer is
        // a search on the board as tapped so far.
        let owed = u16::from(cost.mana_value);
        for position in (0..taps.len()).rev() {
            let pooled = chooser.pooled(&taps);
            if pooled.usable_total(cost) <= owed {
                break;
            }
            let output = chooser.output(taps[position]);
            let surplus = if tail.is_empty() {
                budget.take();
                self.is_surplus(&pooled, output, cost, &[])
            } else {
                searches += 1;
                self.tapped(taps.iter().copied())
                    .is_surplus(&pooled, output, cost, tail)
            };
            if surplus {
                taps.remove(position);
            }
        }
        taps.sort_unstable();
        if !tail.is_empty() {
            return TapChoice {
                taps,
                checks: budget.used,
                searches,
                followups: 0,
                exhausted: budget.exhausted,
                preferred: false,
                stage: Stage::Tail,
            };
        }
        chooser.choose_without_tail(taps, budget, searches, reluctance, followups)
    }
}

#[cfg(test)]
mod tests {
    use super::{PaymentProbe, Reluctance, Stage, TapChoice, CHECKS, LEFTOVERS, SPEND_STATES};
    use crate::flow::mana::{
        tests::{source, tapping_ability, SEARCHED},
        ChosenObjects, ManaActivation, Obligation, PaymentModel, PaymentQuery, SourcePolicy,
    };
    use crate::state::{
        game_object::PermanentId,
        mana::{Mana, ManaCost, SpendingContext},
    };

    fn lands(outputs: &[&str]) -> PaymentModel<'static> {
        PaymentModel {
            scan: None,
            coupled: None,
            sources: outputs
                .iter()
                .enumerate()
                .map(|(index, output)| source(index, Some(output), Vec::new()))
                .collect::<Vec<_>>()
                .into(),
            life: super::super::tests::life_budget(20),
            life_colors: 0,
            cache: None,
        }
    }

    fn pay(text: &str) -> Obligation {
        Obligation::mana(ManaCost::parse(text))
    }

    /// Hand cards at these costs, none at instant timing.
    fn hand(costs: &[&str]) -> PaymentProbe {
        PaymentProbe {
            followups: costs.iter().map(|cost| ManaCost::parse(cost)).collect(),
            hand: (1 << costs.len()) - 1,
            tapping: vec![None; costs.len()],
            ..PaymentProbe::default()
        }
    }

    /// The smart choice for `cost` from an empty pool on basic lands, with
    /// the questions it answered by searching.
    fn choose(
        model: &PaymentModel,
        cost: &str,
        tail: &[Obligation],
        probe: Option<PaymentProbe>,
    ) -> (TapChoice, usize) {
        choose_among(model, &[], "", cost, tail, probe)
    }

    /// `choose` from `pool`, with each source's reluctance; sources past the
    /// end of `kinds` are basic lands.
    fn choose_among(
        model: &PaymentModel,
        kinds: &[Reluctance],
        pool: &str,
        cost: &str,
        tail: &[Obligation],
        probe: Option<PaymentProbe>,
    ) -> (TapChoice, usize) {
        let cost = ManaCost::parse(cost);
        let pool = Mana::parse(pool);
        let witness = model
            .plan(pool.clone(), vec![pay_cost(&cost)], SourcePolicy::FixedOnly)
            .unwrap();
        let mut reluctance = kinds.to_vec();
        reluctance.resize(model.sources.len(), Reluctance::BasicLand);
        SEARCHED.with(|searched| searched.set(0));
        let choice = model.choose_taps(
            &pool,
            &cost,
            tail,
            &witness,
            || reluctance,
            || probe.expect("this payment reads no follow-up"),
        );
        let mut pooled = pool;
        for index in &choice.taps {
            pooled.add(model.sources[*index].fixed.as_ref().unwrap());
        }
        assert!(pooled.can_pay(&cost));
        (choice, SEARCHED.with(|searched| searched.get()))
    }

    fn pay_cost(cost: &ManaCost) -> Obligation {
        Obligation::mana(cost.clone())
    }

    /// The module's stated ceiling for a payment without saved obligations.
    fn ceiling(witness_taps: usize, sources: usize, followups: usize) -> usize {
        witness_taps + sources + followups + 2 * (SPEND_STATES + LEFTOVERS * followups) + CHECKS
    }

    #[test]
    fn taps_the_sources_that_keep_a_follow_up_affordable() {
        // Wherever the Mountain sits, both Forests pay {1}{G} and it keeps {R}.
        for (order, taps) in [
            (["G", "G", "R"], [0, 1]),
            (["G", "R", "G"], [0, 2]),
            (["R", "G", "G"], [1, 2]),
        ] {
            let (choice, searched) = choose(&lands(&order), "1G", &[], Some(hand(&["R"])));
            assert_eq!(choice.taps, taps);
            assert_eq!((choice.searches, searched), (0, 0));
            assert!(!choice.exhausted);
        }
        // Today's witness for the middle board strands it.
        let witness = lands(&["G", "R", "G"])
            .plan(Mana::default(), vec![pay("1G")], SourcePolicy::FixedOnly)
            .unwrap();
        assert_eq!(witness.len(), 3);
        assert_eq!(
            witness[..2],
            [0, 1].map(|index| super::PaymentStep::Fixed(PermanentId(index)))
        );
    }

    #[test]
    fn never_taps_a_source_the_cost_does_not_need() {
        // Mountain, Mountain, Forest for {1}{G}: the witness taps all three.
        let model = lands(&["R", "R", "G"]);
        let (choice, _) = choose(&model, "1G", &[], Some(PaymentProbe::default()));
        assert_eq!(choice.taps, [0, 2]);
        // A source the cost cannot spend is never tapped on the way.
        let (choice, _) = choose(&lands(&["R", "G"]), "G", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1]);
        // Indivisible surplus stays: one doubled Forest is needed for {G}.
        let (choice, _) = choose(&lands(&["GG", "GG"]), "G", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [0]);
    }

    #[test]
    fn saved_obligations_stay_payable_and_read_no_follow_up() {
        // The saved caller needs the second red: without it, {1}{G} would
        // drop a Mountain; with it, every tap is needed across both costs.
        let model = lands(&["R", "R", "G"]);
        let tail = [pay("R")];
        let (choice, searched) = choose(&model, "1G", &tail, None);
        assert_eq!(choice.taps, [0, 1, 2]);
        assert_eq!((choice.checks, choice.followups), (0, 0));
        assert!(choice.searches <= 3 && searched <= 3);
        assert!(model
            .tapped(choice.taps.iter().copied())
            .payable(PaymentQuery::new(
                &Mana::parse("RRG"),
                &[pay("1G"), pay("R")]
            ),));
        // A tail the pool already covers lets the surplus go, and the saved
        // cost is still payable from the board that leaves.
        let tail = [pay("G")];
        let model = lands(&["R", "R", "G", "G"]);
        let (choice, _) = choose(&model, "1G", &tail, None);
        assert_eq!(choice.taps, [0, 2]);
        assert!(model
            .tapped(choice.taps.iter().copied())
            .payable(PaymentQuery::new(
                &Mana::parse("RG"),
                &[pay("1G"), pay("G")]
            ),));
        // An exact pool asks nothing.
        let (choice, searched) = choose(&lands(&["G", "G", "G"]), "G", &[pay("GG")], None);
        assert_eq!((choice.taps, choice.searches, searched), (vec![0], 0, 0));
    }

    #[test]
    fn prefers_follow_ups_then_hand_cards_then_instants_then_output_order() {
        let model = lands(&["G", "R"]);
        let probe = |hand, instant| PaymentProbe {
            followups: vec![ManaCost::parse("G"), ManaCost::parse("R")],
            hand,
            instant,
            tapping: vec![None; 2],
        };
        // {1} keeps one of the two. Equal counts: the hand card wins, then
        // the instant, then WUBRGC output order (R before G).
        assert_eq!(choose(&model, "1", &[], Some(probe(0b01, 0))).0.taps, [1]);
        assert_eq!(choose(&model, "1", &[], Some(probe(0b10, 0))).0.taps, [0]);
        assert_eq!(
            choose(&model, "1", &[], Some(probe(0b11, 0b01))).0.taps,
            [1]
        );
        assert_eq!(
            choose(&model, "1", &[], Some(probe(0b11, 0b10))).0.taps,
            [0]
        );
        assert_eq!(choose(&model, "1", &[], Some(probe(0b11, 0))).0.taps, [1]);
        assert_eq!(choose(&model, "1", &[], Some(probe(0, 0))).0.taps, [1]);
        // More follow-ups beat a hand card: two abilities at {G}{G}{G}
        // against one instant at {R}.
        let mut ability = ManaCost::parse("GGG");
        ability.purpose = SpendingContext::ability(["Elf"]);
        let abilities = PaymentProbe {
            followups: vec![ManaCost::parse("GGG"), ManaCost::parse("R"), ability],
            hand: 0b10,
            instant: 0b10,
            tapping: vec![None; 3],
        };
        let model = lands(&["G", "G", "G", "R"]);
        assert_eq!(choose(&model, "1", &[], Some(abilities)).0.taps, [3]);
    }

    #[test]
    fn equal_reluctance_color_tiebreak_is_independent_of_source_order() {
        // Permuting [Plains, Forest] or [Island, Mountain] yields the exact
        // same color tapped regardless of battlefield PermanentId order, both
        // without follow-ups and with tied follow-ups.
        for (a, b, expected_color) in [
            (["W", "G"], ["G", "W"], "W"),
            (["U", "R"], ["R", "U"], "U"),
            (["B", "G"], ["G", "B"], "B"),
        ] {
            let want = Mana::parse(expected_color);
            for probe in [PaymentProbe::default(), hand(&[a[0], a[1]]), hand(&["1"])] {
                for order in [a, b] {
                    let model = lands(&order);
                    let (choice, searched) = choose(&model, "1", &[], Some(probe.clone()));
                    assert_eq!(searched, 0);
                    assert_eq!(choice.taps.len(), 1);
                    let tapped = model.sources[choice.taps[0]].fixed.as_ref().unwrap();
                    assert_eq!(
                        tapped, &want,
                        "order {order:?}, probe {probe:?} tapped {tapped:?}"
                    );
                }
            }
        }
        // Tapping the earlier vs later Plains on [Plains, Forest, Plains]
        // leaves [Forest, Plains] vs [Plains, Forest]; a subsequent {1} taps
        // the remaining Plains in both branches.
        let board = lands(&["W", "G", "W"]);
        let after_first = board.tapped(std::iter::once(0));
        let after_last = board.tapped(std::iter::once(2));
        let first_choice = choose(&after_first, "1", &[], Some(hand(&[]))).0;
        let last_choice = choose(&after_last, "1", &[], Some(hand(&[]))).0;
        assert_eq!(
            after_first.sources[first_choice.taps[0]].fixed.as_ref(),
            Some(&Mana::parse("W"))
        );
        assert_eq!(
            after_last.sources[last_choice.taps[0]].fixed.as_ref(),
            Some(&Mana::parse("W"))
        );
    }

    #[test]
    fn restricted_mana_classes_share_one_order_across_preferred_and_class_search() {
        use crate::state::mana::ManaRestriction;

        let ally_g = Mana::restricted_to(ManaRestriction::only([], ["Ally"]), [0, 0, 0, 0, 1, 0]);
        let lesson_w =
            Mana::restricted_to(ManaRestriction::only([], ["Lesson"]), [1, 0, 0, 0, 0, 0]);
        let lesson_g =
            Mana::restricted_to(ManaRestriction::only([], ["Lesson"]), [0, 0, 0, 0, 1, 0]);

        // Combined WUBRGC order places Lesson:{W} ahead of Ally:{G} in both
        // cmp_mana_output and OutputTiebreak; same-color classes break ties by ManaClass.
        assert_eq!(
            super::cmp_mana_output(&lesson_w, &ally_g),
            std::cmp::Ordering::Less
        );
        assert!(super::OutputTiebreak::of(&lesson_w) < super::OutputTiebreak::of(&ally_g));
        assert_eq!(
            super::cmp_mana_output(&ally_g, &lesson_g),
            std::cmp::Ordering::Less
        );

        let mut cost = ManaCost::parse("1");
        cost.purpose = SpendingContext::ability(["Ally", "Lesson"]);
        let mut tied_a = ManaCost::parse("1");
        tied_a.purpose = SpendingContext::ability(["Ally"]);
        let mut tied_b = ManaCost::parse("1");
        tied_b.purpose = SpendingContext::ability(["Lesson"]);
        let tied_probe = PaymentProbe {
            followups: vec![tied_a, tied_b],
            hand: 0,
            instant: 0,
            tapping: vec![None; 2],
        };

        for (first, second, want) in [
            (&ally_g, &lesson_w, &lesson_w),
            (&lesson_w, &ally_g, &lesson_w),
            (&ally_g, &lesson_g, &ally_g),
            (&lesson_g, &ally_g, &ally_g),
        ] {
            let mut model = lands(&["G", "G"]);
            let sources = std::sync::Arc::make_mut(&mut model.sources);
            sources[0].fixed = Some(first.clone());
            sources[1].fixed = Some(second.clone());
            let witness = model
                .plan(
                    Mana::default(),
                    vec![pay_cost(&cost)],
                    SourcePolicy::FixedOnly,
                )
                .unwrap();
            for probe in [PaymentProbe::default(), tied_probe.clone()] {
                let choice = model.choose_taps(
                    &Mana::default(),
                    &cost,
                    &[],
                    &witness,
                    || vec![Reluctance::Land; 2],
                    || probe.clone(),
                );
                assert_eq!(choice.taps.len(), 1);
                assert_eq!(model.sources[choice.taps[0]].fixed.as_ref(), Some(want));
            }
        }
    }

    #[test]
    fn an_ability_that_taps_its_source_loses_it_to_a_payment_that_taps_it() {
        // Source 0 is a mana creature whose {G}, {T} ability is the follow-up.
        // Paying {G} with it loses the ability; its own mana never pays for
        // the ability either, so the second Forest must be left for it.
        let model = lands(&["G", "G", "G"]);
        let probe = PaymentProbe {
            followups: vec![ManaCost::parse("G")],
            tapping: vec![Some(0)],
            ..PaymentProbe::default()
        };
        let (choice, searched) = choose(&model, "G", &[], Some(probe.clone()));
        assert_eq!((choice.taps, searched), (vec![1], 0));
        // {G}{G} must spare the creature and leaves nothing to pay with.
        let (choice, _) = choose(&model, "GG", &[], Some(probe));
        assert_eq!(choice.taps, [0, 1]);
    }

    #[test]
    fn floating_mana_counts_towards_a_follow_up() {
        // Doubled lands: {1} from a doubled Mountain floats {R} for the
        // follow-up {R}{G}, which the remaining doubled Forest completes.
        let model = lands(&["GG", "RR"]);
        let (choice, searched) = choose(&model, "1", &[], Some(hand(&["RG"])));
        assert_eq!(choice.taps, [1]);
        assert_eq!(searched, 0);
        let (choice, _) = choose(&model, "1", &[], Some(hand(&["RRG"])));
        assert_eq!(choice.taps, [0]);
        let (choice, _) = choose(&model, "1", &[], Some(hand(&["GGR"])));
        assert_eq!(choice.taps, [1]);
    }

    #[test]
    fn taps_the_least_reluctant_sources_among_equal_follow_ups() {
        use Reluctance::{BasicLand, Creature, Land, Permanent, UtilityLand};
        // Llanowar Elves ahead of a Forest for {G}: the witness taps the
        // Elves, the choice the Forest, with one check and no follow-up.
        let model = lands(&["G", "G"]);
        let (choice, searched) = choose_among(&model, &[Creature], "", "G", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1]);
        assert_eq!((choice.stage, choice.preferred), (Stage::NoFollowups, true));
        assert_eq!((choice.checks, searched), (1, 0));
        // A Plains before a land with another ability for a generic pip,
        // both keeping the {W} in hand.
        let model = lands(&["W", "W"]);
        let probe = Some(hand(&["W"]));
        let (choice, _) = choose_among(&model, &[UtilityLand], "", "1", &[], probe);
        assert_eq!(choice.taps, [1]);
        assert_eq!(choice.stage, Stage::WitnessAtBound);
        // The earliest sources of the least reluctant kinds.
        let kinds = [Creature, Land, Land, BasicLand];
        let model = lands(&["G"; 4]);
        let (choice, _) = choose_among(&model, &kinds, "", "2", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1, 3]);
        // The worst tap decides first: two basic lands before one mana rock,
        // and two mana rocks before a creature with a basic land.
        let model = lands(&["CC", "G", "G"]);
        let (choice, _) = choose_among(&model, &[Permanent], "", "2", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1, 2]);
        let kinds = [Creature, Permanent, Permanent, BasicLand];
        let model = lands(&["G", "R", "R", "G"]);
        let (choice, _) = choose_among(&model, &kinds, "", "RR", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1, 2]);
        let (choice, _) = choose_among(&model, &kinds, "", "1R", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1, 3]);
        // No less reluctant source: the pruned witness, with no check.
        let kinds = [BasicLand, Creature];
        let (choice, _) = choose_among(&lands(&["G"; 2]), &kinds, "", "G", &[], Some(hand(&[])));
        assert_eq!((choice.taps, choice.checks), (vec![0], 0));
        assert!(!choice.preferred);
    }

    #[test]
    fn taps_a_reluctant_source_that_keeps_a_follow_up() {
        use Reluctance::{Creature, UtilityLand};
        // A Mountain and a land with another ability that adds {G}, for {1}.
        let model = lands(&["R", "G"]);
        let kinds = [Reluctance::BasicLand, UtilityLand];
        let taps = |costs: &[&str]| {
            choose_among(&model, &kinds, "", "1", &[], Some(hand(costs)))
                .0
                .taps
        };
        assert_eq!(taps(&[]), [0]);
        assert_eq!(taps(&["G"]), [0]);
        assert_eq!(taps(&["R"]), [1]);
        // Elves, Mountain, Forest for {1} with {R} in hand: the witness's
        // Elves keep it, the least reluctant payment taps the Mountain and
        // loses it, and the Forest is the least reluctant that keeps it.
        let model = lands(&["G", "R", "G"]);
        let probe = Some(hand(&["R"]));
        let (choice, searched) = choose_among(&model, &[Creature], "", "1", &[], probe);
        assert_eq!(choice.taps, [2]);
        assert_eq!((choice.stage, searched), (Stage::ClassSearch, 0));
        assert!(!choice.exhausted);
        assert!(choice.checks <= ceiling(1, 3, 1));
        // Only the Elves keep {R}{G}.
        let model = lands(&["G", "R", "G"]);
        let kinds = [Reluctance::BasicLand, Reluctance::BasicLand, Creature];
        let probe = Some(hand(&["RG"]));
        let (choice, _) = choose_among(&model, &kinds, "", "G", &[], probe);
        assert_eq!(choice.taps, [0]);
        let kinds = [Creature];
        let probe = Some(hand(&["RG"]));
        let (choice, _) = choose_among(&model, &kinds, "", "G", &[], probe);
        assert_eq!(choice.taps, [2]);
    }

    #[test]
    fn keeps_colored_sources_among_equally_reluctant_ones() {
        use Reluctance::{BasicLand, Creature, Land};
        // A Forest ahead of a colorless land of its kind, for {1}.
        let model = lands(&["G", "C"]);
        let (choice, _) = choose_among(&model, &[], "", "1", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1]);
        let (choice, _) = choose_among(&model, &[], "", "1", &[], Some(hand(&["1"])));
        assert_eq!(choice.taps, [1]);
        // Reluctance comes first: a colored basic before a colorless
        // nonbasic land or creature.
        for kind in [Land, Creature] {
            let kinds = [BasicLand, kind];
            let (choice, _) = choose_among(&model, &kinds, "", "1", &[], Some(hand(&[])));
            assert_eq!(choice.taps, [0]);
        }
        // A follow-up comes before both: {2} in hand needs every source left
        // to add mana, and {G} needs the Forest.
        let model = lands(&["G", "C", "C"]);
        let (choice, _) = choose_among(&model, &[], "", "1", &[], Some(hand(&["G"])));
        assert_eq!(choice.taps, [1]);
        let model = lands(&["C", "G", "G"]);
        let (choice, _) = choose_among(&model, &[], "", "G", &[], Some(hand(&["GG"])));
        assert_eq!(choice.taps, [1]);
    }

    #[test]
    fn spends_floating_mana_before_tapping_a_source() {
        // {G} floating pays half of {1}{G}: one Forest, not two.
        let model = lands(&["G", "G", "G"]);
        let (choice, _) = choose_among(&model, &[], "G", "1G", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [0]);
        // A pool that pays the whole cost taps nothing and reads nothing.
        let (choice, _) = choose_among(&model, &[], "GG", "1G", &[], None);
        assert_eq!((choice.taps, choice.checks), (vec![], 0));
        assert_eq!(choice.stage, Stage::NoReplacement);
        // Floating {R} pays the generic pip, whichever source adds the {G}.
        let kinds = [Reluctance::Creature];
        let (choice, _) = choose_among(&model, &kinds, "R", "1G", &[], Some(hand(&[])));
        assert_eq!(choice.taps, [1]);
        // The class search starts from the pool as well.
        let model = lands(&["G", "R", "G"]);
        let (choice, _) = choose_among(&model, &kinds, "G", "1G", &[], Some(hand(&["R"])));
        assert_eq!(choice.taps, [2]);
        assert_eq!(choice.stage, Stage::ClassSearch);
    }

    // Blow-up positions. Each asserts counted work, never time.

    #[test]
    fn smart_tap_bounds_many_kinds_of_sources_whose_follow_ups_cannot_be_kept() {
        // Five colors in each of five kinds pay {15}; each follow-up needs
        // all five of one color. Every source is a class of its own.
        use Reluctance::{BasicLand, Creature, Land, Permanent, UtilityLand};
        let outputs: Vec<&str> = (0..25)
            .map(|index| ["W", "U", "B", "R", "G"][index % 5])
            .collect();
        let kinds: Vec<Reluctance> = (0..25)
            .map(|index| [Creature, Permanent, UtilityLand, Land, BasicLand][index / 5])
            .collect();
        let model = lands(&outputs);
        let followups = ["WWWWW", "UUUUU", "BBBBB", "RRRRR", "GGGGG"];
        let probe = Some(hand(&followups));
        let (choice, searched) = choose_among(&model, &kinds, "", "15", &[], probe);
        assert_eq!(searched, 0);
        assert!(choice.exhausted && choice.preferred);
        assert!(choice.checks <= ceiling(15, 25, followups.len()));
        // Ten drops for the least reluctant payment, the bound, two scores,
        // then the whole class budget.
        assert_eq!(choice.checks, 10 + 5 + 5 + 5 + CHECKS);
        // No follow-up can be kept, so the three least reluctant kinds pay.
        assert_eq!(choice.taps, (10..25).collect::<Vec<_>>());
    }

    #[test]
    fn smart_tap_bounds_many_lands_whose_follow_ups_cannot_all_be_kept() {
        // Five each of five colors pay {15}; each follow-up needs all five of
        // one color, so two at most survive and the bound of five is out of
        // reach: the class search runs until its checks are spent.
        let outputs: Vec<&str> = (0..25)
            .map(|index| ["W", "U", "B", "R", "G"][index % 5])
            .collect();
        let model = lands(&outputs);
        let followups = ["WWWWW", "UUUUU", "BBBBB", "RRRRR", "GGGGG"];
        let (choice, searched) = choose(&model, "15", &[], Some(hand(&followups)));
        assert_eq!(searched, 0);
        assert!(choice.exhausted);
        assert!(choice.checks <= ceiling(15, 25, followups.len()));
        // Ten preferred drops, the bound, two scores, then the whole class budget.
        assert_eq!(choice.checks, 10 + 5 + 5 + 5 + CHECKS);
        // The first candidate taps three whole colors and keeps the other two.
        assert_eq!(choice.taps.len(), 15);
        assert!(choice.taps.iter().all(|index| index % 5 < 3));
    }

    #[test]
    fn smart_tap_stops_at_the_first_payment_that_keeps_every_follow_up() {
        let outputs: Vec<&str> = (0..25)
            .map(|index| ["W", "U", "B", "R", "G"][index % 5])
            .collect();
        let model = lands(&outputs);
        // Four of a color survive one tap of each color: the class search
        // confirms no better color-order tiebreak keeps all five and stops.
        let kept = ["WWWW", "UUUU", "BBBB", "RRRR", "GGGG"];
        let (choice, searched) = choose(&model, "5", &[], Some(hand(&kept)));
        assert_eq!((choice.checks, searched, choice.exhausted), (412, 0, false));
        assert_eq!(choice.taps, [0, 1, 2, 3, 4]);
        // Five of every color but white: the preferred payment (all five Plains)
        // keeps them all at WitnessAtBound without entering the class search.
        let whole = ["UUUUU", "BBBBB", "RRRRR", "GGGGG"];
        let (choice, searched) = choose(&model, "5", &[], Some(hand(&whole)));
        assert_eq!(choice.taps, [0, 5, 10, 15, 20]);
        assert_eq!(choice.stage, Stage::WitnessAtBound);
        assert_eq!((searched, choice.exhausted), (0, false));
        assert!(choice.checks <= ceiling(5, 25, whole.len()));
        // Thirty Forests have one payment up to identity.
        let (choice, _) = choose(&lands(&["G"; 30]), "7", &[], Some(hand(&["G"])));
        assert_eq!((choice.checks, choice.followups), (2, 1));
        assert_eq!(choice.taps, (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn smart_tap_bounds_doubled_lands_that_float_mana() {
        // Heartbeat of Spring: twelve doubled Forests and Mountains pay {5}
        // with one mana floating, so every candidate also reads the pools its
        // spending can leave.
        let outputs: Vec<&str> = (0..24).map(|index| ["GG", "RR"][index % 2]).collect();
        let model = lands(&outputs);
        let followups: Vec<String> = (17..=22)
            .flat_map(|red| ["R".repeat(red), "G".repeat(red)])
            .collect();
        let followups: Vec<&str> = followups.iter().map(String::as_str).collect();
        let (choice, searched) = choose(&model, "5", &[], Some(hand(&followups)));
        assert_eq!(searched, 0);
        assert!(choice.checks <= ceiling(3, 24, followups.len()));
        assert_eq!((choice.checks, choice.exhausted), (233, false));
        assert_eq!(choice.taps, [0, 1, 3]);
    }

    #[test]
    fn smart_tap_bounds_a_full_list_of_follow_ups_and_abilities() {
        // Sixty-four follow-ups, forty-four of them abilities and half of
        // those tapping a land of their own, on twenty lands of four outputs.
        let outputs: Vec<&str> = (0..20)
            .map(|index| ["W", "U", "R", "G"][index % 4])
            .collect();
        let model = lands(&outputs);
        let colors = ["W", "U", "R", "G"];
        let followups: Vec<ManaCost> = (0..64)
            .map(|index| {
                let color = colors[index % 4];
                ManaCost::parse(&format!("{}{}", index / 4, color.repeat(1 + index % 3)))
            })
            .collect();
        let probe = PaymentProbe {
            hand: (1 << 20) - 1,
            instant: 0b1010,
            tapping: (0..64)
                .map(|index| (index >= 20 && index % 2 == 0).then_some(index % 20))
                .collect(),
            followups,
        };
        let (choice, searched) = choose(&model, "8", &[], Some(probe));
        assert_eq!(searched, 0);
        assert_eq!(choice.followups, 64);
        assert!(choice.checks <= ceiling(8, 20, 64));
        assert_eq!((choice.checks, choice.exhausted), (1207, true));
        assert_eq!(choice.taps.len(), 8);
    }

    #[test]
    fn smart_tap_bounds_saved_obligations_to_one_search_per_witness_tap() {
        // Twelve Mountains ahead of twelve Forests: the witness for {G} taps
        // thirteen sources, and the saved {R}{R} is a search per pruned tap.
        let outputs: Vec<&str> = (0..24)
            .map(|index| if index < 12 { "R" } else { "G" })
            .collect();
        let model = lands(&outputs);
        let (choice, searched) = choose(&model, "G", &[pay("RR")], None);
        // Every pruned Mountain is untapped again for the saved cost.
        assert_eq!(choice.taps, [12]);
        assert_eq!((choice.checks, choice.followups), (0, 0));
        assert_eq!(choice.searches, 13);
        assert!(searched <= 13, "{searched}");
    }

    #[test]
    fn smart_tap_never_searches_a_board_outside_the_direct_class() {
        // Modal sources, a filter with a mana cost, a life cost, a counted
        // tap and waterbend sources put every `SourcePolicy::All` question on
        // this board in the search. The choice asks none.
        let mut model = lands(&["G", "R", "G", "R", "U", "U"]);
        let modal = || tapping_ability(vec![Mana::parse("G"), Mana::parse("R")]);
        for index in 6..12 {
            std::sync::Arc::make_mut(&mut model.sources).push(source(index, None, vec![modal()]));
        }
        std::sync::Arc::make_mut(&mut model.sources).push(source(
            12,
            None,
            vec![ManaActivation {
                facts: Default::default(),
                cost: ManaCost::parse("1"),
                life_cost: 1,
                ..tapping_ability(vec![Mana::parse("UU")])
            }],
        ));
        std::sync::Arc::make_mut(&mut model.sources).push(source(
            13,
            None,
            vec![ManaActivation {
                facts: Default::default(),
                tap_source: false,
                chosen: Some(ChosenObjects {
                    how: crate::state::payment::How::Tapped,
                    remaining: 2,
                    candidates: (6..12).map(PermanentId).collect::<Vec<_>>().into(),
                }),
                ..tapping_ability(vec![Mana::parse("RRR")])
            }],
        ));
        for index in 14..18 {
            let mut creature = source(index, None, Vec::new());
            creature.waterbend = true;
            std::sync::Arc::make_mut(&mut model.sources).push(creature);
        }
        assert!(model.direct(&[pay("1G")], SourcePolicy::All).is_none());
        let followups = ["RR", "UU", "3", "RRR"];
        let (choice, searched) = choose(&model, "1G", &[], Some(hand(&followups)));
        assert_eq!((choice.searches, searched), (0, 0));
        // Both Forests keep the Mountains for {R}{R}.
        assert_eq!(choice.taps, [0, 2]);
        assert!(choice.checks <= ceiling(2, 18, followups.len()));
        assert_eq!((choice.checks, choice.exhausted), (43, false));
        // With a saved obligation the same board prunes only.
        let (choice, searched) = choose(&model, "1G", &[pay("RR")], None);
        assert_eq!(choice.taps, [0, 1]);
        assert_eq!((choice.searches, searched), (0, 0));
    }
}
