//! PaymentModel checks whether a sequence of costs can be paid and builds a
//! witness when execution needs one. Independent taps match owed pips and
//! counted costs, with exact search for shapes the match cannot settle. When
//! one step changes the rules for another, the search runs native transitions.
//!
//! Game executes production and spending through explicit decisions. Exact
//! game states share unreserved sources across payment queries. The bounded
//! PaymentCache retains pure witnesses and debug builds recompute each hit.

mod autotapper;
mod coupled;
mod help;
mod interchangeable;
mod matcher;
mod preview;
mod profile;
use super::ability_coverage::{AbilityKind, CoverageKey};
use crate::cards::content_pack::default_content_pack;
pub(crate) use autotapper::{choose_fixed_taps, PaymentProbe, Reluctance, FOLLOWUPS};
use coupled::{CoupledPayment, HelpedCost, PaymentCandidate};
use matcher::{CountedTaps, Demand, SupplyIndex};
pub use preview::PaymentPreview;
use profile::ActivationFacts;
pub(super) use profile::{keywords_payment_inert, BoardArithmeticProfile};
use smallvec::SmallVec;

use crate::state::player::{ManaFloats, ManaPayment};
use std::{
    borrow::{Borrow, Cow},
    cell::{LazyCell, RefCell},
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{Arc, OnceLock},
};

use crate::{
    agent::action::{Action, ActionSpace, AgentError},
    flow::{
        decision::{
            Decision, EffectFrame, FrameCompletion, ManaProduction, ManaUpfrontActivation,
            PendingManaBonus, PendingManaOutput, SpendCompletion, SuspendedResolution,
            TappedForMana,
        },
        game::{ActivationSource, Game, PendingChoice},
        knowledge::Announcement,
        payment::{
            CostComponent, CostPermissionContext, CostPip, GraveyardExile, Help, LifeCost,
            LifePayment, Operation, Payment, RetainedHelpTaps, TappedReturn,
        },
        proposed_event::{CounterProvenance, EventBinding, EventCause, ProposedEvent},
        statics::{Asker, Characteristics, LayerBoard},
        turn::StepKind,
    },
    state::{
        ability::{
            DelayedEvent, Effect, EffectValue, ManaTypeSource, ObjectSelector, PaymentCost,
            PlayerSelector,
        },
        card::{
            mana_output_choices, ActivatedAbilityDefinition, ActivationZone, EffectiveActivation,
            ReplacementEffect, SacrificeCost, TapCost, TriggeredManaOutput,
        },
        game_object::{ObjectId, PermanentId, PlayerId},
        mana::{
            Color, EmptyDisposition, Mana, ManaClass, ManaCost, ManaExpiry, ManaPool,
            ManaRestriction, ManaSpendChoice, ManaTypeSet, SpellSnapshot, SpendOrder,
            SpendingContext,
        },
        payment::{How, ManaOrigin, PaymentReceipt, SpentMana, Toward},
        permanent::{CounterKind, ValueChoice},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

/// The types present in `mana`, restricted or not (CR 106.1b).
fn mana_types_of(mana: &Mana) -> ManaTypeSet {
    let mut types = ManaTypeSet::EMPTY;
    for (_, amounts) in mana.amounts_by_class() {
        for (index, &amount) in amounts.iter().enumerate() {
            if amount > 0 {
                types.insert(ManaTypeSet::bit(index));
            }
        }
    }
    types
}

/// Whether a mana suffix has no effect during mana payment: empty, a
/// reflexive trigger (CR 603.12), or a delayed trigger other than
/// `TappedForMana`. Those only register a waiting trigger (CR 603.3).
pub(super) fn is_payment_inert_mana_suffix(suffix: &[Effect]) -> bool {
    suffix.is_empty()
        || matches!(suffix, [Effect::WhenYouDo { .. }])
        || matches!(
            suffix,
            [Effect::CreateDelayedTrigger { event, .. }]
                if !matches!(event, DelayedEvent::Whenever(condition) if condition.mana_tap().is_some())
        )
}

/// Fast deterministic non-cryptographic hasher for internal per-plan search
/// tables (`PaymentSearch::visited`, `PurposeSupply::allows`,
/// `PurposeProjection`), avoiding SipHash-1-3 compression overhead.
#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_word(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u64::from(u32::from_ne_bytes(bytes[..4].try_into().unwrap()));
            self.add_word(word);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u64::from(u16::from_ne_bytes(bytes[..2].try_into().unwrap()));
            self.add_word(word);
            bytes = &bytes[2..];
        }
        if let Some(&byte) = bytes.first() {
            self.add_word(u64::from(byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;
type FastHashSet<T> = std::collections::HashSet<T, FastBuildHasher>;
type FastHashMap<K, V> = std::collections::HashMap<K, V, FastBuildHasher>;

/// Bitset of which reachable `SpendingContext`s allow a `ManaRestriction`.
/// Inline `u64` covers up to 64 distinct reachable purposes without heap work;
/// `Wide` handles larger sets with no upper cap.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PurposeMask {
    Inline(u64),
    Wide(Vec<u64>),
}

impl PurposeMask {
    fn of(restriction: &ManaRestriction, purposes: &[SpendingContext]) -> Self {
        if purposes.len() <= 64 {
            let mut bits = 0_u64;
            for (index, purpose) in purposes.iter().enumerate() {
                if restriction.allows(purpose) {
                    bits |= 1_u64 << index;
                }
            }
            Self::Inline(bits)
        } else {
            let mut words = vec![0_u64; purposes.len().div_ceil(64)];
            for (index, purpose) in purposes.iter().enumerate() {
                if restriction.allows(purpose) {
                    words[index / 64] |= 1_u64 << (index % 64);
                }
            }
            Self::Wide(words)
        }
    }

    fn is_all(&self, count: usize) -> bool {
        match self {
            Self::Inline(bits) => {
                let all = if count >= 64 {
                    u64::MAX
                } else {
                    (1_u64 << count) - 1
                };
                *bits == all
            }
            Self::Wide(words) => {
                let full = count / 64;
                let rem = count % 64;
                words[..full].iter().all(|&word| word == u64::MAX)
                    && (rem == 0 || words[full] == (1_u64 << rem) - 1)
            }
        }
    }
}

/// Non-ordinary restricted classes on a feasibility-only `ProjectedMana`.
/// `ManaExpiry` and `SpendEffect` are stripped in feasibility search, so
/// unrestricted classes merge directly into `ProjectedMana.mana`. Inline
/// single-class storage avoids per-mode `Box` allocations for uniform
/// restricted sources such as `Secluded Courtyard` and `Hermitic Herbalist`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
enum ProjectedClasses {
    #[default]
    None,
    One(PurposeMask, [u8; 6]),
    Many(Box<[(PurposeMask, [u8; 6])]>),
}

/// Canonical `Mana` projected onto reachable spending purposes for pure
/// feasibility search (`PaymentSearch`). Unrestricted non-ordinary classes
/// (differing only in `ManaExpiry` or `SpendEffect`) and restrictions that
/// admit every reachable purpose merge into `mana`; remaining restrictions
/// merge by `PurposeMask`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct ProjectedMana {
    mana: [u8; 6],
    classes: ProjectedClasses,
}

/// Immutable choice list with a precomputed hash digest so search states,
/// obligations and projected outputs compare and hash in O(1).
#[derive(Debug)]
struct Choices<T>(Arc<ChoicesInner<T>>);

#[derive(Debug)]
struct ChoicesInner<T> {
    modes: Vec<T>,
    digest: u64,
}

impl<T> Clone for Choices<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: std::hash::Hash> From<Vec<T>> for Choices<T> {
    fn from(modes: Vec<T>) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = FastHasher::default();
        modes.hash(&mut hasher);
        Self(Arc::new(ChoicesInner {
            modes,
            digest: hasher.finish(),
        }))
    }
}

impl<T> std::ops::Deref for Choices<T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        &self.0.modes
    }
}

impl<T: PartialEq> PartialEq for Choices<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.digest == other.0.digest && self.0.modes == other.0.modes)
    }
}

impl<T: Eq> Eq for Choices<T> {}

impl<T> std::hash::Hash for Choices<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.digest);
    }
}

type ManaChoices = Choices<Mana>;
type ProjectedChoices = Choices<ProjectedMana>;

/// Projects `ManaRestriction`s onto the finite set of `SpendingContext`s
/// reachable in a payment query (pending obligations plus nonzero-cost mana
/// abilities), interning projected output choice lists so identically-usable
/// restricted sources compare in O(1).
struct PurposeProjection {
    purposes: Vec<SpendingContext>,
    masks: FastHashMap<ManaRestriction, PurposeMask>,
    choices: FastHashMap<ManaChoices, ProjectedChoices>,
    interned: FastHashSet<ProjectedChoices>,
}

impl PurposeProjection {
    fn for_model(
        model: &PaymentModel,
        obligations: &[Obligation],
        extra: &[SpendingContext],
    ) -> Self {
        let mut purposes = Vec::new();
        let mut push = |purpose: &SpendingContext| {
            if !purposes.contains(purpose) {
                purposes.push(purpose.clone());
            }
        };
        for purpose in extra {
            push(purpose);
        }
        for obligation in obligations {
            let cost = match obligation {
                Obligation::Pay { cost, .. } => cost,
                Obligation::Helped(helped) => &helped.cost,
                _ => continue,
            };
            if cost.mana_value > 0 {
                push(&cost.purpose);
            }
        }
        for source in model.sources.iter() {
            for ability in &source.abilities {
                if ability.cost.mana_value > 0 {
                    push(&ability.cost.purpose);
                }
            }
        }
        Self {
            purposes,
            masks: FastHashMap::default(),
            choices: FastHashMap::default(),
            interned: FastHashSet::default(),
        }
    }

    fn mask(&mut self, restriction: &ManaRestriction) -> PurposeMask {
        if let Some(mask) = self.masks.get(restriction) {
            return mask.clone();
        }
        let mask = PurposeMask::of(restriction, &self.purposes);
        self.masks.insert(restriction.clone(), mask.clone());
        mask
    }

    /// The restriction's bitset when it actually excludes at least one
    /// reachable spending purpose; `None` when `class` can spend everywhere
    /// in this query and therefore merges into ordinary `ProjectedMana.mana`.
    fn effective_mask(&mut self, class: &ManaClass) -> Option<PurposeMask> {
        let restriction = class.restriction.as_ref()?;
        let mask = self.mask(restriction);
        (!mask.is_all(self.purposes.len())).then_some(mask)
    }

    /// The single shared `ManaClass` when every mode carries exactly one class
    /// and all modes share it (e.g. restricted five-color lands).
    fn uniform_class(modes: &[Mana]) -> Option<&ManaClass> {
        let first = modes.first()?;
        let [(class, _)] = first.classes() else {
            return None;
        };
        modes[1..]
            .iter()
            .all(|m| matches!(m.classes(), [(other, _)] if other == class))
            .then_some(class)
    }

    fn project_mana(&mut self, mana: &Mana) -> ProjectedMana {
        let mut plain = mana.mana;
        let raw_classes = mana.classes();
        if raw_classes.is_empty() {
            return ProjectedMana {
                mana: plain,
                classes: ProjectedClasses::None,
            };
        }
        if let [(class, amounts)] = raw_classes {
            let classes = match self.effective_mask(class) {
                Some(mask) => ProjectedClasses::One(mask, *amounts),
                None => {
                    add_amounts(&mut plain, amounts);
                    ProjectedClasses::None
                }
            };
            return ProjectedMana {
                mana: plain,
                classes,
            };
        }
        let mut classes: Vec<(PurposeMask, [u8; 6])> = Vec::new();
        for (class, amounts) in raw_classes {
            let Some(mask) = self.effective_mask(class) else {
                add_amounts(&mut plain, amounts);
                continue;
            };
            match classes.binary_search_by(|(existing, _)| existing.cmp(&mask)) {
                Ok(index) => add_amounts(&mut classes[index].1, amounts),
                Err(index) => classes.insert(index, (mask, *amounts)),
            }
        }
        let classes = match classes.len() {
            0 => ProjectedClasses::None,
            1 => {
                let (mask, amounts) = classes.pop().unwrap();
                ProjectedClasses::One(mask, amounts)
            }
            _ => ProjectedClasses::Many(classes.into_boxed_slice()),
        };
        ProjectedMana {
            mana: plain,
            classes,
        }
    }

    fn project_choices(&mut self, raw: &ManaChoices) -> ProjectedChoices {
        if let Some(cached) = self.choices.get(raw) {
            return cached.clone();
        }
        let modes: Vec<ProjectedMana> = if let Some(uniform) = Self::uniform_class(raw) {
            match self.effective_mask(uniform) {
                Some(mask) => raw
                    .iter()
                    .map(|m| ProjectedMana {
                        mana: m.mana,
                        classes: ProjectedClasses::One(mask.clone(), m.classes()[0].1),
                    })
                    .collect(),
                None => raw
                    .iter()
                    .map(|m| {
                        let mut plain = m.mana;
                        add_amounts(&mut plain, &m.classes()[0].1);
                        ProjectedMana {
                            mana: plain,
                            classes: ProjectedClasses::None,
                        }
                    })
                    .collect(),
            }
        } else {
            raw.iter().map(|m| self.project_mana(m)).collect()
        };
        let candidate = ProjectedChoices::from(modes);
        let interned = if let Some(existing) = self.interned.get(&candidate) {
            existing.clone()
        } else {
            self.interned.insert(candidate.clone());
            candidate
        };
        self.choices.insert(raw.clone(), interned.clone());
        interned
    }

    /// Whether two sources have identical feasibility behavior, lazily
    /// constructing or borrowing a `PurposeProjection` only when non-ordinary
    /// outputs differ in raw representation (excluding `untapped`, which
    /// search canonicalizes in `PaymentResources`). `ManaExpiry` and
    /// `SpendEffect` never affect payment feasibility, so both `PaymentSearch`
    /// and `SourceClassCache` project through this single check.
    fn sources_equivalent<'a>(
        projection: impl FnOnce() -> Option<&'a mut PurposeProjection>,
        a: &ManaSource,
        b: &ManaSource,
        candidates: &[&Arc<Vec<PermanentId>>],
    ) -> bool {
        if a.waterbend != b.waterbend
            || a.keyword != b.keyword
            || a.convoke_colors != b.convoke_colors
            || a.owed != b.owed
            || a.abilities.len() != b.abilities.len()
            || !candidates
                .iter()
                .all(|set| set.contains(&a.permanent) == set.contains(&b.permanent))
        {
            return false;
        }
        let mut fixed_pair = None;
        if a.fixed != b.fixed {
            let (Some(af), Some(bf)) = (&a.fixed, &b.fixed) else {
                return false;
            };
            if !mana_has_classes(af) && !mana_has_classes(bf) {
                return false;
            }
            fixed_pair = Some((af, bf));
        }
        let mut need_ability_proj = false;
        for (x, y) in a.abilities.iter().zip(&b.abilities) {
            if x.tap_source != y.tap_source
                || x.chosen != y.chosen
                || x.limited != y.limited
                || x.source_departure != y.source_departure
                || x.counter_cost != y.counter_cost
                || x.life_cost != y.life_cost
                || x.life_delta != y.life_delta
                || x.graveyard_exile != y.graveyard_exile
                || !((x.cost.mana_value == 0 && y.cost.mana_value == 0) || x.cost == y.cost)
                || x.outputs.len() != y.outputs.len()
            {
                return false;
            }
            if x.outputs != y.outputs {
                if !x.outputs.iter().any(mana_has_classes)
                    && !y.outputs.iter().any(mana_has_classes)
                {
                    return false;
                }
                need_ability_proj = true;
            }
        }
        if fixed_pair.is_none() && !need_ability_proj {
            return true;
        }
        let Some(proj) = projection() else {
            return false;
        };
        if let Some((af, bf)) = fixed_pair {
            if proj.project_mana(af) != proj.project_mana(bf) {
                return false;
            }
        }
        if need_ability_proj {
            for (x, y) in a.abilities.iter().zip(&b.abilities) {
                if x.outputs != y.outputs
                    && proj.project_choices(&x.outputs) != proj.project_choices(&y.outputs)
                {
                    return false;
                }
            }
        }
        true
    }
}

/// Memoizes a per-source feasibility answer across purpose-equivalent sources,
/// lazily building a `PurposeProjection` only when non-ordinary outputs differ
/// in raw representation. Callers still emit each source's own action.
struct SourceClassCache<'a, V, K = u8> {
    model: &'a PaymentModel<'a>,
    obligations: &'a [Obligation],
    extra: &'a [SpendingContext],
    candidates: Vec<&'a Arc<Vec<PermanentId>>>,
    projection: Option<PurposeProjection>,
    classes: Vec<(usize, K, V)>,
}

impl<'a, V: Copy, K: Copy + Eq> SourceClassCache<'a, V, K> {
    fn new(
        model: &'a PaymentModel<'a>,
        obligations: &'a [Obligation],
        extra: &'a [SpendingContext],
    ) -> Self {
        Self {
            candidates: model.chosen_candidate_sets(
                obligations.iter().filter_map(Obligation::chosen_candidates),
            ),
            model,
            obligations,
            extra,
            projection: None,
            classes: Vec::new(),
        }
    }

    /// Cached value for an equivalent representative, or `None` if
    /// `source_index` starts a new equivalence class.
    fn get(&mut self, source_index: usize, key: K) -> Option<V> {
        self.get_matching(source_index, key, |_, _| true)
    }

    fn get_matching(
        &mut self,
        source_index: usize,
        key: K,
        interchangeable: impl Fn(&ManaSource, &ManaSource) -> bool,
    ) -> Option<V> {
        let source = &self.model.sources[source_index];
        self.classes
            .iter()
            .find(|(rep_index, rep_key, _)| {
                let rep = &self.model.sources[*rep_index];
                rep.untapped == source.untapped
                    && *rep_key == key
                    && PurposeProjection::sources_equivalent(
                        || {
                            Some(self.projection.get_or_insert_with(|| {
                                PurposeProjection::for_model(
                                    self.model,
                                    self.obligations,
                                    self.extra,
                                )
                            }))
                        },
                        rep,
                        source,
                        &self.candidates,
                    )
                    && interchangeable(rep, source)
            })
            .map(|(_, _, value)| *value)
    }

    fn insert(&mut self, source_index: usize, key: K, value: V) {
        self.classes.push((source_index, key, value));
    }
}

fn add_amounts(dst: &mut [u8; 6], src: &[u8; 6]) {
    for (slot, &more) in dst.iter_mut().zip(src) {
        *slot = slot.saturating_add(more);
    }
}

fn mana_has_classes(mana: &Mana) -> bool {
    !mana.classes().is_empty()
}

fn obligation_has_classes(obligation: &Obligation) -> bool {
    matches!(obligation, Obligation::Output { choices, .. } if choices.iter().any(mana_has_classes))
}

fn state_has_classes(state: &PaymentSearchState) -> bool {
    mana_has_classes(&state.pool) || state.obligations.iter().any(obligation_has_classes)
}

fn model_has_classes(model: &PaymentModel) -> bool {
    model.sources.iter().any(|source| {
        source.fixed.as_ref().is_some_and(mana_has_classes)
            || source
                .abilities
                .iter()
                .any(|ability| ability.outputs.iter().any(mana_has_classes))
    })
}

/// What a payment may spend besides mana: life (the payer's actual total can
/// go below zero while paying for a spell) and graveyard cards, counted
/// because exiling any card is interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct CostBudget {
    pub(super) life: i32,
    pub(super) cant_change: bool,
    pub(super) graveyard: u32,
}

impl CostBudget {
    pub(super) fn can_pay(self, amount: u32) -> bool {
        amount <= self.most_payable()
    }

    /// The most life this budget can pay (CR 119.4, 119.8).
    pub(super) fn most_payable(self) -> u32 {
        if self.cant_change {
            0
        } else {
            self.life.max(0) as u32
        }
    }

    fn substitutions(
        self,
        cost: &ManaCost,
        colors: u8,
        owed: u32,
    ) -> impl Iterator<Item = LifePayment> + '_ {
        let can_substitute = (cost.has_phyrexian() || colors != 0)
            && self.can_pay(owed.saturating_add(LifePayment::LIFE));
        can_substitute
            .then_some(cost)
            .into_iter()
            .flat_map(move |cost| LifePayment::candidates(cost, colors))
    }

    fn owed_substitutions(
        self,
        obligations: &[Obligation],
        colors: u8,
    ) -> impl Iterator<Item = LifePayment> + '_ {
        let current = match obligations {
            [Obligation::Pay { cost, .. }, tail @ ..] => {
                let mut life = LifeCost::default();
                for owed in tail {
                    match owed {
                        Obligation::Pay { .. } => {}
                        Obligation::PayLife(cost) => life = life.plus(*cost),
                        Obligation::Output { life_cost, .. } => {
                            life = life.plus(*life_cost);
                            break;
                        }
                        _ => break,
                    }
                }
                Some((cost, life))
            }
            [Obligation::Helped(helped), ..] => Some((&helped.cost, helped.life)),
            _ => None,
        };
        current
            .into_iter()
            .flat_map(move |(cost, owed)| self.substitutions(cost, colors, owed.amount))
    }

    fn exile(self, count: u32) -> Option<Self> {
        Some(Self {
            graveyard: self.graveyard.checked_sub(count)?,
            ..self
        })
    }

    fn pay(self, amount: u32) -> Option<Self> {
        self.can_pay(amount).then(|| Self {
            life: self.life - amount as i32,
            ..self
        })
    }

    fn activate(self, cost: u32, delta: i32) -> Option<Self> {
        let paid = self.pay(cost)?;
        Some(Self {
            life: paid.life.saturating_add(delta),
            ..paid
        })
    }
}

/// "Tap N untapped [predicate] you control" or "Sacrifice [another]
/// [predicate]" on a mana ability or an unpaid obligation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ChosenObjects {
    how: How,
    remaining: usize,
    candidates: Arc<Vec<PermanentId>>,
}

impl ChosenObjects {
    fn can_pay_with(
        &self,
        source: &ManaSource,
        resources: &PaymentResources,
        index: usize,
    ) -> bool {
        resources.present[index]
            && match self.how {
                How::Sacrificed => !source.owed,
                How::Tapped => resources.untapped[index],
                _ => unreachable!("mana object costs tap or sacrifice"),
            }
            && self.candidates.contains(&source.permanent)
    }

    fn after_paying(&self, index: usize, resources: &mut PaymentResources) -> Self {
        match self.how {
            How::Sacrificed => resources.present[index] = false,
            How::Tapped => resources.untapped[index] = false,
            _ => unreachable!("mana object costs tap or sacrifice"),
        }
        Self {
            remaining: self.remaining - 1,
            ..self.clone()
        }
    }
}

/// One finite resource transition model. A source is reserved before its
/// upfront obligation, so filters cannot finance themselves or form seedless
/// cycles. Witnesses retain identities and concrete typed pool remainders.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Obligation<C = ManaChoices> {
    Pay {
        cost: ManaCost,
        taps: Taps,
    },
    /// Native help steps can change each other's eligibility and output.
    Helped(Box<HelpedCost>),
    Output {
        // Alternatives and candidate sets are immutable query payloads. Branches
        // and memo keys share them while keeping their own progress and pool.
        choices: C,
        life_cost: LifeCost,
        life_delta: i32,
    },
    PayLife(LifeCost),
    /// Cards a mana ability exiles from the payer's graveyard.
    Exile(u32),
    /// Distinct permanents a cost taps (untapped ones) or sacrifices.
    Choose(ChosenObjects),
}

impl Obligation {
    /// `cost`, paid only with mana.
    fn mana(cost: ManaCost) -> Self {
        Obligation::Pay {
            cost,
            taps: Taps::None,
        }
    }

    fn mana_and_life(cost: &ManaCost, life: LifeCost) -> Vec<Self> {
        let mut obligations = vec![Self::mana(cost.clone())];
        obligations.extend(Self::life(life));
        obligations
    }

    fn life(cost: LifeCost) -> Option<Self> {
        (cost.amount > 0).then_some(Self::PayLife(cost))
    }

    /// A `{0}` payment, which every board can make without a source.
    fn owes_nothing(&self) -> bool {
        matches!(self, Self::Pay { cost, .. } if cost.mana_value == 0 && cost.x == 0)
    }
}

impl<C> Obligation<C> {
    fn chosen_candidates(&self) -> Option<&Arc<Vec<PermanentId>>> {
        match self {
            Self::Choose(choice) => Some(&choice.candidates),
            _ => None,
        }
    }

    fn map_choices<D>(&self, f: impl FnOnce(&C) -> D) -> Obligation<D> {
        match self {
            Self::Pay { cost, taps } => Obligation::Pay {
                cost: cost.clone(),
                taps: *taps,
            },
            Self::Helped(_) => unreachable!("pure search receives lowered help tiers"),
            Self::Output {
                choices,
                life_cost,
                life_delta,
            } => Obligation::Output {
                choices: f(choices),
                life_cost: *life_cost,
                life_delta: *life_delta,
            },
            Self::PayLife(amount) => Obligation::PayLife(*amount),
            Self::Exile(count) => Obligation::Exile(*count),
            Self::Choose(choice) => Obligation::Choose(choice.clone()),
        }
    }
}

/// Which untapped artifacts and creatures may pay a `Pay` obligation's
/// generic mana or fixed-color pips by tapping instead of with mana.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Taps {
    /// None: the cost is paid with mana.
    None,
    /// A creature may pay a fixed-color pip matching one of its colors.
    Convoke,
    /// Those the cost's convoke or improvise names (`ManaSource::keyword`).
    Keyword,
    /// Any of them: a waterbend cost (`ManaSource::waterbend`).
    Any,
}

impl Taps {
    fn convoke_pips(self, cost: &ManaCost) -> ManaTypeSet {
        let mut colors = ManaTypeSet::EMPTY;
        if self == Self::Convoke {
            for (color, &pips) in cost.cost[..Color::Colorless as usize].iter().enumerate() {
                if pips > 0 || cost.phyrexian[color] > 0 {
                    colors.insert(ManaTypeSet::bit(color));
                }
            }
        }
        colors
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ManaSource {
    permanent: PermanentId,
    object: ObjectId,
    untapped: bool,
    fixed: Option<Mana>,
    abilities: Vec<ManaActivation>,
    /// An untapped artifact or creature, whose tap can pay {1} of a
    /// waterbend cost.
    waterbend: bool,
    /// Whether the cost being paid lets this tap pay any of its generic
    /// mana (convoke, improvise; `Game::mark_help_taps`).
    keyword: bool,
    convoke_colors: ManaTypeSet,
    /// Owed to a cost that taps it or makes it leave, so no mana ability may
    /// sacrifice it (CR 601.2h).
    owed: bool,
}

impl ManaSource {
    /// Permanents this source can remove to produce mana.
    fn departures(&self) -> impl Iterator<Item = PermanentId> + '_ {
        self.abilities.iter().flat_map(|ability| {
            let source = ability.source_departure.map(|_| self.permanent);
            let chosen = ability
                .chosen
                .iter()
                .filter(|cost| cost.how == How::Sacrificed)
                .flat_map(|cost| cost.candidates.iter().copied());
            source.into_iter().chain(chosen)
        })
    }

    fn reserve_tap(&mut self) {
        self.untapped = false;
        self.fixed = None;
        self.waterbend = false;
        self.keyword = false;
        self.convoke_colors = ManaTypeSet::EMPTY;
    }

    fn direct_tap(&self, cost: &ManaCost, taps: Taps) -> DirectTap<'_> {
        let output = self.fixed.as_ref().filter(|_| self.untapped);
        DirectTap {
            permanent: self.permanent,
            output,
            mana: output.map_or(0, |output| output.usable_total(cost).into()),
            waterbend: self.untapped && self.pays_by_tap(taps),
        }
    }

    /// Whether this source's own tap can pay part of a cost, `waterbend`
    /// saying whether the cost takes waterbend taps.
    fn pays_tapped(&self, waterbend: bool) -> bool {
        self.untapped
            && (self.fixed.is_some()
                || self.abilities.iter().any(|ability| ability.tap_source)
                || waterbend && self.waterbend
                || self.keyword
                || self.convoke_colors != ManaTypeSet::EMPTY)
    }

    fn same_payment_profile(&self, other: &Self) -> bool {
        self.fixed == other.fixed
            && self.abilities == other.abilities
            && self.waterbend == other.waterbend
            && self.keyword == other.keyword
            && self.convoke_colors == other.convoke_colors
            && self.owed == other.owed
    }

    /// Whether tapping this source may pay {1} of an obligation that `taps`
    /// may pay.
    fn pays_by_tap(&self, taps: Taps) -> bool {
        match taps {
            Taps::None | Taps::Convoke => false,
            Taps::Keyword => self.keyword,
            Taps::Any => self.waterbend,
        }
    }
}

/// One representative output of a useful tap. A determined payment keeps
/// the first members of each interchangeable class in battlefield order so
/// two residual costs can compare counts and spend effects directly.
#[derive(Clone, Copy)]
struct UsefulTap<'a> {
    source: &'a ManaSource,
    output: &'a Mana,
}

/// What one creature's tap takes from the mana that could pay a spell.
pub(super) struct TapUse {
    /// Position of an earlier creature of equal power whose tap takes the same.
    pub like: Option<usize>,
    /// Whether the tap takes no mana.
    pub free: bool,
}

enum PaymentTaps<'a> {
    Determined(Vec<UsefulTap<'a>>),
    Choose(Vec<Action>),
}

#[derive(Clone, Copy, Default)]
struct TapOptions {
    fixed_payable: bool,
    explicit: bool,
    other_choice: bool,
    need_taps: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ManaActivation {
    kind: ManaActivationKind,
    /// An unrestricted-use tap with no other costs, effects or triggered output choice.
    automatic: bool,
    tap_source: bool,
    /// Distinct other permanents the activation taps or sacrifices.
    chosen: Option<ChosenObjects>,
    limited: bool,
    source_departure: Option<How>,
    counter_cost: Option<ManaCounterCost>,
    cost: ManaCost,
    outputs: ManaChoices,
    life_cost: u32,
    life_delta: i32,
    /// Cards the activation exiles from its controller's graveyard.
    graveyard_exile: u32,
    facts: ActivationFacts,
}

/// The permanents a mana ability's tap cost may choose, when it has enough.
fn tapped_by_cost(ability: &ManaActivation) -> Option<&ChosenObjects> {
    ability.chosen.as_ref().filter(|chosen| {
        chosen.how == How::Tapped && chosen.candidates.len() >= chosen.remaining as usize
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ManaActivationKind {
    FixedTap,
    Activated(usize),
}

impl ManaActivationKind {
    fn step(self, permanent: PermanentId) -> PaymentStep {
        match self {
            Self::FixedTap => PaymentStep::Fixed(permanent),
            Self::Activated(index) => PaymentStep::Activate(permanent, index),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ManaCounterCost {
    kind: CounterKind,
    amount: u16,
    available: i32,
}

impl ManaActivation {
    fn obligations(&self) -> Vec<Obligation> {
        let mut obligations = Vec::new();
        if let Some(chosen) = self.chosen.as_ref().filter(|chosen| chosen.remaining > 0) {
            obligations.push(Obligation::Choose(chosen.clone()));
        }
        if self.graveyard_exile > 0 {
            obligations.push(Obligation::Exile(self.graveyard_exile));
        }
        obligations.push(Obligation::mana(self.cost.clone()));
        obligations.push(Obligation::Output {
            choices: self.outputs.clone(),
            life_cost: self.life_cost.into(),
            life_delta: self.life_delta,
        });
        obligations
    }

    fn is_free_tap(&self) -> bool {
        self.tap_source
            && self.cost.mana_value == 0
            && self.chosen.is_none()
            && self.source_departure.is_none()
            && !self.limited
            && self.life_cost == 0
            && self.life_delta == 0
            && self.graveyard_exile == 0
    }

    fn max_net(&self) -> u64 {
        let mana = self
            .cost
            .mana_value
            .saturating_sub(self.cost.phyrexian_pips());
        max_output(&self.outputs).saturating_sub(u64::from(mana))
    }
}

fn max_output(choices: &[Mana]) -> u64 {
    u64::from(choices.iter().map(Mana::total).max().unwrap_or(0))
}

/// Optimistic color upper bound and maximum single-mode usable total over
/// `outputs`, projected onto one spending purpose. Maxima are taken within
/// each allowed class *before* combining classes so two modes with different
/// classes both contribute to the bound.
fn optimistic_supply(
    outputs: &[Mana],
    mut allows: impl FnMut(&ManaClass) -> bool,
) -> ([u8; 6], u64) {
    let mut upper = [0_u8; 6];
    let mut max_usable = 0_u64;
    let mut has_classes = false;
    let single = outputs.len() == 1;
    for output in outputs {
        let mut mode_usable = 0_u64;
        for (amount, more) in upper.iter_mut().zip(output.mana) {
            *amount = (*amount).max(more);
            mode_usable += u64::from(more);
        }
        for (class, amounts) in output.classes() {
            has_classes = true;
            if allows(class) {
                for (amount, &more) in upper.iter_mut().zip(amounts) {
                    mode_usable += u64::from(more);
                    if single {
                        *amount = amount.saturating_add(more);
                    }
                }
            }
        }
        max_usable = max_usable.max(mode_usable);
    }
    if single || !has_classes {
        return (upper, max_usable);
    }
    for (index, output) in outputs.iter().enumerate() {
        for (class, _) in output.classes() {
            if !allows(class)
                || outputs[..index]
                    .iter()
                    .any(|previous| previous.classes().iter().any(|(seen, _)| seen == class))
            {
                continue;
            }
            let mut amounts = [0_u8; 6];
            for mode in &outputs[index..] {
                for (amount, more) in amounts.iter_mut().zip(mode.class_of(class)) {
                    *amount = (*amount).max(more);
                }
            }
            for (amount, more) in upper.iter_mut().zip(amounts) {
                *amount = amount.saturating_add(more);
            }
        }
    }
    (upper, max_usable)
}

/// Reserve incompatible uses, not the whole object. A tapped mana creature
/// can still be sacrificed later, but an announced tap cannot be spent twice.
#[derive(Clone, Copy)]
enum SourceReservation {
    Tapped(PermanentId),
    Owed {
        permanent: PermanentId,
        tap: bool,
        leaves: bool,
    },
}

impl SourceReservation {
    /// `permanent` is tapped for something other than mana.
    fn tap(permanent: PermanentId) -> Self {
        Self::Tapped(permanent)
    }

    /// `permanent` is owed to a cost that taps it or makes it leave. Either
    /// way it cannot also leave to pay another cost.
    fn owed(permanent: PermanentId, tap: bool, leaves: bool) -> Self {
        Self::Owed {
            permanent,
            tap,
            leaves,
        }
    }

    fn permanent(self) -> PermanentId {
        match self {
            Self::Tapped(permanent) | Self::Owed { permanent, .. } => permanent,
        }
    }

    fn taps(self) -> bool {
        matches!(self, Self::Tapped(_) | Self::Owed { tap: true, .. })
    }

    fn leaves(self) -> bool {
        matches!(self, Self::Owed { leaves: true, .. })
    }

    fn sacrifice(self) -> bool {
        matches!(self, Self::Owed { tap: true, .. }) || self.leaves()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "benchmark", derive(serde::Serialize))]
enum PaymentStep {
    Fixed(PermanentId),
    Activate(PermanentId, usize),
    Spend,
    Output(usize),
    Waterbend(PermanentId),
    Convoke(PermanentId),
    /// Select a permanent a cost taps or sacrifices.
    Choose(ObjectId),
    DelveExile(ObjectId),
    PayLife(LifePayment),
}

impl PaymentStep {
    fn action(&self, player: PlayerId) -> Option<Action> {
        match self {
            Self::Fixed(permanent) => Some(Action::TapForMana {
                player,
                permanent: *permanent,
            }),
            Self::Activate(permanent, ability_index) => Some(Action::ActivateAbility {
                player,
                permanent: *permanent,
                ability_index: *ability_index,
            }),
            Self::Choose(object) | Self::DelveExile(object) => Some(Action::SelectCard {
                player,
                object: *object,
            }),
            Self::Output(mode) => Some(Action::ChooseMode {
                player,
                mode: *mode,
            }),
            Self::Waterbend(permanent) => Some(Action::WaterbendTap {
                player,
                permanent: *permanent,
            }),
            Self::PayLife(payment) => Some(payment.action(player)),
            Self::Convoke(_) | Self::Spend => None,
        }
    }
}

/// A source's presence, untapped resource and per-ability limited uses are
/// independent. A tapped source can still pay a sacrifice cost; a repeatable
/// ability can consume other objects without consuming its own source.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PaymentResources {
    present: Vec<bool>,
    untapped: Vec<bool>,
    /// Per-source bitmasks for limited abilities (`ability < 64`). Empty until
    /// the first limited use, so ordinary transitions allocate nothing.
    used_masks: Vec<u64>,
}

impl std::hash::Hash for PaymentResources {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        fn hash_bits<H: std::hash::Hasher>(bits: &[bool], state: &mut H) {
            state.write_usize(bits.len());
            for chunk in bits.chunks(64) {
                let mut word = 0_u64;
                for (bit, &flag) in chunk.iter().enumerate() {
                    word |= u64::from(flag) << bit;
                }
                state.write_u64(word);
            }
        }
        hash_bits(&self.present, state);
        hash_bits(&self.untapped, state);
        state.write_usize(self.used_masks.len());
        for &mask in &self.used_masks {
            state.write_u64(mask);
        }
    }
}

impl PaymentResources {
    #[inline]
    fn used_mask(&self, source: usize) -> u64 {
        self.used_masks.get(source).copied().unwrap_or(0)
    }

    #[inline]
    fn is_used(&self, source: usize, ability: usize) -> bool {
        self.used_masks.get(source).is_some_and(|&mask| {
            assert!(ability < 64, "source has >= 64 activated mana abilities");
            mask & (1_u64 << ability) != 0
        })
    }

    #[inline]
    fn source_state(&self, index: usize) -> (bool, bool, u64) {
        (
            self.present[index],
            self.untapped[index],
            self.used_mask(index),
        )
    }

    /// Allocation-free O(1) total order over one source's resource state for
    /// canonicalizing interchangeable sources.
    #[inline]
    fn cmp_source(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.source_state(a).cmp(&self.source_state(b))
    }

    fn use_ability(&mut self, source: usize, ability: usize) {
        assert!(ability < 64, "source has >= 64 activated mana abilities");
        if self.used_masks.is_empty() {
            self.used_masks.resize(self.present.len(), 0);
        }
        self.used_masks[source] |= 1_u64 << ability;
    }
}

/// Source contributions still needed after pooled mana and pending outputs.
struct PaymentDemand {
    purposes: Vec<usize>,
    usable_needed: u64,
    net_needed: u64,
    convoke_pips: ManaTypeSet,
}

#[derive(Default)]
struct OutputSupply {
    upper: [u8; 6],
    max_usable: u64,
    max_net: u64,
}

impl OutputSupply {
    fn units(&self) -> (u64, u64) {
        (self.max_usable, self.max_net)
    }
}

struct SourceSupply {
    fixed: OutputSupply,
    abilities: std::ops::Range<usize>,
}

/// Per-`SpendingContext` supply memo for one `PaymentSearch`: caches
/// `ManaRestriction::allows` and each immutable source/ability's optimistic
/// color and usable-total bounds.
struct PurposeSupply {
    purpose: SpendingContext,
    allows: FastHashMap<ManaRestriction, bool>,
    sources: Vec<SourceSupply>,
    abilities: Vec<OutputSupply>,
}

impl PurposeSupply {
    fn allows(&mut self, class: &ManaClass) -> bool {
        let Some(restriction) = &class.restriction else {
            return true;
        };
        if let Some(&allowed) = self.allows.get(restriction) {
            return allowed;
        }
        let allowed = restriction.allows(&self.purpose);
        self.allows.insert(restriction.clone(), allowed);
        allowed
    }

    fn allows_cached(&self, class: &ManaClass) -> bool {
        class.restriction.as_ref().is_none_or(|restriction| {
            self.allows
                .get(restriction)
                .copied()
                .unwrap_or_else(|| restriction.allows(&self.purpose))
        })
    }

    fn abilities_of(&self, source: usize) -> &[OutputSupply] {
        &self.abilities[self.sources[source].abilities.clone()]
    }

    fn output_supply(&mut self, outputs: &[Mana], max_net: u64) -> OutputSupply {
        let (upper, max_usable) = optimistic_supply(outputs, |class| self.allows(class));
        OutputSupply {
            upper,
            max_usable,
            max_net,
        }
    }

    fn build(model: &PaymentModel, purpose: &SpendingContext) -> Self {
        let mut supply = Self {
            purpose: purpose.clone(),
            allows: FastHashMap::default(),
            sources: Vec::with_capacity(model.sources.len()),
            abilities: Vec::new(),
        };
        for source in model.sources.iter() {
            let fixed = source
                .fixed
                .as_ref()
                .map(|mana| {
                    supply.output_supply(std::slice::from_ref(mana), u64::from(mana.total()))
                })
                .unwrap_or_default();
            let start = supply.abilities.len();
            for ability in &source.abilities {
                let output = supply.output_supply(&ability.outputs, ability.max_net());
                supply.abilities.push(output);
            }
            supply.sources.push(SourceSupply {
                fixed,
                abilities: start..supply.abilities.len(),
            });
        }
        supply
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct SearchState<M = Mana, C = ManaChoices> {
    resources: PaymentResources,
    pool: M,
    life: CostBudget,
    obligations: Vec<Obligation<C>>,
    /// Fixed-source budget until the first Spend, or zero after a spend starts.
    prefix: Option<usize>,
}

type PaymentSearchState = SearchState;

type ProjectedSearchState = SearchState<ProjectedMana, ProjectedChoices>;

impl PaymentSearchState {
    fn with_resources(&self, resources: PaymentResources) -> Self {
        Self {
            resources,
            pool: self.pool.clone(),
            life: self.life,
            obligations: self.obligations.clone(),
            prefix: self.prefix,
        }
    }
}

/// Equivalence and purpose-projection state allocated only once a search
/// grows past `PaymentSearch::GROWTH`, keeping ordinary small searches small
/// on the stack and free of extra table setup/teardown.
///
/// While `projection` is `Some` (any non-ordinary `ManaClass` present), every
/// visited state routes into `projected_visited` so unrestricted classed mana
/// collapses with ordinary mana; otherwise states stay in `PaymentSearch::visited`.
struct SearchEquivalence {
    groups: Vec<Vec<usize>>,
    /// Equivalence group index per source (`u32::MAX` for singletons).
    source_group: Vec<u32>,
    projection: Option<PurposeProjection>,
    projected_visited: FastHashSet<ProjectedSearchState>,
    order_buf: Vec<usize>,
}

impl SearchEquivalence {
    /// Whether an earlier sibling in the same equivalence group with identical
    /// resource state was already tried and failed in the current ascending
    /// source loop. Preserves the first concrete witness in source order
    /// because `prev < index` is always tried first.
    #[inline]
    fn has_tried_sibling(&self, resources: &PaymentResources, index: usize) -> bool {
        let Some(&group_id) = self.source_group.get(index) else {
            return false;
        };
        if group_id == u32::MAX {
            return false;
        }
        let target = resources.source_state(index);
        self.groups[group_id as usize]
            .iter()
            .take_while(|&&prev| prev < index)
            .any(|&prev| resources.source_state(prev) == target)
    }

    /// Sort interchangeable source groups in `resources`. Returns `None` when
    /// every group is already in non-decreasing order so the caller avoids
    /// cloning the state.
    fn canonical_resources(&mut self, resources: &PaymentResources) -> Option<PaymentResources> {
        let mut permuted: Option<PaymentResources> = None;
        let has_masks = !resources.used_masks.is_empty();
        for group in &self.groups {
            // Source-order success usually consumes an already sorted prefix.
            // Permute only for branches that need one.
            if group
                .windows(2)
                .all(|pair| resources.cmp_source(pair[0], pair[1]) != std::cmp::Ordering::Greater)
            {
                continue;
            }
            self.order_buf.clear();
            self.order_buf.extend_from_slice(group);
            self.order_buf
                .sort_unstable_by(|&a, &b| resources.cmp_source(a, b));
            let dst = permuted.get_or_insert_with(|| resources.clone());
            for (&to, &from) in group.iter().zip(self.order_buf.iter()) {
                dst.present[to] = resources.present[from];
                dst.untapped[to] = resources.untapped[from];
                if has_masks {
                    dst.used_masks[to] = resources.used_masks[from];
                }
            }
        }
        permuted
    }

    /// Insert `state` into `projected_visited` when feasibility projection is
    /// active (any non-ordinary `ManaClass` present in the query). Routes every
    /// state while active so unrestricted classed mana collapses with ordinary
    /// mana into one table; returns `None` when projection is inactive so
    /// ordinary-only searches stay in exact `visited`.
    fn insert_projected(&mut self, state: &PaymentSearchState) -> Option<bool> {
        if self.projection.is_none() {
            return None;
        }
        let resources = self
            .canonical_resources(&state.resources)
            .unwrap_or_else(|| state.resources.clone());
        let projection = self.projection.as_mut().unwrap();
        let pool = projection.project_mana(&state.pool);
        let obligations = state
            .obligations
            .iter()
            .map(|obligation| obligation.map_choices(|c| projection.project_choices(c)))
            .collect();
        Some(self.projected_visited.insert(ProjectedSearchState {
            resources,
            pool,
            life: state.life,
            obligations,
            prefix: state.prefix,
        }))
    }
}

/// Live branch state held during `witness`: shared in `Arc` when inserted
/// unmodified into `PaymentSearch::visited`, and kept unboxed on the stack when
/// resources are permuted or projected into `SearchEquivalence::projected_visited`.
enum LiveState {
    Owned(PaymentSearchState),
    Shared(Arc<PaymentSearchState>),
}

impl std::ops::Deref for LiveState {
    type Target = PaymentSearchState;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(state) => state,
            Self::Shared(state) => state,
        }
    }
}

/// Which transitions may be automatic at the caller's current boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourcePolicy {
    All,
    ManaOnly,
    FixedOnly,
    AutomaticPrefix,
}

impl SourcePolicy {
    fn allows_activations(self) -> bool {
        matches!(self, Self::All | Self::ManaOnly)
    }

    fn allows_life(self) -> bool {
        matches!(self, Self::All | Self::AutomaticPrefix)
    }
}

/// Memoize feasibility modulo interchangeable resources, but never rewrite the
/// live state or a returned witness. The first concrete DFS path still wins.
///
/// Ordinary plans expand a handful of states, so a search starts with exact
/// identity keys and only the root's color-set check. Once it has expanded
/// `GROWTH` states it classifies the interchangeable sources once (projecting
/// `ManaRestriction`s onto the reachable `SpendingContext`s), re-keys what it
/// visited and from then on canonicalizes every key and applies the color-set
/// bound to every state. Both protections only reject states with no witness,
/// so when they start does not change the path returned.
#[derive(Default)]
struct PaymentSearch {
    /// Chosen-object sets of the root obligations; with the abilities' own sets
    /// they decide which sources are interchangeable.
    root_chosen: Vec<Arc<Vec<PermanentId>>>,
    /// Exact visited states (all states before `GROWTH`, and restriction-free
    /// canonical states after `GROWTH`).
    visited: FastHashSet<Arc<PaymentSearchState>>,
    /// Allocated once the search reaches `GROWTH`.
    equivalence: Option<Box<SearchEquivalence>>,
    /// Per-purpose supply and restriction-allowance memos for this search.
    /// Populated on the first branching state before any nonzero `Pay` pops,
    /// so it already holds every root nonzero spending context at `GROWTH`.
    purposes: Vec<PurposeSupply>,
    #[cfg(test)]
    max_states: Option<usize>,
    /// Reference search for tests: skip the color-set bound.
    #[cfg(test)]
    total_bound_only: bool,
    #[cfg(test)]
    gross_bound_only: bool,
}

impl PaymentSearch {
    /// Visited states after which a search pays for source classes and the
    /// per-state color-set bound.
    const GROWTH: usize = 16;

    fn new(obligations: &[Obligation]) -> Self {
        Self {
            root_chosen: obligations
                .iter()
                .filter_map(Obligation::chosen_candidates)
                .cloned()
                .collect(),
            ..Default::default()
        }
    }

    #[cfg(test)]
    fn identity_only(gross_bound_only: bool, max_states: usize) -> Self {
        Self {
            equivalence: Some(Box::new(SearchEquivalence {
                groups: Vec::new(),
                source_group: Vec::new(),
                projection: None,
                projected_visited: FastHashSet::default(),
                order_buf: Vec::new(),
            })),
            gross_bound_only,
            max_states: Some(max_states),
            ..Default::default()
        }
    }

    #[cfg(test)]
    fn visited_len(&self) -> usize {
        self.visited.len()
            + self
                .equivalence
                .as_deref()
                .map_or(0, |eq| eq.projected_visited.len())
    }

    fn visited_is_empty(&self) -> bool {
        self.visited.is_empty()
            && self
                .equivalence
                .as_deref()
                .is_none_or(|eq| eq.projected_visited.is_empty())
    }

    fn clear_visited(&mut self) {
        self.visited.clear();
        if let Some(eq) = self.equivalence.as_deref_mut() {
            eq.projected_visited.clear();
        }
    }

    /// Whether the color-set bound applies to the state about to be checked:
    /// at the root, and everywhere once the search has grown.
    fn bounds_colors(&self) -> bool {
        self.visited_is_empty() || self.equivalence.is_some()
    }

    #[cfg(test)]
    fn groups(&mut self, model: &PaymentModel) -> Vec<Vec<usize>> {
        self.groups_for(model, &[])
    }

    #[cfg(test)]
    fn groups_for(&mut self, model: &PaymentModel, obligations: &[Obligation]) -> Vec<Vec<usize>> {
        let project = model_has_classes(model) || obligations.iter().any(obligation_has_classes);
        let eq = self.classify_sources(model, obligations, project);
        let groups = eq.groups.clone();
        self.equivalence = Some(Box::new(eq));
        groups
    }

    #[inline]
    fn has_tried_sibling(&self, resources: &PaymentResources, index: usize) -> bool {
        self.equivalence
            .as_deref()
            .is_some_and(|eq| eq.has_tried_sibling(resources, index))
    }

    fn classify_sources(
        &self,
        model: &PaymentModel,
        obligations: &[Obligation],
        project: bool,
    ) -> SearchEquivalence {
        // Membership in every possible counted-tap set is part of identity:
        // equal mana producers need not be equal candidates for a saved cost.
        let candidates = model.chosen_candidate_sets(&self.root_chosen);
        let mut projection = project.then(|| {
            let extra: Vec<SpendingContext> = self
                .purposes
                .iter()
                .map(|entry| entry.purpose.clone())
                .collect();
            PurposeProjection::for_model(model, obligations, &extra)
        });
        // Most boards have few duplicates. Do not allocate a member vector
        // for every singleton just to discard it after classification.
        let mut representatives: Vec<(usize, Option<usize>)> = Vec::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (index, source) in model.sources.iter().enumerate() {
            let equivalent = representatives.iter_mut().find(|(representative, _)| {
                let other = &model.sources[*representative];
                PurposeProjection::sources_equivalent(
                    || projection.as_mut(),
                    source,
                    other,
                    &candidates,
                )
            });
            if let Some((representative, group)) = equivalent {
                let group = group.get_or_insert_with(|| {
                    groups.push(vec![*representative]);
                    groups.len() - 1
                });
                groups[*group].push(index);
            } else {
                representatives.push((index, None));
            }
        }
        let mut source_group = vec![u32::MAX; model.sources.len()];
        for (gid, group) in groups.iter().enumerate() {
            for &index in group {
                source_group[index] = gid as u32;
            }
        }
        SearchEquivalence {
            groups,
            source_group,
            projection,
            projected_visited: FastHashSet::default(),
            order_buf: Vec::new(),
        }
    }

    fn purpose_index(&mut self, model: &PaymentModel, purpose: &SpendingContext) -> usize {
        if let Some(index) = self
            .purposes
            .iter()
            .position(|entry| entry.purpose == *purpose)
        {
            return index;
        }
        self.purposes.push(PurposeSupply::build(model, purpose));
        self.purposes.len() - 1
    }

    fn remaining_demand(
        &mut self,
        model: &PaymentModel,
        state: &PaymentSearchState,
    ) -> PaymentDemand {
        let mut purposes = Vec::new();
        let mut convoke_pips = ManaTypeSet::EMPTY;
        let mut owed = 0_u64;
        for obligation in &state.obligations {
            if let Obligation::Pay { cost, taps } = obligation {
                owed += u64::from(cost.mana_value);
                convoke_pips.insert(taps.convoke_pips(cost));
                if cost.mana_value > 0 {
                    let index = self.purpose_index(model, &cost.purpose);
                    if !purposes.contains(&index) {
                        purposes.push(index);
                    }
                }
            }
        }
        let mut usable_on_hand = self.usable_total(&purposes, &state.pool);
        let mut total_on_hand = u64::from(state.pool.total());
        // Saved outputs contribute in full because their fees are already owed.
        for obligation in &state.obligations {
            if let Obligation::Output { choices, .. } = obligation {
                usable_on_hand += choices
                    .iter()
                    .map(|mana| self.usable_total(&purposes, mana))
                    .max()
                    .unwrap_or(0);
                total_on_hand += max_output(choices);
            }
        }
        let usable_needed = owed.saturating_sub(usable_on_hand);
        // Restricted pool classes can fund filters. Count all of them against
        // the net requirement, and count only new units from the sources.
        let net_needed = owed.saturating_sub(total_on_hand);
        #[cfg(test)]
        let net_needed = if self.gross_bound_only { 0 } else { net_needed };
        PaymentDemand {
            purposes,
            usable_needed,
            net_needed,
            convoke_pips,
        }
    }

    /// Mana by kind that any pending cost in `purpose_indices` could spend,
    /// reading cached restriction allowances.
    fn usable_for(&mut self, purpose_indices: &[usize], mana: &Mana) -> [u64; 6] {
        let mut usable = mana.mana.map(u64::from);
        for (class, amounts) in mana.classes() {
            if purpose_indices
                .iter()
                .any(|&pi| self.purposes[pi].allows(class))
            {
                for (amount, more) in usable.iter_mut().zip(amounts) {
                    *amount += u64::from(*more);
                }
            }
        }
        usable
    }

    fn usable_total(&mut self, purpose_indices: &[usize], mana: &Mana) -> u64 {
        self.usable_for(purpose_indices, mana).iter().sum()
    }

    fn usable_total_cached(&self, purpose_indices: &[usize], mana: &Mana) -> u64 {
        let mut total: u64 = mana.mana.iter().map(|&n| u64::from(n)).sum();
        for (class, amounts) in mana.classes() {
            if purpose_indices
                .iter()
                .any(|&pi| self.purposes[pi].allows_cached(class))
            {
                total += amounts.iter().map(|&n| u64::from(n)).sum::<u64>();
            }
        }
        total
    }

    fn rekey_visited(&mut self) {
        let Some(eq) = self.equivalence.as_deref_mut() else {
            return;
        };
        if eq.groups.is_empty() && eq.projection.is_none() {
            return;
        }
        let exact = std::mem::take(&mut self.visited);
        self.visited.reserve(exact.len() + 1);
        for key in exact {
            if eq.insert_projected(&key).is_some() {
                continue;
            }
            let key = match eq.canonical_resources(&key.resources) {
                Some(resources) => Arc::new(key.with_resources(resources)),
                None => key,
            };
            self.visited.insert(key);
        }
    }

    fn insert(&mut self, model: &PaymentModel, state: PaymentSearchState) -> Option<LiveState> {
        if self.equivalence.is_none() && self.visited.len() >= Self::GROWTH {
            // A visited identity state failed or is being expanded, and so is
            // every state interchangeable with it: its canonical key is one
            // the grouped search would hold too.
            let has_classes = model_has_classes(model)
                || state_has_classes(&state)
                || self.visited.iter().any(|s| state_has_classes(s));
            let eq = self.classify_sources(model, &state.obligations, has_classes);
            self.equivalence = Some(Box::new(eq));
            self.rekey_visited();
        }
        let live = 'insert: {
            if let Some(eq) = self.equivalence.as_deref_mut() {
                if let Some(fresh) = eq.insert_projected(&state) {
                    if !fresh {
                        return None;
                    }
                    break 'insert LiveState::Owned(state);
                }
                if let Some(resources) = eq.canonical_resources(&state.resources) {
                    if !self
                        .visited
                        .insert(Arc::new(state.with_resources(resources)))
                    {
                        return None;
                    }
                    break 'insert LiveState::Owned(state);
                }
            }
            // Once the first table fills, leave room for the exact keys
            // collected before source equivalence is computed.
            let len = self.visited.len();
            if (1..Self::GROWTH).contains(&len) && len == self.visited.capacity() {
                self.visited.reserve(Self::GROWTH - len);
            }
            let shared = Arc::new(state);
            if !self.visited.insert(shared.clone()) {
                return None;
            }
            LiveState::Shared(shared)
        };
        #[cfg(test)]
        if let Some(limit) = self.max_states {
            assert!(
                self.visited_len() <= limit,
                "payment exceeded {limit} states"
            );
        }
        Some(live)
    }
}

/// Exact derived queries, copied by value with a fork and excluded from rules
/// state. Each fork owns its FIFO; immutable entries can share their payload.
/// FIFO bounds retention; equality includes ordered sources and callers,
/// not just board revisions.
#[derive(Clone, Debug, Default)]
pub(crate) struct PaymentCache {
    entries: VecDeque<Arc<CachedPayment>>,
    // Keep unit-test instrumentation within the same inline Game budget.
    #[cfg(test)]
    coupled: Box<CoupledSearchCounts>,
}

#[cfg(test)]
#[derive(Clone, Debug, Default)]
struct CoupledSearchCounts {
    searches: usize,
    states: usize,
    memo_hits: usize,
    source_models: usize,
}

#[cfg(feature = "benchmark")]
impl PaymentCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }
}

#[derive(Debug)]
struct CachedPayment {
    sources: Arc<Vec<ManaSource>>,
    life: CostBudget,
    life_colors: u8,
    pool: Mana,
    obligations: Vec<Obligation>,
    policy: SourcePolicy,
    path: Option<Vec<PaymentStep>>,
}

#[derive(Clone)]
pub(super) struct PaymentModel<'a> {
    scan: Option<&'a ScannedSources>,
    cache: Option<&'a RefCell<PaymentCache>>,
    sources: Arc<Vec<ManaSource>>,
    life: CostBudget,
    life_colors: u8,
    coupled: Option<Box<CoupledPayment<'a>>>,
}

/// Legality at one payment boundary. The model owns life and any
/// reservations already made. This query adds the choices being considered.
#[derive(Clone)]
struct PaymentQuery<'a> {
    pool: &'a Mana,
    obligations: &'a [Obligation],
    policy: SourcePolicy,
    reservations: [Option<SourceReservation>; 2],
    counted: Option<CountedTaps<'a>>,
    pin: Option<PaymentCandidate<PinnedActivation>>,
}

// A live offer already knows its source and ability positions. Keep those
// positions until native search needs the permanent and printed ability IDs.
#[derive(Clone, Copy, Debug)]
struct PinnedActivation {
    source: usize,
    ability: usize,
}

impl<'a> PaymentQuery<'a> {
    fn new(pool: &'a Mana, obligations: &'a [Obligation]) -> Self {
        Self {
            pool,
            obligations,
            policy: SourcePolicy::All,
            reservations: [None; 2],
            counted: None,
            pin: None,
        }
    }

    fn activating(mut self, source: usize, ability: usize) -> Self {
        self.pin = Some(PaymentCandidate::Produce(PinnedActivation {
            source,
            ability,
        }));
        self
    }

    fn with_policy(mut self, policy: SourcePolicy) -> Self {
        self.policy = policy;
        self
    }

    fn reserving_tap(mut self, permanent: PermanentId) -> Self {
        self.reservations[0] = Some(SourceReservation::tap(permanent));
        self
    }
}

/// A question the direct answer covers: `cost` paid with mana, then `split`,
/// generic that mana or the taps `taps` names may pay.
struct DirectPayment<'a> {
    cost: &'a ManaCost,
    split: Option<&'a ManaCost>,
    taps: Taps,
}

impl DirectPayment<'_> {
    fn split_generic(&self) -> u32 {
        self.split.map_or(0, |split| u32::from(split.generic()))
    }

    /// Usable mana left after the mana-only cost, if it and the spare taps
    /// can cover the generic split.
    fn margin(&self, total: &Mana, spare_taps: u32) -> Option<u32> {
        if !total.can_pay(self.cost) {
            return None;
        }
        let slack =
            u32::from(total.usable_total(self.cost)).checked_sub(self.cost.mana_value.into())?;
        (slack + spare_taps >= self.split_generic()).then_some(slack)
    }
}

/// What tapping one source offers a direct payment.
#[derive(Clone, Copy)]
struct DirectTap<'a> {
    permanent: PermanentId,
    /// The fixed output of an untapped source, tapped in source order even
    /// when the cost can spend none of it.
    output: Option<&'a Mana>,
    /// How much of `output` the cost's purpose may spend.
    mana: u32,
    /// Whether the tap may instead pay {1} of the split.
    waterbend: bool,
}

impl DirectTap<'_> {
    /// A waterbend tap that gives up no mana. A source worth mana is never
    /// better tapped for waterbend, which pays exactly {1}.
    fn spare(self) -> bool {
        self.waterbend && self.mana == 0
    }

    /// The most this tap adds towards the split.
    fn worth(self) -> u32 {
        self.mana.max(self.waterbend.into())
    }
}

/// Unreserved sources and their lazily built supply indices for one player.
#[derive(Debug)]
pub(super) struct ScannedSources {
    sources: Arc<Vec<ManaSource>>,
    tap_ceiling: Option<u64>,
    /// Every activation's facts, for asking whether any of them can mutate
    /// the board.
    activation_facts: ActivationFacts,
    supply: OnceLock<SupplyIndex>,
    fixed_supply: OnceLock<SupplyIndex>,
}

impl ScannedSources {
    fn new(sources: Vec<ManaSource>) -> Self {
        // A permanent can contribute its best mana output or one help tap.
        // A non-tapping activation can produce more, even on a tapped source.
        let tap_ceiling = sources.iter().try_fold(0, |total, source| {
            let mut units = u64::from(source.waterbend);
            if let Some(output) = &source.fixed {
                units = units.max(u64::from(output.total()));
            }
            for ability in &source.abilities {
                if !ability.tap_source {
                    return None;
                }
                units = units.max(max_output(&ability.outputs));
            }
            Some(total + units)
        });
        let activation_facts = sources
            .iter()
            .flat_map(|source| &source.abilities)
            .fold(ActivationFacts::default(), |all, ability| {
                all.union(ability.facts)
            });
        Self {
            activation_facts,
            sources: Arc::new(sources),
            tap_ceiling,
            supply: OnceLock::new(),
            fixed_supply: OnceLock::new(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct StagedAnnouncedActions {
    player: PlayerId,
    floats: ManaFloats,
    automatic: bool,
    actions: Vec<Action>,
}

impl PaymentModel<'_> {
    fn has_life_pips(&self, obligations: &[Obligation], policy: SourcePolicy) -> bool {
        policy.allows_life()
            && obligations.iter().any(|owed| {
                let cost = match owed {
                    Obligation::Pay { cost, .. } => cost,
                    Obligation::Helped(helped) => &helped.cost,
                    _ => return false,
                };
                LifePayment::available(cost, self.life_colors)
            })
    }

    /// The choice is made before spending mana. Its life is owed after the
    /// mana tiers, so a mana ability still sees the player's actual total.
    fn substitute_life(obligations: &[Obligation], payment: LifePayment) -> Vec<Obligation> {
        let mut next = obligations.to_vec();
        let cost = match &mut next[0] {
            Obligation::Pay { cost, .. } => cost,
            Obligation::Helped(helped) => {
                helped.life = helped.life.substitute(payment);
                &mut helped.cost
            }
            _ => unreachable!("life substitution requires an owed mana cost"),
        };
        *cost = payment.pip.remaining(cost);
        if matches!(next[0], Obligation::Pay { .. }) {
            let end = next
                .iter()
                .take_while(|owed| matches!(owed, Obligation::Pay { .. }))
                .count();
            next.insert(
                end,
                Obligation::PayLife(LifeCost::default().substitute(payment)),
            );
        }
        next
    }

    /// CR 601.2g is over: no mana ability may be activated any more. A
    /// fixed tap that nothing on the board reads (tapped state or mana)
    /// commutes with the costs already paid, so it stays as if it had been
    /// tapped first; every other source keeps only its convoke, improvise
    /// or waterbend tap. This is the coupled search's line between a
    /// mutating fixed tap and the rest.
    fn close_mana_abilities(
        &mut self,
        game: &Game,
        profile: BoardArithmeticProfile,
        awaiting_return: bool,
    ) {
        let can_keep_fixed = |id| {
            !profile.stateful_tap()
                && !(awaiting_return && game.permanent_is_battlefield_creature(id))
        };
        if self.sources.iter().all(|source| {
            source.abilities.is_empty()
                && (source.fixed.is_none() || can_keep_fixed(source.permanent))
        }) {
            return;
        }
        for source in Arc::make_mut(&mut self.sources) {
            source.abilities.clear();
            if source.fixed.is_some() && !can_keep_fixed(source.permanent) {
                source.fixed = None;
            }
        }
    }

    fn reserve(&mut self, reservation: SourceReservation) {
        if let Some(coupled) = &mut self.coupled {
            coupled.reservations.push(reservation);
        }
        self.reserve_source(reservation);
    }

    /// Independent mana abilities can compete for a departing permanent
    /// by consuming their source or by sacrificing a chosen object.
    /// A coupled payment can acquire either ability during search.
    fn competing_sacrifices(&self) -> impl Fn(PermanentId) -> bool {
        let sources = self.coupled.is_none().then(|| {
            self.sources
                .iter()
                .flat_map(ManaSource::departures)
                .collect::<FastHashSet<_>>()
        });
        move |id| sources.as_ref().is_none_or(|ids| ids.contains(&id))
    }

    /// Reserve enough distinct candidates while keeping the other costs
    /// payable. A chosen permanent may still tap for mana or another cost.
    fn sacrifice_choice_exists(
        &self,
        candidates: impl Iterator<Item = PermanentId>,
        count: usize,
        payable: impl Fn(&Self) -> bool,
    ) -> bool {
        if count == 0 {
            return payable(self);
        }
        let competes = self.competing_sacrifices();
        let mut needed = count;
        let mut competing = Vec::new();
        for id in candidates {
            if competes(id) {
                competing.push(id);
            } else {
                needed -= 1;
                if needed == 0 {
                    return payable(self);
                }
            }
        }

        fn choose<'a>(
            model: &PaymentModel<'a>,
            from: &[PermanentId],
            needed: usize,
            payable: &impl Fn(&PaymentModel<'a>) -> bool,
        ) -> bool {
            if needed == 0 {
                return payable(model);
            }
            if from.len() < needed {
                return false;
            }
            (0..=from.len() - needed).any(|index| {
                let model = model.reserving_sacrifice(from[index]);
                choose(&model, &from[index + 1..], needed - 1, payable)
            })
        }
        choose(self, &competing, needed, &payable)
    }

    fn reserving_sacrifice(&self, permanent: PermanentId) -> Self {
        let mut model = self.clone();
        model.reserve(SourceReservation::owed(permanent, false, true));
        model
    }

    /// The mana abilities, as (source, ability) positions, whose tap cost
    /// may choose `permanent`.
    fn chosen_tap_uses(&self, permanent: PermanentId) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.sources
            .iter()
            .enumerate()
            .flat_map(move |(index, source)| {
                source
                    .abilities
                    .iter()
                    .enumerate()
                    .filter(move |(_, ability)| {
                        ability.chosen.as_ref().is_some_and(|chosen| {
                            chosen.how == How::Tapped && chosen.candidates.contains(&permanent)
                        })
                    })
                    .map(move |(ability, _)| (index, ability))
            })
    }

    /// Whether `reserve_source` tapping `permanent` can change what is
    /// payable. `waterbend` says whether the cost takes waterbend taps; a
    /// `stateful_tap` board reads every tap.
    fn tap_competes(&self, permanent: PermanentId, waterbend: bool, stateful_tap: bool) -> bool {
        stateful_tap
            || self.chosen_tap_uses(permanent).next().is_some()
            || self
                .sources
                .iter()
                .any(|source| source.permanent == permanent && source.pays_tapped(waterbend))
    }

    fn reserve_source(&mut self, reservation: SourceReservation) {
        let Some(index) = self.sources.iter().position(|source| {
            source.permanent == reservation.permanent()
                && (reservation.taps()
                    && (source.untapped || source.fixed.is_some() || source.waterbend)
                    || reservation.sacrifice() && !source.owed
                    || source.abilities.iter().any(|ability| {
                        reservation.taps() && ability.tap_source
                            || reservation.sacrifice() && ability.source_departure.is_some()
                    }))
        }) else {
            return;
        };
        #[cfg(feature = "benchmark")]
        if Arc::strong_count(&self.sources) > 1 {
            crate::benchmark_payments::reserved_source_copy();
        }
        let source = &mut Arc::make_mut(&mut self.sources)[index];
        if reservation.taps() {
            source.reserve_tap();
        }
        if reservation.sacrifice() {
            source.owed = true;
        }
        source.abilities.retain(|ability| {
            !(reservation.taps() && ability.tap_source
                || reservation.sacrifice() && ability.source_departure.is_some())
        });
    }

    fn reserve_mana_activation(
        &mut self,
        permanent: PermanentId,
        tap: bool,
        sacrifice: bool,
        remove_counters: Option<(CounterKind, u16)>,
    ) {
        let counters = remove_counters.filter(|&(_, amount)| amount > 0);
        // A nested activation must leave the permanent and the counters it
        // owes in place until the suspended activation commits its costs.
        self.reserve_source(SourceReservation::owed(
            permanent,
            tap,
            sacrifice || counters.is_some(),
        ));
        let Some((kind, amount)) = counters else {
            return;
        };
        let matches = |cost: &ManaCounterCost| cost.kind == kind;
        if let Some(index) = self.sources.iter().position(|source| {
            source.permanent == permanent
                && source
                    .abilities
                    .iter()
                    .any(|ability| ability.counter_cost.as_ref().is_some_and(matches))
        }) {
            Arc::make_mut(&mut self.sources)[index]
                .abilities
                .retain_mut(|ability| {
                    let Some(cost) = ability.counter_cost.as_mut().filter(|cost| matches(cost))
                    else {
                        return true;
                    };
                    cost.available -= i32::from(amount);
                    i32::from(cost.amount) <= cost.available
                });
        }
    }

    /// Gross usable output and net new units. Each tap can choose one mode.
    /// A witness needs only enough supply to cover its debt. Capture needs
    /// the entire board's net supply and always continues.
    fn source_bounds(
        &self,
        resources: &PaymentResources,
        life: Option<CostBudget>,
        mut fixed_supply: impl FnMut(usize, &Mana) -> (u64, u64),
        mut ability_supply: impl FnMut(usize, usize, &ManaActivation) -> (u64, u64),
        pays_by_tap: impl Fn(&ManaSource) -> bool,
        enough: impl Fn(u64, u64) -> bool,
    ) -> (u64, u64) {
        let mut net_total = 0;
        let mut total = 0;
        for (index, source) in self.sources.iter().enumerate().rev() {
            if enough(total, net_total) {
                break;
            }
            if !resources.present[index] {
                continue;
            }
            // Fixed mana, tapping abilities and waterbending compete for the
            // same tap. Non-tapping activations can still use this object later.
            let mut tap_total = 0;
            let mut net_tap_total = 0;
            if resources.untapped[index] {
                if let Some(output) = &source.fixed {
                    (tap_total, net_tap_total) = fixed_supply(index, output);
                }
                if pays_by_tap(source) {
                    tap_total = tap_total.max(1);
                    net_tap_total = net_tap_total.max(1);
                }
            }
            for (ability_index, ability) in source.abilities.iter().enumerate() {
                let uses = self.uses(resources, index, ability_index) as u64;
                if uses == 0
                    || life.is_some_and(|budget| {
                        !budget.can_pay(ability.life_cost)
                            || budget.graveyard < ability.graveyard_exile
                    })
                {
                    continue;
                }
                let (usable, net) = ability_supply(index, ability_index, ability);
                let output = uses * usable;
                let net_output = uses * net;
                if ability.tap_source {
                    net_tap_total = net_tap_total.max(net_output);
                    tap_total = tap_total.max(output);
                } else {
                    total += output;
                    net_total += net_output;
                }
            }
            total += tap_total;
            net_total += net_tap_total;
        }
        (total, net_total)
    }

    fn resources(&self) -> PaymentResources {
        PaymentResources {
            present: vec![true; self.sources.len()],
            untapped: self.sources.iter().map(|source| source.untapped).collect(),
            used_masks: Vec::new(),
        }
    }

    /// Chosen-object candidate sets from every ability and any extra
    /// obligations; membership in these sets is part of source identity.
    fn chosen_candidate_sets<'a>(
        &'a self,
        extra: impl IntoIterator<Item = &'a Arc<Vec<PermanentId>>>,
    ) -> Vec<&'a Arc<Vec<PermanentId>>> {
        self.sources
            .iter()
            .flat_map(|source| &source.abilities)
            .filter_map(|ability| ability.chosen.as_ref())
            .map(|chosen| &chosen.candidates)
            .chain(extra)
            .collect()
    }

    /// An optimistic count, ignoring competition between different abilities.
    /// Every activation consumes presence, a tap, a limited use, or counted taps.
    /// Summing these upper bounds also covers multiple uses of one source.
    fn uses(&self, resources: &PaymentResources, index: usize, ability_index: usize) -> usize {
        if !resources.present[index] {
            return 0;
        }
        let ability = &self.sources[index].abilities[ability_index];
        if resources.is_used(index, ability_index)
            || (ability.tap_source && !resources.untapped[index])
        {
            return 0;
        }
        // A tapped, sacrificed or limited source activates at most once.
        let cap = if ability.tap_source || ability.source_departure.is_some() || ability.limited {
            1
        } else {
            usize::MAX
        };
        // Only a chosen-object cost reads the board, and only as far as `cap`
        // activations need: a repeatable cost counts every candidate for its
        // optimistic production bound.
        let uses = match &ability.chosen {
            Some(chosen) if let Some(count) = NonZeroUsize::new(chosen.remaining) => {
                self.chosen_candidates(resources, chosen)
                    .take(cap.saturating_mul(count.get()))
                    .count()
                    / count.get()
            }
            _ => cap,
        };
        assert_ne!(
            uses,
            usize::MAX,
            "mana activation must consume a finite resource"
        );
        uses
    }

    /// Sources among `candidates` still able to pay `how`: an untapped one
    /// to tap, or one no other cost is owed to sacrifice, tapped or not.
    fn chosen_candidates<'a>(
        &'a self,
        resources: &'a PaymentResources,
        choice: &'a ChosenObjects,
    ) -> impl Iterator<Item = usize> + 'a {
        self.sources
            .iter()
            .enumerate()
            .filter_map(move |(index, source)| {
                choice
                    .can_pay_with(source, resources, index)
                    .then_some(index)
            })
    }

    fn witness(
        &self,
        state: PaymentSearchState,
        policy: SourcePolicy,
        visited: &mut PaymentSearch,
    ) -> Option<Vec<PaymentStep>> {
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::call();
        if state.obligations.is_empty() {
            return Some(Vec::new());
        }
        // No saved caller reads the final remainder. Exact affordability is
        // enough here; only a payment with later obligations needs to search
        // unit assignments. Execution still offers the native spending choices.
        if let [Obligation::Pay { cost, .. }] = state.obligations.as_slice() {
            if state.pool.can_pay(cost) {
                return Some(vec![PaymentStep::Spend]);
            }
        }
        // These transitions have no branch to memoize or bound. Advance the
        // same ordered obligations before scanning every source; the next
        // branching state still proves affordability and retains every step.
        match &state.obligations[0] {
            Obligation::Pay { cost, .. } if cost.mana_value == 0 => {
                let mut next = state;
                next.obligations.remove(0);
                next.prefix = None;
                return self.witness(next, policy, visited).map(|mut path| {
                    path.insert(0, PaymentStep::Spend);
                    path
                });
            }
            Obligation::Choose(ChosenObjects { remaining: 0, .. }) => {
                let mut next = state;
                next.obligations.remove(0);
                return self.witness(next, policy, visited);
            }
            Obligation::Exile(count) => {
                let life = state.life.exile(*count)?;
                let mut next = state;
                next.obligations.remove(0);
                next.life = life;
                return self.witness(next, policy, visited);
            }
            Obligation::PayLife(amount) => {
                if !amount.permits(self.life_colors) {
                    return None;
                }
                let life = state.life.pay(amount.amount)?;
                let mut next = state;
                next.obligations.remove(0);
                next.life = life;
                return self.witness(next, policy, visited);
            }
            Obligation::Output {
                choices,
                life_cost,
                life_delta,
            } if choices.len() == 1 => {
                if !life_cost.permits(self.life_colors) {
                    return None;
                }
                let life = state.life.activate(life_cost.amount, *life_delta)?;
                let mut next = state;
                let Obligation::Output { choices, .. } = next.obligations.remove(0) else {
                    unreachable!()
                };
                next.life = life;
                next.pool.add(&choices[0]);
                return self.witness(next, policy, visited).map(|mut path| {
                    path.insert(0, PaymentStep::Output(0));
                    path
                });
            }
            _ => {}
        }
        // Presence and untapped resources only decrease during payment. Once
        // any saved chosen-object cost lacks candidates, no production or
        // spending order can restore it. Reject before exploring the earlier
        // costs; checking only when that cost becomes first repeats doomed
        // payments.
        if state.obligations.iter().any(|obligation| {
            matches!(obligation, Obligation::Choose(choice)
                if self.chosen_candidates(&state.resources, choice).take(choice.remaining).count() < choice.remaining)
        }) {
            return None;
        }
        // Bound the whole pending payment, not just its first obligation:
        // otherwise an impossible later cost retries every way to fund an
        // earlier one.
        let life_pips = self.has_life_pips(&state.obligations, policy);
        let demand = visited.remaining_demand(self, &state);
        if !life_pips
            && (!self.sources_cover(&state, &demand, visited)
                || (visited.bounds_colors() && !self.colors_coverable(&state, &demand, visited)))
        {
            return None;
        }
        // Only states that need exploration need an owned visited key.
        let state = visited.insert(self, state)?;
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::state();
        match &state.obligations[0] {
            Obligation::PayLife(_) | Obligation::Exile(_) => {
                unreachable!("advanced before branching")
            }
            Obligation::Helped(_) => unreachable!("pure search receives lowered help tiers"),
            Obligation::Choose(choice) => {
                for index in self.chosen_candidates(&state.resources, choice) {
                    if visited.has_tried_sibling(&state.resources, index) {
                        continue;
                    }
                    let mut next = (*state).clone();
                    next.obligations[0] =
                        Obligation::Choose(choice.after_paying(index, &mut next.resources));
                    if let Some(mut path) = self.witness(next, policy, visited) {
                        path.insert(0, PaymentStep::Choose(self.sources[index].object));
                        return Some(path);
                    }
                }
            }
            Obligation::Output {
                choices,
                life_cost,
                life_delta,
            } => {
                if !life_cost.permits(self.life_colors) {
                    return None;
                }
                let life = state.life.activate(life_cost.amount, *life_delta)?;
                for (mode, output) in choices.iter().enumerate() {
                    let mut pool = state.pool.clone();
                    pool.add(output);
                    if let Some(mut path) = self.witness(
                        PaymentSearchState {
                            pool,
                            life,
                            resources: state.resources.clone(),
                            obligations: state.obligations[1..].to_vec(),
                            prefix: state.prefix,
                        },
                        policy,
                        visited,
                    ) {
                        path.insert(0, PaymentStep::Output(mode));
                        return Some(path);
                    }
                }
            }
            Obligation::Pay { cost, taps } => {
                if life_pips && state.prefix.is_none() {
                    for payment in state
                        .life
                        .owed_substitutions(&state.obligations, self.life_colors)
                    {
                        let mut next = (*state).clone();
                        next.obligations = Self::substitute_life(&state.obligations, payment);
                        if let Some(mut path) = self.witness(next, policy, visited) {
                            path.insert(0, PaymentStep::PayLife(payment));
                            return Some(path);
                        }
                    }
                }
                let pooled = state.pool.can_pay(cost);
                if !pooled
                    && !life_pips
                    && !self.cost_coverable(
                        &state,
                        cost,
                        *taps,
                        &mut visited.purposes[demand.purposes[0]],
                    )
                {
                    return None;
                }
                // Pool the whole current cost before spending starts;
                // production cannot interleave with its unit choices. If the
                // pool cannot cover it, no first unit can leave a payable rest.
                // In pure feasibility search, classes sharing a `ManaRestriction`
                // (differing only in `expiry`/`SpendEffect`) leave identically
                // feasible pools, so each `(restriction, color)` is tried once.
                if pooled {
                    if let Some((allowed, remaining)) = cost.pop_next_pip() {
                        let mut seen_unrestricted = ManaTypeSet::EMPTY;
                        let mut seen_restricted: Vec<(&ManaRestriction, ManaTypeSet)> = Vec::new();
                        for (class_index, restriction, amounts) in
                            std::iter::once((None, None, &state.pool.mana)).chain(
                                state
                                    .pool
                                    .classes()
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, (class, _))| class.allows(&cost.purpose))
                                    .map(|(idx, (class, amounts))| {
                                        (Some(idx), class.restriction.as_ref(), amounts)
                                    }),
                            )
                        {
                            for color in allowed.iter() {
                                if amounts[color] == 0 {
                                    continue;
                                }
                                let seen = match restriction {
                                    None => &mut seen_unrestricted,
                                    Some(r) => match seen_restricted
                                        .iter()
                                        .position(|(prev, _)| *prev == r)
                                    {
                                        Some(i) => &mut seen_restricted[i].1,
                                        None => {
                                            seen_restricted.push((r, ManaTypeSet::EMPTY));
                                            &mut seen_restricted.last_mut().unwrap().1
                                        }
                                    },
                                };
                                if seen.contains(color) {
                                    continue;
                                }
                                seen.insert(ManaTypeSet::bit(color));
                                let mut pool = state.pool.clone();
                                pool.spend_one(class_index, color);
                                if !pool.can_pay(&remaining) {
                                    continue;
                                }
                                let mut next = PaymentSearchState {
                                    pool,
                                    resources: state.resources.clone(),
                                    obligations: state.obligations.clone(),
                                    life: state.life,
                                    prefix: Some(0),
                                };
                                next.obligations[0] = Obligation::Pay {
                                    cost: remaining.clone(),
                                    taps: *taps,
                                };
                                // The zero-cost arm owns completion and the Spend boundary,
                                // including when this was the last unit of a nonzero cost.
                                if let Some(path) = self.witness(next, policy, visited) {
                                    return Some(path);
                                }
                            }
                        }
                    }
                }
                if state.prefix == Some(0) {
                    return None;
                }
                let convoke_pips = taps.convoke_pips(cost);
                for (index, source) in self.sources.iter().enumerate() {
                    if !state.resources.present[index]
                        || visited.has_tried_sibling(&state.resources, index)
                    {
                        continue;
                    }
                    if state.resources.untapped[index] {
                        if let Some(output) = &source.fixed {
                            let mut next = (*state).clone();
                            next.resources.untapped[index] = false;
                            next.pool.add(output);
                            next.prefix = next.prefix.map(|n| n - 1);
                            if let Some(mut path) = self.witness(next, policy, visited) {
                                path.insert(0, PaymentStep::Fixed(source.permanent));
                                return Some(path);
                            }
                        }
                    }
                    // Chosen activations cannot nest before the automatic
                    // prefix's first Spend, so its budget needs no depth.
                    if policy == SourcePolicy::FixedOnly
                        || (policy == SourcePolicy::AutomaticPrefix && state.prefix.is_some())
                    {
                        continue;
                    }
                    for (ability_index, ability) in source.abilities.iter().enumerate() {
                        if self.uses(&state.resources, index, ability_index) == 0
                            || ability.cost.mana_value == 0
                                && !(state.life.can_pay(ability.life_cost)
                                    && state.life.graveyard >= ability.graveyard_exile)
                        {
                            continue;
                        }
                        // A bare tap has only its output mode left to choose.
                        // Try it in printed order with the tap already reserved,
                        // keeping the zero-fee Spend in the executable witness.
                        if ability.is_free_tap() {
                            for (mode, output) in ability.outputs.iter().enumerate() {
                                let mut next = (*state).clone();
                                next.resources.untapped[index] = false;
                                next.prefix = None;
                                next.pool.add(output);
                                if let Some(mut path) = self.witness(next, policy, visited) {
                                    path.splice(
                                        0..0,
                                        [
                                            ability.kind.step(source.permanent),
                                            PaymentStep::Spend,
                                            PaymentStep::Output(mode),
                                        ],
                                    );
                                    return Some(path);
                                }
                            }
                            continue;
                        }
                        let mut obligations = ability.obligations();
                        obligations.extend_from_slice(&state.obligations);
                        let mut next = PaymentSearchState {
                            resources: state.resources.clone(),
                            pool: state.pool.clone(),
                            life: state.life,
                            obligations,
                            prefix: None,
                        };
                        if ability.tap_source {
                            next.resources.untapped[index] = false;
                        }
                        if ability.source_departure.is_some() {
                            next.resources.present[index] = false;
                        }
                        if ability.limited {
                            next.resources.use_ability(index, ability_index);
                        }
                        if let Some(mut path) = self.witness(next, policy, visited) {
                            path.insert(0, ability.kind.step(source.permanent));
                            return Some(path);
                        }
                    }
                    if state.resources.untapped[index] {
                        let colored = source
                            .convoke_colors
                            .intersection(convoke_pips)
                            .iter()
                            .map(|index| Color::from_index(index as u8));
                        let generic = (source.pays_by_tap(*taps) && cost.generic() > 0)
                            .then_some(Color::Generic);
                        let pips = colored
                            .flat_map(|color| {
                                [
                                    (cost.cost[color as usize] > 0)
                                        .then_some(CostPip::Fixed { color }),
                                    (cost.phyrexian[color as usize] > 0)
                                        .then_some(CostPip::Phyrexian { phyrexian: color }),
                                ]
                                .into_iter()
                                .flatten()
                            })
                            .chain(generic.map(|color| CostPip::Fixed { color }));
                        for pip in pips {
                            let mut next = (*state).clone();
                            next.resources.untapped[index] = false;
                            next.obligations[0] = Obligation::Pay {
                                cost: pip.remaining(cost),
                                taps: *taps,
                            };
                            next.prefix = next.prefix.map(|n| n - 1);
                            if let Some(mut path) = self.witness(next, policy, visited) {
                                let step = if pip
                                    == (CostPip::Fixed {
                                        color: Color::Generic,
                                    }) {
                                    PaymentStep::Waterbend(source.permanent)
                                } else {
                                    PaymentStep::Convoke(source.permanent)
                                };
                                path.insert(0, step);
                                return Some(path);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn sources_cover(
        &self,
        state: &PaymentSearchState,
        demand: &PaymentDemand,
        search: &PaymentSearch,
    ) -> bool {
        let enough = |usable, net| usable >= demand.usable_needed && net >= demand.net_needed;
        // Whether some pending cost lets tapping `source` pay one of its pips.
        let pays_by_tap = |source: &ManaSource| {
            !source.convoke_colors.intersection(demand.convoke_pips).is_empty()
                || state.obligations.iter().any(|obligation| {
                    matches!(obligation, Obligation::Pay { taps, .. } if source.pays_by_tap(*taps))
                })
        };
        let (gross, net) = if let [only] = demand.purposes.as_slice() {
            let supply = &search.purposes[*only];
            self.source_bounds(
                &state.resources,
                None,
                |i, _| supply.sources[i].fixed.units(),
                |i, ai, _| supply.abilities_of(i)[ai].units(),
                pays_by_tap,
                enough,
            )
        } else {
            self.source_bounds(
                &state.resources,
                None,
                |_, output| {
                    (
                        search.usable_total_cached(&demand.purposes, output),
                        u64::from(output.total()),
                    )
                },
                |_, _, ability| {
                    let max_usable = ability
                        .outputs
                        .iter()
                        .map(|output| search.usable_total_cached(&demand.purposes, output))
                        .max()
                        .unwrap_or(0);
                    (max_usable, ability.max_net())
                },
                pays_by_tap,
                enough,
            )
        };
        enough(gross, net)
    }

    /// Optimistic supply for a cost the current pool cannot pay. Shared
    /// resources are relaxed and every output mode contributes its colors;
    /// the whole-payment and color-set bounds handle competing obligations.
    fn cost_coverable(
        &self,
        state: &PaymentSearchState,
        cost: &ManaCost,
        taps: Taps,
        supply: &mut PurposeSupply,
    ) -> bool {
        let (mut upper, mut usable) =
            optimistic_supply(std::slice::from_ref(&state.pool), |class| {
                supply.allows(class)
            });
        let convoke_pips = taps.convoke_pips(cost);
        // Witnesses reserve early sources first. Count from the other end
        // when estimating the remaining supply.
        for (index, source) in self.sources.iter().enumerate().rev() {
            if !state.resources.present[index] {
                continue;
            }
            let src = &supply.sources[index];
            if state.resources.untapped[index] {
                if source.fixed.is_some() {
                    for (slot, &more) in upper.iter_mut().zip(&src.fixed.upper) {
                        *slot = slot.saturating_add(more);
                    }
                    usable += src.fixed.max_usable;
                }
                if source.pays_by_tap(taps) {
                    upper[5] = upper[5].saturating_add(1);
                    usable += 1;
                }
                let colors = source.convoke_colors.intersection(convoke_pips);
                for color in colors.iter() {
                    upper[color] = upper[color].saturating_add(1);
                }
                usable += u64::from(!colors.is_empty());
            }
            for (ability_index, ab) in supply.abilities_of(index).iter().enumerate() {
                let uses = self.uses(&state.resources, index, ability_index);
                if uses == 0 {
                    continue;
                }
                let mul = uses.min(u8::MAX as usize) as u8;
                for (slot, &more) in upper.iter_mut().zip(&ab.upper) {
                    *slot = slot.saturating_add(more.saturating_mul(mul));
                }
                usable += uses as u64 * ab.max_usable;
            }
            // Later sources can only increase both bounds.
            let optimistic = Mana {
                mana: upper,
                classes: None,
            };
            if usable >= u64::from(cost.mana_value) && optimistic.can_pay(cost) {
                return true;
            }
        }
        false
    }

    /// Hall's condition over the colors owed: for every set S of the mana
    /// kinds named by pending `Pay` pips (W/U/B/R/G and {C}), the pips payable
    /// only from S need that many units of mana in S. A pip is confined to S
    /// when it is a colored or {C} pip of S or a hybrid pip with both halves
    /// in S; generic pips and waterbend taps are left to the total bound.
    ///
    /// Supply is optimistic in the same way as the total bound: mana counts
    /// when the payment could spend it (`PaymentSearch::usable_for`), one tap yields the best
    /// of the fixed output and the tapping abilities, and non-tapping
    /// abilities and pending outputs add their best choice. Unlike the
    /// per-cost check, each use contributes one output choice, not the union
    /// of its modes, so one "U or R" source cannot cover {U}{R}. Mana is never
    /// spent as another color during payment (`Mana::spending_choices`), so
    /// a failed set has no witness and pruning it keeps the first witness.
    fn colors_coverable(
        &self,
        state: &PaymentSearchState,
        demand: &PaymentDemand,
        search: &mut PaymentSearch,
    ) -> bool {
        #[cfg(test)]
        if search.total_bound_only {
            return true;
        }
        const KINDS: usize = 6;
        let mut pips = [0_u64; KINDS];
        let mut hybrid: Vec<ManaTypeSet> = Vec::new();
        let mut owed_kinds = ManaTypeSet::EMPTY;
        let mut pays = 0;
        for obligation in &state.obligations {
            let Obligation::Pay { cost, .. } = obligation else {
                continue;
            };
            pays += 1;
            for (kind, owed) in pips.iter_mut().enumerate() {
                *owed += u64::from(cost.cost[kind]);
                if cost.cost[kind] > 0 {
                    owed_kinds.insert(ManaTypeSet::bit(kind));
                }
            }
            for pair in &cost.hybrid {
                let pip = ManaTypeSet::hybrid(*pair);
                owed_kinds.insert(pip);
                hybrid.push(pip);
            }
        }
        // One color owed by one cost is already bounded by its own check.
        if owed_kinds.is_empty() || (owed_kinds.len() < 2 && pays < 2) {
            return true;
        }
        // Each group is one exclusive choice: the supply of S is the pool
        // plus, per group, its best member counted inside S.
        let mut choices: Vec<[u64; KINDS]> = Vec::new();
        let mut groups: Vec<usize> = Vec::new();
        for (index, source) in self.sources.iter().enumerate() {
            if !state.resources.present[index] {
                continue;
            }
            // Fixed mana, tapping abilities and convoke compete for one tap.
            let tap_group = choices.len();
            if state.resources.untapped[index] {
                if let Some(output) = &source.fixed {
                    choices.push(search.usable_for(&demand.purposes, output));
                }
                for color in source
                    .convoke_colors
                    .intersection(demand.convoke_pips)
                    .iter()
                {
                    let mut choice = [0; KINDS];
                    choice[color] = 1;
                    choices.push(choice);
                }
            }
            let mut separate: Vec<(u64, &[Mana])> = Vec::new();
            for (ability_index, ability) in source.abilities.iter().enumerate() {
                let uses = self.uses(&state.resources, index, ability_index) as u64;
                if uses == 0 {
                    continue;
                }
                if ability.tap_source {
                    choices.extend(
                        ability
                            .outputs
                            .iter()
                            .map(|output| search.usable_for(&demand.purposes, output)),
                    );
                } else {
                    separate.push((uses, &ability.outputs));
                }
            }
            if choices.len() > tap_group {
                groups.push(choices.len());
            }
            for (uses, outputs) in separate {
                choices.extend(outputs.iter().map(|output| {
                    search
                        .usable_for(&demand.purposes, output)
                        .map(|amount| amount.saturating_mul(uses))
                }));
                groups.push(choices.len());
            }
        }
        for obligation in &state.obligations {
            if let Obligation::Output { choices: modes, .. } = obligation {
                choices.extend(
                    modes
                        .iter()
                        .map(|output| search.usable_for(&demand.purposes, output)),
                );
                groups.push(choices.len());
            }
        }
        let pool = search.usable_for(&demand.purposes, &state.pool);
        let within = |amounts: &[u64; KINDS], set: ManaTypeSet| -> u64 {
            set.iter()
                .fold(0_u64, |sum, kind| sum.saturating_add(amounts[kind]))
        };
        // Every non-empty subset of the owed kinds, largest first.
        for set in owed_kinds.nonempty_subsets() {
            let owed = within(&pips, set)
                + hybrid.iter().filter(|pip| pip.is_subset_of(set)).count() as u64;
            let mut supply = within(&pool, set);
            let mut start = 0;
            for &end in &groups {
                if supply >= owed {
                    break;
                }
                supply = supply.saturating_add(
                    choices[start..end]
                        .iter()
                        .map(|choice| within(choice, set))
                        .max()
                        .unwrap_or(0),
                );
                start = end;
            }
            if supply < owed {
                return false;
            }
        }
        true
    }

    /// The first witness for `obligations`, or `None` when they cannot be paid.
    fn plan(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
    ) -> Option<Vec<PaymentStep>> {
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::begin_plan(self.sources.len());
        let path = match &self.coupled {
            Some(coupled) if coupled.waterbend_shortfall(&self.sources, &pool, &obligations) => {
                None
            }
            Some(coupled) => match coupled.fixed_delve_witness(self, &pool, &obligations, policy) {
                Some(path) => {
                    debug_assert_eq!(
                        Some(&path),
                        coupled.plan(pool, obligations, policy, None).as_ref(),
                        "reserved delve witness differs from native payment"
                    );
                    Some(path)
                }
                None => coupled.plan(pool, obligations, policy, None),
            },
            None => self.cached_plan(pool, obligations, policy),
        };
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::end_plan(&path);
        path
    }

    /// The over-tap criterion, asked of the board after the payment's taps:
    /// without one source's complete `output` (triggered bonuses included),
    /// `pool` still holds `cost` and the saved callers in `tail` stay payable.
    /// Callers first check that the pool exceeds the cost at all.
    fn is_surplus(&self, pool: &Mana, output: &Mana, cost: &ManaCost, tail: &[Obligation]) -> bool {
        let mut remaining = pool.clone();
        remaining.spend(output);
        if !remaining.can_pay(cost) {
            return false;
        }
        if tail.is_empty() {
            return true;
        }
        let mut obligations = vec![Obligation::mana(cost.clone())];
        obligations.extend_from_slice(tail);
        self.payable(PaymentQuery::new(&remaining, &obligations))
    }

    fn cached_plan(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
    ) -> Option<Vec<PaymentStep>> {
        if policy != SourcePolicy::FixedOnly {
            if let Some(path) = self.indexed_plan(&pool, &obligations, policy) {
                return path;
            }
        }
        // The fixed payer's search for useful follow-ups is bounded.
        // Retain its first-witness seed, including bundled production.
        if let Some(direct) = self.direct(&obligations, policy) {
            return self.direct_witness(pool, &direct);
        }
        self.cached_search(pool, obligations, policy)
    }

    fn cached_search(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
    ) -> Option<Vec<PaymentStep>> {
        let uncached = || {
            #[cfg(test)]
            tests::SEARCHED.with(|searched| searched.set(searched.get() + 1));
            self.search(pool.clone(), obligations.clone(), policy)
        };
        let Some(cache) = self.cache else {
            return uncached();
        };
        let cached = cache
            .borrow()
            .entries
            .iter()
            .rev()
            .find(|entry| {
                entry.life == self.life
                    && entry.life_colors == self.life_colors
                    && entry.policy == policy
                    && entry.pool == pool
                    && entry.obligations == obligations
                    && (Arc::ptr_eq(&entry.sources, &self.sources) || entry.sources == self.sources)
            })
            .map(|entry| entry.path.clone());
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::cache(cached.is_some());
        if let Some(path) = cached {
            debug_assert_eq!(
                path,
                uncached(),
                "cached payment witness differs from exact query"
            );
            return path;
        }
        let path = uncached();
        let mut cache = cache.borrow_mut();
        if cache.entries.len() == 64 {
            cache.entries.pop_front();
        }
        cache.entries.push_back(Arc::new(CachedPayment {
            sources: self.sources.clone(),
            life: self.life,
            life_colors: self.life_colors,
            pool,
            obligations,
            policy,
            path: path.clone(),
        }));
        path
    }

    /// A single mana-only spend can use the matched pool directly. A saved
    /// caller may need specific units left over, so its ordered witness still
    /// comes from the exact solver.
    fn indexed_plan(
        &self,
        pool: &Mana,
        obligations: &[Obligation],
        policy: SourcePolicy,
    ) -> Option<Option<Vec<PaymentStep>>> {
        let [Obligation::Pay {
            taps: Taps::None, ..
        }, tail @ ..] = obligations
        else {
            return None;
        };
        if !tail
            .iter()
            .all(|owed| matches!(owed, Obligation::PayLife(_)))
        {
            return None;
        }
        if self.has_life_pips(obligations, policy) {
            return None;
        }
        let demand = Demand::new(self.life, obligations, policy, self.life_colors)?;
        if let Some(payable) = demand.without_taps(pool) {
            return Some(payable.then(|| vec![PaymentStep::Spend]));
        }
        self.with_supply(policy, |index| index.plan(&self.sources, pool, &demand))
    }

    /// `pool` plus every untapped fixed source's output.
    fn fixed_total(&self, pool: &Mana) -> Mana {
        let mut total = pool.clone();
        for source in self.sources.iter().filter(|s| s.untapped) {
            if let Some(output) = &source.fixed {
                total.add(output);
            }
        }
        total
    }

    /// Whether the proposed first step and all remaining costs are payable.
    /// The matcher answers independent queries without a concrete sequence.
    fn payable(&self, query: PaymentQuery<'_>) -> bool {
        let mut activated = None;
        let mut obligations = Cow::Borrowed(query.obligations);
        if let Some(PaymentCandidate::Produce(pin)) = query.pin {
            let source = &self.sources[pin.source];
            let ability = &source.abilities[pin.ability];
            activated = Some((pin, source, ability));
            if self.coupled.is_none() {
                // At priority a fee-free activation doesn't need to fund a caller.
                if query.obligations.is_empty()
                    && ability.cost.mana_value == 0
                    && ability
                        .chosen
                        .as_ref()
                        .is_none_or(|cost| cost.remaining == 0)
                {
                    return !ability.outputs.is_empty()
                        && self.life.can_pay(ability.life_cost)
                        && self.life.graveyard >= ability.graveyard_exile;
                }
                let mut owed = ability.obligations();
                owed.extend_from_slice(query.obligations);
                obligations = Cow::Owned(owed);
            }
        }
        let answer = if self.coupled.is_none()
            && (query.pin.is_none()
                || activated.is_some_and(|(_, _, ability)| {
                    // A known output is not an optional tap node. Its full
                    // mode can enter after the fee, even for a non-tapping
                    // filter. Any further non-tapping activations are omitted
                    // supply and prevent an unconditional NO.
                    ability.source_departure.is_none()
                        && ability.counter_cost.is_none()
                        && !ability.facts.sacrifices
                        && !ability.facts.counters
                        && !ability.facts.exhaust_closes_reuse
                        && !ability.facts.unverified_suffix
                })) {
            Demand::new(self.life, &obligations, query.policy, self.life_colors).and_then(
                |demand| {
                    if query.counted.is_none() {
                        if let Some(answer) = demand.without_taps(query.pool) {
                            return Some(answer);
                        }
                    }
                    if self
                        .unmodified_scan()
                        .and_then(|scan| scan.tap_ceiling)
                        .is_some_and(|ceiling| demand.exceeds_taps(query.pool, ceiling))
                    {
                        return Some(false);
                    }
                    let [first, second] = query
                        .reservations
                        .map(|r| r.filter(|r| r.taps()).map(SourceReservation::permanent));
                    let pinned = activated
                        .filter(|(_, _, ability)| ability.tap_source)
                        .map(|(_, source, _)| source.permanent);
                    self.with_supply(query.policy, |index| {
                        index.payable(query.pool, &demand, [first, second, pinned], query.counted)
                    })
                },
            )
        } else {
            None
        };
        self.resolve_payability(query, &obligations, activated, answer)
    }

    fn counted_choices(
        &self,
        query: PaymentQuery<'_>,
        candidates: &[PermanentId],
        count: usize,
    ) -> Vec<PermanentId> {
        // Share one matching per supply class. Unknown answers still run
        // the exact query for each offered identity.
        let matched = (self.coupled.is_none() && query.reservations.iter().all(Option::is_none))
            .then(|| Demand::new(self.life, query.obligations, query.policy, self.life_colors))
            .flatten()
            .map(|demand| {
                self.with_supply(query.policy, |index| {
                    index.counted_choices(query.pool, &demand, candidates, count)
                })
            });
        candidates
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, id)| {
                let question = PaymentQuery {
                    counted: Some(CountedTaps {
                        candidates,
                        count,
                        selected: Some(id),
                    }),
                    ..query.clone()
                };
                let payable = if let Some(matched) = &matched {
                    self.resolve_payability(question, query.obligations, None, matched[i])
                } else {
                    self.payable(question)
                };
                payable.then_some(id)
            })
            .collect()
    }

    fn resolve_payability(
        &self,
        query: PaymentQuery<'_>,
        obligations: &[Obligation],
        activated: Option<(PinnedActivation, &ManaSource, &ManaActivation)>,
        matched: Option<bool>,
    ) -> bool {
        if let Some(answer) = matched {
            debug_assert!(
                self.sources.len() > 8
                    || answer == self.exact_payable(&query, obligations, activated, true),
                "matched payment differs from exact search for {obligations:?}"
            );
            answer
        } else {
            self.exact_payable(&query, obligations, activated, false)
        }
    }

    fn exact_payable(
        &self,
        query: &PaymentQuery<'_>,
        obligations: &[Obligation],
        activated: Option<(PinnedActivation, &ManaSource, &ManaActivation)>,
        verify: bool,
    ) -> bool {
        let mut model = self.clone();
        for reservation in query.reservations.into_iter().flatten() {
            model.reserve(reservation);
        }
        if let Some((pin, source, ability)) = activated {
            if let Some(coupled) = &model.coupled {
                return coupled.payable_after(
                    query.pool.clone(),
                    obligations.to_vec(),
                    PaymentCandidate::Produce((source.permanent, ability.kind)),
                );
            }
            model.reserve_mana_activation(
                source.permanent,
                ability.tap_source,
                ability.source_departure.is_some(),
                ability.counter_cost.map(|cost| (cost.kind, cost.amount)),
            );
            if ability.limited {
                Arc::make_mut(&mut model.sources)[pin.source]
                    .abilities
                    .retain(|a| a.kind != ability.kind);
            }
        }
        if let Some(PaymentCandidate::HelpTap(permanent, tap)) = query.pin {
            return model.coupled.as_ref().is_some_and(|coupled| {
                coupled.payable_after(
                    query.pool.clone(),
                    obligations.to_vec(),
                    PaymentCandidate::HelpTap(permanent, tap),
                )
            });
        }
        if let Some(PaymentCandidate::Chosen(permanent)) = query.pin {
            if let Some(coupled) = &model.coupled {
                return coupled.payable_after(
                    query.pool.clone(),
                    obligations.to_vec(),
                    PaymentCandidate::Chosen(permanent),
                );
            }
            let mut obligations = obligations.to_vec();
            let Some(Obligation::Choose(choice)) = obligations.first_mut() else {
                return false;
            };
            if choice.remaining == 0 {
                return false;
            }
            let mut resources = model.resources();
            let Some(index) = model
                .chosen_candidates(&resources, choice)
                .find(|index| model.sources[*index].permanent == permanent)
            else {
                return false;
            };
            *choice = choice.after_paying(index, &mut resources);
            let mut search = PaymentSearch::new(&obligations);
            #[cfg(feature = "benchmark")]
            crate::benchmark_payments::begin_plan(model.sources.len());
            let path = model.witness(
                PaymentSearchState {
                    resources,
                    pool: query.pool.clone(),
                    life: model.life,
                    obligations,
                    prefix: None,
                },
                query.policy,
                &mut search,
            );
            #[cfg(feature = "benchmark")]
            crate::benchmark_payments::end_plan(&path);
            return path.is_some();
        }
        let payable = |model: &Self| {
            if let Some(coupled) = &model.coupled {
                return !coupled.waterbend_shortfall(&model.sources, query.pool, obligations)
                    && coupled.payable(query.pool.clone(), obligations.to_vec(), query.policy);
            }
            if verify {
                return model
                    .search(query.pool.clone(), obligations.to_vec(), query.policy)
                    .is_some();
            }
            // The index omits fixed bundles. With one spending purpose we
            // can sum their usable mana, even beside a generic help split.
            // On a mixed board that sum proves only YES.
            let mana = match obligations.split_last() {
                Some((Obligation::PayLife(cost), mana))
                    if cost.permits(model.life_colors) && model.life.can_pay(cost.amount) =>
                {
                    mana
                }
                _ => obligations,
            };
            if let Some(direct) = model.direct_shape(mana, query.policy) {
                let paid = model.direct_payable(query.pool, &direct);
                if paid
                    || !query.policy.allows_activations()
                    || model
                        .sources
                        .iter()
                        .all(|source| source.abilities.is_empty())
                {
                    return paid;
                }
            }
            #[cfg(feature = "benchmark")]
            crate::benchmark_payments::begin_plan(model.sources.len());
            let path = model.cached_search(query.pool.clone(), obligations.to_vec(), query.policy);
            #[cfg(feature = "benchmark")]
            crate::benchmark_payments::end_plan(&path);
            path.is_some()
        };
        let Some(counted) = query.counted else {
            return payable(&model);
        };
        fn reserve_taps<'a>(
            model: &PaymentModel<'a>,
            remaining: usize,
            candidates: &[PermanentId],
            payable: &impl Fn(&PaymentModel<'a>) -> bool,
        ) -> bool {
            if remaining == 0 {
                return payable(model);
            }
            if candidates.len() < remaining {
                return false;
            }
            (0..=candidates.len() - remaining).any(|i| {
                let mut model = model.clone();
                model.reserve(SourceReservation::owed(candidates[i], true, false));
                reserve_taps(&model, remaining - 1, &candidates[i + 1..], payable)
            })
        }
        let mut candidates: Vec<_> = counted
            .candidates
            .iter()
            .copied()
            .filter(|id| {
                model
                    .sources
                    .iter()
                    .any(|source| source.permanent == *id && source.untapped)
            })
            .collect();
        let mut remaining = counted.count;
        if let Some(id) = counted.selected {
            let Some(index) = candidates.iter().position(|candidate| *candidate == id) else {
                return false;
            };
            if remaining == 0 {
                return false;
            }
            candidates.remove(index);
            model.reserve(SourceReservation::owed(id, true, false));
            remaining -= 1;
        }
        reserve_taps(&model, remaining, &candidates, &payable)
    }

    fn unmodified_scan(&self) -> Option<&ScannedSources> {
        self.scan
            .filter(|base| Arc::ptr_eq(&base.sources, &self.sources))
    }

    fn with_supply<T>(&self, policy: SourcePolicy, use_index: impl FnOnce(&SupplyIndex) -> T) -> T {
        let fixed = !policy.allows_activations();
        let build = || {
            if fixed {
                SupplyIndex::projected(
                    self.sources
                        .iter()
                        .map(|source| (source, true, std::iter::empty())),
                )
            } else {
                SupplyIndex::all(&self.sources)
            }
        };
        if let Some(base) = self.unmodified_scan() {
            let supply = if fixed {
                &base.fixed_supply
            } else {
                &base.supply
            };
            return use_index(supply.get_or_init(build));
        }
        use_index(&build())
    }

    /// Direct-class obligation shape, independent of whether `self.sources`
    /// has activated mana abilities.
    fn direct_shape<'a>(
        &self,
        obligations: &'a [Obligation],
        policy: SourcePolicy,
    ) -> Option<DirectPayment<'a>> {
        if self.has_life_pips(obligations, policy) {
            return None;
        }
        match obligations {
            [Obligation::Pay {
                cost,
                taps: Taps::None,
            }] => Some(DirectPayment {
                cost,
                split: None,
                taps: Taps::None,
            }),
            [Obligation::Pay {
                cost,
                taps: Taps::None,
            }, Obligation::Pay { cost: split, taps }]
                if policy.allows_activations()
                    && matches!(taps, Taps::Keyword | Taps::Any)
                    && split.purpose == cost.purpose
                    && split.mana_value == split.generic() =>
            {
                Some(DirectPayment {
                    cost,
                    split: Some(split),
                    taps: *taps,
                })
            }
            _ => None,
        }
    }

    /// Fixed mana is fungible within one spending purpose. A split tap
    /// adds capacity only if that permanent's mana cannot pay anything.
    fn direct_payable(&self, pool: &Mana, payment: &DirectPayment) -> bool {
        if payment.split.is_none() && pool.can_pay(payment.cost) {
            return true;
        }
        let mut total = pool.clone();
        let mut spare_taps = 0;
        for source in &*self.sources {
            let tap = source.direct_tap(payment.cost, payment.taps);
            if let Some(output) = tap.output {
                total.add(output);
            }
            spare_taps += u32::from(tap.spare());
        }
        payment.margin(&total, spare_taps).is_some()
    }

    /// The question as the direct answer reads it, or `None` when only the
    /// search is exact.
    ///
    /// Direct class: the obligations are one mana cost, optionally followed
    /// by one generic-only split of the same purpose that taps may pay
    /// (`help_obligations`), and no source offers a searched ability.
    /// Tapping a fixed source then only adds mana, and mana of one purpose
    /// only adds ways to pay, so affordability is one sum and the search's
    /// first witness is a single pass in source order. `FixedOnly` never
    /// searches abilities, so a lone cost is direct whatever the sources
    /// offer; it never taps for waterbend, so a split is not. The automatic
    /// prefix minimizes taps instead of taking them in order and stays with
    /// the search, as do counted taps, pending outputs and life.
    fn direct<'a>(
        &self,
        obligations: &'a [Obligation],
        policy: SourcePolicy,
    ) -> Option<DirectPayment<'a>> {
        let direct = self.direct_shape(obligations, policy)?;
        let searched = match policy {
            SourcePolicy::FixedOnly => false,
            SourcePolicy::All | SourcePolicy::ManaOnly => self
                .sources
                .iter()
                .any(|source| !source.abilities.is_empty()),
            SourcePolicy::AutomaticPrefix => true,
        };
        (!searched).then_some(direct)
    }

    /// The witness the search returns first, built without searching.
    ///
    /// The search spends as soon as the pool pays the cost and the split can
    /// still be covered afterwards, and until then taps the first fixed source
    /// whose tap leaves the whole payment possible. That skips only a
    /// worthless mana tap of a waterbend source the split needs. After the
    /// spend it covers the split the same way, preferring each source's mana
    /// tap to its waterbend tap. A feasible state stays feasible along this
    /// path, so the search never backtracks out of it and one pass in source
    /// order visits every decision it makes.
    fn direct_witness(&self, mut pool: Mana, payment: &DirectPayment) -> Option<Vec<PaymentStep>> {
        let cost = payment.cost;
        debug_assert!(
            cost.monocolored_hybrid().is_empty(),
            "monocolored hybrid pips must be announced before payment"
        );
        let owed = u32::from(cost.mana_value);
        let mut need = payment.split_generic();
        // Moving a fixed output into the pool leaves this slack unchanged.
        let mut total = pool.clone();
        let mut spare_taps = 0;
        let mut taps = Vec::with_capacity(self.sources.len());
        for source in self.sources.iter() {
            let tap = source.direct_tap(cost, payment.taps);
            if let Some(output) = tap.output {
                total.add(output);
            }
            spare_taps += u32::from(tap.spare());
            taps.push(tap);
        }
        let slack = payment.margin(&total, spare_taps)?;
        // What the untapped sources can still add towards the split.
        let mut ahead = taps.iter().map(|tap| tap.worth()).sum::<u32>();
        let mut tapped = vec![false; taps.len()];
        let mut path = Vec::new();
        let mut index = 0;
        while !(pool.can_pay(cost) && u32::from(pool.usable_total(cost)) - owed + ahead >= need) {
            let tap = *taps
                .get(index)
                .expect("a payable cost is paid before its fixed sources run out");
            let needed_for_split = tap.spare() && slack + spare_taps <= need;
            if let Some(output) = tap.output.filter(|_| !needed_for_split) {
                pool.add(output);
                ahead -= tap.worth();
                spare_taps -= u32::from(tap.spare());
                tapped[index] = true;
                path.push(PaymentStep::Fixed(tap.permanent));
            }
            index += 1;
        }
        path.push(PaymentStep::Spend);
        let Some(split) = payment.split else {
            return Some(path);
        };
        // Both costs have the same purpose and the split is generic, so every
        // legal spending choice leaves the same usable total. The witness
        // never chooses units or commits a hypothetical pool remainder.
        let mut have = u32::from(pool.usable_total(split)) - owed;
        for (tap, tapped) in taps.iter().zip(tapped) {
            if have >= need {
                break;
            }
            if tapped {
                continue;
            }
            let rest = ahead - tap.worth();
            match tap.output {
                Some(_) if have + tap.mana + rest >= need => {
                    have += tap.mana;
                    path.push(PaymentStep::Fixed(tap.permanent));
                }
                _ if tap.waterbend => {
                    need -= 1;
                    path.push(PaymentStep::Waterbend(tap.permanent));
                }
                _ => continue,
            }
            ahead = rest;
        }
        path.push(PaymentStep::Spend);
        Some(path)
    }

    /// A tap can supply fixed mana or pay a pip directly. Even ignoring
    /// competition between taps, the largest outputs must cover the pool's shortfall.
    /// Budgets below this lower bound have no witness. Other leading
    /// obligations retain the ordinary search's zero start.
    fn prefix_lower_bound(&self, pool: &Mana, obligations: &[Obligation]) -> usize {
        let Some(Obligation::Pay { cost, taps }) = obligations.first() else {
            return 0;
        };
        let mut need =
            u64::from(cost.mana_value).saturating_sub(u64::from(pool.usable_total(cost)));
        if need == 0 {
            return 0;
        }
        let convoke_pips = taps.convoke_pips(cost);
        let mut outputs: Vec<u64> = self
            .sources
            .iter()
            .filter(|source| source.untapped)
            .map(|source| {
                let fixed = source
                    .fixed
                    .as_ref()
                    .map_or(0, |output| u64::from(output.usable_total(cost)));
                let direct = source.pays_by_tap(*taps) && cost.generic() > 0
                    || !source.convoke_colors.intersection(convoke_pips).is_empty();
                fixed.max(u64::from(direct))
            })
            .collect();
        outputs.sort_unstable_by(|left, right| right.cmp(left));
        for (count, output) in outputs.into_iter().enumerate() {
            need = need.saturating_sub(output);
            if need == 0 {
                return count + 1;
            }
        }
        // No automatic prefix can fill the shortfall.
        self.sources.len() + 1
    }

    fn search(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
    ) -> Option<Vec<PaymentStep>> {
        let mut search = PaymentSearch::new(&obligations);
        // Offers need one executable witness, not a proof of the fewest taps.
        // Only a nested automatic prefix minimizes early commitments.
        if policy != SourcePolicy::AutomaticPrefix {
            return self.witness(
                PaymentSearchState {
                    resources: self.resources(),
                    pool,
                    life: self.life,
                    obligations,
                    prefix: None,
                },
                policy,
                &mut search,
            );
        }
        // Minimize taps before the first Spend without starving a saved caller.
        for budget in self.prefix_lower_bound(&pool, &obligations)..=self.sources.len() {
            search.clear_visited();
            if let Some(path) = self.witness(
                PaymentSearchState {
                    resources: self.resources(),
                    pool: pool.clone(),
                    life: self.life,
                    obligations: obligations.clone(),
                    prefix: Some(budget),
                },
                policy,
                &mut search,
            ) {
                return Some(path);
            }
        }
        None
    }
}

/// A pending payment owing only counted taps, and the permanents it already
/// holds for its other taps.
struct FreeTapPayment<'a> {
    cost: &'a TapCost,
    toward: Toward,
    held: SmallVec<[PermanentId; 2]>,
}

impl FreeTapPayment<'_> {
    fn suffices<A>(&self, game: &Game, player: PlayerId, payment: &Payment<A>) -> bool {
        game.tap_component_candidate_iter(player, &payment.operation, self.cost, self.toward)
            .filter(|id| !self.held.contains(id))
            .take(self.cost.count)
            .count()
            == self.cost.count
    }
}

/// A pending payment's hold on its own source, from what it still owes.
fn owed_reservation(payment: &Payment) -> Option<SourceReservation> {
    let Operation::Activation {
        source: ActivationSource::Permanent(permanent),
        ..
    } = payment.operation
    else {
        return None;
    };
    let owes = |how| payment.owes(&CostComponent::Source(how));
    Some(SourceReservation::owed(
        permanent,
        owes(How::Tapped),
        owes(How::Sacrificed) || owes(How::Exiled) || owes(How::Returned),
    ))
}

impl Game {
    /// Mana abilities resolve at once (CR 605.3a), so an output that depends
    /// on the game reads the board when offered: a branch between two
    /// immediate outputs, or X mana of one chosen color.
    pub(crate) fn current_mana_output(
        &self,
        effect: &Effect,
        frame: &EffectFrame,
        chosen: Option<&ValueChoice>,
    ) -> Option<Effect> {
        match effect {
            Effect::If {
                condition,
                then,
                otherwise,
            } if crate::state::card::is_mana_output(effect) => {
                let holds = match frame.source_ref() {
                    Some(source) => {
                        self.check_source_condition(condition, frame.controller, source)
                    }
                    None => self.check_static_condition(condition, frame.controller),
                };
                let branch = if holds { then } else { otherwise };
                Some(
                    self.current_mana_output(&branch[0], frame, chosen)
                        .unwrap_or_else(|| branch[0].clone()),
                )
            }
            // "Add X {G} or X {W}": each side reads the board on its own.
            Effect::ChooseOne { options } => {
                let mut options = options.clone();
                for option in &mut options {
                    let [effect] = option.as_mut_slice() else {
                        return None;
                    };
                    if let Some(output) = self.current_mana_output(effect, frame, chosen) {
                        *effect = output;
                    }
                }
                Some(Effect::ChooseOne { options })
            }
            Effect::AddMana {
                mana,
                amount,
                until_end_of_combat: false,
            } if !matches!(amount, EffectValue::Fixed(1)) => {
                let mut output = Mana::default();
                for _ in 0..self.effect_value(amount, frame) {
                    output.add(mana);
                }
                Some(Effect::add_mana(output))
            }
            Effect::AddOneColorManaValue {
                amount,
                chosen_color,
                creature_purposes,
                restriction,
            } => Some(crate::state::card::materialize_one_color_mana(
                self.effect_value(amount, frame),
                *chosen_color,
                creature_purposes,
                restriction.as_ref(),
                chosen,
            )),
            Effect::AddManaCombination {
                amount,
                colors,
                restriction,
            } => Some(crate::state::card::materialize_mana_combination(
                self.effect_value(amount, frame),
                colors,
                restriction.as_ref(),
            )),
            Effect::AddManaPerColor { predicate } => {
                let colors =
                    self.colors_among_permanents(frame.controller, predicate, Asker::Frame(frame));
                let mut output = Mana::default();
                for color in Color::COLORS {
                    output.mana[color as usize] = u8::from(colors & color.bit() != 0);
                }
                Some(Effect::add_mana(output))
            }
            Effect::AddManaOfType { of } => {
                let outputs: Vec<Mana> = self
                    .mana_types(of, frame)
                    .iter()
                    .map(|index| {
                        let mut mana = Mana::default();
                        mana.mana[index] = 1;
                        mana
                    })
                    .collect();
                Some(match <[Mana; 1]>::try_from(outputs) {
                    Ok([only]) => Effect::add_mana(only),
                    Err(outputs) if outputs.is_empty() => Effect::add_mana(Mana::default()),
                    Err(outputs) => Effect::mana_choice(outputs),
                })
            }
            _ => None,
        }
    }

    /// The types `of` names for the frame's controller as the board stands.
    fn mana_types(&self, of: &ManaTypeSource, frame: &EffectFrame) -> ManaTypeSet {
        let mut types = ManaTypeSet::EMPTY;
        match of {
            ManaTypeSource::ColorsAmong(predicate) => {
                let colors =
                    self.colors_among_permanents(frame.controller, predicate, Asker::Frame(frame));
                for color in Color::COLORS {
                    if colors & color.bit() != 0 {
                        types.insert(ManaTypeSet::of(color));
                    }
                }
            }
            ManaTypeSource::ColorsOfExiledWithSource => {
                if let Some(linked) = self.linked_ability_source(frame) {
                    let added = self.global_added_colors();
                    let colors = self.state.exiled_with(linked).fold(0, |colors, object| {
                        colors | self.state[object].color_bits() | added
                    });
                    for color in Color::COLORS {
                        if colors & color.bit() != 0 {
                            types.insert(ManaTypeSet::of(color));
                        }
                    }
                }
            }
            ManaTypeSource::CouldProduce(predicate) => {
                let sources: Vec<_> = self.with_layer_board(|board| {
                    board
                        .matching_permanents(self, frame.controller, predicate, Asker::Frame(frame))
                        .map(|(id, _)| (id, board.view_arc(id)))
                        .collect()
                });
                for (id, view) in sources {
                    let Some(permanent) = self.state.permanents[id].as_ref() else {
                        continue;
                    };
                    let mut source = EffectFrame::new(permanent.controller, Vec::new());
                    source.bind_source(Some(permanent.object), Some(permanent.object));
                    // Printed fixed outputs, basic lands' among them.
                    for ability in &view.mana_abilities {
                        types.insert(mana_types_of(&ability.mana));
                    }
                    for ability in &view.activated_abilities {
                        if ability.zone != ActivationZone::Battlefield {
                            continue;
                        }
                        for effect in &ability.effects {
                            self.add_producible_types(
                                effect,
                                &source,
                                permanent.chosen.as_deref(),
                                &mut types,
                            );
                        }
                    }
                }
            }
        }
        types
    }

    /// CR 106.7: the types `effect` would produce if it resolved now, costs and
    /// activation restrictions aside. Another "could produce" ability adds
    /// nothing of its own: every source it reads is already being read.
    fn add_producible_types(
        &self,
        effect: &Effect,
        frame: &EffectFrame,
        chosen: Option<&ValueChoice>,
        types: &mut ManaTypeSet,
    ) {
        if matches!(
            effect,
            Effect::AddManaOfType {
                of: ManaTypeSource::CouldProduce(_)
            }
        ) {
            return;
        }
        let current = self.current_mana_output(effect, frame, chosen);
        for mana in mana_output_choices(current.as_ref().unwrap_or(effect))
            .iter()
            .flatten()
        {
            types.insert(mana_types_of(mana));
        }
    }

    /// Resolve the announced text against the board at this point in payment.
    fn upfront_mana_outputs(
        &self,
        player: PlayerId,
        source: Option<ObjectId>,
        effect: &Effect,
        chosen: Option<&ValueChoice>,
    ) -> Vec<Mana> {
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.bind_source(source, source);
        let output = self.current_mana_output(effect, &frame, chosen);
        mana_output_choices(output.as_ref().unwrap_or(effect))
            .expect("an announced mana ability has a mana output")
    }

    pub(crate) fn capture_priority_mana(&mut self, player: PlayerId) {
        if self
            .card_capture
            .as_ref()
            .and_then(|cards| cards.exposure.as_ref())
            .is_none()
            || player != self.active_player()
        {
            return;
        }
        let model = self.payment_model(player, None);
        let (_, net) = model.source_bounds(
            &model.resources(),
            Some(model.life),
            |_, output| (0, u64::from(output.total())),
            |_, _, ability| (0, ability.max_net()),
            |_| false,
            |_, _| false,
        );
        let supply = net + u64::from(self.pooled_mana(player).total());
        if let Some(turn) = self
            .exposure_mut()
            .and_then(|capture| capture.mana_turns[player.0].last_mut())
        {
            turn.available = turn.available.max(turn.paid + supply);
        }
    }

    fn payment_model(&self, player: PlayerId, sacrifice: Option<PermanentId>) -> PaymentModel<'_> {
        if let Some((_, payment, _)) = self.paying() {
            let help = payment.help().for_remaining_cost(payment.mana().0);
            self.pending_payment_model(player, sacrifice, payment, help)
        } else {
            self.payment_model_with_help(player, sacrifice, Help::default(), None, None, false)
        }
    }

    fn pending_payment_model(
        &self,
        player: PlayerId,
        sacrifice: Option<PermanentId>,
        payment: &Payment,
        help: Help,
    ) -> PaymentModel<'_> {
        let graveyard = if payment.paying_mana() {
            let arrivals = self.graveyard_arrivals(player, payment).len();
            self.graveyard_shortfall(player, &payment.operation, Some(&payment.owed), arrivals)
        } else {
            None
        };
        self.payment_model_with_help(
            player,
            sacrifice,
            help,
            graveyard,
            self.announced_tapped_return(payment),
            !payment.paying_mana(),
        )
    }

    fn announced_tapped_return<A>(&self, payment: &Payment<A>) -> Option<TappedReturn> {
        if !payment.owes_mana() {
            return None;
        }
        TappedReturn::owed(
            &payment.owed,
            self.payment_source_object(&payment.operation),
        )
    }

    pub(super) fn payment_model_with_help(
        &self,
        player: PlayerId,
        sacrifice: Option<PermanentId>,
        help: Help,
        graveyard: Option<GraveyardExile>,
        tapped_return: Option<TappedReturn>,
        choosing_sacrifice: bool,
    ) -> PaymentModel<'_> {
        let mut model = self.pure_payment_model(player);
        let profile = self.with_layer_board(|board| board.arithmetic);
        model.coupled = CoupledPayment::new(
            self,
            player,
            profile,
            help,
            self.shared_payment_sources(player),
            graveyard,
            tapped_return,
        );
        // Delve and graveyard-exile costs read the cards a mana ability would
        // exile, and the coupled search does not simulate that exile: neither
        // shares the graveyard with one.
        if model.coupled.is_some() || help.delve.is_some() {
            model.life.graveyard = 0;
        }
        if let Some(source) = sacrifice {
            model.reserve(SourceReservation::owed(source, false, true));
        }
        // An announcement survives nested mana decisions in pending_choice;
        // its resources are owed in every phase, not only mana spending.
        if let Some(PendingChoice::Pay { player, payment }) = &self.pending_choice {
            self.reserve_announced_payment(*player, payment, &mut model);
        }
        self.reserve_mana_callers(player, &mut model);
        self.mark_help_taps(&mut model, help);
        if !choosing_sacrifice
            && model
                .coupled
                .as_ref()
                .is_some_and(|coupled| coupled.has_independent_return(&model.sources, profile))
        {
            model.coupled = None;
        }
        model
    }

    fn pure_payment_model(&self, player: PlayerId) -> PaymentModel<'_> {
        let scan = self.shared_payment_sources(player);
        PaymentModel {
            scan: Some(scan),
            cache: Some(&self.payment_cache),
            sources: scan.sources.clone(),
            life: self.life_budget(player),
            life_colors: self.life_payment_colors(player),
            coupled: None,
        }
    }

    /// Whether `player`'s pending payment has left CR 601.2g for CR 601.2h,
    /// announced or made during resolution (CR 608.2g).
    pub(crate) fn mana_abilities_closed(&self, player: PlayerId) -> bool {
        let announced = self.paying().is_some_and(|(payer, payment, _)| {
            payer == player && !payment.stage.mana_abilities_open()
        });
        let resolving = self.state.suspended_decision.as_ref().is_some_and(|s| {
            s.decisions().any(|decision| {
                matches!(decision, Decision::Payment(progress)
                    if progress.player == player && !progress.mana_abilities_open())
            })
        });
        announced || resolving
    }

    fn reserve_mana_callers(&self, player: PlayerId, model: &mut PaymentModel) {
        if let Some(suspended) = &self.state.suspended_decision {
            for decision in suspended.decisions().rev() {
                match decision {
                    Decision::ManaSpend {
                        player, completion, ..
                    } => {
                        if let SpendCompletion::Announced(payment) = completion.as_ref() {
                            self.reserve_announced_payment(*player, payment, model);
                        }
                    }
                    Decision::Payment(progress)
                        if progress.player == player && !progress.mana_abilities_open() =>
                    {
                        model.close_mana_abilities(
                            self,
                            self.with_layer_board(|board| board.arithmetic),
                            false,
                        );
                    }
                    Decision::ManaUpfront {
                        permanent,
                        activation,
                        sacrifice_remaining,
                        ..
                    } => {
                        model.reserve_mana_activation(
                            *permanent,
                            activation.tap_source,
                            activation.source_departure.is_some(),
                            activation.remove_counters,
                        );
                        for object in activation.sacrificed() {
                            if let Some(chosen) = self.state.permanent_of(object) {
                                model.reserve(SourceReservation::owed(chosen, false, true));
                            }
                        }
                        for object in activation.chosen.paid_as(How::Tapped) {
                            if let Some(chosen) = self.state.permanent_of(object) {
                                // The same activation may tap and then sacrifice an object.
                                // Once its choices are made, no nested ability may take it.
                                model.reserve_source(if *sacrifice_remaining == 0 {
                                    SourceReservation::owed(chosen, true, false)
                                } else {
                                    SourceReservation::tap(chosen)
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// CR 702.194a: check the mana left by each completing teamwork tap set.
    /// Independent mana sources can reserve these taps in the same model;
    /// ordered or suspended payments, and payments still owing a board cost,
    /// read the board with the taps applied.
    pub(super) fn retain_payable_teamwork_taps(
        &self,
        player: PlayerId,
        payment: &Payment,
        owed: i64,
        selected: &[ObjectId],
        candidates: &mut Vec<(PermanentId, i64)>,
    ) {
        if candidates.is_empty() {
            return;
        }
        let help = payment.help().for_remaining_cost(payment.mana().0);
        let model = self.pending_payment_model(player, None, payment, help);
        let pool = self.pooled_mana(player);
        let obligations = self.announced_obligations(player, payment, false, 0);
        let independent = model.coupled.is_none()
            && self.state.suspended_decision.is_none()
            && !payment.owed.iter().any(|component| {
                matches!(
                    component,
                    CostComponent::Sacrifice(..)
                        | CostComponent::ReturnToHand(..)
                        | CostComponent::Tap(..)
                )
            });
        let mut taps: Vec<_> = selected
            .iter()
            .filter_map(|object| self.state.permanent_of(*object))
            .collect();
        let mut can_finish = |&(id, power): &(PermanentId, i64)| {
            taps.push(id);
            let mut test = |taps: &[PermanentId]| {
                let on_board = || {
                    self.with_teamwork_tapped(taps)
                        .modeled_payment_possible(player, payment, None)
                };
                if !independent {
                    return on_board();
                }
                let mut remaining = model.clone();
                for &tap in taps {
                    remaining.reserve(SourceReservation::tap(tap));
                }
                let payable = remaining.payable(PaymentQuery::new(&pool, &obligations));
                debug_assert_eq!(
                    payable,
                    on_board(),
                    "teamwork tap reservation differs from board"
                );
                payable
            };
            let payable = self.any_teamwork_taps(
                &model,
                help.waterbend > 0,
                player,
                owed - power,
                &taps,
                &mut test,
            );
            taps.pop();
            payable
        };
        if candidates.len() == 1 {
            candidates.retain(can_finish);
            return;
        }
        // With no prior source reservations, equal power and mana profiles
        // leave the same supply, even across different printed creatures.
        let reps = if independent && model.unmodified_scan().is_some() {
            let mut classes = SourceClassCache::new(&model, &obligations, &[]);
            Some(
                candidates
                    .iter()
                    .enumerate()
                    .map(|(position, &(id, power))| {
                        let index = model.sources.iter().position(|s| s.permanent == id)?;
                        let rep =
                            classes.get_matching(index, power, ManaSource::same_payment_profile);
                        if rep.is_none() {
                            classes.insert(index, power, position);
                        }
                        rep
                    })
                    .collect(),
            )
        } else {
            self.interchangeable_permanent_reps(candidates.iter().map(|&(id, _)| Some(id)))
        };
        if let Some(reps) = reps {
            let mut answers = Vec::with_capacity(candidates.len());
            candidates.retain(|candidate| {
                let payable = match reps[answers.len()] {
                    Some(rep) => {
                        debug_assert_eq!(answers[rep], can_finish(candidate));
                        answers[rep]
                    }
                    None => can_finish(candidate),
                };
                answers.push(payable);
                payable
            });
        } else {
            candidates.retain(can_finish);
        }
    }

    /// What tapping each of `creatures`, beside its power, as part of casting
    /// `object` takes from the mana that pays for the spell.
    pub(super) fn spell_tap_uses(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: crate::flow::game::CastChoices,
        creatures: &[(PermanentId, i64)],
    ) -> Vec<TapUse> {
        // An assisting tap, another chosen cost, or a board that reads taps
        // can tell apart creatures that make the same mana.
        let mana_only = self
            .unpriced_spell_cost(object, cast)
            .is_some_and(|cost| self.spell_help(player, object, cast, &cost) == Help::default())
            && self
                .spell_cost_branches(object, cast)
                .iter()
                .flatten()
                .all(|part| matches!(part, CostComponent::Mana { .. }))
            && !self
                .with_layer_board(|board| board.arithmetic)
                .stateful_tap();
        let model = mana_only.then(|| {
            self.payment_model_with_help(player, None, Help::default(), None, None, false)
        });
        let Some(model) = model.filter(|model| model.coupled.is_none()) else {
            let reps =
                self.interchangeable_permanent_reps(creatures.iter().map(|&(id, _)| Some(id)));
            return (0..creatures.len())
                .map(|index| TapUse {
                    like: reps.as_ref().and_then(|reps| reps[index]),
                    free: false,
                })
                .collect();
        };
        let chosen = model.chosen_candidate_sets([]);
        let sources: Vec<_> = model
            .sources
            .iter()
            .filter(|source| {
                source.pays_tapped(false)
                    || chosen.iter().any(|ids| ids.contains(&source.permanent))
            })
            .collect();
        // The first creature of each kind: its position, power, and mana
        // source unless its tap is free.
        let mut kinds: Vec<(usize, i64, Option<&ManaSource>)> = Vec::new();
        creatures
            .iter()
            .enumerate()
            .map(|(index, &(id, power))| {
                let source = sources
                    .iter()
                    .find(|source| source.permanent == id)
                    .copied();
                let free = source.is_none() && !chosen.iter().any(|ids| ids.contains(&id));
                debug_assert!(!free || !model.tap_competes(id, false, false));
                let like = kinds
                    .iter()
                    .find(|&&(_, kind_power, kind)| {
                        kind_power == power
                            && match (kind, source) {
                                (Some(a), Some(b)) => {
                                    a.untapped == b.untapped
                                        && a.same_payment_profile(b)
                                        && chosen.iter().all(|ids| {
                                            ids.contains(&a.permanent) == ids.contains(&id)
                                        })
                                }
                                (None, None) => free,
                                _ => false,
                            }
                    })
                    .map(|&(position, ..)| position);
                if like.is_none() && (free || source.is_some()) {
                    kinds.push((index, power, source));
                }
                TapUse { like, free }
            })
            .collect()
    }

    /// Splits creatures a teamwork payment may tap into those whose tap can
    /// change the payment (`PaymentModel::tap_competes`), grouped by power and
    /// payment role, and those that tap free.
    pub(super) fn split_teamwork_taps(
        &self,
        model: &PaymentModel<'_>,
        waterbend: bool,
        player: PlayerId,
        tapped: &[PermanentId],
    ) -> (Vec<(i64, Vec<PermanentId>)>, Vec<(PermanentId, i64)>) {
        let stateful_tap = self
            .with_layer_board(|board| board.arithmetic)
            .stateful_tap();
        let (competing, plain): (Vec<_>, Vec<_>) = self
            .untapped_creature_powers(player, None, crate::state::payment::Toward::Teamwork)
            .filter(|(id, power)| *power > 0 && !tapped.contains(id))
            .partition(|&(id, _)| model.tap_competes(id, waterbend, stateful_tap));
        // A tap that changes the board is only like another when the two
        // permanents are; otherwise equal mana roles are enough.
        let reps = stateful_tap
            .then(|| self.interchangeable_permanent_reps(competing.iter().map(|&(id, _)| Some(id))))
            .flatten();
        let same_role = |left: usize, right: usize| {
            if stateful_tap {
                let class = |index| reps.as_ref().and_then(|reps| reps[index]).unwrap_or(index);
                return class(left) == class(right);
            }
            let (left, right) = (competing[left].0, competing[right].0);
            let source = |id| model.sources.iter().find(|source| source.permanent == id);
            source(left)
                .zip(source(right))
                .is_some_and(|(left, right)| left.same_payment_profile(right))
                && model.chosen_tap_uses(left).eq(model.chosen_tap_uses(right))
        };
        let mut kinds: Vec<(i64, Vec<PermanentId>)> = Vec::new();
        let mut leaders: Vec<usize> = Vec::new();
        for (index, &(id, power)) in competing.iter().enumerate() {
            match kinds
                .iter_mut()
                .zip(&leaders)
                .find(|((p, _), &leader)| *p == power && same_role(leader, index))
            {
                Some(((_, ids), _)) => ids.push(id),
                None => {
                    kinds.push((power, vec![id]));
                    leaders.push(index);
                }
            }
        }
        (kinds, plain)
    }

    fn shared_payment_sources(&self, player: PlayerId) -> &ScannedSources {
        let slot = &self.state.payment_sources[player.0];
        if let Some(scan) = slot.get() {
            debug_assert_eq!(
                *scan.sources,
                self.payment_sources(player),
                "stale payment sources"
            );
            return scan;
        }
        slot.get_or_init(|| Arc::new(ScannedSources::new(self.payment_sources(player))))
    }

    /// Resolve the fixed life suffixes through the actual event path,
    /// including damage prevention and life gain replacements.
    fn mana_suffix_life_delta(
        &self,
        player: PlayerId,
        object: ObjectId,
        suffix: &[Effect],
    ) -> Option<i32> {
        if is_payment_inert_mana_suffix(suffix) {
            return Some(0);
        }
        if !matches!(
            suffix,
            [Effect::GainLife {
                who: PlayerSelector::You | PlayerSelector::EachOpponent,
                amount: EffectValue::Fixed(_)
            }] | [Effect::DealDamage {
                what: ObjectSelector::Players(PlayerSelector::You),
                amount: EffectValue::Fixed(_),
                by: None,
            }]
        ) {
            return None;
        }
        let mut fork = self.fork_unobserved();
        *fork.state.suspended_decision_mut() = None;
        let mut frame = EffectFrame::new(player, suffix.to_vec());
        frame.bind_source(Some(object), Some(object));
        frame.completion = FrameCompletion::Continue;
        fork.run_frame(frame);
        let before = self.state.revisions();
        let after = fork.state.revisions();
        // A replacement choice or a write beyond the payer's life, an
        // opponent's life gain and turn history needs a game transition
        // before it can be included in the payment witness.
        if fork.state.suspended_decision.is_some()
            || fork.is_game_over()
            || self.state.players[1 - player.0].life > fork.state.players[1 - player.0].life
            || before
                != (crate::flow::game::Revisions {
                    life: before.life,
                    history: before.history,
                    ..after
                })
        {
            return None;
        }
        let life = self.state.players[player.0].life;
        Some(fork.state.players[player.0].life.saturating_sub(life))
    }

    /// Every permanent `player` controls as a mana source, before any
    /// reservation: a function of the game alone.
    fn payment_sources(&self, player: PlayerId) -> Vec<ManaSource> {
        let limits = LazyCell::new(|| self.activation_limits(player));
        let board = self.layer_board();
        let may_trigger = !self.state.delayed_triggers.is_empty()
            || board
                .mana_trigger_sources
                .iter()
                .any(|sources| !sources.is_empty());
        let triggers = LazyCell::new(|| self.mana_triggers(&board));
        let multipliers = board
            .arithmetic
            .mana_multipliers
            .then(|| self.tap_multipliers(player, &board).collect::<Vec<_>>());
        let kind = crate::state::card::Restriction::CantActivateAbilities;
        let restricted = self.state.effects.has_restriction(kind) || board.has_restriction(kind);
        let mut sources = Vec::with_capacity(self.state.zones.battlefield_objects(player).len());
        for permanent in self.iter_battlefield_permanents(player) {
            let Some(raw) = board.get(permanent) else {
                continue;
            };
            let source = self.state.permanents[permanent].as_ref().unwrap();
            let mut mana_source = ManaSource {
                permanent,
                object: source.object,
                untapped: !source.tapped,
                fixed: None,
                abilities: Vec::new(),
                keyword: false,
                convoke_colors: ManaTypeSet::EMPTY,
                owed: false,
                waterbend: !source.tapped && raw.has_waterbend_type(),
            };
            // Every permanent remains available for other costs (tap, sacrifice, waterbend).
            if !raw.has_activations()
                || (restricted && self.activations_prohibited_on(&board, permanent))
            {
                sources.push(mana_source);
                continue;
            }
            let can_tap = LazyCell::new(|| {
                !source.tapped
                    && (!source.without_continuous_control
                        || !self.summoning_sick_for_activation(&board, permanent, raw))
            });
            let multiplier = LazyCell::new(|| {
                multipliers.as_ref().map_or(1, |rules| {
                    self.matching_tap_multiplier(permanent, &board, rules.iter().copied())
                })
            });
            let matched = LazyCell::new(|| self.tap_bonuses(&triggers, player, permanent, raw));
            let tap_bonuses = || if may_trigger { matched.as_slice() } else { &[] };
            let characteristics = self.finalized_view(&board, player, permanent, raw);
            let (fixed, fixed_choice) = if !characteristics.mana_abilities.is_empty() && *can_tap {
                Self::fixed_tap_payment(&characteristics, *multiplier, tap_bonuses())
            } else {
                (None, None)
            };
            mana_source.fixed = fixed;
            for (index, ability) in characteristics.activated_abilities.iter().enumerate() {
                let Some((output, suffix)) = ability.mana_parts() else {
                    continue;
                };
                let tap_source = ability.taps_source();
                if (tap_source && !*can_tap)
                    || self
                        .check_activation_terms(player, source.object, ability)
                        .is_err()
                    || self.activation_used(source, ability, *limits)
                    || !source.can_pay_counters(ability, 0)
                {
                    continue;
                }
                let Some(mut outputs) = mana_output_choices(output) else {
                    continue;
                };
                let mut automatic = false;
                if tap_source {
                    let bonuses = tap_bonuses();
                    automatic = bonuses.is_empty() && !ability.mana_tap_needs_decision();
                    scale_mana_choices(&mut outputs, *multiplier);
                    outputs = production_alternatives(outputs, bonuses);
                }
                let chosen = self.mana_cost_choice(&board, player, permanent, ability);
                let remove_counters = ability.remove_counters();
                let source_departure = ability.source_departure();
                let life_cost = ability.life_cost();
                let life_delta = self.mana_suffix_life_delta(player, source.object, suffix);
                // A departing permanent takes the rules it supplies.
                let rule_source = self.supplies_payment_rules(source.object, raw)
                    || chosen.as_ref().is_some_and(|chosen| {
                        chosen.how == How::Sacrificed
                            && chosen.candidates.iter().any(|&candidate| {
                                board
                                    .get(candidate)
                                    .zip(self.permanent_object(candidate))
                                    .is_some_and(|(view, object)| {
                                        self.supplies_payment_rules(object, view)
                                    })
                            })
                    });
                mana_source.abilities.push(ManaActivation {
                    kind: ManaActivationKind::Activated(index),
                    automatic,
                    tap_source,
                    limited: ability.is_use_limited() || remove_counters.is_some(),
                    source_departure,
                    chosen,
                    counter_cost: remove_counters.map(|(kind, amount)| ManaCounterCost {
                        kind,
                        amount,
                        available: source.counter_count(kind),
                    }),
                    cost: ability.mana_cost.clone(),
                    outputs: outputs.into(),
                    life_cost,
                    life_delta: life_delta.unwrap_or(0),
                    graveyard_exile: ability.mana_graveyard_exile().map_or(0, u32::from),
                    facts: ActivationFacts {
                        funded_tap_cost: ability.tap_cost().is_some()
                            && ability.mana_cost.mana_value > 0,
                        exhaust_closes_reuse: ability.restrictions.exhaust && limits.reuse_exhaust,
                        counters: remove_counters.is_some() || ability.add_counters().is_some(),
                        life: life_cost > 0
                            || LifePayment::available(
                                &ability.mana_cost,
                                self.life_payment_colors_on(&board, player),
                            )
                            || !is_payment_inert_mana_suffix(suffix),
                        sacrifices: source_departure.is_some() || ability.sacrifice().is_some(),
                        rule_source,
                        read_source: source_departure.is_some()
                            && self.mana_output_reads(&board, player, permanent),
                        unverified_suffix: life_delta.is_none(),
                        reads: board.arithmetic.mana_ability_reads_board(
                            raw.activated_abilities.get(index).unwrap_or(ability),
                        ),
                    },
                });
            }
            if let Some(choice) = fixed_choice {
                mana_source.abilities.push(choice);
            }
            sources.push(mana_source);
        }
        sources
    }

    /// What a mana ability's chosen tap or sacrifice cost may pick on this
    /// board, before any other cost reserves a permanent.
    fn mana_cost_choice(
        &self,
        board: &LayerBoard,
        player: PlayerId,
        permanent: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> Option<ChosenObjects> {
        if let Some(tap) = ability.tap_cost() {
            let asker = Asker::if_present(self.permanent_object(permanent));
            return Some(ChosenObjects {
                how: How::Tapped,
                remaining: tap.count,
                candidates: self
                    .tap_cost_candidates(player, tap, asker, Some(permanent))
                    .collect::<Vec<_>>()
                    .into(),
            });
        }
        let sacrifice = ability.sacrifice()?;
        Some(ChosenObjects {
            how: How::Sacrificed,
            remaining: sacrifice.count,
            candidates: self
                .mana_sacrifice_candidates(board, player, permanent, sacrifice)
                .collect::<Vec<_>>()
                .into(),
        })
    }

    /// Permanents `player` controls that a mana ability of `source` may
    /// sacrifice: matching ones, other than the source for "another".
    fn mana_sacrifice_candidates<'a>(
        &'a self,
        board: &'a LayerBoard,
        player: PlayerId,
        source: PermanentId,
        cost: &'a SacrificeCost,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        let asker = Asker::if_present(self.permanent_object(source));
        board
            .matching_permanents(self, player, &cost.predicate, asker)
            .map(|(candidate, _)| candidate)
            .filter(move |&candidate| !(cost.another && candidate == source))
            .filter(|&candidate| self.can_be_sacrificed(candidate))
    }

    /// Withhold the source's own costs and the chosen permanents from
    /// conflicting mana abilities. The board still shows them before payment.
    fn reserve_announced_payment(
        &self,
        player: PlayerId,
        payment: &Payment,
        model: &mut PaymentModel,
    ) {
        if !payment.stage.mana_abilities_open() {
            let awaiting = self.awaiting_return_needs_tap(player, payment);
            model.close_mana_abilities(
                self,
                self.with_layer_board(|board| board.arithmetic),
                awaiting,
            );
        }
        if let Some(reservation) = owed_reservation(payment) {
            model.reserve(reservation);
        }
        let grantors = payment.owed.iter().filter_map(|component| match component {
            CostComponent::ExileGrantor(object) => Some((*object, false, true)),
            CostComponent::TapGrantor(object) => Some((*object, true, false)),
            _ => None,
        });
        let chosen = payment
            .receipt
            .contributions()
            .iter()
            .filter_map(|paid| match paid.how {
                How::Sacrificed | How::Returned | How::Exiled => Some((paid.object, false, true)),
                How::Tapped if paid.toward.is_counted_tap() => Some((paid.object, true, false)),
                _ => None,
            });
        for (object, tap, leaves) in chosen.chain(grantors) {
            if let Some(permanent) = self.state.permanent_of(object) {
                model.reserve(SourceReservation::owed(permanent, tap, leaves));
            }
        }
    }

    fn operation_tapped_return<A: Borrow<EffectiveActivation>>(
        &self,
        operation: &Operation<A>,
    ) -> Option<TappedReturn> {
        let Operation::Activation { ability, .. } = operation else {
            return None;
        };
        ability.borrow().costs.iter().find_map(|cost| match cost {
            PaymentCost::ReturnToHand(cost) if cost.predicate.tapped => Some(TappedReturn {
                source: self.payment_source_object(operation),
                cost: Box::new(cost.clone()),
            }),
            _ => None,
        })
    }

    /// The pending payment is reserved by every model. Hold a prospective
    /// activation's own costs separately so matching can reuse the scan
    /// index without taking a private copy of the source list.
    fn announced_model(
        &self,
        player: PlayerId,
        operation: &Operation<impl Borrow<EffectiveActivation>>,
        help: Help,
    ) -> Option<(PaymentModel<'_>, [Option<SourceReservation>; 2], LifeCost)> {
        if let Some((_, payment, _)) = self.paying() {
            let model = self.pending_payment_model(player, None, payment, help);
            return Some((model, [None; 2], payment.life_cost()));
        }
        let Operation::Activation {
            source, ability, ..
        } = operation
        else {
            return None;
        };
        let ability = ability.borrow();
        let source = if let ActivationSource::Permanent(permanent) = source {
            Some(SourceReservation::owed(
                *permanent,
                ability.taps_source(),
                ability.source_leaves(),
            ))
            .filter(|cost| cost.sacrifice())
        } else {
            None
        };
        let grantor = if ability.has_grantor_cost() {
            Some(SourceReservation::owed(
                self.state
                    .permanent_of(ability.acquired?.attachment?.grantor)?,
                ability.taps_grantor(),
                ability.exiles_grantor(),
            ))
        } else {
            None
        };
        let graveyard = self.graveyard_shortfall(player, operation, None, 0);
        let tapped_return = self.operation_tapped_return(operation);
        let model =
            self.payment_model_with_help(player, None, help, graveyard, tapped_return, false);
        Some((model, [source, grantor], ability.life_cost().into()))
    }

    pub(super) fn life_payment_colors(&self, player: PlayerId) -> u8 {
        self.life_payment_colors_on(&self.layer_board(), player)
    }

    /// Colors whose pips `player` may pay two life for, from every
    /// functioning rule and effect.
    pub(super) fn life_payment_colors_on(&self, board: &LayerBoard, player: PlayerId) -> u8 {
        use crate::state::effect::Modification;
        let color = |modification: &Modification| match modification {
            Modification::PayLifeForMana(color) => color.bit(),
            _ => 0,
        };
        let from_rules = board.player_modifications[player.0]
            .iter()
            .filter(|rule| rule.applies(self))
            .fold(0, |colors, rule| colors | color(&rule.modification));
        self.player_effects(player)
            .fold(from_rules, |colors, effect| {
                colors | color(&effect.modification)
            })
    }

    pub(crate) fn offers_life_for_mana(&self, player: PlayerId, cost: &ManaCost) -> bool {
        LifePayment::available(cost, self.life_payment_colors(player))
    }

    fn payment_life_owed(&self, player: PlayerId) -> LifeCost {
        if let Some(SuspendedResolution {
            decision: Decision::Payment(progress),
            ..
        }) = &self.state.suspended_decision
        {
            if progress.player == player
                && matches!(progress.current(), Some(CostComponent::Mana { .. }))
            {
                return progress.tail_life_cost();
            }
        }
        self.paying()
            .map_or(LifeCost::default(), |(payer, payment, _)| {
                if payer == player {
                    payment.life_cost()
                } else {
                    LifeCost::default()
                }
            })
    }

    fn payment_obligations(&self, player: PlayerId) -> Vec<Obligation> {
        self.payment_obligations_up_to(player, false, false)
    }

    fn payment_obligations_for(
        &self,
        player: PlayerId,
        model: &PaymentModel<'_>,
    ) -> Vec<Obligation> {
        self.payment_obligations_up_to(player, false, model.coupled.is_some())
    }

    fn native_mana_obligations(&self, player: PlayerId) -> Vec<Obligation> {
        self.payment_obligations_up_to(player, true, false)
    }

    fn payment_obligations_up_to(
        &self,
        player: PlayerId,
        native_only: bool,
        coupled: bool,
    ) -> Vec<Obligation> {
        let mut result = Vec::new();
        let mut spending_upfront = false;
        for decision in self
            .state
            .suspended_decision
            .iter()
            .flat_map(|suspended| suspended.decisions().rev())
            .filter(|decision| decision.player() == player)
        {
            // The spend decision carries the unpaid part of its immediate
            // caller's fee. The rest of that activation is still owed.
            let fee_in_spend = std::mem::take(&mut spending_upfront);
            match decision {
                Decision::ManaSpend {
                    cost, completion, ..
                } => {
                    if native_only && !matches!(completion.as_ref(), SpendCompletion::Upfront(_)) {
                        break;
                    }
                    result.push(Obligation::mana(cost.clone()));
                    match completion.as_ref() {
                        SpendCompletion::Upfront(_) => spending_upfront = true,
                        SpendCompletion::Announced(payment) => {
                            result.extend(Obligation::life(payment.life_cost()))
                        }
                        SpendCompletion::Resolution(progress) => {
                            result.extend(Obligation::life(progress.tail_life_cost()))
                        }
                        SpendCompletion::Foretell(_) | SpendCompletion::Suspend(_) => {}
                    }
                }
                Decision::ManaUpfront {
                    permanent,
                    activation,
                    tap_remaining,
                    sacrifice_remaining,
                    ..
                } => {
                    let source = self.state.permanents[*permanent].as_ref();
                    let mut outputs = source.map_or_else(Vec::new, |source| {
                        self.upfront_mana_outputs(
                            player,
                            Some(source.object),
                            &activation.output,
                            source.chosen.as_deref(),
                        )
                    });
                    if source.is_some() && activation.tap_source {
                        let board = self.layer_board();
                        let bonuses = self.tap_bonuses(
                            &self.mana_triggers(&board),
                            player,
                            *permanent,
                            board.view(*permanent),
                        );
                        let factor = self.tap_multiplier(player, *permanent);
                        scale_mana_choices(&mut outputs, factor);
                        outputs = production_alternatives(outputs, &bonuses);
                    }
                    result.extend(
                        self.upfront_object_costs(
                            player,
                            *permanent,
                            activation,
                            *tap_remaining,
                            *sacrifice_remaining,
                        )
                        .map(Obligation::Choose),
                    );
                    let life_delta = source
                        .and_then(|source| {
                            self.mana_suffix_life_delta(player, source.object, &activation.suffix)
                        })
                        .unwrap_or(0);
                    if activation.graveyard_exile > 0 {
                        result.push(Obligation::Exile(activation.graveyard_exile.into()));
                    }
                    if !fee_in_spend {
                        result.push(Obligation::mana(activation.mana_cost.clone()));
                    }
                    result.push(Obligation::Output {
                        choices: outputs.into(),
                        life_cost: activation.life,
                        life_delta,
                    });
                }
                Decision::Payment(_) if native_only => break,
                Decision::Payment(progress) if !progress.can_decline() => {
                    if let Some(CostComponent::Mana { cost, help }) = progress.owed.first() {
                        if coupled {
                            let permissions = progress.mana_permissions(*help, cost);
                            result.extend(self.cost_obligations(
                                player,
                                cost,
                                permissions,
                                progress.tail_life_cost(),
                                coupled,
                            ));
                        } else {
                            result.push(Obligation::Pay {
                                cost: cost.clone(),
                                taps: if progress.waterbends() {
                                    Taps::Any
                                } else {
                                    Taps::None
                                },
                            });
                            result.extend(Obligation::life(progress.tail_life_cost()));
                        }
                    }
                }
                _ => {}
            }
        }
        if !native_only {
            if let Some((payer, payment, CostComponent::Mana { .. })) = self.paying() {
                if payer == player {
                    result.extend(self.announced_obligations(player, payment, coupled, 0));
                }
            }
        }
        result
    }

    pub(crate) fn can_activate_mana_ability(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
    ) -> bool {
        let base = self.payment_model(player, None);
        let Some(source_index) = base
            .sources
            .iter()
            .position(|source| source.permanent == permanent)
        else {
            return false;
        };
        let Some(ability_pos) = base.sources[source_index]
            .abilities
            .iter()
            .position(|ability| ability.kind == ManaActivationKind::Activated(ability_index))
        else {
            return false;
        };
        base.payable(
            PaymentQuery::new(
                &self.pooled_mana(player),
                &self.payment_obligations_for(player, &base),
            )
            .activating(source_index, ability_pos),
        )
    }

    /// Legal activated mana abilities in source and ability order. Sources in
    /// the same purpose-projected equivalence class share one feasibility check
    /// while preserving exact action identities and order; debug builds verify
    /// every deduplicated source against an independent query.
    #[cfg(test)]
    fn mana_ability_actions(&self, player: PlayerId, include_simple_taps: bool) -> Vec<Action> {
        let model = self.payment_model(player, None);
        self.mana_ability_actions_with(&model, player, include_simple_taps)
    }

    fn mana_ability_actions_with(
        &self,
        base: &PaymentModel<'_>,
        player: PlayerId,
        include_simple_taps: bool,
    ) -> Vec<Action> {
        let mut active_sources = base.sources.iter().filter(|s| {
            s.abilities
                .iter()
                .any(|a| include_simple_taps || !a.automatic)
        });
        if active_sources.next().is_none() {
            return Vec::new();
        }
        let pending_obligations = self.payment_obligations_for(player, base);
        let multiple = active_sources.next().is_some();
        let rules_reps = base
            .coupled
            .as_ref()
            .filter(|_| multiple)
            .and_then(|coupled| coupled.graveyard_source_reps(&base.sources, include_simple_taps));
        let dedup = multiple && (base.coupled.is_none() || rules_reps.is_some());
        let pool = self.pooled_mana(player);
        let check_ability = |source_index, pos| {
            base.payable(
                PaymentQuery::new(&pool, &pending_obligations).activating(source_index, pos),
            )
        };
        let mut cache = dedup.then(|| SourceClassCache::new(base, &pending_obligations, &[]));
        let mut actions = Vec::new();
        for (source_index, source) in base.sources.iter().enumerate() {
            if !source
                .abilities
                .iter()
                .any(|a| include_simple_taps || !a.automatic)
            {
                continue;
            }
            let Some(cache) = cache
                .as_mut()
                .filter(|_| source.abilities.len() <= u64::BITS as usize)
            else {
                for (pos, ability) in source.abilities.iter().enumerate() {
                    if (include_simple_taps || !ability.automatic)
                        && check_ability(source_index, pos)
                    {
                        actions.extend(ability.kind.step(source.permanent).action(player));
                    }
                }
                continue;
            };
            let auto_mask = if include_simple_taps {
                0_u64
            } else {
                source
                    .abilities
                    .iter()
                    .enumerate()
                    .fold(0_u64, |mask, (pos, a)| {
                        if a.automatic {
                            mask | (1_u64 << pos)
                        } else {
                            mask
                        }
                    })
            };
            let key = (
                auto_mask,
                rules_reps
                    .as_ref()
                    .map(|reps| reps[source_index].unwrap_or(source_index)),
            );
            let feasible_mask = if let Some(cached) = cache.get(source_index, key) {
                #[cfg(debug_assertions)]
                for (pos, ability) in source.abilities.iter().enumerate() {
                    if !include_simple_taps && ability.automatic {
                        continue;
                    }
                    debug_assert_eq!(
                        cached & (1_u64 << pos) != 0,
                        check_ability(source_index, pos),
                        "deduplicated mana ability feasibility differed from exact witness"
                    );
                }
                cached
            } else {
                let mut mask = 0_u64;
                for (pos, ability) in source.abilities.iter().enumerate() {
                    if (include_simple_taps || !ability.automatic)
                        && check_ability(source_index, pos)
                    {
                        mask |= 1_u64 << pos;
                    }
                }
                cache.insert(source_index, key, mask);
                mask
            };
            for (pos, ability) in source.abilities.iter().enumerate() {
                if (include_simple_taps || !ability.automatic)
                    && feasible_mask & (1_u64 << pos) != 0
                {
                    actions.extend(ability.kind.step(source.permanent).action(player));
                }
            }
        }
        actions
    }

    /// Append fixed sources after the ordinary offers. A committed payment
    /// must still have a witness after the tap, including any saved callers.
    pub(crate) fn append_mana_floats(&self, player: PlayerId, actions: &mut Vec<Action>) {
        if self.mana_float_mode(player).is_off()
            || (self.automatic_mana_payment(player)
                && (self.pending_choice.is_some() || self.state.suspended_decision.is_some()))
        {
            return;
        }
        self.append_fixed_mana_actions(player, &self.payment_model(player, None), actions);
    }

    fn append_fixed_mana_actions(
        &self,
        player: PlayerId,
        model: &PaymentModel,
        actions: &mut Vec<Action>,
    ) {
        let obligations = self.payment_obligations_for(player, model);
        let ordinary_len = actions.len();
        for (index, source) in model.sources.iter().enumerate().filter(|(_, s)| s.untapped) {
            let tap = Action::TapForMana {
                player,
                permanent: source.permanent,
            };
            if actions[..ordinary_len].contains(&tap) {
                continue;
            }
            let payable = if let Some(output) = &source.fixed {
                obligations.is_empty()
                    || model.fixed_tap_payable(
                        source.permanent,
                        output,
                        self.pooled_mana(player),
                        obligations.clone(),
                    )
            } else if let Some(pos) = source
                .abilities
                .iter()
                .position(|a| a.kind == ManaActivationKind::FixedTap)
            {
                obligations.is_empty()
                    || model.payable(
                        PaymentQuery::new(&self.pooled_mana(player), &obligations)
                            .activating(index, pos),
                    )
            } else {
                false
            };
            if payable {
                actions.push(tap);
            }
        }
    }

    /// Whether the seat deciding for `player` was set up with mana tap offers.
    pub(crate) fn offers_extra_payment_taps(&self, player: PlayerId) -> bool {
        !self.mana_float_mode(player).is_off() && !self.automatic_mana_payment(player)
    }

    pub(crate) fn automatic_mana_payment(&self, player: PlayerId) -> bool {
        self.mana_payment != [ManaPayment::Manual; 2]
            && self.mana_payment[self.decision_controller(player).0] == ManaPayment::Auto
    }

    /// Follow one step of the live payment witness. The automatic payer pays
    /// mana with mana and never picks an object: units of one mana class are
    /// interchangeable, creatures and cards are not. Every other component is
    /// the player's, and so is a convoke or improvise tap or a delve exile
    /// when mana alone cannot pay; the payer resumes once it can. Waterbend
    /// taps are the one exception and are still made for the player. Optional
    /// costs still offer Pay/Decline, and a deliberate priority float still
    /// chooses its output.
    pub(crate) fn automatic_payment_action(
        &self,
        space: &ActionSpace,
    ) -> Result<Option<Action>, AgentError> {
        let Some(player) = space
            .player
            .filter(|&player| self.automatic_mana_payment(player))
        else {
            return Ok(None);
        };
        // Whether convoke, improvise or delve may pay part of this mana step.
        let helped = match self.state.suspended_decision.as_ref().map(|s| &s.decision) {
            Some(Decision::Payment(progress)) if !progress.can_decline() => false,
            Some(Decision::ManaUpfront { .. }) => false,
            // The most specific unit that can pay goes first, so mana only
            // this kind of cost can use is not left floating beside
            // ordinary mana; a rider this cost would waste goes last. The
            // offers keep their order: this is the automatic payer's choice.
            Some(Decision::ManaSpend { cost, .. }) => {
                let order = |choice: &ManaSpendChoice| {
                    choice
                        .unit
                        .classes()
                        .first()
                        .map_or(SpendOrder::Ordinary, |(class, _)| {
                            class.spend_order(&cost.purpose)
                        })
                };
                let choices = self.mana_spend_choices(player, cost);
                let mode = (0..choices.len()).min_by_key(|mode| order(&choices[*mode]));
                return Ok(mode.and_then(|mode| space.actions.get(mode)).cloned());
            }
            Some(Decision::ManaChoice {
                choices, resume, ..
            }) if resume.is_some() || self.pending_choice.is_some() => {
                if space.actions.len() == 1 {
                    return Ok(space.actions.first().cloned());
                }
                let model = self.payment_model(player, None);
                return Ok(space
                    .actions
                    .iter()
                    .min_by_key(|action| {
                        let Action::ChooseMode { mode, .. } = action else {
                            unreachable!()
                        };
                        self.mana_choice_plan(player, &model, choices, *mode)
                            .map_or(usize::MAX, |remaining| remaining.len())
                    })
                    .cloned());
            }
            None => match self.paying() {
                Some((_, _, CostComponent::Mana { help, .. })) => help.keyworded(),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        if space
            .actions
            .iter()
            .any(|action| matches!(action, Action::ChooseMode { .. }))
        {
            return Ok(None);
        }
        // Which creature to tap and return is the player's pick (CR 702.188a).
        if self.paying().is_some_and(|(player, payment, _)| {
            payment.paying_mana() && self.awaiting_return_needs_tap(player, payment)
        }) {
            return Ok(None);
        }
        if let Some(pay) = space
            .actions
            .iter()
            .find(|a| matches!(a, Action::PayCost { .. }))
        {
            return Ok(Some(pay.clone()));
        }
        // Mana alone cannot pay: which creature or artifact to tap, or card
        // to exile, is the player's pick.
        // A committed resolution cost may still owe objects, such as the
        // second creature of "tap three": that pick is the player's too.
        let owes_objects = matches!(
            self.state.suspended_decision.as_ref().map(|s| &s.decision),
            Some(Decision::Payment(progress))
                if !matches!(progress.owed.first(), Some(CostComponent::Mana { .. }))
        );
        if helped || owes_objects {
            return Ok(None);
        }
        // Every offered waterbend tap preserves a witness for the full remainder.
        if let Some(tap) = space
            .actions
            .iter()
            .find(|a| matches!(a, Action::WaterbendTap { .. }))
        {
            return Ok(Some(tap.clone()));
        }
        let model = self.payment_model(player, None);
        let path = model
            .plan(
                self.pooled_mana(player),
                self.payment_obligations_for(player, &model),
                SourcePolicy::All,
            )
            .ok_or_else(|| AgentError("committed cost has no payment witness".into()))?;
        let waterbends = match &self.state.suspended_decision {
            Some(suspended) => matches!(
                &suspended.decision,
                Decision::Payment(progress) if progress.waterbends()
            ),
            None => self
                .paying()
                .is_some_and(|(_, payment, _)| payment.waterbends()),
        };
        let next = if waterbends {
            // Mana abilities are activated before a tap pays (CR 601.2g-h),
            // wherever the witness names them.
            path.iter()
                .find(|step| {
                    matches!(
                        step,
                        PaymentStep::Fixed(_) | PaymentStep::Activate(..) | PaymentStep::Output(_)
                    )
                })
                .or_else(|| path.iter().find(|step| !matches!(step, PaymentStep::Spend)))
        } else {
            path.first()
        };
        let next = next.ok_or_else(|| AgentError("committed payment has no next step".into()))?;
        Ok(match next {
            PaymentStep::Spend => Some(Action::PayCost { player }),
            step => step.action(player),
        })
    }

    pub(crate) fn mana_float_mode(&self, player: PlayerId) -> ManaFloats {
        if self.mana_floats == [ManaFloats::Off; 2] {
            return ManaFloats::Off;
        }
        self.mana_floats[self.decision_controller(player).0]
    }

    fn has_mana_floats(&self, player: PlayerId) -> bool {
        let mut taps = Vec::new();
        self.append_mana_floats(player, &mut taps);
        !taps.is_empty()
    }

    fn payment_reads_spent_colors(&self, payment: &Payment) -> bool {
        use crate::cards::content_pack::{spent_mana_read, SpentManaRead};
        let reads_colors = |object| {
            self.observed_source_definition(object)
                .and_then(spent_mana_read)
                == Some(SpentManaRead::Colors)
        };
        self.payment_source_object(&payment.operation)
            .is_some_and(reads_colors)
            || (matches!(payment.operation, Operation::Spell { .. })
                && self
                    .trigger_index()
                    .objects_for(crate::flow::event::EventKind::SpellCast)
                    .any(reads_colors))
    }

    pub(crate) fn clear_staged_announced_actions(&self) {
        *self.staged_announced.borrow_mut() = None;
    }

    pub(crate) fn stage_announced_mana_actions(&self, player: PlayerId, actions: Vec<Action>) {
        if self.state.suspended_decision.is_some() {
            return;
        }
        *self.staged_announced.borrow_mut() = Some(StagedAnnouncedActions {
            player,
            floats: self.mana_float_mode(player),
            automatic: self.automatic_mana_payment(player),
            actions,
        });
    }

    /// Consume the actions just computed by `advance_payment` when publishing
    /// the pending `Pay` space; recompute fresh whenever no staged entry is
    /// present or player payment settings changed.
    pub(crate) fn take_announced_mana_actions(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<Action> {
        let staged = self.staged_announced.borrow_mut().take();
        if let Some(entry) = staged.filter(|entry| {
            self.state.suspended_decision.is_none()
                && entry.player == player
                && entry.floats == self.mana_float_mode(player)
                && entry.automatic == self.automatic_mana_payment(player)
        }) {
            debug_assert_eq!(
                entry.actions,
                self.compute_announced_mana_actions(player, payment, None),
                "stale staged announced_mana_actions"
            );
            return entry.actions;
        }
        self.compute_announced_mana_actions(player, payment, Some(&self.state.help_taps))
    }

    /// Web-slinging returns a creature tapped by now, possibly for this
    /// spell's own mana (CR 702.188a, 601.2h). While none is tapped, the mana
    /// step stays open so the player can tap one for mana.
    pub(super) fn awaiting_return_needs_tap(&self, player: PlayerId, payment: &Payment) -> bool {
        payment.owed.iter().any(|component| {
            matches!(component, CostComponent::ReturnToHand(cost, toward) if cost.predicate.tapped
                && self
                    .sacrifice_payment_candidates(player, payment, How::Returned, cost, *toward, None)
                    .next()
                    .is_none())
        })
    }

    pub(super) fn compute_announced_mana_actions(
        &self,
        player: PlayerId,
        payment: &Payment,
        retained: Option<&RetainedHelpTaps>,
    ) -> Vec<Action> {
        let cost = payment.mana().0;
        let extra = self.offers_extra_payment_taps(player);
        let model = self.payment_model(player, None);
        let explicit = extra || payment.waterbends() || model.coupled.is_some();
        let pool = self.pooled_mana(player);
        let mut actions = self.mana_ability_actions_with(&model, player, explicit);
        actions.extend(
            self.life_payments_for_announced(player, payment, &model, &pool)
                .into_iter()
                .map(|life| life.action(player)),
        );
        let awaiting = payment.paying_mana() && self.awaiting_return_needs_tap(player, payment);
        let help = self.help_actions(
            player,
            payment,
            retained.filter(|_| model.coupled.is_none()),
        );
        let (fixed_payable, can_pay) = self.automatic_payability(&model, &pool, player, cost);
        if !payment.waterbends() || awaiting || model.coupled.is_some() {
            if let PaymentTaps::Choose(taps) = self.useful_payment_taps(
                &model,
                &pool,
                player,
                cost,
                payment.help(),
                TapOptions {
                    fixed_payable,
                    explicit,
                    other_choice: !actions.is_empty() || !help.is_empty() || !can_pay,
                    need_taps: false,
                },
            ) {
                actions.extend(taps);
            }
        }
        actions.extend(help);
        if can_pay && !awaiting {
            actions.push(Action::PayCost { player });
        }
        self.append_mana_floats(player, &mut actions);
        actions
    }

    fn life_payments_for_announced(
        &self,
        player: PlayerId,
        payment: &Payment,
        model: &PaymentModel,
        pool: &Mana,
    ) -> Vec<LifePayment> {
        let cost = payment.mana().0;
        model
            .life
            .substitutions(cost, model.life_colors, payment.life())
            .filter(|&life| {
                let mut after = payment.clone();
                life.apply(&mut after.owed);
                let owed = self.announced_obligations(player, &after, model.coupled.is_some(), 0);
                model.payable(PaymentQuery::new(pool, &owed))
            })
            .collect()
    }

    pub(super) fn announced_life_payment_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        let choice = self
            .life_payments_for_announced(
                player,
                payment,
                &self.payment_model(player, None),
                &self.pooled_mana(player),
            )
            .into_iter()
            .find(|choice| choice.mode() == mode)
            .ok_or_else(|| AgentError("illegal life payment for mana".into()))?;
        let mut payment = payment.clone();
        choice.apply(&mut payment.owed);
        self.advance_payment(player, payment)
    }

    /// Resolution payments share the mana and life offers of announced costs.
    pub(crate) fn resolution_mana_actions(
        &self,
        player: PlayerId,
        payment: &crate::flow::payment::PaymentProgress,
        cost: &ManaCost,
        permissions: crate::flow::payment::CostPermissionContext,
        tail_payable: bool,
    ) -> Vec<Action> {
        let model = self.payment_model(player, None);
        let pool = self.pooled_mana(player);
        let (fixed_payable, auto_can_pay) = self.automatic_payability(&model, &pool, player, cost);
        let can_pay = tail_payable && auto_can_pay;
        let extra = self.offers_extra_payment_taps(player);
        let explicit = !can_pay || payment.waterbends() || extra || model.coupled.is_some();
        let mut actions = self.mana_ability_actions_with(&model, player, explicit);
        if tail_payable {
            actions.extend(
                self.resolution_life_payments(payment, &model, &pool, cost, permissions)
                    .into_iter()
                    .map(|life| life.action(player)),
            );
        }
        let help_actions: Vec<Action> =
            if tail_payable && (!permissions.help.is_empty() || permissions.waterbend > 0) {
                self.help_taps(
                    player,
                    cost,
                    permissions,
                    &self.waterbend_candidates(player),
                )
                .into_iter()
                .map(|(permanent, _)| Action::WaterbendTap { player, permanent })
                .collect()
            } else {
                Vec::new()
            };
        if tail_payable
            && (model.coupled.is_some()
                || (!payment.waterbends() && !self.automatic_mana_payment(player)))
        {
            if let PaymentTaps::Choose(taps) = self.useful_payment_taps(
                &model,
                &pool,
                player,
                cost,
                permissions.help,
                TapOptions {
                    fixed_payable,
                    explicit,
                    other_choice: !actions.is_empty() || !help_actions.is_empty() || !can_pay,
                    need_taps: false,
                },
            ) {
                actions.extend(taps);
            }
        }
        actions.extend(help_actions);
        if can_pay {
            actions.push(Action::PayCost { player });
        }
        if payment.can_decline() {
            actions.push(Action::Decline { player });
        }
        self.append_mana_floats(player, &mut actions);
        actions
    }

    fn resolution_life_payments(
        &self,
        payment: &crate::flow::payment::PaymentProgress,
        model: &PaymentModel,
        pool: &Mana,
        cost: &ManaCost,
        permissions: CostPermissionContext,
    ) -> Vec<LifePayment> {
        let life = payment.tail_life_cost();
        model
            .life
            .substitutions(cost, model.life_colors, life.amount)
            .filter(|&choice| {
                let owed = self.cost_obligations(
                    payment.player,
                    &choice.pip.remaining(cost),
                    permissions,
                    life.substitute(choice),
                    model.coupled.is_some(),
                );
                model.payable(PaymentQuery::new(pool, &owed))
            })
            .collect()
    }

    pub(super) fn resolution_life_payment(
        &self,
        payment: &crate::flow::payment::PaymentProgress,
        frame: &EffectFrame,
        mode: usize,
    ) -> Result<LifePayment, AgentError> {
        if let Some(CostComponent::Mana { cost, help }) = payment.current() {
            if self.can_pay_remaining_tail(payment, frame) {
                let player = payment.player;
                let permissions = payment.mana_permissions(*help, cost);
                if let Some(choice) = self
                    .resolution_life_payments(
                        payment,
                        &self.payment_model(player, None),
                        &self.pooled_mana(player),
                        cost,
                        permissions,
                    )
                    .into_iter()
                    .find(|choice| choice.mode() == mode)
                {
                    return Ok(choice);
                }
            }
        }
        Err(AgentError(
            "illegal resolution life payment for mana".into(),
        ))
    }

    /// Count a permanent's best useful output once, even if it has several
    /// abilities. If all units are required there is no source decision,
    /// unless the choice of output can change the receipt or floating pool.
    fn useful_payment_taps<'a>(
        &self,
        model: &'a PaymentModel<'a>,
        pool: &Mana,
        player: PlayerId,
        cost: &ManaCost,
        help: Help,
        options: TapOptions,
    ) -> PaymentTaps<'a> {
        let obligations = || {
            let widened = LifePayment::available(cost, model.life_colors)
                || !help.is_empty()
                || model.coupled.is_some();
            let optional = match self.state.suspended_decision.as_ref().map(|s| &s.decision) {
                Some(Decision::Payment(payment)) if widened && payment.can_decline() => {
                    Some(payment)
                }
                _ => None,
            };
            if let Some(payment) = optional {
                // A declinable payment contributes no obligation of its own to
                // the suspended chain, so its callers follow it.
                let mut obligations = self.cost_obligations(
                    player,
                    cost,
                    payment.mana_permissions(help, cost),
                    payment.tail_life_cost(),
                    model.coupled.is_some(),
                );
                obligations.extend(self.payment_obligations_for(player, model));
                obligations
            } else if widened {
                self.payment_obligations_for(player, model)
            } else {
                let mut obligations = vec![Obligation::mana(cost.clone())];
                obligations.extend(self.saved_obligations(player));
                obligations
            }
        };
        if model.coupled.is_some() {
            if pool.can_pay(cost) && !options.explicit {
                return PaymentTaps::Determined(Vec::new());
            }
            let obligations = obligations();
            let actions = model
                .sources
                .iter()
                .filter_map(|source| {
                    let output = source.fixed.as_ref()?;
                    model
                        .fixed_tap_payable(
                            source.permanent,
                            output,
                            pool.clone(),
                            obligations.clone(),
                        )
                        .then_some(Action::TapForMana {
                            player,
                            permanent: source.permanent,
                        })
                })
                .collect();
            return PaymentTaps::Choose(actions);
        }
        let spendable = pool.spendable_units(cost);
        let missing = u16::from(cost.mana_value).saturating_sub(spendable);
        if missing == 0 {
            return PaymentTaps::Determined(Vec::new());
        }
        let helped = !help.is_empty();
        let color_matters = pool.usable_total(cost) > spendable
            || self
                .paying()
                .is_some_and(|(_, payment, _)| self.payment_reads_spent_colors(payment));
        // When no caller needs the concrete tap list and total untapped
        // automatic units cannot exceed the shortfall, every useful tap is
        // mandatory unless a source can vary spend effects.
        if !options.need_taps
            && !options.other_choice
            && !helped
            && !color_matters
            && automatic_units_within(&model.sources, missing)
        {
            return PaymentTaps::Determined(Vec::new());
        }
        let obligations = obligations();

        let extra = self.offers_extra_payment_taps(player);
        // Moving an already affordable fixed output into the pool preserves
        // aggregate affordability. A choice output can forfeit another color.
        let single_mana_obligation = !helped && obligations.len() == 1;
        let fixed_only = single_mana_obligation && options.fixed_payable;
        let mut fixed_total: Option<Mana> = None;
        let has_chosen_costs = obligations
            .iter()
            .any(|obligation| matches!(obligation, Obligation::Choose(_)))
            || model
                .sources
                .iter()
                .any(|s| s.abilities.iter().any(|a| a.chosen.is_some()));
        let dedup_profiles = !helped && !has_chosen_costs;
        let dedup_fixed = !fixed_only
            && dedup_profiles
            && model
                .sources
                .iter()
                .filter(|source| source.untapped && source.fixed.is_some())
                .nth(1)
                .is_some();
        let mut fixed_cache = dedup_fixed.then(|| {
            SourceClassCache::<bool, ()>::new(
                model,
                &obligations,
                std::slice::from_ref(&cost.purpose),
            )
        });
        struct ProfileTap<'a> {
            source: &'a ManaSource,
            fixed_useful: bool,
            offered_abilities: Vec<usize>,
            units: u16,
            first: Option<&'a Mana>,
            output_choice: bool,
        }
        let mut seen_profiles: Vec<ProfileTap<'a>> = Vec::new();
        let mut needed_colors = [false; 6];
        for (needed, &count) in needed_colors.iter_mut().zip(&cost.cost[..6]) {
            *needed = count > 0;
        }
        for &[left, right] in &cost.hybrid {
            needed_colors[left as usize] = true;
            needed_colors[right as usize] = true;
        }
        let is_plain_generic_only = |output: &Mana| -> bool {
            output.classes().is_empty()
                && output.total() == 1
                && output
                    .mana
                    .iter()
                    .position(|&n| n == 1)
                    .is_some_and(|color| !needed_colors[color])
        };
        let mut offered_units = 0_u16;
        let mut useful_taps = Vec::new();
        let mut single_units = true;
        let mut output_choice = false;
        let mut abilities = Vec::new();
        let mut fixed = Vec::new();
        for (source_index, source) in model.sources.iter().enumerate() {
            if !source.untapped {
                continue;
            }
            let cached = dedup_profiles
                .then(|| {
                    seen_profiles
                        .iter()
                        .position(|entry| entry.source.same_payment_profile(source))
                })
                .flatten();
            let fresh = cached.is_none().then(|| {
                let mut generic_failed = false;
                let mut check_useful = |output: &Mana, is_fixed: bool| -> bool {
                    let mut tapped = pool.clone();
                    tapped.add(output);
                    if tapped.spendable_units(cost) <= spendable {
                        return false;
                    }
                    if fixed_only {
                        let Some(fixed_output) = source.fixed.as_ref().filter(|_| !is_fixed) else {
                            return true;
                        };
                        let mut without = fixed_total
                            .get_or_insert_with(|| model.fixed_total(pool))
                            .clone();
                        without.spend(fixed_output);
                        without.add(output);
                        if without.can_pay(cost) {
                            return true;
                        }
                    }
                    let plain_generic =
                        !is_fixed && single_mana_obligation && is_plain_generic_only(output);
                    if plain_generic && generic_failed {
                        return false;
                    }
                    let payable = || {
                        model.payable(
                            PaymentQuery::new(&tapped, &obligations)
                                .reserving_tap(source.permanent),
                        )
                    };
                    let ok = if let Some(cache) = fixed_cache.as_mut().filter(|_| is_fixed) {
                        if let Some(cached) = cache.get(source_index, ()) {
                            debug_assert_eq!(
                                cached,
                                payable(),
                                "deduplicated useful payment tap differed from exact check"
                            );
                            cached
                        } else {
                            let result = payable();
                            cache.insert(source_index, (), result);
                            result
                        }
                    } else {
                        payable()
                    };
                    if plain_generic && !ok {
                        generic_failed = true;
                    }
                    ok
                };
                let mut units = 0;
                let mut first = None;
                let mut fixed_useful = false;
                let mut offered_abilities = Vec::new();
                let mut source_output_choice = false;
                if let Some(output) = source
                    .fixed
                    .as_ref()
                    .filter(|output| check_useful(output, true))
                {
                    fixed_useful = true;
                    units = output.total();
                    first = Some(output);
                }
                for ability in source.abilities.iter().filter(|ability| ability.automatic) {
                    let ManaActivationKind::Activated(index) = ability.kind else {
                        unreachable!("automatic choice taps are activated abilities");
                    };
                    let mut offered = false;
                    for output in ability.outputs.iter() {
                        if offered
                            && output.total() <= units
                            && (output_choice
                                || source_output_choice
                                || first.is_some_and(|prev| {
                                    prev == output
                                        || (!color_matters && same_spend_effects(prev, output))
                                }))
                        {
                            continue;
                        }
                        if !check_useful(output, false) {
                            continue;
                        }
                        offered = true;
                        units = units.max(output.total());
                        let previous = *first.get_or_insert(output);
                        if previous != output {
                            source_output_choice |=
                                color_matters || !same_spend_effects(previous, output);
                        }
                    }
                    if offered && !options.explicit {
                        offered_abilities.push(index);
                    }
                }
                ProfileTap {
                    source,
                    fixed_useful,
                    offered_abilities,
                    units,
                    first,
                    output_choice: source_output_choice,
                }
            });
            let entry = cached.map_or_else(|| fresh.as_ref().unwrap(), |i| &seen_profiles[i]);
            if entry.fixed_useful {
                fixed.push(Action::TapForMana {
                    player,
                    permanent: source.permanent,
                });
            }
            if !options.explicit {
                for &ability_index in &entry.offered_abilities {
                    abilities.push(Action::ActivateAbility {
                        player,
                        permanent: source.permanent,
                        ability_index,
                    });
                }
            }
            output_choice |= entry.output_choice;
            if let Some(output) = entry.first {
                useful_taps.push(UsefulTap { source, output });
                single_units &= entry.units == 1;
                offered_units = offered_units.saturating_add(entry.units);
            }
            if dedup_profiles {
                if let Some(entry) = fresh {
                    seen_profiles.push(entry);
                }
            }
        }
        if !options.other_choice && !output_choice {
            if offered_units <= missing {
                return PaymentTaps::Determined(useful_taps);
            }
            let matching_plain_pool =
                pool.classes().is_empty() && pool.usable_total(cost) == spendable;
            if single_units
                && (spendable == 0 || matching_plain_pool)
                && !self.automatic_mana_payment(player)
                && obligations.len() == 1
                && !extra
            {
                if let Some(taps) = self.determined_source_counts(
                    model,
                    pool,
                    cost,
                    usize::from(missing),
                    useful_taps,
                    options.need_taps,
                ) {
                    return PaymentTaps::Determined(taps);
                }
            }
        }
        abilities.extend(fixed);
        PaymentTaps::Choose(abilities)
    }

    /// Tap an offered fixed source, then return to its caller with the mana
    /// still in the pool.
    pub(crate) fn tap_for_mana_action(
        &mut self,
        player: PlayerId,
        permanent: PermanentId,
    ) -> Result<(), AgentError> {
        self.produce_fixed_tap(player, permanent);
        self.resume_after_mana_production(player)
    }

    /// An enclosing payment owns its completion. Only standalone mana
    /// production finishes a priority action here.
    pub(super) fn resume_after_mana_production(
        &mut self,
        player: PlayerId,
    ) -> Result<(), AgentError> {
        if self.state.suspended_decision.is_some() {
            return self.advance_mana_upfront();
        }
        match self.paying() {
            Some((payer, payment, CostComponent::Mana { cost, help })) if payer == player => {
                // A manual production prefix with exactly the units it needs
                // has no spending choice, unless the payer can float more or
                // use a non-mana way of paying.
                if *help == Help::default()
                    && !self.offers_life_for_mana(player, cost)
                    && !self.offers_extra_payment_taps(player)
                    && !self.awaiting_return_needs_tap(player, payment)
                {
                    let pool = self.pooled_mana(player);
                    if pool.usable_total(cost) == u16::from(cost.mana_value) && pool.can_pay(cost) {
                        return self.finish_mana_payment(player);
                    }
                }
                self.advance_payment(player, payment.clone())
            }
            None => {
                self.state.priority_mut().on_non_pass_action();
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Produce mana and retain any triggered choice before advancing its caller.
    fn produce_fixed_tap(&mut self, player: PlayerId, permanent: PermanentId) {
        self.begin_announcement(Announcement::Mana);
        let before = (self.pending_choice.is_none()
            && self.state.suspended_decision.is_none()
            && self.mana_capture(player).is_some())
        .then(|| self.state.players[player.0].mana_pool.total());
        // The caller's decision is still active for an exact tap. Move it into
        // the bonus only when the payer must make a choice.
        let choice = self.produce_tap(player, AutomaticTap::fixed(permanent));
        self.complete_announcement(Announcement::Mana);
        if let Some(before) = before {
            let produced = self.state.players[player.0].mana_pool.total() - before;
            self.mana_capture(player).unwrap().float(produced);
        }
        if let Some(mut choice) = choice {
            let (frame, caller) = self.take_mana_caller(player);
            let Decision::ManaChoice { resume, .. } = choice.as_mut() else {
                unreachable!("mana production suspends only for a bonus choice");
            };
            *resume = caller;
            *self.state.suspended_decision_mut() = Some(SuspendedResolution {
                frame,
                decision: *choice,
            });
        }
    }

    pub(crate) fn can_pay_with_mana_abilities(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        sacrifice: Option<PermanentId>,
    ) -> bool {
        let life = self.payment_life_owed(player);
        let obligations = Obligation::mana_and_life(cost, life);
        self.payment_model(player, sacrifice)
            .payable(PaymentQuery::new(&self.pooled_mana(player), &obligations))
    }

    /// Whether `count` distinct `candidates` can be sacrificed with the rest
    /// still payable, each chosen permanent free to tap for mana first. With
    /// delve, every sacrificed card that will join the graveyard pays {1}
    /// more (CR 601.2h, 702.66a): `payable` gets how many the choice puts
    /// there.
    fn sacrifices_payable(
        model: &PaymentModel<'_>,
        candidates: &[PermanentId],
        count: usize,
        feeds: Option<&impl Fn(PermanentId) -> bool>,
        payable: impl Fn(&PaymentModel<'_>, usize) -> bool,
    ) -> bool {
        let Some(feeds) = feeds else {
            return model.sacrifice_choice_exists(candidates.iter().copied(), count, |model| {
                payable(model, 0)
            });
        };
        let (feeding, other): (Vec<_>, Vec<_>) = candidates.iter().partition(|&&id| feeds(id));
        (0..=count.min(feeding.len())).rev().any(|fed| {
            model.sacrifice_choice_exists(feeding.iter().copied(), fed, |model| {
                model.sacrifice_choice_exists(other.iter().copied(), count - fed, |model| {
                    payable(model, fed)
                })
            })
        })
    }

    /// Whether the announced costs can be paid, optionally starting with a
    /// particular chosen-object tap.
    pub(crate) fn activation_payment_possible(
        &self,
        player: PlayerId,
        payment: &Payment<impl Borrow<EffectiveActivation> + Clone>,
        selected_tap: Option<PermanentId>,
    ) -> bool {
        let Some(free) = self.free_tap_payment(payment) else {
            return self.modeled_payment_possible(player, payment, selected_tap);
        };
        let answer = selected_tap.is_none_or(|id| {
            free.cost.count > 0
                && !free.held.contains(&id)
                && self.tap_component_accepts(
                    player,
                    &payment.operation,
                    free.cost,
                    free.toward,
                    id,
                )
        }) && free.suffices(self, player, payment);
        debug_assert_eq!(
            answer,
            self.modeled_payment_possible(player, payment, selected_tap),
            "a {{0}} pending tap payment differs from the matcher"
        );
        answer
    }

    /// A pending payment that owes only counted taps competes for sources
    /// only through the taps it holds, so it is payable when enough other
    /// candidates remain untapped.
    fn free_tap_payment<'a, A>(&self, payment: &'a Payment<A>) -> Option<FreeTapPayment<'a>> {
        let (_, pending, _) = self.paying()?;
        if self.state.suspended_decision.is_some() {
            return None;
        }
        let mut taps = payment.owed.iter().filter_map(|component| match component {
            CostComponent::Tap(cost, toward) => Some((cost, *toward)),
            _ => None,
        });
        let (cost, toward) = taps.next().filter(|_| taps.next().is_none())?;
        let (mana, _) = payment.mana();
        let leaves = |component: &CostComponent| {
            matches!(
                component,
                CostComponent::Sacrifice(..)
                    | CostComponent::ReturnToHand(..)
                    | CostComponent::ExileGrantor(_)
                    | CostComponent::Source(How::Sacrificed | How::Exiled | How::Returned)
            )
        };
        if mana.mana_value != 0
            || mana.x != 0
            || payment.life_cost().amount != 0
            || payment.owed.iter().any(leaves)
            || pending.owed.iter().any(leaves)
            || pending
                .receipt
                .contributions()
                .iter()
                .any(|paid| matches!(paid.how, How::Sacrificed | How::Returned))
        {
            return None;
        }
        // The taps `reserve_announced_payment` holds for the pending payment.
        let source = match pending.operation {
            Operation::Activation {
                source: ActivationSource::Permanent(permanent),
                ..
            } if pending.owes(&CostComponent::Source(How::Tapped)) => Some(permanent),
            _ => None,
        };
        let grantors = pending.owed.iter().filter_map(|component| match component {
            CostComponent::TapGrantor(object) => Some(*object),
            _ => None,
        });
        let chosen = pending
            .receipt
            .contributions()
            .iter()
            .filter(|paid| paid.how == How::Tapped && paid.toward.is_counted_tap())
            .map(|paid| paid.object);
        let held = source
            .into_iter()
            .chain(
                grantors
                    .chain(chosen)
                    .filter_map(|object| self.state.permanent_of(object)),
            )
            .collect();
        Some(FreeTapPayment { cost, toward, held })
    }

    fn modeled_payment_possible(
        &self,
        player: PlayerId,
        payment: &Payment<impl Borrow<EffectiveActivation> + Clone>,
        selected_tap: Option<PermanentId>,
    ) -> bool {
        let help = payment.help().for_remaining_cost(payment.mana().0);
        let Some((mut model, reservations, _)) =
            self.announced_model(player, &payment.operation, help)
        else {
            return false;
        };
        let Some((how, cost, toward)) = payment.owed.iter().find_map(|component| match component {
            CostComponent::Sacrifice(cost, toward) => Some((How::Sacrificed, cost, *toward)),
            CostComponent::ReturnToHand(cost, toward) if !cost.predicate.tapped => {
                Some((How::Returned, cost, *toward))
            }
            _ => None,
        }) else {
            return self.announced_cost_payable(
                player,
                payment,
                &model,
                reservations,
                selected_tap,
                0,
            );
        };
        for reservation in reservations.into_iter().flatten() {
            model.reserve(reservation);
        }
        let candidates: Vec<_> = self
            .sacrifice_payment_candidates(player, payment, how, cost, toward, None)
            .collect();
        Self::sacrifices_payable(
            &model,
            &candidates,
            cost.count,
            payment
                .help()
                .delve
                .map(|_| self.sacrifice_feeds_graveyard(player))
                .as_ref(),
            |model, arrivals| {
                self.announced_cost_payable(
                    player,
                    payment,
                    model,
                    [None; 2],
                    selected_tap,
                    arrivals,
                )
            },
        )
    }

    /// Price every candidate from one projection of the pending payment.
    /// The matcher shares each eligible class's answer across its members.
    pub(super) fn tap_payment_choices(
        &self,
        player: PlayerId,
        payment: &Payment,
        cost: &TapCost,
        toward: Toward,
    ) -> Vec<PermanentId> {
        let candidates = self.tap_component_candidates(player, &payment.operation, cost, toward);
        if payment.owed.iter().any(|cost| {
            matches!(
                cost,
                CostComponent::Sacrifice(..) | CostComponent::ReturnToHand(..)
            )
        }) {
            return candidates
                .into_iter()
                .filter(|&id| self.activation_payment_possible(player, payment, Some(id)))
                .collect();
        }
        if let Some(free) = self.free_tap_payment(payment) {
            let choices = if free.suffices(self, player, payment) {
                candidates
                    .into_iter()
                    .filter(|id| !free.held.contains(id))
                    .collect()
            } else {
                Vec::new()
            };
            debug_assert_eq!(
                choices,
                self.tap_component_candidates(player, &payment.operation, cost, toward)
                    .into_iter()
                    .filter(|&id| self.modeled_payment_possible(player, payment, Some(id)))
                    .collect::<Vec<_>>(),
                "{{0}} pending tap choices differ from the matcher"
            );
            return choices;
        }
        let help = payment.help().for_remaining_cost(payment.mana().0);
        let Some((model, reservations, _)) = self.announced_model(player, &payment.operation, help)
        else {
            return Vec::new();
        };
        let pool = self.pooled_mana(player);
        let obligations = self.announced_obligations(player, payment, model.coupled.is_some(), 0);
        let query = PaymentQuery {
            reservations,
            ..PaymentQuery::new(&pool, &obligations)
        };
        model.counted_choices(query, &candidates, cost.count)
    }

    /// Price the announced mana and counted taps on the same board.
    fn announced_cost_payable<A>(
        &self,
        player: PlayerId,
        payment: &Payment<A>,
        model: &PaymentModel<'_>,
        reservations: [Option<SourceReservation>; 2],
        selected_tap: Option<PermanentId>,
        arrivals: usize,
    ) -> bool {
        let pool = self.pooled_mana(player);
        let obligations =
            self.announced_obligations(player, payment, model.coupled.is_some(), arrivals);
        let tap = payment.owed.iter().find_map(|component| match component {
            CostComponent::Tap(cost, toward) => Some((cost, *toward)),
            _ => None,
        });
        if let Some((cost, toward)) = tap
            .filter(|_| obligations.iter().all(Obligation::owes_nothing) && model.coupled.is_none())
        {
            // With no mana or life owed, the matcher's answer is whether
            // enough unreserved candidates remain untapped.
            let [first, second] =
                reservations.map(|r| r.filter(|r| r.taps()).map(SourceReservation::permanent));
            let answer = model.with_supply(SourcePolicy::All, |index| {
                index.counted_taps_suffice(
                    self.tap_component_candidate_iter(player, &payment.operation, cost, toward),
                    cost.count,
                    selected_tap,
                    [first, second, None],
                )
            });
            debug_assert_eq!(
                answer,
                {
                    let candidates =
                        self.tap_component_candidates(player, &payment.operation, cost, toward);
                    model.payable(PaymentQuery {
                        reservations,
                        counted: Some(CountedTaps {
                            candidates: &candidates,
                            count: cost.count,
                            selected: selected_tap,
                        }),
                        ..PaymentQuery::new(&pool, &obligations)
                    })
                },
                "counted taps without obligations differ from the matcher"
            );
            return answer;
        }
        let candidates = tap.map(|(cost, toward)| {
            self.tap_component_candidates(player, &payment.operation, cost, toward)
        });
        let counted = tap
            .zip(candidates.as_deref())
            .map(|((cost, _), candidates)| CountedTaps {
                candidates,
                count: cost.count,
                selected: selected_tap,
            });
        model.payable(PaymentQuery {
            reservations,
            counted,
            ..PaymentQuery::new(&pool, &obligations)
        })
    }

    /// The sacrifices that leave a payable cost. Priority and the payment
    /// decision use the same reservations and mana permissions.
    pub(super) fn sacrifice_payment_choices<'a>(
        &'a self,
        player: PlayerId,
        payment: &'a Payment,
        how: How,
        cost: &'a SacrificeCost,
        toward: Toward,
        selected: Option<PermanentId>,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        let model = self
            .announced_model(player, &payment.operation, payment.help())
            .map(|(mut model, reservations, _)| {
                for reservation in reservations.into_iter().flatten() {
                    model.reserve(reservation);
                }
                let competes = model.competing_sacrifices();
                (model, competes)
            });
        // A counted cost still needs all the other eligible permanents to
        // check whether the selection can be completed.
        let candidates: Vec<_> = self
            .sacrifice_payment_candidates(
                player,
                payment,
                how,
                cost,
                toward,
                selected.filter(|_| cost.count == 1),
            )
            .collect();
        let feeds = payment
            .help()
            .delve
            .map(|_| self.sacrifice_feeds_graveyard(player));
        let mut shared = [None; 2];
        (0..candidates.len()).filter_map(move |index| {
            let permanent = candidates[index];
            if selected.is_some_and(|id| id != permanent) {
                return None;
            }
            let (model, competes) = model.as_ref()?;
            let fed = usize::from(feeds.as_ref().is_some_and(|feeds| feeds(permanent)));
            let can_choose = |model: &PaymentModel<'_>| {
                let payable = |model: &PaymentModel<'_>, arrivals| {
                    self.announced_cost_payable(
                        player,
                        payment,
                        model,
                        [None; 2],
                        None,
                        fed + arrivals,
                    )
                };
                if cost.count == 1 {
                    return payable(model, 0);
                }
                let rest: Vec<_> = candidates[..index]
                    .iter()
                    .chain(&candidates[index + 1..])
                    .copied()
                    .collect();
                Self::sacrifices_payable(model, &rest, cost.count - 1, feeds.as_ref(), payable)
            };
            // Noncompeting choices with the same delve contribution leave
            // identical mana options and interchangeable remaining sacrifices.
            let payable = if competes(permanent) {
                can_choose(&model.reserving_sacrifice(permanent))
            } else {
                *shared[fed].get_or_insert_with(|| can_choose(model))
            };
            payable.then_some(permanent)
        })
    }

    /// Price the given announcement of a stack ability.
    pub(crate) fn activation_payable(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: u8,
    ) -> bool {
        // A waived equip cost is {0}.
        if self.activation_has_free_alternative(player, self.activation_object(source), ability) {
            return true;
        }
        // Price the payment after announcement has closed exhaust reuse.
        if ability.restrictions.exhaust && self.exhaust_reuse_available(player) {
            let mut branch = self.fork_unobserved();
            branch.record_exhaust_start(player, ability);
            return branch.activation_operation_payable(player, source, ability_index, ability, x);
        }
        self.activation_operation_payable(player, source, ability_index, ability, x)
    }

    pub(super) fn activation_hybrid_payable(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: u8,
        prefix: super::game::HybridAnnouncement,
    ) -> bool {
        if self.activation_has_free_alternative(player, self.activation_object(source), ability) {
            return true;
        }
        let board = matches!(source, ActivationSource::Permanent(_)).then(|| self.layer_board());
        super::play::find_payable_hybrid(
            &ability.mana_cost,
            false,
            prefix,
            &mut std::collections::HashSet::new(),
            &|announced_cost| {
                let mut announced = ability.clone();
                announced.mana_cost = match (source, &board) {
                    (ActivationSource::Permanent(permanent), Some(board)) => {
                        self.price_activation_cost(board, permanent, ability, announced_cost)
                    }
                    _ => announced_cost,
                };
                self.activation_operation_payable(player, source, ability_index, &announced, x)
                    .then(|| announced.mana_cost.clone())
            },
        )
        .is_some()
    }

    fn activation_operation_payable(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: u8,
    ) -> bool {
        if !ability.mana_cost.monocolored_hybrid().is_empty() {
            return self.activation_hybrid_payable(
                player,
                source,
                ability_index,
                ability,
                x,
                super::game::HybridAnnouncement::default(),
            );
        }
        let card_cost = match source {
            ActivationSource::Card(card) => Some(self.card_activation_cost(player, card, ability)),
            ActivationSource::Permanent(_) => None,
        };
        let cost = card_cost.as_ref().unwrap_or(&ability.mana_cost);
        if ability.waterbend
            && ability.costs.is_empty()
            && cost.x == 0
            && self.pending_choice.is_none()
            && self.state.suspended_decision.is_none()
            && !self.activation_priced_by_targets(player, ability)
        {
            // The finalized mana cost is the entire bill. Its source can
            // waterbend too, and each tap can contribute only once.
            let permissions = CostPermissionContext::from_help(Help {
                waterbend: cost.generic(),
                ..Default::default()
            });
            return self.payable_with_help(player, &self.pooled_mana(player), cost, permissions);
        }
        // The announced model holds life, {T}, loyalty and the source's
        // counters; crew and saddle feasibility is checked with their offers.
        let held_by_model = |cost: &PaymentCost| {
            matches!(
                cost,
                PaymentCost::Life(_)
                    | PaymentCost::Loyalty(_)
                    | PaymentCost::Object {
                        what: ObjectSelector::This,
                        how: How::Tapped,
                    }
                    | PaymentCost::AddCounters { .. }
                    | PaymentCost::TapPower { .. }
                    | PaymentCost::RemoveCounters {
                        from: ObjectSelector::This,
                        ..
                    }
            )
        };
        // With no mana or life owed there is no competition for payment
        // sources.
        let owes_no_sources = cost.mana_value == 0
            && ability.life_cost() == 0
            && self.pending_choice.is_none()
            && self.state.suspended_decision.is_none();
        if !ability.announces_x() && !ability.waterbend && ability.costs.iter().all(held_by_model) {
            // The offer already checked its tap, counters and crew.
            if owes_no_sources {
                return true;
            }
            let operation = Operation::activation(source, ability_index, ability, i32::from(x));
            return self.can_pay_announced_activation(player, cost, &operation);
        }
        let mut ability = Cow::Borrowed(ability);
        if let Some(cost) = card_cost {
            ability.to_mut().mana_cost = cost;
        }
        let operation =
            Operation::activation(source, ability_index, ability.as_ref(), i32::from(x));
        let counted_tap = || {
            let mut taps = ability.costs.iter().filter_map(|cost| match cost {
                PaymentCost::Tap(cost, toward) => Some((cost, *toward)),
                _ => None,
            });
            let tap = taps.next().filter(|_| taps.next().is_none())?;
            let competing = |cost: &PaymentCost| {
                !held_by_model(cost) || matches!(cost, PaymentCost::TapPower { .. })
            };
            (owes_no_sources
                && !ability.announces_x()
                && !ability.waterbend
                && x == 0
                && !self.activation_priced_by_targets(player, &ability)
                && ability
                    .costs
                    .iter()
                    .all(|cost| matches!(cost, PaymentCost::Tap(..)) || !competing(cost)))
            .then_some(tap)
        };
        if let Some((tap, toward)) = counted_tap() {
            // Only the taps are owed: enough candidates other than a tapped
            // source must remain untapped.
            let source = match source {
                ActivationSource::Permanent(permanent) if ability.taps_source() => Some(permanent),
                _ => None,
            };
            let answer = self
                .tap_component_candidate_iter(player, &operation, tap, toward)
                .filter(|&id| Some(id) != source)
                .take(tap.count)
                .count()
                == tap.count;
            debug_assert_eq!(
                answer,
                self.counted_activation_payable(player, &operation),
                "a {{0}} tap-only activation differs from the matcher"
            );
            return answer;
        }
        self.counted_activation_payable(player, &operation)
    }

    fn counted_activation_payable(
        &self,
        player: PlayerId,
        operation: &Operation<impl Borrow<EffectiveActivation> + Clone>,
    ) -> bool {
        let Ok(owed) = self.cost_components(player, operation) else {
            return false;
        };
        let payment = Payment {
            stage: Default::default(),
            owed,
            operation: operation.clone(),
            receipt: Default::default(),
        };
        self.activation_payment_possible(player, &payment, None)
    }

    /// Whether `operation`, considered at priority, can pay `cost` beside
    /// its source's own costs.
    pub(crate) fn can_pay_announced_activation(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        operation: &Operation<impl Borrow<EffectiveActivation>>,
    ) -> bool {
        let Some((model, reservations, life)) =
            self.announced_model(player, operation, Help::default())
        else {
            return false;
        };
        let obligations = Obligation::mana_and_life(cost, life);
        model.payable(PaymentQuery {
            reservations,
            ..PaymentQuery::new(&self.pooled_mana(player), &obligations)
        })
    }

    /// Whether choosing `mana` at the pending `ManaChoice` leaves a complete
    /// witness, counting the triggered mana abilities that still resolve
    /// after it from the same production.
    pub(crate) fn mana_choice_completes_payment(&self, player: PlayerId, mode: usize) -> bool {
        let model = self.payment_model(player, None);
        let Some(Decision::ManaChoice { choices, .. }) =
            self.state.suspended_decision.as_ref().map(|s| &s.decision)
        else {
            return false;
        };
        self.mana_choice_payable(player, &model, choices, mode)
    }

    /// An already-open replacement order needs a native transition even if
    /// the activation that opened it has spent its source.
    pub(super) fn replacement_order_payable(&self, player: PlayerId, mode: usize) -> bool {
        let model = self.payment_model(player, None);
        let obligations = self.payment_obligations_for(player, &model);
        if obligations.is_empty() {
            return true;
        }
        model
            .coupled
            .as_ref()
            .expect("replacement order payment requires a native transition")
            .plan(
                self.pooled_mana(player),
                obligations,
                SourcePolicy::All,
                Some(PaymentCandidate::Mode(mode)),
            )
            .is_some()
    }

    fn mana_choice_payable(
        &self,
        player: PlayerId,
        model: &PaymentModel,
        choices: &[Mana],
        mode: usize,
    ) -> bool {
        if let Some(probe) = choices
            .get(mode)
            .and_then(|mana| self.after_color_suffix(mana))
        {
            let model = probe.payment_model(player, None);
            return probe.mana_choice_payable(player, &model, choices, mode);
        }
        if let Some(coupled) = &model.coupled {
            coupled.payable_after(
                self.pooled_mana(player),
                self.payment_obligations_for(player, model),
                PaymentCandidate::Mode(mode),
            )
        } else {
            let Some(choice) = choices.get(mode) else {
                return false;
            };
            let (pool, obligations) = self.after_mana_choice(player, choice);
            model.payable(PaymentQuery::new(&pool, &obligations))
        }
    }

    fn mana_choice_plan(
        &self,
        player: PlayerId,
        model: &PaymentModel,
        choices: &[Mana],
        mode: usize,
    ) -> Option<Vec<PaymentStep>> {
        if let Some(coupled) = &model.coupled {
            return coupled.plan(
                self.pooled_mana(player),
                self.payment_obligations_for(player, model),
                SourcePolicy::All,
                Some(PaymentCandidate::Mode(mode)),
            );
        }
        let (pool, obligations) = self.after_mana_choice(player, choices.get(mode)?);
        model.plan(pool, obligations, SourcePolicy::All)
    }

    /// Feasible `Decision::ManaChoice` modes; when every offered mode leads to
    /// an indistinguishable payment state under manual payment, collapse to the
    /// single deterministic first mode (`len == 1`) so games with and without
    /// `skip_trivial` stay in lockstep.
    pub(crate) fn mana_choice_actions(&self, player: PlayerId, choices: &[Mana]) -> Vec<Action> {
        let model = self.payment_model(player, None);
        let mut modes: Vec<usize> = (0..choices.len())
            .filter(|&mode| self.mana_choice_payable(player, &model, choices, mode))
            .collect();
        if modes.len() > 1
            && model.coupled.is_none()
            && !self.automatic_mana_payment(player)
            && self.equivalent_mana_choices(player, &model, &modes)
        {
            modes.truncate(1);
        }
        modes
            .into_iter()
            .map(|mode| Action::ChooseMode { player, mode })
            .collect()
    }

    /// Compare the real commitment of every offered output before collapsing
    /// `Decision::ManaChoice` for a manual seat. Surplus mana and receipts read
    /// by converge keep the color choice open. A priority float has no
    /// announced cost.
    fn equivalent_mana_choices(
        &self,
        player: PlayerId,
        model: &PaymentModel,
        modes: &[usize],
    ) -> bool {
        let Some(Decision::ManaChoice {
            choices,
            resume,
            production:
                ManaProduction::Output {
                    source: Some(source),
                    tapped: Some(tapped),
                    ..
                },
            ..
        }) = self.state.suspended_decision.as_ref().map(|s| &s.decision)
        else {
            return false;
        };
        let Some((&first_mode, rest_modes)) = modes.split_first() else {
            return false;
        };
        let first_output = &choices[first_mode];
        if rest_modes
            .iter()
            .any(|&mode| !same_spend_effects(first_output, &choices[mode]))
        {
            return false;
        }
        if self.offers_extra_payment_taps(player)
            || self.with_layer_board(|board| board.arithmetic.reads().mana)
        {
            return false;
        }
        let cost = match resume.as_deref() {
            None => {
                let Some((payer, payment, CostComponent::Mana { cost, .. })) = self.paying() else {
                    return false;
                };
                if payer != player
                    || payment.help() != Help::default()
                    || self.payment_reads_spent_colors(payment)
                {
                    return false;
                }
                cost
            }
            Some(Decision::Payment(progress)) => {
                let Some(CostComponent::Mana { cost, .. }) = progress.owed.first() else {
                    return false;
                };
                if progress.player != player || progress.waterbends() {
                    return false;
                }
                cost
            }
            _ => return false,
        };
        if !self.production_bonuses(player, tapped).is_empty() {
            return false;
        }
        let Some(permanent) = self.state.permanent_of(*source) else {
            return false;
        };
        let view = self.characteristics(permanent);
        // A ManaChoice retains the output, not the ability index. If the
        // source could have paid an additional cost for these modes, ask.
        let mut candidates = view.activated_abilities.iter().filter(|ability| {
            ability.mana_choices().is_some_and(|mut printed| {
                scale_mana_choices(&mut printed, tapped.multiplier);
                printed == *choices
            })
        });
        if !candidates
            .next()
            .is_some_and(|ability| ability.is_simple_mana_tap())
            || candidates.any(|ability| !ability.is_simple_mana_tap())
        {
            return false;
        }
        let pool = self.pooled_mana(player);
        let mut next_pools = Vec::with_capacity(modes.len());
        for &mode in modes {
            let mut next_pool = pool.clone();
            next_pool.add(&choices[mode]);
            let spendable = next_pool.spendable_units(cost);
            if spendable != next_pool.total() || next_pool.usable_total(cost) != spendable {
                return false;
            }
            next_pools.push(next_pool);
        }
        // Every mode either pays with no surplus, leaves the same residual
        // pips on a unit-only board, or determines the same remaining taps.
        if next_pools.iter().all(|next_pool| next_pool.can_pay(cost)) {
            return true;
        }
        let single_unit_remaining = model.sources.iter().all(|s| {
            (!s.untapped || s.fixed.as_ref().is_none_or(|m| m.total() <= 1))
                && s.abilities
                    .iter()
                    .all(|a| a.cost.mana_value == 0 && a.outputs.iter().all(|m| m.total() <= 1))
        });
        if single_unit_remaining
            && remaining_pips(&next_pools[0], cost).is_some_and(|first| {
                next_pools[1..]
                    .iter()
                    .all(|next_pool| remaining_pips(next_pool, cost) == Some(first))
            })
        {
            return true;
        }
        self.same_determined_taps(model, player, next_pools.iter().map(|pool| (pool, cost)))
    }

    fn same_determined_taps<'a>(
        &self,
        model: &PaymentModel,
        player: PlayerId,
        states: impl IntoIterator<Item = (&'a Mana, &'a ManaCost)>,
    ) -> bool {
        if model
            .sources
            .iter()
            .any(|s| s.abilities.iter().any(|a| !a.automatic))
        {
            return false;
        }
        let mut first: Option<Vec<UsefulTap>> = None;
        for (state_pool, state_cost) in states {
            let (fixed_payable, can_pay) =
                self.automatic_payability(model, state_pool, player, state_cost);
            if !can_pay {
                return false;
            }
            let PaymentTaps::Determined(taps) = self.useful_payment_taps(
                model,
                state_pool,
                player,
                state_cost,
                Help::default(),
                TapOptions {
                    fixed_payable,
                    need_taps: true,
                    ..Default::default()
                },
            ) else {
                return false;
            };
            if let Some(previous) = &first {
                if previous.len() != taps.len()
                    || !previous.iter().zip(taps).all(|(a, b)| {
                        a.source.permanent == b.source.permanent
                            && same_spend_effects(a.output, b.output)
                    })
                {
                    return false;
                }
            } else {
                first = Some(taps);
            }
        }
        true
    }

    fn after_mana_choice(&self, player: PlayerId, mana: &Mana) -> (Mana, Vec<Obligation>) {
        let mut pool = self.pooled_mana(player);
        pool.add(mana);
        let mut obligations = self.payment_obligations(player);
        if let Some(SuspendedResolution {
            decision: Decision::ManaChoice { production, .. },
            ..
        }) = &self.state.suspended_decision
        {
            let (produced, bonuses) = match production {
                ManaProduction::Output {
                    tapped: Some(tapped),
                    ..
                } => (mana, self.production_bonuses(player, tapped)),
                ManaProduction::Output { .. } => (mana, Vec::new()),
                ManaProduction::Bonus {
                    produced, pending, ..
                } => (produced, pending.clone()),
            };
            let bonuses: Vec<_> = bonuses.into_iter().map(|bonus| bonus.output).collect();
            let after = bonus_alternatives(produced, &bonuses);
            if after != [Mana::default()] {
                obligations.insert(
                    0,
                    Obligation::Output {
                        choices: after.into(),
                        life_cost: 0.into(),
                        life_delta: 0,
                    },
                );
            }
        }
        (pool, obligations)
    }

    pub(crate) fn activate_mana_ability(
        &mut self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
    ) -> Result<(), AgentError> {
        if !self.can_activate_mana_ability(player, permanent, ability_index) {
            return Err(AgentError("illegal mana activation".into()));
        }
        self.begin_mana_activation(player, permanent, ability_index);
        self.advance_mana_upfront().inspect_err(|_| {
            self.abort_announcement(Announcement::Mana);
        })?;
        self.state.priority_mut().clear_loop_watch();
        Ok(())
    }

    fn begin_mana_activation(
        &mut self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
    ) {
        self.begin_announcement(Announcement::Mana);
        let characteristics = self.characteristics(permanent);
        let ability = &characteristics.activated_abilities[ability_index];
        let raw = self.layer_view(permanent);
        let activation = Box::new(ManaUpfrontActivation::new(
            ability.mana_cost.clone(),
            &raw.activated_abilities[ability_index],
        ));
        if self.ability_coverage.is_some() {
            let key = self.permanent_object(permanent).and_then(|source| {
                self.coverage_activation(
                    source,
                    ability_index,
                    &raw.activated_abilities[ability_index],
                )
            });
            if let Some(key) = key {
                self.coverage_sink()
                    .mana_activations
                    .insert((permanent, ability_index), key);
            }
        }
        self.record_activation_start(player, ability);
        self.record_activation(permanent, ability);
        let (frame, resume) = self.take_mana_caller(player);
        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame,
            decision: Decision::ManaUpfront {
                player,
                permanent,
                ability_index,
                tap_remaining: activation.tap_cost.as_ref().map_or(0, |cost| cost.count),
                sacrifice_remaining: activation.sacrifice.as_ref().map_or(0, |cost| cost.count),
                activation,
                resume,
            },
        });
    }

    fn take_mana_caller(&mut self, player: PlayerId) -> (EffectFrame, Option<Box<Decision>>) {
        match self.state.suspended_decision_mut().take() {
            Some(caller) => (caller.frame, Some(Box::new(caller.decision))),
            None => (EffectFrame::new(player, Vec::new()), None),
        }
    }

    /// Payment sources are in battlefield order. Check only the selected
    /// permanent when committing a choice.
    pub(super) fn mana_chosen_cost_actions(
        &self,
        player: PlayerId,
        selected: Option<PermanentId>,
    ) -> Vec<Action> {
        let model = self.payment_model(player, None);
        let obligations = self.payment_obligations_for(player, &model);
        let Some(Obligation::Choose(choice)) = obligations.first() else {
            return Vec::new();
        };
        let pool = self.pooled_mana(player);
        let resources = model.resources();
        model
            .sources
            .iter()
            .enumerate()
            .filter(|(_, source)| selected.is_none_or(|id| id == source.permanent))
            .filter_map(|(index, source)| {
                choice
                    .can_pay_with(source, &resources, index)
                    .then_some(source)
            })
            .filter(|source| {
                model.payable(PaymentQuery {
                    pin: Some(PaymentCandidate::Chosen(source.permanent)),
                    ..PaymentQuery::new(&pool, &obligations)
                })
            })
            .map(|source| Action::SelectCard {
                player,
                object: source.object,
            })
            .collect()
    }

    pub(crate) fn pay_mana_chosen_cost(
        &mut self,
        player: PlayerId,
        object: ObjectId,
    ) -> Result<(), AgentError> {
        let permanent = self
            .state
            .permanent_of(object)
            .filter(|&id| !self.mana_chosen_cost_actions(player, Some(id)).is_empty())
            .ok_or_else(|| AgentError("illegal mana cost selection".into()))?;
        self.apply_mana_cost_choice(permanent);
        self.advance_mana_upfront()
    }

    /// Reserve the selected permanent until the activation commits its costs.
    fn apply_mana_cost_choice(&mut self, permanent: PermanentId) {
        let object = self.live_permanent(permanent).object;
        let Some(SuspendedResolution {
            decision:
                Decision::ManaUpfront {
                    tap_remaining,
                    sacrifice_remaining,
                    activation,
                    ..
                },
            ..
        }) = self.state.suspended_decision_mut()
        else {
            return;
        };
        let how = if *tap_remaining > 0 {
            *tap_remaining -= 1;
            How::Tapped
        } else {
            *sacrifice_remaining -= 1;
            How::Sacrificed
        };
        activation.chosen.contribute(object, how, Toward::Printed);
    }

    /// Payment offers and coupled search read the same unpaid costs, in payment order.
    fn upfront_object_costs<'a>(
        &'a self,
        player: PlayerId,
        permanent: PermanentId,
        activation: &'a ManaUpfrontActivation,
        tap_remaining: usize,
        sacrifice_remaining: usize,
    ) -> impl Iterator<Item = ChosenObjects> + 'a {
        let taps = activation
            .tap_cost
            .iter()
            .filter(move |_| tap_remaining > 0)
            .map(move |cost| {
                let asker = Asker::if_present(self.permanent_object(permanent));
                ChosenObjects {
                    how: How::Tapped,
                    remaining: tap_remaining,
                    candidates: self
                        .tap_cost_candidates(player, cost, asker, Some(permanent))
                        .collect::<Vec<_>>()
                        .into(),
                }
            });
        let sacrifices = activation
            .sacrifice
            .iter()
            .filter(move |_| sacrifice_remaining > 0)
            .map(move |cost| {
                let candidates = self.with_layer_board(|board| {
                    self.mana_sacrifice_candidates(board, player, permanent, cost)
                        .filter(|&id| {
                            let object = self.live_permanent(id).object;
                            !activation.sacrificed().any(|chosen| chosen == object)
                        })
                        .collect::<Vec<_>>()
                });
                ChosenObjects {
                    how: How::Sacrificed,
                    remaining: sacrifice_remaining,
                    candidates: candidates.into(),
                }
            });
        taps.chain(sacrifices)
    }

    pub(super) fn mana_upfront_actions(&self, player: PlayerId) -> Vec<Action> {
        let model = self.payment_model(player, None);
        let mut actions = self.mana_ability_actions_with(&model, player, true);
        let life = self.upfront_life_payments(player, &model);
        actions.extend(life.iter().map(|payment| payment.action(player)));
        let coupled = model.coupled.is_some();
        if (coupled || !life.is_empty() || self.offers_extra_payment_taps(player))
            && self.can_pay_mana_upfront(player)
        {
            actions.push(Action::PayCost { player });
        }
        if coupled {
            self.append_fixed_mana_actions(player, &model, &mut actions);
        } else {
            self.append_mana_floats(player, &mut actions);
        }
        actions
    }

    fn upfront_life_payments(&self, player: PlayerId, model: &PaymentModel) -> Vec<LifePayment> {
        let Some(Decision::ManaUpfront {
            activation,
            tap_remaining: 0,
            sacrifice_remaining: 0,
            ..
        }) = self.state.suspended_decision.as_ref().map(|s| &s.decision)
        else {
            return Vec::new();
        };
        if !LifePayment::available(&activation.mana_cost, model.life_colors) {
            return Vec::new();
        }
        let pool = self.pooled_mana(player);
        let owed = self.payment_obligations_for(player, model);
        model
            .life
            .substitutions(
                &activation.mana_cost,
                model.life_colors,
                activation.life.amount,
            )
            .filter(|&choice| {
                if let Some(coupled) = &model.coupled {
                    return coupled.payable_after(
                        pool.clone(),
                        owed.clone(),
                        PaymentCandidate::PayLife(choice),
                    );
                }
                let after = PaymentModel::substitute_life(&owed, choice);
                model.payable(PaymentQuery::new(&pool, &after))
            })
            .collect()
    }

    pub(super) fn pay_mana_upfront_life(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let payment = self
            .upfront_life_payments(player, &self.payment_model(player, None))
            .into_iter()
            .find(|payment| payment.mode() == mode)
            .ok_or_else(|| AgentError("illegal mana activation life payment".into()))?;
        let Decision::ManaUpfront { activation, .. } = &mut self
            .state
            .suspended_decision_mut()
            .as_mut()
            .unwrap()
            .decision
        else {
            unreachable!()
        };
        activation.substitute_life(payment);
        self.advance_mana_upfront()
    }

    /// Commit the automatic fixed-source prefix, then enter native spending.
    /// Neither spending nor chosen output is selected by a search witness.
    pub(crate) fn advance_mana_upfront(&mut self) -> Result<(), AgentError> {
        let Some(suspended) = &self.state.suspended_decision else {
            return Ok(());
        };
        let Decision::ManaUpfront {
            player,
            ref activation,
            tap_remaining,
            sacrifice_remaining,
            ..
        } = suspended.decision
        else {
            return Ok(());
        };
        if tap_remaining > 0 || sacrifice_remaining > 0 {
            return Ok(());
        }
        // With taps on, a mana-costed activation waits for the payer's taps
        // or PayCost instead of committing the automatic prefix.
        if activation.mana_cost.mana_value > 0 {
            if self.has_mana_floats(player)
                || self.offers_life_for_mana(player, &activation.mana_cost)
                    && !self
                        .upfront_life_payments(player, &self.payment_model(player, None))
                        .is_empty()
            {
                return Ok(());
            }
        }
        self.pay_mana_upfront(player)
    }

    fn automatic_upfront_path(&self, player: PlayerId) -> Option<Vec<PaymentStep>> {
        let model = self.payment_model(player, None);
        let pool = self.pooled_mana(player);
        let obligations = self.payment_obligations_for(player, &model);
        let path = model.plan(pool, obligations, SourcePolicy::AutomaticPrefix)?;
        path.iter()
            .take_while(|step| !matches!(step, PaymentStep::Spend))
            .all(|step| matches!(step, PaymentStep::Fixed(_)))
            .then_some(path)
    }

    pub(crate) fn can_pay_mana_upfront(&self, player: PlayerId) -> bool {
        self.automatic_upfront_path(player).is_some()
    }

    /// Check that the reserved appearances still satisfy the tap cost after funding.
    fn upfront_tap_payers(
        &self,
        player: PlayerId,
        source: PermanentId,
        activation: &ManaUpfrontActivation,
    ) -> Option<Vec<PermanentId>> {
        let Some(cost) = &activation.tap_cost else {
            return Some(Vec::new());
        };
        let asker = Asker::if_present(self.permanent_object(source));
        activation
            .chosen
            .paid_as(How::Tapped)
            .map(|object| {
                let id = self.state.permanent_of(object)?;
                let permanent = self.live_permanent(id);
                (permanent.controller == player
                    && !permanent.tapped
                    && !(cost.another && id == source)
                    && self.permanent_matches_predicate(id, &cost.predicate, asker))
                .then_some(id)
            })
            .collect()
    }

    pub(crate) fn pay_mana_upfront(&mut self, player: PlayerId) -> Result<(), AgentError> {
        if matches!(
            self.state.suspended_decision.as_ref().map(|s| &s.decision),
            Some(Decision::ManaUpfront {
                activation,
                tap_remaining: 0,
                sacrifice_remaining: 0,
                ..
            }) if activation.mana_cost.mana_value == 0
        ) {
            let caller = self.state.suspended_decision_mut().take().unwrap();
            self.complete_mana_upfront(caller);
            return Ok(());
        }
        let Some(path) = self.automatic_upfront_path(player) else {
            return Ok(());
        };
        let Decision::ManaUpfront { activation, .. } =
            &self.state.suspended_decision.as_ref().unwrap().decision
        else {
            unreachable!()
        };
        let cost = activation.mana_cost.clone();
        for step in path {
            match step {
                PaymentStep::Fixed(source) => {
                    self.perform_automatic_tap(player, AutomaticTap::fixed(source))?;
                }
                PaymentStep::Spend => break,
                _ => unreachable!("validated automatic prefix"),
            }
        }
        let caller = self.state.suspended_decision_mut().take().unwrap();
        self.begin_mana_spend(
            player,
            cost,
            SpendCompletion::Upfront(Box::new(caller.decision)),
            caller.frame,
        )
    }

    /// Whether the activated mana ability is an exhaust ability (CR 702.177a).
    fn mana_ability_is_exhaust(
        &self,
        permanent: PermanentId,
        ability_index: Option<usize>,
    ) -> bool {
        ability_index.is_some_and(|index| {
            self.layer_view(permanent)
                .activated_abilities
                .get(index)
                .is_some_and(|ability| ability.restrictions.exhaust)
        })
    }

    /// Commit the remaining activation costs before evaluating its mana output.
    fn complete_mana_upfront(&mut self, caller: SuspendedResolution) {
        let Decision::ManaUpfront {
            player,
            permanent,
            ability_index,
            activation,
            resume,
            ..
        } = caller.decision
        else {
            unreachable!()
        };
        let tap_payers = self
            .upfront_tap_payers(player, permanent, &activation)
            .expect("a payable activation has eligible tap payers");
        self.commit_cost_taps(tap_payers, None);
        // Tapping the source for mana (CR 106.12) records what the source
        // was, so a sacrifice cost leaves its last known information; the
        // triggered mana abilities it triggers are read from the board once
        // the output is produced (CR 106.12a).
        let mut tapped = None;
        if activation.tap_source {
            self.tap_permanent(permanent, true);
            tapped = Some(self.tapped_for_mana(player, permanent));
        }
        if activation.life.amount > 0 {
            self.change_life(player, -(activation.life.amount as i32));
        }
        let sacrifices: Vec<_> = activation
            .sacrificed()
            .filter(|&target| self.state.permanent_of(target).is_some())
            .map(|target| ProposedEvent::Sacrifice { target })
            .collect();
        // CR 605.3b: the mana ability is activated once its costs are paid.
        if let Some(object) = self.permanent_object(permanent) {
            self.emit_ability_activated(player, object, None, |game| {
                game.mana_ability_is_exhaust(permanent, Some(ability_index))
            });
        }
        let source = self.state.permanents[permanent].as_ref();
        if let Some(sink) = &mut self.ability_coverage {
            let key = sink.mana_activations.remove(&(permanent, ability_index));
            if let (Some(source), Some(key)) = (source, key) {
                sink.mana_output.insert(source.object, key);
            }
        }
        let output = PendingManaOutput {
            player,
            source: source.map(|source| source.object),
            tapped,
            chosen: source.and_then(|source| source.chosen.clone()),
            output: activation.output,
            suffix: activation.suffix,
            caller: caller.frame,
            resume,
        };
        let counter_costs = [
            activation
                .remove_counters
                .map(|(kind, count)| (kind, -i32::from(count))),
            activation
                .add_counters
                .map(|(kind, count)| (kind, i32::from(count))),
        ];
        let has_counter_cost = counter_costs.iter().any(Option::is_some);
        if !has_counter_cost
            && activation.source_departure.is_none()
            && sacrifices.is_empty()
            && activation.graveyard_exile == 0
        {
            self.complete_mana_output(output);
            return;
        }
        let mut costs = EffectFrame::new(player, Vec::new());
        costs.bind_source(output.source, output.source);
        if activation.graveyard_exile > 0 {
            let count = usize::from(activation.graveyard_exile);
            costs.queue.push_back(Effect::select_cards(
                ObjectSelector::Zone(ZoneType::Graveyard),
                CardPredicate::default(),
                count,
                EffectValue::Fixed(count as i32),
                vec![Effect::exile(ObjectSelector::Selected)],
                vec![],
            ));
        }
        if has_counter_cost || !sacrifices.is_empty() {
            let counters = output.source.into_iter().flat_map(|target| {
                counter_costs
                    .into_iter()
                    .flatten()
                    .map(move |(kind, delta)| ProposedEvent::CounterChange {
                        provenance: CounterProvenance::new(EventCause::Cost),
                        target,
                        kind,
                        delta,
                        by: Some(player),
                    })
            });
            // The chosen sacrifices and counter costs are one cost event.
            let events = sacrifices.into_iter().chain(counters);
            costs.batch = Some(self.event_batch(EventBinding::None, events));
        }
        if let Some(how) = activation.source_departure {
            // The departure's last known information includes the cost counters.
            costs.queue.push_back(match how {
                How::Exiled => Effect::exile(ObjectSelector::This),
                _ => {
                    debug_assert_eq!(how, How::Sacrificed);
                    Effect::sacrifice_this()
                }
            });
        }
        costs.completion = FrameCompletion::ManaOutput(Box::new(output));
        self.run_frame(costs);
    }

    /// End the activation before evaluating its output or running its suffix
    /// (CR 401.5, 605.3b). The entry choice survives a sacrifice.
    pub(crate) fn complete_mana_output(&mut self, pending: PendingManaOutput) {
        self.complete_announcement(Announcement::Mana);
        let PendingManaOutput {
            player,
            source,
            tapped,
            chosen,
            output,
            suffix,
            caller,
            resume,
        } = pending;
        // The choices hold the replaced mana (CR 614.1), so every consumer
        // reads what the tap actually produces.
        let mut choices = self.upfront_mana_outputs(player, source, &output, chosen.as_deref());
        if let Some(tapped) = &tapped {
            scale_mana_choices(&mut choices, tapped.multiplier);
        }
        let (then, suffix): (Vec<_>, Vec<_>) =
            suffix.into_iter().partition(Effect::reads_produced_color);
        let caller = SuspendedResolution {
            frame: caller,
            decision: Decision::ManaChoice {
                player,
                choices,
                production: ManaProduction::Output {
                    source,
                    tapped,
                    then,
                },
                resume,
            },
        };
        if suffix.is_empty() {
            *self.state.suspended_decision_mut() = Some(caller);
        } else {
            let mut child = EffectFrame::new(player, suffix);
            child.bind_source(source, source);
            self.run_before_decision(child, caller);
        }
    }

    /// Execute a tap from an exact production prefix, including fixed bonuses.
    fn perform_automatic_tap(
        &mut self,
        player: PlayerId,
        tap: AutomaticTap,
    ) -> Result<(), AgentError> {
        if self.produce_tap(player, tap).is_some() {
            return Err(automatic_bonus_choice());
        }
        Ok(())
    }

    /// Produce the source's own mana, then resolve its bonuses on the tapped board.
    fn produce_tap(&mut self, player: PlayerId, tap: AutomaticTap) -> Option<Box<Decision>> {
        let permanent = tap.permanent;
        // Read fixed abilities on the untapped board. A chosen mode already
        // carries the replacement-adjusted output from the payment witness.
        let (mut produced, ability_index) = match tap.activation {
            Some((index, output)) => (output, Some(index)),
            None => (fixed_output(&self.characteristics(permanent)), None),
        };
        let source = self
            .permanent_object(permanent)
            .expect("an automatic mana source is on the battlefield");
        if self.ability_coverage.is_some() {
            if let Some(index) = ability_index {
                let key = self
                    .layer_view(permanent)
                    .activated_abilities
                    .get(index)
                    .and_then(|ability| self.coverage_activation(source, index, ability));
                if let Some(key) = key {
                    self.coverage_sink().mana(key);
                }
            } else {
                for key in self.coverage_fixed_mana(permanent) {
                    self.coverage_sink().mana(key);
                }
            }
        }
        self.tap_permanent(permanent, true);
        self.emit_ability_activated(player, source, None, |game| {
            game.mana_ability_is_exhaust(permanent, ability_index)
        });
        let origin = self.mana_origin(source);
        let tapped = self.tapped_for_mana(player, permanent);
        if ability_index.is_none() {
            produced.scale(tapped.multiplier);
        }
        self.state
            .mana_pool_mut(player)
            .add(&produced, Some(origin));
        let bonuses = self.production_bonuses(player, &tapped);
        self.resolve_mana_bonuses(player, source, &produced, bonuses, None)
    }

    /// A tap's deterministic output or, if a bonus opens a choice, the
    /// activation the search must include in a witness.
    fn fixed_tap_payment(
        view: &Characteristics,
        multiplier: u8,
        bonuses: &[TriggeredManaOutput],
    ) -> (Option<Mana>, Option<ManaActivation>) {
        let mut output = fixed_output(view);
        output.scale(multiplier);
        if bonuses.is_empty() {
            return (Some(output), None);
        }
        let has_choice = bonuses
            .iter()
            .any(|bonus| bonus.alternatives(&output).len() > 1);
        let mut outputs = production_alternatives(vec![output], bonuses);
        if !has_choice {
            return (outputs.pop(), None);
        }
        (
            None,
            Some(ManaActivation {
                kind: ManaActivationKind::FixedTap,
                automatic: false,
                tap_source: true,
                chosen: None,
                limited: false,
                source_departure: None,
                counter_cost: None,
                cost: ManaCost::default(),
                outputs: outputs.into(),
                life_cost: 0,
                life_delta: 0,
                graveyard_exile: 0,
                facts: ActivationFacts::default(),
            }),
        )
    }

    /// Delayed mana triggers follow battlefield triggers and can change
    /// independently of the evaluated board.
    fn mana_triggers<'a>(&'a self, board: &'a LayerBoard) -> Vec<ManaTrigger<'a>> {
        let mut triggers = Vec::new();
        for (seat, ids) in board.mana_trigger_sources.iter().enumerate() {
            for &id in ids {
                let permanent = self.live_permanent(id);
                let source = permanent.object;
                for (index, ability) in board.view(id).triggered_mana_abilities.iter().enumerate() {
                    let only_for = if ability.enchanted {
                        let Some(host) = self.attached_permanent(id) else {
                            continue;
                        };
                        Some(host)
                    } else {
                        None
                    };
                    let output = match &ability.output {
                        TriggeredManaOutput::ChosenColor => {
                            let Some(ValueChoice::Color(color)) = permanent.chosen.as_deref()
                            else {
                                continue;
                            };
                            let mut mana = Mana::default();
                            mana.mana[*color as usize] = 1;
                            Cow::Owned(TriggeredManaOutput::Fixed(mana))
                        }
                        output => Cow::Borrowed(output),
                    };
                    triggers.push(ManaTrigger {
                        source,
                        controller: PlayerId(seat),
                        printed_index: Some(index),
                        who: ability.who,
                        only_for,
                        predicate: &ability.predicate,
                        output,
                    });
                }
            }
        }
        for trigger in &self.state.delayed_triggers {
            let Some((who, predicate)) = trigger.is_mana_trigger() else {
                continue;
            };
            let crate::state::ability::Program::Effects(effects) = &trigger.effects.body().program
            else {
                panic!("expected an effect list")
            };
            let [Effect::AddMana {
                mana,
                amount: EffectValue::Fixed(1),
                until_end_of_combat: false,
            }] = effects.as_slice()
            else {
                unreachable!("a delayed mana trigger has a fixed immediate output");
            };
            triggers.push(ManaTrigger {
                source: trigger.source_object(),
                controller: trigger.controller,
                printed_index: None,
                who,
                only_for: None,
                predicate,
                output: Cow::Owned(TriggeredManaOutput::Fixed(mana.clone())),
            });
        }
        triggers
    }

    /// The planner's estimate of the outputs of the triggered mana abilities
    /// that `producer` tapping `tapped` for mana would trigger, from the
    /// current board. Play reads them at production (`production_bonuses`).
    /// Production shares one answer per predicate across trigger sources, so
    /// the planner also matches without a trigger source.
    fn tap_bonuses(
        &self,
        triggers: &[ManaTrigger],
        producer: PlayerId,
        tapped: PermanentId,
        view: &Characteristics,
    ) -> SmallVec<[TriggeredManaOutput; 2]> {
        triggers
            .iter()
            .filter(|trigger| {
                trigger.who.includes(trigger.controller, producer)
                    && trigger.only_for.is_none_or(|host| host == tapped)
                    && {
                        let predicate = trigger.predicate;
                        let source =
                            self.object_predicate_source(Asker::SourceNotKept, predicate, |_| None);
                        super::layers::matches_view_after_tap(self, tapped, predicate, view, source)
                    }
            })
            .map(|trigger| trigger.output.as_ref().clone())
            .collect()
    }

    /// Record `permanent`, just tapped for mana, against every triggered
    /// mana ability predicate on the board.
    fn tapped_for_mana(&self, producer: PlayerId, permanent: PermanentId) -> TappedForMana {
        let mut matched = Vec::new();
        let mut attached = false;
        let board = self.layer_board();
        for trigger in self.mana_triggers(&board) {
            if trigger.only_for.is_some_and(|host| host != permanent) {
                continue;
            }
            let predicate = trigger.predicate;
            // Production reuses one result per predicate across all trigger sources.
            let already_matched = matched.contains(predicate);
            if already_matched
                || self.permanent_matches_predicate(permanent, predicate, Asker::SourceNotKept)
            {
                if !already_matched {
                    matched.push(predicate.clone());
                }
                attached |= trigger.only_for == Some(permanent);
            }
        }
        TappedForMana {
            matched,
            permanent: attached.then_some(permanent),
            multiplier: self.tap_multiplier(producer, permanent),
        }
    }

    /// The product of every production replacement `producer` tapping
    /// `permanent` for mana meets (CR 614.1): Nyxbloom Ancient's triple,
    /// compounding across copies. Bonus mana added afterward is never scaled.
    pub(crate) fn tap_multiplier(&self, producer: PlayerId, permanent: PermanentId) -> u8 {
        self.with_layer_board(|board| {
            self.matching_tap_multiplier(permanent, board, self.tap_multipliers(producer, board))
        })
    }

    /// Replacements that apply to this producer, before matching the tapped permanent.
    fn tap_multipliers(
        &self,
        producer: PlayerId,
        board: &LayerBoard,
    ) -> impl Iterator<Item = (&CardPredicate, u8)> {
        board
            .arithmetic
            .mana_multipliers
            .then(|| self.functioning_replacements(None))
            .into_iter()
            .flatten()
            .filter_map(move |(_, controller, _, effect)| match effect {
                ReplacementEffect::MultiplyTappedMana {
                    who,
                    predicate,
                    multiplier,
                } if who.includes(controller, producer) => Some((predicate, *multiplier)),
                _ => None,
            })
    }

    fn matching_tap_multiplier<'a>(
        &self,
        permanent: PermanentId,
        board: &LayerBoard,
        multipliers: impl Iterator<Item = (&'a CardPredicate, u8)>,
    ) -> u8 {
        multipliers
            .filter(|(predicate, _)| {
                self.permanent_matches_predicate_on_board(
                    permanent,
                    predicate,
                    Asker::SourceNotKept,
                    board,
                )
            })
            .fold(1u8, |total, (_, multiplier)| {
                total.saturating_mul(multiplier)
            })
    }

    /// The triggered mana abilities that `producer` tapping a permanent
    /// for mana triggers, read from the board as the mana is produced
    /// (CR 106.12a): a trigger source removed while the ability's costs were
    /// paid triggers nothing, while the tapped permanent answers from
    /// `tapped` even after it left. In board order.
    pub(crate) fn production_bonuses(
        &self,
        producer: PlayerId,
        tapped: &TappedForMana,
    ) -> Vec<PendingManaBonus> {
        if tapped.matched.is_empty() {
            return Vec::new();
        }
        self.mana_triggers(&self.layer_board())
            .into_iter()
            .filter(|trigger| {
                trigger.who.includes(trigger.controller, producer)
                    && tapped.matched.contains(trigger.predicate)
                    && trigger
                        .only_for
                        .is_none_or(|host| tapped.permanent == Some(host))
            })
            .map(|trigger| PendingManaBonus {
                source: trigger.source,
                printed_index: trigger.printed_index,
                output: trigger.output.into_owned(),
            })
            .collect()
    }

    /// Resolve `bonuses` after `tapped`'s production of `produced` into
    /// `player`'s pool (CR 605.4a): a fixed or single-type bonus adds at
    /// once; a choice among several produced types suspends as a
    /// `ManaChoice` naming its source and holding the rest. The caller
    /// resumes after the last bonus.
    pub(super) fn resolve_mana_bonuses(
        &mut self,
        player: PlayerId,
        tapped: ObjectId,
        produced: &Mana,
        bonuses: Vec<PendingManaBonus>,
        resume: Option<Box<Decision>>,
    ) -> Option<Box<Decision>> {
        let mut pending = bonuses.into_iter();
        while let Some(bonus) = pending.next() {
            let mut choices = bonus.output.alternatives(produced);
            let coverage = self.ability_coverage.as_ref().and_then(|_| {
                let face = self.coverage_face(bonus.source)?;
                let index = bonus.printed_index?;
                let row = default_content_pack().definition(face)?;
                row.triggered_mana_abilities.get(index).filter(|ability| {
                    ability.output == bonus.output
                        || ability.output == TriggeredManaOutput::ChosenColor
                })?;
                Some(CoverageKey(face, AbilityKind::TriggeredMana, index))
            });
            if choices.len() > 1 {
                if let Some(sink) = &mut self.ability_coverage {
                    sink.mana_bonus = coverage;
                }
                return Some(Box::new(Decision::ManaChoice {
                    player,
                    choices,
                    production: ManaProduction::Bonus {
                        source: bonus.source,
                        tapped,
                        produced: produced.clone(),
                        pending: pending.collect(),
                    },
                    resume,
                }));
            }
            if let Some(mana) = choices.pop() {
                if let (Some(sink), Some(key)) = (&mut self.ability_coverage, coverage) {
                    sink.mana(key);
                }
                let origin = self.mana_origin(bonus.source);
                self.state.mana_pool_mut(player).add(&mana, Some(origin));
            }
        }
        resume
    }

    /// The same witness used by automatic production determines PayCost offers.
    pub(crate) fn can_pay_automatic_mana(&self, player: PlayerId, cost: &ManaCost) -> bool {
        let model = self.payment_model(player, None);
        let pool = self.pooled_mana(player);
        self.automatic_payability(&model, &pool, player, cost).1
    }

    /// `(fixed_payable, can_pay)` for `cost` from `pool` using `model`.
    fn automatic_payability(
        &self,
        model: &PaymentModel,
        pool: &Mana,
        player: PlayerId,
        cost: &ManaCost,
    ) -> (bool, bool) {
        let life = self.payment_life_owed(player);
        let exact = model.exact_tap_model();
        let model = exact.as_ref().unwrap_or(model);
        let fixed_payable = model.payable(
            PaymentQuery::new(pool, &Obligation::mana_and_life(cost, life))
                .with_policy(SourcePolicy::FixedOnly),
        );
        if model.coupled.is_some() {
            return (fixed_payable, fixed_payable);
        }
        let can_pay = fixed_payable
            || self.with_choice_tap_model(player, cost, model, |model, owed| {
                model.payable(PaymentQuery::new(pool, &owed).with_policy(SourcePolicy::ManaOnly))
            }) == Some(true);
        (fixed_payable, can_pay)
    }

    /// Pooled mana with every class and expiry intact.
    pub(crate) fn pooled_mana(&self, player: PlayerId) -> Mana {
        self.state.players[player.0].mana_pool.mana().clone()
    }

    /// Observation only. Neither this assignment nor its residual commits a
    /// spend or determines which legal payment choices to offer.
    pub(crate) fn unfunded_mana(&self, player: PlayerId, cost: &ManaCost) -> ManaCost {
        matcher::unfunded(cost, self.state.players[player.0].mana_pool.mana())
    }

    /// `object` as the producer of mana it is adding to a pool.
    pub(crate) fn mana_origin(&self, object: ObjectId) -> ManaOrigin {
        ManaOrigin {
            object,
            definition: self
                .observed_source_definition(object)
                .unwrap_or(crate::state::card::CardDefId::ANONYMOUS),
        }
    }

    pub(crate) fn produce_mana(
        &mut self,
        player: PlayerId,
        cost: &ManaCost,
    ) -> Result<(), AgentError> {
        for tap in self.automatic_taps(player, cost)? {
            self.perform_automatic_tap(player, tap)?;
        }
        Ok(())
    }

    /// The exact production prefix shared by execution and inspection.
    fn automatic_taps(
        &self,
        player: PlayerId,
        cost: &ManaCost,
    ) -> Result<Vec<AutomaticTap>, AgentError> {
        let model = self.payment_model(player, None);
        let obligations = Obligation::mana_and_life(cost, self.payment_life_owed(player));
        let model = model.exact_tap_model().unwrap_or(model);
        let pool = self.pooled_mana(player);
        let path = model.plan(pool.clone(), obligations, SourcePolicy::FixedOnly);
        if model.coupled.is_some() {
            // A later source may depend on an earlier tap. Execute the witness in order.
            let path = path.ok_or_else(|| AgentError("not enough exact automatic mana".into()))?;
            return Ok(path
                .into_iter()
                .take_while(|step| !matches!(step, PaymentStep::Spend))
                .map(|step| match step {
                    PaymentStep::Fixed(source) => AutomaticTap::fixed(source),
                    _ => unreachable!("fixed-only witness"),
                })
                .collect());
        }
        let Some(path) = path else {
            return self
                .automatic_choice_taps(player, cost, model)
                .ok_or_else(|| AgentError("not enough automatic mana".into()));
        };
        // The witness proved the cost payable; the choice selects
        // which fixed sources pay it. Only the payer's own hand and
        // permanents are read.
        let choice = model.choose_taps(
            &pool,
            cost,
            &self.saved_obligations(player),
            &path,
            || self.source_reluctance(&model),
            || self.payment_followups(player, cost, &model),
        );
        let sources = model.sources;
        Ok(choice
            .taps
            .into_iter()
            .map(|index| AutomaticTap::fixed(sources[index].permanent))
            .collect())
    }

    /// If fixed sources cannot fund a payment, let the existing witness
    /// select colors from simple tap abilities. Costs such as sacrificing a
    /// Treasure and non-mana instructions still require an explicit activation.
    fn automatic_choice_taps(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        model: PaymentModel<'_>,
    ) -> Option<Vec<AutomaticTap>> {
        let pool = self.pooled_mana(player);
        let path = self.with_choice_tap_model(player, cost, &model, |model, owed| {
            model.plan(pool.clone(), owed, SourcePolicy::ManaOnly)
        })??;
        let mut positions = None;
        let mut taps = Vec::new();
        let mut steps = path.into_iter();
        while let Some(step) = steps.next() {
            let permanent = match step {
                PaymentStep::Fixed(source) | PaymentStep::Activate(source, _) => source,
                PaymentStep::Spend => break,
                _ => unreachable!("automatic witness contains only tap abilities"),
            };
            let positions = positions.get_or_insert_with(|| {
                model
                    .sources
                    .iter()
                    .enumerate()
                    .map(|(i, source)| (source.permanent, i))
                    .collect::<FastHashMap<_, _>>()
            });
            let index = positions[&permanent];
            let source = &model.sources[index];
            let activation = match step {
                PaymentStep::Activate(_, ability) => {
                    let (Some(PaymentStep::Spend), Some(PaymentStep::Output(mode))) =
                        (steps.next(), steps.next())
                    else {
                        unreachable!("simple tap witness")
                    };
                    let activation = source
                        .abilities
                        .iter()
                        .find(|a| a.kind == ManaActivationKind::Activated(ability))?;
                    Some((ability, activation.outputs[mode].clone()))
                }
                _ => None,
            };
            taps.push((
                index,
                AutomaticTap {
                    permanent,
                    activation,
                },
            ));
        }

        // A search witness may tap a basic or restricted source before finding
        // the dual needed for a colored pip. Prune its concrete outputs in
        // preference order, retaining the witness's execution order.
        fn tap_output<'a>(
            sources: &'a [ManaSource],
            index: usize,
            tap: &'a AutomaticTap,
        ) -> &'a Mana {
            tap.activation
                .as_ref()
                .map(|(_, mana)| mana)
                .unwrap_or_else(|| sources[index].fixed.as_ref().unwrap())
        }
        let mut produced = pool;
        for (index, tap) in &taps {
            produced.add(tap_output(&model.sources, *index, tap));
        }
        let owed = u16::from(cost.mana_value);
        if produced.total() > owed {
            let tail = self.saved_obligations(player);
            let reluctance = self.source_reluctance(&model);
            let mut order: Vec<_> = (0..taps.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                let oa = tap_output(&model.sources, taps[a].0, &taps[a].1);
                let ob = tap_output(&model.sources, taps[b].0, &taps[b].1);
                reluctance[taps[b].0]
                    .cmp(&reluctance[taps[a].0])
                    .then_with(|| autotapper::cmp_mana_output(ob, oa))
                    .then_with(|| b.cmp(&a))
            });
            let mut keep = vec![true; taps.len()];
            for i in order {
                if produced.total() <= owed {
                    break;
                }
                let mana = tap_output(&model.sources, taps[i].0, &taps[i].1);
                let surplus = if tail.is_empty() {
                    model.is_surplus(&produced, mana, cost, &[])
                } else {
                    model
                        .tapped(
                            taps.iter()
                                .enumerate()
                                .filter(|(j, _)| *j != i && keep[*j])
                                .map(|(_, (index, _))| *index),
                        )
                        .is_surplus(&produced, mana, cost, &tail)
                };
                if surplus {
                    keep[i] = false;
                    produced.spend(mana);
                }
            }
            let mut keep = keep.into_iter();
            taps.retain(|_| keep.next().unwrap());
        }
        Some(taps.into_iter().map(|(_, tap)| tap).collect())
    }

    /// Price or plan using only activations suitable for automatic execution.
    fn with_choice_tap_model<T>(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        model: &PaymentModel,
        query: impl FnOnce(&PaymentModel<'_>, Vec<Obligation>) -> T,
    ) -> Option<T> {
        let mut has_automatic = false;
        let mut has_manual = false;
        for ability in model.sources.iter().flat_map(|s| &s.abilities) {
            if ability.automatic {
                has_automatic = true;
            } else {
                has_manual = true;
            }
        }
        if !has_automatic {
            return None;
        }
        let mut obligations = vec![Obligation::mana(cost.clone())];
        obligations.extend(self.saved_obligations(player));
        if !has_manual {
            return Some(query(model, obligations));
        }
        let mut choice_model = model.clone();
        for source in Arc::make_mut(&mut choice_model.sources) {
            source.abilities.retain(|activation| activation.automatic);
        }
        Some(query(&choice_model, obligations))
    }

    /// Costs of the callers suspended behind the payment now being made.
    fn saved_obligations(&self, player: PlayerId) -> Vec<Obligation> {
        let Some(caller) = &self.state.suspended_decision else {
            // The colored, convoke and waterbend obligations can all belong
            // to this one announced cost. Paying it with mana replaces them all.
            return Obligation::life(self.payment_life_owed(player))
                .into_iter()
                .collect();
        };
        let mut obligations = self.payment_obligations(player);
        if let Decision::Payment(payment) = &caller.decision {
            if payment.can_decline() {
                // The caller is testing payment of this optional mana cost.
                obligations.extend(Obligation::life(payment.tail_life_cost()));
                return obligations;
            }
        }
        obligations.into_iter().skip(1).collect()
    }

    /// How reluctantly the smart payer taps each of `model`'s sources, read
    /// from the layered view: a creature (a land that is currently one
    /// included), then any other nonland permanent, then a land with an
    /// activated ability on the battlefield, mana abilities with a choice or
    /// a cost among them, then a land without the basic supertype, then a
    /// basic land. Static and triggered abilities do not count: tapping the
    /// land for mana gives none of them up.
    fn source_reluctance(&self, model: &PaymentModel) -> Vec<autotapper::Reluctance> {
        use autotapper::Reluctance;
        self.with_layer_board(|board| {
            model
                .sources
                .iter()
                .filter_map(|source| {
                    let view = board.get(source.permanent)?;
                    let basic = || {
                        self.state[source.object]
                            .supertypes
                            .iter()
                            .any(|supertype| supertype.eq_ignore_ascii_case("basic"))
                    };
                    Some(if view.is_creature() {
                        Reluctance::Creature
                    } else if !view.is_land() {
                        Reluctance::Permanent
                    } else if view
                        .activated_abilities
                        .iter()
                        .any(|ability| ability.zone == ActivationZone::Battlefield)
                    {
                        Reluctance::UtilityLand
                    } else if basic() {
                        Reluctance::BasicLand
                    } else {
                        Reluctance::Land
                    })
                })
                .collect()
        })
    }

    /// Bounded mana-cost options for automatic source preference. Hand costs
    /// are deduplicated; this is not a count of playable cards. Each other
    /// castable card in the payer's hand at its cost with default cast
    /// choices, less one copy of the spell being paid for, which is still in
    /// hand at this boundary. Then each non-mana battlefield ability of a
    /// permanent the payer controls with a positive mana cost as charged now.
    ///
    /// An ability is listed when its source's activations are not prohibited,
    /// its use limit is not spent, its turn restriction and life cost hold
    /// and, for a {T} cost, its source can tap; `tapping` then names that
    /// source, which neither pays for the ability nor survives a payment
    /// that taps it. Timing within the turn, targets and the other costs
    /// (sacrifice, counted taps, crew, discard, waterbend taps) are not
    /// checked, as for hand cards. Single-use abilities matching the paid
    /// cost are excluded by cost equality, not activation identity; this
    /// can also exclude another source with the same cost.
    fn payment_followups(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        model: &PaymentModel,
    ) -> autotapper::PaymentProbe {
        let mut paying = match &cost.purpose {
            SpendingContext::Cast { spell, .. } => Some(spell.clone()),
            _ => None,
        };
        let mut probe = autotapper::PaymentProbe::default();
        let mut instant = Vec::new();
        for card in self.state.zone_cards(ZoneType::Hand, player) {
            let object_id = self.state.object_of(card);
            let object = &self.state[object_id];
            if !object.types.is_castable() {
                continue;
            }
            if paying.as_ref() == Some(&SpellSnapshot(object.copiable_definition())) {
                paying = None;
                continue;
            }
            let cast = Default::default();
            let Some(cost) = self.unpriced_spell_cost(object_id, cast) else {
                continue;
            };
            let followup = if cost.monocolored_hybrid().is_empty()
                && !self.price_depends_on_hybrid_colors(player, object_id, cast, &cost)
            {
                self.price_spell_cost(player, object_id, cast, None, cost)
            } else if let Some(cost) = self.payable_spell_cost(player, object_id, cast, None) {
                cost
            } else {
                continue;
            };
            if followup.mana_value == 0 {
                continue;
            }
            let timing = self.has_instant_timing(player, object_id, Default::default());
            match probe.followups.iter().position(|known| *known == followup) {
                Some(index) => instant[index] |= timing,
                None => {
                    probe.followups.push(followup);
                    instant.push(timing);
                }
            }
        }
        probe.followups.truncate(autotapper::FOLLOWUPS);
        probe.instant = instant
            .iter()
            .take(autotapper::FOLLOWUPS)
            .enumerate()
            .fold(0, |set, (i, timing)| set | u64::from(*timing) << i);
        probe.hand = match probe.followups.len() {
            autotapper::FOLLOWUPS => u64::MAX,
            cards => (1 << cards) - 1,
        };
        probe.tapping = vec![None; probe.followups.len()];
        // One board for every view; a permanent with no activated
        // ability (a basic land's mana ability is not one) costs nothing more.
        let board = self.layer_board();
        if self.nonmana_priority_locked(player) {
            return probe;
        }
        for (index, source) in model.sources.iter().enumerate() {
            let Some(raw) = board.get(source.permanent) else {
                continue;
            };
            if raw.activated_abilities.is_empty() {
                continue;
            }
            let Some(permanent) = self.state.permanents[source.permanent].as_ref() else {
                continue;
            };
            if self.activations_prohibited(source.permanent)
                || self.nonmana_source_prohibited(permanent.object)
            {
                continue;
            }
            let view = self.finalized_view(&board, player, source.permanent, raw);
            let can_tap = !permanent.tapped
                && (!permanent.without_continuous_control
                    || !self.summoning_sick_for_activation(&board, source.permanent, &view));
            for ability in view.activated_abilities.iter() {
                if probe.followups.len() == autotapper::FOLLOWUPS {
                    return probe;
                }
                let single_use = ability.taps_source()
                    || ability.sacrifices_source()
                    || ability.is_use_limited();
                if ability.zone != ActivationZone::Battlefield
                    || ability.mana_cost.mana_value == 0
                    || !ability.mana_cost.monocolored_hybrid().is_empty()
                    || ability.mana_choices().is_some()
                    || self.activation_used(permanent, ability, self.activation_limits(player))
                    || self
                        .check_activation_terms(player, permanent.object, ability)
                        .is_err()
                    || (ability.taps_source() && !can_tap)
                    || (single_use && ability.mana_cost == *cost)
                {
                    continue;
                }
                let tapping = ability.taps_source().then_some(index);
                let known = probe
                    .followups
                    .iter()
                    .zip(&probe.tapping)
                    .skip(probe.hand.count_ones() as usize)
                    .any(|(known, tap)| *known == ability.mana_cost && *tap == tapping);
                if !known {
                    probe.followups.push(ability.mana_cost.clone());
                    probe.tapping.push(tapping);
                }
            }
        }
        probe
    }

    /// Commit precisely the selected unit, retaining its expiry identity.
    fn spend_mana_unit(
        &mut self,
        player: PlayerId,
        unit: &Mana,
        cost: &ManaCost,
    ) -> Vec<SpentMana> {
        let combat_unit = unit
            .classes()
            .first()
            .is_some_and(|(class, _)| class.expiry == ManaExpiry::EndOfCombat);
        let pool = self.state.mana_pool_mut(player);
        let spent = pool.spend(unit, &cost.purpose);
        if !combat_unit {
            let remaining_non_combat = pool.total() - pool.expiry_total(ManaExpiry::EndOfCombat);
            if let Some(capture) = self.mana_capture(player) {
                capture.remove(unit.total(), remaining_non_combat, false);
            }
        }
        spent
    }

    /// Feasible unit selections preserve every saved caller, including the
    /// output of an in-progress filter before the outer cast's remaining cost.
    pub(crate) fn mana_spend_choices(
        &self,
        player: PlayerId,
        cost: &ManaCost,
    ) -> Vec<ManaSpendChoice> {
        let pool = self.pooled_mana(player);
        let obligations = self.payment_obligations(player);
        let tail = obligations.get(1..).unwrap_or(&[]);
        let model = (!tail.is_empty()).then(|| self.payment_model(player, None));
        let spending_upfront = matches!(
            self.state.suspended_decision.as_ref().map(|s| &s.decision),
            Some(Decision::ManaSpend { completion, .. }) if matches!(completion.as_ref(), SpendCompletion::Upfront(_))
        );
        // When every usable unit is needed, only the first feasible ordering
        // matters: all orders leave the same receipt and remaining pool.
        let limit = if pool.usable_total(cost) == u16::from(cost.mana_value) {
            1
        } else {
            usize::MAX
        };
        pool.spending_choices(cost)
            .into_iter()
            .filter(|choice| {
                let mut remaining = pool.clone();
                remaining.spend(&choice.unit);
                if !remaining.can_pay(&choice.remaining) {
                    return false;
                }
                let Some(model) = &model else {
                    return true;
                };
                if let Some(coupled) = &model.coupled {
                    if self.state.suspended_decision.is_some() {
                        let mut owed = self.payment_obligations_for(player, model);
                        if !spending_upfront {
                            owed.remove(0);
                        }
                        return coupled
                            .plan(
                                pool.clone(),
                                owed,
                                SourcePolicy::All,
                                Some(PaymentCandidate::Spend(choice.clone())),
                            )
                            .is_some();
                    }
                }
                let mut obligations = vec![Obligation::mana(choice.remaining.clone())];
                obligations.extend_from_slice(tail);
                let mut search = PaymentSearch::new(&obligations);
                model
                    .witness(
                        PaymentSearchState {
                            resources: model.resources(),
                            pool: remaining,
                            life: model.life,
                            obligations,
                            prefix: Some(0),
                        },
                        SourcePolicy::All,
                        &mut search,
                    )
                    .is_some()
            })
            .take(limit)
            .collect()
    }

    pub(crate) fn begin_mana_spend(
        &mut self,
        player: PlayerId,
        cost: ManaCost,
        completion: SpendCompletion,
        frame: EffectFrame,
    ) -> Result<(), AgentError> {
        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame,
            decision: Decision::ManaSpend {
                player,
                cost,
                spent: PaymentReceipt::default(),
                completion: Box::new(completion),
            },
        });
        self.advance_mana_spend(None)
    }

    pub(crate) fn advance_mana_spend(
        &mut self,
        mut selected: Option<usize>,
    ) -> Result<(), AgentError> {
        loop {
            let Some(suspended) = self.state.suspended_decision.as_ref() else {
                return Ok(());
            };
            let Decision::ManaSpend {
                player,
                cost,
                completion,
                ..
            } = &suspended.decision
            else {
                return Ok(());
            };
            let player = *player;
            let cost = cost.clone();
            if cost.mana_value > 0 {
                let choices = self.mana_spend_choices(player, &cost);
                let index = match selected.take() {
                    Some(index) => index,
                    None if choices.len() == 1 => 0,
                    None if !choices.is_empty() => return Ok(()),
                    None => return Err(AgentError("no feasible mana spending choice".into())),
                };
                let choice = choices
                    .get(index)
                    .ok_or_else(|| AgentError("illegal mana spending choice".into()))?;
                let count_paid = !matches!(**completion, SpendCompletion::Upfront(_));
                let receipt = self.spend_mana_unit(player, &choice.unit, &cost);
                if count_paid {
                    if let Some(exposure) = self.exposure_mut() {
                        exposure.paid(player, u64::from(choice.unit.total()));
                    }
                }
                let suspended = self.state.suspended_decision_mut().as_mut().unwrap();
                let Decision::ManaSpend { cost, spent, .. } = &mut suspended.decision else {
                    unreachable!()
                };
                *cost = choice.remaining.clone();
                spent.record_mana(receipt);
                continue;
            }
            let suspended = self.state.suspended_decision_mut().take().unwrap();
            let Decision::ManaSpend {
                spent, completion, ..
            } = suspended.decision
            else {
                unreachable!()
            };
            match *completion {
                SpendCompletion::Announced(mut payment) => {
                    payment.receipt.record_mana(spent.mana().iter().cloned());
                    // Read before the drop: waterbending is the `Mana` help.
                    if payment.waterbends() {
                        self.record_bending(player, crate::flow::turn::Bending::Water);
                    }
                    payment
                        .owed
                        .retain(|component| !matches!(component, CostComponent::Mana { .. }));
                    self.advance_payment(player, payment)?;
                }
                SpendCompletion::Upfront(decision) => {
                    self.complete_mana_upfront(SuspendedResolution {
                        frame: suspended.frame,
                        decision: *decision,
                    });
                }
                SpendCompletion::Resolution(mut payment) => {
                    payment.receipt.record_mana(spent.mana().iter().cloned());
                    self.advance_resolution_payment(payment, suspended.frame);
                }
                SpendCompletion::Foretell(card) => self.complete_foretell(player, card),
                SpendCompletion::Suspend(card) => self.complete_suspend(card),
            }
            return Ok(());
        }
    }

    /// The mana `player` could produce now by tapping each untapped
    /// permanent's mana abilities once, read from the layered board.
    pub fn producible_mana(&self, player: PlayerId) -> Mana {
        let mut total = Mana::default();
        let board = self.layer_board();
        let triggers = self.mana_triggers(&board);
        let multipliers: Vec<_> = self.tap_multipliers(player, &board).collect();
        for permanent_id in self.iter_battlefield_permanents(player) {
            let Some(raw) = board.get(permanent_id) else {
                continue;
            };
            let view = self.finalized_view(&board, player, permanent_id, raw);
            if view.mana_abilities.is_empty()
                || !self.permanent_can_pay_tap_cost(permanent_id)
                || self.activations_prohibited(permanent_id)
            {
                continue;
            }
            let multiplier =
                self.matching_tap_multiplier(permanent_id, &board, multipliers.iter().copied());
            let bonuses = self.tap_bonuses(&triggers, player, permanent_id, raw);
            if let (Some(mana), _) = Self::fixed_tap_payment(&view, multiplier, &bonuses) {
                total.add(&mana);
            }
        }
        total
    }

    /// CR 106.4 — pools empty as each step/phase ends, applying a single
    /// per-unit disposition (`Drop | Keep | Recolor(Color)`) across classes
    /// whose expiry ends here while leaving later-expiring classes intact.
    pub(crate) fn clear_mana_pools(&mut self, step: StepKind) {
        let combat_expires = matches!(step, StepKind::EndOfCombat | StepKind::Cleanup);
        let expires = |expiry: ManaExpiry| match expiry {
            ManaExpiry::Step => true,
            ManaExpiry::EndOfCombat => combat_expires,
            ManaExpiry::EndOfTurn => step == StepKind::Cleanup,
        };
        for player in [PlayerId(0), PlayerId(1)] {
            if self.state.players[player.0].mana_pool.total() == 0 {
                continue;
            }
            let becomes_red = self.unspent_mana_becomes_red(player);
            let keeps_red = !becomes_red && self.keeps_unspent_mana(player, Color::Red);
            let summary = self
                .state
                .mana_pool_mut(player)
                .empty_expiring(expires, |color| {
                    if becomes_red {
                        EmptyDisposition::Recolor(Color::Red)
                    } else if keeps_red && color == Color::Red {
                        EmptyDisposition::Keep
                    } else {
                        EmptyDisposition::Drop
                    }
                });
            if let Some(capture) = self.mana_capture(player) {
                if summary.regular_expired > 0 {
                    capture.remove(summary.regular_lost, summary.remaining_non_combat, true);
                }
                capture.combat_expired += u64::from(summary.combat_lost);
            }
        }
    }

    /// Whether `player` controls a permanent or emblem replacing mana loss (CR 614.1a).
    fn unspent_mana_becomes_red(&self, player: PlayerId) -> bool {
        self.functioning_replacements(Some(player))
            .any(|(_, _, _, effect)| matches!(effect, ReplacementEffect::UnspentManaBecomesRed))
    }
}

/// A triggered mana ability on the battlefield and its controller, the
/// "you" its `who` is relative to.
struct ManaTrigger<'a> {
    source: ObjectId,
    controller: PlayerId,
    who: crate::state::ability::Actor,
    /// The permanent this trigger is attached to, when only its taps trigger it.
    only_for: Option<PermanentId>,
    predicate: &'a CardPredicate,
    output: Cow<'a, TriggeredManaOutput>,
    printed_index: Option<usize>,
}

/// Each distinct total the triggered mana abilities `bonuses` can add after a
/// production of `produced`: one per combination of their alternatives.
fn bonus_alternatives(produced: &Mana, bonuses: &[TriggeredManaOutput]) -> Vec<Mana> {
    let mut totals = vec![Mana::default()];
    for bonus in bonuses {
        let alternatives = bonus.alternatives(produced);
        if alternatives.is_empty() {
            continue;
        }
        let mut next = Vec::new();
        for total in &totals {
            for alternative in &alternatives {
                let mut sum = total.clone();
                sum.add(alternative);
                if !next.contains(&sum) {
                    next.push(sum);
                }
            }
        }
        totals = next;
    }
    totals
}

/// The mana a fixed source adds when tapped: every fixed production at once.
pub(crate) fn fixed_output(view: &Characteristics) -> Mana {
    let mut output = Mana::default();
    for ability in &view.mana_abilities {
        output.add(&ability.mana);
    }
    output
}

/// Whether untapped automatic taps produce at most `limit` total units and no
/// source has two outputs with different spend effects.
fn automatic_units_within(sources: &[ManaSource], limit: u16) -> bool {
    let mut total = 0_u16;
    for source in sources.iter().filter(|s| s.untapped) {
        let mut source_units = 0_u16;
        let mut first_output: Option<&Mana> = None;
        for output in source.fixed.iter().chain(
            source
                .abilities
                .iter()
                .filter(|a| a.automatic)
                .flat_map(|a| a.outputs.iter()),
        ) {
            source_units = source_units.max(output.total());
            if let Some(first) = first_output {
                if !same_spend_effects(first, output) {
                    return false;
                }
            } else {
                first_output = Some(output);
            }
        }
        total = total.saturating_add(source_units);
        if total > limit {
            return false;
        }
    }
    true
}

/// Remaining `[W, U, B, R, G, C, generic]` pips after spending every unit of
/// `pool` against a non-hybrid `cost` (`pool.spendable_units(cost) == pool.total()`).
fn remaining_pips(pool: &Mana, cost: &ManaCost) -> Option<[u8; 7]> {
    if !cost.hybrid.is_empty() || cost.has_phyrexian() {
        return None;
    }
    let avail = pool.usable_colors(&cost.purpose);
    let mut rest = cost.cost;
    let mut excess: u8 = 0;
    for (have, required) in avail.into_iter().zip(rest[..6].iter_mut()) {
        let used = have.min(*required);
        *required -= used;
        excess = excess.saturating_add(have - used);
    }
    rest[Color::Generic as usize] = rest[Color::Generic as usize].checked_sub(excess)?;
    Some(rest)
}

/// A fully consumed output leaves only applicable riders on its receipt.
fn same_spend_effects(a: &Mana, b: &Mana) -> bool {
    fn effects(mana: &Mana) -> impl Iterator<Item = (&crate::state::mana::SpendEffect, u16)> {
        mana.classes().iter().filter_map(|(class, amounts)| {
            Some((
                class.effect.as_ref()?,
                amounts.iter().copied().map(u16::from).sum(),
            ))
        })
    }
    effects(a).eq(effects(b))
}

/// Fixed sources derive their output from their characteristics. A simple
/// choice-output activation carries its ability index and the chosen mana.
struct AutomaticTap {
    permanent: PermanentId,
    activation: Option<(usize, Mana)>,
}

fn automatic_bonus_choice() -> AgentError {
    AgentError("automatic mana prefix encountered a bonus choice".into())
}

impl AutomaticTap {
    fn fixed(permanent: PermanentId) -> Self {
        Self {
            permanent,
            activation: None,
        }
    }
}

pub(super) fn scale_mana_choices(choices: &mut [Mana], factor: u8) {
    if factor != 1 {
        for choice in choices {
            choice.scale(factor);
        }
    }
}

/// Each distinct pool addition of a mana ability with `outputs` followed by
/// the triggered mana abilities it triggers. The planner reads these as one
/// output choice; play resolves the bonuses' own choices afterward.
fn production_alternatives(mut outputs: Vec<Mana>, bonuses: &[TriggeredManaOutput]) -> Vec<Mana> {
    if bonuses.is_empty() {
        // Keep the owned modes and their class metadata. Deduplicate in place,
        // preserving the first occurrence and therefore the first witness.
        let mut index = 0;
        while index < outputs.len() {
            if outputs[..index].contains(&outputs[index]) {
                outputs.remove(index);
            } else {
                index += 1;
            }
        }
        return outputs;
    }
    let mut totals = Vec::new();
    for mut output in outputs {
        let mut alternatives = bonus_alternatives(&output, bonuses);
        // A deterministic bonus needs no copy of the original production.
        if alternatives.len() == 1 {
            output.add(&alternatives.pop().unwrap());
            if !totals.contains(&output) {
                totals.push(output);
            }
        } else {
            for bonus in alternatives {
                let mut sum = output.clone();
                sum.add(&bonus);
                if !totals.contains(&sum) {
                    totals.push(sum);
                }
            }
        }
    }
    totals
}

/// `cost` as obligations: the rest paid with mana, then `keyword` of its
/// generic that the taps convoke or improvise names may pay, then
/// `waterbend` that any artifact's or creature's tap may pay. Every
/// keyword tapper may also waterbend, so a tap pays the waterbend part only
/// when nothing else could.
fn tap_obligations(cost: &ManaCost, keyword: u8, waterbend: u8, convoke: bool) -> Vec<Obligation> {
    let generic = |amount: u8| {
        let mut generic = ManaCost {
            purpose: cost.purpose.clone(),
            ..ManaCost::default()
        };
        generic.set_generic(amount);
        generic
    };
    let taps = if convoke && !Taps::Convoke.convoke_pips(cost).is_empty() {
        Taps::Convoke
    } else {
        Taps::None
    };
    let mut obligations = vec![Obligation::Pay {
        cost: cost.reduced_generic(keyword + waterbend),
        taps,
    }];
    for (amount, taps) in [(keyword, Taps::Keyword), (waterbend, Taps::Any)] {
        if amount > 0 {
            obligations.push(Obligation::Pay {
                cost: generic(amount),
                taps,
            });
        }
    }
    obligations
}

#[cfg(test)]
mod tests;
