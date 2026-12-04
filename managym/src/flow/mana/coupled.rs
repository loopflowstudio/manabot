//! Exact payment transitions when an activation changes what another step reads.

use super::*;
use crate::flow::payment::{GraveyardExile, TapPayment};
use crate::state::card::{Keyword, Keywords, PrintedCharacteristics, StaticAbility};
use crate::state::effect::Modification;
use crate::state::payment::Toward;
use crate::state::permanent::Permanent;
use std::borrow::Cow;

#[derive(Clone)]
pub(super) struct CoupledPayment<'a> {
    game: &'a Game,
    player: PlayerId,
    ordered_taps: bool,
    pub(super) reservations: Vec<SourceReservation>,
    help: Help,
    /// Graveyard cards the cost exiles after its mana that the mana
    /// abilities must put there first (CR 601.2g-h).
    graveyard: Option<GraveyardExile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct HelpedCost {
    pub(super) cost: ManaCost,
    pub(super) permissions: CostPermissionContext,
    pub(super) life: u32,
}

impl HelpedCost {
    fn pay_pip(&mut self, color: Color) {
        self.cost = self.cost.less_pip(color);
        self.permissions.waterbend = self.permissions.waterbend.min(self.cost.generic());
    }
}

#[derive(Clone)]
pub(super) enum PaymentCandidate {
    Produce(PermanentId, ManaActivationKind),
    CountedTap(PermanentId),
    HelpTap(PermanentId, TapPayment),
    DelveExile(ObjectId),
    Mode(usize),
    Spend(ManaSpendChoice),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PaymentCoupling {
    Invariant,
    Sensitive,
    Mutator,
}

impl PaymentModel<'_> {
    /// Only for independent taps. After the selected ability produces mana,
    /// paying N pips can need at most N further taps of identical sources:
    /// any tap that supplies no spent unit can be omitted. Keep every other
    /// output profile, and reserve the chosen permanent's whole tap.
    pub(super) fn independent_tap_payable(
        &self,
        source_index: usize,
        ability_pos: usize,
        pool: &Mana,
        pending: &[Obligation],
        mut pips: usize,
    ) -> bool {
        let source = &self.sources[source_index];
        let ability = &source.abilities[ability_pos];
        if pending.is_empty() {
            return !ability.outputs.is_empty();
        }
        let others = self.sources.iter().filter(|other| {
            if !other.untapped || other.permanent == source.permanent {
                return false;
            }
            if !source.same_payment_profile(other) {
                return true;
            }
            if pips == 0 {
                return false;
            }
            pips -= 1;
            true
        });
        let remainder = Self {
            sources: Arc::new(others.cloned().collect()),
            life: self.life,
            coupled: None,
            cache: None,
        };
        let mut obligations = Self::activation_obligations(ability);
        obligations.extend_from_slice(pending);
        remainder
            .search(pool.clone(), obligations, SourcePolicy::All)
            .is_some()
    }

    /// The synchronous prefix uses only simple taps. It is safe when
    /// those taps cannot alter the board that prices or produces mana.
    pub(super) fn exact_tap_model(&self) -> Option<Self> {
        let coupled = self.coupled.as_ref()?;
        if coupled.ordered_taps || coupled.graveyard.is_some() {
            return None;
        }
        Some(Self {
            coupled: None,
            cache: None,
            sources: self.sources.clone(),
            life: self.life,
        })
    }

    pub(super) fn fixed_tap_payable(
        &self,
        permanent: PermanentId,
        output: &Mana,
        mut pool: Mana,
        obligations: Vec<Obligation>,
    ) -> bool {
        if let Some(coupled) = &self.coupled {
            return coupled.payable_after(
                pool,
                obligations,
                PaymentCandidate::Produce(permanent, ManaActivationKind::FixedTap),
            );
        }
        pool.add(output);
        self.payable_after_tap(permanent, pool, obligations)
    }
}

fn coupling(
    profile: BoardArithmeticProfile,
    help: Help,
    loses_rules: bool,
    reads_graveyard: bool,
    ability: &ManaActivation,
) -> PaymentCoupling {
    if profile.reads.mana
        || reads_graveyard && ability.facts.sacrifices
        || profile.stateful_tap() && (ability.tap_source || ability.tap_count > 0)
        || profile.activation_mutates(ability.facts, help)
    {
        PaymentCoupling::Mutator
    } else if ability.facts.reads
        || profile.writes_non_pt
        || loses_rules
        || ability.tap_source && profile.stateful_triggers
    {
        PaymentCoupling::Sensitive
    } else {
        PaymentCoupling::Invariant
    }
}

impl Game {
    /// Inspect both seats' underlying rules, including inactive sources.
    /// The caller supplies the statics safe for its particular payment step.
    fn fixed_mana_sources(&self, allows_rules: impl Fn(&PrintedCharacteristics) -> bool) -> bool {
        self.state.suspended_decision.is_none()
            && self.state.effects.is_empty()
            && self.functioning_command_objects(None).next().is_none()
            && self.state.permanents.iter().flatten().all(|permanent| {
                let object = &self.state[permanent.object];
                allows_rules(object)
                    && object.triggered_mana_abilities.is_empty()
                    && object.activated_abilities.iter().all(|ability| {
                        !ability.is_mana_ability()
                            || ability.is_simple_mana_tap()
                                && !profile::ability_reads_board(ability)
                    })
            })
    }
}

impl<'a> CoupledPayment<'a> {
    /// Sacrificing a source may supply a missing graveyard card. The mana
    /// profile alone cannot tell a card from a token or a redirected death.
    /// Keep payment-local bindings distinct even if the board allows a swap.
    pub(super) fn graveyard_source_reps(
        &self,
        sources: &[ManaSource],
        include_simple_taps: bool,
    ) -> Option<Vec<Option<usize>>> {
        let graveyard = self.graveyard.as_ref()?;
        self.game
            .interchangeable_permanent_reps(sources.iter().map(|source| {
                let candidate = source
                    .abilities
                    .iter()
                    .any(|a| include_simple_taps || !a.automatic)
                    && Some(source.object) != graveyard.source
                    && Some(source.object) != graveyard.excluded
                    && !self
                        .reservations
                        .iter()
                        .any(|r| r.permanent == source.permanent);
                candidate.then_some(source.permanent)
            }))
    }

    /// The coupled search tries its pure finish first. Once delve has no
    /// generic pip left, that finish is an ordinary mana payment if only
    /// fixed sources remain and tapping them cannot change their output.
    pub(super) fn fixed_delve_witness(
        &self,
        model: &PaymentModel<'_>,
        pool: &Mana,
        obligations: &[Obligation],
        policy: SourcePolicy,
    ) -> Option<Vec<PaymentStep>> {
        let [Obligation::Helped(helped)] = obligations else {
            return None;
        };
        if policy != SourcePolicy::All
            || helped.permissions.help.delve.is_none()
            || helped.cost.generic() != 0
            || helped.permissions.help.convoke
            || helped.life != 0
            || self.ordered_taps
            || self.graveyard.is_some()
            || self.game.state.suspended_decision.is_some()
            || self.game.is_game_over()
            || model.sources.iter().any(|s| !s.abilities.is_empty())
        {
            return None;
        }
        model.direct_witness(
            pool.clone(),
            &DirectPayment {
                cost: &helped.cost,
                taps: Taps::None,
                split: None,
            },
        )
    }

    /// Count ordinary mana pips only when each tap consumes itself and
    /// produces one of its current outputs. A hexproof grant can change on
    /// tap, but no mana ability may read it.
    pub(super) fn independent_tap_pips(&self, obligations: &[Obligation]) -> Option<usize> {
        if self.graveyard.is_some() {
            return None;
        }
        let pips = obligations.iter().try_fold(0, |total, owed| match owed {
            Obligation::Pay {
                cost,
                taps: Taps::None,
            } => Some(total + usize::from(cost.mana_value)),
            _ => None,
        })?;
        let hexproof = Keywords::of(&[Keyword::Hexproof]);
        let fixed = self.game.fixed_mana_sources(|object| {
            object.statics.iter().all(|ability| {
                matches!(ability, StaticAbility::KeywordGrant(grant) if grant.keywords == hexproof)
            })
        });
        fixed.then_some(pips)
    }

    /// After one delve exile, fixed sources and unconditional spell grants
    /// see the same remaining cost whichever graveyard card paid the pip.
    pub(super) fn interchangeable_delve_cards(&self, game: &Game) -> bool {
        self.graveyard.is_none()
            && game.state.exile_links.is_empty()
            && game.fixed_mana_sources(|object| {
                object.replacement_effects.is_empty()
                    && object.statics.iter().all(|ability| {
                        matches!(ability, StaticAbility::SpellsHave { predicate, .. }
                            if predicate == &CardPredicate::default())
                    })
            })
    }

    pub(super) fn new(
        game: &'a Game,
        player: PlayerId,
        profile: BoardArithmeticProfile,
        help: Help,
        sources: &[ManaSource],
        graveyard: Option<GraveyardExile>,
    ) -> Option<Self> {
        // The resource filters can remove sources after this check. Keeping a
        // coupled classification is safe even when a reservation does so.
        let ordered_taps = profile.stateful_tap()
            || game
                .state
                .suspended_decision
                .as_ref()
                .is_some_and(|suspended| {
                    matches!(suspended.decision, Decision::OrderReplacement { .. })
                        || suspended
                            .decisions()
                            .any(|decision| upfront_mutates(game, profile, help, decision))
                });
        (ordered_taps
            || graveyard.is_some()
            || help.delve.is_some() && profile.stateful_delve()
            || sources
                .iter()
                .flat_map(|source| &source.abilities)
                .any(|ability| profile.activation_mutates(ability.facts, help)))
        .then(|| Self {
            game,
            player,
            ordered_taps,
            reservations: Vec::new(),
            help,
            graveyard,
        })
    }

    /// A fixed mana tap and a waterbend tap spend the same permanent. Their
    /// maximum bounds its contribution only if payment cannot open new supply.
    pub(super) fn waterbend_shortfall(
        &self,
        sources: &[ManaSource],
        pool: &Mana,
        obligations: &[Obligation],
    ) -> bool {
        let [Obligation::Helped(helped)] = obligations else {
            return false;
        };
        let cost = &helped.cost;
        if helped.permissions.waterbend == 0
            || helped.permissions.help.keyworded()
            || cost.generic() != cost.mana_value
            || self.game.state.suspended_decision.is_some()
        {
            return false;
        }
        let supply = u64::from(pool.usable_total(cost))
            + sources
                .iter()
                .map(|source| u64::from(source.direct_tap(cost, Taps::Any).worth()))
                .sum::<u64>();
        supply < u64::from(cost.generic()) && self.fixed_waterbend_sources()
    }

    /// Inspect the underlying rules on both seats, including grants and mana
    /// abilities that are inactive now. Each permitted static leaves mana
    /// production, control and the set of eligible taps unchanged during payment.
    fn fixed_waterbend_sources(&self) -> bool {
        let game = self.game;
        // Payment never reaches the untap step.
        if game
            .state
            .effects
            .iter()
            .any(|effect| effect.modification != Modification::DoesntUntap)
            || game.functioning_command_objects(None).next().is_some()
        {
            return false;
        }
        let allowed_keywords = Keywords::of(&[Keyword::Flying, Keyword::Indestructible]);
        game.state.permanents.iter().flatten().all(|permanent| {
            let object = &game.state[permanent.object];
            object.triggered_mana_abilities.is_empty()
                && !object
                    .activated_abilities
                    .iter()
                    .any(ActivatedAbilityDefinition::is_mana_ability)
                && object.statics.iter().all(|ability| match ability {
                    // The cost is already priced and no blockers are declared during payment.
                    StaticAbility::BlockRestriction(_) | StaticAbility::SpellsCostLess(_) => true,
                    StaticAbility::KeywordGrant(grant) => {
                        grant.keywords.without(allowed_keywords) == Keywords::default()
                    }
                    _ => false,
                })
        })
    }

    /// A feasibility query can use any witness. Keep the first native witness
    /// for callers that execute it or compare payment lengths.
    pub(super) fn payable_after(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        candidate: PaymentCandidate,
    ) -> bool {
        let candidate = Some(candidate);
        let policy = SourcePolicy::All;
        if self.graveyard.is_none() {
            return self.plan(pool, obligations, policy, candidate).is_some();
        }
        #[cfg(debug_assertions)]
        let canonical = self
            .plan(pool.clone(), obligations.clone(), policy, candidate.clone())
            .is_some();
        let payable = self
            .search(
                pool,
                obligations,
                policy,
                candidate,
                OutputOrder::UnpaidPipsFirst,
            )
            .is_some();
        #[cfg(debug_assertions)]
        debug_assert_eq!(payable, canonical, "graveyard shortfall feasibility");
        payable
    }

    pub(super) fn plan(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
        candidate: Option<PaymentCandidate>,
    ) -> Option<Vec<PaymentStep>> {
        self.search(pool, obligations, policy, candidate, OutputOrder::Canonical)
    }

    fn search(
        &self,
        pool: Mana,
        mut obligations: Vec<Obligation>,
        policy: SourcePolicy,
        candidate: Option<PaymentCandidate>,
        output_order: OutputOrder,
    ) -> Option<Vec<PaymentStep>> {
        #[cfg(test)]
        {
            self.game.payment_cache.borrow_mut().coupled.searches += 1;
        }
        let mut fork = self.game.clone();
        fork.pending_choice = None;
        let native = self.game.native_mana_obligations(self.player);
        if obligations.starts_with(&native) {
            obligations.drain(..native.len());
        }
        if policy == SourcePolicy::FixedOnly
            && obligations
                .iter()
                .any(|obligation| matches!(obligation, Obligation::Helped(_)))
        {
            obligations = obligations
                .into_iter()
                .flat_map(|obligation| match obligation {
                    Obligation::Helped(helped) => {
                        Obligation::mana_and_life(&helped.cost, helped.life)
                    }
                    other => vec![other],
                })
                .collect();
        }
        if !matches!(
            fork.state.suspended_decision.as_ref().map(|s| &s.decision),
            Some(
                Decision::ManaChoice { .. }
                    | Decision::ManaUpfront { .. }
                    | Decision::OrderReplacement { .. }
                    | Decision::ManaSpend { .. }
            )
        ) {
            *fork.state.suspended_decision_mut() = None;
        }
        if pool != fork.pooled_mana(self.player) {
            let current = fork.state.mana_pool_mut(self.player);
            *current = ManaPool::default();
            current.add(&pool, None);
        }
        let automatic_prefix = policy == SourcePolicy::AutomaticPrefix;
        let mut search = CoupledSearch {
            payment: self,
            output_order,
            root: normalized_root(&self.game.state.permanents.0),
            policy: if automatic_prefix {
                SourcePolicy::All
            } else {
                policy
            },
            prefix_taps: None,
            failed: FastHashSet::default(),
        };
        if automatic_prefix {
            // A tap can change later outputs, so the frozen supply cannot
            // bound the shortfall. Try the fewest exact taps before the fee.
            let taps = fork.iter_battlefield_permanents(self.player).count();
            return (0..=taps).find_map(|budget| {
                search.prefix_taps = Some(budget);
                search.visit(fork.clone(), &obligations, None)
            });
        }
        match candidate {
            Some(step) => search.after(fork, &obligations, step),
            None => search.visit(fork, &obligations, None),
        }
    }
}

fn upfront_mutates(
    game: &Game,
    profile: BoardArithmeticProfile,
    help: Help,
    decision: &Decision,
) -> bool {
    let Decision::ManaUpfront {
        player,
        permanent,
        activation,
        ..
    } = decision
    else {
        return false;
    };
    let Some(source) = game.state.permanents[*permanent].as_ref() else {
        return true;
    };
    let facts = ActivationFacts {
        counters: activation.add_counters.is_some() || activation.remove_counters.is_some(),
        life: activation.life_cost > 0 || !activation.suffix.is_empty(),
        sacrifices: activation.sacrifice_source,
        rule_source: activation.sacrifice_source
            && game.supplies_payment_rules(source.object, &game.layer_view(*permanent)),
        ..Default::default()
    };
    profile.activation_mutates(facts, help)
        || game
            .mana_suffix_life_delta(*player, source.object, &activation.suffix)
            .is_none()
}

/// Every failed state in one search shares the same immutable battlefield root.
#[derive(Debug, PartialEq, Eq)]
struct PermanentChanges {
    len: usize,
    removed: Vec<usize>,
    changed: Vec<(usize, Permanent)>,
}

fn sort_ability_uses(p: &mut Permanent) {
    p.activated_this_turn.sort_unstable();
    p.spent_abilities.sort_unstable();
}

fn ordered_ability_uses(p: &Permanent) -> bool {
    p.activated_this_turn.is_sorted() && p.spent_abilities.is_sorted()
}

fn normalized_root(slots: &[Option<Permanent>]) -> Cow<'_, [Option<Permanent>]> {
    if slots.iter().flatten().all(ordered_ability_uses) {
        return Cow::Borrowed(slots);
    }
    let mut sorted = slots.to_vec();
    sorted.iter_mut().flatten().for_each(sort_ability_uses);
    Cow::Owned(sorted)
}

impl PermanentChanges {
    fn between(root: &[Option<Permanent>], current: &[Option<Permanent>]) -> Self {
        let mut changes = Self {
            len: current.len(),
            removed: Vec::new(),
            changed: Vec::new(),
        };
        for (slot, permanent) in current.iter().enumerate() {
            let original = root.get(slot).and_then(Option::as_ref);
            if permanent.as_ref() == original {
                continue;
            }
            if let Some(p) = permanent {
                let mut value = p.clone();
                if !ordered_ability_uses(p) {
                    sort_ability_uses(&mut value);
                    if Some(&value) == original {
                        continue;
                    }
                }
                changes.changed.push((slot, value));
            } else {
                changes.removed.push(slot);
            }
        }
        #[cfg(debug_assertions)]
        {
            let mut restored = root.to_vec();
            restored.resize_with(current.len(), || None);
            for &slot in &changes.removed {
                restored[slot] = None;
            }
            for (slot, p) in &changes.changed {
                restored[*slot] = Some(p.clone());
            }
            let mut full = current.to_vec();
            for p in full.iter_mut().flatten() {
                p.activated_this_turn.sort_unstable();
                p.spent_abilities.sort_unstable();
            }
            debug_assert_eq!(restored, full);
        }
        changes
    }
}

/// Between native transitions, rules can read these payment resources. Keep
/// the continuation for equality, but hash the structural board and pool so
/// fork ids and event order never enter the memo hash.
#[derive(PartialEq, Eq)]
struct CoupledMemoKey {
    permanents: PermanentChanges,
    life: [i32; 2],
    history: [crate::flow::turn::PlayerTurnHistory; 2],
    arrivals: Vec<(ObjectId, bool)>,
    damage: crate::flow::turn::DamageHistory,
    effects: crate::state::effect::EffectRecords,
    zones: [[Vec<ObjectId>; 2]; 2],
    pool: Mana,
    obligations: Vec<Obligation>,
    continuation: Option<Box<SuspendedResolution>>,
    prefix_taps: Option<usize>,
}

impl CoupledMemoKey {
    fn new(
        root: &[Option<Permanent>],
        game: &Game,
        player: PlayerId,
        obligations: &[Obligation],
        prefix_taps: Option<usize>,
    ) -> Self {
        let state = &game.state;
        let zones = [ZoneType::Graveyard, ZoneType::Exile].map(|zone| {
            [PlayerId(0), PlayerId(1)].map(|seat| {
                let mut objects: Vec<_> = state
                    .zones
                    .zone_objects(zone, seat)
                    .iter()
                    .copied()
                    .collect();
                objects.sort_unstable();
                objects
            })
        });
        let mut arrivals = state.turn.graveyard_arrivals.clone();
        arrivals.sort_unstable();
        Self {
            permanents: PermanentChanges::between(root, &state.permanents.0),
            life: [state.players[0].life, state.players[1].life],
            history: state.turn.history,
            arrivals,
            damage: state.turn.damage_pairs.clone(),
            effects: state.effects.clone(),
            zones,
            pool: game.pooled_mana(player),
            obligations: obligations.to_vec(),
            continuation: state.suspended_decision.clone().map(Box::new),
            prefix_taps,
        }
    }
}

impl std::hash::Hash for CoupledMemoKey {
    fn hash<H: std::hash::Hasher>(&self, hash: &mut H) {
        self.permanents.len.hash(hash);
        self.permanents.removed.hash(hash);
        for (slot, p) in &self.permanents.changed {
            slot.hash(hash);
            p.object.hash(hash);
            p.tapped.hash(hash);
            for counter in p.counters.iter() {
                counter.hash(hash);
            }
            p.spent_abilities.hash(hash);
            p.activated_this_turn.hash(hash);
        }
        self.life.hash(hash);
        self.history.hash(hash);
        self.arrivals.hash(hash);
        self.damage.hash(hash);
        self.zones.hash(hash);
        self.pool.hash(hash);
        self.obligations.hash(hash);
        self.prefix_taps.hash(hash);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputOrder {
    Canonical,
    UnpaidPipsFirst,
}

/// A graveyard-shortfall witness can sacrifice a chain of mana sources.
/// Retain each parent so its first output can consume the activation fork.
#[derive(Clone, Copy)]
struct ManaProducer<'a> {
    before: &'a Game,
    permanent: PermanentId,
    ability: usize,
}

impl ManaProducer<'_> {
    fn begin(self, player: PlayerId) -> Game {
        let mut game = self.before.clone();
        game.begin_mana_activation(player, self.permanent, self.ability);
        game
    }

    /// Re-enter the output choice reached directly by paying a zero mana fee.
    fn output_choice(self, player: PlayerId) -> Option<Game> {
        let mut game = self.begin(player);
        let caller = game.state.suspended_decision_mut().take()?;
        complete_upfront(&mut game, caller)?;
        Some(game)
    }
}

struct CoupledSearch<'a, 'game> {
    output_order: OutputOrder,
    payment: &'a CoupledPayment<'game>,
    root: Cow<'game, [Option<Permanent>]>,
    policy: SourcePolicy,
    /// Remaining exact taps before the initial fee. Its callers may use
    /// any legal production once that fee is spent.
    prefix_taps: Option<usize>,
    failed: FastHashSet<CoupledMemoKey>,
}

impl CoupledSearch<'_, '_> {
    /// Whether the cost's graveyard exiles, paid after its mana, can be.
    fn graveyard_holds(&self, game: &Game) -> bool {
        self.payment
            .graveyard
            .as_ref()
            .is_none_or(|need| game.graveyard_holds(self.payment.player, need))
    }

    fn after(
        &mut self,
        mut game: Game,
        obligations: &[Obligation],
        candidate: PaymentCandidate,
    ) -> Option<Vec<PaymentStep>> {
        if game.is_game_over() {
            return None;
        }
        let player = self.payment.player;
        let mut obligations = Cow::Borrowed(obligations);
        match candidate {
            PaymentCandidate::Produce(permanent, ManaActivationKind::Activated(ability)) => {
                game.begin_mana_activation(player, permanent, ability);
            }
            PaymentCandidate::Produce(permanent, ManaActivationKind::FixedTap) => {
                game.produce_fixed_tap(player, permanent);
            }
            PaymentCandidate::CountedTap(permanent) => {
                if matches!(
                    game.state.suspended_decision.as_ref().map(|s| &s.decision),
                    Some(Decision::ManaUpfront {
                        tap_remaining: 1..,
                        ..
                    })
                ) {
                    game.apply_mana_cost_tap(permanent);
                } else {
                    let Some(Obligation::Tap {
                        candidates,
                        remaining,
                    }) = obligations.to_mut().first_mut()
                    else {
                        return None;
                    };
                    if !candidates.contains(&permanent) {
                        return None;
                    }
                    *remaining = remaining.checked_sub(1)?;
                    game.tap_permanent(permanent, false);
                }
            }
            PaymentCandidate::HelpTap(permanent, payment) => {
                let Some(Obligation::Helped(helped)) = obligations.to_mut().first_mut() else {
                    return None;
                };
                game.tap_permanent(permanent, false);
                helped.permissions = helped.permissions.after_tap(payment);
                helped.pay_pip(payment.color);
            }
            PaymentCandidate::DelveExile(object) => {
                let Some(Obligation::Helped(helped)) = obligations.to_mut().first_mut() else {
                    return None;
                };
                if helped.cost.generic() == 0 {
                    return None;
                }
                game.move_object(object, ZoneType::Exile);
                helped.permissions = helped.permissions.after_cost_paid();
                helped.pay_pip(Color::Generic);
            }
            PaymentCandidate::Mode(mode) => {
                let caller = game.state.suspended_decision_mut().take()?;
                match caller.decision {
                    Decision::ManaChoice { .. } => {
                        game.apply_mana_choice(caller, mode);
                    }
                    Decision::OrderReplacement { .. } => {
                        game.apply_replacement_order(caller, mode).ok()?;
                    }
                    _ => return None,
                }
            }
            PaymentCandidate::Spend(choice) => {
                let caller = game.state.suspended_decision_mut().take()?;
                let Decision::ManaSpend {
                    cost, completion, ..
                } = caller.decision
                else {
                    return None;
                };
                game.spend_mana_unit(player, &choice.unit, &cost);
                return self.spend(game, choice.remaining, &mut |search, mut game| {
                    if let SpendCompletion::Upfront(activation) = completion.as_ref() {
                        complete_upfront(
                            &mut game,
                            SuspendedResolution {
                                frame: caller.frame.clone(),
                                decision: (**activation).clone(),
                            },
                        )?;
                    }
                    search.visit(game, &obligations, None)
                });
            }
        }
        self.visit(game, &obligations, None)
    }

    fn visit(
        &mut self,
        mut game: Game,
        obligations: &[Obligation],
        producer: Option<&ManaProducer<'_>>,
    ) -> Option<Vec<PaymentStep>> {
        if game.is_game_over() {
            return None;
        }
        if matches!(
            game.state.suspended_decision.as_ref().map(|s| &s.decision),
            Some(Decision::Payment(_))
        ) {
            *game.state.suspended_decision_mut() = None;
        }
        let key = CoupledMemoKey::new(
            &self.root,
            &game,
            self.payment.player,
            obligations,
            self.prefix_taps,
        );
        if self.failed.contains(&key) {
            #[cfg(test)]
            {
                self.payment
                    .game
                    .payment_cache
                    .borrow_mut()
                    .coupled
                    .memo_hits += 1;
            }
            return None;
        }
        #[cfg(test)]
        {
            self.payment.game.payment_cache.borrow_mut().coupled.states += 1;
        }
        let result = self.expand(game, obligations, producer);
        if result.is_none() {
            self.failed.insert(key);
        }
        result
    }

    fn reserved_model<'a>(
        &self,
        game: &'a Game,
        obligations: &[Obligation],
    ) -> (PaymentModel<'a>, BoardArithmeticProfile) {
        let mut model = game.pure_payment_model(self.payment.player);
        model.cache = None;
        for &reservation in &self.payment.reservations {
            model.reserve_source(reservation);
        }
        game.reserve_mana_callers(&mut model);
        game.mark_help_taps(&mut model, self.payment.help);
        let profile = game.with_layer_board(|board| board.arithmetic);
        if matches!(obligations.first(), Some(Obligation::Helped(helped))
            if !helped.permissions.stage.mana_abilities_open())
        {
            model.close_mana_abilities(profile);
        }
        (model, profile)
    }

    fn expand(
        &mut self,
        mut game: Game,
        obligations: &[Obligation],
        producer: Option<&ManaProducer<'_>>,
    ) -> Option<Vec<PaymentStep>> {
        let player = self.payment.player;
        let pool = game.pooled_mana(player);
        let mut fee_purpose: &[SpendingContext] = &[];
        if let Some(suspended) = &game.state.suspended_decision {
            if self.prefix_taps.is_some()
                && !matches!(
                    suspended.decision,
                    Decision::ManaUpfront {
                        tap_remaining: 0,
                        ..
                    }
                )
            {
                return None;
            }
            match &suspended.decision {
                Decision::ManaChoice { choices, .. } => {
                    if self.policy == SourcePolicy::FixedOnly {
                        return None;
                    }
                    // A sacrifice may already have supplied the missing graveyard
                    // card. Try meeting the unpaid colored pips before searching
                    // another sacrifice. The other modes remain available on failure.
                    let preferred = if self.output_order == OutputOrder::UnpaidPipsFirst {
                        preferred_mana_output(choices, &pool, obligations)
                    } else {
                        None
                    };
                    let count = choices.len();
                    return self.mana_output(game, obligations, count, preferred, producer);
                }
                Decision::OrderReplacement {
                    candidates,
                    player: chooser,
                } => {
                    let mut modes = (0..candidates.len()).map(|mode| {
                        self.after(game.clone(), obligations, PaymentCandidate::Mode(mode))
                    });
                    return if *chooser == player {
                        modes.flatten().next()
                    } else {
                        // An opponent remains free to choose any legal order.
                        let first = modes.next()??;
                        modes.all(|path| path.is_some()).then_some(first)
                    };
                }
                Decision::ManaUpfront {
                    permanent,
                    activation,
                    tap_remaining,
                    ..
                } => {
                    if *tap_remaining > 0 {
                        let tap = activation.tap_cost.as_ref().expect("counted tap cost");
                        let asker = Asker::if_present(game.permanent_object(*permanent));
                        let (model, _) = self.reserved_model(&game, obligations);
                        return game
                            .tap_candidates(player, &tap.predicate, asker)
                            .into_iter()
                            .find_map(|candidate| {
                                let source = model.sources.iter().find(|source| {
                                    source.permanent == candidate && source.untapped
                                })?;
                                self.after(
                                    game.clone(),
                                    obligations,
                                    PaymentCandidate::CountedTap(candidate),
                                )
                                .map(|path| prepend(PaymentStep::Tap(source.object), path))
                            });
                    }
                    // A zero mana fee has no alternative funding path.
                    if activation.mana_cost.mana_value == 0 {
                        return self.fund_upfront(game, obligations, producer);
                    }
                    if pool.can_pay(&activation.mana_cost) {
                        if let Some(path) = self.fund_upfront(game.clone(), obligations, None) {
                            return Some(path);
                        }
                    }
                    if self.prefix_taps == Some(0) {
                        return None;
                    }
                    fee_purpose = std::slice::from_ref(&activation.mana_cost.purpose);
                }
                _ => return None,
            }
        }
        let funding = !fee_purpose.is_empty();
        if !funding && obligations.is_empty() {
            return self.graveyard_holds(&game).then(Vec::new);
        }
        let (model, profile) = self.reserved_model(&game, obligations);
        let loses_rules = model
            .sources
            .iter()
            .flat_map(|s| &s.abilities)
            .any(|a| a.facts.sacrifices && a.facts.rule_source);
        let roles: Vec<_> = model
            .sources
            .iter()
            .map(|source| {
                let abilities: Vec<_> = source
                    .abilities
                    .iter()
                    .map(|a| {
                        coupling(
                            profile,
                            self.payment.help,
                            loses_rules,
                            self.payment.graveyard.is_some(),
                            a,
                        )
                    })
                    .collect();
                let fixed = if profile.stateful_tap() {
                    PaymentCoupling::Mutator
                } else if profile.sensitive_tap()
                    || loses_rules
                    || abilities.contains(&PaymentCoupling::Mutator)
                {
                    PaymentCoupling::Sensitive
                } else {
                    PaymentCoupling::Invariant
                };
                (fixed, abilities)
            })
            .collect();
        if !funding && !profile.reads.mana {
            if let Some(path) =
                self.pure_finish(&game, &model, profile, &roles, pool.clone(), obligations)
            {
                return Some(path);
            }
        }

        // An invariant source only needs a native transition while funding a
        // native activation. Else the pure finish accounts for its supply.
        let mut purposes = None;
        let tap_sets =
            model.tap_candidate_sets(obligations.iter().filter_map(Obligation::tap_candidates));
        let mut invariant_tried = Vec::new();
        let prefix_taps = self.prefix_taps;
        let all_sources = self.policy == SourcePolicy::All && prefix_taps.is_none();
        let production_allowed = funding
            || match obligations.first() {
                Some(Obligation::Pay { cost, .. }) => cost.mana_value > 0,
                Some(Obligation::Helped(helped)) => helped.cost.mana_value > 0,
                _ => false,
            };
        for (index, (source, (fixed, roles))) in model
            .sources
            .iter()
            .zip(&roles)
            .enumerate()
            .filter(|_| production_allowed)
        {
            let invariant = *fixed == PaymentCoupling::Invariant
                && roles.iter().all(|role| *role == PaymentCoupling::Invariant);
            if invariant && funding {
                if invariant_tried.iter().any(|&previous| {
                    PurposeProjection::sources_equivalent(
                        || {
                            Some(purposes.get_or_insert_with(|| {
                                PurposeProjection::for_model(&model, obligations, fee_purpose)
                            }))
                        },
                        &model.sources[previous],
                        source,
                        &tap_sets,
                    )
                }) {
                    continue;
                }
                invariant_tried.push(index);
            }
            let steps = source
                .fixed
                .iter()
                .map(|_| (*fixed, ManaActivationKind::FixedTap))
                .chain(
                    source
                        .abilities
                        .iter()
                        .zip(roles)
                        .filter_map(|(ability, &role)| all_sources.then_some((role, ability.kind))),
                );
            for (role, kind) in steps {
                if role == PaymentCoupling::Invariant && !funding {
                    continue;
                }
                self.prefix_taps = prefix_taps.map(|budget| budget - 1);
                let path = match kind {
                    ManaActivationKind::Activated(ability) if self.payment.graveyard.is_some() => {
                        let producer = ManaProducer {
                            before: &game,
                            permanent: source.permanent,
                            ability,
                        };
                        self.visit(producer.begin(player), obligations, Some(&producer))
                    }
                    _ => self.after(
                        game.clone(),
                        obligations,
                        PaymentCandidate::Produce(source.permanent, kind),
                    ),
                };
                self.prefix_taps = prefix_taps;
                if let Some(path) = path {
                    return Some(prepend(kind.step(source.permanent), path));
                }
            }
        }
        if funding {
            return None;
        }

        let (first, tail) = obligations.split_first()?;
        match first {
            Obligation::Helped(helped) => {
                self.pay_helped(&game, &model, profile, helped, obligations)
            }
            Obligation::Pay {
                cost,
                taps: Taps::None,
            } => {
                if !pool.can_pay(cost) {
                    return None;
                }
                self.spend(game, cost.clone(), &mut |search, game| {
                    search.visit(game, tail, None)
                })
                .map(|path| prepend(PaymentStep::Spend, path))
            }
            Obligation::Pay { .. } => unreachable!("native search receives unsplit help"),
            Obligation::Tap {
                candidates,
                remaining,
            } => {
                if *remaining == 0 {
                    return self.visit(game, tail, None);
                }
                model
                    .tap_candidates(&model.resources(), candidates)
                    .find_map(|index| {
                        let source = &model.sources[index];
                        self.after(
                            game.clone(),
                            obligations,
                            PaymentCandidate::CountedTap(source.permanent),
                        )
                        .map(|path| prepend(PaymentStep::Tap(source.object), path))
                    })
            }
            Obligation::PayLife(amount) => {
                game.life_budget(player).pay(*amount)?;
                game.change_life(player, -(*amount as i32));
                self.visit(game, tail, None)
            }
            Obligation::Output { .. } => unreachable!("the native activation owns its output"),
        }
    }

    fn mana_output(
        &mut self,
        mut game: Game,
        obligations: &[Obligation],
        count: usize,
        preferred: Option<usize>,
        producer: Option<&ManaProducer<'_>>,
    ) -> Option<Vec<PaymentStep>> {
        let player = self.payment.player;
        let mut modes = preferred
            .into_iter()
            .chain((0..count).filter(|&mode| Some(mode) != preferred));
        let mut output = |game, mode| {
            self.after(game, obligations, PaymentCandidate::Mode(mode))
                .map(|path| prepend(PaymentStep::Output(mode), path))
        };
        if let Some(producer) = producer {
            let path = output(game, modes.next()?);
            if path.is_some() || count == 1 {
                return path;
            }
            game = producer.output_choice(player)?;
        }
        modes.find_map(|mode| output(game.clone(), mode))
    }

    /// Try paying from the current board without another mutating step. Delve
    /// stays on the fork when exiling a card could change the remaining sources.
    fn pure_finish(
        &self,
        game: &Game,
        model: &PaymentModel,
        profile: BoardArithmeticProfile,
        roles: &[(PaymentCoupling, Vec<PaymentCoupling>)],
        pool: Mana,
        obligations: &[Obligation],
    ) -> Option<Vec<PaymentStep>> {
        // The sources left to the pure model put no card into a graveyard.
        if !self.graveyard_holds(game) {
            return None;
        }
        let mut concrete = Vec::new();
        for obligation in obligations {
            if let Obligation::Helped(helped) = obligation {
                let mut permissions = helped.permissions;
                if profile.stateful_delve() {
                    permissions.help.delve = None;
                }
                concrete.extend(game.help_obligations(
                    self.payment.player,
                    &helped.cost,
                    permissions,
                    helped.life,
                ));
            } else {
                concrete.push(obligation.clone());
            }
        }
        let projected_plan = |pool, concrete| {
            let mut pure = model.clone();
            for (source, (fixed, roles)) in Arc::make_mut(&mut pure.sources).iter_mut().zip(roles) {
                if *fixed == PaymentCoupling::Mutator {
                    source.reserve_tap();
                }
                let mut roles = roles.iter();
                source
                    .abilities
                    .retain(|_| *roles.next().unwrap() != PaymentCoupling::Mutator);
            }
            pure.cached_plan(pool, concrete, self.policy, None)
        };
        // The direct solver reads only fixed outputs and taps. If projection
        // preserves those taps and removes every activation, it can read the
        // reserved sources in place, in the same order.
        let direct = PaymentModel::direct_shape(&concrete, true).filter(|_| {
            self.policy == SourcePolicy::All
                && roles.iter().all(|(fixed, abilities)| {
                    *fixed != PaymentCoupling::Mutator
                        && abilities
                            .iter()
                            .all(|role| *role == PaymentCoupling::Mutator)
                })
        });
        if let Some(payment) = direct {
            #[cfg(debug_assertions)]
            let expected = projected_plan(pool.clone(), concrete.clone());
            let path = model.direct_witness(pool, &payment);
            #[cfg(debug_assertions)]
            assert_eq!(path, expected);
            return path;
        }
        projected_plan(pool, concrete)
    }

    fn pay_helped(
        &mut self,
        game: &Game,
        model: &PaymentModel<'_>,
        profile: BoardArithmeticProfile,
        helped: &HelpedCost,
        obligations: &[Obligation],
    ) -> Option<Vec<PaymentStep>> {
        let player = self.payment.player;
        if profile.stateful_delve() && helped.cost.generic() > 0 {
            if let Some(spell) = helped.permissions.help.delve {
                if let Some(path) = self.delve_plan(game, spell, obligations) {
                    return Some(path);
                }
            }
        }
        let cost = if profile.stateful_delve() {
            helped.cost.clone()
        } else {
            game.cost_after_delve(player, &helped.cost, helped.permissions.help)
        };
        if game.pooled_mana(player).can_pay(&cost) {
            let mut after_spend: Vec<_> = Obligation::life(helped.life).into_iter().collect();
            after_spend.extend_from_slice(&obligations[1..]);
            if let Some(path) = self.spend(game.clone(), cost, &mut |search, game| {
                search.visit(game, &after_spend, None)
            }) {
                return Some(prepend(PaymentStep::Spend, path));
            }
        }
        for source in model
            .sources
            .iter()
            .filter(|source| source.untapped && source.waterbend)
        {
            for payment in game.tap_payments(&helped.cost, helped.permissions, source.permanent) {
                let step = if payment.toward == Toward::Waterbend {
                    PaymentStep::Waterbend(source.permanent)
                } else {
                    PaymentStep::Convoke(source.permanent)
                };
                if let Some(path) = self.after(
                    game.clone(),
                    obligations,
                    PaymentCandidate::HelpTap(source.permanent, payment),
                ) {
                    return Some(prepend(step, path));
                }
            }
        }
        None
    }

    /// Find the first payable exile in graveyard order. With only this cost
    /// left and no rules that distinguish the cards, one failure covers them all.
    fn delve_plan(
        &mut self,
        game: &Game,
        spell: ObjectId,
        obligations: &[Obligation],
    ) -> Option<Vec<PaymentStep>> {
        let cards = game.graveyard_payers(self.payment.player, spell);
        let (&first, rest) = cards.split_first()?;
        let payment = self.payment;
        let mut after_exile = |object| {
            self.after(
                game.clone(),
                obligations,
                PaymentCandidate::DelveExile(object),
            )
            .map(|path| prepend(PaymentStep::DelveExile(object), path))
        };
        let path = after_exile(first);
        if path.is_some() || rest.is_empty() {
            return path;
        }
        if obligations.len() == 1 && payment.interchangeable_delve_cards(game) {
            debug_assert!(rest.iter().all(|&object| after_exile(object).is_none()));
            return None;
        }
        rest.iter().copied().find_map(after_exile)
    }

    fn fund_upfront(
        &mut self,
        mut game: Game,
        obligations: &[Obligation],
        producer: Option<&ManaProducer<'_>>,
    ) -> Option<Vec<PaymentStep>> {
        let caller = game.state.suspended_decision_mut().take()?;
        let Decision::ManaUpfront { activation, .. } = &caller.decision else {
            return None;
        };
        let prefix_taps = self.prefix_taps.take();
        let path = self.spend(
            game,
            activation.mana_cost.clone(),
            &mut |search, mut game| {
                complete_upfront(&mut game, caller.clone())?;
                search.visit(game, obligations, producer)
            },
        );
        self.prefix_taps = prefix_taps;
        path.map(|path| prepend(PaymentStep::Spend, path))
    }

    fn spend<F>(&mut self, game: Game, cost: ManaCost, finish: &mut F) -> Option<Vec<PaymentStep>>
    where
        F: FnMut(&mut Self, Game) -> Option<Vec<PaymentStep>>,
    {
        self.spend_inner(game, cost, finish, &mut FastHashSet::default())
    }

    fn spend_inner<F>(
        &mut self,
        game: Game,
        cost: ManaCost,
        finish: &mut F,
        visited: &mut FastHashSet<(Mana, ManaCost)>,
    ) -> Option<Vec<PaymentStep>>
    where
        F: FnMut(&mut Self, Game) -> Option<Vec<PaymentStep>>,
    {
        if cost.mana_value == 0 {
            return finish(self, game);
        }
        let player = self.payment.player;
        let pool = game.pooled_mana(player);
        if !pool.can_pay(&cost) || !visited.insert((pool.clone(), cost.clone())) {
            return None;
        }
        pool.spending_choices(&cost).into_iter().find_map(|choice| {
            let mut fork = game.clone();
            fork.spend_mana_unit(player, &choice.unit, &cost);
            self.spend_inner(fork, choice.remaining, finish, visited)
        })
    }
}

/// Prefer an output that covers a required mana type the pool lacks.
fn preferred_mana_output(
    choices: &[Mana],
    pool: &Mana,
    obligations: &[Obligation],
) -> Option<usize> {
    let cost = match obligations.first()? {
        Obligation::Pay { cost, .. } => cost,
        Obligation::Helped(helped) => &helped.cost,
        _ => return None,
    };
    let available = pool.usable_colors(&cost.purpose);
    choices.iter().position(|output| {
        let colors = output.usable_colors(&cost.purpose);
        (0..colors.len()).any(|i| colors[i] > 0 && available[i] < cost.cost[i])
    })
}

fn complete_upfront(game: &mut Game, caller: SuspendedResolution) -> Option<()> {
    let Decision::ManaUpfront {
        player,
        permanent,
        activation,
        tap_remaining: 0,
        ..
    } = &caller.decision
    else {
        return None;
    };
    if game.state.permanents[*permanent].is_none()
        || !game.life_budget(*player).can_pay(activation.life_cost)
    {
        return None;
    }
    game.complete_mana_upfront(caller);
    Some(())
}

fn prepend(step: PaymentStep, mut path: Vec<PaymentStep>) -> Vec<PaymentStep> {
    path.insert(0, step);
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::player::PlayerConfig;

    #[test]
    fn failure_keys_preserve_slot_identity_and_ignore_ability_use_order() {
        let seat = PlayerConfig::new("payer", [("Forest".into(), 40)].into());
        let mut game = Game::new(vec![seat.clone(), seat], 349, false);
        game.keep_opening_hands();
        let id = game
            .scenario_force_battlefield(PlayerId(0), "Forest", true)
            .unwrap();
        let mut forest = game.state.permanents[id].clone().unwrap();
        forest.spent_abilities = Box::new([2, 1]);
        forest.activated_this_turn = vec![4, 3];

        let original = [Some(forest.clone()), None];
        let root = normalized_root(&original);
        let key = |slots: &[Option<Permanent>]| PermanentChanges::between(&root, slots);
        let unchanged = key(&original);
        assert!(unchanged.changed.is_empty());
        forest.spent_abilities.reverse();
        forest.activated_this_turn.reverse();
        assert_eq!(key(&[Some(forest.clone()), None]), unchanged);

        forest.tapped = !forest.tapped;
        let tapped = key(&[Some(forest.clone()), None]);
        assert_ne!(tapped, unchanged);
        let mut reordered = forest.clone();
        reordered.spent_abilities.reverse();
        reordered.activated_this_turn.reverse();
        assert_eq!(key(&[Some(reordered), None]), tapped);
        let moved = key(&[None, Some(forest.clone()), None]);
        assert_eq!(moved.removed, [0]);
        assert_eq!(moved.changed, [(1, forest.clone())]);
        assert_ne!(moved, key(&[None, Some(forest.clone())]));
        assert_ne!(moved, key(&[None, None, Some(forest)]));
    }
}
