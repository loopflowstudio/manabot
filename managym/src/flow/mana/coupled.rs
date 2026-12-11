//! Exact payment transitions when an activation changes what another step reads.

use super::*;
use crate::flow::interchangeable::Representatives;
use crate::flow::payment::{GraveyardExile, LifePayment, TapPayment};
use crate::state::card::Restriction;
use crate::state::effect::Modification;
use crate::state::payment::Toward;
use crate::state::predicate::GraveyardArrival;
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
    tapped_return: Option<TappedReturn>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct HelpedCost {
    pub(super) cost: ManaCost,
    pub(super) permissions: CostPermissionContext,
    pub(super) life: LifeCost,
}

impl HelpedCost {
    fn pay_pip(&mut self, color: Color) {
        self.cost = self.cost.less_pip(color);
        self.permissions.waterbend = self.permissions.waterbend.min(self.cost.generic());
    }

    fn pay_tap(&mut self, payment: TapPayment) {
        self.cost = payment.remaining(&self.cost);
        self.permissions.waterbend = self.permissions.waterbend.min(self.cost.generic());
    }
}

#[derive(Clone)]
pub(super) enum PaymentCandidate<Production = (PermanentId, ManaActivationKind)> {
    Produce(Production),
    /// A permanent selected for a tap or sacrifice cost.
    Chosen(PermanentId),
    HelpTap(PermanentId, TapPayment),
    DelveExile(ObjectId),
    PayLife(LifePayment),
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
    /// The synchronous prefix uses only simple taps. It is safe when
    /// those taps cannot alter the board that prices or produces mana.
    pub(super) fn exact_tap_model(&self) -> Option<Self> {
        let coupled = self.coupled.as_ref()?;
        if coupled.ordered_taps || coupled.graveyard.is_some() || coupled.tapped_return.is_some() {
            return None;
        }
        Some(Self {
            coupled: None,
            cache: None,
            ..self.clone()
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
                PaymentCandidate::Produce((permanent, ManaActivationKind::FixedTap)),
            );
        }
        pool.add(output);
        self.payable(PaymentQuery::new(&pool, &obligations).reserving_tap(permanent))
    }
}

fn coupling(
    profile: BoardArithmeticProfile,
    help: Help,
    loses_rules: bool,
    reads_graveyard: bool,
    ability: &ManaActivation,
) -> PaymentCoupling {
    if profile.reads().mana
        || reads_graveyard && ability.facts.sacrifices
        || profile.stateful_tap()
            && (ability.tap_source
                || ability
                    .chosen
                    .as_ref()
                    .is_some_and(|c| c.how == How::Tapped && c.remaining > 0))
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

fn any_activation_mutates(
    sources: &[ManaSource],
    profile: BoardArithmeticProfile,
    help: Help,
) -> bool {
    sources
        .iter()
        .flat_map(|source| &source.abilities)
        .any(|ability| profile.activation_mutates(ability.facts, help))
}

impl<'a> CoupledPayment<'a> {
    /// Sacrificing a source may supply a missing graveyard card. The mana
    /// profile alone cannot tell a card from a token or a redirected death.
    /// Keep payment-local bindings distinct even if the board allows a swap.
    pub(super) fn graveyard_source_reps(
        &self,
        sources: &[ManaSource],
        include_simple_taps: bool,
    ) -> Option<Representatives> {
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
                        .any(|r| r.permanent() == source.permanent);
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
            || LifePayment::available(&helped.cost, model.life_colors)
            || helped.permissions.help.convoke
            || helped.life.amount != 0
            || self.ordered_taps
            || self.graveyard.is_some()
            || self.tapped_return.is_some()
            || self.game.state.suspended_decision.is_some()
            || self.game.is_game_over()
            || model.sources.iter().any(|s| !s.abilities.is_empty())
        {
            return None;
        }
        if let Some(path) =
            model.indexed_plan(pool, &[Obligation::mana(helped.cost.clone())], policy)
        {
            return path;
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

    pub(super) fn new(
        game: &'a Game,
        player: PlayerId,
        profile: BoardArithmeticProfile,
        help: Help,
        scan: &ScannedSources,
        graveyard: Option<GraveyardExile>,
        tapped_return: Option<TappedReturn>,
    ) -> Option<Box<Self>> {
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
        let activation_mutates = profile.activation_mutates(scan.activation_facts, help);
        debug_assert_eq!(
            activation_mutates,
            any_activation_mutates(&scan.sources, profile, help)
        );
        if !(ordered_taps
            || graveyard.is_some()
            || tapped_return.is_some()
            || help.delve.is_some() && profile.stateful_delve()
            || activation_mutates)
        {
            return None;
        }
        Some(Box::new(Self {
            game,
            player,
            ordered_taps,
            reservations: Vec::new(),
            help,
            graveyard,
            tapped_return,
        }))
    }

    fn needs_coupled_mana(&self, sources: &[ManaSource], profile: BoardArithmeticProfile) -> bool {
        self.ordered_taps
            || self.graveyard.is_some()
            || self.help.delve.is_some() && profile.stateful_delve()
            || any_activation_mutates(sources, profile, self.help)
    }

    fn leaves(&self, id: PermanentId) -> bool {
        self.reservations
            .iter()
            .any(|r| r.permanent() == id && r.leaves())
    }

    fn tapped_return_holds(&self, game: &Game, eligible: impl Fn(PermanentId) -> bool) -> bool {
        self.tapped_return.as_ref().is_none_or(|need| {
            game.cost_candidates(
                self.player,
                How::Returned,
                &need.cost.predicate,
                Asker::if_present(need.source),
            )
            .filter(|&id| !self.leaves(id) && eligible(id))
            .take(need.cost.count)
            .count()
                == need.cost.count
        })
    }

    /// An existing return that no payment transition can take away leaves
    /// only the ordinary, independent mana obligations.
    pub(super) fn has_independent_return(
        &self,
        sources: &[ManaSource],
        profile: BoardArithmeticProfile,
    ) -> bool {
        self.tapped_return.is_some()
            && self.game.state.suspended_decision.is_none()
            && !self.needs_coupled_mana(sources, profile)
            && self.tapped_return_holds(self.game, |id| {
                !sources
                    .iter()
                    .flat_map(ManaSource::departures)
                    .any(|leaving| leaving == id)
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
        if game.state.effects.iter().any(|effect| {
            !matches!(
                effect.modification,
                Modification::Restriction(Restriction::DoesntUntap)
                    | Modification::Restriction(Restriction::CantBecomeUntapped)
            )
        }) || game.functioning_command_objects(None).next().is_some()
        {
            return false;
        }
        game.state.permanents.iter().flatten().all(|permanent| {
            let object = &game.state[permanent.object];
            object.triggered_mana_abilities.is_empty()
                && !object
                    .activated_abilities
                    .iter()
                    .any(ActivatedAbilityDefinition::pays_inline)
                && object
                    .statics
                    .iter()
                    .all(BoardArithmeticProfile::static_allows_independent_taps)
        })
    }

    pub(super) fn payable(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
    ) -> bool {
        self.search(pool, obligations, policy, None, SearchMode::Feasibility)
            .is_some()
    }

    pub(super) fn payable_after(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        candidate: PaymentCandidate,
    ) -> bool {
        self.search(
            pool,
            obligations,
            SourcePolicy::All,
            Some(candidate),
            SearchMode::Feasibility,
        )
        .is_some()
    }

    pub(super) fn plan(
        &self,
        pool: Mana,
        obligations: Vec<Obligation>,
        policy: SourcePolicy,
        candidate: Option<PaymentCandidate>,
    ) -> Option<Vec<PaymentStep>> {
        self.search(pool, obligations, policy, candidate, SearchMode::Witness)
    }

    fn search(
        &self,
        pool: Mana,
        mut obligations: Vec<Obligation>,
        policy: SourcePolicy,
        candidate: Option<PaymentCandidate>,
        mode: SearchMode,
    ) -> Option<Vec<PaymentStep>> {
        #[cfg(test)]
        {
            self.game.payment_cache.borrow_mut().coupled.searches += 1;
        }
        let mut fork = fork_for_payment(self.game);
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
            mode,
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
                search.visit(fork_for_payment(&fork), &obligations, None)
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
        funded_tap_cost: activation.tap_cost.is_some() && activation.mana_cost.mana_value > 0,
        counters: activation.add_counters.is_some() || activation.remove_counters.is_some(),
        life: activation.life.amount > 0
            || activation.mana_cost.has_phyrexian()
            || !super::is_payment_inert_mana_suffix(&activation.suffix),
        sacrifices: activation.source_departure.is_some() || activation.sacrifice.is_some(),
        // A chosen sacrifice may take any candidate's rules with it.
        rule_source: activation.sacrifice.is_some()
            || activation.source_departure.is_some()
                && game.supplies_payment_rules(source.object, &game.layer_view(*permanent)),
        read_source: activation.source_departure.is_some()
            && game.with_layer_board(|board| game.mana_output_reads(board, *player, *permanent)),
        ..Default::default()
    };
    profile.activation_mutates(facts, help)
        || game
            .mana_suffix_life_delta(*player, source.object, &activation.suffix)
            .is_none()
}

/// Between native transitions, rules can read these payment resources. Keep
/// the continuation for equality, but hash the structural board and pool so
/// fork ids and event order never enter the memo hash.
#[derive(PartialEq, Eq)]
struct CoupledMemoKey {
    permanents: Vec<Option<crate::state::permanent::Permanent>>,
    /// Once-each-turn abilities already used this turn.
    ability_uses: crate::flow::turn::TurnAbilityCounts,
    life: [i32; 2],
    history: [crate::flow::turn::PlayerTurnHistory; 2],
    arrivals: Vec<(ObjectId, GraveyardArrival)>,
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
        let mut arrivals = state.turn.graveyard_arrivals.to_vec();
        arrivals.sort_unstable();
        let mut permanents = state.permanents.0.clone();
        for permanent in permanents.iter_mut().flatten() {
            permanent.spent_abilities.sort_unstable();
        }
        Self {
            permanents,
            ability_uses: state.turn.ability_uses_this_turn.clone(),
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
        self.permanents.len().hash(hash);
        for permanent in &self.permanents {
            if let Some(p) = permanent {
                p.object.hash(hash);
                p.tapped.hash(hash);
                for counter in p.counters.iter() {
                    counter.hash(hash);
                }
                p.spent_abilities.hash(hash);
            }
        }
        for (key, count) in self.ability_uses.iter() {
            (key, count).hash(hash);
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
enum SearchMode {
    Witness,
    Feasibility,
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
        let mut game = fork_for_payment(self.before);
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
    mode: SearchMode,
    payment: &'a CoupledPayment<'game>,
    policy: SourcePolicy,
    /// Remaining exact taps before the initial fee. Its callers may use
    /// any legal production once that fee is spent.
    prefix_taps: Option<usize>,
    failed: FastHashSet<CoupledMemoKey>,
}

impl SourceClassCache<'_, (), ()> {
    /// On a fork the next step can change a land's type or restore a suppressed
    /// static. Entry turn, summoning sickness and static timestamps still matter.
    fn first_transition(&mut self, game: &Game, index: usize) -> bool {
        let seen = self.get_matching(index, (), |other, source| {
            let a = game.live_permanent(other.permanent);
            let b = game.live_permanent(source.permanent);
            let turn = game.state.turn.turn_number;
            a.without_continuous_control == b.without_continuous_control
                && a.entered_this_turn(turn) == b.entered_this_turn(turn)
                && game.copiable_printed(source.object).statics.is_empty()
                && game.interchangeable_permanents(other.permanent, source.permanent)
        });
        if seen.is_some() {
            return false;
        }
        self.insert(index, (), ());
        true
    }
}

impl CoupledSearch<'_, '_> {
    fn tapped_return_reachable(
        &self,
        game: &Game,
        model: &PaymentModel<'_>,
        profile: BoardArithmeticProfile,
        obligations: &[Obligation],
    ) -> bool {
        // When a payment can alter characteristics or create permanents,
        // the current creature set is not a bound on the search.
        if profile.writes_non_pt
            || model
                .sources
                .iter()
                .flat_map(|source| &source.abilities)
                .any(|ability| ability.facts.unverified_suffix)
        {
            return true;
        }
        let returnable_after_tap = |id| {
            !self.payment.leaves(id)
                && game.permanent_is_battlefield_creature(id)
                && !game.live_permanent(id).tapped
        };
        let can_help = |source: &ManaSource| match obligations.first() {
            Some(Obligation::Helped(helped)) if source.waterbend => !game
                .tap_payments(&helped.cost, helped.permissions, source.permanent)
                .is_empty(),
            _ => false,
        };
        model.sources.iter().any(|source| {
            let taps_creature = source.untapped && returnable_after_tap(source.permanent);
            if taps_creature && (source.fixed.is_some() || can_help(source)) {
                return true;
            }
            source.abilities.iter().any(|ability| {
                let source_stays = ability.source_departure.is_none();
                taps_creature && ability.tap_source && source_stays
                    || tapped_by_cost(ability).is_some_and(|chosen| {
                        chosen.candidates.iter().any(|&id| {
                            (source_stays || id != source.permanent) && returnable_after_tap(id)
                        })
                    })
            })
        })
    }

    /// Whether the cost's graveyard exiles, paid after its mana, can be.
    fn graveyard_holds(&self, game: &Game) -> bool {
        self.payment
            .graveyard
            .as_ref()
            .is_none_or(|need| game.graveyard_holds(self.payment.player, need))
    }

    /// Whether remaining mana activations can still put enough cards into
    /// `player`'s graveyard to meet a pending graveyard-exile cost (CR 111.7).
    fn graveyard_reachable(&self, game: &Game, model: &PaymentModel<'_>) -> bool {
        let Some(need) = &self.payment.graveyard else {
            return true;
        };
        let player = self.payment.player;
        let shortfall = game.graveyard_shortfall_count(player, need);
        if shortfall == 0 {
            return true;
        }
        let mut potential = 0usize;
        for source in model.sources.iter() {
            let mut sacrifices_self = false;
            for ability in &source.abilities {
                if ability.facts.unverified_suffix
                    || ability
                        .chosen
                        .as_ref()
                        .is_some_and(|c| c.how == How::Sacrificed)
                {
                    return true;
                }
                sacrifices_self |= ability.facts.sacrifices;
            }
            if sacrifices_self {
                let object = &game.state[source.object];
                if object.is_card() && object.owner == player {
                    // A melded permanent separates into two cards in the graveyard.
                    potential += 2;
                }
            }
        }
        potential >= shortfall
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
            PaymentCandidate::Produce((permanent, ManaActivationKind::Activated(ability))) => {
                game.begin_mana_activation(player, permanent, ability);
            }
            PaymentCandidate::Produce((permanent, ManaActivationKind::FixedTap)) => {
                game.produce_fixed_tap(player, permanent);
            }
            PaymentCandidate::Chosen(permanent) => {
                game.apply_mana_cost_choice(permanent);
            }
            PaymentCandidate::HelpTap(permanent, payment) => {
                let Some(Obligation::Helped(helped)) = obligations.to_mut().first_mut() else {
                    return None;
                };
                game.tap_permanent(permanent, false);
                helped.permissions = helped.permissions.after_tap(payment);
                helped.pay_tap(payment);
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
            PaymentCandidate::PayLife(payment) => {
                if let Some(SuspendedResolution {
                    decision: Decision::ManaUpfront { activation, .. },
                    ..
                }) = game.state.suspended_decision_mut().as_mut()
                {
                    activation.substitute_life(payment);
                } else {
                    obligations = Cow::Owned(PaymentModel::substitute_life(&obligations, payment));
                }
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
        let key = CoupledMemoKey::new(&game, self.payment.player, obligations, self.prefix_taps);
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

    /// After mana abilities close (CR 601.2g-h), waterbend taps are the only
    /// supply left: each eligible permanent pays at most {1}, no more than
    /// the announced waterbend part. Short of the generic cost, no tap order
    /// can pay it, so the search need not try subsets of helpers.
    fn closed_waterbend_shortfall(
        &self,
        model: &PaymentModel<'_>,
        profile: BoardArithmeticProfile,
        pool: &Mana,
        obligations: &[Obligation],
    ) -> bool {
        let [Obligation::Helped(helped), ..] = obligations else {
            return false;
        };
        let cost = &helped.cost;
        // A tap can change a tapped-reading static's types, control or
        // abilities, so the helper count is not fixed.
        if profile.reads().tapped && profile.writes_non_pt {
            return false;
        }
        if helped.permissions.stage.mana_abilities_open()
            || helped.permissions.waterbend == 0
            || helped.permissions.help.keyworded()
            || helped.life.amount > 0
            || LifePayment::available(cost, model.life_colors)
            || model
                .sources
                .iter()
                .any(|source| source.fixed.is_some() || !source.abilities.is_empty())
        {
            return false;
        }
        let eligible = model
            .sources
            .iter()
            .filter(|source| source.waterbend)
            .count();
        let taps = eligible
            .min(usize::from(helped.permissions.waterbend))
            .min(usize::from(cost.generic())) as u8;
        !pool.can_pay(&cost.reduced_generic(taps))
    }

    fn reserved_model<'a>(
        &self,
        game: &'a Game,
        obligations: &[Obligation],
    ) -> (PaymentModel<'a>, BoardArithmeticProfile) {
        #[cfg(test)]
        {
            self.payment
                .game
                .payment_cache
                .borrow_mut()
                .coupled
                .source_models += 1;
        }
        #[cfg(feature = "benchmark")]
        crate::benchmark_payments::coupled_source_model();
        let mut model = game.pure_payment_model(self.payment.player);
        model.cache = None;
        for &reservation in &self.payment.reservations {
            model.reserve_source(reservation);
        }
        game.reserve_mana_callers(self.payment.player, &mut model);
        game.mark_help_taps(&mut model, self.payment.help);
        let profile = game.with_layer_board(|board| board.arithmetic);
        if self.payment.game.mana_abilities_closed(self.payment.player)
            || matches!(obligations.first(), Some(Obligation::Helped(helped))
                if !helped.permissions.stage.mana_abilities_open())
        {
            model.close_mana_abilities(
                game,
                profile,
                !self.payment.tapped_return_holds(game, |_| true),
            );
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
                        sacrifice_remaining: 0,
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
                    let preferred = (self.mode == SearchMode::Feasibility
                        && self.payment.graveyard.is_some())
                    .then(|| preferred_mana_output(choices, &pool, obligations))
                    .flatten();
                    let count = choices.len();
                    return self.mana_output(game, obligations, count, preferred, producer);
                }
                Decision::OrderReplacement {
                    candidates,
                    player: chooser,
                } => {
                    let mut modes = (0..candidates.len()).map(|mode| {
                        self.after(
                            fork_for_payment(&game),
                            obligations,
                            PaymentCandidate::Mode(mode),
                        )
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
                    sacrifice_remaining,
                    ..
                } => {
                    let choice = game
                        .upfront_object_costs(
                            player,
                            *permanent,
                            activation,
                            *tap_remaining,
                            *sacrifice_remaining,
                        )
                        .next();
                    if let Some(choice) = choice {
                        let (model, _) = self.reserved_model(&game, obligations);
                        return self.choose_object(&game, obligations, &model, &choice);
                    }
                    if self.policy.allows_life() && self.prefix_taps.is_none() {
                        for payment in game.life_budget(player).substitutions(
                            &activation.mana_cost,
                            game.life_payment_colors(player),
                            activation.life.amount,
                        ) {
                            if let Some(path) = self.after(
                                fork_for_payment(&game),
                                obligations,
                                PaymentCandidate::PayLife(payment),
                            ) {
                                return Some(prepend(PaymentStep::PayLife(payment), path));
                            }
                        }
                    }
                    if activation.mana_cost.mana_value == 0 || self.prefix_taps == Some(0) {
                        return self.fund_upfront(game, obligations, producer);
                    }
                    if pool.can_pay(&activation.mana_cost) {
                        if let Some(path) =
                            self.fund_upfront(fork_for_payment(&game), obligations, producer)
                        {
                            return Some(path);
                        }
                    }
                    fee_purpose = std::slice::from_ref(&activation.mana_cost.purpose);
                }
                _ => return None,
            }
        }
        let funding = !fee_purpose.is_empty();
        let awaiting_return = !self.payment.tapped_return_holds(&game, |_| true);
        if !funding && obligations.is_empty() {
            return (!awaiting_return && self.graveyard_holds(&game)).then(Vec::new);
        }
        let (model, profile) = self.reserved_model(&game, obligations);
        if !funding
            && (!self.graveyard_reachable(&game, &model)
                || awaiting_return
                    && !self.tapped_return_reachable(&game, &model, profile, obligations))
        {
            return None;
        }
        if !funding && self.closed_waterbend_shortfall(&model, profile, &pool, obligations) {
            return None;
        }
        let loses_rules = model
            .sources
            .iter()
            .flat_map(|s| &s.abilities)
            .any(|a| a.facts.sacrifices && a.facts.rule_source);
        let roles: Vec<_> = model
            .sources
            .iter()
            .map(|source| {
                let tracks_return = self.payment.tapped_return.is_some();
                let creature =
                    tracks_return && game.permanent_is_battlefield_creature(source.permanent);
                let abilities: Vec<_> = source
                    .abilities
                    .iter()
                    .map(|a| {
                        if tracks_return
                            && (a.facts.sacrifices
                                || creature && a.tap_source
                                || tapped_by_cost(a).is_some())
                        {
                            return PaymentCoupling::Mutator;
                        }
                        let role = coupling(
                            profile,
                            self.payment.help,
                            loses_rules,
                            self.payment.graveyard.is_some(),
                            a,
                        );
                        if awaiting_return && role == PaymentCoupling::Invariant {
                            PaymentCoupling::Sensitive
                        } else {
                            role
                        }
                    })
                    .collect();
                let fixed = if profile.stateful_tap() || creature {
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
        if !funding && !profile.reads().mana && !awaiting_return {
            if let Some(path) =
                self.pure_finish(&game, &model, profile, &roles, pool.clone(), obligations)
            {
                return Some(path);
            }
        }

        // Invariant steps — and sensitive steps when nothing left can mutate the
        // board — only need native transitions while funding a native activation.
        // Else the pure finish already accounted for their supply.
        let mut classes = SourceClassCache::new(&model, obligations, fee_purpose);
        let prefix_taps = self.prefix_taps;
        let all_sources = self.policy.allows_activations() && prefix_taps.is_none();
        let life_mutates = profile.activation_mutates(
            ActivationFacts {
                life: true,
                ..Default::default()
            },
            Help::default(),
        );
        let can_mutate = model
            .sources
            .iter()
            .zip(&roles)
            .any(|(source, (fixed, abilities))| {
                source.fixed.is_some() && *fixed == PaymentCoupling::Mutator
                    || all_sources
                        && abilities
                            .iter()
                            .any(|&role| role == PaymentCoupling::Mutator)
            })
            || obligations.iter().any(|obligation| match obligation {
                Obligation::Helped(helped) => {
                    profile.stateful_delve()
                        && helped.permissions.help.delve.is_some()
                        && helped.cost.generic() > 0
                        || (profile.stateful_tap() || awaiting_return)
                            && (helped.permissions.help.convoke
                                || helped.permissions.help.improvise
                                || helped.permissions.waterbend > 0)
                        || helped.life.amount > 0 && life_mutates
                }
                Obligation::PayLife(cost) => cost.amount > 0 && life_mutates,
                _ => false,
            });
        let production_allowed = funding
            || match obligations.first() {
                Some(Obligation::Pay { cost, .. }) => cost.mana_value > 0 || awaiting_return,
                Some(Obligation::Helped(helped)) => {
                    helped.cost.mana_value > 0
                        || awaiting_return && helped.permissions.stage.mana_abilities_open()
                }
                _ => false,
            };
        for (index, (source, (fixed, roles))) in model
            .sources
            .iter()
            .zip(&roles)
            .enumerate()
            .filter(|_| production_allowed)
        {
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
            let mut steps = steps
                .filter(|(role, _)| {
                    funding
                        || *role == PaymentCoupling::Mutator
                        || (*role == PaymentCoupling::Sensitive && can_mutate)
                })
                .peekable();
            if steps.peek().is_none() || !classes.first_transition(&game, index) {
                continue;
            }
            for (_, kind) in steps {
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
                        fork_for_payment(&game),
                        obligations,
                        PaymentCandidate::Produce((source.permanent, kind)),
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

        if self.policy.allows_life() {
            for payment in model
                .life
                .owed_substitutions(obligations, model.life_colors)
            {
                if let Some(path) = self.after(
                    fork_for_payment(&game),
                    obligations,
                    PaymentCandidate::PayLife(payment),
                ) {
                    return Some(prepend(PaymentStep::PayLife(payment), path));
                }
            }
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
            Obligation::Choose(_) => unreachable!("the native activation owns its cost choices"),
            Obligation::PayLife(amount) => {
                if !amount.permits(model.life_colors) {
                    return None;
                }
                game.life_budget(player).pay(amount.amount)?;
                game.change_life(player, -(amount.amount as i32));
                self.visit(game, tail, None)
            }
            Obligation::Exile(_) => self.visit(game, tail, None),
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
        modes.find_map(|mode| output(fork_for_payment(&game), mode))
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
            pure.cached_plan(pool, concrete, self.policy)
        };
        if self.mode != SearchMode::Witness && self.policy == SourcePolicy::All {
            if let Some(demand) = Demand::new(model.life, &concrete, self.policy, model.life_colors)
            {
                let payable = demand.without_taps(&pool).or_else(|| {
                    let projected =
                        model
                            .sources
                            .iter()
                            .zip(roles)
                            .map(|(source, (fixed, roles))| {
                                let abilities = source.abilities.iter().zip(roles).filter_map(
                                    |(ability, role)| {
                                        (*role != PaymentCoupling::Mutator).then_some(ability)
                                    },
                                );
                                (source, *fixed != PaymentCoupling::Mutator, abilities)
                            });
                    SupplyIndex::projected_payable(projected, &pool, &demand)
                });
                if let Some(payable) = payable {
                    #[cfg(debug_assertions)]
                    if model.sources.len() <= 8 {
                        assert_eq!(
                            payable,
                            projected_plan(pool.clone(), concrete.clone()).is_some(),
                            "indexed finish differs from projected payment"
                        );
                    }
                    return payable.then(Vec::new);
                }
            }
        }
        // The direct solver reads only fixed outputs and taps. If projection
        // preserves those taps and removes every activation, it can read the
        // reserved sources in place, in the same order.
        let direct = model.direct_shape(&concrete, self.policy).filter(|_| {
            self.policy == SourcePolicy::All
                && roles.iter().all(|(fixed, abilities)| {
                    *fixed != PaymentCoupling::Mutator
                        && abilities
                            .iter()
                            .all(|role| *role == PaymentCoupling::Mutator)
                })
        });
        if let Some(payment) = direct {
            // This branch projected away the activations. Asking for a
            // fixed-only match reads the same remaining taps in place.
            if payment.split.is_none() {
                if let Some(path) = model.indexed_plan(&pool, &concrete, SourcePolicy::FixedOnly) {
                    return path;
                }
            }
            return model.direct_witness(pool, &payment);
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
                let cards = game.graveyard_payers(player, spell);
                let mut tried = FastHashSet::default();
                for (object, key) in profile.reads().graveyard.payment_keys(game, &cards) {
                    if !tried.insert(key) {
                        continue;
                    }
                    if let Some(path) = self.after(
                        fork_for_payment(game),
                        obligations,
                        PaymentCandidate::DelveExile(object),
                    ) {
                        return Some(prepend(PaymentStep::DelveExile(object), path));
                    }
                }
            }
        }
        let cost = if profile.stateful_delve() {
            Cow::Borrowed(&helped.cost)
        } else {
            game.cost_after_delve(player, &helped.cost, helped.permissions.help)
        };
        if game.pooled_mana(player).can_pay(&cost) {
            let mut after_spend: Vec<_> = Obligation::life(helped.life).into_iter().collect();
            after_spend.extend_from_slice(&obligations[1..]);
            if let Some(path) = self.spend(
                fork_for_payment(game),
                cost.into_owned(),
                &mut |search, game| search.visit(game, &after_spend, None),
            ) {
                return Some(prepend(PaymentStep::Spend, path));
            }
        }
        let mut classes = SourceClassCache::new(model, obligations, &[]);
        for (index, source) in model
            .sources
            .iter()
            .enumerate()
            .filter(|(_, source)| source.untapped && source.waterbend)
        {
            let payments = game.tap_payments(&helped.cost, helped.permissions, source.permanent);
            if payments.is_empty() || !classes.first_transition(game, index) {
                continue;
            }
            for payment in payments {
                let step = if payment.toward == Toward::Waterbend {
                    PaymentStep::Waterbend(source.permanent)
                } else {
                    PaymentStep::Convoke(source.permanent)
                };
                if let Some(path) = self.after(
                    fork_for_payment(game),
                    obligations,
                    PaymentCandidate::HelpTap(source.permanent, payment),
                ) {
                    return Some(prepend(step, path));
                }
            }
        }
        None
    }

    fn choose_object(
        &mut self,
        game: &Game,
        obligations: &[Obligation],
        model: &PaymentModel<'_>,
        choice: &ChosenObjects,
    ) -> Option<Vec<PaymentStep>> {
        let mut classes = SourceClassCache::new(model, obligations, &[]);
        model
            .chosen_candidates(&model.resources(), choice)
            .filter(|&index| classes.first_transition(game, index))
            .find_map(|index| {
                let source = &model.sources[index];
                self.after(
                    fork_for_payment(game),
                    obligations,
                    PaymentCandidate::Chosen(source.permanent),
                )
                .map(|path| prepend(PaymentStep::Choose(source.object), path))
            })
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
        // A producer replay starts before spending. Keep the funded board
        // for alternate outputs of a mana-costed activation.
        let producer = producer.filter(|_| activation.mana_cost.mana_value == 0);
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
            let mut fork = fork_for_payment(&game);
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
        sacrifice_remaining: 0,
        ..
    } = &caller.decision
    else {
        return None;
    };
    if game.state.permanents[*permanent].is_none()
        || !activation.life.permits(game.life_payment_colors(*player))
        || !game.life_budget(*player).can_pay(activation.life.amount)
        || game
            .upfront_tap_payers(*player, *permanent, activation)
            .is_none()
    {
        return None;
    }
    game.complete_mana_upfront(caller);
    Some(())
}

fn fork_for_payment(game: &Game) -> Game {
    #[cfg(feature = "benchmark")]
    crate::benchmark_payments::coupled_fork();
    game.fork_unobserved()
}

fn prepend(step: PaymentStep, mut path: Vec<PaymentStep>) -> Vec<PaymentStep> {
    path.insert(0, step);
    path
}

#[cfg(test)]
mod memo_tests {
    use super::*;
    use crate::state::ability::AbilityKey;

    /// The once-each-turn ledger lives off the permanents, so the memo key
    /// must carry it for failed searches to stay exact.
    #[test]
    fn memo_key_separates_states_differing_only_in_a_spent_ability() {
        let unused = Game::new(
            ["a", "b"]
                .map(|name| {
                    crate::state::player::PlayerConfig::new(
                        name,
                        [("Forest".to_string(), 40)].into(),
                    )
                })
                .to_vec(),
            7,
            false,
        );
        let mut spent = unused.clone();
        let source = spent
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .iter()
            .copied()
            .next()
            .unwrap();
        let face = spent.state[source].definition_id;
        spent.spend_once_each_turn(AbilityKey::activated(source, face, 0));
        let key = |game: &Game| CoupledMemoKey::new(game, PlayerId(0), &[], None);
        assert!(key(&unused) != key(&spent));
        assert!(key(&unused) == key(&unused.clone()));
    }
}
