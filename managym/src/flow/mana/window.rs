// window.rs
// Complete-cost feasibility for the mana-ability window (CR 601.2g-h).
//
// Sacrifices, forage and counter removals are paid after the window, from
// objects mana abilities could use up first (a Treasure leaves, Ramos removes
// its own counters). A `WindowWitness` is one way of keeping enough of those
// objects: the permanents that stay and the counters that stay on them. A
// cost is payable when some witness leaves its mana payable, and a mana
// action is offered when it is the next step of some payable witness, so
// every distinguishable first choice is offered and none strands the
// payment. `Game::payment_model` holds the first payable witness of the
// pending payment, read again from the board after each step.

use super::*;
use crate::flow::payment::{food, FORAGE_CARDS};

/// At most this many witnesses are compared for one payment. Each costs a
/// payment search; real boards have one or two.
const WITNESS_LIMIT: usize = 32;

/// One way of keeping what the components paid after the window need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct WindowWitness {
    /// Permanents that stay on the battlefield (a sacrifice or forage
    /// candidate).
    stays: Vec<PermanentId>,
    /// Counters (of any kinds) that stay on each permanent.
    counters: Vec<(PermanentId, u16)>,
}

impl WindowWitness {
    fn and(&self, other: &Self) -> Self {
        let mut both = self.clone();
        both.stays.extend(&other.stays);
        both.counters.extend(&other.counters);
        both
    }
}

impl PaymentModel<'_> {
    /// This model with `witness`'s permanents and counters kept.
    pub(super) fn holding(&self, witness: &WindowWitness) -> Self {
        let mut held = self.clone();
        for &permanent in &witness.stays {
            held.reserve(SourceReservation::owed(permanent, false, true));
        }
        for &(permanent, counters) in &witness.counters {
            held.reserve(SourceReservation::keeping_counters(permanent, counters));
        }
        held
    }

    /// Whether one of `permanent`'s own mana abilities removes counters
    /// from it (Ramos, Dragon Engine).
    fn spends_counters(&self, permanent: PermanentId) -> bool {
        self.sources.iter().any(|source| {
            source.permanent == permanent
                && source
                    .abilities
                    .iter()
                    .any(|ability| ability.counter_cost.is_some())
        })
    }
}

impl Game {
    /// Every way of keeping what `owed`'s components chosen after the window
    /// need, before asking whether the mana is still payable. Empty when the
    /// board cannot pay them at all.
    pub(super) fn window_witnesses<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        owed: &[CostComponent],
        model: &PaymentModel,
    ) -> Vec<WindowWitness> {
        let mut witnesses = vec![WindowWitness::default()];
        for component in owed.iter().filter(|c| c.chosen_after_window()) {
            let options = match component {
                CostComponent::Sacrifice(cost, _) => {
                    self.stay_options(self.payment_candidates(player, operation, cost), model)
                }
                CostComponent::Forage { exiling, .. } if exiling.is_empty() => {
                    if self.graveyard_payers(player).len() >= FORAGE_CARDS {
                        vec![WindowWitness::default()]
                    } else {
                        self.stay_options(
                            self.sacrifice_candidates(player, &food(), Asker::Rules),
                            model,
                        )
                    }
                }
                CostComponent::RemoveCounters {
                    remaining,
                    removing,
                    ..
                } => self.counter_options(player, *remaining, removing, model),
                _ => continue,
            };
            witnesses = witnesses
                .iter()
                .flat_map(|witness| options.iter().map(|option| witness.and(option)))
                .take(WITNESS_LIMIT)
                .collect();
        }
        witnesses
    }

    /// One candidate must stay for a sacrifice: no hold when one of them
    /// cannot leave by its own mana ability, otherwise each in turn.
    fn stay_options(
        &self,
        candidates: Vec<PermanentId>,
        model: &PaymentModel,
    ) -> Vec<WindowWitness> {
        if candidates.iter().any(|id| !model.may_leave(*id)) {
            return vec![WindowWitness::default()];
        }
        candidates
            .into_iter()
            .map(|permanent| WindowWitness {
                stays: vec![permanent],
                ..WindowWitness::default()
            })
            .collect()
    }

    /// `remaining` counters must stay on `player`'s creatures. Counters on a
    /// creature no mana ability removes or sacrifices stay anyway; the rest
    /// are kept from the creatures a mana ability could spend, each split of
    /// the shortfall among them a witness (most counters first).
    fn counter_options(
        &self,
        player: PlayerId,
        remaining: u8,
        removing: &[(ObjectId, CounterKind)],
        model: &PaymentModel,
    ) -> Vec<WindowWitness> {
        let mut kept = 0u32;
        let mut fragile = Vec::new();
        for object in self.counter_removal_candidates(player, removing) {
            let count = self.unchosen_counter_count(object, removing);
            let permanent = self.state.permanent_of(object).expect("on the battlefield");
            if model.may_leave(permanent) || model.spends_counters(permanent) {
                fragile.push((permanent, count));
            } else {
                kept += count;
            }
        }
        let Some(short) = u32::from(remaining).checked_sub(kept) else {
            return vec![WindowWitness::default()];
        };
        if fragile.iter().map(|(_, count)| count).sum::<u32>() < short {
            return Vec::new();
        }
        fragile.sort_by(|a, b| b.1.cmp(&a.1));
        let mut splits = Vec::new();
        split_counters(&fragile, short, &mut Vec::new(), &mut splits);
        splits
            .into_iter()
            .map(|counters| WindowWitness {
                counters,
                ..WindowWitness::default()
            })
            .collect()
    }

    /// The first witness of the pending payment of `player` whose mana
    /// `model` (built without one) can still pay, or the first witness
    /// when none can. `None` outside an open window.
    pub(super) fn pending_window_witness(
        &self,
        player: PlayerId,
        model: &PaymentModel,
    ) -> Option<WindowWitness> {
        let mut witnesses = self.payable_window_witnesses(player, model)?;
        (!witnesses.is_empty()).then(|| witnesses.swap_remove(0))
    }

    /// The pending payment's witnesses whose mana `model` (built without
    /// one) can still pay, in order; `None` when no window of `player`'s
    /// with components chosen after it is open.
    pub(super) fn payable_window_witnesses(
        &self,
        player: PlayerId,
        model: &PaymentModel,
    ) -> Option<Vec<WindowWitness>> {
        let Some(PendingChoice::Pay {
            player: payer,
            payment,
        }) = &self.pending_choice
        else {
            return None;
        };
        if *payer != player
            || payment.locked
            || !payment.owed.iter().any(CostComponent::chosen_after_window)
        {
            return None;
        }
        let witnesses = self.window_witnesses(player, &payment.operation, &payment.owed, model);
        let pool = self.pooled_mana(player);
        let payable: Vec<_> = witnesses
            .iter()
            .filter(|witness| {
                let held = model.holding(witness);
                let obligations = self.payment_obligations_for(player, &held);
                held.payable(pool.clone(), obligations, SourcePolicy::All)
            })
            .cloned()
            .collect();
        Some(if payable.is_empty() {
            witnesses.into_iter().take(1).collect()
        } else {
            payable
        })
    }

    /// Whether `cost` and `life` can be paid in mana while what `owed`'s
    /// components chosen after the window need stays (`window_witnesses`).
    pub(crate) fn can_pay_mana_and_life_keeping<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        owed: &[CostComponent],
        cost: &ManaCost,
        life: u32,
    ) -> bool {
        let model = self.payment_model(player, None);
        let pool = self.pooled_mana(player);
        self.window_witnesses(player, operation, owed, &model)
            .iter()
            .any(|witness| {
                model.holding(witness).payable(
                    pool.clone(),
                    Obligation::mana_and_life(cost, life),
                    SourcePolicy::All,
                )
            })
    }

    /// Whether `test` holds of `player`'s payment model under some payable
    /// witness of the open window, or of the model itself outside one.
    pub(super) fn some_window_model(
        &self,
        player: PlayerId,
        test: impl Fn(&PaymentModel) -> bool,
    ) -> bool {
        let model = self.unheld_payment_model(player);
        match self.payable_window_witnesses(player, &model) {
            None => test(&model),
            Some(witnesses) => witnesses
                .iter()
                .any(|witness| test(&model.holding(witness))),
        }
    }

    /// The mana actions of the open window: those of each payable witness,
    /// in the first witness's order, each once.
    pub(super) fn window_mana_actions(
        &self,
        player: PlayerId,
        payment: &Payment,
        actions: impl Fn(&PaymentModel) -> Vec<Action>,
    ) -> Vec<Action> {
        let model = self.unheld_payment_model(player);
        let Some(witnesses) = self.payable_window_witnesses(player, &model) else {
            return actions(&model);
        };
        debug_assert!(!payment.locked);
        let mut offered: Vec<Action> = Vec::new();
        for witness in &witnesses {
            for action in actions(&model.holding(witness)) {
                if !offered.contains(&action) {
                    offered.push(action);
                }
            }
        }
        offered
    }
}

/// Every split of `short` counters among `creatures` (each at most its
/// count), largest holds on the first creatures first, up to the limit.
fn split_counters(
    creatures: &[(PermanentId, u32)],
    short: u32,
    prefix: &mut Vec<(PermanentId, u16)>,
    splits: &mut Vec<Vec<(PermanentId, u16)>>,
) {
    if splits.len() >= WITNESS_LIMIT {
        return;
    }
    let Some((&(permanent, count), rest)) = creatures.split_first() else {
        if short == 0 {
            splits.push(prefix.clone());
        }
        return;
    };
    let others: u32 = rest.iter().map(|(_, count)| count).sum();
    let least = short.saturating_sub(others);
    for held in (least..=count.min(short)).rev() {
        if held > 0 {
            prefix.push((permanent, u16::try_from(held).unwrap_or(u16::MAX)));
        }
        split_counters(rest, short - held, prefix, splits);
        if held > 0 {
            prefix.pop();
        }
    }
}
