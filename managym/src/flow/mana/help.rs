// help.rs
// Whether a cost is payable when part of it is paid another way: convoke,
// improvise, delve and waterbend beside the mana of `PaymentModel`, and what
// one direct tap of an artifact or creature may pay. This is the one owner
// of direct-tap eligibility for casts, activations and payments made during
// resolution: offers, labels and execution all read `help_taps`.
//
// The pure solver splits a helped cost's generic mana into tiers (`help_obligations`):
// convoke and improvise taps may pay any of it, any artifact's or creature's
// tap the announced waterbend part, and mana all of it. A convoking
// creature may also tap to pay an owed pip of one of its colors.

use super::*;
use crate::flow::payment::{CostPip, CostStage, TapPayment};
use crate::state::payment::Toward;

impl Help {
    /// Each arriving card that delve can exile pays one generic pip.
    pub(in crate::flow) fn cost_after_arrivals(
        self,
        cost: &ManaCost,
        arrivals: usize,
    ) -> Cow<'_, ManaCost> {
        if arrivals == 0 || self.delve.is_none() || cost.generic() == 0 {
            return Cow::Borrowed(cost);
        }
        let credit = arrivals.min(usize::from(cost.generic())) as u8;
        Cow::Owned(cost.reduced_generic(credit))
    }
}

impl Game {
    /// Mark what each untapped creature or artifact may pay by tapping
    /// under this cost's convoke or improvise permissions.
    pub(super) fn mark_help_taps(&self, model: &mut PaymentModel, help: Help) {
        if !help.convoke && !help.improvise {
            return;
        }
        let tap_permissions = |source: &ManaSource| {
            let mut colors = ManaTypeSet::EMPTY;
            if !source.waterbend {
                return (false, colors);
            }
            let view = self.characteristics(source.permanent);
            let convoke = help.convoke && view.is_creature();
            if convoke {
                for &color in &view.colors {
                    colors.insert(ManaTypeSet::of(color));
                }
            }
            (
                convoke || help.improvise && view.types.is_artifact(),
                colors,
            )
        };
        if model
            .sources
            .iter()
            .all(|source| (source.keyword, source.convoke_colors) == tap_permissions(source))
        {
            return;
        }
        for source in Arc::make_mut(&mut model.sources) {
            (source.keyword, source.convoke_colors) = tap_permissions(source);
        }
    }

    /// The announced payment's mana as obligations. With delve, the
    /// `arrivals` cards a sacrifice being considered will put into the
    /// graveyard pay {1} each (CR 601.2h, 702.66a); `cost_obligations`
    /// counts the ones already chosen.
    pub(super) fn announced_obligations<A>(
        &self,
        player: PlayerId,
        payment: &Payment<A>,
        coupled: bool,
        arrivals: usize,
    ) -> Vec<Obligation> {
        let (cost, _) = payment.mana();
        let permissions = payment.mana_permissions();
        let cost = permissions.help.cost_after_arrivals(cost, arrivals);
        self.cost_obligations(player, &cost, permissions, payment.life_cost(), coupled)
    }

    /// The cards the payment's chosen sacrifices and discards will put into
    /// its payer's graveyard, while they have not yet happened (`CostStage`).
    pub(in crate::flow) fn graveyard_arrivals<A>(
        &self,
        player: PlayerId,
        payment: &Payment<A>,
    ) -> Vec<ObjectId> {
        if payment.stage == CostStage::ChosenCostsMade {
            return Vec::new();
        }
        let sacrificed = payment
            .receipt
            .paid_as(How::Sacrificed)
            .filter(|&object| self.state.permanent_of(object).is_some())
            .map(|object| (object, ZoneType::Battlefield));
        let discarded = payment
            .receipt
            .paid_as(How::Discarded)
            .filter(|&object| self.state.zones.zone_of(object) == Some(ZoneType::Hand))
            .map(|object| (object, ZoneType::Hand));
        sacrificed
            .chain(discarded)
            .filter(|&(object, from)| self.joins_graveyard_unreplaced(player, object, from))
            .map(|(object, _)| object)
            .collect()
    }

    pub(super) fn cost_obligations(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        permissions: CostPermissionContext,
        life: LifeCost,
        coupled: bool,
    ) -> Vec<Obligation> {
        // Cards the announced payment's chosen discards and sacrifices will
        // put into the graveyard pay {1} each by delve, whenever they are
        // exiled: only delve can use them (CR 601.2g-h).
        let arrivals = permissions
            .help
            .delve
            .map_or(0, |spell| self.delve_arrivals(spell));
        let cost = permissions.help.cost_after_arrivals(cost, arrivals);
        if coupled && (permissions.help != Help::default() || permissions.waterbend > 0) {
            vec![Obligation::Helped(Box::new(HelpedCost {
                cost: cost.into_owned(),
                permissions,
                life,
            }))]
        } else {
            self.help_obligations(player, &cost, permissions, life)
        }
    }

    pub(super) fn cost_after_delve<'a>(
        &self,
        player: PlayerId,
        cost: &'a ManaCost,
        help: Help,
    ) -> Cow<'a, ManaCost> {
        let Some(spell) = help.delve else {
            return Cow::Borrowed(cost);
        };
        let cards = self.graveyard_payers(player, spell).len();
        Cow::Owned(cost.reduced_generic(cards.min(usize::from(u8::MAX)) as u8))
    }

    /// How many cards `spell`'s chosen discards and sacrifices will put into
    /// the graveyard for its delve (CR 601.2h).
    fn delve_arrivals(&self, spell: ObjectId) -> usize {
        self.paying()
            .filter(|(_, payment, _)| payment.operation.spell() == Some(spell))
            .map_or(0, |(player, payment, _)| {
                self.graveyard_arrivals(player, payment).len()
            })
    }

    /// `cost` as the payment model's obligations under `permissions`: delve
    /// pays as much generic as the graveyard holds, convoke and improvise taps
    /// may pay the rest of the generic, and mana pays everything.
    pub(super) fn help_obligations(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        permissions: CostPermissionContext,
        life: LifeCost,
    ) -> Vec<Obligation> {
        let cost = self.cost_after_delve(player, cost, permissions.help);
        let waterbend = permissions.waterbend.min(cost.generic());
        let keyword = if permissions.help.convoke || permissions.help.improvise {
            cost.generic() - waterbend
        } else {
            0
        };
        let mut obligations = tap_obligations(&cost, keyword, waterbend, permissions.help.convoke);
        obligations.extend(Obligation::life(life));
        obligations
    }

    /// Can `player` pay `cost` with mana and `permissions`, `pool` in their pool?
    pub(crate) fn payable_with_help(
        &self,
        player: PlayerId,
        pool: &Mana,
        cost: &ManaCost,
        permissions: CostPermissionContext,
    ) -> bool {
        self.payable_with_help_and_life(
            player,
            pool,
            cost,
            permissions,
            self.payment_life_owed(player),
            None,
            None,
            None,
            None,
        )
    }

    /// With a sacrifice cost, `count` of its `candidates` must leave the rest
    /// payable; with delve each sacrificed card the graveyard gains pays {1}.
    pub(in crate::flow) fn payable_with_help_and_life(
        &self,
        player: PlayerId,
        pool: &Mana,
        cost: &ManaCost,
        permissions: CostPermissionContext,
        life: LifeCost,
        sacrifice: Option<(&[PermanentId], usize)>,
        graveyard: Option<GraveyardExile>,
        tapped_return: Option<TappedReturn>,
        taps: Option<(&[PermanentId], usize)>,
    ) -> bool {
        let help = permissions.help.for_remaining_cost(cost);
        let model = self.payment_model_with_help(
            player,
            None,
            help,
            graveyard,
            tapped_return,
            sacrifice.is_some(),
        );
        let payable = |model: &PaymentModel<'_>, arrivals| {
            let cost = help.cost_after_arrivals(cost, arrivals);
            let obligations =
                self.cost_obligations(player, &cost, permissions, life, model.coupled.is_some());
            let query = PaymentQuery {
                counted: taps.map(|(candidates, count)| CountedTaps {
                    candidates,
                    count,
                    selected: None,
                }),
                ..PaymentQuery::new(pool, &obligations)
            };
            model.payable(match permissions.reserved_tap {
                Some(permanent) => query.reserving_tap(permanent),
                None => query,
            })
        };
        match sacrifice {
            Some((candidates, count)) if help.delve.is_some() => Self::sacrifices_payable(
                &model,
                candidates,
                count,
                Some(&self.sacrifice_feeds_graveyard(player)),
                payable,
            ),
            Some((candidates, count)) => {
                model.sacrifice_choice_exists(candidates.iter().copied(), count, |model| {
                    payable(model, 0)
                })
            }
            None => payable(&model, 0),
        }
    }

    /// Cards delve may exile without leaving the announced cost unpayable:
    /// graveyard cards, then the cards a chosen discard or sacrifice puts
    /// into the graveyard (CR 601.2h, 702.66a).
    pub(in crate::flow) fn delve_payment_objects(
        &self,
        player: PlayerId,
        payment: &Payment,
        selected: Option<ObjectId>,
    ) -> Vec<ObjectId> {
        let cost = payment.mana().0;
        let Some(spell) = payment.help().delve.filter(|_| cost.generic() > 0) else {
            return Vec::new();
        };
        let mut candidates = self.graveyard_payers(player, spell);
        if let Some(selected) = selected {
            candidates.retain(|&object| object == selected);
        }
        let arrivals = self.graveyard_arrivals(player, payment);
        let has_arrivals = !arrivals.is_empty();
        let arriving = self.chosen_graveyard_arrivals(player, payment, cost, arrivals);
        // Delving a card already in the graveyard pays part of the cost
        // (CR 601.2h), so only commuting fixed taps may pay the rest.
        if !candidates.is_empty() {
            let mut model = self.payment_model(player, None);
            let pool = self.pooled_mana(player);
            if let Some(coupled) = &model.coupled {
                // `cost_obligations` counts each arriving card's {1}; a
                // graveyard card delved now takes one arrival's place.
                let obligations = if !has_arrivals {
                    self.payment_obligations_for(player, &model)
                } else {
                    self.cost_obligations(
                        player,
                        &cost.plus(&ManaCost::parse("1")),
                        payment.mana_permissions(),
                        self.payment_life_owed(player),
                        true,
                    )
                };
                let payable = |object| {
                    coupled
                        .plan(
                            pool.clone(),
                            obligations.clone(),
                            SourcePolicy::All,
                            Some(PaymentCandidate::DelveExile(object)),
                        )
                        .is_some()
                };
                let reads = self.with_layer_board(|board| board.arithmetic.reads().graveyard);
                let mut answers = FastHashMap::default();
                candidates = reads
                    .payment_keys(self, &candidates)
                    .filter_map(|(object, key)| {
                        (*answers.entry(key).or_insert_with(|| payable(object))).then_some(object)
                    })
                    .collect();
            } else if payment.stage.mana_abilities_open() {
                // Uncoupled, the graveyard's cards pay alike: ask once.
                model.close_mana_abilities(
                    self,
                    self.with_layer_board(|board| board.arithmetic),
                    false,
                );
                let permissions = payment.mana_permissions().after_cost_paid();
                let obligations = self.cost_obligations(
                    player,
                    cost,
                    permissions,
                    self.payment_life_owed(player),
                    false,
                );
                if !model.payable(PaymentQuery::new(&pool, &obligations)) {
                    candidates.clear();
                }
            }
        }
        candidates.extend(
            arriving
                .into_iter()
                .filter(|&object| selected.is_none_or(|selected| selected == object)),
        );
        candidates
    }

    /// The chosen discards and sacrifices whose cards delve may pick before
    /// the payment has made them. Picking one makes them all first, ending
    /// the mana abilities (CR 601.2g-h), so they are offered only while the
    /// rest stays payable without the sacrificed permanents; each card pays
    /// {1}, so they share one answer.
    fn chosen_graveyard_arrivals(
        &self,
        player: PlayerId,
        payment: &Payment,
        cost: &ManaCost,
        arriving: Vec<ObjectId>,
    ) -> Vec<ObjectId> {
        if arriving.is_empty() {
            return arriving;
        }
        let sacrificed: Vec<_> = payment
            .receipt
            .paid_as(How::Sacrificed)
            .filter_map(|object| self.state.permanent_of(object))
            .collect();
        let permissions = payment.mana_permissions().after_cost_paid();
        // `cost_obligations` counts the picked card with the others, so
        // the cost as it stands is the rest once that card pays {1}.
        let rest = cost.clone();
        let help = permissions.help.for_remaining_cost(&rest);
        let tapped_return = self.announced_tapped_return(payment);
        let mut model =
            self.payment_model_with_help(player, None, help, None, tapped_return, false);
        model.close_mana_abilities(
            self,
            self.with_layer_board(|board| board.arithmetic),
            self.awaiting_return_needs_tap(player, payment),
        );
        for &permanent in &sacrificed {
            model.reserve(SourceReservation::owed(permanent, true, true));
        }
        let obligations = self.cost_obligations(
            player,
            &rest,
            permissions,
            self.payment_life_owed(player),
            model.coupled.is_some(),
        );
        if model.payable(PaymentQuery::new(&self.pooled_mana(player), &obligations)) {
            arriving
        } else {
            Vec::new()
        }
    }

    /// What tapping `tapped` may pay of `cost` under `permissions`, before
    /// asking whether the rest stays payable: by convoke an owed pip of one of
    /// its colors or {1}, by improvise {1}, and {1} of the waterbend part while
    /// `permissions.waterbend` is left. Each reason is its own payment, since
    /// the receipt keeps it: a creature that could convoke or waterbend {1}
    /// offers both.
    pub(super) fn tap_payments(
        &self,
        cost: &ManaCost,
        permissions: CostPermissionContext,
        tapped: PermanentId,
    ) -> Vec<TapPayment> {
        let view = self.characteristics(tapped);
        let (creature, artifact) = (view.is_creature(), view.types.is_artifact());
        let generic = cost.generic() > 0;
        let mut payments = Vec::new();
        let fixed = |toward: Toward, color: Color| TapPayment::fixed(toward, color);
        if permissions.help.convoke && creature {
            for color in view.colors.iter() {
                if cost.cost[*color as usize] > 0 {
                    payments.push(fixed(Toward::Convoke, *color));
                }
                if cost
                    .phyrexian
                    .get(*color as usize)
                    .is_some_and(|&count| count > 0)
                {
                    payments.push(TapPayment {
                        toward: Toward::Convoke,
                        pip: CostPip::Phyrexian { phyrexian: *color },
                    });
                }
            }
            for &pair in &cost.hybrid {
                let hybrid = CostPip::Hybrid { hybrid: pair };
                let payment = TapPayment {
                    toward: Toward::Convoke,
                    pip: hybrid,
                };
                if pair
                    .iter()
                    .any(|color| view.colors.iter().any(|c| c == color))
                    && !payments.contains(&payment)
                {
                    payments.push(payment);
                }
            }
            if generic {
                payments.push(fixed(Toward::Convoke, Color::Generic));
            }
        }
        if permissions.help.improvise && artifact && generic {
            payments.push(fixed(Toward::Improvise, Color::Generic));
        }
        if permissions.waterbend > 0 && (creature || artifact) && generic {
            payments.push(fixed(Toward::Waterbend, Color::Generic));
        }
        payments
    }

    /// What each of `candidates` may pay of `cost` by one direct tap under
    /// `permissions` (`tap_payments`) such that the rest stays payable. A
    /// candidate with no such payment is left out.
    ///
    /// All candidates share the model of the closed mana-ability window.
    pub(crate) fn help_taps(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        permissions: CostPermissionContext,
        candidates: &[PermanentId],
    ) -> Vec<(PermanentId, Vec<TapPayment>)> {
        let help = permissions.help.for_remaining_cost(cost);
        let profile = self.with_layer_board(|board| board.arithmetic);
        let payment = self.paying().filter(|(payer, _, _)| *payer == player);
        let tapped_return =
            payment.and_then(|(_, payment, _)| self.announced_tapped_return(payment));
        let mut model =
            self.payment_model_with_help(player, None, help, None, tapped_return, false);
        if let Some(permanent) = permissions.reserved_tap {
            model.reserve(SourceReservation::tap(permanent));
        }
        // Help taps occur after the mana-ability window (CR 601.2h).
        let awaiting =
            payment.is_some_and(|(_, payment, _)| self.awaiting_return_needs_tap(player, payment));
        model.close_mana_abilities(self, profile, awaiting);
        let pool = self.pooled_mana(player);
        let life = self.payment_life_owed(player);
        let coupled = model
            .coupled
            .as_ref()
            .map(|_| self.cost_obligations(player, cost, permissions, life, true));
        candidates
            .iter()
            .filter_map(|&tapped| {
                let asked = self.tap_payments(cost, permissions, tapped);
                let options: Vec<_> = asked
                    .into_iter()
                    .filter(|&payment| {
                        if let Some(obligations) = &coupled {
                            return model.payable(PaymentQuery {
                                pin: Some(PaymentCandidate::HelpTap(tapped, payment)),
                                ..PaymentQuery::new(&pool, obligations)
                            });
                        }
                        let rest = payment.remaining(cost);
                        let obligations = self.help_obligations(
                            player,
                            &rest,
                            permissions.after_tap(payment),
                            life,
                        );
                        model.payable(PaymentQuery::new(&pool, &obligations).reserving_tap(tapped))
                    })
                    .collect();
                (!options.is_empty()).then_some((tapped, options))
            })
            .collect()
    }
}
