use crate::state::card::NameFilter;
use crate::state::permission::{LeaveStack, PlayCost, PlayKeyword, PlayScope};
// action.rs
// Player action computation and action space construction.

use crate::agent::ability_description::{
    capitalized, cost_description, counter_description, effects_description,
    effects_description_for, flash_surcharge_description, mana_choices_description,
    mana_description, payment_description, pending_trigger_description, token_creation_description,
};
use crate::flow::decision_group::LibraryEnd as OrderedEnd;
use crate::flow::play::CastCostPrompt;
use crate::state::ability::LibraryEnd;

use crate::cards::names::NameOption;
use smallvec::SmallVec;

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    cards::content_pack::default_content_pack,
    flow::{
        cast_permission::PlayRoute,
        decision::Decision,
        game::{ActivationSource, CastChoices, Game, PendingChoice},
        mana::{fixed_output, scale_mana_choices},
        payment::{BeholdTypeOption, CostComponent, LifePayment, Operation, Payment, TapPayment},
        statics::{CastProhibition, LayerBoard, PlayerPlayRules},
    },
    state::{
        ability::{Effect, EffectValue},
        card::{
            ActivationZone, AdditionalCost, AlternativeCost, EffectiveActivation,
            PrintedCharacteristics, SpellProfile,
        },
        game_object::{CardId, ObjectId, PermanentId, PlayerId, PublicId, Target},
        mana::ManaCost,
        payment::Toward,
        player::ManaFloats,
        zone::ZoneType,
    },
};

impl Game {
    /// Whether a ChooseMode index at this decision is an announced X quantity
    /// (X for a spell or activation, a replicate count, a payment's X, or
    /// assigned combat damage). Target division uses its own `division_amount`
    /// field rather than aliasing X.
    pub(crate) fn announces_x(&self) -> bool {
        matches!(
            self.pending_choice,
            Some(PendingChoice::AnnounceX { .. } | PendingChoice::ActivationX { .. })
        ) || self.state.suspended_decision.as_ref().is_some_and(|s| {
            matches!(
                s.decision,
                Decision::ChoosePaymentX { .. } | Decision::AssignCombatDamage { .. }
            )
        })
    }

    pub(crate) fn action_description(&self, action: &Action) -> Option<String> {
        if let Some(opening) = self.state.opening() {
            return opening.action_description(self, action);
        }
        match action {
            Action::ChooseTarget { target, .. } => {
                let decision = &self.state.suspended_decision.as_ref()?.decision;
                let label = || match *target {
                    Target::Player(seat) => Some(format!("Seat {}", seat.0 + 1)),
                    Target::Permanent(id) => {
                        Some(self.observed_object_name(self.permanent_object(id)?))
                    }
                    _ => None,
                };
                match decision {
                    Decision::EnterAttacking { object, .. } => Some(format!(
                        "Attack {} with {}",
                        label()?,
                        self.state.entry_object(*object).name,
                    )),
                    Decision::AttachOnEntry { aura, .. } => Some(format!(
                        "Attach {} to {}",
                        self.state.entry_object(*aura).name,
                        label()?,
                    )),
                    Decision::Proliferate { .. } => Some(format!("Proliferate {}", label()?)),
                    _ => None,
                }
            }
            Action::DeclareAttacker {
                permanent,
                attack: Some(super::combat::AttackTarget::Permanent(object)),
                ..
            } => Some(format!(
                "Attack {} (object {}) with {}",
                self.observed_object_name(*object),
                self.object_event_ref(*object)?.entity.0,
                self.observed_object_name(self.permanent_object(*permanent)?)
            )),
            Action::CastSpell {
                object,
                route: None,
                ..
            } if self.state.suspended_decision.is_none()
                && let Some(source) = self.preparation_source(*object) =>
            {
                Some(format!(
                    "Cast {} from {} (object {})",
                    self.state[*object].name, self.state[source].name, self.state[source].id.0
                ))
            }
            Action::CastSpell { object, .. } | Action::PlayLand { object, .. }
                if let Some(route) = self.resolved_play_route(action) =>
            {
                use crate::flow::cast_permission::PlayRoute;
                let card = default_content_pack()
                    .spell_definition(&self.state[*object], action.spell_profile())?;
                let terms = match &route {
                    PlayRoute::Static {
                        source,
                        kind: Some(kind),
                        ..
                    } => format!(
                        "using {} (object {}, {kind:?} for this turn)",
                        self.state[*source].name, self.state[*source].id.0
                    ),
                    PlayRoute::Grant(key) => {
                        let grant = self.grant_by_key(*object, *key)?;
                        let price = if matches!(action.spell_profile(), SpellProfile::Swapped(_)) {
                            None // The text-swap label already names its cost.
                        } else {
                            grant.cast_cost(card)
                        };
                        let route = if grant.is_keyword(PlayKeyword::Foretold) {
                            "using foretell".to_string()
                        } else if grant.until
                            == crate::state::permission::PlayDuration::WhileInExileAfterThisTurn
                        {
                            "from exile after warp".to_string()
                        } else if grant.is_keyword(PlayKeyword::Adventure) {
                            "from exile on an adventure".to_string()
                        } else if grant.is_keyword(PlayKeyword::Harmonize) {
                            "with granted harmonize".to_string()
                        } else {
                            let using = grant
                                .origin
                                .and_then(|id| default_content_pack().definition(id))
                                .map(|def| def.name.clone())
                                .unwrap_or_else(|| format!("permission {}", key + 1));
                            format!("using {using}")
                        };
                        format!(
                            "{route}{}",
                            price
                                .map(|cost| format!(" for {}", cost_description(&cost)))
                                .unwrap_or_default()
                        )
                    }
                    PlayRoute::Hand => "from hand".into(),
                    _ => {
                        let permission = self.resolve_play_permission(*object, route)?;
                        let play = permission.static_play()?;
                        match (route, &play.from, play.keyword) {
                            (_, _, Some(PlayKeyword::Flashback)) => "with printed flashback".into(),
                            (_, _, Some(PlayKeyword::Warp)) => {
                                let PlayCost::Mana(cost) = &play.terms.cost else {
                                    return None;
                                };
                                let price = std::iter::once(cost_description(cost))
                                    .chain(
                                        play.terms.additional_costs.iter().map(payment_description),
                                    )
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("with warp for {price}")
                            }
                            (_, _, Some(PlayKeyword::Escape)) => "with escape".into(),
                            (_, _, Some(PlayKeyword::Harmonize)) => match &play.terms.cost {
                                PlayCost::Mana(cost) => {
                                    format!("with harmonize for {}", cost_description(cost))
                                }
                                _ => "with harmonize".into(),
                            },
                            (_, _, Some(PlayKeyword::Mayhem)) => match &play.terms.cost {
                                PlayCost::Mana(cost) => {
                                    format!("with mayhem for {}", cost_description(cost))
                                }
                                _ => "with mayhem".into(),
                            },
                            (_, _, Some(PlayKeyword::Sneak)) => match &play.terms.cost {
                                PlayCost::Sneak(Some(cost)) => {
                                    format!("with sneak for {}", cost_description(cost))
                                }
                                _ => "with printed sneak".into(),
                            },
                            (_, _, Some(PlayKeyword::BeamMeUp)) => match &play.terms.cost {
                                PlayCost::BeamMeUp(cost) => {
                                    format!("with beam me up for {}", cost_description(cost))
                                }
                                _ => "with beam me up".into(),
                            },
                            (_, _, Some(PlayKeyword::Disturb)) => match &play.terms.cost {
                                PlayCost::Mana(cost) => {
                                    format!("with disturb for {}", cost_description(cost))
                                }
                                _ => "with disturb".into(),
                            },
                            (_, PlayScope::LibraryTop { .. }, _) => "from library".into(),
                            (
                                PlayRoute::Static { source, .. },
                                PlayScope::ExiledWithSource { .. },
                                _,
                            ) => {
                                format!(
                                    "from among the cards exiled with {}",
                                    self.state[source].name
                                )
                            }
                            (
                                _,
                                PlayScope::Zone {
                                    zone: ZoneType::Hand,
                                    ..
                                },
                                _,
                            ) if play.terms.cost == PlayCost::WithoutPayingManaCost => {
                                "from hand without paying its mana cost".into()
                            }
                            (
                                _,
                                PlayScope::Zone {
                                    zone: ZoneType::Graveyard,
                                    ..
                                },
                                _,
                            ) if play.terms.leave_stack == LeaveStack::Exile => {
                                "with granted flashback".into()
                            }
                            (_, PlayScope::ThisCard(ZoneType::Graveyard), _) => {
                                match play.terms.additional_costs.as_slice() {
                                    [crate::state::ability::PaymentCost::RemoveCounters {
                                        count,
                                        ..
                                    }] => format!("from graveyard by removing {count} counters"),
                                    _ => "from graveyard".into(),
                                }
                            }
                            (_, PlayScope::ExiledWithCounter { counter, .. }, _) => {
                                format!(
                                    "from exile with a {} counter",
                                    counter.name().replace('_', " ")
                                )
                            }
                            _ => match self.state.zones.zone_of(*object) {
                                Some(zone) => {
                                    format!("from {}", format!("{zone:?}").to_lowercase())
                                }
                                None => "from outside the game".into(),
                            },
                        }
                    }
                };
                let verb = if card.types.is_land() { "Play" } else { "Cast" };
                Some(format!(
                    "{verb} {}{} {terms}",
                    card.name,
                    text_swap_label(action.spell_profile(), card)
                ))
            }
            Action::CastSpell {
                object,
                route: None,
                profile: SpellProfile::FaceDown,
                ..
            } => Some(face_down_label(self.state[*object].retained_base().1)),
            Action::CastSpell {
                object,
                route: None,
                ..
            }
            | Action::PlayLand {
                object,
                route: None,
                ..
            } if !action.spell_profile().is_front() => {
                let face = default_content_pack()
                    .spell_definition(&self.state[*object], action.spell_profile())?;
                let verb = if face.types.is_land() { "Play" } else { "Cast" };
                Some(format!(
                    "{verb} {}{}",
                    face.name,
                    text_swap_label(action.spell_profile(), face)
                ))
            }
            Action::ActivateAbility {
                player,
                permanent,
                ability_index,
            } => {
                let view = self.characteristics(*permanent);
                let ability = view.activated_abilities.get(*ability_index)?;
                if let Some(cost) = ability.loyalty_cost() {
                    let adjustment = self.loyalty_cost_adjustment(
                        *player,
                        ActivationSource::Permanent(*permanent),
                        ability,
                    );
                    let cost = match cost {
                        _ if adjustment == 0 => cost.to_string(),
                        crate::state::card::LoyaltyCost::Fixed(value) => {
                            let delta = i32::from(value) + adjustment;
                            if delta == 0 {
                                "[0]".to_string()
                            } else {
                                format!("[{delta:+}]")
                            }
                        }
                        crate::state::card::LoyaltyCost::MinusX => format!("[−X {adjustment:+}]"),
                    };
                    return Some(format!(
                        "{} {cost}: {}",
                        view.name,
                        effects_description(&ability.effects)
                    ));
                }
                if ability.is_simple_mana_tap() {
                    let name = self.observed_object_name(self.permanent_object(*permanent)?);
                    let factor = self.tap_multiplier(*player, *permanent);
                    let mut choices = ability.mana_choices()?;
                    scale_mana_choices(&mut choices, factor);
                    return Some(format!(
                        "Tap {name} for {}",
                        mana_choices_description(&choices)
                    ));
                }
                if !ability.has_grantor_cost() {
                    return None;
                }
                let grantor = self
                    .state
                    .permanent_of(ability.acquired?.attachment?.grantor)?;
                // Two grantors of one ability differ only by the grantor named.
                let (also_tap, grantor_cost) =
                    match (ability.exiles_grantor(), ability.taps_source()) {
                        (true, _) => ("", "exile"),
                        (false, true) => (", {T},", "tap"),
                        (false, false) => ("", "tap"),
                    };
                Some(format!(
                    "Activate ability of {}: pay {}{also_tap} and {grantor_cost} {} (permanent {}) — {}",
                    view.name,
                    cost_description(&ability.mana_cost),
                    self.characteristics(grantor).name,
                    self.state.permanents[grantor].as_ref()?.id.0,
                    effects_description(&ability.effects)
                ))
            }
            Action::ChooseTrigger { trigger_id, player } => {
                let trigger = self
                    .state
                    .trigger_placement
                    .as_ref()?
                    .remaining
                    .iter()
                    .find(|t| t.id == *trigger_id)?;
                let mut label = format!(
                    "Put on stack next — {}",
                    pending_trigger_description(self, trigger)?
                );
                if let Some(event) = trigger
                    .context
                    .and_then(|context| self.trigger_event_label(context, *player))
                {
                    label.push_str(&event);
                }
                Some(label)
            }
            Action::WaterbendTap { player, permanent } => {
                // A tap says what it pays unless it only waterbends, which
                // keeps its type name.
                let (_, payment, _) = self
                    .paying()
                    .filter(|_| self.state.suspended_decision.is_none())?;
                let options = self.help_tap_options(*player, payment, *permanent);
                if options.iter().all(|paid| paid.toward == Toward::Waterbend) {
                    return None;
                }
                let name = self.observed_object_name(self.permanent_object(*permanent)?);
                Some(format!("Tap {name} to pay {}", tap_payments_text(&options)))
            }
            // A fixed source tapped while an announced or resolution mana cost is paid.
            Action::TapForMana { player, permanent }
                if (self.state.suspended_decision.is_none()
                    && matches!(self.paying(), Some((_, _, CostComponent::Mana { .. }))))
                    || matches!(
                        self.state.suspended_decision.as_ref().map(|s| &s.decision),
                        Some(Decision::Payment(payment))
                            if matches!(payment.owed.first(), Some(CostComponent::Mana { .. }))
                    ) =>
            {
                let name = self.observed_object_name(self.permanent_object(*permanent)?);
                let mut output = fixed_output(&self.characteristics(*permanent));
                output.scale(self.tap_multiplier(*player, *permanent));
                Some(format!("Tap {name} for {}", mana_description(&output)))
            }
            Action::TurnFaceUp { object, .. } => Some(format!(
                "Turn {} face up for {}",
                self.state[*object].retained_base().1.name,
                self.turn_up_mana_costs(*object)
                    .iter()
                    .map(|cost| cost_description(cost))
                    .collect::<Vec<_>>()
                    .join(" or ")
            )),
            Action::Foretell {
                object: object_id, ..
            } => Some(format!("Foretell {}", self.state[*object_id].name)),
            Action::Suspend {
                object: object_id, ..
            } => Some(format!("Suspend {}", self.state[*object_id].name)),
            Action::ChooseMode { mode, .. } => self.mode_description(*mode),
            // CR 702.94a. Neither offer names the card: a declined reveal
            // leaves no label an opponent could read it from.
            Action::PayCost { .. } if self.pending_miracle_cost().is_some() => {
                Some("Reveal for miracle".into())
            }
            Action::Decline { .. } if self.pending_miracle_cost().is_some() => {
                Some("Don't reveal".into())
            }
            Action::PayCost { .. } => match &self.pending_choice {
                Some(PendingChoice::FreeCastChoice { .. }) => {
                    Some("Cast without paying its mana cost".into())
                }
                Some(PendingChoice::CastCostChoice {
                    object, cast, step, ..
                }) => self.describe_cast_cost(*object, *cast, *step, |prompt| match prompt? {
                    CastCostPrompt::Alternative(cost) => Some(match cost {
                        cost @ AlternativeCost::Pay { .. } if cost.exile_from_hand().is_some() => {
                            match cost.life() {
                                0 => "Exile a card from your hand instead of paying the mana cost".into(),
                                life => format!("Pay {life} life and exile a card from your hand instead of paying the mana cost"),
                            }
                        }
                        cost @ AlternativeCost::Pay { .. } => format!(
                            "Pay {} instead of the mana cost",
                            cost_description(&cost.mana())
                        ),
                        AlternativeCost::WebSlinging(cost) => format!(
                            "Web-slinging: pay {} and return a tapped creature to hand",
                            cost_description(cost)
                        ),
                        AlternativeCost::Evoke(cost) => {
                            format!("Evoke {}", cost_description(cost))
                        }
                        AlternativeCost::Dash(cost) => {
                            format!("Dash {}", cost_description(cost))
                        }
                        AlternativeCost::Sneak(cost) => format!(
                            "Sneak {}: return an unblocked attacker you control",
                            cost_description(cost)
                        ),
                        AlternativeCost::Cleave(_) | AlternativeCost::Overload(_) => return None,
                    }),
                    CastCostPrompt::Casualty(instance) => Some(format!(
                        "Casualty {}: sacrifice a creature with power {} or greater",
                        instance.power, instance.power
                    )),
                    CastCostPrompt::Conspire => Some(
                        "Conspire: tap two creatures that share a color with this spell to copy it"
                            .into(),
                    ),
                    CastCostPrompt::Additional(cost) => match cost {
                        AdditionalCost::Bargain => {
                            Some("Bargain: sacrifice an artifact, enchantment or token".into())
                        }
                        AdditionalCost::Gift(gift) => {
                            Some(format!("Promise an opponent a gift: {}", gift.name()))
                        }
                        AdditionalCost::FlashSurcharge(cost) => Some(capitalized(format!(
                            "{} to cast as though it had flash",
                            flash_surcharge_description(cost)
                        ))),
                        AdditionalCost::Optional(
                            crate::state::ability::PaymentCost::TapPower {
                                power,
                                toward: Toward::Teamwork,
                            },
                        ) => Some(format!(
                            "Teamwork {power}: tap creatures with total power {power} or more"
                        )),
                        AdditionalCost::Optional(
                            crate::state::ability::PaymentCost::BeholdChosenType { count, .. },
                        ) => Some(format!("Behold {count} creatures of a type you choose")),
                        AdditionalCost::Kicker(_)
                        | AdditionalCost::Optional(_)
                        | AdditionalCost::Pay(_)
                        | AdditionalCost::Replicate(_) => None,
                    },
                }),
                Some(PendingChoice::Pay { payment, .. }) => match &payment.owed[0] {
                    CostComponent::TapPower { toward, .. } => Some(
                        match toward {
                            Toward::Saddle => "Finish saddling",
                            Toward::Teamwork => "Finish teamwork",
                            _ => "Finish crewing",
                        }
                        .into(),
                    ),
                    CostComponent::ExileFromGraveyardSymbols { .. } => {
                        Some("Finish exiling cards".into())
                    }
                    _ => None,
                },
                _ => None,
            },
            Action::SelectCard {
                object: object_id, ..
            } => {
                let name = &self.state.entry_object(*object_id).name;
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::HarmonizeTap { .. })
                ) {
                    return Some(format!(
                        "Tap {name} for harmonize (reduce by {{{}}})",
                        self.harmonize_reduction(*object_id)
                    ));
                }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::ActivationUnattach { .. })
                ) {
                    return Some(format!("Unattach {name}"));
                }
                let paying = self.paying().and_then(|(_, _, component)| match component {
                    CostComponent::ExileFromHand(_) | CostComponent::Exile { .. } => {
                        Some(format!("Exile {name} to pay"))
                    }
                    CostComponent::Reveal(_) => Some(format!("Reveal {name} to pay")),
                    CostComponent::Behold { exile, .. } => {
                        Some(self.behold_label(*object_id, *exile))
                    }
                    CostComponent::Blight(_) => Some(format!("Blight {name}")),
                    CostComponent::Choose(_) => Some(format!("Choose {name}")),
                    CostComponent::Unattach(_) => Some(format!("Unattach {name}")),
                    CostComponent::AnyOf(_) | CostComponent::BeholdChosenType { .. } => None,
                    CostComponent::TapPower {
                        toward: Toward::Saddle,
                        ..
                    } => Some(format!("Tap {name} to saddle")),
                    CostComponent::TapPower {
                        toward: Toward::Teamwork,
                        ..
                    } => Some(format!("Tap {name} for teamwork")),
                    CostComponent::TapPower { .. } => Some(format!("Tap {name} to crew")),
                    CostComponent::Tap(_, Toward::Station) => {
                        Some(format!("Tap {name} to station"))
                    }
                    CostComponent::Tap(..) => Some(format!("Tap {name} to pay")),
                    CostComponent::Sacrifice(_, Toward::Bargain) => {
                        Some(format!("Sacrifice {name} (bargain)"))
                    }
                    CostComponent::Sacrifice(_, Toward::Casualty) => {
                        Some(format!("Sacrifice {name} (casualty)"))
                    }
                    CostComponent::Sacrifice(..) => Some(format!("Sacrifice {name}")),
                    CostComponent::ReturnToHand(..) => Some(format!("Return {name} to hand")),
                    CostComponent::ExileFromGraveyard { .. }
                    | CostComponent::ExileFromGraveyardSymbols { .. } => {
                        Some(format!("Exile {name} to pay"))
                    }
                    CostComponent::Forage { .. } => {
                        Some(if self.state.permanent_of(*object_id).is_some() {
                            format!("Sacrifice {name} (forage)")
                        } else {
                            format!("Exile {name} (forage)")
                        })
                    }
                    CostComponent::Mana { help, .. }
                        if help.delve.is_some() && self.state.suspended_decision.is_none() =>
                    {
                        Some(format!("Exile {name} to pay {{1}} (delve)"))
                    }
                    CostComponent::RemoveCounters { kind: None, .. } => {
                        Some(format!("Remove a counter from {name}"))
                    }
                    CostComponent::RemoveCounters {
                        kind: Some(kind), ..
                    } => Some(format!(
                        "Remove a {} counter from {name}",
                        counter_description(*kind)
                    )),
                    CostComponent::Discard
                    | CostComponent::DiscardMatching(_)
                    | CostComponent::Mana { .. }
                    | CostComponent::TapPays { .. }
                    | CostComponent::Life(_)
                    | CostComponent::LifeForMana(_)
                    | CostComponent::RemoveSourceCounters(..)
                    | CostComponent::AddCounters(..)
                    | CostComponent::GetCounters(..)
                    | CostComponent::DiscardAtRandom
                    | CostComponent::DiscardHand
                    | CostComponent::Loyalty(_)
                    | CostComponent::Source(_)
                    | CostComponent::ExileGrantor(_)
                    | CostComponent::TapGrantor(_) => None,
                });
                if let Some(label) = paying {
                    Some(label)
                } else if let Some(Decision::Payment(progress) | Decision::Behold(progress)) =
                    self.state.suspended_decision.as_ref().map(|s| &s.decision)
                {
                    match progress.current() {
                        Some(CostComponent::Sacrifice(..)) => Some(format!("Sacrifice {name}")),
                        Some(CostComponent::ReturnToHand(..)) => {
                            Some(format!("Return {name} to hand"))
                        }
                        Some(CostComponent::RemoveCounters {
                            kind: Some(kind), ..
                        }) => Some(format!(
                            "Remove a {} counter from {name}",
                            counter_description(*kind)
                        )),
                        Some(
                            CostComponent::Exile { .. }
                            | CostComponent::ExileFromGraveyard { .. }
                            | CostComponent::ExileFromGraveyardSymbols { .. },
                        ) => Some(format!("Exile {name} to pay")),
                        Some(CostComponent::Behold { exile, .. }) => {
                            Some(self.behold_label(*object_id, *exile))
                        }
                        Some(CostComponent::Blight(_)) => Some(format!("Blight {name}")),
                        Some(CostComponent::Choose(_)) => Some(format!("Choose {name}")),
                        _ => None,
                    }
                } else if let Some(suspended) = &self.state.suspended_decision {
                    match &suspended.decision {
                        Decision::ManaUpfront { tap_remaining, .. } if *tap_remaining > 0 => {
                            Some(format!("Tap {} to pay", self.state[*object_id].name))
                        }
                        Decision::ManaUpfront {
                            sacrifice_remaining,
                            ..
                        } if *sacrifice_remaining > 0 => Some(format!("Sacrifice {name}")),
                        Decision::ChooseObject { effect, .. } => Some(format!(
                            "{} {}",
                            choice_verb(effect),
                            self.state[*object_id].name
                        )),

                        Decision::CastDuringResolution { offer, .. } => {
                            Some(if offer.cost == PlayCost::WithoutPayingManaCost {
                                format!("Cast {name} without paying its mana cost")
                            } else {
                                format!("Cast {name}")
                            })
                        }
                        Decision::SelectObjects { .. } => Some(format!("Select {name}")),
                        Decision::OpponentSplitsRevealed { .. } => Some(format!("Choose {name}")),
                        Decision::OrderLibrary { end, .. } => Some(format!(
                            "Put {} next on the {}",
                            self.state[*object_id].name,
                            match OrderedEnd::from(*end) {
                                OrderedEnd::Top => "top",
                                OrderedEnd::Bottom => "bottom",
                            }
                        )),
                        Decision::OrderSpellCopies { .. } => {
                            let recipient = self.observed_object_name(*object_id);
                            Some(format!("Resolve the copy targeting {recipient} next"))
                        }
                        Decision::ManifestDread { .. } => {
                            Some(format!("Manifest {}", self.state[*object_id].name))
                        }
                        Decision::Surveil { .. } => Some(format!(
                            "Put {} into your graveyard",
                            self.state[*object_id].name
                        )),
                        Decision::SearchNamed { .. } => Some(format!(
                            "Exile {} from {}",
                            self.state[*object_id].name,
                            self.state
                                .zones
                                .zone_of(*object_id)
                                .map_or("unknown zone".to_string(), |zone| format!("{zone:?}"))
                        )),
                        Decision::DistributeCounters { kind, .. } => Some(format!(
                            "Put a {} counter on {}",
                            counter_description(*kind),
                            self.state[*object_id].name
                        )),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Action::Decline { .. }
                if matches!(self.pending_choice, Some(PendingChoice::SpellMode { .. }))
                    || self
                        .placing_trigger()
                        .is_some_and(|trigger| self.pending_mode_rule(trigger).is_some()) =>
            {
                Some("Finish choosing modes".into())
            }
            Action::Decline { .. }
                if matches!(
                    &self.pending_choice,
                    Some(PendingChoice::HarmonizeTap { .. })
                ) =>
            {
                Some("Don't tap a creature for harmonize".into())
            }
            Action::Decline { .. }
                if matches!(
                    &self.pending_choice,
                    Some(PendingChoice::FreeCastChoice { .. })
                ) =>
            {
                Some("Pay the mana cost".into())
            }
            Action::Decline { .. }
                if matches!(
                    &self.pending_choice,
                    Some(PendingChoice::CastCostChoice { object, cast, step, .. })
                        if self.describe_cast_cost(*object, *cast, *step, |prompt| {
                            matches!(prompt, Some(CastCostPrompt::Alternative(cost))
                                if cost.exile_from_hand().is_some())
                        })
                ) =>
            {
                Some("Pay the mana cost".into())
            }
            Action::Decline { .. } => match &self.state.suspended_decision.as_ref()?.decision {
                Decision::SearchNamed { .. } => Some("Stop searching and shuffle".into()),
                Decision::Surveil { .. } => Some("Keep on top".into()),
                Decision::Proliferate { .. } => Some("Finish proliferating".into()),
                Decision::OrderReplacement { .. } => Some("Don't replace".into()),
                // Ending an entry's selection keeps what was picked.
                Decision::SelectObjects {
                    origin: crate::flow::decision::SelectionOrigin::AsEnters(how),
                    selected,
                    ..
                } => Some(
                    match (how, selected.is_empty()) {
                        (crate::state::payment::How::Sacrificed, true) => "Sacrifice nothing",
                        (crate::state::payment::How::Sacrificed, false) => "Finish sacrificing",
                        (_, true) => "Exile nothing",
                        (_, false) => "Finish exiling cards",
                    }
                    .into(),
                ),
                _ => None,
            },
            _ => None,
        }
    }

    /// " — event: Gray Ogre (object 7)": what a trigger's event is about,
    /// as `viewer` sees it, for its placement offer and its stack entry.
    pub(crate) fn trigger_event_label(&self, context: Target, viewer: PlayerId) -> Option<String> {
        let visible = self.visible_target(context, viewer);
        // Event descriptions use the recorded object appearance, including
        // the card that produced an ability on the stack.
        let source = match context {
            Target::StackSpell(object)
                if self.state.zones.zone_of(object) == Some(ZoneType::Stack) =>
            {
                Some(object)
            }
            _ => visible.stack.and_then(|entry| entry.source_object()),
        };
        let reference = source.map_or(visible.reference, |object| {
            self.object_reference(object, viewer)
        });
        if let Some(seat) = reference.player {
            return Some(format!(" — event: Seat {}", seat + 1));
        }
        let definition = default_content_pack()
            .definition(crate::state::card::CardDefId(reference.definition?))?;
        let mut label = format!(" — event: {}", definition.name);
        if let Some(object) = reference.object {
            label.push_str(&format!(" (object {object})"));
        }
        Some(label)
    }

    /// Describe instructions of the resolving spell or ability, whose active
    /// targeting clause is still declared by its stack object.
    fn resolving_effects_description(&self, effects: &[Effect]) -> String {
        let spec = self
            .state
            .suspended_decision
            .as_ref()
            .and_then(|suspended| {
                let frame = &suspended.frame;
                let resolving = self.state.stack_objects.iter().rev().find(|stacked| {
                    match (frame.completion.root(), stacked) {
                        (crate::flow::decision::FrameCompletion::Ability(id), _) => {
                            stacked.id() == *id
                        }
                        (
                            crate::flow::decision::FrameCompletion::Spell { object, .. },
                            crate::state::stack_object::StackObject::Spell(spell),
                        ) => spell.object == *object,
                        _ => false,
                    }
                })?;
                self.stack_target_requirements(resolving, None)
                    .get(frame.active_requirement)
                    .map(|requirement| requirement.spec.clone())
            });
        effects_description_for(spec.as_ref(), effects)
    }

    fn mode_description(&self, mode: usize) -> Option<String> {
        let current = match self.state.suspended_decision.as_ref().map(|s| &s.decision) {
            Some(Decision::ManaUpfront { activation, .. }) => Some(&activation.mana_cost),
            Some(Decision::Payment(payment)) => match payment.current() {
                Some(CostComponent::Mana { cost, .. }) => Some(cost),
                _ => None,
            },
            None => match self.paying() {
                Some((_, _, CostComponent::Mana { cost, .. })) => Some(cost),
                _ => None,
            },
            _ => None,
        };
        if let Some(cost) = current {
            return LifePayment::for_mode(cost, mode)
                .map(|payment| format!("Pay 2 life for {}", payment.pip.symbol()));
        }
        match self.state.suspended_decision.as_ref().map(|s| &s.decision) {
            Some(Decision::AssignCombatDamage {
                attacker,
                blocker,
                remaining,
                last,
                ..
            }) => {
                let rest = remaining - mode as i32;
                let recipient = if *last {
                    let id = self.state.permanent_of(*attacker)?;
                    match self.state.combat.as_ref()?.defender(id)? {
                        super::combat::AttackTarget::Permanent(object) => {
                            format!("to {}", self.observed_object_name(object))
                        }
                        super::combat::AttackTarget::Player(_) => "to defending player".into(),
                    }
                } else {
                    "left to assign".into()
                };
                Some(format!(
                    "{} assigns {mode} to {}, {rest} {recipient}",
                    self.observed_object_name(*attacker),
                    self.observed_object_name(*blocker)
                ))
            }
            _ if let Some(PendingChoice::DivideAmount {
                slots,
                next,
                remaining,
                parent,
                ..
            }) = &self.pending_choice =>
            {
                let target_name = match parent.chosen().get(slots[*next]) {
                    Some(Target::Player(seat)) => format!("Seat {}", seat.0 + 1),
                    Some(Target::Permanent(id)) => self
                        .permanent_object(*id)
                        .map_or_else(|| "target".into(), |obj| self.observed_object_name(obj)),
                    Some(Target::StackSpell(obj) | Target::GraveyardCard(obj)) => {
                        self.observed_object_name(*obj)
                    }
                    _ => "target".into(),
                };
                let rest = remaining - mode as i32;
                let target_number = next + 1;
                Some(format!(
                    "Assign {mode} to {target_name} (target {target_number}, {rest} remaining)"
                ))
            }
            _ if self.announces_x() => Some(format!("X = {mode}")),
            Some(Decision::PartitionPiles {
                looked,
                next,
                public,
                ..
            }) => {
                let labels = if *public {
                    ["first", "second"]
                } else {
                    ["face-up", "face-down"]
                };
                let pile = labels.get(mode)?;
                Some(format!(
                    "Put {} in the {pile} pile",
                    self.observed_object_name(looked[*next])
                ))
            }
            Some(Decision::ChoosePile {
                looked,
                face_up,
                public: true,
                ..
            }) => {
                let pile = ["first", "second"].get(mode)?;
                let names = super::decision::pile_members(looked, face_up, mode)
                    .map(|object| self.observed_object_name(object))
                    .collect::<Vec<_>>();
                Some(if names.is_empty() {
                    format!("Choose empty {pile} pile")
                } else {
                    format!("Choose {pile} pile ({})", names.join(", "))
                })
            }
            Some(Decision::ChoosePile {
                looked, face_up, ..
            }) => Some(match mode {
                0 if face_up.is_empty() => "Choose empty face-up pile".into(),
                0 => format!(
                    "Choose face-up pile ({})",
                    face_up
                        .iter()
                        .map(|id| self.observed_object_name(*id))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                1 => {
                    let count = looked.len() - face_up.len();
                    let unit = if count == 1 { "card" } else { "cards" };
                    format!("Choose face-down pile ({count} {unit})")
                }
                _ => return None,
            }),
            Some(Decision::ChooseConniver { candidates, .. }) => Some(format!(
                "Have {} connive next",
                self.observed_object_name(*candidates.get(mode)?)
            )),
            Some(Decision::OrderMeldedCards { cards, .. }) => {
                let card = self.state.cards[*cards.get(mode)?];
                Some(format!(
                    "Place {} first",
                    default_content_pack().definition(card.definition)?.name
                ))
            }
            Some(Decision::OrderReplacement { candidates, .. }) => {
                let candidate = candidates.get(mode)?;
                let name = candidate
                    .source_definition
                    .and_then(|definition| default_content_pack().definition(definition))
                    .map_or_else(
                        || {
                            self.spell_on_stack(candidate.source()).map_or_else(
                                || self.observed_object_name(candidate.source()),
                                |spell| self.state[spell.object].name.clone(),
                            )
                        },
                        |definition| definition.name.clone(),
                    );
                Some(format!("{name}: {}", candidate.description()))
            }
            Some(Decision::OrderEntryChoices { questions, .. }) => {
                let card = self.state.entry_object(questions.get(mode)?.entrant());
                Some(format!("Choose for {}", card.name))
            }
            Some(Decision::ChooseEntryValue {
                question, scope, ..
            }) => {
                use crate::state::{
                    card::ValueChoiceKind, mana::Color, subtype::creature_type_names,
                };
                Some(match (&question.kind, scope.option(mode)?) {
                    (ValueChoiceKind::Opponent, NameOption::Name(_)) => "Choose opponent".into(),
                    (ValueChoiceKind::Color, NameOption::Name(row)) => {
                        format!("Choose {:?}", Color::COLORS[row])
                    }
                    (ValueChoiceKind::CreatureType, NameOption::Name(row)) => {
                        format!("Choose {}", creature_type_names()[row])
                    }
                    (ValueChoiceKind::LorwynCreatureType, NameOption::Name(row)) => {
                        format!(
                            "Choose {}",
                            crate::state::subtype::LORWYN_CREATURE_TYPES[row]
                        )
                    }
                    (ValueChoiceKind::Number { min, .. }, NameOption::Name(row)) => {
                        format!("Choose {}", usize::from(*min) + row)
                    }
                    (ValueChoiceKind::LifeToPay, NameOption::Name(row)) => {
                        format!("Pay {row} life")
                    }
                    (ValueChoiceKind::Riot, NameOption::Name(row)) => if row == 0 {
                        "Riot: +1/+1 counter"
                    } else {
                        "Riot: haste"
                    }
                    .into(),
                    (ValueChoiceKind::NoncreatureCardType, NameOption::Name(row)) => {
                        format!(
                            "Choose {:?}",
                            crate::state::card::CardType::NONCREATURE[row]
                        )
                    }
                    (ValueChoiceKind::BasicLandType, NameOption::Name(row)) => {
                        format!("Choose {}", crate::state::subtype::BASIC_LAND_TYPES[row])
                    }
                    (ValueChoiceKind::Parity, NameOption::Name(row)) => {
                        match crate::state::permanent::Parity::ALL[row] {
                            crate::state::permanent::Parity::Odd => "Choose odd".into(),
                            crate::state::permanent::Parity::Even => "Choose even".into(),
                        }
                    }
                    (ValueChoiceKind::AnchorWord(words), NameOption::Name(row)) => {
                        format!("Choose {}", words[row])
                    }
                    (ValueChoiceKind::LifeToPay, NameOption::Group(group)) => {
                        format!("Pay {} through {} life", group.start, group.end - 1)
                    }
                    (ValueChoiceKind::CreatureType, NameOption::Group(group)) => format!(
                        "Types {} through {}",
                        creature_type_names()[group.start],
                        creature_type_names()[group.end - 1]
                    ),
                    _ => return None,
                })
            }
            Some(Decision::NameCard { names, scope, .. }) => match names.option(*scope, mode)? {
                NameOption::Group(group) => {
                    let [first, last] = names.bounds(group);
                    let label = match group.filter {
                        NameFilter::Any => "Names",
                        NameFilter::ArtifactOnly => "Artifact names",
                        NameFilter::Nonland => "Nonland names",
                        NameFilter::Land => "Land names",
                    };
                    Some(format!(
                        "{label} {} through {}",
                        names.get(first)?.name,
                        names.get(last)?.name
                    ))
                }
                NameOption::Name(row) => Some(format!("Name {}", names.get(row)?.name)),
            },
            Some(Decision::ManaSpend { player, cost, .. }) => {
                let choices = self.mana_spend_choices(*player, cost);
                let unit = &choices.get(mode)?.unit;
                // Non-step expiry (`EndOfCombat`, `EndOfTurn`) is already written by
                // `mana_description`; add the explicit step-end label only for step mana.
                let expiry = if unit
                    .classes()
                    .iter()
                    .any(|(class, _)| class.expiry != crate::state::mana::ManaExpiry::Step)
                {
                    ""
                } else {
                    " (expires at step end)"
                };
                Some(format!("Spend {}{expiry}", mana_description(unit)))
            }
            Some(Decision::ManaChoice { choices, .. }) => {
                Some(format!("Add {}", mana_description(choices.get(mode)?)))
            }
            Some(Decision::EachPlayerMay { effects, .. }) if mode == 0 => {
                Some(self.resolving_effects_description(effects))
            }
            Some(Decision::ChooseOption { options, .. }) => match options.get(mode)?.as_slice() {
                [] => Some("Decline".into()),
                [Effect::AddMana { mana, .. }] => Some(format!("Add {}", mana_description(mana))),
                // "Put N +1/+1 counters on [it]" names the exact object (endure).
                [Effect::PutCounters {
                    on: crate::state::ability::ObjectSelector::Remembered,
                    kind,
                    amount: EffectValue::Fixed(amount),
                }] => {
                    let frame = &self.state.suspended_decision.as_ref()?.frame;
                    let object = frame.remembered.first()?.object;
                    Some(format!(
                        "Put {amount} {} counter{} on {}",
                        counter_description(*kind),
                        if *amount == 1 { "" } else { "s" },
                        self.state[object].name
                    ))
                }
                [Effect::CreateToken {
                    token,
                    count: EffectValue::Fixed(1),
                    tapped,
                    tapped_and_attacking,
                    base_pt: None,
                    attach_to: None,
                }] => Some(token_creation_description(
                    "a",
                    false,
                    token,
                    *tapped,
                    *tapped_and_attacking,
                )),
                [Effect::Move {
                    to: ZoneType::Library,
                    library_end: Some(end),
                    ..
                }] => Some(match end {
                    LibraryEnd::Top => "On top".into(),
                    LibraryEnd::Bottom => "On the bottom".into(),
                    LibraryEnd::BottomRandom => "On the bottom in a random order".into(),
                    LibraryEnd::FromTop(2) => "Second from the top".into(),
                    LibraryEnd::FromTop(n) => format!("{n} from the top"),
                }),
                [Effect::SelectObjects {
                    from: crate::state::ability::ObjectSelector::Zone(ZoneType::Library),
                    ..
                }] => Some("Search your library".into()),
                [Effect::RemoveCounters {
                    chosen: Some(kind), ..
                }] => Some(format!("Remove a {} counter", counter_description(*kind))),
                effects => Some(self.resolving_effects_description(effects)),
            },
            Some(_) => None,
            None => {
                if let Some((
                    _,
                    _,
                    CostComponent::RemoveCounters {
                        kind,
                        choosing_from: Some(object),
                        ..
                    },
                )) = self.paying()
                {
                    let kind = self
                        .removable_kinds(*object, *kind)
                        .find(|kind| *kind as usize == mode)?;
                    return Some(format!(
                        "Remove a {} counter from {}",
                        counter_description(kind),
                        self.state[*object].name
                    ));
                }
                if let Some((_, _, CostComponent::TapPays { tapped, options })) = self.paying() {
                    return Some(format!(
                        "{} pays {}",
                        self.observed_object_name(*tapped),
                        tap_payments_text(std::slice::from_ref(
                            options.iter().find(|paid| paid.mode() == mode)?
                        ))
                    ));
                }
                if let Some(PendingChoice::AdditionalCost { object, cast, .. }) =
                    self.pending_choice
                {
                    return self
                        .spell_cost_branches(object, cast)
                        .get(mode)
                        .map(|parts| CostComponent::branch_label(parts));
                }
                let hybrid_options = match &self.pending_choice {
                    Some(PendingChoice::AnnounceHybrid {
                        player,
                        object,
                        cast,
                    }) => self.hybrid_options(*player, *object, *cast),
                    Some(PendingChoice::ActivationHybrid {
                        ability, hybrid, ..
                    }) => Self::activation_hybrid_options(ability, *hybrid),
                    _ => None,
                };
                if let Some(options) = hybrid_options {
                    use crate::state::mana::Color;
                    let symbol = |(color, amount): (Color, u8)| {
                        if color == Color::Generic {
                            amount.to_string()
                        } else {
                            color.symbol().to_string()
                        }
                    };
                    return Some(format!(
                        "Choose {{{}}} for {{{}/{}}}",
                        symbol(*options.get(mode)?),
                        symbol(options[if options[1].0 == Color::Generic { 1 } else { 0 }]),
                        symbol(options[if options[1].0 == Color::Generic { 0 } else { 1 }]),
                    ));
                }
                if let Some((_, _, CostComponent::BeholdChosenType { .. })) = self.paying() {
                    return Some(match self.behold_type_option(mode)? {
                        BeholdTypeOption::Type(name) => format!("Choose {name}"),
                        BeholdTypeOption::Group(_, [first, last]) => {
                            format!("Types {first} through {last}")
                        }
                    });
                }
                if let Some((_, _, CostComponent::AnyOf(branches))) = self.paying() {
                    return branches
                        .get(mode)
                        .map(|parts| CostComponent::branch_label(parts));
                }
                let modes = if let Some(PendingChoice::SpellMode { object, cast, .. }) =
                    &self.pending_choice
                {
                    &cast.spell(&self.state[*object]).spell_modes()?.modes
                } else {
                    let trigger = self.state.trigger_placement.as_ref()?.placing.as_ref()?;
                    &self.pending_mode_rule(trigger)?.modes
                };
                Some(effects_description(modes.get(mode)?))
            }
        }
    }

    /// Exiled cards with play permissions, then permitted library tops.
    fn exile_and_library_plays<'a>(
        &'a self,
        player: PlayerId,
        rules: &'a PlayerPlayRules,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        let library_top = [player, PlayerId(1 - player.0)].into_iter().filter_map(move |owner| {
            rules.play_permissions.iter().any(|entry| {
                entry.ability.from.places().iter().any(|place| {
                    matches!(*place, PlayScope::LibraryTop { owner: who } if who.includes(entry.controller, owner))
                })
            }).then(|| self.library_top_card(owner)).flatten()
        });
        self.exile_playable_objects(player, rules)
            .chain(library_top.map(|card| self.state.object_of(card)))
    }

    pub(crate) fn compute_player_actions(&self, player: PlayerId) -> Vec<Action> {
        let mode = self.mana_float_mode(player);
        let locked = self.nonmana_priority_locked(player);
        let board = self.layer_board();
        let rules = &board.play_rules[player.0];
        let mut spell_spends = false;
        let mut actions = Vec::new();
        let mut offer = |action, mana_value, cast: CastChoices| {
            if mode == ManaFloats::Usable && !spell_spends {
                if let Action::CastSpell { object, .. } = action {
                    let spell = cast.spell(&self.state[object]);
                    spell_spends = mana_value > 0
                        || self.cast_needs_x_announcement(object, cast)
                        || spell
                            .additional_costs
                            .iter()
                            .any(AdditionalCost::may_spend_mana)
                        || spell.spell_modes().is_some_and(|modes| {
                            modes.costs.iter().any(|cost| cost.mana_value > 0)
                        });
                }
            }
            actions.push(action);
        };
        // Collect card activations during the same visit as casts. Their
        // public action indices follow every cast and battlefield activation.
        let mut card_activations = Vec::new();
        for zone in [ZoneType::Hand, ZoneType::Graveyard] {
            for holder in [player, self.next_player(player)] {
                let zone_permission = rules.play_permissions.iter().any(|entry| {
                    entry.ability.from.places().iter().any(|place| {
                        matches!(*place, PlayScope::Zone { zone: from, owner }
                            if from == zone && (holder == player || owner.includes(entry.controller, holder)))
                    })
                });
                if holder != player && !zone_permission {
                    continue;
                }
                for card in self.state.zone_cards(zone, holder) {
                    let object = self.state.object_of(card);
                    let definition = &self.state[object];
                    if zone == ZoneType::Hand
                        || zone_permission
                        || self.issued_grants(object).next().is_some()
                        || definition
                            .play_permissions()
                            .any(|play| play.from == PlayScope::ThisCard(zone))
                    {
                        self.priority_actions_for_object(player, object, locked, rules, &mut offer);
                    }
                    if holder == player
                        && (!definition.activated_abilities.is_empty()
                            || self
                                .state
                                .effects
                                .card_abilities_on(object)
                                .next()
                                .is_some())
                    {
                        self.append_priority_card_abilities(
                            player,
                            card,
                            zone,
                            locked,
                            &mut card_activations,
                        );
                    }
                }
            }
        }
        for card in self.state.zone_cards(ZoneType::Exile, player) {
            let object = self.state.object_of(card);
            if self
                .card_abilities(object)
                .any(|ability| ability.zone == ActivationZone::Exile)
            {
                self.append_priority_card_abilities(
                    player,
                    card,
                    ZoneType::Exile,
                    locked,
                    &mut card_activations,
                );
            }
        }
        if !rules.play_permissions.is_empty()
            && rules.play_permissions.iter().any(|entry| {
                entry
                    .ability
                    .from
                    .places()
                    .contains(&PlayScope::OutsideGame)
            })
        {
            for object in self.outside_game_candidates(
                player,
                &crate::state::predicate::CardPredicate::default(),
                crate::flow::statics::Asker::Rules,
            ) {
                self.priority_actions_for_object(player, object, locked, rules, &mut offer);
            }
        }
        for object in self.exile_and_library_plays(player, rules) {
            self.priority_actions_for_object(player, object, locked, rules, &mut offer);
        }
        let mut floats = Vec::new();
        self.append_priority_activations(player, mode, locked, &board, &mut actions, &mut floats);
        actions.extend(card_activations);
        actions.extend(
            self.state
                .zone_cards(ZoneType::Hand, player)
                .filter(|card| self.can_foretell(player, *card))
                .map(|card| Action::Foretell {
                    player,
                    object: self.state.object_of(card),
                }),
        );
        debug_assert!(
            self.pool_morph_or_suspend
                || self
                    .state
                    .zone_cards(ZoneType::Hand, player)
                    .all(|card| self.state[self.state.object_of(card)].suspend().is_none())
        );
        if self.pool_morph_or_suspend {
            actions.extend(
                self.state
                    .zone_cards(ZoneType::Hand, player)
                    .filter(|card| self.can_suspend(player, *card, locked))
                    .map(|card| Action::Suspend {
                        player,
                        object: self.state.object_of(card),
                    }),
            );
        }
        actions.push(Action::PassPriority { player });
        match mode {
            ManaFloats::Off => {}
            ManaFloats::Usable
                if !spell_spends
                    && !actions
                        .iter()
                        .chain(&floats)
                        .any(|action| self.activation_spends_mana(action)) =>
            {
                self.usable_floats_without_spend(player, &mut floats);
            }
            _ => self.append_mana_floats(player, &mut floats),
        }
        actions.extend(floats);
        actions
    }

    /// Inspect costs only for actions already admitted in this priority window.
    fn activation_spends_mana(&self, action: &Action) -> bool {
        let spends = |cost: &ManaCost| cost.mana_value > 0 || cost.x > 0;
        match *action {
            Action::ActivateAbility {
                permanent,
                ability_index,
                ..
            } => self
                .characteristics(permanent)
                .activated_abilities
                .get(ability_index)
                .is_some_and(|ability| spends(&ability.mana_cost)),
            Action::ActivateCardAbility {
                object,
                ability_index,
                player,
            } => self.state.card_id(object).is_some_and(|card| {
                self.card_ability_in_zone(player, card, ability_index)
                    .is_some_and(|ability| {
                        spends(&self.card_activation_cost(player, card, ability))
                    })
            }),
            Action::TurnFaceUp { object, .. } => self
                .turn_up_mana_costs(object)
                .iter()
                .any(|cost| cost.mana_value > 0),
            Action::Foretell { .. } => true,
            Action::Suspend { .. } => true,
            _ => false,
        }
    }

    /// The mana costs that turn this face-down permanent face up, cheapest
    /// rule first: its morph cost (CR 702.37e) and, for a manifested creature
    /// card, its mana cost (CR 701.40b). A manifested morph card has both
    /// (CR 701.40c).
    pub(crate) fn turn_up_mana_costs(&self, object: ObjectId) -> SmallVec<[&ManaCost; 2]> {
        let mut costs = SmallVec::new();
        let card = &self.state[object];
        if !card.is_face_down() {
            return costs;
        }
        let Some(permanent) = self
            .state
            .permanent_of(object)
            .and_then(|id| self.state.permanents[id].as_ref())
        else {
            return costs;
        };
        let (_, printing) = card.retained_base();
        costs.extend(printing.morph());
        // A permanent that was cast face down was not manifested.
        if permanent.spell_entry.is_none() && printing.types.is_creature() {
            costs.extend(printing.mana_cost.as_ref());
        }
        costs
    }

    /// The cost of turning `object` face up, as one payment: a choice when
    /// two rules each allow it.
    pub(crate) fn turn_up_cost(&self, object: ObjectId) -> Option<CostComponent> {
        let mut parts: Vec<_> = self
            .turn_up_mana_costs(object)
            .into_iter()
            .map(|cost| CostComponent::mana(cost.clone()))
            .collect();
        match parts.len() {
            0 => None,
            1 => parts.pop(),
            _ => Some(CostComponent::AnyOf(
                parts.into_iter().map(|part| vec![part]).collect(),
            )),
        }
    }

    /// `locked` is `nonmana_priority_locked(player)` for this enumeration.
    fn append_priority_activations(
        &self,
        player: PlayerId,
        mode: ManaFloats,
        locked: bool,
        board: &LayerBoard,
        actions: &mut Vec<Action>,
        floats: &mut Vec<Action>,
    ) {
        let limits = std::cell::LazyCell::new(|| self.activation_limits(player));
        for permanent_id in self.iter_battlefield_permanents(player) {
            let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
                continue;
            };
            if self
                .turn_up_mana_costs(permanent.object)
                .into_iter()
                .any(|cost| {
                    self.can_pay_mana_cost(player, cost)
                        || self.offers_life_for_mana(player, cost)
                            && self.can_pay_with_mana_abilities(player, cost, None)
                })
            {
                actions.push(Action::TurnFaceUp {
                    player,
                    object: permanent.object,
                });
            }
            let raw = board.view(permanent_id);
            if raw.activated_abilities.is_empty()
                || self.activations_prohibited_on(board, permanent_id)
            {
                continue;
            }
            let view = self.finalized_view(board, player, permanent_id, raw);
            for (ability_index, ability) in view.activated_abilities.iter().enumerate() {
                let source = ActivationSource::Permanent(permanent_id);
                if ability.zone != ActivationZone::Battlefield
                    || ((locked || self.nonmana_source_prohibited(permanent.object))
                        && !ability.is_mana_ability())
                {
                    continue;
                }
                // Target availability prices every candidate host, so it runs
                // after the constant-time timing, usage and non-mana cost gates.
                let targets_available = || {
                    ability.announces_x()
                        || self.activation_targets_available(
                            player,
                            source,
                            ability_index,
                            ability,
                            i32::from(ability.x_min),
                        )
                };
                if self
                    .check_permanent_activation_terms(player, permanent_id, ability)
                    .is_err()
                    || !self.can_pay_ability_counters(player, permanent_id, ability)
                    || self.activation_used(permanent, ability, *limits)
                {
                    continue;
                }
                if ability.mana_choices().is_some() {
                    if !mode.is_off()
                        && targets_available()
                        && self.can_activate_mana_ability(player, permanent_id, ability_index)
                    {
                        floats.push(Action::ActivateAbility {
                            player,
                            permanent: permanent_id,
                            ability_index,
                        });
                    }
                    continue;
                }
                if (ability.taps_source() && !self.permanent_can_pay_tap_cost(permanent_id))
                    || !self.can_tap_grantor(ability)
                    || !self.activation_costs_payable(player, permanent.object, ability)
                {
                    continue;
                }
                if ability.tap_power().is_some_and(|(power, toward)| {
                    self.crew_power_available(player, permanent_id, toward) < i64::from(power)
                }) || !targets_available()
                {
                    continue;
                }
                let affordable = if ability.announces_x() {
                    self.legal_activation_x_values(
                        player,
                        ActivationSource::Permanent(permanent_id),
                        ability_index,
                        ability,
                    )
                    .next()
                    .is_some()
                } else {
                    // The target check above priced each candidate after its reduction.
                    self.activation_priced_by_targets(player, ability)
                        || self.activation_payable(
                            player,
                            source,
                            ability_index,
                            ability,
                            ability.x_min,
                        )
                };
                if affordable {
                    actions.push(Action::ActivateAbility {
                        player,
                        permanent: permanent_id,
                        ability_index,
                    });
                }
            }
        }
    }

    /// The caller is visiting this card in the player's hand or graveyard.
    fn append_priority_card_abilities(
        &self,
        player: PlayerId,
        card: CardId,
        zone: ZoneType,
        locked: bool,
        actions: &mut Vec<Action>,
    ) {
        let object = self.state.object_of(card);
        let source = ActivationSource::Card(card);
        for (ability_index, ability) in self.card_abilities(object).enumerate() {
            if ability.zone.zone() != zone
                || ((locked || self.nonmana_source_prohibited(object))
                    && !ability.is_mana_ability())
                || self
                    .check_activation_terms(player, object, ability)
                    .is_err()
                || !self.activation_costs_payable(player, object, ability)
            {
                continue;
            }
            // Off the battlefield the printed slot is the list position.
            let ability = &EffectiveActivation::printed(ability_index, ability.clone());
            let announceable = if ability.announces_x() {
                self.legal_activation_x_values(player, source, ability_index, ability)
                    .next()
                    .is_some()
            } else {
                self.activation_targets_available(player, source, ability_index, ability, 0)
                    && self.activation_payable(player, source, ability_index, ability, 0)
            };
            if announceable {
                actions.push(Action::ActivateCardAbility {
                    player,
                    object,
                    ability_index,
                });
            }
        }
    }

    /// `locked` is `nonmana_priority_locked(player)` for this enumeration:
    /// it removes casts but not land plays.
    fn priority_actions_for_object(
        &self,
        player: PlayerId,
        object: ObjectId,
        locked: bool,
        rules: &PlayerPlayRules,
        mut offer: impl FnMut(Action, u8, CastChoices),
    ) {
        // Preserve the original single-route Command. When routes overlap
        // for one face, each of its offers names its route, even if only one
        // survives the affordability check.
        for profile in self.state[object].cast_profiles(self.pool_morph_or_suspend) {
            let mut casts = self
                .permitted_priority_casts(player, object, profile, rules)
                .peekable();
            let Some(first) = casts.next() else {
                continue;
            };
            let overlapping = casts.peek().is_some();
            for cast in std::iter::once(first).chain(casts) {
                let route = overlapping.then_some(cast.route.unwrap_or(PlayRoute::Hand));
                let spell = cast.spell(&self.state[object]);
                let types = &spell.types;
                if types.is_land() {
                    if self.can_play_land(player, object, cast) {
                        offer(
                            Action::PlayLand {
                                profile,
                                player,
                                object,
                                route,
                            },
                            0,
                            cast,
                        );
                    }
                } else if types.is_castable()
                    && !locked
                    && (self.can_cast_sorceries(player)
                        || self.has_instant_timing(player, object, cast))
                {
                    if let Some(value) =
                        self.castable_mana_value(player, object, cast, &rules.cast_prohibitions)
                    {
                        offer(
                            Action::CastSpell {
                                profile,
                                player,
                                object,
                                route,
                            },
                            value,
                            cast,
                        );
                    }
                }
            }
        }
    }

    /// Mana charged by a legal cast at the given choices, or None when modes,
    /// targets or resources prevent it. Timing, zone permission and the
    /// player-wide `nonmana_priority_locked` are the caller's.
    pub(crate) fn castable_mana_value(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        prohibitions: &[CastProhibition],
    ) -> Option<u8> {
        if self.cast_source_prohibited(player, object) {
            return None;
        }
        if self.free_cast_offered(player, object, cast) {
            return self
                .free_cast_branch_cost(player, object, cast, prohibitions)
                .or_else(|| {
                    self.free_cast_branch_cost(
                        player,
                        object,
                        cast.without_mana_cost()?,
                        prohibitions,
                    )
                })
                .map(|cost| cost.mana_value);
        }
        if !prohibitions.is_empty() {
            self.check_cast_prohibitions(player, object, cast, prohibitions)
                .ok()?;
        }

        self.payable_cast_cost(player, object, cast)
            .or_else(|| {
                if self.restricted_spend_mana_value(player) == 0 {
                    return None;
                }
                self.nonzero_x_cost(player, object, cast, |cast| {
                    self.payable_cast_cost(player, object, cast)
                })
            })
            .map(|cost| cost.mana_value)
    }

    pub(crate) fn pending_choice_action_space(&self) -> Option<ActionSpace> {
        let choice = self.pending_choice.as_ref()?;
        match choice {
            PendingChoice::Pay { player, payment } => {
                Some(self.payment_action_space(*player, payment))
            }
            PendingChoice::ActivatedTarget(targeting) => {
                self.activation_target_action_space(targeting)
            }
            PendingChoice::SpellMode {
                player,
                object,
                cast,
                chosen_modes,
            } => {
                let super::modes::ModeSelection::Choose(actions) =
                    self.spell_mode_selection(*player, *object, *cast, chosen_modes)
                else {
                    return None;
                };
                Some(ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::Modal,
                    actions,
                    focus: vec![self.state[object].id],
                })
            }
            PendingChoice::AnnounceX {
                player,
                object,
                cast,
            } => Some(x_action_space(
                *player,
                self.legal_x_values(*player, *object, *cast, super::play::XAnnouncements::Menu)
                    .map(i32::from),
                vec![self.state[object].id],
            )),
            PendingChoice::ActivationX {
                player,
                source,
                ability_index,
                ability,
                ..
            } => Some(x_action_space(
                *player,
                self.legal_activation_x_values(*player, *source, *ability_index, ability),
                match *source {
                    ActivationSource::Permanent(permanent) => self.state.permanents[permanent]
                        .as_ref()
                        .map(|perm| vec![perm.id])
                        .unwrap_or_default(),
                    ActivationSource::Card(card) => vec![self.state[self.state.object_of(card)].id],
                },
            )),
            PendingChoice::AnnounceHybrid {
                player,
                object,
                cast,
            } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: self
                    .payable_hybrid_options(*player, *object, *cast)
                    .into_iter()
                    .enumerate()
                    .filter_map(|(mode, payable)| {
                        payable.then_some(Action::ChooseMode {
                            player: *player,
                            mode,
                        })
                    })
                    .collect(),
                focus: vec![self.state[object].id],
            }),
            PendingChoice::ActivationHybrid {
                player,
                source,
                ability_index,
                ability,
                x,
                hybrid,
                ..
            } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: self
                    .payable_activation_hybrid_options(
                        *player,
                        *source,
                        *ability_index,
                        ability,
                        *x,
                        *hybrid,
                    )
                    .into_iter()
                    .enumerate()
                    .filter_map(|(mode, payable)| {
                        payable.then_some(Action::ChooseMode {
                            player: *player,
                            mode,
                        })
                    })
                    .collect(),
                focus: match *source {
                    ActivationSource::Permanent(permanent) => self.state.permanents[permanent]
                        .as_ref()
                        .map(|perm| vec![perm.id])
                        .unwrap_or_default(),
                    ActivationSource::Card(card) => vec![self.state[self.state.object_of(card)].id],
                },
            }),
            PendingChoice::ActivationUnattach {
                player,
                source,
                options,
                ..
            } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: options
                    .iter()
                    .map(|&object| Action::SelectCard {
                        player: *player,
                        object,
                    })
                    .collect(),
                focus: match *source {
                    ActivationSource::Permanent(permanent) => self.state.permanents[permanent]
                        .as_ref()
                        .map(|perm| vec![perm.id])
                        .unwrap_or_default(),
                    ActivationSource::Card(card) => vec![self.state[self.state.object_of(card)].id],
                },
            }),
            PendingChoice::AdditionalCost {
                player,
                object,
                cast,
            } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: self
                    .spell_cost_options(*player, *object, *cast)
                    .into_iter()
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
                focus: vec![self.state[object].id],
            }),
            PendingChoice::HarmonizeTap {
                player,
                object,
                cast,
            } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::PayOrNot,
                actions: self
                    .harmonize_options(*player, *object, *cast)
                    .into_iter()
                    .map(|tap| match tap.creature() {
                        Some(object) => Action::SelectCard {
                            player: *player,
                            object,
                        },
                        None => Action::Decline { player: *player },
                    })
                    .collect(),
                focus: vec![self.state[*object].id],
            }),
            PendingChoice::FreeCastChoice { player, object, .. }
            | PendingChoice::CastCostChoice { player, object, .. } => Some(ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::PayOrNot,
                actions: vec![
                    Action::PayCost { player: *player },
                    Action::Decline { player: *player },
                ],
                focus: vec![self.state[object].id],
            }),
            PendingChoice::DivideAmount {
                player,
                slots,
                next,
                remaining,
                parent,
            } => {
                let rem_targets = (slots.len() - *next) as i32;
                let max_amt = (*remaining - (rem_targets - 1)).max(1);
                let focus = match parent.chosen().get(slots[*next]).copied() {
                    Some(Target::Permanent(id)) => self.state.permanents[id]
                        .as_ref()
                        .map(|perm| vec![perm.id])
                        .unwrap_or_default(),
                    Some(Target::StackSpell(obj) | Target::GraveyardCard(obj)) => {
                        vec![self.state[obj].id]
                    }
                    _ => Vec::new(),
                };
                Some(ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::Modal,
                    actions: (1..=max_amt)
                        .map(|amt| Action::ChooseMode {
                            player: *player,
                            mode: amt as usize,
                        })
                        .collect(),
                    focus,
                })
            }
            PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            } => self.spell_target_action_space(targeting, legal_targets),
        }
    }

    /// The offers for the cost component being paid. Every legal way to pay
    /// it is offered; an object whose choice would leave the rest of the
    /// cost unpayable is not.
    fn payment_action_space(&self, player: PlayerId, payment: &Payment) -> ActionSpace {
        let select = |objects: Vec<ObjectId>| -> Vec<Action> {
            objects
                .into_iter()
                .map(|object| Action::SelectCard { player, object })
                .collect()
        };
        let permanents = |ids: Vec<PermanentId>| -> Vec<ObjectId> {
            ids.into_iter()
                .filter_map(|id| self.state.permanents[id].as_ref())
                .map(|permanent| permanent.object)
                .collect()
        };
        let source_focus = || -> Vec<PublicId> {
            match &payment.operation {
                Operation::Activation {
                    source: ActivationSource::Permanent(permanent),
                    ..
                } => self.state.permanents[*permanent]
                    .as_ref()
                    .map(|perm| vec![perm.id])
                    .unwrap_or_default(),
                operation => self
                    .payment_source_object(operation)
                    .map(|object| vec![self.state[object].id])
                    .unwrap_or_default(),
            }
        };
        let (kind, actions, focus) = match &payment.owed[0] {
            CostComponent::TapPower {
                power, selected, ..
            } => {
                let mut actions = select(permanents(
                    self.crew_candidates(player, payment, *power, selected, None)
                        .into_iter()
                        .map(|(id, _)| id)
                        .collect(),
                ));
                if *power <= 0 {
                    actions.push(Action::PayCost { player });
                }
                (ActionSpaceKind::LookAndSelect, actions, Vec::new())
            }
            CostComponent::Tap(cost, toward) => (
                ActionSpaceKind::LookAndSelect,
                select(permanents(
                    self.tap_payment_choices(player, payment, cost, *toward),
                )),
                Vec::new(),
            ),
            CostComponent::Discard | CostComponent::DiscardMatching(_) => (
                ActionSpaceKind::Discard,
                select(self.announced_discard_candidates(player, payment)),
                Vec::new(),
            ),
            component @ (CostComponent::Exile { .. }
            | CostComponent::RemoveCounters {
                choosing_from: None,
                ..
            }
            | CostComponent::Behold { .. }
            | CostComponent::Blight(_)
            | CostComponent::Choose(_)
            | CostComponent::Unattach(_)
            | CostComponent::Reveal(_)) => (
                ActionSpaceKind::LookAndSelect,
                select(self.announced_cost_objects(player, payment, component)),
                source_focus(),
            ),
            CostComponent::BeholdChosenType { .. } => (
                ActionSpaceKind::Modal,
                (0..self.behold_type_option_count())
                    .map(|mode| Action::ChooseMode { player, mode })
                    .collect(),
                source_focus(),
            ),
            CostComponent::AnyOf(branches) => {
                let source = self.payment_source_object(&payment.operation);
                let frame = self.cost_frame(player, source);
                (
                    ActionSpaceKind::Modal,
                    branches
                        .iter()
                        .enumerate()
                        .filter(|(_, branch)| {
                            branch.iter().all(|cost| {
                                self.can_pay_component(
                                    player,
                                    source,
                                    &frame,
                                    cost,
                                    &payment.receipt,
                                )
                            })
                        })
                        .map(|(mode, _)| Action::ChooseMode { player, mode })
                        .collect(),
                    source_focus(),
                )
            }
            CostComponent::ExileFromHand(_) => (
                ActionSpaceKind::LookAndSelect,
                select(self.exile_payment_objects(player, payment)),
                Vec::new(),
            ),
            CostComponent::ExileFromGraveyard { .. } => (
                ActionSpaceKind::LookAndSelect,
                select(self.graveyard_exile_objects(player, payment)),
                Vec::new(),
            ),
            CostComponent::ExileFromGraveyardSymbols {
                min_symbols,
                symbols,
                ..
            } => {
                let mut actions = select(self.graveyard_exile_objects(player, payment));
                if *symbols >= *min_symbols {
                    actions.push(Action::PayCost { player });
                }
                (ActionSpaceKind::LookAndSelect, actions, Vec::new())
            }
            CostComponent::Forage { .. } => (
                ActionSpaceKind::LookAndSelect,
                select(self.forage_objects(player, payment)),
                Vec::new(),
            ),
            component @ (CostComponent::Sacrifice(..) | CostComponent::ReturnToHand(..)) => (
                ActionSpaceKind::LookAndSelect,
                select(self.announced_cost_objects(player, payment, component)),
                Vec::new(),
            ),
            CostComponent::Mana { .. } => {
                let actions = self.take_announced_mana_actions(player, payment);
                if payment.waterbends() {
                    (ActionSpaceKind::Waterbend, actions, source_focus())
                } else {
                    (ActionSpaceKind::PayOrNot, actions, Vec::new())
                }
            }
            // Each mode is a kind of counter on the creature chosen
            // (its `CounterKind` index), so the creature is the focus.
            CostComponent::RemoveCounters {
                kind,
                choosing_from: Some(object),
                ..
            } => (
                ActionSpaceKind::Modal,
                self.removable_kinds(*object, *kind)
                    .map(|kind| Action::ChooseMode {
                        player,
                        mode: kind as usize,
                    })
                    .collect(),
                vec![self.state[*object].id],
            ),
            // The offers are about the permanent just tapped, so it is the
            // focus; each mode names its payment (`TapPayment::mode`).
            CostComponent::TapPays { tapped, options } => (
                ActionSpaceKind::Modal,
                options
                    .iter()
                    .map(|paid| Action::ChooseMode {
                        player,
                        mode: paid.mode(),
                    })
                    .collect(),
                vec![self.state[*tapped].id],
            ),
            CostComponent::Life(_)
            | CostComponent::LifeForMana(_)
            | CostComponent::RemoveSourceCounters(..)
            | CostComponent::AddCounters(..)
            | CostComponent::GetCounters(..)
            | CostComponent::DiscardAtRandom
            | CostComponent::DiscardHand
            | CostComponent::Loyalty(_)
            | CostComponent::Source(_)
            | CostComponent::ExileGrantor(_)
            | CostComponent::TapGrantor(_) => {
                unreachable!("paid as the payment completes, after its mana")
            }
        };
        ActionSpace {
            player: Some(player),
            kind,
            actions,
            focus,
        }
    }

    /// Narrow untrusted action ids at card-only entry points.
    fn chosen_card(&self, object: ObjectId) -> Result<CardId, AgentError> {
        self.state
            .card_of(object)
            .ok_or_else(|| AgentError("choice must name a card".into()))
    }

    pub(crate) fn execute_action(&mut self, action: &Action) -> Result<(), AgentError> {
        self.clear_staged_announced_actions();
        // What came before this action is a whole state (turn-based
        // actions, the last resolution); so is what the action leaves.
        self.presentation_cut();
        if self.state.opening().is_some() {
            self.choose_opening(action)?;
            self.presentation_cut();
            return Ok(());
        }
        self.dispatch_action(action)?;
        self.write_announced_choices()?;
        self.refresh_visible_cards();
        self.presentation_cut();
        Ok(())
    }

    fn dispatch_action(&mut self, action: &Action) -> Result<(), AgentError> {
        match action {
            Action::ChooseTrigger { player, trigger_id } => {
                self.choose_trigger(*player, *trigger_id)
            }
            Action::PlayLand { .. } if self.state.suspended_decision.is_some() => {
                self.execute_decision_action(action)
            }
            Action::PlayLand {
                profile,
                player,
                object,
                route,
            } => self.play_land(*player, self.chosen_card(*object)?, *route, *profile),
            Action::CastSpell { .. } if self.state.suspended_decision.is_some() => {
                self.execute_decision_action(action)
            }
            Action::CastSpell {
                player,
                object,
                route,
                profile,
            } => self.cast_spell_action(*player, *object, *route, *profile),
            Action::ActivateAbility {
                player,
                permanent,
                ability_index,
            } => {
                if self.state.suspended_decision.is_some()
                    || matches!(self.paying(), Some((_, _, CostComponent::Mana { .. })))
                {
                    self.activate_mana_ability(*player, *permanent, *ability_index)
                } else {
                    self.activate_ability_action(*player, *permanent, *ability_index)
                }
            }
            Action::ActivateCardAbility {
                player,
                object,
                ability_index,
            } => self.activate_card_ability_action(*player, *object, *ability_index),
            Action::TurnFaceUp { player, object } => {
                use super::decision::{
                    Decision, EffectFrame, FrameCompletion, SuspendedResolution,
                };
                use super::payment::PaymentProgress;
                let permanent = self
                    .lookup_current_permanent(*object)
                    .map_err(|_| AgentError("face-down permanent has departed".into()))?;
                if self.state.priority.holder != *player
                    || self.state.permanents[permanent]
                        .as_ref()
                        .unwrap()
                        .controller
                        != *player
                {
                    return Err(AgentError("its controller must have priority".into()));
                }
                let cost = self
                    .turn_up_cost(*object)
                    .ok_or_else(|| AgentError("no turn-up cost".into()))?;
                self.announce(super::knowledge::Announcement::TurnFaceUp, |game| {
                    let mut frame = EffectFrame::new(*player, Vec::new());
                    frame.bind_source(Some(*object), Some(*object));
                    frame.completion = FrameCompletion::TurnFaceUp(*object);
                    let mut payment = PaymentProgress::new(*player, vec![cost], vec![], vec![]);
                    payment.committed = true;
                    *game.state.suspended_decision_mut() = Some(SuspendedResolution {
                        frame,
                        decision: Decision::Payment(payment),
                    });
                    Ok(())
                })
            }
            Action::Suspend { player, object } => self.suspend(*player, self.chosen_card(*object)?),
            Action::Foretell { player, object } => {
                if self.state.priority.holder != *player {
                    return Err(AgentError("player does not have priority".to_string()));
                }
                self.foretell(*player, self.chosen_card(*object)?)
            }
            Action::ChooseTarget { player, target } => {
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::ChooseTargets { .. } | PendingChoice::ActivatedTarget(_))
                ) {
                    self.announcement_target_action(*player, Some(*target))
                } else if self.placing_trigger().is_some() {
                    self.trigger_target_action(*player, Some(*target))
                } else if self.state.suspended_decision.is_some() {
                    self.execute_decision_action(action)
                } else {
                    Err(AgentError("no pending target choice".to_string()))
                }
            }
            Action::PassPriority { player } => {
                if self.state.priority.holder != *player {
                    return Err(AgentError("player does not have priority".to_string()));
                }
                self.presentation_passed(*player);
                self.pass_priority(*player);
                Ok(())
            }
            Action::DeclareAttacker {
                permanent, attack, ..
            } => self.declare_attacker(*permanent, *attack),
            Action::DeclareBlocker {
                blocker, attacker, ..
            } => self.declare_blocker(*blocker, *attacker),
            Action::ChooseMode { player, mode }
                if self.state.suspended_decision.is_none()
                    && self.pending_choice.is_none()
                    && self
                        .state
                        .trigger_placement
                        .as_ref()
                        .is_some_and(|p| p.placing.is_some()) =>
            {
                self.choose_trigger_mode(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if self.state.suspended_decision.is_none()
                    && matches!(self.paying(), Some((_, _, CostComponent::Mana { .. }))) =>
            {
                self.announced_life_payment_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if self.state.suspended_decision.is_none()
                    && matches!(self.paying(), Some((_, _, CostComponent::TapPays { .. }))) =>
            {
                self.tap_pays_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if self.state.suspended_decision.is_none()
                    && matches!(
                        self.paying(),
                        Some((_, _, CostComponent::RemoveCounters { .. }))
                    ) =>
            {
                self.remove_counter_kind_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(
                    self.paying(),
                    Some((_, _, CostComponent::BeholdChosenType { .. }))
                ) && self.state.suspended_decision.is_none() =>
            {
                self.choose_behold_type(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(self.paying(), Some((_, _, CostComponent::AnyOf(_))))
                    && self.state.suspended_decision.is_none() =>
            {
                self.choose_announced_payment_branch(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::AnnounceHybrid { .. })
                ) =>
            {
                self.announce_hybrid_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::ActivationHybrid { .. })
                ) =>
            {
                self.announce_activation_hybrid_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::AdditionalCost { .. })
                ) =>
            {
                self.choose_spell_cost(*player, *mode)
            }
            Action::ChooseMode { .. } | Action::Decline { .. }
                if matches!(self.pending_choice, Some(PendingChoice::SpellMode { .. })) =>
            {
                self.spell_mode_action(action)
            }
            Action::ChooseMode { player, mode }
                if matches!(self.pending_choice, Some(PendingChoice::AnnounceX { .. })) =>
            {
                self.announce_x_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(self.pending_choice, Some(PendingChoice::ActivationX { .. })) =>
            {
                self.choose_activation_x_action(*player, *mode)
            }
            Action::ChooseMode { player, mode }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::DivideAmount { .. })
                ) =>
            {
                self.choose_division_amount(*player, *mode)
            }
            Action::SelectCard { player, object }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::ActivationUnattach { .. })
                ) =>
            {
                self.announce_activation_unattach_action(*player, *object)
            }
            Action::SelectCard { player, object }
                if matches!(
                    self.pending_choice,
                    Some(PendingChoice::HarmonizeTap { .. })
                ) =>
            {
                self.harmonize_tap_action(*player, Some(*object))
            }
            Action::SelectCard { player, object }
                if self.state.suspended_decision.is_none() && self.paying().is_some() =>
            {
                self.pay_with_object(*player, *object)
            }
            Action::ScryCard { .. }
            | Action::SelectCard { .. }
            | Action::ChooseMode { .. }
            | Action::LearnDiscard { .. }
            | Action::LearnTakeLesson { .. } => self.execute_decision_action(action),
            Action::Decline { player } => {
                if self.state.suspended_decision.is_some() {
                    return self.execute_decision_action(action);
                }
                match self.pending_choice {
                    Some(
                        PendingChoice::ActivatedTarget(_) | PendingChoice::ChooseTargets { .. },
                    ) => self.announcement_target_action(*player, None),
                    Some(PendingChoice::FreeCastChoice { .. }) => {
                        self.free_cast_choice_action(*player, false)
                    }
                    Some(PendingChoice::CastCostChoice { .. }) => {
                        self.cast_cost_choice_action(*player, false)
                    }
                    Some(PendingChoice::HarmonizeTap { .. }) => {
                        self.harmonize_tap_action(*player, None)
                    }
                    None if self.placing_trigger().is_some() => {
                        self.decline_trigger_target(*player)
                    }
                    _ => Err(AgentError("nothing to decline".to_string())),
                }
            }
            Action::PayCost { player } => {
                if self.state.suspended_decision.is_some() {
                    return self.execute_decision_action(action);
                }
                match self.pending_choice {
                    Some(PendingChoice::FreeCastChoice { .. }) => {
                        self.free_cast_choice_action(*player, true)
                    }
                    Some(PendingChoice::CastCostChoice { .. }) => {
                        self.cast_cost_choice_action(*player, true)
                    }
                    Some(PendingChoice::Pay { .. }) => self.pay_cost_action(*player),
                    _ => Err(AgentError("no cost payment is pending".to_string())),
                }
            }
            Action::WaterbendTap { player, permanent } => {
                if self.state.suspended_decision.is_some() {
                    return self.execute_decision_action(action);
                }
                self.help_tap_action(*player, *permanent)
            }
            Action::TapForMana { player, permanent } => {
                self.tap_for_mana_action(*player, *permanent)
            }
        }
    }
}

/// Announcing X offers each payable value as a `ChooseMode` whose mode is X.
fn x_action_space(
    player: PlayerId,
    values: impl IntoIterator<Item = i32>,
    focus: Vec<PublicId>,
) -> ActionSpace {
    ActionSpace {
        player: Some(player),
        kind: ActionSpaceKind::Modal,
        actions: values
            .into_iter()
            .map(|x| Action::ChooseMode {
                player,
                mode: x as usize,
            })
            .collect(),
        focus,
    }
}

/// What a direct tap pays, as "{W} or {1} (convoke)", or "{1} (convoke)
/// or {1} (waterbend)" when its reasons differ.
fn tap_payments_text(options: &[TapPayment]) -> String {
    let mut text = String::new();
    for (index, paid) in options.iter().enumerate() {
        if index > 0 {
            text.push_str(" or ");
        }
        text.push_str(&paid.pip.symbol());
        if options
            .get(index + 1)
            .is_none_or(|next| next.toward != paid.toward)
        {
            text.push_str(&format!(" ({})", toward_keyword(paid.toward)));
        }
    }
    text
}

/// The keyword a direct tap pays by.
fn toward_keyword(toward: Toward) -> &'static str {
    match toward {
        Toward::Convoke => "convoke",
        Toward::Improvise => "improvise",
        _ => "waterbend",
    }
}

/// The word a `ChooseObject` action starts with: what the instruction does
/// to the chosen permanent.
fn choice_verb(effect: &Effect) -> &'static str {
    match effect {
        Effect::Sacrifice { .. } => "Sacrifice",
        Effect::Prepare { .. } => "Prepare",
        Effect::Unprepare { .. } => "Unprepare",
        Effect::Harness { .. } => "Harness",
        Effect::Suspect { .. } => "Suspect",
        Effect::Connive { .. } => "Connive",
        Effect::Tap { .. } => "Tap",
        Effect::Untap { .. } => "Untap",
        Effect::Unattach { .. } => "Unattach",
        Effect::Destroy { .. } => "Destroy",
        Effect::Move {
            to: ZoneType::Exile,
            ..
        } => "Exile",
        Effect::Move {
            to: ZoneType::Hand, ..
        } => "Return",
        _ => "Choose",
    }
}

/// A face-down spell shows no name, so its offer names the card its caster
/// is casting.
fn face_down_label(card: &PrintedCharacteristics) -> String {
    format!("Cast {} face down for {{3}}", card.name)
}

/// A cast with changed text keeps the card's name (CR 702.96a, 702.148a), so
/// its offer names the cost that selects that text.
fn text_swap_label(profile: SpellProfile, face: &PrintedCharacteristics) -> String {
    if let SpellProfile::Swapped(keyword) = profile {
        if let Some(cost) = face.text_swap_cost(keyword) {
            return format!(
                " for its {} cost {}",
                keyword.word(),
                cost_description(cost)
            );
        }
    }
    String::new()
}

#[cfg(test)]
mod identity_tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{search_state::witness, state::player::PlayerConfig};

    #[test]
    fn priority_preserves_graveyard_routes_and_card_activation_order() {
        use crate::{
            flow::cast_permission::PlayGrant,
            state::{
                card::{ActivatedAbilityDefinition, StaticAbility},
                permission::{PlayDuration, PlayTerms, StaticPlay},
            },
        };
        let deck = BTreeMap::from([("Mountain".into(), 40)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck.clone()),
                PlayerConfig::new("b", deck),
            ],
            490,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.scenario_clear_hand(player);
        game.scenario_force_card_in_hand(player, "Mountain")
            .unwrap();
        let hand = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let [self_play, granted, dead] = [(); 3].map(|()| {
            let object = game.state.zones.zone_objects(ZoneType::Library, player)[0];
            game.move_object(object, ZoneType::Graveyard)
        });
        let terms = PlayTerms {
            play_lands: true,
            ..Default::default()
        };
        game.state[self_play].statics = vec![StaticAbility::PlayPermission(
            StaticPlay::new(PlayScope::ThisCard(ZoneType::Graveyard), terms.clone()).into(),
        )];
        for (object, zone) in [
            (hand, ActivationZone::Hand),
            (granted, ActivationZone::Graveyard),
            (dead, ActivationZone::Hand),
        ] {
            game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
                zone,
                ..Default::default()
            }];
        }

        let play = |object| Action::PlayLand {
            player,
            object,
            profile: SpellProfile::Front,
            route: None,
        };
        let activate = |object| Action::ActivateCardAbility {
            player,
            object,
            ability_index: 0,
        };
        let actions = |game: &Game| game.compute_player_actions(player);
        assert_eq!(
            actions(&game),
            [
                play(hand),
                play(self_play),
                activate(hand),
                activate(granted),
                Action::PassPriority { player }
            ]
        );
        game.state.cast_permissions.grant(PlayGrant::new(
            granted,
            player,
            PlayDuration::ThisTurn,
            terms,
        ));
        assert_eq!(
            actions(&game),
            [
                play(hand),
                play(self_play),
                play(granted),
                activate(hand),
                activate(granted),
                Action::PassPriority { player }
            ]
        );
    }

    #[test]
    fn stale_card_action_cannot_follow_a_card_back_to_hand() {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", BTreeMap::from([("Mountain".into(), 40)])),
                PlayerConfig::new("p1", BTreeMap::from([("Island".into(), 40)])),
            ],
            400_715,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        let old = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let card = game.state.card_of(old).unwrap();
        let exiled = game.move_object(old, ZoneType::Exile);
        let returned = game.move_object(exiled, ZoneType::Hand);
        let before = witness(&game);
        assert!(game
            .execute_action(&Action::PlayLand {
                player,
                object: old,
                route: None,
                profile: crate::state::card::SpellProfile::Front,
            })
            .is_err());
        assert_eq!(witness(&game), before);
        assert_eq!(game.chosen_card(returned).unwrap(), card);
        assert!(game
            .execute_action(&Action::PlayLand {
                player,
                object: returned,
                route: None,
                profile: crate::state::card::SpellProfile::Front,
            })
            .is_ok());
        assert_eq!(
            game.state.zones.zone_of(game.state.object_of(card)),
            Some(ZoneType::Battlefield)
        );
    }

    /// A land play, like a cast, needs priority and no pending choice.
    #[test]
    fn play_land_requires_priority_and_no_pending_choice() {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", BTreeMap::from([("Mountain".into(), 40)])),
                PlayerConfig::new("p1", BTreeMap::from([("Island".into(), 40)])),
            ],
            3_051,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        let land = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let play = Action::PlayLand {
            player,
            object: land,
            route: None,
            profile: crate::state::card::SpellProfile::Front,
        };
        let before = witness(&game);
        game.state.priority.holder = PlayerId(1 - player.0);
        assert!(game.execute_action(&play).is_err());
        game.state.priority.holder = player;
        game.pending_choice = Some(PendingChoice::AnnounceX {
            player,
            object: land,
            cast: Default::default(),
        });
        assert!(game.execute_action(&play).is_err());
        game.pending_choice = None;
        assert_eq!(witness(&game), before);
        assert!(game.execute_action(&play).is_ok());
    }

    #[test]
    fn play_land_at_instant_timing_with_printed_or_granted_flash() {
        use crate::{
            flow::cast_permission::PlayGrant,
            state::{
                card::Keyword,
                permission::{PlayDuration, PlayTerms},
            },
        };

        let deck = BTreeMap::from([("Mountain".into(), 40)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            7028,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = crate::flow::turn::PhaseKind::Ending as usize;
        game.state.turn.current_step = 0;
        let hand = game.state.zones.zone_objects(ZoneType::Hand, player);
        let (printed, granted, plain) = (hand[0], hand[1], hand[2]);
        game.state[printed].keywords.insert(Keyword::Flash);
        let granted = game.move_object(granted, ZoneType::Exile);
        game.state.cast_permissions.grant(PlayGrant::new(
            granted,
            player,
            PlayDuration::ThisTurn,
            PlayTerms {
                play_lands: true,
                flash: true,
                ..Default::default()
            },
        ));
        let play = |object| Action::PlayLand {
            player,
            object,
            profile: SpellProfile::Front,
            route: None,
        };

        let actions = game.compute_player_actions(player);
        assert!(!actions.contains(&play(plain)));
        assert_eq!(
            game.execute_action(&play(plain)).unwrap_err().0,
            "cannot play land now"
        );
        for land in [printed, granted] {
            assert!(actions.contains(&play(land)));
            let mut branch = game.clone();
            let card = branch.state.card_of(land).unwrap();
            branch.execute_action(&play(land)).unwrap();
            assert_eq!(
                branch.state.zones.zone_of(branch.state.object_of(card)),
                Some(ZoneType::Battlefield)
            );
            assert!(branch.stack_is_empty());
            assert_eq!(branch.state.turn.lands_played, 1);
        }

        game.state.turn.active_player = PlayerId(1 - player.0);
        let actions = game.compute_player_actions(player);
        for land in [printed, granted] {
            assert!(!actions.contains(&play(land)));
            assert_eq!(
                game.execute_action(&play(land)).unwrap_err().0,
                "cannot play land now"
            );
        }
    }

    /// Airbend's grant is "you may cast" (CR 701.65a), and a land can't be
    /// cast (CR 305.9): an airbent land is never played, even by a Command
    /// naming its grant.
    #[test]
    fn an_airbent_land_cannot_be_played() {
        use crate::{flow::cast_permission::PlayRoute, state::card::SpellProfile};
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", BTreeMap::from([("Mountain".into(), 40)])),
                PlayerConfig::new("p1", BTreeMap::from([("Island".into(), 40)])),
            ],
            70_165,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.scenario_clear_hand(player);
        let permanent = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let mountain = game.state.permanents[permanent].as_ref().unwrap().object;
        let arrival = game.move_object(mountain, ZoneType::Exile);
        game.grant_airbend_cast(arrival);
        let exiled = game.state.zones.zone_objects(ZoneType::Exile, player)[0];
        assert!(game
            .play_grants_on(exiled)
            .any(|(_, caster)| caster == player));
        game.scenario_refresh_priority().unwrap();
        assert!(!game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .any(|action| matches!(action, Action::PlayLand { .. })));
        let before = witness(&game);
        for route in [None, Some(PlayRoute::Grant(0))] {
            assert!(game
                .execute_action(&Action::PlayLand {
                    player,
                    object: exiled,
                    route,
                    profile: SpellProfile::Front,
                })
                .is_err());
            assert_eq!(witness(&game), before);
        }
    }

    /// Commands come from offers, but the executor still owns the
    /// face-vs-route rules: a land face is never cast or played for free,
    /// and a spell face is never played as a land.
    #[test]
    fn play_land_rejects_a_spell_face_and_a_free_route() {
        use crate::{flow::cast_permission::PlayRoute, state::card::SpellProfile};
        let deck = BTreeMap::from([
            ("Island".into(), 30),
            ("Tidal Errand".into(), 4),
            ("Kelp Hollow".into(), 4),
            ("Omniscience".into(), 2),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            419,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.scenario_clear_hand(player);
        game.scenario_force_battlefield(player, "Omniscience", true)
            .unwrap();
        for name in ["Tidal Errand", "Kelp Hollow"] {
            game.scenario_force_card_in_hand(player, name).unwrap();
        }
        let in_hand = |game: &Game, name: &str| {
            *game
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .iter()
                .find(|object| game.state[**object].name == name)
                .unwrap()
        };
        let errand = in_hand(&game, "Tidal Errand");
        let hollow = in_hand(&game, "Kelp Hollow");
        let source = game
            .iter_battlefield_permanents(player)
            .find(|id| game.state[game.live_permanent(*id).object].name == "Omniscience")
            .unwrap();
        let permanent = game.live_permanent(source);
        let free = PlayRoute::Static {
            source: permanent.object,
            permanent_id: permanent.id,
            slot: 0,
            kind: None,
        };
        let before = witness(&game);
        for (object, profile, route) in [
            (errand, SpellProfile::Front, Some(PlayRoute::Hand)),
            (errand, SpellProfile::BackFace, Some(free)),
            (hollow, SpellProfile::Front, Some(free)),
            (hollow, SpellProfile::BackFace, Some(PlayRoute::Hand)),
            (hollow, SpellProfile::Adventure, Some(PlayRoute::Hand)),
        ] {
            assert!(
                game.execute_action(&Action::PlayLand {
                    profile,
                    player,
                    object,
                    route
                })
                .is_err(),
                "{profile:?} via {route:?}"
            );
            assert_eq!(witness(&game), before);
        }
        let card = game.state.card_of(errand).unwrap();
        assert!(game
            .execute_action(&Action::PlayLand {
                profile: SpellProfile::BackFace,
                player,
                object: errand,
                route: Some(PlayRoute::Hand),
            })
            .is_ok());
        assert!(game.state[game.state.object_of(card)].is_transformed());
    }

    /// A resolution cast (CR 608.2g) is authorized by the resolving
    /// instruction alone: an Adventure offered by a resolving effect never
    /// names the airbend grant the same exiled card holds at priority.
    #[test]
    fn a_resolution_cast_never_inherits_a_priority_route() {
        use crate::{
            agent::observation::Observation,
            flow::decision::{CastOffer, Decision, EffectFrame, OfferedCards, SuspendedResolution},
            state::card::SpellProfile,
        };
        let deck = BTreeMap::from([
            ("Plains".into(), 36),
            ("Bofur, Reliable Guardian".into(), 4),
        ]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            6_082,
            false,
        );
        game.keep_opening_hands();
        let player = game.active_player();
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.scenario_clear_hand(player);
        let target = game
            .scenario_force_battlefield(player, "Bofur, Reliable Guardian", true)
            .unwrap();
        let bofur = game
            .scenario_force_battlefield(player, "Bofur, Reliable Guardian", true)
            .unwrap();
        let bofur = game.state.permanents[bofur].as_ref().unwrap().object;
        let arrival = game.move_object(bofur, ZoneType::Exile);
        game.grant_airbend_cast(arrival);
        let exiled = game.state.zones.zone_objects(ZoneType::Exile, player)[0];
        assert!(game
            .play_grants_on(exiled)
            .any(|(_, caster)| caster == player));
        let cast = Action::CastSpell {
            player,
            object: exiled,
            route: None,
            profile: SpellProfile::Adventure,
        };
        game.state.suspended_decision = Some(SuspendedResolution {
            frame: EffectFrame::new(player, vec![]),
            decision: Decision::CastDuringResolution {
                player,
                spends: None,
                offer: CastOffer {
                    cost: PlayCost::WithoutPayingManaCost,
                    remaining: None,
                    ..CastOffer::new(OfferedCards::Objects(vec![exiled]))
                },
            },
        });
        let space = game.suspended_decision_action_space().unwrap();
        assert!(space.actions.contains(&cast));
        game.publish_action_space(space);
        assert_eq!(game.resolved_play_route(&cast), None);
        let observation = Observation::for_player(&game, player);
        let option = observation
            .action_space
            .actions
            .iter()
            .find(|option| option.description.as_deref() == Some("Cast Concerted Care"))
            .expect("the resolution offer names only its face");
        assert_eq!(option.play_route, None);
        assert_eq!(option.route_mana_value, None);
        assert_eq!(option.quota_type, None);
        let forged = Action::CastSpell {
            player,
            object: exiled,
            route: Some(crate::flow::cast_permission::PlayRoute::Grant(0)),
            profile: SpellProfile::Adventure,
        };
        assert_eq!(game.resolved_play_route(&forged), None);
        assert!(game.execute_decision_action(&forged).is_err());
        assert!(game.state.suspended_decision.is_some());
        let index = |game: &Game, action: &Action| {
            game.action_space()
                .unwrap()
                .actions
                .iter()
                .position(|offered| offered == action)
                .unwrap()
        };
        game.step(index(&game, &cast)).unwrap();
        // Concerted Care's only legal target is the Bofur on the battlefield.
        if game.state.stack_objects.is_empty() {
            let choose = Action::ChooseTarget {
                player,
                target: crate::state::game_object::Target::Permanent(target),
            };
            game.step(index(&game, &choose)).unwrap();
        }
        let Some(crate::state::stack_object::StackObject::Spell(spell)) =
            game.state.stack_objects.last()
        else {
            panic!("the resolution cast puts Concerted Care on the stack");
        };
        assert_eq!(spell.profile, SpellProfile::Adventure);
        assert!(game.play_grants_on(spell.object).next().is_none());
    }

    /// A resolving mode that creates one token reads "Create a"; one that
    /// creates several keeps its count. Either keeps how the token enters.
    #[test]
    fn a_mode_creating_tokens_names_its_count() {
        use crate::flow::decision::{EffectFrame, SuspendedResolution};

        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", BTreeMap::from([("Mountain".into(), 40)])),
                PlayerConfig::new("p1", BTreeMap::from([("Island".into(), 40)])),
            ],
            1114,
            false,
        );
        game.keep_opening_hands();
        let player = PlayerId(0);
        *game.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame: EffectFrame::new(player, vec![]),
            decision: Decision::ChooseOption {
                player,
                options: vec![
                    vec![Effect::create_tokens("token.goblin_1_1_r", 1)],
                    vec![Effect::create_tokens("token.goblin_1_1_r", 2)],
                    vec![Effect::CreateToken {
                        token: "token.goblin_1_1_r".into(),
                        count: EffectValue::Fixed(1),
                        tapped_and_attacking: false,
                        tapped: true,
                        base_pt: None,
                        attach_to: None,
                    }],
                    vec![Effect::CreateToken {
                        token: "token.goblin_1_1_r".into(),
                        count: EffectValue::Fixed(1),
                        tapped_and_attacking: true,
                        tapped: false,
                        base_pt: None,
                        attach_to: None,
                    }],
                    vec![Effect::create_tokens("token.food", 1)],
                ],
            },
        });
        assert_eq!(
            game.mode_description(0).as_deref(),
            Some("Create a Goblin token")
        );
        assert_eq!(
            game.mode_description(1).as_deref(),
            Some("Create 2 Goblin tokens")
        );
        assert_eq!(
            game.mode_description(2).as_deref(),
            Some("Create a tapped Goblin token")
        );
        assert_eq!(
            game.mode_description(3).as_deref(),
            Some("Create a Goblin token tapped and attacking")
        );
        assert_eq!(
            game.mode_description(4).as_deref(),
            Some("Create a Food token")
        );
    }
}
