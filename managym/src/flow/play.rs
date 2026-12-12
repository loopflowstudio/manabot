// play.rs
// Spell casting, land plays, and activated abilities.
//
// Casting is a staged pipeline driven by `PendingChoice`:
//   free cast -> X (if any) -> optional and hybrid costs -> modes -> targets
//   per clause -> payment.
// Activations announce X (if any) and choose targets, then pay. Both
// pipelines end in `PendingChoice::Pay`; every cost, crew and waterbend
// included, is a component of that payment (`flow/payment.rs`).
// Activations name an `ActivationSource`: a permanent, or a card whose
// ability functions from its owner's hand or graveyard (cycling, "return
// this card from your graveyard").

use super::history_reads::PlayerHistoryFact;
use crate::state::ability::AbilityKey;
use crate::state::card::{EntryScope, ManaPaymentAssist, ReplacementEffect};
use crate::state::stack_object::TargetAnswers;
use std::{borrow::Cow, collections::HashSet, ops::RangeInclusive, sync::Arc};

use crate::{
    agent::action::{Action, AgentError},
    cards::tokens::public_activation,
    flow::{
        cast_permission::{PlayPermission, PlayRoute},
        decision::{CastOffer, EffectFrame, FrameCompletion},
        event::GameEvent,
        game::{
            ActivatedTargeting, ActivationSource, CastAlternative, CastChoiceStep, CastChoices,
            CastOrigin, DivisionParent, Game, HarmonizeTap, HybridAnnouncement, OfferedMana,
            PendingChoice, SpellTargeting,
        },
        knowledge::Announcement,
        mana::PaymentModel,
        modes::ModeSelection,
        payment::{
            forage_food_cost, CostComponent, CostPermissionContext, GraveyardExile, Help,
            Operation, Payment, TappedReturn, FORAGE_CARDS,
        },
        proposed_event::{EntryFace, EventBinding, LibraryDeparture, ZoneEntry},
        statics::{Asker, CastProhibition, PlayerPlayRules},
        turn::{PhaseKind, StepKind},
    },
    state::{
        ability::{Effect, EffectValue, Modes, PaymentCost, TargetRequirement, TurnOccurrence},
        card::{
            ActivatedAbilityDefinition, ActivationZone, AdditionalCost, AlternativeCost, CardType,
            EffectiveActivation, Keyword, PrintedCharacteristics, SpellProfile, StaticAbility,
        },
        effect::{CopyException, Modification},
        game_object::{
            AbilitySource, CardId, Object, ObjectId, PermanentId, PlayerId, Target, Timestamp,
        },
        mana::{Color, ManaCost, ManaSpending, SpellSnapshot, SpendingContext, SpendingObject},
        payment::{How, PaymentReceipt, Toward},
        permanent::{ActivationLimits, CounterKind, Permanent},
        permission::{
            LeaveStack, PlayCost, PlayFace, PlayKeyword, PlayLimit, PlayScope, PlayTerms,
        },
        predicate::CardPredicate,
        stack_object::{ActivatedAbilityOnStack, SpellOnStack},
        zone::ZoneType,
    },
};

fn single_mode_pending(rule: &Modes, chosen: &[usize]) -> bool {
    chosen.is_empty() && rule.up_to.is_none() && rule.when_kicked.is_none()
}

/// A mode's place in [`CastChoices::priced_modes`].
fn mode_bit(mode: usize) -> u8 {
    1 << mode
}

/// Another alternative cost may still be chosen (CR 118.9a). Replacing a
/// printed X fixes it at zero, so a cast with X announced cannot switch.
fn permits_alternative_cost(cast: CastChoices, spell: &PrintedCharacteristics) -> bool {
    cast.alternative.is_none()
        && !(cast.x > 0 && spell.mana_cost.as_ref().is_some_and(|cost| cost.x > 0))
}

enum SettledChoice {
    Fixed(CastChoices),
    /// Ask the caster about `step`.
    Ask {
        cast: CastChoices,
        step: CastChoiceStep,
    },
}

/// One instance of casualty on a spell being cast (CR 702.153a).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CasualtyInstance {
    /// The object whose static grants it.
    pub source: ObjectId,
    pub power: u8,
}

impl CasualtyInstance {
    pub(crate) fn cost(self) -> crate::state::card::SacrificeCost {
        crate::state::card::SacrificeCost {
            count: 1,
            predicate: CardPredicate {
                min_power: Some(i32::from(self.power)),
                ..CardPredicate::card_type(CardType::Creature)
            },
            another: false,
            attached_to_source: false,
        }
    }
}

/// The cost a pending cast cost choice asks about.
#[derive(Clone, Copy)]
pub(crate) enum CastCostPrompt<'a> {
    Alternative(&'a AlternativeCost),
    Additional(&'a AdditionalCost),
    Casualty(CasualtyInstance),
    /// One more instance of conspire (CR 702.78a).
    Conspire,
}

/// The parts of one offered cast that an unlimited permission can change.
/// Include any non-mana part of a new `PlayCost` variant in this signature.
#[derive(PartialEq, Eq)]
struct RouteCast {
    price: CastPrice,
    instant_timing: bool,
    alternative_cost: bool,
    flash_surcharge: bool,
}

/// The terms fixed by a priority offer before X, optional costs, or targets.
/// Route comparison omits costs common to the printing.
#[derive(PartialEq, Eq)]
pub(crate) struct CastPrice {
    pub mana: Option<ManaCost>,
    pub additional: Vec<crate::state::ability::PaymentCost>,
    pub spending: Option<ManaSpending>,
    pub waterbend: bool,
    pub leave_stack: LeaveStack,
    pub enters_with: Option<CounterKind>,
    pub warped: bool,
    pub cost_increase: Option<ManaCost>,
    /// Harmonize shares flashback's exit replacement but not its name or its
    /// creature tap (CR 702.180a), so equal prices stay two routes.
    pub harmonize: bool,
}

/// Equal prefixes price alike even when different pip choices produced them.
pub(super) fn find_payable_hybrid(
    cost: &ManaCost,
    announce_pairs: bool,
    prefix: HybridAnnouncement,
    visited: &mut HashSet<HybridAnnouncement>,
    payable: &impl Fn(ManaCost) -> Option<ManaCost>,
) -> Option<ManaCost> {
    if !visited.insert(prefix) {
        return None;
    }
    if let Some(options) = cost.hybrid_options(prefix.count(), announce_pairs) {
        return options.into_iter().find_map(|side| {
            find_payable_hybrid(cost, announce_pairs, prefix.choose(side), visited, payable)
        });
    }
    payable(
        cost.clone()
            .with_announced_hybrid(prefix.count(), prefix.mana, announce_pairs),
    )
}

/// CR 707.9b acquires the ability as written. Its new source supplies the
/// grant identity and spending context when the copy is activated, and the
/// copying effect records the set it stays linked to (CR 607.5).
fn copiable_activation(ability: &ActivatedAbilityDefinition) -> Arc<CopyException> {
    Arc::new(CopyException::GrantActivated(Box::new(public_activation(
        ability,
    ))))
}

impl SpellTargeting {
    fn write_choices_to(self, spell: &mut SpellOnStack, sneaked: bool) {
        if sneaked {
            spell.spent.cast_with(PlayKeyword::Sneak);
        }
        spell.x = self.cast.x;
        spell.replicate = self.cast.replicate;
        spell.conspire = self.cast.conspire;
        spell.kicked = self.cast.kicked;
        spell.chosen_modes = self.chosen_modes;
        spell.answers = self.targets.answers;
    }
}

impl CastChoices {
    /// The printed spell being cast. Once announced, the card on the stack
    /// already shows that face (CR 601.2a, 712.8b).
    pub(crate) fn spell(self, object: &Object) -> &Arc<PrintedCharacteristics> {
        let profile = if self.origin.is_some() {
            SpellProfile::Front
        } else {
            self.profile
        };
        crate::cards::content_pack::spell_face(object, profile).expect("offered spell profile")
    }

    /// The chosen spell's mana value, including X. A transforming back face
    /// cast with disturb uses its front face's cost (CR 712.6b).
    pub(crate) fn mana_value(self, card: &Object, face: &PrintedCharacteristics) -> u8 {
        match self.profile {
            SpellProfile::Front => card.mana_value_with_x(self.x),
            SpellProfile::BackFace if !card.modal_back => card.mana_value_with_x(self.x),
            _ => face
                .mana_cost
                .as_ref()
                .map_or(0, |cost| cost.mana_value_at(self.x)),
        }
    }

    /// Select the spell face and, for changed or face-down text, the
    /// alternative cost that comes with it (CR 702.37c, 702.96a, 702.148a). `None` when the cast already took another alternative.
    pub(crate) fn with_profile(self, profile: SpellProfile) -> Option<Self> {
        let cast = Self { profile, ..self };
        match profile {
            SpellProfile::Swapped(keyword) => {
                cast.choose_alternative(CastAlternative::TextSwap(keyword))
            }
            SpellProfile::FaceDown => cast.choose_alternative(CastAlternative::FaceDown),
            _ => Some(cast),
        }
    }

    /// The only writer of `alternative`: `None` when one is already chosen,
    /// since a spell takes at most one alternative cost (CR 118.9a).
    pub(crate) fn choose_alternative(self, alternative: CastAlternative) -> Option<Self> {
        self.alternative.is_none().then_some(Self {
            alternative: Some(alternative),
            ..self
        })
    }

    /// Replacing the printed mana cost fixes its X at zero (CR 107.3b).
    /// `None` when the spell already takes another alternative cost.
    pub(crate) fn without_mana_cost(self) -> Option<Self> {
        Self { x: 0, ..self }.choose_alternative(CastAlternative::Free)
    }

    /// Apply the answer to the alternative cost at `index`. Taking it
    /// settles alternatives (CR 118.9a); declining offers the next one
    /// (CR 601.2b). A second alternative is an error, never a silent no-op.
    pub(crate) fn answer_alternative(
        self,
        index: usize,
        pay: bool,
    ) -> Result<(Self, CastChoiceStep), AgentError> {
        if !pay {
            return Ok((self, CastChoiceStep::Alternative(index + 1)));
        }
        let cast = self
            .choose_alternative(CastAlternative::Cost(index))
            .ok_or_else(|| AgentError("an alternative cost is already chosen".into()))?;
        Ok((cast, CastChoiceStep::Additional))
    }

    /// Take the casualty instance at `index` (CR 702.153a). It is not kicker.
    pub(crate) fn pay_casualty(self, index: usize) -> Self {
        Self {
            casualty: self.casualty | (1 << index),
            ..self
        }
    }

    /// Apply the answer to an optional additional cost (CR 118.8).
    pub(crate) fn answer_additional(self, cost: &AdditionalCost, pay: bool) -> Self {
        match cost {
            AdditionalCost::FlashSurcharge(_) => Self {
                flash_surcharge: pay,
                ..self
            },
            AdditionalCost::Kicker(_)
            | AdditionalCost::Optional(_)
            | AdditionalCost::Bargain
            | AdditionalCost::Gift(_) => Self {
                kicked: pay,
                ..self
            },
            AdditionalCost::Pay(_) | AdditionalCost::Replicate(_) => self,
        }
    }

    pub(super) fn matches_spell(
        self,
        game: &Game,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        if self.profile.is_front() {
            return game.object_matches_predicate(object, predicate, asker);
        }
        let card = &game.state[object];
        let spell = self.spell(card);
        game.with_predicate_source(asker, predicate, |source| {
            predicate.matches_printed_spell(
                spell,
                card.kind(),
                source.as_ref(),
                game.global_added_colors(),
            )
        })
    }

    fn prohibited_by(
        self,
        game: &Game,
        object: ObjectId,
        prohibitions: &[CastProhibition],
    ) -> bool {
        let card = &game.state[object];
        let face = self.spell(card);
        let mana_value = self.mana_value(card, face);
        prohibitions.iter().any(|prohibition| {
            if let (Some((condition, controller)), Some(source)) =
                (&prohibition.when, prohibition.source)
            {
                if !game.check_source_condition(condition, *controller, source) {
                    return false;
                }
            }
            if let Some(last_allowed) = usize::from(prohibition.each_turn).checked_sub(1) {
                let asker = prohibition.source.map_or(Asker::Rules, Asker::Source);
                let casts = &game.state.turn.casts.this_turn[prohibition.player.0];
                let mut already = casts.iter().filter(|&&cast| {
                    game.recorded_cast_matches_predicate(cast, &prohibition.spells, asker)
                });
                if already.nth(last_allowed).is_none() {
                    return false;
                }
            }
            game.with_predicate_source(
                prohibition.source.map_or(Asker::Rules, Asker::Source),
                &prohibition.spells,
                |source| {
                    prohibition.spells.matches_printing_with_source(
                        face,
                        card.kind(),
                        mana_value,
                        (face.power.unwrap_or(0), face.toughness.unwrap_or(0)),
                        None,
                        false,
                        source.as_ref(),
                        game.global_added_colors(),
                    )
                },
            )
        })
    }
}

impl CastOffer {
    /// The resolving instruction supplies timing, so no flash surcharge is due (CR 608.2g).
    pub(crate) fn cast_choices(
        &self,
        object: &Object,
        profile: SpellProfile,
    ) -> Option<CastChoices> {
        let spell = crate::cards::content_pack::spell_face(object, profile)?;
        // A free cast already has an alternative cost and take changed text (CR 118.9a).
        let cast = CastChoices::default().with_profile(profile)?;
        let cast = match &self.cost {
            PlayCost::Normal | PlayCost::OwnManaCost => cast,
            PlayCost::WithoutPayingManaCost => cast.choose_alternative(CastAlternative::Free)?,
            PlayCost::Mana(cost) | PlayCost::Miracle(cost) => {
                cast.choose_alternative(CastAlternative::Mana(OfferedMana::new(cost)?))?
            }
            // These price a play permission; no resolving instruction states them.
            PlayCost::Sneak(_)
            | PlayCost::BeamMeUp(_)
            | PlayCost::GrantedBeamMeUp
            | PlayCost::WaterbendManaValue
            | PlayCost::Foretell
            | PlayCost::PayLifeManaValue => return None,
        };
        Some(CastChoices {
            spending: self.spending,
            resolving: true,
            window_keyword: self.keyword,
            leave_stack: if self.leave_stack == LeaveStack::ExileInsteadOfGraveyard
                && !spell.types.is_instant_or_sorcery()
            {
                LeaveStack::Normal
            } else {
                self.leave_stack
            },
            ..cast
        })
    }
}

/// The generic mana a creature's tap takes off a harmonize cost: its power,
/// negative power counting as zero (CR 702.180a, 107.1b).
fn harmonize_power(creature: &crate::flow::statics::Characteristics) -> u8 {
    u8::try_from(creature.power.max(0)).unwrap_or(u8::MAX)
}

/// A creature that may be tapped to harmonize a spell.
struct HarmonizeCreature {
    object: ObjectId,
    reduction: i64,
    /// Position of an earlier creature whose tap pays the same.
    like: Option<usize>,
    /// Whether the tap gives up no mana.
    free: bool,
}

pub(super) enum XAnnouncements {
    Menu,
    Scan(RangeInclusive<u8>),
}

fn cost_announces_x(cost: &PaymentCost) -> bool {
    match cost {
        PaymentCost::LifeValue(value) => matches!(**value, EffectValue::X),
        PaymentCost::BlightX { .. } => true,
        PaymentCost::AnyOf(parts) | PaymentCost::All(parts) => parts.iter().any(cost_announces_x),
        _ => false,
    }
}

impl Game {
    pub(crate) fn route_mana_value(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        route: PlayRoute,
    ) -> Option<u8> {
        let spell = crate::cards::content_pack::spell_face(&self.state[object], profile)?;
        let permission = self.resolve_play_permission(object, route);
        let cast =
            self.priority_cast_choices(player, object, profile, route, spell, permission.as_ref())?;
        self.casting_mana_cost_with_permission(object, cast, permission.as_ref())
            .map(|cost| cost.mana_value)
    }

    /// A price fixed by this offer that differs from the focused printing.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn priority_cast_price(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        route: Option<PlayRoute>,
    ) -> Option<CastPrice> {
        let spell = crate::cards::content_pack::spell_face(&self.state[object], profile)?;
        let route = route.unwrap_or(PlayRoute::Hand);
        let permission = self.resolve_play_permission(object, route);
        let cast =
            self.priority_cast_choices(player, object, profile, route, spell, permission.as_ref())?;
        let free_cast = self.free_cast_offered(player, object, cast);
        if cast.route.is_none()
            && !cast.flash_surcharge
            && !matches!(profile, SpellProfile::Swapped(_) | SpellProfile::FaceDown)
            && !free_cast
        {
            return None;
        }
        let mut price = self.priority_cast_terms(object, cast, spell, permission.as_ref());
        let fixed = free_cast
            || (cast.flash_surcharge && self.alternative_cost_available(player, object, cast));
        if fixed {
            price.mana = self.fixed_cast_price(player, object, cast);
        }
        let surcharge = match cast
            .flash_surcharge
            .then(|| spell.flash_surcharge())
            .flatten()
        {
            // A fixed price already includes a mana surcharge.
            Some(PaymentCost::Mana(extra)) => {
                if !fixed {
                    price.mana = price.mana.map(|cost| cost.plus(extra));
                }
                None
            }
            other => other,
        };
        price
            .additional
            .splice(0..0, spell.payment_costs().chain(surcharge).cloned());
        Some(price)
    }

    fn priority_cast_terms(
        &self,
        object: ObjectId,
        cast: CastChoices,
        spell: &PrintedCharacteristics,
        permission: Option<&PlayPermission<'_>>,
    ) -> CastPrice {
        CastPrice {
            mana: self.casting_mana_cost_with_permission(object, cast, permission),
            additional: permission
                .into_iter()
                .flat_map(|p| {
                    p.terms()
                        .additional_costs
                        .iter()
                        .cloned()
                        .chain(p.life_cost(spell))
                })
                .collect(),
            spending: permission.and_then(|p| p.terms().spending),
            waterbend: permission.is_some_and(|p| p.terms().cost == PlayCost::WaterbendManaValue),
            leave_stack: cast.leave_stack,
            enters_with: permission.and_then(|p| p.terms().enters_with),
            warped: cast.alternative == Some(CastAlternative::Warp),
            cost_increase: permission.and_then(|p| p.terms().cost_increase.clone()),
            harmonize: permission.and_then(PlayPermission::keyword) == Some(PlayKeyword::Harmonize),
        }
    }

    fn priority_cast_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        route: PlayRoute,
        spell: &PrintedCharacteristics,
        permission: Option<&PlayPermission<'_>>,
    ) -> Option<CastChoices> {
        let base = if permission.and_then(PlayPermission::keyword) == Some(PlayKeyword::Warp) {
            CastChoices::default()
                .with_profile(profile)?
                .choose_alternative(CastAlternative::Warp)?
        } else {
            Self::play_terms_cast(profile, permission.map(PlayPermission::terms))?
        };
        let mut cast = CastChoices {
            route: (route != PlayRoute::Hand).then_some(route),
            leave_stack: permission.map_or(LeaveStack::Normal, |p| p.terms().leave_stack),
            limited_route: permission
                .and_then(PlayPermission::static_play)
                .is_some_and(|play| play.limit != PlayLimit::Unlimited),
            ..base
        };
        // A surcharge is mandatory only when this is the permission that
        // makes casting timely. Other flash grants still allow normal payment.
        if spell.flash_surcharge().is_some()
            && !self.can_cast_sorceries(player)
            && !self.has_instant_timing_with_flash(
                player,
                object,
                cast,
                permission.is_some_and(|p| p.terms().flash),
            )
        {
            cast.flash_surcharge = true;
        }
        // CR 702.190a: sneak makes a spell castable as an instant during its
        // caster's declare blockers step; the alternative cost is then forced.
        if self.can_sneak(player)
            && !self.has_instant_timing_with_flash(
                player,
                object,
                cast,
                permission.is_some_and(|p| p.terms().flash),
            )
        {
            if let Some(sneak) = self
                .alternative_costs(object, cast)
                .iter()
                .position(|cost| cost.keyword() == Some(PlayKeyword::Sneak))
            {
                cast = cast
                    .choose_alternative(CastAlternative::Cost(sneak))
                    .unwrap_or(cast);
            }
        }
        Some(cast)
    }

    /// CR 702.190a: during the caster's own declare blockers step they control
    /// an unblocked attacking creature to return.
    fn can_sneak(&self, player: PlayerId) -> bool {
        self.is_active_player(player)
            && self.state.turn.current_step_kind() == StepKind::DeclareBlockers
            && self
                .iter_battlefield_permanents(player)
                .any(|id| self.is_unblocked_attacker(id))
    }

    pub(crate) fn is_unblocked_attacker(&self, permanent: PermanentId) -> bool {
        self.state.combat.as_ref().is_some_and(|combat| {
            combat.attackers().any(|attacker| attacker == permanent)
                && !combat.is_blocked(permanent)
        })
    }

    pub fn can_cast_sorceries(&self, player: PlayerId) -> bool {
        // CR 117.1a, 307.1 — Sorcery-speed actions are available only to the active player
        // during a main phase with an empty stack.
        self.is_active_player(player)
            && self.stack_is_empty()
            && self.state.turn.can_cast_sorceries()
    }

    pub fn can_cast_instants(&self, _player: PlayerId) -> bool {
        // CR 117.1a — Any player with priority may cast an instant.
        true
    }

    pub fn can_play_land(&self, player: PlayerId, object: ObjectId, cast: CastChoices) -> bool {
        // CR 305.1–3, 702.8a — Flash relaxes timing within the player's
        // own turn. Each play still uses the turn's land-play allowance.
        self.is_active_player(player)
            && (self.can_cast_sorceries(player) || self.has_instant_timing(player, object, cast))
            && self.land_play_available(player)
    }

    /// Whether the turn's land-play allowance is unspent (CR 305.2), apart
    /// from timing: a resolving instruction supplies its own (CR 305.3).
    pub(crate) fn land_play_available(&self, player: PlayerId) -> bool {
        self.state.turn.lands_played < 1 + self.additional_land_plays(player)
    }

    fn additional_land_plays(&self, player: PlayerId) -> u32 {
        let land_play = crate::state::effect::Modification::AdditionalLandPlay;
        let granted = self
            .player_effects(player)
            .filter(|effect| effect.modification == land_play)
            .count();
        (granted + self.static_player_rules(player, &land_play)) as u32
    }

    pub fn can_pay_mana_cost(&self, player: PlayerId, cost: &ManaCost) -> bool {
        self.can_pay_automatic_mana(player, cost)
    }

    /// Whether `player` is restricted to casting spells from their hand.
    pub(crate) fn casts_only_from_hand(&self, player: PlayerId) -> bool {
        self.player_has(player, &Modification::CastOnlyFromHand)
    }

    /// Whether `player` can cast spells only at sorcery timing (CR 307.5).
    pub(crate) fn casts_only_as_sorcery(&self, player: PlayerId) -> bool {
        self.player_has(player, &Modification::CastOnlyAsSorcery)
    }

    /// Routes opened by the object's zone, in offer order, before testing faces.
    fn play_routes(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        zone: Option<ZoneType>,
        rules: &PlayerPlayRules,
    ) -> Cow<'static, [PlayRoute]> {
        let card = &self.state[object];
        // `None` is outside the game (CR 400.11), where only a sideboard card
        // its owner chooses for themselves can be named.
        let playable = match zone {
            Some(zone) => matches!(
                zone,
                ZoneType::Hand | ZoneType::Exile | ZoneType::Graveyard | ZoneType::Library
            ),
            None => {
                self.decision_controller(player) == player
                    && self.outside_game_card(player, object).is_some()
            }
        };
        if !playable {
            return Cow::Borrowed(&[]);
        }
        let this_card = |play: &crate::state::permission::StaticPlay| matches!(play.from, PlayScope::ThisCard(from) if Some(from) == zone);
        let hand = zone == Some(ZoneType::Hand) && card.owner == player;
        if hand && rules.play_permissions.is_empty() && !card.play_permissions().any(this_card) {
            return Cow::Borrowed(&[PlayRoute::Hand]);
        }
        let mut routes = Vec::new();
        if hand {
            routes.push(PlayRoute::Hand);
        }
        // Turn-gated grants open on a later turn. All routes check shared timing
        // and condition once the face has been selected.
        for (grant, caster) in self.play_grants_on(object) {
            if caster == player
                && grant
                    .after_turn()
                    .is_none_or(|turn| self.state.turn.turn_number > turn)
            {
                routes.push(PlayRoute::Grant(grant.key));
            }
        }
        if card.owner == player {
            for (slot, ability) in self.functioning_object_statics_indexed(object) {
                if ability.play_permission().is_some_and(this_card) {
                    routes.push(PlayRoute::SelfCard(
                        u8::try_from(slot).expect("static ability slot"),
                    ));
                }
            }
        }

        let mut statics = Vec::new();
        for entry in &rules.play_permissions {
            let play = &entry.ability;
            let owner = card.owner;
            let order = play.from.places().iter().find_map(|place| match *place {
                PlayScope::Zone {
                    zone: from,
                    owner: who,
                } if zone == Some(from) && who.includes(entry.controller, owner) => Some(u8::from(
                    play.limit == PlayLimit::OncePerPermanentTypeEachTurn,
                )),
                PlayScope::LibraryTop { owner: who }
                    if zone == Some(ZoneType::Library)
                        && who.includes(entry.controller, owner)
                        && self.state.zones.top(ZoneType::Library, owner) == Some(object) =>
                {
                    Some(u8::from(play.limit != PlayLimit::Unlimited))
                }
                PlayScope::ExiledWithSource {
                    owner: who,
                    this_turn,
                } if zone == Some(ZoneType::Exile)
                    && who.includes(entry.controller, owner)
                    && self.is_exiled_with(object, entry.source, this_turn) =>
                {
                    Some(0)
                }
                PlayScope::ExiledWithCounter {
                    counter,
                    owner: who,
                } if zone == Some(ZoneType::Exile)
                    && who.includes(entry.controller, owner)
                    && self
                        .state
                        .object_counters
                        .get(&object)
                        .is_some_and(|counters| counters.get(counter) > 0) =>
                {
                    Some(1)
                }
                PlayScope::OutsideGame if zone.is_none() && owner == entry.controller => Some(0),
                _ => None,
            });
            let Some(order) = order else { continue };
            if play.limit == PlayLimit::OncePerPermanentTypeEachTurn {
                let Some(face) = crate::cards::content_pack::spell_face(card, profile) else {
                    continue;
                };
                // Only the Land permission plays a land face, including artifact lands (CR 305.9).
                for &kind in &face.types.types {
                    if face.types.is_land() && kind != CardType::Land
                        || matches!(
                            kind,
                            CardType::Instant | CardType::Sorcery | CardType::Kindred
                        )
                    {
                        continue;
                    }
                    statics.push((order, entry.route(Some(kind))));
                }
            } else {
                statics.push((order, entry.route(None)));
            }
        }
        statics.sort_by_key(|(order, _)| *order);
        routes.extend(
            statics
                .into_iter()
                .map(|(_, route)| route)
                .filter(|route| !self.play_route_spent(player, *route)),
        );
        Cow::Owned(routes)
    }

    /// Split second on the stack, or a rule that forbids casting spells and activating
    /// nonmana abilities for `player`. It is the same for every
    /// object, so an offer scan answers it once.
    pub(super) fn nonmana_priority_locked(&self, player: PlayerId) -> bool {
        self.state.stack_objects.iter().any(|item| {
            matches!(item, crate::state::stack_object::StackObject::Spell(spell)
                if self.spell_keywords(spell.object, spell.controller).has(Keyword::SplitSecond))
        }) || self.player_has(player, &Modification::CantCastOrActivateNonmana)
    }

    /// The object's own "can't be cast". The player-wide
    /// `nonmana_priority_locked` is checked separately, once per offer scan.
    pub(super) fn cast_source_prohibited(&self, player: PlayerId, object: ObjectId) -> bool {
        self.functioning_object_statics(object).any(|ability| {
            matches!(ability, StaticAbility::CastOnlyIf(condition)
                if !self.check_source_condition(condition, player, object))
        })
    }

    /// Whether the cast's route permits its selected face: a library or
    /// graveyard permission tests the characteristics of that face.
    pub(super) fn play_terms_permit_face(
        &self,
        object: ObjectId,
        profile: SpellProfile,
        face: &PrintedCharacteristics,
        terms: &PlayTerms,
        asker: Asker<'_>,
    ) -> bool {
        let transforming_back = profile == SpellProfile::BackFace && !self.state[object].modal_back;
        let permitted_face = match terms.face {
            PlayFace::Any => !transforming_back,
            PlayFace::FrontOnly => profile.is_front(),
            PlayFace::TransformedBack => transforming_back,
        };
        permitted_face
            && Self::play_terms_cast(profile, Some(terms)).is_some()
            && (!face.types.is_land() || terms.play_lands)
            && (terms.predicate.is_default()
                || (CastChoices {
                    profile,
                    ..CastChoices::default()
                })
                .matches_spell(self, object, &terms.predicate, asker))
    }

    /// Fix the cost required by the face and the route. Refuse a cost-replacing
    /// permission on changed text, which already takes an alternative.
    fn play_terms_cast(profile: SpellProfile, terms: Option<&PlayTerms>) -> Option<CastChoices> {
        let cast = CastChoices::default().with_profile(profile)?;
        match terms.map(|terms| &terms.cost) {
            Some(PlayCost::WithoutPayingManaCost) => cast.choose_alternative(CastAlternative::Free),
            Some(cost) if cost.is_alternative() => {
                cast.choose_alternative(CastAlternative::Permission)
            }
            _ => Some(cast),
        }
    }

    fn permission_permits_spell(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        face: &PrintedCharacteristics,
        route: PlayRoute,
        permission: &PlayPermission<'_>,
    ) -> bool {
        let (asker, controller) = match permission {
            PlayPermission::Static(entry) => (
                Asker::Linked(self.linked_to_printed(entry.source)),
                entry.controller,
            ),
            PlayPermission::Printed(_) => (Asker::Linked(self.linked_to_printed(object)), player),
            PlayPermission::Grant(_) => (Asker::SourceNotKept, player),
        };
        let terms = permission.terms();
        (!terms.own_turn_only || self.active_player() == player)
            // CR 702.190a: a granted sneak needs its timing and a creature to return.
            && (permission.keyword() != Some(PlayKeyword::Sneak) || self.can_sneak(player))
            && self.play_terms_permit_face(object, profile, face, terms, asker)
            && terms.max_mana_value.as_ref().is_none_or(|limit| {
                i32::from(face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value))
                    <= self.play_limit(limit, controller)
            })
            && terms.condition.as_ref().is_none_or(|condition| {
                // A grant linked to its source asks about that exact object.
                let linked = match route {
                    PlayRoute::Grant(key) => self
                        .grant_by_key(object, key)
                        .and_then(|grant| grant.source),
                    PlayRoute::Static { source, .. } => Some(source),
                    _ => None,
                };
                match linked {
                    Some(source) => self.check_source_condition(condition, controller, source),
                    None => self.check_static_condition(condition, controller),
                }
            })
    }

    /// A permission's mana value limit, asked for each card it may play.
    fn play_limit(&self, limit: &EffectValue, controller: PlayerId) -> i32 {
        match limit {
            EffectValue::Objects { of, in_zone: None } => of.as_each_you_control(),
            _ => None,
        }
        .map_or_else(
            || self.controller_value(limit, controller),
            |predicate| {
                i32::from(self.controlled_matches(controller, predicate, Asker::SourceNotKept))
            },
        )
    }

    /// Name the first unlimited permission admitting each distinct cast of a face.
    /// Exact grants and spent-per-turn routes remain separately selectable.
    pub(super) fn permitted_priority_casts(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        rules: &PlayerPlayRules,
    ) -> impl Iterator<Item = CastChoices> + '_ {
        let zone = self.state.zones.zone_of(object);
        let routes = self.play_routes(player, object, profile, zone, rules);
        let card = &self.state[object];
        let spell = (!routes.is_empty())
            .then(|| crate::cards::content_pack::spell_face(card, profile))
            .flatten()
            .filter(|face| {
                zone == Some(ZoneType::Hand)
                    || face.types.is_land()
                    || !self.casts_only_from_hand(player)
            });
        let compare = routes.len() > 1;
        let mut admitted = Vec::new();
        (0..routes.len()).filter_map(move |index| {
            let spell = spell?;
            let route = routes[index];
            if route == PlayRoute::Hand {
                return (profile != SpellProfile::BackFace || card.modal_back)
                    .then(|| {
                        self.priority_cast_choices(player, object, profile, route, spell, None)
                    })
                    .flatten();
            }
            let permission = self.resolve_play_permission(object, route);
            let permission = permission.as_ref()?;
            if !self.permission_permits_spell(player, object, profile, spell, route, permission) {
                return None;
            }
            let cast = self.priority_cast_choices(
                player,
                object,
                profile,
                route,
                spell,
                Some(permission),
            )?;
            if compare
                && matches!(route, PlayRoute::Static { .. } | PlayRoute::SelfCard(_))
                && !cast.limited_route
            {
                let terms = permission.terms();
                let signature = RouteCast {
                    price: self.priority_cast_terms(object, cast, spell, Some(permission)),
                    instant_timing: self.has_instant_timing_with_flash(
                        player,
                        object,
                        cast,
                        terms.flash,
                    ),
                    alternative_cost: self.alternative_cost_available(player, object, cast),
                    flash_surcharge: cast.flash_surcharge,
                };
                if admitted.contains(&signature) {
                    return None;
                }
                admitted.push(signature);
            }
            Some(cast)
        })
    }

    pub(crate) fn selected_priority_cast(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        selected: Option<PlayRoute>,
    ) -> Result<CastChoices, AgentError> {
        let board = self.layer_board();
        let mut casts =
            self.permitted_priority_casts(player, object, profile, &board.play_rules[player.0]);
        match selected {
            Some(route) => casts.find(|cast| cast.route.unwrap_or(PlayRoute::Hand) == route),
            None => casts.next().filter(|_| casts.next().is_none()),
        }
        .ok_or_else(|| AgentError("missing or ambiguous play permission".into()))
    }

    /// The route a priority play uses, including the lone permission a
    /// single-route Command leaves unnamed. None for an ordinary hand play
    /// and for every other action.
    pub(crate) fn resolved_play_route(&self, action: &Action) -> Option<PlayRoute> {
        let (Action::CastSpell {
            player,
            object,
            route,
            profile,
        }
        | Action::PlayLand {
            player,
            object,
            route,
            profile,
        }) = action
        else {
            return None;
        };
        // A resolution cast (CR 608.2g) is authorized by the resolving
        // instruction, never by a priority route the object also holds or
        // an action names.
        if self.state.suspended_decision.is_some() {
            return None;
        }
        if route.is_some() {
            return *route;
        }
        // A lone hand route is the ordinary play; overlap always names a route.
        if self.state.zones.zone_of(*object) == Some(ZoneType::Hand)
            && self.state[*object].owner == *player
        {
            return None;
        }
        self.selected_priority_cast(*player, *object, *profile, None)
            .ok()?
            .route
    }

    /// Record a once-each-turn permission's use; a permission is counted
    /// per exact source permanent, so a new appearance has a fresh one.
    pub(super) fn spend_play_route(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) {
        if let Some(PlayRoute::Grant(key)) = cast.route {
            self.state.cast_permissions_mut().end_group_of(object, key);
        }
        if cast.limited_route {
            if let Some(route) = cast.route {
                self.state
                    .cast_permissions_mut()
                    .spent_types
                    .push((player, route));
            }
        }
    }

    fn play_route_spent(&self, player: PlayerId, route: PlayRoute) -> bool {
        self.state
            .cast_permissions
            .spent_types
            .contains(&(player, route))
    }

    fn is_exiled_with(&self, object: ObjectId, source: ObjectId, this_turn: bool) -> bool {
        let linked = self.linked_to_printed(source);
        let turn = self.state.turn.turn_number;
        self.state.exile_links.iter().any(|link| {
            link.exiled_object == object
                && link.linked_source() == linked
                && (!this_turn || link.turn == turn)
        })
    }

    /// The selected mana or alternative cost, before announcing X or applying
    /// additional costs and reductions. Announcement and payment share this
    /// choice so a fixed alternative cost cannot grant a free value of X.
    pub(crate) fn casting_mana_cost(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        let permission = matches!(
            cast.alternative,
            Some(CastAlternative::Permission | CastAlternative::Warp)
        )
        .then(|| self.cast_play_permission(object, cast))
        .flatten();
        self.casting_mana_cost_with_permission(object, cast, permission.as_ref())
    }

    fn casting_mana_cost_with_permission(
        &self,
        object: ObjectId,
        cast: CastChoices,
        permission: Option<&PlayPermission<'_>>,
    ) -> Option<ManaCost> {
        let spell = cast.spell(&self.state[object]);
        match cast.alternative {
            Some(CastAlternative::Free) => Some(ManaCost::default()),
            Some(CastAlternative::Mana(mana)) => Some(mana.cost()),
            // CR 702.96a, 702.148a: the keyword's cost replaces the mana cost
            // wherever the card is cast from; face admission refuses other
            // alternatives.
            Some(CastAlternative::TextSwap(keyword)) => spell.text_swap_cost(keyword).cloned(),
            // CR 702.37c, 708.4: casting face down costs {3}.
            Some(CastAlternative::FaceDown) => Some(ManaCost::parse("{3}")),
            Some(CastAlternative::Cost(index)) => self
                .alternative_costs(object, cast)
                .get(index)
                .map(AlternativeCost::mana),
            Some(CastAlternative::Permission | CastAlternative::Warp) | None => match permission {
                Some(permission) => permission.mana_cost(spell),
                None => spell.mana_cost.clone(),
            },
        }
    }

    pub(crate) fn cast_origin_zone(&self, object: ObjectId, cast: CastChoices) -> Option<ZoneType> {
        match cast.origin {
            Some(origin) => origin.zone,
            None => self.state.zones.zone_of(object),
        }
    }

    /// The zone the announced spell left, or the zone the card is still in
    /// before the cast (CR 601.2a). `None` is outside the game (CR 400.11).
    pub(super) fn casting_zone(&self, object: ObjectId) -> Option<ZoneType> {
        match self.state.zones.zone_of(object) {
            Some(ZoneType::Stack) | None => self
                .spell_on_stack(object)
                .and_then(|spell| spell.cast_from),
            zone => zone,
        }
    }

    /// Alternatives are fixed before targeting (CR 601.2b).
    pub(crate) fn spell_cost_branches(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<Vec<CostComponent>> {
        let spell = cast.spell(&self.state[object]);
        if spell.additional_costs.is_empty()
            && cast.alternative.is_none()
            && cast.route.is_none()
            && cast.casualty == 0
            && cast.conspire == 0
        {
            return Vec::new();
        }
        let permission = self.cast_play_permission(object, cast);
        let mut components = Vec::new();
        if let Some(cost) = self.cast_nonmana(object, cast) {
            let toward = match self.cast_keyword(object, cast) {
                Some(PlayKeyword::BeamMeUp) => Toward::BeamMeUp,
                _ => Toward::Alternative,
            };
            components.extend(CostComponent::resolving_toward(&cost, toward));
        }
        let mut owe = |cost: &PaymentCost| components.extend(CostComponent::for_cast(cost, cast.x));
        spell.payment_costs().for_each(&mut owe);
        if cast.kicked {
            spell.optional_payment().into_iter().for_each(&mut owe);
        }
        if cast.flash_surcharge {
            spell.flash_surcharge().into_iter().for_each(&mut owe);
        }
        if let Some(permission) = &permission {
            permission
                .terms()
                .additional_costs
                .iter()
                .for_each(&mut owe);
            permission.life_cost(spell).iter().for_each(&mut owe);
        }
        if cast.kicked && spell.bargain() {
            components.extend(CostComponent::resolving_toward(
                &PaymentCost::bargain(),
                Toward::Bargain,
            ));
        }
        for instance in self.paid_casualty(object, cast) {
            components.push(CostComponent::Sacrifice(instance.cost(), Toward::Casualty));
        }
        if cast.conspire > 0 {
            components.push(CostComponent::Tap(
                Self::conspire_taps(spell, cast.conspire, self.global_added_colors()),
                Toward::Conspire,
            ));
        }
        if components.is_empty() {
            Vec::new()
        } else if components
            .iter()
            .any(|component| matches!(component, CostComponent::AnyOf(_)))
        {
            CostComponent::alternatives(components)
        } else {
            vec![components]
        }
    }

    /// Two creatures sharing a color with `spell` for each of `instances`
    /// paid instances of conspire (CR 702.78a).
    fn conspire_taps(
        spell: &PrintedCharacteristics,
        instances: u8,
        added_colors: u8,
    ) -> crate::state::card::TapCost {
        let colors = spell.color_bits() | added_colors;
        crate::state::card::TapCost {
            predicate: CardPredicate {
                colors_any: Color::COLORS
                    .into_iter()
                    .filter(|color| colors & color.bit() != 0)
                    .collect(),
                ..CardPredicate::creature()
            },
            count: 2 * usize::from(instances),
            another: false,
        }
    }

    /// The instances of conspire the spell has (CR 702.78b). A colorless
    /// spell shares a color with nothing (CR 105.2c).
    fn conspire_instances(&self, object: ObjectId, cast: CastChoices) -> u8 {
        if !self.with_layer_board(|board| board.static_kinds.spells_have_conspire)
            || (cast.spell(&self.state[object]).color_bits() | self.global_added_colors()) == 0
        {
            return 0;
        }
        let mut instances = 0u8;
        self.for_each_functioning_static(Some(self.caster_of(object, cast)), |source, ability| {
            if let StaticAbility::SpellsHaveConspire { predicate } = ability {
                if cast.matches_spell(self, object, predicate, Asker::Source(source.object)) {
                    instances = instances.saturating_add(1);
                }
            }
        });
        instances
    }

    /// Offer one more conspire payment, if the spell has an unpaid instance
    /// that can be paid.
    fn settle_conspire(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> SettledChoice {
        if cast.conspire < self.conspire_instances(object, cast) {
            let paid = CastChoices {
                conspire: cast.conspire + 1,
                ..cast
            };
            if self.payable_cast_branch(player, object, paid).is_some() {
                return SettledChoice::Ask {
                    cast,
                    step: CastChoiceStep::Conspire,
                };
            }
        }
        SettledChoice::Fixed(cast)
    }

    pub(crate) fn spell_extra_costs(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<CostComponent> {
        self.spell_cost_branches(object, cast)
            .into_iter()
            .nth(cast.additional_cost.unwrap_or(0))
            .unwrap_or_default()
    }

    /// The mana obligation before hybrid choices that affect the total cost.
    pub(crate) fn unpriced_spell_cost(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        self.unpriced_spell_cost_with(object, cast, &self.spell_extra_costs(object, cast))
    }

    /// [`Game::unpriced_spell_cost`] with `extra`, the selected branch of
    /// [`Game::spell_cost_branches`], already computed by the caller.
    fn unpriced_spell_cost_with(
        &self,
        object: ObjectId,
        cast: CastChoices,
        extra: &[CostComponent],
    ) -> Option<ManaCost> {
        let card_ref = cast.spell(&self.state[object]);
        let mut cost = self.casting_mana_cost(object, cast)?;
        cost.announce_x(cast.x);
        cost.purpose = SpendingContext::Cast {
            spell: SpellSnapshot(Arc::clone(card_ref)),
            from: self.casting_zone(object),
            x: cast.x,
            added_colors: self.global_added_colors(),
        };
        for component in extra {
            if let CostComponent::Mana { cost: extra, .. } = component {
                cost = cost.plus(&extra.with_x(cast.x));
            }
        }
        if let Some(replicate) = card_ref.replicate() {
            for _ in 0..cast.replicate {
                cost = cost.plus(replicate);
            }
        }
        if let Some(rule) = card_ref.spell_modes() {
            for (mode, price) in rule.costs.iter().enumerate() {
                if cast.priced_modes & mode_bit(mode) != 0 {
                    cost = cost.plus(price);
                }
            }
        }
        Some(cost)
    }

    /// The choices of a land play (`land`) or a cast of `profile` through
    /// `selected`, before timing: the player holds priority with no choice
    /// pending, the face is a land exactly when `land` (CR 305.9) and its
    /// route permits it.
    fn priority_play(
        &self,
        player: PlayerId,
        object: ObjectId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
        land: bool,
    ) -> Result<CastChoices, AgentError> {
        if self.pending_choice.is_some() {
            return Err(AgentError("a choice is already pending".to_string()));
        }
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let cast = self.selected_priority_cast(player, object, profile, selected)?;
        if cast.spell(&self.state[object]).types.is_land() != land {
            return Err(AgentError(if land {
                "only land faces can be played".into()
            } else {
                "land faces cannot be cast".into()
            }));
        }
        Ok(cast)
    }

    pub(crate) fn play_land(
        &mut self,
        player: PlayerId,
        card: CardId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
    ) -> Result<(), AgentError> {
        let object = self.state.object_of(card);
        let cast = self.priority_play(player, object, selected, profile, true)?;
        if !self.can_play_land(player, object, cast) {
            return Err(AgentError("cannot play land now".to_string()));
        }

        let tapped = self
            .cast_play_permission(object, cast)
            .is_some_and(|permission| permission.terms().lands_enter_tapped);
        self.announce(Announcement::Land, |game| {
            game.spend_play_route(player, object, cast);
            if let Some(sink) = game.presentation.as_deref_mut() {
                sink.land_play = Some(object);
            }
            game.commit_land_play(player, object, profile, tapped);
            Ok(())
        })
    }

    /// CR 305.2 — Each land play uses the turn's allowance and completes
    /// after its battlefield entry, including any replacement choices.
    pub(super) fn commit_land_play(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        tapped: bool,
    ) {
        let controller = (self.state[object].owner != player).then_some(player);
        let from = self.state.zones.zone_of(object);
        if from.is_none() {
            self.remember_outside_game_play(object);
        }
        self.start_public_land_play(player, object);
        self.state.record_land_play();
        if from != Some(ZoneType::Hand) {
            super::turn::saturating_bump(
                &mut self
                    .state
                    .record_player(player, PlayerHistoryFact::PlaysOutsideHand)
                    .plays_outside_hand,
                1,
            );
        }
        if crate::cards::content_pack::spell_face(&self.state[object], profile)
            .is_some_and(|face| face.types.is_creature())
        {
            self.end_next_creature_cast_flash(player);
        }
        if self.state.zones.zone_of(object) == Some(ZoneType::Exile) {
            self.emit_trigger_event(GameEvent::ExiledCardPlayed {
                player,
                exiled: object,
            });
        }
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.batch = Some(self.event_batch(
            EventBinding::None,
            [self.zone_move_proposal(
                object,
                ZoneType::Battlefield,
                ZoneEntry {
                    controller,
                    tapped,
                    face: EntryFace::played_as(profile, &self.state[object]),
                    library_departure: LibraryDeparture::top_if(self.is_library_top(object)),
                    ..Default::default()
                },
            )],
        ));
        if let Some(card) = self.state.card_of(object) {
            frame.completion = FrameCompletion::PlayLand { card, from };
        }
        self.run_frame(frame);
    }

    pub(crate) fn cast_spell_action(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        selected: Option<PlayRoute>,
        profile: SpellProfile,
    ) -> Result<(), AgentError> {
        self.state
            .object(object)
            .map_err(|_| AgentError("spell must name a current object".into()))?;
        let cast = self.priority_play(player, object, selected, profile, false)?;
        if self.has_instant_timing(player, object, cast) {
            if !self.can_cast_instants(player) {
                return Err(AgentError("cannot cast instant now".to_string()));
            }
        } else if !self.can_cast_sorceries(player) {
            return Err(AgentError(
                "cannot cast sorcery-speed spell now".to_string(),
            ));
        }

        self.begin_cast(player, object, cast)
    }

    /// CR 601.2b — choose the free cast before announcing X (or a replicate
    /// count), then choose other costs before modes and targets.
    pub(super) fn begin_cast(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        if self.nonmana_priority_locked(player) || self.cast_source_prohibited(player, object) {
            return Err(AgentError("casting this spell is prohibited".into()));
        }
        if self.with_layer_board(|board| !board.play_rules[player.0].cast_prohibitions.is_empty())
            && !self.free_cast_offered(player, object, cast)
        {
            let board = self.layer_board();
            self.check_cast_prohibitions(
                player,
                object,
                cast,
                &board.play_rules[player.0].cast_prohibitions,
            )?;
        }
        self.announce(Announcement::Spell, |game| {
            let (object, cast) = game.announce_spell_on_stack(player, object, cast)?;
            match game.settle_free_cast_choice(player, object, cast) {
                Some(fixed) => game.after_free_cast_choice(player, object, fixed),
                None => {
                    game.pending_choice = Some(PendingChoice::FreeCastChoice {
                        player,
                        object,
                        cast,
                    });
                    Ok(())
                }
            }
        })
    }

    pub(crate) fn free_cast_choice_action(
        &mut self,
        player: PlayerId,
        use_free: bool,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::FreeCastChoice {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no free cast choice is pending".into()));
        };
        if chooser != player {
            return Err(AgentError("wrong player for free cast choice".into()));
        }
        self.pending_choice = None;
        let chosen = if use_free {
            cast.without_mana_cost().ok_or_else(|| {
                AgentError("free cast conflicts with the chosen alternative".into())
            })?
        } else {
            cast
        };
        self.after_free_cast_choice(player, object, chosen)
    }

    fn after_free_cast_choice(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        if self.cast_needs_x_announcement(object, cast) {
            self.pending_choice = Some(PendingChoice::AnnounceX {
                player,
                object,
                cast,
            });
            return Ok(());
        }
        self.begin_cast_cost_choice(player, object, cast, CastChoiceStep::Alternative(0))
    }

    /// CR 601.2a. Later choices name the stack object, while permissions and
    /// exile links still name the appearance it left.
    pub(crate) fn announce_spell_on_stack(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(ObjectId, CastChoices), AgentError> {
        let appearance = self
            .latest_appearance(object)
            .ok_or_else(|| AgentError("stale cast source".into()))?;
        let prepared_source = self.preparation_source(object);
        let cast = CastChoices {
            origin: Some(CastOrigin {
                object,
                zone: self.casting_zone(object),
                prepared_source,
            }),
            from_prepared: prepared_source.is_some(),
            ..cast
        };
        let spell = self
            .push_spell_to_stack(appearance, player, TargetAnswers::default(), cast)
            .ok_or_else(|| AgentError("spell did not move to the stack".into()))?;
        Ok((spell.into_id(), cast))
    }

    /// Announcement and read-only explanation use the selected casting cost,
    /// including a fixed zone permission that can replace a printed X.
    pub(crate) fn cast_needs_x_announcement(&self, object: ObjectId, cast: CastChoices) -> bool {
        let card = cast.spell(&self.state[object]);
        let printed_x = card.mana_cost.as_ref().is_some_and(|cost| cost.x > 0);
        let selected_x = self
            .casting_mana_cost(object, cast)
            .is_some_and(|cost| cost.x > 0);
        // CR 107.3a/b: additional X applies to a free cast when the printed
        // cost has no X; a replaced printed X is zero. Replicate announces
        // its count at the same boundary (CR 702.56a).
        let additional_x = card.required_waterbend().is_some_and(|cost| cost.x > 0)
            || card.payment_costs().any(cost_announces_x)
            || self
                .cast_play_permission(object, cast)
                .is_some_and(|permission| {
                    permission
                        .terms()
                        .additional_costs
                        .iter()
                        .any(cost_announces_x)
                });
        selected_x || (!printed_x && additional_x) || card.replicate().is_some()
    }

    /// Whether `player` can pay the total cost of `card` with `cast`'s
    /// choices, waterbending any part that allows it.
    pub(crate) fn can_pay_cast(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        self.can_pay_cast_with_targets(player, object, cast, None)
    }

    /// [`Game::can_pay_cast`] once `targets` are chosen (`None` before).
    fn can_pay_cast_with_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> bool {
        self.payable_spell_cost(player, object, cast, targets)
            .is_some()
    }

    pub(super) fn payable_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        if cast.harmonize.is_unchosen() && self.cast_harmonizes(object, cast) {
            return self.payable_harmonize_cost(player, object, cast, targets);
        }
        let moves = cast
            .origin
            .is_none()
            .then(|| self.spell_cost_reads_cast_move(player, object));
        if moves == Some(Some(true)) {
            return self.payable_announced_cost(player, object, cast, targets);
        }
        if cast.priced_modes == 0 {
            if let Some(rule) = cast.spell(&self.state[object]).spell_modes() {
                if !rule.costs.is_empty() {
                    // CR 702.172a, 702.183a: at least one priced bullet is
                    // chosen, so the cast is possible when some bullet has
                    // targets and a payable total.
                    return (0..rule.modes.len()).find_map(|mode| {
                        self.payable_mode_cost(player, object, cast, mode, targets)
                    });
                }
            }
        }
        let cost = self.payable_spell_cost_where_it_is(player, object, cast, targets);
        debug_assert!(
            moves != Some(Some(false))
                || cost == self.payable_announced_cost(player, object, cast, targets),
            "a cost modifier read the spell's move to the stack"
        );
        cost
    }

    /// CR 601.2f: the total cost is determined with the spell already on the
    /// stack (CR 601.2a). Before it is announced, a modifier that reads what
    /// its move changes (a graveyard count for a flashback spell, say) is read
    /// on a fork where it has moved; the spell no longer counts toward its own
    /// reduction.
    fn payable_announced_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        let mut announced = self.fork_unobserved();
        let (spell, cast) = announced
            .announce_spell_on_stack(player, object, cast)
            .ok()?;
        announced.payable_spell_cost(player, spell, cast, targets)
    }

    /// The first payable cost of a harmonize cast whose tap is unannounced:
    /// without a tap, then tapping each creature in turn.
    fn payable_harmonize_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        // CR 601.2a, f: the creature's power is read with the card on the
        // stack, which a power that counts graveyard cards observes.
        if cast.origin.is_none()
            && (self.with_layer_board(|board| board.arithmetic.stateful_delve())
                || self.spell_cost_reads_cast_move(player, object) == Some(true))
        {
            return self.payable_announced_cost(player, object, cast, targets);
        }
        let tapping = |harmonize| {
            let tapped = CastChoices { harmonize, ..cast };
            self.payable_spell_cost(player, object, tapped, targets)
        };
        let with_tap = || {
            let creatures = self.harmonize_creatures(player, object, cast);
            let first = |creature: &HarmonizeCreature| {
                creature
                    .like
                    .is_none()
                    .then(|| tapping(HarmonizeTap::Creature(creature.object)))
                    .flatten()
            };
            // No tap can pay for more than the strongest creature's does,
            // when that one gives up no mana.
            let strongest = creatures.iter().max_by_key(|creature| creature.reduction)?;
            if strongest.free && tapping(HarmonizeTap::Creature(strongest.object)).is_none() {
                debug_assert!(creatures.iter().all(|creature| first(creature).is_none()));
                return None;
            }
            creatures.iter().find_map(first)
        };
        let cost = tapping(HarmonizeTap::Declined).or_else(with_tap);
        debug_assert!(
            cast.origin.is_some()
                || cost == self.payable_announced_cost(player, object, cast, targets),
            "harmonize read the spell's move to the stack"
        );
        cost
    }

    /// The total with `mode`'s cost added to those already chosen.
    fn payable_mode_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        mode: usize,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        if targets.is_none() && !self.mode_has_targets(player, object, cast, mode) {
            return None;
        }
        let added = CastChoices {
            priced_modes: cast.priced_modes | mode_bit(mode),
            ..cast
        };
        self.payable_spell_cost(player, object, added, targets)
    }

    fn payable_spell_cost_where_it_is(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        // The alternatives are compiled once per query; each branch is
        // tried in printed order and passed through affordability and
        // pricing without being recomputed.
        let branches = self.spell_cost_branches(object, cast);
        if cast.additional_cost.is_none() && branches.len() > 1 {
            return branches.iter().enumerate().find_map(|(index, extra)| {
                self.payable_spell_branch(
                    player,
                    object,
                    CastChoices {
                        additional_cost: Some(index),
                        ..cast
                    },
                    targets,
                    extra,
                )
            });
        }
        let extra = branches
            .into_iter()
            .nth(cast.additional_cost.unwrap_or(0))
            .unwrap_or_default();
        self.payable_spell_branch(player, object, cast, targets, &extra)
    }

    /// Whether a modifier of `object`'s cost reads something the spell's move
    /// to the stack changes (CR 601.2a, f); `None` when no modifier applies
    /// or the spell is already there. A count of graveyard cards or of
    /// permanents does not change when the spell leaves a hand.
    pub(super) fn spell_cost_reads_cast_move(
        &self,
        player: PlayerId,
        object: ObjectId,
    ) -> Option<bool> {
        let from = self
            .state
            .zones
            .zone_of(object)
            .filter(|zone| *zone != ZoneType::Stack)?;
        let mut modified = false;
        let mut reads = |modifier: &crate::state::cost_modification::CostModification| {
            modified = true;
            modifier.reads_cast_move(from)
        };
        let reads = self.with_layer_board(|board| {
            board.play_rules[player.0]
                .spell_cost_modifiers
                .iter()
                .any(|source| reads(&source.modifier))
        }) || self.functioning_object_statics(object).any(|ability| {
            matches!(ability, StaticAbility::CostModification(modifier) if reads(modifier))
        }) || self.state.effects.has_spell_costs(player)
            && self.player_spell_modifiers(player).any(|(_, modifier)| reads(modifier));
        modified.then_some(reads)
    }

    /// [`Game::payable_spell_cost`] for `cast` with its selected additional
    /// cost branch `extra`.
    fn payable_spell_branch(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
        extra: &[CostComponent],
    ) -> Option<ManaCost> {
        if !self.nonmana_parts_payable(player, object, extra, Some(object)) {
            return None;
        }
        let life = extra
            .iter()
            .map(|part| match part {
                CostComponent::Life(life) => *life,
                _ => 0,
            })
            .sum();
        let cost = self.unpriced_spell_cost_with(object, cast, extra)?;
        // CR 702.194a: the creatures tapped for teamwork no longer make
        // mana, so the mana is checked on every board a teamwork payment can
        // leave.
        let teamwork = extra.iter().find_map(|part| match part {
            CostComponent::TapPower {
                power,
                toward: Toward::Teamwork,
                ..
            } => Some(i64::from(*power)),
            _ => None,
        });
        if let Some(power) = teamwork {
            let available: i64 = self
                .untapped_creature_powers(player, None, Toward::Teamwork)
                .map(|(_, power)| power.max(0))
                .sum();
            if available < power {
                return None;
            }
        }
        let payable = |announced| {
            let priced = self.price_spell_cost(player, object, cast, targets, announced);
            let paid = match teamwork {
                Some(power) => {
                    let help = self.spell_help(player, object, cast, &priced);
                    let model = self.payment_model_with_help(player, None, help, None, None, false);
                    let mut test = |taps: &[PermanentId]| {
                        self.with_teamwork_tapped(taps)
                            .can_pay_priced_spell(player, object, cast, &priced, life, extra)
                    };
                    self.any_teamwork_taps(
                        &model,
                        help.waterbend > 0,
                        player,
                        power,
                        &[],
                        &mut test,
                    )
                }
                None => self.can_pay_priced_spell(player, object, cast, &priced, life, extra),
            };
            paid.then_some(priced)
        };
        let hybrid = cast.hybrid.unwrap_or_default();
        let announce_pairs = self.price_depends_on_hybrid_colors(player, object, cast, &cost);
        if cost.hybrid_options(0, announce_pairs).is_none() {
            payable(cost)
        } else {
            find_payable_hybrid(&cost, announce_pairs, hybrid, &mut HashSet::new(), &payable)
        }
    }

    pub(super) fn with_teamwork_tapped(&self, taps: &[PermanentId]) -> Game {
        let mut board = self.clone();
        for &id in taps {
            board.state.tap(id);
        }
        board
    }

    /// Visit completing tap sets. Use free power first, then try the fewest
    /// creatures of each mana profile that can cover the remaining power.
    pub(super) fn any_teamwork_taps(
        &self,
        model: &PaymentModel<'_>,
        waterbend: bool,
        player: PlayerId,
        owed: i64,
        tapped: &[PermanentId],
        test: &mut dyn FnMut(&[PermanentId]) -> bool,
    ) -> bool {
        if owed <= 0 {
            return test(tapped);
        }
        let mut taps = tapped.to_vec();
        let mut owed = owed;
        let (kinds, mut plain) = self.split_teamwork_taps(model, waterbend, player, tapped);
        plain.sort_by_key(|(_, power)| std::cmp::Reverse(*power));
        for (id, power) in plain {
            if owed <= 0 {
                break;
            }
            taps.push(id);
            owed -= power;
        }
        Self::search_mana_taps(&kinds, 0, owed, &mut taps, test)
    }

    fn search_mana_taps(
        kinds: &[(i64, Vec<PermanentId>)],
        next: usize,
        owed: i64,
        taps: &mut Vec<PermanentId>,
        test: &mut dyn FnMut(&[PermanentId]) -> bool,
    ) -> bool {
        if owed <= 0 {
            return test(taps);
        }
        let Some((power, ids)) = kinds.get(next) else {
            return false;
        };
        let base = taps.len();
        let mut found = false;
        for count in 0..=ids.len() {
            if count > 0 {
                taps.push(ids[count - 1]);
            }
            let left = owed - *power * count as i64;
            if Self::search_mana_taps(kinds, next + 1, left, taps, test) {
                found = true;
                break;
            }
            if left <= 0 {
                break;
            }
        }
        taps.truncate(base);
        found
    }

    fn can_pay_priced_spell(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        cost: &ManaCost,
        life: u32,
        extra: &[CostComponent],
    ) -> bool {
        let help = self.spell_help(player, object, cast, cost);
        let pool = self.pooled_mana(player);
        let tapped_return = TappedReturn::owed(extra, Some(object));
        let graveyard = extra.iter().find_map(|component| match component {
            CostComponent::ExileFromGraveyard {
                predicate,
                remaining,
            } => Some(GraveyardExile {
                source: Some(object),
                excluded: Some(object),
                predicate: Box::new(predicate.clone()),
                count: *remaining,
            }),
            _ => None,
        });
        // CR 702.180b: the creature tapped to harmonize can't also make mana.
        let harmonizer = cast
            .harmonize
            .creature()
            .and_then(|creature| self.state.permanent_of(creature));
        // A creature tapped to conspire can't also tap for the mana.
        let taps = extra.iter().find_map(|component| match component {
            CostComponent::Tap(cost, Toward::Conspire) => Some((
                self.cost_candidates(player, How::Tapped, &cost.predicate, Asker::Source(object))
                    .filter(|&id| !self.live_permanent(id).tapped && Some(id) != harmonizer)
                    .collect::<Vec<_>>(),
                cost.count,
            )),
            _ => None,
        });
        // CR 601.2g-h: mana abilities are activated before any cost is paid,
        // so they read the graveyard as it is. The costs are then paid in any
        // order, so each card a discard or sacrifice puts into the graveyard
        // is one more card delve may exile (CR 702.66a): it pays {1} of the
        // generic part and nothing else.
        let payable = |game: &Game, arrivals: usize, sacrifice: Option<(&[PermanentId], usize)>| {
            let cost = help.cost_after_arrivals(cost, arrivals);
            game.payable_with_help_and_life(
                player,
                &pool,
                &cost,
                CostPermissionContext::from_help(help).with_reserved_tap(harmonizer),
                life.into(),
                sacrifice,
                graveyard.clone().and_then(|mut cost| {
                    // Each discarded card is one more the cost may exile.
                    cost.count = cost
                        .count
                        .saturating_sub(u8::try_from(arrivals).unwrap_or(u8::MAX));
                    (!game.graveyard_holds(player, &cost)).then_some(cost)
                }),
                tapped_return.clone(),
                taps.as_ref()
                    .map(|(candidates, count)| (candidates.as_slice(), *count)),
            )
        };
        let discards = extra
            .iter()
            .filter(|part| {
                matches!(
                    part,
                    CostComponent::Discard | CostComponent::DiscardMatching(_)
                )
            })
            .count();
        let discarded = if discards > 0 && (help.delve.is_some() || graveyard.is_some()) {
            self.discard_candidates(player, Some(object))
                .filter(|card| self.joins_graveyard_unreplaced(player, *card, ZoneType::Hand))
                .take(discards)
                .count()
        } else {
            0
        };
        let sacrifice = extra.iter().find_map(|part| match part {
            CostComponent::Sacrifice(cost, toward) => Some((How::Sacrificed, cost, *toward)),
            CostComponent::ReturnToHand(cost, toward) if !cost.predicate.tapped => {
                Some((How::Returned, cost, *toward))
            }
            _ => None,
        });
        let food;
        let (how, sacrifice, toward, asker) = if let Some((how, cost, toward)) = sacrifice {
            (how, cost, toward, Asker::Source(object))
        } else if extra
            .iter()
            .any(|part| matches!(part, CostComponent::Forage { .. }))
        {
            // Forage can instead exile three cards, including discards.
            if self.forage_by_exile_payable(
                player,
                object,
                discarded,
                help.delve.is_some(),
                &payable,
            ) {
                return true;
            }
            food = forage_food_cost();
            (How::Sacrificed, &food, Toward::Forage, Asker::Rules)
        } else {
            return payable(self, discarded, None);
        };
        let granter = (toward == Toward::BeamMeUp)
            .then(|| self.granted_beam_source(object, cast))
            .flatten();
        let mut candidates = self
            .cost_candidates(player, how, &sacrifice.predicate, asker)
            .filter(|&id| Some(id) != granter && self.can_pay_toward(id, toward));
        if granter.is_some() && sacrifice.count == 1 && pool.can_pay(cost) {
            // One payable return proves the cast can be offered. Payment itself
            // still enumerates every choice, including mana-producing creatures.
            let Some(first) = candidates.next() else {
                return false;
            };
            if payable(self, discarded, Some((&[first], 1))) {
                return true;
            }
        }
        let candidates: Vec<_> = candidates.collect();
        payable(self, discarded, Some((&candidates, sacrifice.count)))
    }

    /// Whether `player` can forage for `spell` by exiling three graveyard
    /// cards and still pay the rest. `discarded` cards a discard cost puts
    /// into the graveyard can be among the three. With delve the cards forage
    /// exiles are not there to delve: the rest is asked on a fork without
    /// them.
    fn forage_by_exile_payable(
        &self,
        player: PlayerId,
        spell: ObjectId,
        discarded: usize,
        delve: bool,
        payable: &dyn Fn(&Game, usize, Option<(&[PermanentId], usize)>) -> bool,
    ) -> bool {
        let graveyard = self.graveyard_payers(player, spell);
        let needed = usize::from(FORAGE_CARDS);
        if graveyard.len() + discarded < needed {
            return false;
        }
        let from_graveyard = needed.saturating_sub(discarded);
        if from_graveyard == 0 || !delve {
            return payable(self, discarded.saturating_sub(needed), None);
        }
        let mut fork = self.clone();
        for card in &graveyard[..from_graveyard] {
            if let Some(appearance) = fork.latest_appearance(*card) {
                let _ = fork.move_appearance(appearance, ZoneType::Exile);
            }
        }
        payable(&fork, 0, None)
    }

    /// CR 601.3a allows proposing an X spell if any legal announcement is permitted.
    pub(super) fn check_cast_prohibitions(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        prohibitions: &[CastProhibition],
    ) -> Result<(), AgentError> {
        if self.cast_needs_x_announcement(object, cast) {
            if self
                .legal_x_values(player, object, cast, XAnnouncements::Scan(0..=u8::MAX))
                .next()
                .is_none()
            {
                return Err(AgentError("no legal value of X".into()));
            }
        } else if cast.prohibited_by(self, object, prohibitions) {
            return Err(AgentError("the spell can't be cast".into()));
        }
        Ok(())
    }

    /// Legal announcements within the requested range. Cast prohibitions can
    /// leave gaps among the payable values, and so can mana restricted to
    /// large mana values.
    pub(super) fn legal_x_values(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        request: XAnnouncements,
    ) -> impl Iterator<Item = u8> + '_ {
        // "X targets" (CR 601.2c): every exact-X clause must have X candidates.
        let spell = cast.spell(&self.state[object]);
        let target_limit = spell
            .target_requirements()
            .iter()
            .filter(|requirement| requirement.exact_x())
            .map(|requirement| {
                self.legal_spell_targets(player, object, spell, requirement)
                    .count()
            })
            .min()
            .unwrap_or(usize::MAX);
        let payable = move |x| self.can_pay_cast(player, object, self.announced(object, cast, x));
        // "X can't be greater than ..." (CR 107.3a).
        let cost_limit = spell
            .payment_costs()
            .filter_map(|cost| match cost {
                PaymentCost::BlightX { max } => {
                    let frame = self.cost_frame(player, Some(object));
                    Some(self.effect_value(max, &frame).max(0) as usize)
                }
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX);
        let limit = u8::try_from(target_limit.min(cost_limit)).unwrap_or(u8::MAX);
        let (candidates, checked) = match request {
            XAnnouncements::Menu if spell.payment_costs().any(cost_announces_x) => {
                let (mut low, mut high) = (0, limit);
                while low < high {
                    let mid = low + (high - low).div_ceil(2);
                    if payable(mid) {
                        low = mid;
                    } else {
                        high = mid - 1;
                    }
                }
                (0..=low, true)
            }
            XAnnouncements::Menu => (0..=limit, false),
            XAnnouncements::Scan(range) => (*range.start()..=limit.min(*range.end()), false),
        };
        // Payability is monotone in X only once the mana value reaches the
        // restriction (CR 106.6): below `reach`, an unpayable X is a gap
        // rather than the end.
        let reach = spell.mana_cost.as_ref().map_or(0, |cost| {
            if cost.x == 0 {
                0
            } else {
                self.restricted_spend_mana_value(player)
                    .saturating_sub(cost.mana_value)
            }
        });
        let board = self.layer_board();
        candidates
            .take_while(move |&x| checked || x == 0 || x < reach || payable(x))
            // `take_while` already probed everything from `reach` up.
            .filter(move |&x| checked || x >= reach || payable(x))
            .filter(move |&x| {
                let prohibitions = &board.play_rules[player.0].cast_prohibitions;
                prohibitions.is_empty()
                    || !self
                        .announced(object, cast, x)
                        .prohibited_by(self, object, prohibitions)
            })
    }

    /// `cast` with the announced number `n` recorded where the spell reads
    /// it: a replicate count for a replicate spell, X otherwise.
    fn announced(&self, object: ObjectId, cast: CastChoices, n: u8) -> CastChoices {
        if cast.spell(&self.state[object]).replicate().is_some() {
            CastChoices {
                replicate: n,
                ..cast
            }
        } else {
            CastChoices { x: n, ..cast }
        }
    }

    /// Announce X for the pending cast, then continue the pipeline.
    pub(crate) fn announce_x_action(
        &mut self,
        player: PlayerId,
        x: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AnnounceX {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no X announcement is pending".into()));
        };
        let x = u8::try_from(x).map_err(|_| AgentError("X is too large".into()))?;
        if chooser != player
            || self
                .legal_x_values(player, object, cast, XAnnouncements::Scan(x..=x))
                .next()
                .is_none()
        {
            return Err(AgentError("illegal value of X".into()));
        }
        self.pending_choice = None;
        self.begin_cast_cost_choice(
            player,
            object,
            self.announced(object, cast, x),
            CastChoiceStep::Alternative(0),
        )
    }

    /// CR 601.2b — offer the optional additional cost when the total cost
    /// including it is payable.
    fn begin_cast_cost_choice(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        step: CastChoiceStep,
    ) -> Result<(), AgentError> {
        match self.settle_cast_cost_choice(player, object, cast, step) {
            SettledChoice::Fixed(fixed) => self.begin_mode_selection(player, object, fixed),
            SettledChoice::Ask { cast, step } => {
                self.pending_choice = Some(PendingChoice::CastCostChoice {
                    player,
                    object,
                    cast,
                    step,
                });
                Ok(())
            }
        }
    }

    /// Quote the casting cost only when the remaining announcements cannot
    /// change it.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn fixed_cast_price(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        let cast = self.settle_free_cast_choice(player, object, cast)?;
        if self.cast_needs_x_announcement(object, cast) {
            return None;
        }
        let cast =
            self.fixed_cast_cost_choices(player, object, cast, CastChoiceStep::Alternative(0))?;
        if self.spell_priced_by_targets(object, cast)
            || self.cast_harmonizes(object, cast)
            || (cast.priced_modes == 0
                && cast
                    .spell(&self.state[object])
                    .spell_modes()
                    .is_some_and(|modes| !modes.costs.is_empty()))
            || self.spell_cost_branches(object, cast).len() > 1
            || self.hybrid_options(player, object, cast).is_some()
        {
            return None;
        }
        self.effective_spell_cost(player, object, cast, None)
    }

    pub(crate) fn fixed_cast_cost_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        step: CastChoiceStep,
    ) -> Option<CastChoices> {
        match self.settle_cast_cost_choice(player, object, cast, step) {
            SettledChoice::Fixed(cast) => Some(cast),
            SettledChoice::Ask { .. } => None,
        }
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn cast_price_after_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        step: CastChoiceStep,
    ) -> Option<ManaCost> {
        let cast = match self.settle_cast_cost_choice(player, object, cast, step) {
            SettledChoice::Fixed(cast) => cast,
            SettledChoice::Ask { cast, .. } => {
                // Quote the current route if it can still finish as
                // priced. The next prompt prices its remaining choices.
                self.payable_cast_branch(player, object, cast)?;
                cast
            }
        };
        self.effective_spell_cost(player, object, cast, None)
    }

    fn settle_cast_cost_choice(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        step: CastChoiceStep,
    ) -> SettledChoice {
        let cast = match step {
            CastChoiceStep::Alternative(start) => {
                match self.settle_alternative_costs(player, object, cast, start) {
                    SettledChoice::Fixed(cast) => cast,
                    ask => return ask,
                }
            }
            CastChoiceStep::Additional => cast,
            CastChoiceStep::Casualty(start) => {
                return self.settle_casualty(player, object, cast, start)
            }
            CastChoiceStep::Conspire => return self.settle_conspire(player, object, cast),
        };
        let cast = match self.tail_cast_cost(player, object, cast) {
            None => cast,
            Some(option) => {
                let paid = cast.answer_additional(option, true);
                if self.payable_cast_branch(player, object, paid).is_none() {
                    cast
                } else if self.payable_cast_branch(player, object, cast).is_some() {
                    return SettledChoice::Ask {
                        cast,
                        step: CastChoiceStep::Additional,
                    };
                } else {
                    paid
                }
            }
        };
        self.settle_casualty(player, object, cast, 0)
    }

    /// Ask about the first casualty instance from `start` on that can be paid
    /// beside the costs already chosen. Declining is then always legal.
    fn settle_casualty(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        start: usize,
    ) -> SettledChoice {
        let payable = (start..self.casualty_instances(player, object, cast).len()).find(|&index| {
            self.payable_cast_branch(player, object, cast.pay_casualty(index))
                .is_some()
        });
        match payable {
            Some(index) => SettledChoice::Ask {
                cast,
                step: CastChoiceStep::Casualty(index),
            },
            None => self.settle_conspire(player, object, cast),
        }
    }

    /// The instances of casualty `object` has as `player` casts it, one per
    /// granting static, up to the eight `CastChoices` can record.
    pub(crate) fn casualty_instances(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<CasualtyInstance> {
        let mut instances = Vec::new();
        if !self.with_layer_board(|board| board.static_kinds.spells_have_casualty) {
            return instances;
        }
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::SpellsHaveCasualty { predicate, power } = ability {
                if instances.len() < u8::BITS as usize
                    && cast.matches_spell(self, object, predicate, Asker::Source(source.object))
                {
                    instances.push(CasualtyInstance {
                        source: source.object,
                        power: *power,
                    });
                }
            }
        });
        instances
    }

    /// The paid casualty instances of `cast`.
    fn paid_casualty(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> impl Iterator<Item = CasualtyInstance> {
        let instances = if cast.casualty == 0 {
            Vec::new()
        } else {
            self.casualty_instances(self.caster_of(object, cast), object, cast)
        };
        instances
            .into_iter()
            .enumerate()
            .filter(move |(index, _)| cast.casualty & (1 << index) != 0)
            .map(|(_, instance)| instance)
    }

    /// A complete cost branch must leave a legal choice of modes and targets.
    fn payable_cast_branch(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        let spell = cast.spell(&self.state[object]);
        if !self.spell_targets_available(player, object, cast, &spell.target_clauses()) {
            return None;
        }
        if let Some(rule) = spell.spell_modes() {
            // For a choose-one tier, pricing can prove mode legality too.
            let priced_by_mode = !rule.costs.is_empty()
                && rule.up_to.is_none()
                && rule.when_kicked.is_none()
                && cast.priced_modes == 0
                && self.spell_cost_reads_cast_move(player, object) != Some(true);
            if !priced_by_mode
                && matches!(
                    self.spell_mode_selection(player, object, cast, &[]),
                    ModeSelection::Impossible
                )
            {
                return None;
            }
        }
        self.payable_spell_cost(player, object, cast, None)
    }

    pub(super) fn payable_cast_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        self.cast_tail_cost(player, object, cast).or_else(|| {
            self.payable_alternative_branches(player, object, cast, 0)
                .next()
                .map(|(_, _, cost)| cost)
        })
    }

    /// The first payable continuation once alternative costs are settled.
    fn cast_tail_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        self.payable_cast_branch(player, object, cast).or_else(|| {
            let option = self.tail_cast_cost(player, object, cast)?;
            let paid = cast.answer_additional(option, true);
            self.payable_cast_branch(player, object, paid)
        })
    }

    /// The yes-or-no additional cost the pending choice asks about: the
    /// first open cost by [`AdditionalCost::tail_choice_rank`].
    fn tail_cast_cost(
        &self,
        _player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<&AdditionalCost> {
        let spell = cast.spell(&self.state[object]);
        spell
            .additional_costs
            .iter()
            .filter_map(|cost| Some((cost.tail_choice_rank()?, cost)))
            .filter(|(_, cost)| Self::additional_cost_open(cost, cast))
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, cost)| cost)
    }

    /// Whether `cost` may be offered as a yes-or-no choice now.
    fn additional_cost_open(cost: &AdditionalCost, cast: CastChoices) -> bool {
        match cost {
            AdditionalCost::FlashSurcharge(_) => !cast.flash_surcharge && !cast.resolving,
            AdditionalCost::Kicker(_)
            | AdditionalCost::Optional(_)
            | AdditionalCost::Bargain
            | AdditionalCost::Gift(_) => !cast.kicked,
            AdditionalCost::Pay(_) | AdditionalCost::Replicate(_) => false,
        }
    }

    /// Whether the alternative `cost` may be offered now (CR 118.9a): none
    /// is chosen yet, X is not announced, and its condition holds. Sneak is
    /// available only during the caster's own declare blockers step.
    fn alternative_open(
        &self,
        player: PlayerId,
        cost: &AlternativeCost,
        cast: CastChoices,
        spell: &PrintedCharacteristics,
    ) -> bool {
        permits_alternative_cost(cast, spell)
            && cost.text_swap().is_none()
            && cost
                .condition()
                .is_none_or(|condition| self.check_static_condition(condition, player))
            && (cost.keyword() != Some(PlayKeyword::Sneak) || self.can_sneak(player))
    }

    /// Who casts `object` under `cast`: the holder of the play grant it is
    /// cast through (possibly an opponent), else its owner casting from hand.
    pub(crate) fn caster_of(&self, object: ObjectId, cast: CastChoices) -> PlayerId {
        if cast.origin.is_some() {
            if let Some(spell) = self.spell_on_stack(object) {
                return spell.controller;
            }
        }
        if let Some(PlayRoute::Grant(key)) = cast.route {
            if let Some(caster) = self
                .grant_by_key(object, key)
                .and_then(|grant| self.grant_player(grant))
            {
                return caster;
            }
        }
        self.state[object].owner
    }

    /// The cost the pending cost choice asks about at `step`.
    pub(crate) fn describe_cast_cost<T>(
        &self,
        object: ObjectId,
        cast: CastChoices,
        step: CastChoiceStep,
        describe: impl FnOnce(Option<CastCostPrompt<'_>>) -> T,
    ) -> T {
        match step {
            CastChoiceStep::Alternative(index) => {
                let alternative = self.alternative_costs(object, cast).into_iter().nth(index);
                describe(alternative.as_ref().map(CastCostPrompt::Alternative))
            }
            CastChoiceStep::Additional => describe(
                self.tail_cast_cost(self.caster_of(object, cast), object, cast)
                    .map(CastCostPrompt::Additional),
            ),
            CastChoiceStep::Casualty(index) => describe(
                self.casualty_instances(self.caster_of(object, cast), object, cast)
                    .get(index)
                    .copied()
                    .map(CastCostPrompt::Casualty),
            ),
            CastChoiceStep::Conspire => describe(Some(CastCostPrompt::Conspire)),
        }
    }

    /// The free-cast grants on `player` that cover this spell.
    fn matching_free_cast_grants(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> impl Iterator<Item = Timestamp> + '_ {
        self.player_effects(player)
            .filter_map(move |effect| match &effect.modification {
                Modification::NextSpellFree(predicate)
                    if cast.matches_spell(self, object, predicate, Asker::Rules) =>
                {
                    Some(effect.timestamp)
                }
                _ => None,
            })
    }

    /// A free-cast grant supplies an alternative cost. Optional additional
    /// costs remain available after selecting it (CR 118.9a, d).
    pub(super) fn free_cast_offered(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        if cast.resolving
            || self
                .matching_free_cast_grants(player, object, cast)
                .next()
                .is_none()
        {
            return false;
        }
        permits_alternative_cost(cast, cast.spell(&self.state[object]))
    }

    pub(super) fn settle_free_cast_choice(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<CastChoices> {
        if !self.free_cast_offered(player, object, cast) {
            return Some(cast);
        }
        let board = self.layer_board();
        let prohibitions = &board.play_rules[player.0].cast_prohibitions;
        let free = cast.without_mana_cost()?;
        if self
            .free_cast_branch_cost(player, object, free, prohibitions)
            .is_none()
        {
            return Some(cast);
        }
        self.free_cast_branch_cost(player, object, cast, prohibitions)
            .is_none()
            .then_some(free)
    }

    /// Whether a free-cast or paid-cast answer has a legal continuation.
    /// Declining the free cast still allows other alternative costs.
    pub(super) fn free_cast_branch_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        prohibitions: &[CastProhibition],
    ) -> Option<ManaCost> {
        let price = |cast: CastChoices| {
            if cast.prohibited_by(self, object, prohibitions) {
                return None;
            }
            self.payable_cast_cost(player, object, cast)
        };
        price(cast).or_else(|| {
            if prohibitions.is_empty() && self.restricted_spend_mana_value(player) == 0 {
                return None;
            }
            self.nonzero_x_cost(player, object, cast, price)
        })
    }

    /// The mana value a spell must reach before all of `player`'s mana can
    /// pay for it (CR 106.6), 0 when none is restricted this way. Only pooled
    /// mana counts: `mana_value_restricted_mana_is_pooled_before_casting`
    /// keeps the restriction off mana abilities, which could make it mid-cast.
    pub(super) fn restricted_spend_mana_value(&self, player: PlayerId) -> u8 {
        self.state.players[player.0]
            .mana_pool
            .mana()
            .max_spell_min_mana_value()
    }

    /// `price` of the first legal nonzero X. A spell unpayable at X=0 can
    /// still be cast with mana restricted to large mana values (CR 106.6).
    pub(super) fn nonzero_x_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        price: impl Fn(CastChoices) -> Option<ManaCost>,
    ) -> Option<ManaCost> {
        if !self.cast_needs_x_announcement(object, cast) {
            return None;
        }
        self.legal_x_values(player, object, cast, XAnnouncements::Scan(1..=u8::MAX))
            .find_map(|x| price(self.announced(object, cast, x)))
    }

    /// Offer the alternative costs from `start` on. `Fixed` continues to the
    /// additional costs, with an alternative taken when declining leaves no
    /// payable cast.
    fn settle_alternative_costs(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        start: usize,
    ) -> SettledChoice {
        let mut payable = self.payable_alternative_branches(player, object, cast, start);
        let Some((first, index, _)) = payable.next() else {
            return SettledChoice::Fixed(cast);
        };
        // Declining can lead to another alternative or the normal cost.
        if self.cast_tail_cost(player, object, cast).is_some() || payable.next().is_some() {
            SettledChoice::Ask {
                cast,
                step: CastChoiceStep::Alternative(index),
            }
        } else {
            SettledChoice::Fixed(first)
        }
    }

    /// The alternatives from `start` on that are open and leave a payable
    /// cast, with the cast that takes each and its index.
    fn payable_alternative_branches(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        start: usize,
    ) -> impl Iterator<Item = (CastChoices, usize, ManaCost)> + '_ {
        let costs = if cast.alternative.is_none() {
            self.alternative_costs(object, cast)
        } else {
            Vec::new()
        };
        (start..costs.len()).filter_map(move |index| {
            let spell = cast.spell(&self.state[object]);
            if !self.alternative_open(player, &costs[index], cast, spell) {
                return None;
            }
            let accepted = cast.choose_alternative(CastAlternative::Cost(index))?;
            self.cast_tail_cost(player, object, accepted)
                .map(|cost| (accepted, index, cost))
        })
    }

    /// The alternative costs a cast may take: the printed ones in printed
    /// order, then each functioning grant to the caster in announcement order
    /// (CR 118.9a, 601.2b), deduplicated by value. Cleave is bound to its face and
    /// never offered here.
    pub(crate) fn alternative_costs(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<AlternativeCost> {
        let mut costs = Vec::new();
        let mut visit = |cost: &AlternativeCost| {
            if cost.text_swap().is_none() && !costs.contains(cost) {
                costs.push(cost.clone());
            }
        };
        cast.spell(&self.state[object])
            .alternative_costs
            .iter()
            .for_each(&mut visit);
        if self.with_layer_board(|board| board.static_kinds.spells_have_alternative) {
            let caster = self.caster_of(object, cast);
            self.for_each_functioning_static(None, |source, ability| {
                if let StaticAbility::SpellsHaveAlternative {
                    who,
                    predicate,
                    cost,
                } = ability
                {
                    if who.includes(source.controller, caster)
                        && cast.matches_spell(self, object, predicate, Asker::Source(source.object))
                    {
                        visit(cost);
                    }
                }
            });
        }
        costs
    }

    /// The alternative cost `cast` took from the list, if it took one.
    pub(crate) fn chosen_alternative(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<AlternativeCost> {
        match cast.alternative? {
            CastAlternative::Cost(index) => {
                self.alternative_costs(object, cast).into_iter().nth(index)
            }
            _ => None,
        }
    }

    /// The keyword a cast is recorded with (`cast_with`): its alternative
    /// cost's keyword, Warp, or the play permission's keyword.
    pub(crate) fn cast_keyword(&self, object: ObjectId, cast: CastChoices) -> Option<PlayKeyword> {
        if cast.window_keyword.is_some() {
            return cast.window_keyword;
        }
        match cast.alternative {
            Some(CastAlternative::Cost(_)) => self
                .chosen_alternative(object, cast)
                .and_then(|cost| cost.keyword()),
            Some(CastAlternative::Warp) => Some(PlayKeyword::Warp),
            _ => self
                .cast_play_permission(object, cast)
                .as_ref()
                .and_then(PlayPermission::keyword),
        }
    }

    /// The non-mana cost the cast pays with its mana: its chosen alternative
    /// cost's, or the play permission's (sneak granted to a card).
    pub(crate) fn cast_nonmana(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<crate::state::ability::PaymentCost> {
        match self.chosen_alternative(object, cast) {
            Some(cost) => cost.nonmana(),
            None => self
                .cast_play_permission(object, cast)
                .and_then(|permission| permission.terms().cost.nonmana()),
        }
    }

    /// Whether the cast takes sneak, printed or granted (CR 702.190a).
    pub(crate) fn cast_sneaks(&self, object: ObjectId, cast: CastChoices) -> bool {
        self.cast_keyword(object, cast) == Some(PlayKeyword::Sneak)
    }

    fn alternative_cost_available(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        self.payable_alternative_branches(player, object, cast, 0)
            .next()
            .is_some()
    }

    /// Resolve the pending cast cost choice, then continue the pipeline.
    pub(crate) fn cast_cost_choice_action(
        &mut self,
        player: PlayerId,
        pay: bool,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::CastCostChoice {
            player: chooser,
            object,
            cast,
            step,
        }) = self.pending_choice
        else {
            return Err(AgentError("no cast cost choice is pending".to_string()));
        };
        if chooser != player {
            return Err(AgentError("wrong player for cast cost choice".to_string()));
        }
        match step {
            CastChoiceStep::Alternative(index) => {
                let (answered, next) = cast.answer_alternative(index, pay)?;
                self.pending_choice = None;
                // Taking an alternative settles them; declining offers the next.
                self.begin_cast_cost_choice(player, object, answered, next)
            }
            CastChoiceStep::Additional => {
                let answered = self
                    .tail_cast_cost(player, object, cast)
                    .map(|cost| cast.answer_additional(cost, pay))
                    .ok_or_else(|| AgentError("no optional cost to choose".into()))?;
                self.pending_choice = None;
                self.begin_cast_cost_choice(player, object, answered, CastChoiceStep::Casualty(0))
            }
            CastChoiceStep::Casualty(index) => {
                let answered = if pay { cast.pay_casualty(index) } else { cast };
                self.pending_choice = None;
                let next = CastChoiceStep::Casualty(index + 1);
                self.begin_cast_cost_choice(player, object, answered, next)
            }
            CastChoiceStep::Conspire => {
                self.pending_choice = None;
                if !pay {
                    return self.begin_mode_selection(player, object, cast);
                }
                let paid = CastChoices {
                    conspire: cast.conspire + 1,
                    ..cast
                };
                self.begin_cast_cost_choice(player, object, paid, CastChoiceStep::Conspire)
            }
        }
    }

    /// The generic part of `card`'s total cost that `cast` lets `player`
    /// pay by waterbending: a required waterbend additional cost, an
    /// optional one once chosen, or all of a cost granted as
    /// "waterbending {X}" (Hama).
    pub(crate) fn cast_waterbend_generic(&self, object: ObjectId, cast: CastChoices) -> u8 {
        let card_ref = cast.spell(&self.state[object]);
        let kicker = card_ref.optional_payment().filter(|_| cast.kicked);
        let waterbend = card_ref
            .payment_costs()
            .chain(kicker)
            .fold(0u8, |sum, cost| {
                sum.saturating_add(cost.waterbend_generic(cast.x))
            });
        let granted = self
            .cast_play_permission(object, cast)
            .is_some_and(|permission| permission.terms().cost == PlayCost::WaterbendManaValue);
        if granted {
            u8::MAX
        } else {
            waterbend
        }
    }

    /// How `player` may pay part of `cost`, the mana of the spell `object`,
    /// without mana: its own and granted convoke, improvise and delve, and
    /// the waterbend generic it announced.
    pub(crate) fn spell_help(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        cost: &ManaCost,
    ) -> Help {
        let mut help = Help {
            waterbend: self
                .cast_waterbend_generic(object, cast)
                .min(cost.generic()),
            ..Default::default()
        };
        let mut grant = |assist| match assist {
            ManaPaymentAssist::Convoke => help.convoke = true,
            ManaPaymentAssist::Improvise => help.improvise = true,
            ManaPaymentAssist::Delve => help.delve = Some(object),
        };
        cast.spell(&self.state[object])
            .mana_assists
            .iter()
            .for_each(&mut grant);
        if self.with_layer_board(|board| board.static_kinds.spells_have_assist) {
            self.for_each_functioning_static(Some(player), |source, ability| {
                if let StaticAbility::SpellsHaveAssist { predicate, assist } = ability {
                    if cast.matches_spell(self, object, predicate, Asker::Source(source.object)) {
                        grant(*assist);
                    }
                }
            });
        }
        help
    }

    pub(super) fn spell_mode_selection(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen: &[usize],
    ) -> ModeSelection {
        let spell = cast.spell(&self.state[object]);
        let Some(rule) = spell.spell_modes() else {
            return ModeSelection::Complete;
        };
        let mode_legal = |mode| self.spell_mode_legal(player, object, cast, rule, mode);
        match rule.fixed_for(cast.kicked) {
            Some(fixed) if chosen.is_empty() => {
                if fixed.into_iter().all(mode_legal) {
                    ModeSelection::Complete
                } else {
                    ModeSelection::Impossible
                }
            }
            _ => self.mode_selection(player, rule, chosen, i32::from(cast.x), mode_legal),
        }
    }

    fn spell_mode_legal(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        rule: &Modes,
        mode: usize,
    ) -> bool {
        if rule.costs.is_empty() {
            self.mode_has_targets(player, object, cast, mode)
        } else {
            self.payable_mode_cost(player, object, cast, mode, None)
                .is_some()
        }
    }

    fn mode_has_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        mode: usize,
    ) -> bool {
        let requirements = cast
            .spell(&self.state[object])
            .target_clauses_for_modes(&[mode]);
        self.spell_targets_available(player, object, cast, &requirements)
    }

    fn begin_mode_selection(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        mut cast: CastChoices,
    ) -> Result<(), AgentError> {
        if cast.harmonize.is_unchosen() && self.cast_harmonizes(object, cast) {
            match self.harmonize_options(player, object, cast).as_slice() {
                [] => return Err(AgentError("no payable harmonize cost".into())),
                &[harmonize] => cast.harmonize = harmonize,
                _ => {
                    self.pending_choice = Some(PendingChoice::HarmonizeTap {
                        player,
                        object,
                        cast,
                    });
                    return Ok(());
                }
            }
        }
        if cast.additional_cost.is_none() && self.spell_cost_branches(object, cast).len() > 1 {
            match self.spell_cost_options(player, object, cast).as_slice() {
                [] => return Err(AgentError("no payable additional cost".into())),
                [index] => {
                    return self.begin_mode_selection(
                        player,
                        object,
                        CastChoices {
                            additional_cost: Some(*index),
                            ..cast
                        },
                    );
                }
                _ => {
                    self.pending_choice = Some(PendingChoice::AdditionalCost {
                        player,
                        object,
                        cast,
                    });
                    return Ok(());
                }
            }
        }
        while self.hybrid_options(player, object, cast).is_some() {
            match self.payable_hybrid_options(player, object, cast) {
                [false, false] => return Err(AgentError("no payable hybrid cost".into())),
                [true, true] => {
                    self.pending_choice = Some(PendingChoice::AnnounceHybrid {
                        player,
                        object,
                        cast,
                    });
                    return Ok(());
                }
                [_, second] => {
                    cast = self
                        .cast_with_hybrid_side(player, object, cast, usize::from(second))
                        .unwrap();
                }
            }
        }
        self.advance_spell_modes(player, object, cast, Vec::new())
    }

    /// Whether this cast uses a harmonize permission, printed or granted.
    pub(crate) fn cast_harmonizes(&self, object: ObjectId, cast: CastChoices) -> bool {
        cast.route.is_some() && self.cast_keyword(object, cast) == Some(PlayKeyword::Harmonize)
    }

    /// Each creature `player` may tap to harmonize `object`. Tapping is not a
    /// {T} cost, so summoning sickness doesn't matter (CR 302.6). Two of equal
    /// power are alike when their taps give up the same mana.
    fn harmonize_creatures(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<HarmonizeCreature> {
        let creatures: Vec<_> = self
            .iter_battlefield_permanents(player)
            .filter(|&id| !self.live_permanent(id).tapped)
            .filter_map(|id| {
                let view = self.characteristics(id);
                view.is_creature()
                    .then(|| (id, i64::from(harmonize_power(&view))))
            })
            .collect();
        let uses = self.spell_tap_uses(player, object, cast, &creatures);
        creatures
            .iter()
            .zip(uses)
            .map(|(&(id, reduction), tap)| HarmonizeCreature {
                object: self.live_permanent(id).object,
                reduction,
                like: tap.like,
                free: tap.free,
            })
            .collect()
    }

    /// Declining, then each creature whose tap leaves the cast payable
    /// (CR 601.2h).
    pub(crate) fn harmonize_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<HarmonizeTap> {
        let payable =
            |harmonize| self.can_pay_cast(player, object, CastChoices { harmonize, ..cast });
        let mut options = Vec::new();
        if payable(HarmonizeTap::Declined) {
            options.push(HarmonizeTap::Declined);
        }
        let creatures = self.harmonize_creatures(player, object, cast);
        let mut answers: Vec<bool> = Vec::with_capacity(creatures.len());
        for creature in creatures {
            let tap = HarmonizeTap::Creature(creature.object);
            let answer = creature
                .like
                .map_or_else(|| payable(tap), |like| answers[like]);
            debug_assert_eq!(answer, payable(tap), "like creatures pay differently");
            if answer {
                options.push(tap);
            }
            answers.push(answer);
        }
        options
    }

    /// The generic mana tapping `creature` takes off a harmonize cost.
    pub(crate) fn harmonize_reduction(&self, creature: ObjectId) -> u8 {
        self.state
            .permanent_of(creature)
            .map_or(0, |id| harmonize_power(&self.characteristics(id)))
    }

    /// Answer the pending harmonize choice: `creature` to tap, or none.
    pub(crate) fn harmonize_tap_action(
        &mut self,
        player: PlayerId,
        creature: Option<ObjectId>,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::HarmonizeTap {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no harmonize choice is pending".into()));
        };
        let harmonize = creature.map_or(HarmonizeTap::Declined, HarmonizeTap::Creature);
        let tappable = creature.is_none_or(|creature| {
            self.state.permanent_of(creature).is_some_and(|id| {
                self.live_permanent(id).controller == player
                    && !self.is_phased_out(id)
                    && !self.live_permanent(id).tapped
                    && self.characteristics(id).is_creature()
            })
        });
        if chooser != player
            || !tappable
            || !self.can_pay_cast(player, object, CastChoices { harmonize, ..cast })
        {
            return Err(AgentError("illegal harmonize tap".into()));
        }
        self.pending_choice = None;
        self.begin_mode_selection(player, object, CastChoices { harmonize, ..cast })
    }

    fn advance_spell_modes(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen_modes: Vec<usize>,
    ) -> Result<(), AgentError> {
        let rule = cast.spell(&self.state[object]).spell_modes();
        let chosen_modes = if chosen_modes.is_empty() {
            rule.and_then(|rule| rule.fixed_for(cast.kicked))
                .unwrap_or(chosen_modes)
        } else {
            chosen_modes
        };
        let needs_choice =
            if let Some(rule) = rule.filter(|r| single_mode_pending(r, &chosen_modes)) {
                (0..rule.modes.len())
                    .any(|mode| self.spell_mode_legal(player, object, cast, rule, mode))
            } else {
                match self.spell_mode_selection(player, object, cast, &chosen_modes) {
                    ModeSelection::Complete => {
                        let when_kicked = rule.and_then(|rule| rule.when_kicked);
                        self.finish_mode_choice(player, when_kicked, chosen_modes.len());
                        return self.advance_target_selection(SpellTargeting::new(
                            player,
                            object,
                            cast,
                            chosen_modes,
                        ));
                    }
                    ModeSelection::Choose(_) => true,
                    ModeSelection::Impossible => false,
                }
            };
        if !needs_choice {
            return Err(AgentError("no legal spell modes".into()));
        }
        self.pending_choice = Some(PendingChoice::SpellMode {
            player,
            object,
            cast,
            chosen_modes,
        });
        Ok(())
    }

    pub(crate) fn hybrid_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<[(Color, u8); 2]> {
        let cost = self.unpriced_spell_cost(object, cast)?;
        let announce_pairs = self.price_depends_on_hybrid_colors(player, object, cast, &cost);
        cost.hybrid_options(cast.hybrid.unwrap_or_default().count(), announce_pairs)
    }

    pub(crate) fn spell_cost_after_hybrid_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<(ManaCost, bool)> {
        let cost = self.unpriced_spell_cost(object, cast)?;
        let prefix = cast.hybrid.unwrap_or_default();
        let announce_pairs = self.price_depends_on_hybrid_colors(player, object, cast, &cost);
        let complete = cost
            .hybrid_options(prefix.count(), announce_pairs)
            .is_none();
        let cost = if prefix.count() == 0 {
            cost
        } else {
            cost.with_announced_hybrid(prefix.count(), prefix.mana, announce_pairs)
        };
        Some((cost, complete))
    }

    pub(super) fn cast_with_hybrid_side(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        mode: usize,
    ) -> Option<CastChoices> {
        let side = *self.hybrid_options(player, object, cast)?.get(mode)?;
        Some(CastChoices {
            hybrid: Some(cast.hybrid.unwrap_or_default().choose(side)),
            ..cast
        })
    }

    pub(super) fn payable_hybrid_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> [bool; 2] {
        [0, 1].map(|mode| {
            self.cast_with_hybrid_side(player, object, cast, mode)
                .is_some_and(|next| self.can_pay_cast(player, object, next))
        })
    }

    pub(super) fn announce_hybrid_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AnnounceHybrid {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no hybrid announcement is pending".into()));
        };
        let Some(next) = self
            .cast_with_hybrid_side(player, object, cast, mode)
            .filter(|&next| chooser == player && self.can_pay_cast(player, object, next))
        else {
            return Err(AgentError("illegal hybrid announcement".into()));
        };
        self.pending_choice = None;
        self.begin_mode_selection(player, object, next)
    }

    pub(crate) fn activation_hybrid_options(
        ability: &EffectiveActivation,
        hybrid: HybridAnnouncement,
    ) -> Option<[(Color, u8); 2]> {
        ability.mana_cost.hybrid_options(hybrid.count(), false)
    }

    pub(crate) fn activation_cost_after_hybrid_choices(
        ability: &EffectiveActivation,
        hybrid: HybridAnnouncement,
    ) -> ManaCost {
        if hybrid.count() == 0 {
            ability.mana_cost.clone()
        } else {
            ability
                .mana_cost
                .clone()
                .with_announced_hybrid(hybrid.count(), hybrid.mana, false)
        }
    }

    pub(super) fn payable_activation_hybrid_options(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: i32,
        hybrid: HybridAnnouncement,
    ) -> [bool; 2] {
        let Some(options) = Self::activation_hybrid_options(ability, hybrid) else {
            return [false, false];
        };
        let x = u8::try_from(x).unwrap_or(u8::MAX);
        [0, 1].map(|mode| {
            let next = hybrid.choose(options[mode]);
            self.activation_hybrid_payable(player, source, ability_index, ability, x, next)
        })
    }

    fn begin_activation_hybrid(
        &mut self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        mut ability: Box<EffectiveActivation>,
        copiable_ability: Option<Arc<CopyException>>,
        x: i32,
        mut hybrid: HybridAnnouncement,
    ) -> Result<(), AgentError> {
        while let Some(options) = Self::activation_hybrid_options(&ability, hybrid) {
            match self.payable_activation_hybrid_options(
                player,
                source,
                ability_index,
                &ability,
                x,
                hybrid,
            ) {
                [false, false] => return Err(AgentError("no payable hybrid cost".into())),
                [true, true] => {
                    self.pending_choice = Some(PendingChoice::ActivationHybrid {
                        player,
                        source,
                        ability_index,
                        ability,
                        copiable_ability,
                        x,
                        hybrid,
                    });
                    return Ok(());
                }
                [_, second] => {
                    hybrid = hybrid.choose(options[usize::from(second)]);
                }
            }
        }
        if hybrid.count() > 0 {
            let announced =
                ability
                    .mana_cost
                    .clone()
                    .with_announced_hybrid(hybrid.count(), hybrid.mana, false);
            ability.mana_cost = match source {
                ActivationSource::Card(card) => {
                    ability.mana_cost = announced;
                    self.card_activation_cost(player, card, &ability)
                }
                ActivationSource::Permanent(permanent) => {
                    let board = self.layer_board();
                    self.price_activation_cost(&board, permanent, &ability, announced)
                }
            };
        }
        self.begin_activation_targets(player, source, ability_index, ability, copiable_ability, x)
    }

    /// CR 602.2b, 601.2d: the Equipment unattached as the cost is chosen
    /// before targets, so its mana value fixes the division.
    pub(super) fn announce_activation_unattach_action(
        &mut self,
        player: PlayerId,
        object: ObjectId,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ActivationUnattach {
            player: chooser,
            options,
            ..
        }) = &self.pending_choice
        else {
            return Err(AgentError("no unattach announcement is pending".into()));
        };
        if *chooser != player || !options.contains(&object) {
            return Err(AgentError("illegal unattach announcement".into()));
        }
        let Some(PendingChoice::ActivationUnattach {
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            ..
        }) = self.pending_choice.take()
        else {
            unreachable!();
        };
        let mut spent = PaymentReceipt::default();
        spent.contribute(object, How::Unattached, Toward::Printed);
        self.advance_activation_targets(ActivatedTargeting {
            player,
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            targets: Default::default(),
            spent,
        })
    }

    pub(super) fn announce_activation_hybrid_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ActivationHybrid {
            player: chooser,
            source,
            ability_index,
            ability,
            x,
            hybrid,
            ..
        }) = &self.pending_choice
        else {
            return Err(AgentError("no hybrid announcement is pending".into()));
        };
        let Some(side) = Self::activation_hybrid_options(ability, *hybrid)
            .and_then(|options| options.get(mode).copied())
        else {
            return Err(AgentError("illegal hybrid announcement".into()));
        };
        let next = hybrid.choose(side);
        if *chooser != player
            || !self.activation_hybrid_payable(
                player,
                *source,
                *ability_index,
                ability,
                u8::try_from(*x).unwrap_or(u8::MAX),
                next,
            )
        {
            return Err(AgentError("illegal hybrid announcement".into()));
        }
        let Some(PendingChoice::ActivationHybrid {
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            ..
        }) = self.pending_choice.take()
        else {
            unreachable!();
        };
        self.begin_activation_hybrid(
            player,
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            next,
        )
    }

    pub(crate) fn spell_cost_options(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<usize> {
        (0..self.spell_cost_branches(object, cast).len())
            .filter(|&index| {
                self.can_pay_cast(
                    player,
                    object,
                    CastChoices {
                        additional_cost: Some(index),
                        ..cast
                    },
                )
            })
            .collect()
    }

    pub(crate) fn choose_spell_cost(
        &mut self,
        player: PlayerId,
        index: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::AdditionalCost {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no additional cost choice is pending".into()));
        };
        if chooser != player
            || !self
                .spell_cost_options(player, object, cast)
                .contains(&index)
        {
            return Err(AgentError("illegal additional cost".into()));
        }
        self.pending_choice = None;
        self.begin_mode_selection(
            player,
            object,
            CastChoices {
                additional_cost: Some(index),
                ..cast
            },
        )
    }

    pub(super) fn spell_mode_action(&mut self, action: &Action) -> Result<(), AgentError> {
        let Some(PendingChoice::SpellMode {
            player,
            object,
            cast,
            chosen_modes,
        }) = &self.pending_choice
        else {
            return Err(AgentError("no spell mode is pending".into()));
        };
        let rule = cast.spell(&self.state[object]).spell_modes();
        let legal = if let Some(rule) = rule.filter(|r| single_mode_pending(r, chosen_modes)) {
            matches!(action, Action::ChooseMode { player: chooser, mode }
                if chooser == player && *mode < rule.modes.len()
                    && self.spell_mode_legal(*player, *object, *cast, rule, *mode))
        } else {
            matches!(self.spell_mode_selection(*player, *object, *cast, chosen_modes),
                ModeSelection::Choose(actions) if actions.contains(action))
        };
        if !legal {
            return Err(AgentError("illegal spell mode".into()));
        }
        let Some(PendingChoice::SpellMode {
            player,
            object,
            cast,
            mut chosen_modes,
        }) = self.pending_choice.take()
        else {
            unreachable!()
        };
        if let Action::ChooseMode { mode, .. } = action {
            chosen_modes.push(*mode);
            let priced = cast
                .spell(&self.state[object])
                .spell_modes()
                .is_some_and(|rule| !rule.costs.is_empty());
            let cast = CastChoices {
                priced_modes: cast.priced_modes | if priced { mode_bit(*mode) } else { 0 },
                ..cast
            };
            self.advance_spell_modes(player, object, cast, chosen_modes)
        } else {
            let when_kicked = cast
                .spell(&self.state[object])
                .spell_modes()
                .and_then(|rule| rule.when_kicked);
            self.finish_mode_choice(player, when_kicked, chosen_modes.len());
            self.advance_target_selection(SpellTargeting::new(player, object, cast, chosen_modes))
        }
    }

    /// With a target-dependent price, a choice that would leave the
    /// spell's total cost unpayable is not offered (CR 601.2f-h).
    pub(crate) fn target_leaves_cost_payable(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen: &[Target],
        target: Target,
    ) -> bool {
        if !self.spell_priced_by_targets(object, cast) && cast.additional_cost.is_none() {
            return true;
        }
        let targets: Vec<Target> = chosen.iter().copied().chain([target]).collect();
        self.can_pay_cast_with_targets(player, object, cast, Some(&targets))
    }

    pub(super) fn finish_casting(&mut self, targeting: SpellTargeting) -> Result<(), AgentError> {
        let SpellTargeting {
            player,
            object,
            cast,
            ..
        } = targeting;
        let sneaked = self.cast_sneaks(object, cast);
        let casualty = self
            .paid_casualty(object, cast)
            .map(|instance| instance.source)
            .collect();
        let spell = self.announced_spell_mut(object)?;
        spell.casualty = casualty;
        targeting.write_choices_to(spell, sneaked);
        let next_spell_costs = self.next_spell_costs(player, object, cast);
        self.begin_payment(
            player,
            Operation::Spell {
                object,
                cast,
                next_spell_costs,
            },
        )
    }

    /// The stack object and casting provenance for the active announcement.
    pub(crate) fn pending_spell_cast(&self) -> Option<(ObjectId, CastChoices)> {
        match self.pending_choice.as_ref()? {
            PendingChoice::AnnounceX { object, cast, .. }
            | PendingChoice::FreeCastChoice { object, cast, .. }
            | PendingChoice::CastCostChoice { object, cast, .. }
            | PendingChoice::AdditionalCost { object, cast, .. }
            | PendingChoice::HarmonizeTap { object, cast, .. }
            | PendingChoice::AnnounceHybrid { object, cast, .. }
            | PendingChoice::SpellMode { object, cast, .. } => Some((*object, *cast)),
            PendingChoice::ChooseTargets { targeting, .. } => {
                Some((targeting.object, targeting.cast))
            }
            PendingChoice::DivideAmount { parent, .. } => match parent.as_ref() {
                DivisionParent::Spell(t) => Some((t.object, t.cast)),
                DivisionParent::Activation(_) | DivisionParent::Trigger { .. } => None,
            },
            PendingChoice::Pay { payment, .. } => match &payment.operation {
                Operation::Spell { object, cast, .. } => Some((*object, *cast)),
                Operation::Activation { .. } => None,
            },
            PendingChoice::ActivatedTarget(_)
            | PendingChoice::ActivationX { .. }
            | PendingChoice::ActivationHybrid { .. }
            | PendingChoice::ActivationUnattach { .. } => None,
        }
    }

    /// CR 601.2a–d: publish the partial announcement while choices are open.
    /// Once payment starts, the finalized choices are already on the stack.
    pub(super) fn write_announced_choices(&mut self) -> Result<(), AgentError> {
        let targeting = match &self.pending_choice {
            Some(PendingChoice::ChooseTargets { targeting, .. }) => targeting.clone(),
            Some(PendingChoice::DivideAmount { parent, .. }) => {
                let DivisionParent::Spell(targeting) = parent.as_ref() else {
                    return Ok(());
                };
                targeting.clone()
            }
            Some(PendingChoice::SpellMode {
                player,
                object,
                cast,
                chosen_modes,
                ..
            }) => SpellTargeting::new(*player, *object, *cast, chosen_modes.clone()),
            Some(PendingChoice::AnnounceX {
                player,
                object,
                cast,
                ..
            })
            | Some(PendingChoice::FreeCastChoice {
                player,
                object,
                cast,
            })
            | Some(PendingChoice::CastCostChoice {
                player,
                object,
                cast,
                ..
            })
            | Some(PendingChoice::AdditionalCost {
                player,
                object,
                cast,
                ..
            })
            | Some(PendingChoice::AnnounceHybrid {
                player,
                object,
                cast,
                ..
            })
            | Some(PendingChoice::HarmonizeTap {
                player,
                object,
                cast,
            }) => SpellTargeting::new(*player, *object, *cast, Vec::new()),
            _ => return Ok(()),
        };
        let sneaked = self.cast_sneaks(targeting.object, targeting.cast);
        let spell = self.announced_spell_mut(targeting.object)?;
        targeting.write_choices_to(spell, sneaked);
        Ok(())
    }

    pub(super) fn commit_spell_payment(
        &mut self,
        player: PlayerId,
        payment: Payment,
    ) -> Result<(), AgentError> {
        let Operation::Spell {
            object,
            cast,
            next_spell_costs,
        } = payment.operation
        else {
            unreachable!("activation prepared before costs")
        };
        let outside_hand = self.announced_spell(object)?.cast_from != Some(ZoneType::Hand);
        if outside_hand {
            super::turn::saturating_bump(
                &mut self
                    .state
                    .record_player(player, PlayerHistoryFact::PlaysOutsideHand)
                    .plays_outside_hand,
                1,
            );
        }
        // CR 702.40a: storm granted by a resolved effect is latched onto the
        // spell before it joins the turn's cast spells, so it does not count
        // itself and a later grant can't reach it.
        let granted_storm: Vec<Timestamp> = self
            .player_effects(player)
            .filter_map(|effect| match &effect.modification {
                Modification::NextSpellHasStorm(predicate)
                    if cast.matches_spell(self, object, predicate, Asker::Rules) =>
                {
                    Some(effect.timestamp)
                }
                _ => None,
            })
            .collect();
        let printed_storm = self.spell_keywords(object, player).has(Keyword::Storm);
        let storm = u8::from(printed_storm) + granted_storm.len() as u8;
        if storm > 0 {
            self.announced_spell_mut(object)?.storm = storm;
        }
        self.state.record_cast(
            player,
            crate::flow::turn::RecordedCast {
                object,
                profile: cast.profile,
                outside_hand,
                ordinal: 0,
            },
        );
        if cast.spell(&self.state[object]).types.is_creature() {
            self.end_next_creature_cast_flash(player);
        }
        // Discounts match when the cost is fixed. Free-cast grants expire on
        // the next matching cast, even when the player paid its mana cost.
        let mut spent = next_spell_costs;
        spent.extend(self.matching_free_cast_grants(player, object, cast));
        spent.extend(granted_storm);
        if !spent.is_empty() {
            self.end_effects(|effect| {
                effect.affects_player(player) && spent.contains(&effect.timestamp)
            });
        }
        let exiled = cast
            .origin
            .filter(|origin| origin.zone == Some(ZoneType::Exile));
        if let Some(origin) = exiled {
            if let Some(source) = origin.prepared_source {
                self.unprepare(source);
            }
            self.end_until_source_cast_from_exile(origin.object);
        }
        if self.state.effects.awaits_spell(player) {
            self.state.effects.bind_next_spell(player, object);
        }
        let permission = self.cast_play_permission(object, cast);
        let warped = cast.alternative == Some(CastAlternative::Warp);
        let keyword = self.cast_keyword(object, cast);
        if let Some(kind) = permission.and_then(|p| p.terms().enters_with) {
            self.push_object_effect(
                object,
                player,
                Modification::replacement(ReplacementEffect::EntersWithCounters {
                    tapped_if: None,
                    on: EntryScope::This,
                    kind,
                    count: managym_state::ability::EffectValue::Fixed(1),
                    condition: None,
                }),
            );
        }
        // CR 601.2i — the spell, on the stack since 601.2a, becomes cast.
        let spell = self.announced_spell_mut(object)?;
        let mut receipt = payment.receipt;
        if let Some(keyword) = keyword {
            receipt.cast_with(keyword);
        }
        let paid = u32::from(receipt.total());
        let targets = spell.answers.chosen.clone();
        spell.spent = receipt;
        let history = self.state.record_players(
            player,
            &[
                PlayerHistoryFact::Warped,
                PlayerHistoryFact::ManaSpentCasting,
            ],
        );
        history.warped_this_turn |= warped;
        let total = &mut history.mana_spent_casting;
        let spend_before = *total;
        *total = total.saturating_add(paid);
        let spend_after = *total;
        self.emit(GameEvent::SpellCast {
            caster: player,
            spend_before,
            spend_after,
            object_id: object,
            targets: targets.clone(),
        });
        if let Some(origin) = exiled {
            self.emit_trigger_event(GameEvent::ExiledCardPlayed {
                player,
                exiled: origin.object,
            });
        }
        self.emit_targeted(&targets, Target::StackSpell(object), player);
        self.complete_announcement(Announcement::Spell);
        Ok(())
    }

    /// Each targeted permanent, player, or spell sees, once, the spell or
    /// ability that targeted it as that object is put on the stack (ward,
    /// CR 702.21).
    pub(crate) fn emit_targeted(
        &mut self,
        targets: &[Target],
        by: Target,
        by_controller: PlayerId,
    ) {
        let mut notified = std::collections::HashSet::new();
        for target in targets {
            if !notified.insert(*target) {
                continue;
            }
            match *target {
                Target::Permanent(permanent) => self.emit(GameEvent::PermanentTargeted {
                    permanent,
                    by,
                    by_controller,
                }),
                Target::Player(player) => self.emit(GameEvent::PlayerTargeted {
                    player,
                    by,
                    by_controller,
                }),
                Target::StackSpell(spell) => self.emit(GameEvent::SpellTargeted {
                    spell,
                    by,
                    by_controller,
                }),
                _ => {}
            }
        }
    }

    pub(crate) fn activate_ability_action(
        &mut self,
        player: PlayerId,
        permanent_id: PermanentId,
        ability_index: usize,
    ) -> Result<(), AgentError> {
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return Err(AgentError("source permanent does not exist".to_string()));
        };
        if permanent.controller != player {
            return Err(AgentError(
                "source permanent is not controlled by player".to_string(),
            ));
        }
        if self.state.zones.zone_of(permanent.object) != Some(ZoneType::Battlefield) {
            return Err(AgentError(
                "source permanent must be on battlefield".to_string(),
            ));
        }

        let view = self.characteristics(permanent_id);
        let Some(ability) = view.activated_abilities.get(ability_index) else {
            return Err(AgentError("invalid ability index".to_string()));
        };

        if ability.zone != ActivationZone::Battlefield {
            return Err(AgentError(
                "ability does not function on the battlefield".into(),
            ));
        }
        if self.activations_prohibited(permanent_id)
            || (self.nonmana_activation_prohibited(player, permanent.object)
                && !ability.is_mana_ability())
        {
            return Err(AgentError(
                "its activated abilities can't be activated".into(),
            ));
        }
        if ability.mana_choices().is_some() {
            return self.activate_mana_ability(player, permanent_id, ability_index);
        }
        self.check_permanent_activation_terms(player, permanent_id, ability)?;
        if !self.activation_costs_payable(player, permanent.object, ability) {
            return Err(AgentError("cannot pay activation costs".into()));
        }
        if !self.can_pay_ability_counters(player, permanent_id, ability) {
            return Err(AgentError("cannot pay counter cost".into()));
        }
        if self.activation_used(permanent, ability, self.activation_limits(player)) {
            return Err(AgentError("ability was already activated".into()));
        }
        if ability.taps_source() && !self.permanent_can_pay_tap_cost(permanent_id) {
            return Err(AgentError("source cannot tap".into()));
        }
        if !self.can_tap_grantor(ability) {
            return Err(AgentError("grantor cannot tap".into()));
        }
        let copiable_ability = ability
            .effects
            .iter()
            .any(Effect::retains_copy_ability)
            .then(|| {
                // Payment can change the board. Bind the unpriced layer view
                // alongside the finalized ability at announcement.
                let raw = self.layer_view(permanent_id);
                copiable_activation(&raw.activated_abilities[ability_index])
            });
        self.announce(Announcement::Ability, |game| {
            if ability.announces_x() {
                if game
                    .legal_activation_x_values(
                        player,
                        ActivationSource::Permanent(permanent_id),
                        ability_index,
                        ability,
                    )
                    .next()
                    .is_none()
                {
                    return Err(AgentError("no payable value of X".into()));
                }
                game.record_activation_start(player, ability);
                game.pending_choice = Some(PendingChoice::ActivationX {
                    player,
                    source: ActivationSource::Permanent(permanent_id),
                    ability_index,
                    ability: Box::new(ability.clone()),
                    copiable_ability,
                });
                return Ok(());
            }
            if ability.tap_power().is_some_and(|(power, toward)| {
                game.crew_power_available(player, permanent_id, toward) < i64::from(power)
            }) {
                return Err(AgentError("not enough power to crew or saddle".into()));
            }
            let source = ActivationSource::Permanent(permanent_id);
            if ability.restrictions.exhaust
                && (!game.activation_payable(player, source, ability_index, ability, 0)
                    || !game.activation_targets_available(
                        player,
                        source,
                        ability_index,
                        ability,
                        0,
                    ))
            {
                return Err(AgentError("exhaust activation cannot be completed".into()));
            }
            game.record_activation_start(player, ability);
            game.begin_activation_hybrid(
                player,
                source,
                ability_index,
                Box::new(ability.clone()),
                copiable_ability,
                0,
                HybridAnnouncement::default(),
            )
        })
    }

    /// Whether `permanent` has used up `ability` (CR 602.5b).
    pub(crate) fn activation_used(
        &self,
        permanent: &Permanent,
        ability: &EffectiveActivation,
        limits: ActivationLimits,
    ) -> bool {
        let key = self.activation_key(permanent, ability);
        let used_this_turn = ability.restrictions.once_each_turn && self.once_each_turn_spent(key);
        permanent.activation_used((key.set, key.slot), ability, limits, used_this_turn)
    }

    pub(crate) fn activation_key(
        &self,
        permanent: &Permanent,
        ability: &EffectiveActivation,
    ) -> AbilityKey {
        let face = self.state[permanent.object].definition_id;
        AbilityKey::for_activation(permanent.object, face, ability)
    }

    /// Record an activation against the ability's use limits. A source that
    /// left as a cost is a new object afterwards and records nothing.
    pub(crate) fn record_activation(
        &mut self,
        permanent_id: PermanentId,
        ability: &EffectiveActivation,
    ) {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return;
        };
        let key = self.activation_key(permanent, ability);
        self.state
            .record_activation(permanent_id, (key.set, key.slot), ability);
        if ability.restrictions.once_each_turn {
            self.spend_once_each_turn(key);
        }
    }

    /// What announcing an activation does before any cost is paid: it chooses
    /// a modal ability's mode (CR 602.2b) and spends an exhaust start.
    pub(super) fn record_activation_start(
        &mut self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) {
        self.record_exhaust_start(player, ability);
        if ability.modal {
            self.finish_mode_choice(player, None, 1);
        }
    }

    /// CR 702.177b checks the start of the announcement, before paying any costs.
    pub(super) fn record_exhaust_start(
        &mut self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) {
        if ability.restrictions.exhaust {
            super::turn::saturating_bump(
                &mut self
                    .state
                    .record_player(player, PlayerHistoryFact::ExhaustActivations)
                    .exhaust_abilities_activated,
                1,
            );
        }
    }

    pub(super) fn can_pay_ability_counters(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        let adjustment = if let Some(loyalty) = ability.loyalty_cost() {
            let adjustment = self.loyalty_cost_adjustment(
                player,
                ActivationSource::Permanent(permanent),
                ability,
            );
            // CR 118.3, 606.4: a cost that puts loyalty counters on a
            // permanent that can't have them put on it can't be paid.
            if matches!(loyalty, crate::state::card::LoyaltyCost::Fixed(_))
                && loyalty.counter_change(0) + adjustment > 0
                && !self.can_have_counters_put_on(permanent)
            {
                return false;
            }
            adjustment
        } else {
            0
        };
        self.live_permanent(permanent)
            .can_pay_counters(ability, adjustment)
    }

    fn activation_x_bounds(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
    ) -> Option<RangeInclusive<i32>> {
        let permanent = match source {
            ActivationSource::Permanent(permanent) => permanent,
            // A card in hand or graveyard (cycling {X}) has no counters to
            // bound X; only its payable cost does.
            ActivationSource::Card(_) => {
                return Some(i32::from(ability.x_min)..=i32::from(u8::MAX));
            }
        };
        let source = self
            .state
            .permanents
            .get(permanent.0)
            .and_then(Option::as_ref)?;
        let mut least = i32::from(ability.x_min);
        let mut most = if ability.loyalty_cost() == Some(crate::state::card::LoyaltyCost::MinusX) {
            let adjustment = self.loyalty_cost_adjustment(
                player,
                ActivationSource::Permanent(permanent),
                ability,
            );
            // CR 118.3: a −X that would net counters onto a permanent that
            // can't have them can't be paid.
            if !self.can_have_counters_put_on(permanent) {
                least = least.max(adjustment);
            }
            source.counter_count(CounterKind::Loyalty) + adjustment
        } else if let Some(kind) = ability.remove_counters_x() {
            source.counter_count(kind)
        } else if let Some(tap) = ability.tap_x() {
            // The most that could be tapped; the announced ability's payment
            // then decides how many the rest of the cost leaves free.
            let asker = Asker::if_present(self.permanent_object(permanent));
            self.tap_cost_candidates(player, tap, asker, Some(permanent))
                .count() as i32
        } else if ability.sacrifices_mana_value_x() {
            self.state
                .permanents
                .iter()
                .enumerate()
                .filter(|(_, slot)| {
                    slot.as_ref()
                        .is_some_and(|permanent| permanent.controller == player)
                })
                .map(|(index, _)| self.permanent_mana_value(PermanentId(index)))
                .max()?
        } else if ability.discards_x() {
            self.state.zones.zone_objects(ZoneType::Hand, player).len() as i32
        } else if let Some(predicate) = ability.exile_from_graveyard_x() {
            let source_object = self.permanent_object(permanent);
            self.graveyard_exile_matches(player, source_object, None, predicate)
                .count() as i32
        } else {
            i32::from(u8::MAX)
        };
        if ability.mana_cost.x > 0 {
            most = most.min(i32::from(u8::MAX));
        } else if (ability.mana_cost.mana_value > 0
            || ability.waterbend
            || ability.life_cost() > 0
            || ability.sacrifice().is_some()
            || ability.chosen_tap().is_some())
            && !self.activation_payable(
                player,
                ActivationSource::Permanent(permanent),
                ability_index,
                ability,
                0,
            )
        {
            return None;
        }
        (least <= most).then_some(least..=most)
    }

    /// Payability is monotone in mana X, but target requirements can leave gaps.
    fn legal_activation_announcements<'a>(
        &'a self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &'a EffectiveActivation,
        candidates: RangeInclusive<i32>,
    ) -> impl Iterator<Item = (i32, Cow<'a, EffectiveActivation>)> + 'a {
        let range = self
            .activation_x_bounds(player, source, ability_index, ability)
            .and_then(|bounds| {
                let first = (*bounds.start()).max(*candidates.start());
                let last = (*bounds.end()).min(*candidates.end());
                (first <= last).then_some(first..=last)
            });
        let has_targets = ability.has_target_requirements();
        let board = (range.is_some() && ability.mana_cost.x > 0).then(|| self.layer_board());
        let gaps = ability.sacrifices_mana_value_x();
        range
            .into_iter()
            .flatten()
            .map(move |x| {
                let counted = ability.with_announced_x(x);
                let Some(board) = &board else {
                    let Some(counted) = counted else {
                        return Some((x, Cow::Borrowed(ability)));
                    };
                    let payable = self.activation_payable(
                        player,
                        source,
                        ability_index,
                        &counted,
                        u8::try_from(x).unwrap_or(u8::MAX),
                    );
                    return payable.then_some((x, Cow::Owned(counted)));
                };
                let mut announced = counted.unwrap_or_else(|| ability.clone());
                let payable = match source {
                    ActivationSource::Permanent(permanent) => {
                        let cost = ability.mana_cost.with_x(x as u8);
                        announced.mana_cost = if cost.monocolored_hybrid().is_empty() {
                            self.price_activation_cost(board, permanent, ability, cost)
                        } else {
                            cost
                        };
                        self.activation_payable(player, source, ability_index, &announced, x as u8)
                    }
                    ActivationSource::Card(card) => {
                        // Payability prices a card's cost itself, so it sees
                        // the unpriced ability; the announced one is priced
                        // once any monocolored hybrid symbols are fixed.
                        announced.mana_cost = ability.mana_cost.with_x(x as u8);
                        let payable = self.activation_payable(
                            player,
                            source,
                            ability_index,
                            &announced,
                            x as u8,
                        );
                        if announced.mana_cost.monocolored_hybrid().is_empty() {
                            announced.mana_cost =
                                self.card_activation_cost(player, card, &announced);
                        }
                        payable
                    }
                };
                payable.then_some((x, Cow::Owned(announced)))
            })
            // Payability is monotone in every X but a mana value.
            .take_while(move |offer| gaps || offer.is_some())
            .flatten()
            .filter(move |(x, announced)| {
                !has_targets
                    || self.activation_targets_available(
                        player,
                        source,
                        ability_index,
                        announced,
                        *x,
                    )
            })
    }

    pub(super) fn legal_activation_x_values<'a>(
        &'a self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &'a EffectiveActivation,
    ) -> impl Iterator<Item = i32> + 'a {
        self.legal_activation_announcements(player, source, ability_index, ability, 0..=i32::MAX)
            .map(|(x, _)| x)
    }

    pub(crate) fn choose_activation_x_action(
        &mut self,
        player: PlayerId,
        x: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ActivationX {
            player: chooser,
            source,
            ability_index,
            ability,
            copiable_ability,
        }) = &self.pending_choice
        else {
            return Err(AgentError("no value of X is pending".into()));
        };
        let x = i32::try_from(x).map_err(|_| AgentError("illegal value of X".into()))?;
        if *chooser != player {
            return Err(AgentError("illegal value of X".into()));
        }
        let (_, announced) = self
            .legal_activation_announcements(player, *source, *ability_index, ability, x..=x)
            .next()
            .ok_or_else(|| AgentError("illegal value of X".into()))?;
        let ability = Box::new(announced.into_owned());
        let copiable_ability = copiable_ability.clone();
        let source = *source;
        let ability_index = *ability_index;
        self.pending_choice = None;
        if !ability.mana_cost.monocolored_hybrid().is_empty() {
            return self.begin_activation_hybrid(
                player,
                source,
                ability_index,
                ability,
                copiable_ability,
                x,
                HybridAnnouncement::default(),
            );
        }
        self.begin_activation_targets(player, source, ability_index, ability, copiable_ability, x)
    }

    /// Activate an ability of a card in `player`'s hand or graveyard. Only
    /// abilities printed for that zone function there (CR 113.6).
    pub(crate) fn activate_card_ability_action(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        ability_index: usize,
    ) -> Result<(), AgentError> {
        if self.state.priority.holder != player {
            return Err(AgentError("player does not have priority".to_string()));
        }
        let card = self
            .state
            .card_of(object)
            .ok_or_else(|| AgentError("activation source is not a card".into()))?;
        let ability = self
            .card_ability_in_zone(player, card, ability_index)
            .ok_or_else(|| AgentError("no ability of this card functions here".into()))?;
        // Off the battlefield the printed slot is the list position.
        let ability = &EffectiveActivation::printed(ability_index, ability.clone());
        self.check_activation_terms(player, object, ability)?;
        if !self.activation_costs_payable(player, object, ability) {
            return Err(AgentError("cannot pay activation costs".into()));
        }
        let copiable_ability = ability
            .effects
            .iter()
            .any(Effect::retains_copy_ability)
            .then(|| copiable_activation(ability));
        if ability.announces_x() {
            let source = ActivationSource::Card(card);
            let ability = ability.clone();
            return self.announce(Announcement::Ability, |game| {
                if game
                    .legal_activation_x_values(player, source, ability_index, &ability)
                    .next()
                    .is_none()
                {
                    return Err(AgentError("no payable value of X".into()));
                }
                game.record_activation_start(player, &ability);
                game.pending_choice = Some(PendingChoice::ActivationX {
                    player,
                    source,
                    ability_index,
                    ability: Box::new(ability),
                    copiable_ability,
                });
                Ok(())
            });
        }
        if !ability.mana_cost.monocolored_hybrid().is_empty() {
            let ability = Box::new(ability.clone());
            return self.announce(Announcement::Ability, |game| {
                game.record_activation_start(player, &ability);
                game.begin_activation_hybrid(
                    player,
                    ActivationSource::Card(card),
                    ability_index,
                    ability,
                    copiable_ability,
                    0,
                    HybridAnnouncement::default(),
                )
            });
        }
        let mana_cost = self.card_activation_cost(player, card, ability);
        let mut ability = Box::new(ability.clone());
        ability.mana_cost = mana_cost;
        self.announce(Announcement::Ability, |game| {
            game.record_activation_start(player, &ability);
            game.begin_activation_targets(
                player,
                ActivationSource::Card(card),
                ability_index,
                ability,
                copiable_ability,
                0,
            )
        })
    }

    pub(crate) fn check_permanent_activation_terms(
        &self,
        player: PlayerId,
        source: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> Result<(), AgentError> {
        if ability.loyalty_cost().is_some() && !self.can_cast_sorceries(player) {
            let instant_timing =
                self.player_effects(player)
                    .any(|record| match &record.modification {
                        Modification::LoyaltyAtInstantSpeed(predicate) => self
                            .permanent_matches_predicate(source, predicate, Asker::SourceNotKept),
                        _ => false,
                    });
            if !instant_timing {
                return Err(AgentError(
                    "loyalty activation requires sorcery timing".into(),
                ));
            }
        }
        let object = self.state.permanents[source]
            .as_ref()
            .map(|permanent| permanent.object)
            .ok_or_else(|| AgentError("activation source is not on the battlefield".into()))?;
        self.check_activation_terms(player, object, ability)
    }

    /// The turn and condition terms every activation shares, whatever
    /// its source, mana abilities included: the one authority for "activate
    /// only ..." restrictions (CR 602.5).
    pub(crate) fn check_activation_terms(
        &self,
        player: PlayerId,
        source: ObjectId,
        ability: &ActivatedAbilityDefinition,
    ) -> Result<(), AgentError> {
        if ability.restrictions.own_turn_only && self.active_player() != player {
            return Err(AgentError("activation requires your turn".into()));
        }
        if ability.restrictions.sorcery_timing && !self.can_cast_sorceries(player) {
            return Err(AgentError("activation requires sorcery timing".into()));
        }
        if ability.restrictions.before_attackers && !self.before_attackers_declared() {
            return Err(AgentError(
                "activation requires a time before attackers".into(),
            ));
        }
        // CR 702.49a: an unblocked attacker exists only once blockers are
        // declared (CR 509.1h), so ninjutsu waits for those steps.
        if ability.ninjutsu
            && !matches!(
                self.state.turn.current_step_kind(),
                StepKind::DeclareBlockers | StepKind::CombatDamage | StepKind::EndOfCombat
            )
        {
            return Err(AgentError("ninjutsu requires an unblocked attacker".into()));
        }
        if let Some(condition) = &ability.restrictions.condition {
            if !self.check_source_condition(condition, player, source) {
                return Err(AgentError("activation condition does not hold".into()));
            }
        }
        // CR 118.3: "sacrifice this" can't be paid by what can't be sacrificed.
        if ability.sacrifices_source()
            && self
                .state
                .permanent_of(source)
                .is_some_and(|id| !self.can_be_sacrificed(id))
        {
            return Err(AgentError("source can't be sacrificed".into()));
        }
        Ok(())
    }

    /// Whether this turn's attackers are not yet declared: the beginning
    /// phase, the first main phase or the beginning of the first combat.
    fn before_attackers_declared(&self) -> bool {
        match self.state.turn.current_phase_kind() {
            PhaseKind::Beginning | PhaseKind::PrecombatMain => true,
            PhaseKind::Combat => {
                self.state.turn.current_step_kind() == StepKind::BeginningOfCombat
                    && self.state.turn.first_of_turn(TurnOccurrence::CombatPhase)
            }
            _ => false,
        }
    }

    /// A card's activated abilities outside the battlefield: its own, then
    /// those continuous effects grant this appearance, indexed in that order.
    pub(crate) fn card_abilities(
        &self,
        object: ObjectId,
    ) -> impl Iterator<Item = &ActivatedAbilityDefinition> {
        self.state[object]
            .activated_abilities
            .iter()
            .chain(self.state.effects.card_abilities_on(object))
    }

    /// The ability at `ability_index` of `card` when the card is in the
    /// zone of `player`'s that the ability functions from.
    pub(crate) fn card_ability_in_zone(
        &self,
        player: PlayerId,
        card: CardId,
        ability_index: usize,
    ) -> Option<&ActivatedAbilityDefinition> {
        let ability = self
            .card_abilities(self.state.object_of(card))
            .nth(ability_index)?;
        if ability.zone == ActivationZone::Battlefield
            || !self
                .state
                .zones
                .contains(self.state.object_of(card), ability.zone.zone(), player)
            || (self.nonmana_activation_prohibited(player, self.state.object_of(card))
                && !ability.is_mana_ability())
        {
            return None;
        }
        Some(ability)
    }

    pub(crate) fn card_activation_cost(
        &self,
        player: PlayerId,
        card: CardId,
        ability: &ActivatedAbilityDefinition,
    ) -> ManaCost {
        let definition = &self.state[self.state.object_of(card)];
        let mut cost = ability.mana_cost.clone();
        cost.purpose = SpendingContext::Activate {
            zone: ability.zone.zone(),
            source: SpendingObject::new(
                definition.subtypes.iter().map(String::as_str),
                definition.has_all_creature_types(),
                &definition.types,
                definition.color_bits() | self.global_added_colors(),
            ),
            equip: ability.equip,
        };
        self.price_card_activation_cost(player, self.state.object_of(card), ability, cost)
    }

    fn begin_activation_targets(
        &mut self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: Box<EffectiveActivation>,
        copiable_ability: Option<Arc<CopyException>>,
        x: i32,
    ) -> Result<(), AgentError> {
        if !self.activation_targets_available(player, source, ability_index, &ability, x) {
            return Err(AgentError("no legal ability targets".into()));
        }
        if Self::unattach_division(&ability) {
            let options =
                self.activation_unattach_options(player, source, ability_index, &ability, x);
            self.pending_choice = Some(PendingChoice::ActivationUnattach {
                player,
                source,
                ability_index,
                ability,
                copiable_ability,
                x,
                options,
            });
            return Ok(());
        }
        self.advance_activation_targets(ActivatedTargeting {
            player,
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            targets: Default::default(),
            spent: PaymentReceipt::default(),
        })
    }

    pub(crate) fn activation_object(&self, source: ActivationSource) -> Option<ObjectId> {
        match source {
            ActivationSource::Permanent(permanent) => self.permanent_object(permanent),
            ActivationSource::Card(card) => Some(self.state.object_of(card)),
        }
    }

    pub(super) fn pay_activation(
        &mut self,
        targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let answers = targeting.targets.into_compact_answers();
        self.begin_payment_pinning(
            targeting.player,
            Operation::Activation {
                source: targeting.source,
                ability_index: targeting.ability_index,
                ability: targeting.ability,
                copiable_ability: targeting.copiable_ability,
                answers,
                x: targeting.x,
            },
            targeting.spent.paid_as(How::Unattached).next(),
        )
    }

    /// Put the announced ability into stack form before the source pays its
    /// own costs. Frame completion puts it on the stack.
    pub(super) fn prepare_activated_ability(
        &mut self,
        player: PlayerId,
        permanent_id: PermanentId,
        ability_index: usize,
        ability: EffectiveActivation,
        x: i32,
        tap: bool,
    ) -> Result<ActivatedAbilityOnStack, AgentError> {
        // CR 602.2a, 113.7a: the ability exists apart from its source, so a
        // source that left the battlefield while mana was paid (sacrificed to
        // another mana ability) still stacks the ability from its last known
        // information. A tap cost cannot be paid by a source that is gone.
        let (source_object, source_transforms, source_definition_id, inherited_from) =
            match self.permanent_object(permanent_id) {
                Some(source_object) => (
                    source_object,
                    self.live_permanent(permanent_id).transforms,
                    self.state[source_object].definition_id,
                    self.inherited_definition_id(permanent_id),
                ),
                None => {
                    let lki = self
                        .departed_permanent_lki(permanent_id)
                        .filter(|_| !tap)
                        .ok_or_else(|| AgentError("source permanent does not exist".into()))?;
                    (
                        lki.object,
                        lki.transforms,
                        lki.definition_id,
                        lki.inherited_from,
                    )
                }
            };
        let program = !self.activation_catalog_program(
            source_object,
            source_definition_id,
            inherited_from,
            ability_index,
            ability.acquired,
            &ability.effects,
        );
        if tap {
            if !self.permanent_can_pay_tap_cost(permanent_id) {
                return Err(AgentError("source cannot pay tap cost".into()));
            }
            self.tap_permanent(permanent_id, false);
        }
        self.record_activation(permanent_id, &ability);

        let id = self.state.id_gen_mut().next_id();
        self.coverage_activated(id, source_object, ability_index, &ability);
        Ok(ActivatedAbilityOnStack {
            answers: TargetAnswers::default(),
            copiable_ability: None,
            cant_be_copied: ability.cant_be_copied,
            effects: ability.ability.effects,
            program,
            source_transforms,
            inherited_from,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            attached: self.state.permanents[permanent_id]
                .as_ref()
                .and_then(|p| p.attached_object()),
            x,
            loyalty_change: None,
            linked_set: ability.linked_set,
            acquired: ability.acquired,
            paid: PaymentReceipt::default(),
        })
    }

    /// Prepare the announced off-battlefield ability. Frame completion binds the
    /// post-cost source identity (CR 602.2b, 113.7a) before putting the
    /// ability on the stack.
    pub(super) fn prepare_card_activated_ability(
        &mut self,
        player: PlayerId,
        card: CardId,
        ability_index: usize,
        ability: EffectiveActivation,
        receipt: &PaymentReceipt,
        x: i32,
    ) -> Result<ActivatedAbilityOnStack, AgentError> {
        if !self
            .state
            .zones
            .contains(self.state.object_of(card), ability.zone.zone(), player)
            && !receipt
                .paid_as(How::Discarded)
                .any(|object| object == self.state.object_of(card))
        {
            return Err(AgentError("activation source left its zone".into()));
        }
        // The completion replaces this identity after a discard cost commits.
        let source_object = self
            .state
            .live(self.state.object_of(card))
            .ok_or_else(|| AgentError("missing activation source identity".into()))?;
        let source_definition_id = self.state[self.state.object_of(card)].definition_id;
        if ability.ninjutsu {
            // CR 702.49a: the ninja is revealed from hand as the ability is put on the stack.
            let object = self.state.object_of(card);
            self.reveal_hand_cards(player, &[object]);
        }
        let id = self.state.id_gen_mut().next_id();
        self.coverage_activated(id, source_object, ability_index, &ability);
        Ok(ActivatedAbilityOnStack {
            answers: TargetAnswers::default(),
            copiable_ability: None,
            cant_be_copied: ability.cant_be_copied,
            effects: ability.ability.effects,
            program: false,
            source_transforms: 0,
            inherited_from: None,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            attached: None,
            x,
            loyalty_change: None,
            linked_set: ability.linked_set,
            acquired: None,
            paid: PaymentReceipt::default(),
        })
    }

    /// Legal targets for one targeting requirement of `object` with already
    /// resolved `face`, excluding `object` itself from stack-spell targets.
    pub(crate) fn legal_spell_targets<'a>(
        &'a self,
        player: PlayerId,
        object: ObjectId,
        face: &PrintedCharacteristics,
        requirement: &'a TargetRequirement,
    ) -> impl Iterator<Item = Target> + 'a {
        self.targets_for_characteristics(
            requirement,
            AbilitySource::new(object, None),
            None,
            self.face_targeting_source(player, face),
            0,
            PaymentReceipt::none(),
            false,
        )
        .filter(move |target| *target != Target::StackSpell(object))
    }
}

#[cfg(test)]
mod alternative_cost_tests {
    use super::*;
    use crate::state::card::TextSwap;

    const ALL: [CastAlternative; 6] = [
        CastAlternative::Free,
        CastAlternative::Permission,
        CastAlternative::Warp,
        CastAlternative::TextSwap(TextSwap::Cleave),
        CastAlternative::FaceDown,
        CastAlternative::Cost(0),
    ];

    #[test]
    fn a_cast_takes_at_most_one_alternative_cost() {
        for first in ALL {
            let cast = CastChoices::default().choose_alternative(first).unwrap();
            for second in ALL {
                assert!(
                    cast.choose_alternative(second).is_none(),
                    "{first:?} {second:?}"
                );
            }
        }
        assert!(CastChoices::default()
            .without_mana_cost()
            .and_then(|cast| cast.with_profile(SpellProfile::Swapped(TextSwap::Cleave)))
            .is_none());
        assert!(CastChoices::default()
            .without_mana_cost()
            .unwrap()
            .with_profile(SpellProfile::Swapped(TextSwap::Cleave))
            .is_none());
    }

    #[test]
    fn answering_yes_to_a_second_alternative_is_an_error() {
        let cast = CastChoices::default()
            .choose_alternative(CastAlternative::Permission)
            .unwrap();
        assert!(cast.answer_alternative(0, true).is_err());
        let (declined, next) = cast.answer_alternative(0, false).unwrap();
        assert_eq!(declined, cast);
        assert_eq!(next, CastChoiceStep::Alternative(1));
    }

    #[test]
    fn taking_an_alternative_never_marks_a_spell_kicked() {
        for alternative in ALL {
            let cast = CastChoices::default()
                .choose_alternative(alternative)
                .unwrap();
            assert!(!cast.kicked, "{alternative:?}");
        }
        let (cast, next) = CastChoices::default().answer_alternative(2, true).unwrap();
        assert_eq!(cast.alternative, Some(CastAlternative::Cost(2)));
        assert!(!cast.kicked);
        assert_eq!(next, CastChoiceStep::Additional);
    }

    fn each_additional_cost() -> Vec<AdditionalCost> {
        use crate::state::ability::PaymentCost;
        let mana = || ManaCost::default().with_generic(1);
        vec![
            AdditionalCost::Pay(PaymentCost::Life(1)),
            AdditionalCost::Kicker(PaymentCost::Mana(mana())),
            AdditionalCost::Optional(PaymentCost::waterbend(2)),
            AdditionalCost::Optional(PaymentCost::teamwork(4)),
            AdditionalCost::Bargain,
            AdditionalCost::Gift(crate::state::card::GiftKind::Treasure),
            AdditionalCost::FlashSurcharge(PaymentCost::Mana(mana())),
            AdditionalCost::Replicate(mana()),
        ]
    }

    #[test]
    fn a_cost_marks_kicked_exactly_when_answering_yes_marks_the_cast() {
        for cost in each_additional_cost() {
            let cast = CastChoices::default().answer_additional(&cost, true);
            assert_eq!(cost.marks_kicked(), cast.kicked, "{cost:?}");
            assert_eq!(
                cost.kicked_words().is_some(),
                cost.marks_kicked(),
                "{cost:?}"
            );
            if cost.tail_choice_rank().is_some() {
                assert!(cost.is_cast_choice(), "{cost:?}");
            }
        }
    }

    #[test]
    fn the_cost_a_reader_names_for_kicked_skips_costs_that_do_not_set_it() {
        use crate::state::ability::PaymentCost;
        let kicker = AdditionalCost::Kicker(PaymentCost::Mana(ManaCost::default()));
        for shadow in [
            AdditionalCost::FlashSurcharge(PaymentCost::Mana(ManaCost::default())),
            AdditionalCost::Replicate(ManaCost::default()),
        ] {
            let card = PrintedCharacteristics {
                additional_costs: vec![shadow.clone(), kicker.clone()],
                ..Default::default()
            };
            assert_eq!(card.kicked_cost(), Some(&kicker), "{shadow:?}");
            assert!(card.has_cast_choice());
        }
    }
}
