// play.rs
// Spell casting, land plays, and activated abilities.
//
// Casting is a staged pipeline driven by `PendingChoice`:
//   X (if any) -> optional and hybrid costs -> spell mode (if any) -> targets
//   per clause -> payment.
// Activations announce X (if any) and choose targets, then pay. Both
// pipelines end in `PendingChoice::Pay`; every cost, crew and waterbend
// included, is a component of that payment (`flow/payment.rs`).
// Activations name an `ActivationSource`: a permanent, or a card whose
// ability functions from its owner's hand or graveyard (cycling, "return
// this card from your graveyard").

use std::{
    borrow::{Borrow, Cow},
    collections::{BTreeMap, HashSet},
    ops::RangeInclusive,
    sync::Arc,
};

use crate::{
    agent::action::{Action, AgentError},
    flow::{
        cast_permission::{PlayPermission, PlayRoute},
        decision::{CastOffer, EffectFrame, FrameCompletion},
        event::GameEvent,
        game::{
            ActivatedTargeting, ActivationSource, CastChoices, DivisionParent, Game,
            HybridAnnouncement, PendingChoice, SpellTargeting,
        },
        knowledge::Announcement,
        modes::ModeSelection,
        payment::{bargain_cost, AnnouncedSpell, CostComponent, Help, Operation, Payment},
        proposed_event::{EntryFace, EventBinding, ZoneEntry},
        statics::{Asker, CastProhibition, PlayerPlayRules},
        turn::{PhaseKind, StepKind},
    },
    state::{
        ability::{Effect, EffectValue, TargetRequirement},
        card::{
            ActivatedAbilityDefinition, ActivationZone, AdditionalCost, CardType, Keyword,
            PrintedCharacteristics, ProhibitedAction, SpellProfile, StaticAbility,
            TargetCostReduction,
        },
        effect::{CopyException, Modification},
        game_object::{AbilitySource, CardId, Object, ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, ManaCost, ManaSpending, SpellSnapshot, SpendingContext, SpendingObject},
        payment::{How, PaymentReceipt},
        permanent::CounterKind,
        permission::{
            LeaveStack, PlayCost, PlayFace, PlayKeyword, PlayLimit, PlayScope, PlayTerms,
        },
        predicate::{CardPredicate, GraveyardArrival},
        stack_object::ActivatedAbilityOnStack,
        zone::ZoneType,
    },
};

/// The parts of one offered cast that an unlimited permission can change.
/// Include any non-mana part of a new `PlayCost` variant in this signature.
#[derive(PartialEq, Eq)]
struct RouteCast {
    mana: Option<ManaCost>,
    additional: Vec<crate::state::ability::PaymentCost>,
    spending: Option<ManaSpending>,
    leave_stack: LeaveStack,
    waterbend: bool,
    instant_timing: bool,
    alternative_cost: bool,
    flash_surcharge: bool,
}

/// The terms fixed by a priority offer before X, optional costs, or targets.
#[cfg(any(feature = "python", test))]
pub(crate) struct CastPrice {
    pub mana: Option<ManaCost>,
    pub additional: Vec<crate::state::ability::PaymentCost>,
    pub spending: Option<ManaSpending>,
    pub waterbend: bool,
    pub leave_stack: LeaveStack,
}

/// Equal prefixes price alike even when different pip choices produced them.
fn find_payable_hybrid(
    cost: &ManaCost,
    prefix: HybridAnnouncement,
    visited: &mut HashSet<HybridAnnouncement>,
    payable: &impl Fn(ManaCost) -> Option<ManaCost>,
) -> Option<ManaCost> {
    if !visited.insert(prefix) {
        return None;
    }
    if let Some(options) = cost.hybrid_options(prefix.count()) {
        return options
            .into_iter()
            .find_map(|side| find_payable_hybrid(cost, prefix.choose(side), visited, payable));
    }
    payable(
        cost.clone()
            .with_announced_hybrid(prefix.count(), prefix.mana),
    )
}

/// CR 707.9b acquires the ability as written. Its new source supplies the
/// grant identity and spending context when the copy is activated.
fn copiable_activation(ability: &ActivatedAbilityDefinition) -> Arc<CopyException> {
    let mut retained = ability.clone();
    retained.granted_by = None;
    retained.acquired = None;
    retained.mana_cost.purpose = SpendingContext::Resolving;
    Arc::new(CopyException::GrantActivated(Box::new(retained)))
}

impl CastChoices {
    pub(crate) fn spell(self, object: &Object) -> &Arc<PrintedCharacteristics> {
        crate::cards::content_pack::spell_face(object, self.profile).expect("offered spell profile")
    }

    /// The chosen spell's mana value, including X. A transforming back face
    /// cast with disturb uses its front face's cost (CR 712.8e).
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

    pub(crate) fn with_optional_cost(self, object: &Object, pay: bool) -> Self {
        if self.spell(object).flash_surcharge().is_some() {
            Self {
                flash_surcharge: pay,
                ..self
            }
        } else {
            Self {
                kicked: pay,
                ..self
            }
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
            predicate.matches_printed_spell(spell, card.kind(), source)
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
            game.with_predicate_source(
                prohibition.source.map_or(Asker::Rules, Asker::Source),
                &prohibition.spells,
                |source| {
                    prohibition.spells.matches_printing_with_source(
                        face,
                        card.kind(),
                        mana_value,
                        face.power.unwrap_or(0),
                        GraveyardArrival::default(),
                        source,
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
        // A free cast already has an alternative cost and cannot be cleaved (CR 118.9a).
        if self.free && profile == SpellProfile::Cleaved {
            return None;
        }
        Some(CastChoices {
            profile,
            free: self.free,
            resolving: true,
            leave_stack: if self.leave_stack == LeaveStack::ExileInsteadOfGraveyard
                && !spell.types.is_instant_or_sorcery()
            {
                LeaveStack::Normal
            } else {
                self.leave_stack
            },
            ..Default::default()
        })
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
            self.priority_cast_choices(player, object, profile, route, spell, permission.as_ref());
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
            self.priority_cast_choices(player, object, profile, route, spell, permission.as_ref());
        if cast.route.is_none() && !cast.flash_surcharge && profile != SpellProfile::Cleaved {
            return None;
        }
        let mut mana = self.casting_mana_cost_with_permission(object, cast, permission.as_ref());
        if cast.flash_surcharge {
            let surcharge = spell.flash_surcharge()?;
            mana = mana.map(|cost| cost.plus(surcharge));
        }
        let mut additional: Vec<_> = spell.payment_costs().cloned().collect();
        if let Some(permission) = &permission {
            additional.extend(permission.terms.additional_costs.iter().cloned());
            additional.extend(permission.life_cost(spell));
        }
        Some(CastPrice {
            mana,
            additional,
            spending: permission.as_ref().and_then(|p| p.terms.spending),
            waterbend: permission.is_some_and(|p| p.terms.cost == PlayCost::WaterbendManaValue),
            leave_stack: cast.leave_stack,
        })
    }

    fn priority_cast_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        route: PlayRoute,
        spell: &PrintedCharacteristics,
        permission: Option<&PlayPermission<'_>>,
    ) -> CastChoices {
        let mut cast = CastChoices {
            profile,
            free: permission.is_some_and(|p| p.terms.cost == PlayCost::WithoutPayingManaCost),
            route: (route != PlayRoute::Hand).then_some(route),
            leave_stack: permission.map_or(LeaveStack::Normal, |p| p.terms.leave_stack),
            limited_route: permission.is_some_and(|p| p.limit != PlayLimit::Unlimited),
            from_prepared: permission.is_some_and(|p| p.keyword == Some(PlayKeyword::Prepared)),
            ..Default::default()
        };
        // A surcharge is mandatory only when this is the permission that
        // makes casting timely. Other flash grants still allow normal payment.
        if spell.flash_surcharge().is_some()
            && !self.can_cast_sorceries(player)
            && !self.has_instant_timing_with_flash(
                player,
                object,
                cast,
                permission.is_some_and(|p| p.terms.flash),
            )
        {
            cast.flash_surcharge = true;
        }
        cast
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

    pub fn can_play_land(&self, player: PlayerId) -> bool {
        // CR 305.1, 305.2 — Land plays use sorcery timing and are limited to
        // one per turn, plus each additional land play granted.
        self.can_cast_sorceries(player)
            && self.state.turn.lands_played < 1 + self.additional_land_plays(player)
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

    /// Whether `player` may cast spells only from their hand: an "until your
    /// next turn" restriction, or an opponent's permanent that says so.
    pub(crate) fn casts_only_from_hand(&self, player: PlayerId) -> bool {
        self.hand_only_until(player).is_some()
            || self.with_layer_board(|board| board.play_rules[player.0].cast_only_from_hand)
    }

    /// Routes opened by the object's zone, in offer order, before testing faces.
    fn play_routes(
        &self,
        player: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
        zone: ZoneType,
        rules: &PlayerPlayRules,
    ) -> Cow<'static, [PlayRoute]> {
        let card = &self.state[object];
        if !matches!(
            zone,
            ZoneType::Hand | ZoneType::Exile | ZoneType::Graveyard | ZoneType::Library
        ) {
            return Cow::Borrowed(&[]);
        }
        let hand = zone == ZoneType::Hand && card.owner == player;
        if hand && rules.play_permissions.is_empty() {
            return Cow::Borrowed(&[PlayRoute::Hand]);
        }
        let mut routes = Vec::new();
        if hand {
            routes.push(PlayRoute::Hand);
        }
        // Foretell opens on a later turn. All routes check the shared timing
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
                if ability.play_scope() == Some(PlayScope::ThisCard(zone)) {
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
            let order = match play.from {
                PlayScope::Zone {
                    zone: from,
                    owner: who,
                } if zone == from && who.includes(entry.controller, owner) => {
                    u8::from(play.limit == PlayLimit::OncePerPermanentTypeEachTurn)
                }
                PlayScope::LibraryTop { owner: who }
                    if zone == ZoneType::Library
                        && who.includes(entry.controller, owner)
                        && self.state.zones.top(zone, owner) == Some(object) =>
                {
                    u8::from(play.limit != PlayLimit::Unlimited)
                }
                PlayScope::ExiledWithSource
                    if zone == ZoneType::Exile && self.is_exiled_with(object, entry.source) =>
                {
                    0
                }
                PlayScope::ExiledWithCounter {
                    counter,
                    owner: who,
                } if zone == ZoneType::Exile
                    && who.includes(entry.controller, owner)
                    && self
                        .state
                        .object_counters
                        .get(&object)
                        .is_some_and(|counters| counters.get(counter) > 0) =>
                {
                    1
                }
                _ => continue,
            };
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

    /// Split second on the stack, or a static "can't cast spells or activate
    /// nonmana abilities" applying to `player`. It is the same for every
    /// object, so an offer scan answers it once.
    pub(super) fn nonmana_priority_locked(&self, player: PlayerId) -> bool {
        if self.state.stack_objects.iter().any(|item| {
            matches!(item, crate::state::stack_object::StackObject::Spell(spell)
                if self.spell_keywords(spell.object, spell.controller).has(Keyword::SplitSecond))
        }) {
            return true;
        }
        if !self.layer_board().static_kinds.nonmana_lock {
            return false;
        }
        self.try_for_each_functioning_static(None, |source, rule| {
            if matches!(rule, StaticAbility::Prohibit {
                who, what: ProhibitedAction::CastOrActivateNonmana, condition,
            } if who.includes(source.controller, player) && self.check_static_condition(condition, source.controller)) {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }).is_break()
    }

    /// The object's own "can't be cast". The player-wide
    /// `nonmana_priority_locked` is checked separately, once per offer scan.
    pub(super) fn cast_source_prohibited(&self, player: PlayerId, object: ObjectId) -> bool {
        self.functioning_object_statics(object).any(|ability| {
            matches!(ability, StaticAbility::Prohibit {
                who, what: ProhibitedAction::CastSource, condition,
            } if who.includes(player, player) && self.check_static_condition(condition, player))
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
            && (profile != SpellProfile::Cleaved || !terms.cost.is_alternative())
            && if face.types.is_land() {
                terms.play_lands
            } else {
                terms.predicate.is_default()
                    || (CastChoices {
                        profile,
                        ..CastChoices::default()
                    })
                    .matches_spell(self, object, &terms.predicate, asker)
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
        let (asker, controller) = if let PlayRoute::Static { source, .. } = route {
            let controller = self
                .lookup_current_permanent(source)
                .ok()
                .map_or(self.state[source].owner, |id| {
                    self.live_permanent(id).controller
                });
            (Asker::Linked(self.linked_to_printed(source)), controller)
        } else if matches!(route, PlayRoute::SelfCard(_)) {
            (Asker::Linked(self.linked_to_printed(object)), player)
        } else {
            (Asker::SourceNotKept, player)
        };
        (!permission.terms.own_turn_only || self.active_player() == player)
            && self.play_terms_permit_face(object, profile, face, &permission.terms, asker)
            && permission
                .terms
                .max_mana_value
                .as_ref()
                .is_none_or(|limit| {
                    i32::from(face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value))
                        <= self.controller_value(limit, controller)
                })
            && permission
                .terms
                .condition
                .as_ref()
                .is_none_or(|condition| self.check_static_condition(condition, controller))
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
        let routes = zone.map_or(Cow::Borrowed(&[][..]), |zone| {
            self.play_routes(player, object, profile, zone, rules)
        });
        let card = &self.state[object];
        let spell = (!routes.is_empty())
            .then(|| crate::cards::content_pack::spell_face(card, profile))
            .flatten()
            .filter(|face| {
                zone == Some(ZoneType::Hand)
                    || face.types.is_land()
                    || (!rules.cast_only_from_hand && self.hand_only_until(player).is_none())
            });
        let compare = routes.len() > 1;
        let mut admitted = Vec::new();
        (0..routes.len()).filter_map(move |index| {
            let spell = spell?;
            let route = routes[index];
            if route == PlayRoute::Hand {
                return (profile != SpellProfile::BackFace || card.modal_back).then(|| {
                    self.priority_cast_choices(player, object, profile, route, spell, None)
                });
            }
            let permission = self.resolve_play_permission(object, route);
            let permission = permission.as_ref()?;
            if !self.permission_permits_spell(player, object, profile, spell, route, permission) {
                return None;
            }
            let cast =
                self.priority_cast_choices(player, object, profile, route, spell, Some(permission));
            if compare
                && matches!(route, PlayRoute::Static { .. } | PlayRoute::SelfCard(_))
                && !cast.limited_route
            {
                let terms = &permission.terms;
                let signature = RouteCast {
                    mana: self.casting_mana_cost_with_permission(object, cast, Some(permission)),
                    additional: terms
                        .additional_costs
                        .iter()
                        .cloned()
                        .chain(permission.life_cost(spell))
                        .collect(),
                    spending: terms.spending,
                    leave_stack: terms.leave_stack,
                    waterbend: terms.cost == PlayCost::WaterbendManaValue,
                    instant_timing: self.has_instant_timing_with_flash(
                        player,
                        object,
                        cast,
                        terms.flash,
                    ),
                    alternative_cost: self.alternative_cost_available_with_permission(
                        player,
                        object,
                        cast,
                        Some(permission),
                    ),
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
    pub(super) fn spend_play_route(&mut self, player: PlayerId, cast: CastChoices) {
        if cast.limited_route {
            if let Some(route) = cast.route {
                self.state
                    .cast_permissions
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

    fn is_exiled_with(&self, object: ObjectId, source: ObjectId) -> bool {
        self.state
            .exiled_with(self.linked_to_printed(source))
            .any(|exiled| exiled == object)
    }

    /// The selected mana or alternative cost, before announcing X or applying
    /// additional costs and reductions. Announcement and payment share this
    /// choice so a fixed alternative cost cannot grant a free value of X.
    pub(crate) fn casting_mana_cost(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<ManaCost> {
        let permission = cast
            .route
            .and_then(|route| self.resolve_play_permission(object, route));
        self.casting_mana_cost_with_permission(object, cast, permission.as_ref())
    }

    fn casting_mana_cost_with_permission(
        &self,
        object: ObjectId,
        cast: CastChoices,
        permission: Option<&PlayPermission<'_>>,
    ) -> Option<ManaCost> {
        let spell = cast.spell(&self.state[object]);
        if cast.free || self.uses_exile_alternative(object, cast) {
            Some(ManaCost::default())
        } else if cast.profile == SpellProfile::Cleaved {
            // CR 702.148a: the cleave cost replaces the mana cost wherever
            // the card is cast from; face admission refuses other alternatives.
            spell.cleave_cost().cloned()
        } else if let (true, Some((cost, _))) = (cast.kicked, spell.alternative_mana()) {
            Some(cost.clone())
        } else if cast.route.is_some() {
            permission?.mana_cost(spell)
        } else {
            spell.mana_cost.clone()
        }
    }

    /// The zone `object` is cast from: where it is while its costs are
    /// paid (CR 601.2h precedes the move of CR 601.2i), or the zone a spell
    /// already on the stack left.
    fn casting_zone(&self, object: ObjectId) -> ZoneType {
        match self.state.zones.zone_of(object) {
            Some(ZoneType::Stack) | None => self
                .spell_on_stack(object)
                .map_or(ZoneType::Stack, |spell| spell.cast_from),
            Some(zone) => zone,
        }
    }

    /// Alternatives are fixed before targeting (CR 601.2b).
    pub(crate) fn spell_cost_branches(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<Vec<CostComponent>> {
        let spell = cast.spell(&self.state[object]);
        let permission = cast
            .route
            .and_then(|route| self.resolve_play_permission(object, route));
        let extra = permission
            .as_ref()
            .map_or(&[][..], |p| p.terms.additional_costs.as_slice());
        let life = permission
            .as_ref()
            .and_then(|permission| permission.life_cost(spell));
        let mut costs = spell
            .payment_costs()
            .chain(extra)
            .chain(life.as_ref())
            .peekable();
        if costs.peek().is_none() {
            return Vec::new();
        }
        CostComponent::alternatives(costs.flat_map(CostComponent::resolving).collect())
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

    /// The obligations whose hybrid symbols the caster announces at CR 601.2b.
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
        let mut cost = self.casting_mana_cost(object, cast)?.with_x(cast.x);
        cost.purpose = SpendingContext::Cast {
            spell: SpellSnapshot(Arc::clone(card_ref)),
            from: self.casting_zone(object),
        };
        if cast.flash_surcharge {
            cost = cost.plus(card_ref.flash_surcharge()?);
        }
        for component in extra {
            if let CostComponent::Mana { cost: extra, .. } = component {
                cost = cost.plus(&extra.with_x(cast.x));
            }
        }
        if let Some(replicate) = card_ref.replicate() {
            for _ in 0..cast.x {
                cost = cost.plus(replicate);
            }
        }
        if cast.kicked {
            if let Some(kicker) = card_ref.optional_cost() {
                cost = cost.plus(kicker);
            }
        }
        Some(cost)
    }

    /// CR 601.2f: price the announced obligations. Before targets are chosen,
    /// a target-dependent reduction applies if a candidate would earn it.
    pub(crate) fn effective_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        let cost = self.unpriced_spell_cost(object, cast)?;
        let hybrid = cast.hybrid.unwrap_or_default();
        if cost.hybrid_options(hybrid.count()).is_some() {
            return None;
        }
        let cost = if hybrid.count() > 0 {
            cost.with_announced_hybrid(hybrid.count(), hybrid.mana)
        } else {
            cost
        };
        Some(self.price_spell_cost(player, object, cast, targets, cost))
    }

    pub(super) fn price_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
        mut cost: ManaCost,
    ) -> ManaCost {
        let card_ref = cast.spell(&self.state[object]);
        if self.layer_board().static_kinds.spell_cost_increase {
            self.for_each_functioning_static(None, |source, ability| {
                if let StaticAbility::SpellsCostMore {
                    who,
                    predicate,
                    mana,
                } = ability
                {
                    if who.includes(source.controller, player)
                        && cast.matches_spell(self, object, predicate, Asker::Source(source.object))
                    {
                        cost = cost.plus(mana);
                    }
                }
            });
        }
        for ability in self.functioning_object_statics(object) {
            let count = match ability {
                StaticAbility::CostsLess { amount, condition } => {
                    if condition.as_ref().is_some_and(|condition| {
                        !self.check_source_condition(condition, player, object)
                    }) {
                        continue;
                    }
                    self.bound_value(amount, player, Some(object), None).max(0) as usize
                }
                _ => continue,
            };
            cost = cost.reduced_generic(u8::try_from(count).unwrap_or(u8::MAX));
        }
        if let Some(reduction) = card_ref.cost_reduction_if_targets() {
            let amount = match targets {
                Some(targets) => {
                    self.target_reduction(reduction, Asker::Source(object), targets.iter().copied())
                }
                None => self.target_reduction(
                    reduction,
                    Asker::Source(object),
                    card_ref
                        .target_requirements()
                        .iter()
                        .flat_map(|requirement| {
                            self.legal_spell_targets(player, object, card_ref, requirement)
                        }),
                ),
            };
            cost = cost.reduced_generic(amount);
        }
        // CR 601.2h: any-type spending applies to the total cost, once
        // additional costs and reductions are settled (CR 601.2f): Tinybones's
        // stash, an exact grant's permission, or a static ability.
        let mut spending = cast
            .route
            .and_then(|route| self.resolve_play_permission(object, route))
            .and_then(|permission| permission.terms.spending);
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::SpendAnyManaToCast(predicate) = ability {
                if cast.matches_spell(self, object, predicate, Asker::Source(source.object)) {
                    spending = Some(ManaSpending::AnyType);
                }
                return;
            }
            if let StaticAbility::SpellsFromOutsideHandCostLess(amount) = ability {
                if self.casting_zone(object) != ZoneType::Hand {
                    cost = cost.reduced_generic(*amount);
                }
                return;
            }
            if let StaticAbility::SpellsCostLessMana(reduction) = ability {
                cost = cost.reduced_by(reduction);
                return;
            }
            let StaticAbility::SpellsCostLess(reduction) = ability else {
                return;
            };
            if cast.matches_spell(
                self,
                object,
                &reduction.predicate,
                Asker::Source(source.object),
            ) && self.check_source_condition(&reduction.condition, player, source.object)
            {
                let generic =
                    self.spell_cost_value(&reduction.generic, player, source.object, card_ref);
                cost = cost.reduced_generic(u8::try_from(generic.max(0)).unwrap_or(u8::MAX));
            }
        });
        match spending {
            Some(spending) => cost.spent_as(spending),
            None => cost,
        }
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
        if !self.can_play_land(player) {
            return Err(AgentError("cannot play land now".to_string()));
        }

        self.announce(Announcement::Land, |game| {
            // CR 305.2 — Track one normal land play per turn.
            let controller = (game.state[object].owner != player).then_some(player);
            game.start_public_land_play(player, object);
            game.spend_play_route(player, cast);
            game.state.turn.lands_played += 1;
            if let Some(sink) = game.presentation.as_deref_mut() {
                sink.land_play = Some(object);
            }
            if game.state.zones.zone_of(object) == Some(ZoneType::Exile) {
                game.emit_trigger_event(GameEvent::ExiledCardPlayed {
                    player,
                    exiled: object,
                });
            }
            let mut frame = EffectFrame::new(player, Vec::new());
            frame.batch = Some(game.event_batch(
                EventBinding::None,
                [game.zone_move_proposal(
                    object,
                    ZoneType::Battlefield,
                    ZoneEntry {
                        controller,
                        face: EntryFace::played_as(profile, &game.state[object]),
                        library_top_departure: game.is_library_top(object),
                        ..Default::default()
                    },
                )],
            ));
            frame.completion = FrameCompletion::PlayLand(card);
            game.run_frame(frame);
            Ok(())
        })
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

    /// CR 601.2b — announce X (or a replicate count), then any optional additional cost, before
    /// modes and targets. Replacing a printed X cost with a free cast or a
    /// fixed alternative fixes X to zero (CR 107.3b).
    pub(super) fn begin_cast(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        if self.nonmana_priority_locked(player) || self.cast_source_prohibited(player, object) {
            return Err(AgentError("casting this spell is prohibited".into()));
        }
        if self.with_layer_board(|board| !board.play_rules[player.0].cast_prohibitions.is_empty()) {
            let board = self.layer_board();
            self.check_cast_prohibitions(
                player,
                object,
                cast,
                &board.play_rules[player.0].cast_prohibitions,
            )?;
        }
        self.announce(Announcement::Spell, |game| {
            if game.cast_needs_x_announcement(object, cast) {
                game.pending_choice = Some(PendingChoice::AnnounceX {
                    player,
                    object,
                    cast,
                });
                return Ok(());
            }
            game.begin_kicker_choice(player, object, cast)
        })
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
        let additional_x = card.required_waterbend().is_some_and(|cost| cost.x > 0);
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
        if self.uses_exile_alternative(object, cast)
            && self
                .exile_alternative_objects(player, object, cast)
                .is_empty()
        {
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
        let payable = |announced| {
            let priced = self.price_spell_cost(player, object, cast, targets, announced);
            self.can_pay_priced_spell(player, object, cast, &priced, life, extra)
                .then_some(priced)
        };
        let hybrid = cast.hybrid.unwrap_or_default();
        if cost.hybrid_options(0).is_none() {
            payable(cost)
        } else {
            find_payable_hybrid(&cost, hybrid, &mut HashSet::new(), &payable)
        }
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
        let card = cast.spell(&self.state[object]);
        // A sacrificed or foraged permanent can still tap for mana first,
        // but can't also be sacrificed for it.
        let sacrifice = extra.iter().find_map(|part| match part {
            CostComponent::Sacrifice(cost, _) => Some(cost),
            _ => None,
        });
        if let Some(additional) = sacrifice {
            let candidates =
                self.sacrifice_candidates(player, &additional.predicate, Asker::Source(object));
            return self.can_pay_mana_with_sacrifices(
                player,
                cost,
                candidates,
                additional.count,
                life,
            );
        }
        if cast.kicked && card.bargain() {
            return self
                .sacrifice_candidates(player, &bargain_cost().predicate, Asker::Source(object))
                .any(|id| self.can_pay_mana_and_life(player, cost, Some(id), life));
        }
        if extra
            .iter()
            .any(|part| matches!(part, CostComponent::Forage { .. }))
        {
            return self.can_forage(player, object, cost, life);
        }
        let help = self.spell_help(player, object, cast, cost);
        if help != Help::default() {
            let pool = self.pooled_mana(player);
            self.payable_with_help_and_life(
                player,
                &pool,
                cost,
                crate::flow::payment::CostPermissionContext::from_help(help),
                life,
            )
        } else {
            self.can_pay_mana_and_life(player, cost, None, life)
        }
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
                .legal_x_values(player, object, cast, 0..=u8::MAX)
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

    /// Legal announcements within the requested range. Payability is monotone
    /// in X, but cast prohibitions can leave gaps among the payable values.
    pub(super) fn legal_x_values(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        candidates: RangeInclusive<u8>,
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
        let board = self.layer_board();
        candidates
            .take_while(move |&x| {
                usize::from(x) <= target_limit
                    && (x == 0 || self.can_pay_cast(player, object, CastChoices { x, ..cast }))
            })
            .filter(move |&x| {
                let prohibitions = &board.play_rules[player.0].cast_prohibitions;
                prohibitions.is_empty()
                    || !CastChoices { x, ..cast }.prohibited_by(self, object, prohibitions)
            })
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
                .legal_x_values(player, object, cast, x..=x)
                .next()
                .is_none()
        {
            return Err(AgentError("illegal value of X".into()));
        }
        self.pending_choice = None;
        self.begin_kicker_choice(player, object, CastChoices { x, ..cast })
    }

    /// CR 601.2b — offer the optional additional cost when the total cost
    /// including it is payable.
    fn begin_kicker_choice(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Result<(), AgentError> {
        match self.fixed_cast_cost_choices(player, object, cast) {
            Some(fixed) => self.begin_mode_selection(player, object, fixed),
            None => {
                self.pending_choice = Some(PendingChoice::KickerChoice {
                    player,
                    object,
                    cast,
                });
                Ok(())
            }
        }
    }

    /// The announcement and preview share forced cost choices. None means
    /// both the base and optional/alternative payment are still possible.
    pub(crate) fn fixed_cast_cost_choices(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<CastChoices> {
        if cast.spell(&self.state[object]).flash_surcharge().is_some() {
            let paid = CastChoices {
                flash_surcharge: true,
                ..cast
            };
            return (cast.flash_surcharge
                || cast.resolving
                || !self.can_pay_cast(player, object, paid))
            .then_some(cast);
        }
        let kicked = CastChoices {
            kicked: true,
            ..cast
        };
        // CR 118.9a: a free cast cannot also take an alternative cost.
        let card = cast.spell(&self.state[object]);
        let alternative = self.alternative_cost_available(player, object, cast);
        let optional = card.optional_cost().is_some() || card.bargain() || card.gift().is_some();
        if (alternative || optional) && self.can_pay_cast(player, object, kicked) {
            if self.can_pay_cast(player, object, cast)
                && self
                    .cast_with_available_targets(player, object, cast)
                    .is_some_and(|available| !available.kicked)
            {
                None
            } else {
                Some(kicked)
            }
        } else {
            Some(cast)
        }
    }

    /// Whether `object` has an alternative cost `player` may choose now: an
    /// exile alternative, or alternative mana whose condition holds.
    pub(crate) fn alternative_cost_available(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        let permission = cast
            .route
            .and_then(|route| self.resolve_play_permission(object, route));
        self.alternative_cost_available_with_permission(player, object, cast, permission.as_ref())
    }

    fn alternative_cost_available_with_permission(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        permission: Option<&PlayPermission<'_>>,
    ) -> bool {
        if cast.free || permission.is_some_and(|permission| permission.terms.cost.is_alternative())
        {
            return false;
        }
        let card = cast.spell(&self.state[object]);
        card.exile_alternative().is_some()
            || card
                .alternative_mana()
                .is_some_and(|(_, condition)| self.check_static_condition(condition, player))
    }

    /// Each mandatory clause needs its minimum number of distinct targets
    /// (CR 601.2c). A kicker may replace that minimum with “any number”.
    pub(crate) fn cast_with_available_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        mut cast: CastChoices,
    ) -> Option<CastChoices> {
        let spell = cast.spell(&self.state[object]);
        let requirements = spell.target_requirements();
        for index in 0..requirements.len() {
            if !self.clause_has_targets(player, object, cast, &requirements, index) {
                requirements[index].up_to_if_kicked?;
                cast.kicked = true;
            }
        }
        Some(cast)
    }

    /// Whether clause `index` of `requirements` can get its minimum number
    /// of targets (CR 601.2c) while every later clause relating to it keeps
    /// a partner. A clause with its own relation is checked from the clause
    /// it names, whose candidates must leave it a partner.
    fn clause_has_targets(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        requirements: &[TargetRequirement],
        index: usize,
    ) -> bool {
        let requirement = &requirements[index];
        let minimum = requirement.min_for(i32::from(cast.x), cast.kicked);
        if minimum == 0 {
            return true;
        }
        let spell = cast.spell(&self.state[object]);
        let candidates = |clause| self.legal_spell_targets(player, object, spell, clause);
        candidates(requirement)
            .filter(|&target| {
                requirement.relation.is_some()
                    || self.relations_admit(
                        requirements,
                        index,
                        target,
                        std::iter::empty(),
                        candidates,
                    )
            })
            .nth(minimum - 1)
            .is_some()
    }

    /// Resolve the pending kicker choice, then continue the pipeline.
    pub(crate) fn kicker_choice_action(
        &mut self,
        player: PlayerId,
        pay: bool,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::KickerChoice {
            player: chooser,
            object,
            cast,
        }) = self.pending_choice
        else {
            return Err(AgentError("no kicker choice is pending".to_string()));
        };
        if chooser != player {
            return Err(AgentError("wrong player for kicker choice".to_string()));
        }
        self.pending_choice = None;
        let cast = cast.with_optional_cost(&self.state[object], pay);
        self.begin_mode_selection(player, object, cast)
    }

    /// The generic part of `card`'s total cost that `cast` lets `player`
    /// pay by waterbending: a required waterbend additional cost, an
    /// optional one once chosen, or all of a cost granted as
    /// "waterbending {X}" (Hama).
    pub(crate) fn cast_waterbend_generic(&self, object: ObjectId, cast: CastChoices) -> u8 {
        let card_ref = cast.spell(&self.state[object]);
        let optional = card_ref
            .additional_costs
            .iter()
            .filter_map(|cost| match cost {
                AdditionalCost::Waterbend(waterbend) if cast.kicked => Some(waterbend.generic()),
                _ => None,
            });
        let required = card_ref
            .required_waterbend()
            .map(|cost| cost.with_x(cast.x).generic());
        let waterbend = optional.chain(required).fold(0u8, u8::saturating_add);
        let granted = cast
            .route
            .and_then(|route| self.resolve_play_permission(object, route))
            .is_some_and(|permission| permission.terms.cost == PlayCost::WaterbendManaValue);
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
        let mut grant = |cost: &AdditionalCost| match cost {
            AdditionalCost::Convoke => help.convoke = true,
            AdditionalCost::Improvise => help.improvise = true,
            AdditionalCost::Delve => help.delve = Some(object),
            _ => {}
        };
        cast.spell(&self.state[object])
            .additional_costs
            .iter()
            .for_each(&mut grant);
        self.for_each_functioning_static(Some(player), |source, ability| {
            if let StaticAbility::SpellsHave { predicate, cost } = ability {
                if cast.matches_spell(self, object, predicate, Asker::Source(source.object)) {
                    grant(cost);
                }
            }
        });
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
        self.mode_selection(player, rule, chosen, |mode| {
            let requirements = spell.target_requirements_for_modes(&[mode]);
            (0..requirements.len())
                .all(|index| self.clause_has_targets(player, object, cast, &requirements, index))
        })
    }

    fn begin_mode_selection(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        mut cast: CastChoices,
    ) -> Result<(), AgentError> {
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
                    )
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
        while self.hybrid_options(object, cast).is_some() {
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
                        .cast_with_hybrid_side(object, cast, usize::from(second))
                        .unwrap();
                }
            }
        }
        self.advance_spell_modes(player, object, cast, Vec::new())
    }

    fn advance_spell_modes(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen_modes: Vec<usize>,
    ) -> Result<(), AgentError> {
        match self.spell_mode_selection(player, object, cast, &chosen_modes) {
            ModeSelection::Impossible => Err(AgentError("no legal spell modes".into())),
            ModeSelection::Complete => self.advance_target_selection(SpellTargeting::new(
                player,
                object,
                cast,
                chosen_modes,
            )),
            ModeSelection::Choose(_) => {
                self.pending_choice = Some(PendingChoice::SpellMode {
                    player,
                    object,
                    cast,
                    chosen_modes,
                });
                Ok(())
            }
        }
    }

    pub(crate) fn hybrid_options(
        &self,
        object: ObjectId,
        cast: CastChoices,
    ) -> Option<[(Color, u8); 2]> {
        self.unpriced_spell_cost(object, cast)?
            .hybrid_options(cast.hybrid.unwrap_or_default().count())
    }

    pub(super) fn cast_with_hybrid_side(
        &self,
        object: ObjectId,
        cast: CastChoices,
        mode: usize,
    ) -> Option<CastChoices> {
        let side = *self.hybrid_options(object, cast)?.get(mode)?;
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
            self.cast_with_hybrid_side(object, cast, mode)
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
            .cast_with_hybrid_side(object, cast, mode)
            .filter(|&next| chooser == player && self.can_pay_cast(player, object, next))
        else {
            return Err(AgentError("illegal hybrid announcement".into()));
        };
        self.pending_choice = None;
        self.begin_mode_selection(player, object, next)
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
        if !matches!(self.spell_mode_selection(*player, *object, *cast, chosen_modes), ModeSelection::Choose(actions) if actions.contains(action))
        {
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
            self.advance_spell_modes(player, object, cast, chosen_modes)
        } else {
            self.advance_target_selection(SpellTargeting::new(player, object, cast, chosen_modes))
        }
    }

    /// Evaluate a clause's division total at announcement time (CR 601.2d, 602.2b).
    pub(crate) fn announcement_division_total(
        &self,
        value: &EffectValue,
        player: PlayerId,
        source: Option<ObjectId>,
        x: i32,
    ) -> i32 {
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.x = x;
        if let Some(source) = source {
            frame.bind_source(Some(source), Some(source));
        }
        self.effect_value(value, &frame)
    }

    /// Maximum targets selectable for `clause`, capped by any announced division
    /// total (CR 601.2d: each target must receive at least 1).
    pub(crate) fn effective_clause_max(
        &self,
        clause: &TargetRequirement,
        player: PlayerId,
        source: Option<ObjectId>,
        x: i32,
        kicked: bool,
    ) -> usize {
        let base = clause.max_for(x, kicked);
        match &clause.division {
            Some(value) => {
                let total = self
                    .announcement_division_total(value, player, source, x)
                    .max(0) as usize;
                base.min(total)
            }
            None => base,
        }
    }

    /// Finish target selection for one spell clause, entering sequential division
    /// when `requirement.division` is set and multiple targets need shares.
    fn finish_spell_clause(&mut self, mut targeting: SpellTargeting) -> Result<(), AgentError> {
        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_modes(&targeting.chosen_modes);
        let division = requirements
            .get(targeting.requirement_index)
            .and_then(|req| req.division.as_ref())
            .cloned();
        if let Some(value) = division {
            let total = self
                .announcement_division_total(
                    &value,
                    targeting.player,
                    Some(targeting.object),
                    i32::from(targeting.cast.x),
                )
                .max(0);
            let slots: Vec<usize> = targeting
                .clause_slots(targeting.requirement_index)
                .collect();
            return self.begin_division(slots, total, DivisionParent::Spell(targeting));
        }
        targeting.requirement_index += 1;
        self.advance_target_selection(targeting)
    }

    /// Begin sequential amount assignment for `slots` summing to `total`,
    /// auto-assigning when no real choice exists (0 targets, 1 target, or
    /// every target forced to 1).
    pub(super) fn begin_division(
        &mut self,
        slots: Vec<usize>,
        total: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        if slots.is_empty() {
            return self.finish_division_parent(parent);
        }
        let chosen_len = parent.chosen().len();
        let divisions = parent.divisions_mut();
        if divisions.len() < chosen_len {
            divisions.resize(chosen_len, 0);
        }
        self.advance_division(slots, 0, total, parent)
    }

    /// Auto-assign remaining slots when no choice remains, otherwise suspend on
    /// `PendingChoice::DivideAmount`.
    fn advance_division(
        &mut self,
        slots: Vec<usize>,
        next: usize,
        remaining: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        let rem_targets = (slots.len() - next) as i32;
        if rem_targets == 1 {
            parent.divisions_mut()[slots[next]] = remaining;
            return self.finish_division_parent(parent);
        }
        if remaining <= rem_targets {
            let divisions = parent.divisions_mut();
            for &slot in &slots[next..] {
                divisions[slot] = 1;
            }
            return self.finish_division_parent(parent);
        }
        self.pending_choice = Some(PendingChoice::DivideAmount {
            player: parent.player(),
            slots,
            next,
            remaining,
            parent: Box::new(parent),
        });
        Ok(())
    }

    /// Assign `mode` as the divided amount for the current target slot.
    pub(crate) fn choose_division_amount(
        &mut self,
        actor: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::DivideAmount {
            player,
            slots,
            next,
            remaining,
            mut parent,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no division choice is pending".into()));
        };
        let rem_targets = (slots.len() - next) as i32;
        let max_amt = remaining - (rem_targets - 1);
        let amount = i32::try_from(mode).unwrap_or(0);
        if actor != player || amount < 1 || amount > max_amt {
            self.pending_choice = Some(PendingChoice::DivideAmount {
                player,
                slots,
                next,
                remaining,
                parent,
            });
            return Err(AgentError("illegal division amount".into()));
        }
        parent.divisions_mut()[slots[next]] = amount;
        self.advance_division(slots, next + 1, remaining - amount, *parent)
    }

    fn finish_division_parent(&mut self, parent: DivisionParent) -> Result<(), AgentError> {
        match parent {
            DivisionParent::Spell(mut targeting) => {
                targeting.requirement_index += 1;
                self.advance_target_selection(targeting)
            }
            DivisionParent::Activation(targeting) => self.next_activation_clause(targeting),
            DivisionParent::Trigger {
                requirement,
                chosen,
                divisions,
                ..
            } => {
                self.next_trigger_division(requirement + 1, chosen, divisions);
                Ok(())
            }
        }
    }

    /// Move the casting pipeline to `targeting.requirement_index`, skipping
    /// requirements with no legal targets when they're optional, and
    /// finishing the cast once all requirements are satisfied.
    fn advance_target_selection(
        &mut self,
        mut targeting: SpellTargeting,
    ) -> Result<(), AgentError> {
        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_modes(&targeting.chosen_modes);
        loop {
            let Some(requirement) = requirements.get(targeting.requirement_index) else {
                return self.finish_casting(targeting);
            };
            let max = self.effective_clause_max(
                requirement,
                targeting.player,
                Some(targeting.object),
                i32::from(targeting.cast.x),
                targeting.cast.kicked,
            );
            let legal = self
                .remaining_legal_targets(&targeting, &requirements)
                .into_iter()
                .filter(|target| {
                    self.target_leaves_cost_payable(
                        targeting.player,
                        targeting.object,
                        targeting.cast,
                        &targeting.chosen,
                        *target,
                    )
                })
                .collect::<Vec<_>>();
            if legal.is_empty() || max == 0 {
                if requirement.min_for(i32::from(targeting.cast.x), targeting.cast.kicked) == 0 {
                    targeting.requirement_index += 1;
                    continue;
                }
                return Err(AgentError("no legal targets".to_string()));
            }
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets: legal,
            });
            return Ok(());
        }
    }

    pub(crate) fn target_reduction(
        &self,
        reduction: &TargetCostReduction,
        asker: Asker<'_>,
        targets: impl Iterator<Item = Target>,
    ) -> u8 {
        targets
            .filter_map(|target| match target {
                Target::Permanent(id)
                    if self.permanent_matches_predicate(id, &reduction.predicate, asker) =>
                {
                    let count = reduction
                        .per_counter
                        .map_or(1, |kind| self.live_permanent(id).counters.get(kind));
                    Some(
                        reduction
                            .generic
                            .saturating_mul(u8::try_from(count).unwrap_or(u8::MAX)),
                    )
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Whether `player`'s activation of `ability` is priced by its targets
    /// (CR 601.2f, 602.2b): its own "costs less if it targets" reduction, or
    /// an equip ability while they control a creature that makes equipping
    /// it cheaper.
    pub(crate) fn activation_priced_by_targets(
        &self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        ability.target_cost_reduction.is_some()
            || ability.equip
                && self.with_layer_board(|board| board.play_rules[player.0].equip_target_reduction)
    }

    /// The generic mana `player`'s activation of `ability` takes off for
    /// `targets`: its own target reduction plus, for an equip ability, what
    /// a targeted creature they control takes off equipping it.
    pub(crate) fn activation_target_reduction(
        &self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
        asker: Asker<'_>,
        targets: impl Iterator<Item = Target> + Clone,
    ) -> u8 {
        let own = ability
            .target_cost_reduction
            .as_ref()
            .map_or(0, |reduction| {
                self.target_reduction(reduction, asker, targets.clone())
            });
        if !ability.equip
            || !self.with_layer_board(|board| board.play_rules[player.0].equip_target_reduction)
        {
            return own;
        }
        let equip = targets
            .filter_map(|target| match target {
                Target::Permanent(id) if self.live_permanent(id).controller == player => {
                    Some(self.with_layer_view(id, |view| {
                        view.static_abilities
                            .iter()
                            .map(|ability| match ability {
                                StaticAbility::EquipTargetingThisCostsLess(generic) => *generic,
                                _ => 0,
                            })
                            .fold(0u8, u8::saturating_add)
                    }))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0);
        own.saturating_add(equip)
    }

    /// With a target-dependent reduction, a choice that would leave the
    /// spell's total cost unpayable is not offered (CR 601.2f-h).
    pub(crate) fn target_leaves_cost_payable(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen: &[Target],
        target: Target,
    ) -> bool {
        if cast
            .spell(&self.state[object])
            .cost_reduction_if_targets()
            .is_none()
            && cast.additional_cost.is_none()
        {
            return true;
        }
        let targets: Vec<Target> = chosen.iter().copied().chain([target]).collect();
        self.can_pay_cast_with_targets(player, object, cast, Some(&targets))
    }

    /// Candidates for clause `clause` of a spell being cast, given every
    /// target chosen so far and the clause each went to.
    fn remaining_legal_targets(
        &self,
        targeting: &SpellTargeting,
        requirements: &[TargetRequirement],
    ) -> Vec<Target> {
        let clause = targeting.requirement_index;
        let requirement = &requirements[clause];
        let x = i32::from(targeting.cast.x);
        let spell = targeting.cast.spell(&self.state[targeting.object]);
        let pairs = targeting
            .chosen_req_indices
            .iter()
            .copied()
            .zip(targeting.chosen.iter().copied());
        let candidates =
            |clause| self.legal_spell_targets(targeting.player, targeting.object, spell, clause);
        let chosen = targeting.clause_targets(clause);
        let legal = candidates(requirement).filter(|target| {
            self.can_add_clause_target(requirement, x, chosen.clone(), *target)
                && self.relations_admit(requirements, clause, *target, pairs.clone(), candidates)
        });
        self.with_partners(requirement, x, chosen.clone(), legal, |targets| {
            targets.collect()
        })
    }

    /// Handle a ChooseTarget action for the pending cast.
    pub(crate) fn choose_target_action(
        &mut self,
        player: PlayerId,
        target: Target,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ChooseTargets {
            mut targeting,
            legal_targets,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no target choice is pending".to_string()));
        };

        if targeting.player != player {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("wrong player for target choice".to_string()));
        }
        if !legal_targets.contains(&target) {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("target is not legal".to_string()));
        }

        targeting.choose(target);

        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_modes(&targeting.chosen_modes);
        let requirement = &requirements[targeting.requirement_index];
        let effective_max = self.effective_clause_max(
            requirement,
            targeting.player,
            Some(targeting.object),
            i32::from(targeting.cast.x),
            targeting.cast.kicked,
        );

        if targeting.clause_slots(targeting.requirement_index).count() >= effective_max {
            return self.finish_spell_clause(targeting);
        }

        let legal = self.remaining_legal_targets(&targeting, &requirements);
        if legal.is_empty() {
            return self.finish_spell_clause(targeting);
        }
        self.pending_choice = Some(PendingChoice::ChooseTargets {
            targeting,
            legal_targets: legal,
        });
        Ok(())
    }

    /// Stop choosing targets for an "up to N" requirement (its minimum has
    /// been met) and advance to the next requirement.
    pub(crate) fn finish_targets_action(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let Some(PendingChoice::ChooseTargets {
            targeting,
            legal_targets,
        }) = self.pending_choice.take()
        else {
            return Err(AgentError("no target choice is pending".to_string()));
        };
        if targeting.player != player {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError("wrong player for target choice".to_string()));
        }

        let requirements = targeting
            .cast
            .spell(&self.state[targeting.object])
            .target_requirements_for_modes(&targeting.chosen_modes);
        let requirement = &requirements[targeting.requirement_index];
        let chosen_in_req = targeting.clause_slots(targeting.requirement_index).count();
        if chosen_in_req < requirement.min_for(i32::from(targeting.cast.x), targeting.cast.kicked) {
            self.pending_choice = Some(PendingChoice::ChooseTargets {
                targeting,
                legal_targets,
            });
            return Err(AgentError(
                "minimum number of targets not chosen".to_string(),
            ));
        }
        self.finish_spell_clause(targeting)
    }

    fn finish_casting(&mut self, targeting: SpellTargeting) -> Result<(), AgentError> {
        let division = targeting.cast.spell(&self.state[targeting.object]).division;
        let player = targeting.player;
        let spell = AnnouncedSpell {
            object: targeting.object,
            cast: targeting.cast,
            chosen_modes: targeting.chosen_modes,
            targets: targeting.chosen,
            target_req_indices: targeting.chosen_req_indices,
            target_divisions: targeting.target_divisions,
            target_shares: Vec::new(),
        };
        if division > 0 && !spell.targets.is_empty() {
            self.pending_choice = Some(PendingChoice::DivideAmongTargets {
                player,
                spell: Box::new(spell),
            });
            Ok(())
        } else {
            self.begin_payment(player, Operation::Spell(spell))
        }
    }

    pub(crate) fn divide_target_action(
        &mut self,
        player: PlayerId,
        amount: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::DivideAmongTargets {
            player: chooser,
            spell,
        }) = self.pending_choice.as_mut()
        else {
            return Err(AgentError("no target division pending".into()));
        };
        if *chooser != player
            || !spell
                .shares(spell.cast.spell(&self.state[spell.object]).division)
                .contains(&amount)
        {
            return Err(AgentError("illegal target share".into()));
        }
        spell.target_shares.push(amount as u8);
        if spell.target_shares.len() == spell.targets.len() {
            let Some(PendingChoice::DivideAmongTargets { spell, .. }) = self.pending_choice.take()
            else {
                unreachable!()
            };
            self.begin_payment(player, Operation::Spell(*spell))?;
        }
        Ok(())
    }

    /// Whether `cast` takes `card`'s exile-from-hand alternative cost: such a
    /// card's kicked flag means the alternative, which costs no mana.
    pub(super) fn uses_exile_alternative(&self, object: ObjectId, cast: CastChoices) -> bool {
        cast.kicked
            && cast
                .spell(&self.state[object])
                .exile_alternative()
                .is_some()
    }

    /// The cards `player` may exile for `card`'s exile-from-hand alternative
    /// cost: other matching cards in hand while `card` is cast from hand,
    /// paying its costs, and, if the cost says so, outside `player`'s turn.
    pub(crate) fn exile_alternative_objects(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<ObjectId> {
        let Some((predicate, not_your_turn)) = cast.spell(&self.state[object]).exile_alternative()
        else {
            return Vec::new();
        };
        if (not_your_turn && self.active_player() == player)
            || !self.state.zones.contains(object, ZoneType::Hand, player)
        {
            return Vec::new();
        }
        self.state
            .zone_cards(ZoneType::Hand, player)
            .map(|card| self.state.object_of(card))
            .filter(|&other| {
                other != object
                    && self.object_matches_predicate(other, predicate, Asker::Source(object))
            })
            .collect()
    }

    pub(super) fn commit_spell_payment(&mut self, player: PlayerId, payment: Payment) {
        let Operation::Spell(AnnouncedSpell {
            object,
            cast,
            chosen_modes,
            targets,
            target_req_indices,
            target_divisions,
            target_shares,
        }) = payment.operation
        else {
            unreachable!("activation prepared before costs")
        };
        // Recorded before the move, so its invalidation precedes the move's
        // board reads; the move then names the stack appearance.
        self.state.turn.casts_mut().this_turn[player.0].push(crate::flow::turn::RecordedCast {
            object,
            profile: cast.profile,
        });
        if cast.spell(&self.state[object]).types.is_creature() {
            self.end_next_creature_cast_flash(player);
        }
        let exiled = (self.state.zones.zone_of(object) == Some(ZoneType::Exile)).then_some(object);
        if let Some(exiled) = exiled {
            self.end_until_source_cast_from_exile(exiled);
        }
        // CR 601.2i — A cast spell is put onto the stack.
        let object =
            self.push_spell_to_stack(object, player, targets.clone(), target_req_indices, cast);
        self.state.name_last_cast(player, object);
        if self.state.effects.awaits_spell(player) {
            self.state.effects.bind_next_spell(player, object);
        }
        let Some(crate::state::stack_object::StackObject::Spell(spell)) =
            self.state.stack_objects_mut().last_mut()
        else {
            unreachable!("just pushed spell")
        };
        let paid = u32::from(payment.receipt.total());
        spell.target_shares = target_shares;
        spell.chosen_modes = chosen_modes;
        spell.spent = payment.receipt;
        spell.target_divisions = target_divisions;
        let total = &mut self.state.turn_history_mut(player).mana_spent_casting;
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
        if let Some(exiled) = exiled {
            self.emit_trigger_event(GameEvent::ExiledCardPlayed { player, exiled });
        }
        self.emit_permanents_targeted(&targets, Target::StackSpell(object), player);
        self.complete_announcement(Announcement::Spell);
    }

    /// Ward (CR 702.21) — each targeted permanent sees, once, the spell or
    /// ability that targeted it as that object is put on the stack.
    pub(crate) fn emit_permanents_targeted(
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
            if let Target::Permanent(permanent) = *target {
                self.emit(GameEvent::PermanentTargeted {
                    permanent,
                    by,
                    by_controller,
                });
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
            || (!ability.is_mana_ability()
                && self.nonmana_activation_prohibited(player, permanent.object))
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
        if permanent.activation_used(
            ability_index,
            ability,
            ability.restrictions.exhaust && self.exhaust_reuse_available(player),
        ) {
            return Err(AgentError("ability was already activated".into()));
        }
        if ability.taps_source() && !self.permanent_can_tap(permanent_id) {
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
                if !game.has_legal_activation_x(player, permanent_id, ability_index, ability) {
                    return Err(AgentError("no payable value of X".into()));
                }
                game.record_activation_start(player, ability);
                game.pending_choice = Some(PendingChoice::ActivationX {
                    player,
                    permanent: permanent_id,
                    ability_index,
                    ability: Box::new(ability.clone()),
                    copiable_ability,
                });
                return Ok(());
            }
            if ability.tap_power().is_some_and(|(power, _)| {
                game.crew_power_available(player, permanent_id) < i64::from(power)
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
            game.begin_activation_targets(
                player,
                source,
                ability_index,
                Box::new(ability.clone()),
                copiable_ability,
                0,
            )
        })
    }

    /// CR 702.177b checks the start of the announcement, before paying any costs.
    pub(super) fn record_activation_start(
        &mut self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) {
        if ability.restrictions.exhaust {
            self.state
                .turn_history_mut(player)
                .exhaust_abilities_activated += 1;
        }
    }

    /// CR 606.5 combines the printed symbol, additional loyalty costs and
    /// continuous modifiers into one signed cost. This is its offset at any X.
    pub(super) fn loyalty_cost_adjustment(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability: &ActivatedAbilityDefinition,
    ) -> i32 {
        let source_counters = |cost: Option<(CounterKind, u16)>| {
            cost.filter(|(kind, _)| *kind == CounterKind::Loyalty)
                .map_or(0, |(_, count)| i32::from(count))
        };
        let additional =
            source_counters(ability.add_counters()) - source_counters(ability.remove_counters());
        let ActivationSource::Permanent(source) = source else {
            return additional;
        };
        additional
            + self.with_layer_board(|board| {
                let adjustment = board.play_rules[player.0].loyalty_adjustment;
                if adjustment != 0
                    && board.get(source).is_some_and(|view| {
                        view.types
                            .types
                            .contains(&crate::state::card::CardType::Planeswalker)
                    })
                {
                    adjustment
                } else {
                    0
                }
            })
    }

    pub(super) fn can_pay_ability_counters(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        let adjustment = if ability.loyalty_cost().is_some() {
            self.loyalty_cost_adjustment(player, ActivationSource::Permanent(permanent), ability)
        } else {
            0
        };
        self.live_permanent(permanent)
            .can_pay_counters(ability, adjustment)
    }

    fn activation_x_bounds(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> std::ops::RangeInclusive<i32> {
        let least = i32::from(ability.x_min);
        let mut most = if ability.loyalty_cost() == Some(crate::state::card::LoyaltyCost::MinusX) {
            self.state.permanents[permanent]
                .as_ref()
                .expect("activation source")
                .counter_count(CounterKind::Loyalty)
                + self.loyalty_cost_adjustment(
                    player,
                    ActivationSource::Permanent(permanent),
                    ability,
                )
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
            return 1..=0;
        }
        least..=most
    }

    fn legal_activation_x_iter<'a>(
        &'a self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &'a ActivatedAbilityDefinition,
    ) -> impl Iterator<Item = i32> + 'a {
        let bounds = self.activation_x_bounds(player, permanent, ability_index, ability);
        let has_mana_x = ability.mana_cost.x > 0;
        let has_targets = ability.has_target_requirements();
        let source = ActivationSource::Permanent(permanent);
        bounds
            .take_while(move |&x| {
                !has_mana_x
                    || self.activation_payable(player, source, ability_index, ability, x as u8)
            })
            .filter(move |&x| {
                !has_targets
                    || self.activation_targets_available(player, source, ability_index, ability, x)
            })
    }

    /// Whether at least one value of X is payable and has legal targets for `ability`.
    pub(crate) fn has_legal_activation_x(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        self.legal_activation_x_iter(player, permanent, ability_index, ability)
            .next()
            .is_some()
    }

    /// Legal X values for the announced ability: payable with the
    /// remaining loyalty and mana resources, and with legal targets available
    /// for every required clause at that X (CR 602.2b, 601.2b-c).
    pub(crate) fn legal_activation_x_values(
        &self,
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
    ) -> Vec<i32> {
        self.legal_activation_x_iter(player, permanent, ability_index, ability)
            .collect()
    }

    pub(crate) fn choose_activation_x_action(
        &mut self,
        player: PlayerId,
        x: usize,
    ) -> Result<(), AgentError> {
        let Some(PendingChoice::ActivationX {
            player: chooser,
            permanent,
            ability_index,
            ability,
            ..
        }) = &self.pending_choice
        else {
            return Err(AgentError("no value of X is pending".into()));
        };
        let x = i32::try_from(x).map_err(|_| AgentError("illegal value of X".into()))?;
        let source = ActivationSource::Permanent(*permanent);
        let legal = *chooser == player
            && self
                .activation_x_bounds(player, *permanent, *ability_index, ability)
                .contains(&x)
            && (ability.mana_cost.x == 0
                || self.activation_payable(player, source, *ability_index, ability, x as u8))
            && (!ability.has_target_requirements()
                || self.activation_targets_available(player, source, *ability_index, ability, x));
        if !legal {
            return Err(AgentError("illegal value of X".into()));
        }
        let Some(PendingChoice::ActivationX {
            ability_index,
            ability,
            copiable_ability,
            ..
        }) = self.pending_choice.take()
        else {
            unreachable!("validated activation X")
        };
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
        self.check_activation_terms(player, ability)?;
        if !self.activation_costs_payable(player, object, ability) {
            return Err(AgentError("cannot pay activation costs".into()));
        }
        let copiable_ability = ability
            .effects
            .iter()
            .any(Effect::retains_copy_ability)
            .then(|| copiable_activation(ability));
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
        self.check_activation_terms(player, ability)
    }

    /// The turn and condition terms every activation shares, whatever
    /// its source, mana abilities included: the one authority for "activate
    /// only ..." restrictions (CR 602.5).
    pub(crate) fn check_activation_terms(
        &self,
        player: PlayerId,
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
        if let Some(condition) = &ability.restrictions.condition {
            if !self.check_static_condition(condition, player) {
                return Err(AgentError("activation condition does not hold".into()));
            }
        }
        Ok(())
    }

    /// Whether this turn's attackers are not yet declared: the beginning
    /// phase, the first main phase or the beginning of combat.
    fn before_attackers_declared(&self) -> bool {
        match self.state.turn.current_phase_kind() {
            PhaseKind::Beginning | PhaseKind::PrecombatMain => true,
            PhaseKind::Combat => self.state.turn.current_step_kind() == StepKind::BeginningOfCombat,
            _ => false,
        }
    }

    /// The ability at `ability_index` of `card` when the card is in the
    /// zone of `player`'s that the ability functions from.
    pub(crate) fn card_ability_in_zone(
        &self,
        player: PlayerId,
        card: CardId,
        ability_index: usize,
    ) -> Option<&ActivatedAbilityDefinition> {
        let definition = &self.state[self.state.object_of(card)];
        let ability = definition.activated_abilities.get(ability_index)?;
        if ability.zone == ActivationZone::Battlefield
            || !self
                .state
                .zones
                .contains(self.state.object_of(card), ability.zone.zone(), player)
            || (!ability.is_mana_ability()
                && self.nonmana_activation_prohibited(player, self.state.object_of(card)))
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
                definition.types.is_creature(),
            ),
        };
        self.price_activation(
            player,
            &mut cost,
            ability.cost_reduction_per.as_ref(),
            self.state.object_of(card),
        );
        cost
    }

    fn begin_activation_targets(
        &mut self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: Box<ActivatedAbilityDefinition>,
        copiable_ability: Option<Arc<CopyException>>,
        x: i32,
    ) -> Result<(), AgentError> {
        let targeting = ActivatedTargeting {
            player,
            source,
            ability_index,
            ability,
            copiable_ability,
            x,
            chosen: Vec::new(),
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            requirement: 0,
        };
        if let Some(first) = targeting.target_requirement() {
            if !self.activation_targets_available(
                player,
                source,
                ability_index,
                &targeting.ability,
                x,
            ) {
                return Err(AgentError("no legal ability targets".into()));
            }
            let source_object = self.activation_ability_source(source).map(|s| s.object());
            let first_max = self.effective_clause_max(&first, player, source_object, x, false);
            if first.min_for(x, false) == 0
                && (first_max == 0 || self.activated_ability_targets(&targeting).is_empty())
            {
                return self.next_activation_clause(targeting);
            }
            self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
            Ok(())
        } else {
            self.pay_activation(targeting)
        }
    }

    /// Whether every clause can supply its required number of legal targets.
    pub(crate) fn activation_targets_available(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &ActivatedAbilityDefinition,
        x: i32,
    ) -> bool {
        let source_object = self.activation_ability_source(source).map(|s| s.object());
        let requirements = ability.target_requirements();
        requirements.iter().enumerate().all(|(index, clause)| {
            let min = clause.min_for(x, false);
            min == 0
                || (self.effective_clause_max(clause, player, source_object, x, false) >= min
                    && self.with_activation_targets(
                        &ActivatedTargeting {
                            player,
                            source,
                            ability_index,
                            ability,
                            copiable_ability: None,
                            requirement: index,
                            x,
                            chosen: Vec::new(),
                            target_req_indices: Vec::new(),
                            target_divisions: Vec::new(),
                        },
                        &requirements,
                        |targets| targets.nth(min - 1).is_some(),
                    ))
        })
    }

    /// The exact object an activation of `source` comes from, as its stacked
    /// ability will record it; `None` once a permanent source has left.
    fn activation_ability_source(&self, source: ActivationSource) -> Option<AbilitySource> {
        self.activation_object(source)
            .map(|object| AbilitySource::new(object, Some(object)))
    }

    pub(crate) fn activation_object(&self, source: ActivationSource) -> Option<ObjectId> {
        match source {
            ActivationSource::Permanent(permanent) => self.permanent_object(permanent),
            ActivationSource::Card(card) => Some(self.state.object_of(card)),
        }
    }

    /// Targets clause `requirement` of `player`'s activation can choose
    /// next, given those already `chosen` (all clauses). Legality is from
    /// `player`'s side whoever chooses. Under "that share a creature type",
    /// a target is offered only with the chosen ones and, while the minimum
    /// is unmet, a remaining partner.
    pub(crate) fn activated_ability_targets(
        &self,
        targeting: &ActivatedTargeting<impl Borrow<ActivatedAbilityDefinition>>,
    ) -> Vec<Target> {
        let requirements = targeting.ability.borrow().target_requirements();
        self.with_activation_targets(targeting, &requirements, |targets| targets.collect())
    }

    fn with_activation_targets<R>(
        &self,
        targeting: &ActivatedTargeting<impl Borrow<ActivatedAbilityDefinition>>,
        requirements: &[TargetRequirement],
        read: impl FnOnce(&mut dyn Iterator<Item = Target>) -> R,
    ) -> R {
        let ActivatedTargeting {
            player,
            source,
            requirement,
            x,
            ..
        } = *targeting;
        let Some(clause) = requirements.get(requirement) else {
            return read(&mut std::iter::empty());
        };
        let Some(ability_source) = self.activation_ability_source(source) else {
            return read(&mut std::iter::empty());
        };
        let pairs = targeting
            .clause_indices()
            .zip(targeting.chosen.iter().copied());
        let chosen = targeting.clause_targets(requirement);
        let ability = targeting.ability.borrow();
        let mana = ability.mana_cost.with_x(u8::try_from(x).unwrap_or(u8::MAX));
        let mut payable = BTreeMap::new();
        // A waived equip cost is {0} whatever the target.
        let priced = self.activation_priced_by_targets(player, ability)
            && !self.equip_cost_waivable(player, ability);
        let legal = |clause| self.legal_clause_targets(clause, player, ability_source);
        let candidates = legal(clause).filter(|target| {
            self.can_add_clause_target(clause, x, chosen.clone(), *target)
                && self.relations_admit(requirements, requirement, *target, pairs.clone(), legal)
                && (!priced || {
                    let amount = self.activation_target_reduction(
                        player,
                        ability,
                        Asker::Source(ability_source.object()),
                        targeting.chosen.iter().copied().chain([*target]),
                    );
                    let amount = amount.min(mana.generic());
                    *payable.entry(amount).or_insert_with(|| {
                        let operation =
                            Operation::activation(source, targeting.ability_index, ability, x);
                        let cost = mana.reduced_generic(amount);
                        self.can_pay_announced_activation(player, &cost, &operation)
                    })
                })
        });
        self.with_partners(clause, x, chosen.clone(), candidates, read)
    }

    /// While a shared-trait clause still needs another target, a candidate
    /// is legal only if some other candidate satisfies the relation with it.
    fn with_partners<R>(
        &self,
        clause: &TargetRequirement,
        x: i32,
        chosen: impl Iterator<Item = Target> + Clone,
        mut candidates: impl Iterator<Item = Target>,
        read: impl FnOnce(&mut dyn Iterator<Item = Target>) -> R,
    ) -> R {
        if !clause.needs_partner() || chosen.clone().count() + 1 >= clause.min {
            return read(&mut candidates);
        }
        let candidates: Vec<_> = candidates.collect();
        read(&mut candidates.iter().copied().filter(|target| {
            candidates.iter().any(|partner| {
                self.can_add_clause_target(clause, x, chosen.clone().chain([*target]), *partner)
            })
        }))
    }

    /// The pending activation targeting.
    fn pending_activated_target(&self) -> Result<&ActivatedTargeting, AgentError> {
        match &self.pending_choice {
            Some(PendingChoice::ActivatedTarget(targeting)) => Ok(targeting),
            _ => Err(AgentError("no activated target pending".into())),
        }
    }

    fn take_activated_target(&mut self) -> ActivatedTargeting {
        let Some(PendingChoice::ActivatedTarget(targeting)) = self.pending_choice.take() else {
            unreachable!("validated activated target")
        };
        targeting
    }

    /// Finish choosing the current clause's targets once its minimum is met.
    pub(crate) fn decline_activated_target(&mut self, actor: PlayerId) -> Result<(), AgentError> {
        let targeting = self.pending_activated_target()?;
        let clause = targeting
            .target_requirement()
            .ok_or_else(|| AgentError("missing activation target clause".into()))?;
        let count = targeting.clause_slots(targeting.requirement).count();
        if targeting.chooser(&clause) != actor || count < clause.min_for(targeting.x, false) {
            return Err(AgentError("target required".into()));
        }
        let targeting = self.take_activated_target();
        self.finish_activation_clause(targeting)
    }

    pub(crate) fn choose_activated_target(
        &mut self,
        actor: PlayerId,
        target: Target,
    ) -> Result<(), AgentError> {
        let targeting = self.pending_activated_target()?;
        let clause = targeting
            .target_requirement()
            .ok_or_else(|| AgentError("missing activation target clause".into()))?;
        if actor != targeting.chooser(&clause)
            || !self.activated_ability_targets(targeting).contains(&target)
        {
            return Err(AgentError("illegal activated target".into()));
        }
        let mut targeting = self.take_activated_target();
        targeting.choose(target, targeting.requirement);
        let count = targeting.clause_slots(targeting.requirement).count();
        let source_object = self
            .activation_ability_source(targeting.source)
            .map(|s| s.object());
        let effective_max =
            self.effective_clause_max(&clause, targeting.player, source_object, targeting.x, false);
        if count >= effective_max || self.activated_ability_targets(&targeting).is_empty() {
            return self.finish_activation_clause(targeting);
        }
        self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
        Ok(())
    }

    /// Finish selecting targets for the current activation clause, entering
    /// sequential division if the clause divides an amount across its targets.
    fn finish_activation_clause(
        &mut self,
        targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let clause = targeting.target_requirement();
        if let Some(value) = clause.and_then(|c| c.division) {
            let source_object = self
                .activation_ability_source(targeting.source)
                .map(|s| s.object());
            let total = self
                .announcement_division_total(&value, targeting.player, source_object, targeting.x)
                .max(0);
            let slots: Vec<usize> = targeting.clause_slots(targeting.requirement).collect();
            return self.begin_division(slots, total, DivisionParent::Activation(targeting));
        }
        self.next_activation_clause(targeting)
    }

    /// Skip later optional clauses with no candidate, then pay the announced costs.
    fn next_activation_clause(
        &mut self,
        mut targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let source_object = self
            .activation_ability_source(targeting.source)
            .map(|s| s.object());
        targeting.requirement += 1;
        while let Some(clause) = targeting.target_requirement() {
            let max = self.effective_clause_max(
                &clause,
                targeting.player,
                source_object,
                targeting.x,
                false,
            );
            if clause.min_for(targeting.x, false) > 0
                || (max > 0 && !self.activated_ability_targets(&targeting).is_empty())
            {
                self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
                return Ok(());
            }
            targeting.requirement += 1;
        }
        self.pay_activation(targeting)
    }

    fn pay_activation(&mut self, targeting: ActivatedTargeting) -> Result<(), AgentError> {
        self.begin_payment(
            targeting.player,
            Operation::Activation {
                source: targeting.source,
                ability_index: targeting.ability_index,
                ability: targeting.ability,
                copiable_ability: targeting.copiable_ability,
                targets: targeting.chosen,
                target_req_indices: targeting.target_req_indices,
                target_divisions: targeting.target_divisions,
                x: targeting.x,
            },
        )
    }

    /// Put the announced ability into stack form before the source pays its
    /// own costs. Frame completion puts it on the stack.
    pub(super) fn prepare_activated_ability(
        &mut self,
        player: PlayerId,
        permanent_id: PermanentId,
        ability_index: usize,
        ability: ActivatedAbilityDefinition,
        x: i32,
        tap: bool,
    ) -> Result<ActivatedAbilityOnStack, AgentError> {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return Err(AgentError("source permanent does not exist".to_string()));
        };
        let source_object = self
            .permanent_object(permanent_id)
            .ok_or_else(|| AgentError("missing activation source identity".into()))?;
        let source_transforms = permanent.transforms;
        let source_definition_id = self.state[source_object].definition_id;
        let inherited_from = self.inherited_definition_id(permanent_id);
        let program = !self.activation_catalog_program(
            source_object,
            source_definition_id,
            inherited_from,
            ability_index,
            ability.granted_by,
            &ability.effects,
        );
        if tap {
            if !self.permanent_can_tap(permanent_id) {
                return Err(AgentError("source cannot pay tap cost".into()));
            }
            self.tap_permanent(permanent_id, false);
        }
        self.state
            .record_activation(permanent_id, ability_index, &ability);

        debug_assert!(
            ability.granted_by.is_none() || ability.acquired.is_some(),
            "attached ability grant must carry an Acquired grant key"
        );
        let id = self.state.id_gen_mut().next_id();
        Ok(ActivatedAbilityOnStack {
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            copiable_ability: None,
            effects: ability.effects,
            program,
            source_transforms,
            inherited_from,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            targets: Vec::new(),
            attached: self.state.permanents[permanent_id]
                .as_ref()
                .and_then(|p| p.attached_object()),
            x,
            loyalty_change: None,
            granted_by: ability.granted_by,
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
        ability: ActivatedAbilityDefinition,
        receipt: &PaymentReceipt,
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
        let id = self.state.id_gen_mut().next_id();
        Ok(ActivatedAbilityOnStack {
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            copiable_ability: None,
            effects: ability.effects,
            program: false,
            source_transforms: 0,
            inherited_from: None,
            id,
            controller: player,
            source_definition_id,
            source_object,
            ability_index,
            targets: Vec::new(),
            attached: None,
            x: 0,
            loyalty_change: None,
            granted_by: None,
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
            super::resolution::TargetingSource::printed(player, face),
        )
        .filter(move |target| *target != Target::StackSpell(object))
    }
}
