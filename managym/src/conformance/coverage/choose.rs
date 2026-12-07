use super::{
    BurnTiming, CastProp, CastWindow, Exercise, Need, WalkerUse, BASIC_LANDS, FOOD_TOKEN,
    FRIENDLY_TARGET_SPELL, OPPONENT_INTERACTION, SACRIFICE_CREATURE, SACRIFICE_OUTLET,
    SUPPORT_SPELLS, SUPPORT_TOKENS,
};
use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind},
    cards::content_pack::{default_content_pack, ContentPack},
    flow::{
        ability_coverage::{AbilityCoverageSink, AbilityKind, CoverageKey},
        decision::Decision,
        game::{ActivationSource, Game, PendingChoice},
        payment::{CostComponent, Operation},
        statics::Asker,
        turn::StepKind,
    },
    state::{
        ability::{DayNight, Effect, HistoryTurn, PaymentCost},
        card::{ActivationZone, CardDefId, EntryChoiceKind, Keyword, LoyaltyCost, SpellProfile},
        effect::Modification,
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::Color,
        payment::Toward,
        zone::ZoneType,
    },
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub(super) fn choose(
    game: &Game,
    space: &ActionSpace,
    rng: &mut ChaCha8Rng,
    card: CardDefId,
    wanted: &Exercise<'_>,
    followup: Option<ZoneType>,
) -> Option<usize> {
    let chooser = Chooser::new(ChoiceContext::new(game, space, card, wanted, followup)?);
    // Reservoir sampling keeps tie-breaking seeded without allocating per decision.
    let (mut best, mut selected, mut tied) = (i32::MIN, 0, 0);
    for (index, action) in space.actions.iter().enumerate() {
        let rank = chooser.score(action);
        if rank > best {
            (best, selected, tied) = (rank, index, 1);
        } else if rank == best {
            tied += 1;
            if rng.gen_range(0..tied) == 0 {
                selected = index;
            }
        }
    }
    Some(selected)
}

struct ChoiceContext<'a> {
    game: &'a Game,
    space: &'a ActionSpace,
    pack: &'a ContentPack,
    coverage: &'a AbilityCoverageSink,
    card: CardDefId,
    wanted: &'a Exercise<'a>,
    followup: Option<ZoneType>,
    player: bool,
    priority: bool,
    choose_target: bool,
    combat: bool,
    defending: bool,
    attack_with_host: bool,
    on_board: Option<(PermanentId, ObjectId)>,
    graveyard_source: Option<ObjectId>,
    host: Option<PermanentId>,
    crew_partner: Option<(PermanentId, ObjectId)>,
    crew_attack: bool,
    paying_crew: Option<PermanentId>,
    large_board: bool,
    entry_source: Option<ObjectId>,
}

impl<'a> ChoiceContext<'a> {
    fn new(
        game: &'a Game,
        space: &'a ActionSpace,
        card: CardDefId,
        wanted: &'a Exercise<'a>,
        followup: Option<ZoneType>,
    ) -> Option<Self> {
        let mut ctx = Self {
            game,
            space,
            pack: default_content_pack(),
            coverage: game.ability_coverage.as_deref().expect("coverage game"),
            card,
            wanted,
            followup,
            player: space.player == Some(PlayerId(0)),
            priority: space.kind == ActionSpaceKind::Priority,
            choose_target: space.kind == ActionSpaceKind::ChooseTarget,
            combat: false,
            defending: false,
            attack_with_host: false,
            on_board: None,
            graveyard_source: None,
            host: None,
            crew_partner: None,
            crew_attack: false,
            paying_crew: None,
            large_board: false,
            entry_source: None,
        };
        if followup.is_some() && ctx.active().next().is_none() {
            return None;
        }

        let combat_decision = matches!(
            space.kind,
            ActionSpaceKind::DeclareAttacker | ActionSpaceKind::DeclareBlocker
        );
        ctx.attack_with_host = followup.is_some() && ctx.has_need(Need::AttackWithHost);
        ctx.combat = combat_decision && (ctx.attack_with_host || ctx.has_need(Need::Combat));
        ctx.defending = followup.is_some() && combat_decision && ctx.has_need(Need::Defend);
        if ctx.player && followup.is_some() {
            ctx.paying_crew = game.paying().and_then(|(_, payment, component)| {
                match (&payment.operation, component) {
                    (
                        Operation::Activation {
                            source: ActivationSource::Permanent(vehicle),
                            ..
                        },
                        CostComponent::TapPower {
                            toward: Toward::Crew,
                            ..
                        },
                    ) => Some(*vehicle),
                    _ => None,
                }
            });
        }
        if (ctx.priority && (ctx.player || followup.is_some()))
            || ctx.combat
            || ctx.defending
            || (ctx.choose_target && followup.is_some())
            || ctx.paying_crew.is_some()
            || (ctx.player
                && followup.is_some()
                && space.kind == ActionSpaceKind::LookAndSelect
                && game.paying().is_some_and(|(_, payment, component)| {
                    matches!(
                        (&payment.operation, component),
                        (
                            Operation::Activation {
                                source: ActivationSource::Permanent(_),
                                ..
                            },
                            CostComponent::Sacrifice(..)
                        )
                    )
                })
                && ctx.has_need(Need::SacrificeHost))
        {
            let own_board = game.battlefield_permanents(PlayerId(0));
            ctx.on_board = own_board.iter().find_map(|&permanent| {
                game.permanent_object(permanent)
                    .filter(|&object| ctx.is_card(object))
                    .map(|object| (permanent, object))
            });
            ctx.host = ctx.on_board.and_then(|(permanent, _)| {
                game.state.permanents[permanent]
                    .as_ref()?
                    .attached_to?
                    .object()
                    .and_then(|object| game.state.permanent_of(object))
            });
            if followup.is_some() && ctx.on_board.is_some() {
                let crew_need = ctx.active_needs().find_map(|need| match *need {
                    Need::CrewWithSource { attack } => Some((need, attack)),
                    _ => None,
                });
                if let Some((need, attack)) = crew_need {
                    ctx.crew_attack = attack;
                    ctx.crew_partner = own_board.iter().find_map(|&permanent| {
                        game.permanent_object(permanent)
                            .filter(|&object| {
                                ctx.matches_prop(need, PlayerId(0), ZoneType::Battlefield, object)
                            })
                            .map(|object| (permanent, object))
                    });
                }
            }
            ctx.large_board = ctx.priority
                && ctx.player
                && own_board
                    .iter()
                    .filter(|&&permanent| {
                        game.permanent_object(permanent)
                            .is_some_and(|object| game.state[object].types.is_land())
                    })
                    .count()
                    >= 10;
        }
        if followup == Some(ZoneType::Graveyard) {
            ctx.graveyard_source = game
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, PlayerId(0))
                .iter()
                .copied()
                .find(|&object| ctx.is_card(object));
        }
        ctx.entry_source = if ctx.priority
            && ctx.player
            && ctx.followup.is_some()
            && ctx
                .active_needs()
                .any(|need| matches!(need, Need::PermanentEntry { .. }))
        {
            if ctx.followup == Some(ZoneType::Graveyard) {
                ctx.graveyard_source
            } else {
                ctx.on_board.map(|(_, object)| object)
            }
        } else {
            None
        };
        Some(ctx)
    }

    fn unresolved(&self, key: &CoverageKey) -> bool {
        self.coverage
            .counts
            .get(key)
            .is_none_or(|count| count.resolved == 0)
    }

    fn active(&self) -> impl Iterator<Item = CoverageKey> + '_ {
        self.wanted
            .keys()
            .copied()
            .filter(|key| self.unresolved(key))
    }

    fn keyed_needs(&self) -> impl Iterator<Item = (&'a CoverageKey, &'a Need)> + '_ {
        self.wanted
            .iter()
            .filter(|(key, _)| self.unresolved(key))
            .flat_map(|(key, needs)| needs.iter().map(move |need| (key, need)))
    }

    fn active_needs(&self) -> impl Iterator<Item = &'a Need> + '_ {
        self.keyed_needs().map(|(_, need)| need)
    }

    fn has_need(&self, need: Need) -> bool {
        self.active_needs().any(|active| *active == need)
    }

    fn matches_prop(&self, need: &Need, who: PlayerId, zone: ZoneType, object: ObjectId) -> bool {
        need.props().any(|prop| {
            prop.zone == zone
                && prop.who.includes(PlayerId(0), who)
                && self.game.state[object].name == prop.name
        })
    }

    fn wants(&self, key: CoverageKey) -> bool {
        self.wanted.contains_key(&key) && self.unresolved(&key)
    }

    fn reaches_with(&self, key: CoverageKey) -> bool {
        self.followup.is_some() && self.has_need(Need::ReachWith(key))
    }

    fn granted_mana(&self, key: CoverageKey) -> bool {
        key.1 == AbilityKind::Static
            && self.wants(key)
            && self.wanted[&key].contains(&Need::FloatMana)
    }

    fn is_card(&self, object: ObjectId) -> bool {
        let row = &self.game.state[object];
        row.owner == PlayerId(0)
            && (self.pack.card_of_face(row.definition_id) == self.card
                || row.retained_base().0 == self.card)
    }

    fn source_for(&self, key: &CoverageKey) -> Option<(PermanentId, ObjectId)> {
        self.on_board
            .filter(|&(_, object)| self.game.state[object].definition_id == key.0)
    }

    fn in_graveyard(&self, key: &CoverageKey) -> bool {
        self.graveyard_source
            .is_some_and(|object| self.game.state[object].definition_id == key.0)
    }

    fn combat_source(&self) -> Option<PermanentId> {
        self.host.or(self.on_board.map(|(permanent, _)| permanent))
    }
    fn enters_for_source(&self, object: ObjectId, via_spell: bool) -> bool {
        self.entry_source.is_some_and(|source| {
            self.active_needs().any(|need| {
                matches!(need, Need::PermanentEntry { predicate, .. }
                    if (!via_spell || self.matches_prop(need, PlayerId(0), ZoneType::Hand, object))
                        && self.game.object_matches_predicate(object, predicate, Asker::Source(source)))
            })
        })
    }

    fn wants_exiler(&self, object: ObjectId) -> bool {
        self.keyed_needs().any(|(key, need)| {
            *need == Need::ExileGraveyard
                && self.source_for(key).is_some()
                && self.matches_prop(need, PlayerId(0), ZoneType::Battlefield, object)
        })
    }
}

struct Wait<'a> {
    pass: bool,
    night_entry: bool,
    cast_for_upkeep: Option<&'a Need>,
}

impl<'a> Wait<'a> {
    fn from_ctx(ctx: &ChoiceContext<'a>) -> Self {
        let game = ctx.game;
        // Let the wanted program finish before another activation buries it or removes its target.
        let waiting_for_stack = ctx.priority
            && (ctx.player || ctx.followup.is_some())
            && game.state.stack_objects.iter().any(|stack| {
                ctx.coverage
                    .stacked_key(stack)
                    .is_some_and(|key| ctx.wants(key) || ctx.reaches_with(key))
            });
        let waiting_for_night = ctx.priority
            && ctx.player
            && game.state.turn.day_night == Some(DayNight::Day)
            && ctx.on_board.is_some_and(|(_, object)| {
                ctx.pack
                    .back_face_row(ctx.card)
                    .is_some_and(|(back, face)| {
                        game.state[object].definition_id != back
                            && face.keywords.iter().any(|key| key == Keyword::Nightbound)
                            && ctx.active().any(|key| key.0 == back)
                    })
            });
        let night_entry = ctx.followup == Some(ZoneType::Hand) && ctx.has_need(Need::EnterAtNight);
        let wait_to_enter_at_night = night_entry
            && (!ctx.player
                || game.state.turn.active_player != PlayerId(0)
                || game.state.turn.day_night != Some(DayNight::Night));
        let upkeep_transform = if ctx.priority && ctx.followup.is_some() {
            ctx.on_board.and_then(|(_, source)| {
                ctx.active_needs().find(|need| {
                    matches!(need, Need::UpkeepTransform { face, .. }
                        if game.state[source].definition_id == *face)
                })
            })
        } else {
            None
        };
        let cast_for_upkeep = upkeep_transform.filter(|need| {
            ctx.player
                && game.state.stack_objects.is_empty()
                && game
                    .state
                    .turn
                    .casts_for(PlayerId(0), HistoryTurn::ThisTurn)
                    .len()
                    < need.props().count()
        });
        Self {
            pass: waiting_for_stack
                || waiting_for_night
                || wait_to_enter_at_night
                || upkeep_transform.is_some(),
            night_entry,
            cast_for_upkeep,
        }
    }

    fn reserve_upkeep_spell(ctx: &ChoiceContext<'_>, object: ObjectId) -> bool {
        ctx.followup.is_some()
            && ctx.active_needs().any(|need| {
                matches!(need, Need::UpkeepTransform { .. })
                    && ctx.matches_prop(need, PlayerId(0), ZoneType::Hand, object)
            })
    }
}

struct Offers {
    wants_main_face: bool,
    wants_back: bool,
    wants_inset: bool,
    wants_bonus_mana: bool,
    wants_mana: bool,
    wants_opposing_mana: bool,
    advance_turn: bool,
}

impl Offers {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        Self {
            wants_main_face: ctx
                .active()
                .any(|CoverageKey(face, kind, index)| match kind {
                    AbilityKind::Adventure | AbilityKind::Omen => false,
                    AbilityKind::Activated => {
                        ctx.pack.definition(face).unwrap().activated_abilities[index].zone
                            == ActivationZone::Battlefield
                    }
                    _ => true,
                }),
            wants_back: ctx.followup.is_some()
                && ctx
                    .pack
                    .back_face_row(ctx.card)
                    .is_some_and(|(back, _)| ctx.active().any(|key| key.0 == back)),
            wants_inset: ctx.followup.is_some() && ctx.has_need(Need::CastInset),
            wants_bonus_mana: ctx.active().any(|key| key.1 == AbilityKind::TriggeredMana),
            // A tapped or summoning-sick source may need another untap.
            wants_mana: ctx.followup.is_some() && ctx.has_need(Need::FloatMana),
            wants_opposing_mana: !ctx.player
                && ctx.followup.is_some()
                && ctx.active().any(|key| ctx.granted_mana(key)),
            advance_turn: ctx.followup == Some(ZoneType::Battlefield)
                && ctx.active_needs().any(|need| match need {
                    Need::BeforeChapter(_) => ctx.on_board.is_some_and(|(_, object)| {
                        ctx.game.state[object].definition_id == ctx.card
                    }),
                    Need::AdvanceTurn
                    | Need::Planeswalker {
                        use_walker: WalkerUse::Activate(_),
                        ..
                    } => true,
                    _ => false,
                }),
        }
    }
}

struct Host<'a> {
    outlet: Option<&'a Need>,
    exercise_host: bool,
    targeting_host: bool,
    can_sacrifice_host: bool,
    host_to_pay: Option<PermanentId>,
}

impl<'a> Host<'a> {
    fn from_ctx(ctx: &ChoiceContext<'a>) -> Self {
        let game = ctx.game;
        let outlet = ctx.followup.and_then(|_| {
            ctx.active_needs()
                .find(|need| **need == Need::SacrificeHost)
        });
        let exercise_host = ctx.attack_with_host || outlet.is_some();
        let mut host = Self {
            outlet,
            exercise_host,
            targeting_host: ctx.player
                && ctx.choose_target
                && exercise_host
                && matches!(&game.pending_choice, Some(PendingChoice::ChooseTargets { targeting, .. })
                    if ctx.is_card(targeting.object)
                        && targeting.cast.spell(&game.state[targeting.object]).has_subtype("Aura")),
            can_sacrifice_host: outlet.is_some()
                && ctx.host.is_some_and(|host| {
                    game.state.permanents[host]
                        .as_ref()
                        .is_some_and(|row| row.controller == PlayerId(0))
                }),
            host_to_pay: None,
        };
        host.host_to_pay = ctx.host.filter(|_| {
            outlet.is_some()
                && ctx.player
                && game.paying().is_some_and(|(_, payment, component)| {
                    matches!((&payment.operation, component), (Operation::Activation {
                        source: ActivationSource::Permanent(outlet), ..
                    }, CostComponent::Sacrifice(..)) if host.sacrifice_outlet(ctx, *outlet))
                })
        });
        host
    }

    fn sacrifice_outlet(&self, ctx: &ChoiceContext<'_>, permanent: PermanentId) -> bool {
        self.outlet.is_some_and(|need| {
            ctx.game.permanent_object(permanent).is_some_and(|object| {
                ctx.matches_prop(need, PlayerId(0), ZoneType::Battlefield, object)
            })
        })
    }
}

struct Life {
    waiting_for_burn: bool,
    aiming_burn: bool,
    wants_food: bool,
}

impl Life {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        let game = ctx.game;
        let life_lost = game.state.turn.history[1].life_lost;
        Self {
            waiting_for_burn: ctx.followup == Some(ZoneType::Hand)
                && ctx.priority
                && ctx.player
                && ctx.active_needs().any(|need| {
                    matches!(need, Need::BurnOpponent(BurnTiming::BeforeEntry(min)) if life_lost < *min)
                }),
            aiming_burn: ctx.choose_target
                && matches!(&game.pending_choice, Some(PendingChoice::ChooseTargets { targeting, .. })
                    if Self::burn_opponent(ctx, targeting.object)),
            wants_food: ctx.followup.is_some()
                && ctx.player
                && ctx.priority
                && ctx.active_needs().any(|need| {
                    matches!(*need, Need::GainLife { face, timing }
                        if ctx.on_board.is_some_and(|(_, object)| game.state[object].definition_id == face)
                            && timing.ready(game))
                }),
        }
    }

    fn burn_opponent(ctx: &ChoiceContext<'_>, object: ObjectId) -> bool {
        let game = ctx.game;
        let life_lost = game.state.turn.history[1].life_lost;
        ctx.followup.is_some()
            && ctx.player
            && (ctx.priority || ctx.choose_target)
            && ctx.keyed_needs().any(|(key, need)| {
                let Need::BurnOpponent(timing) = *need else {
                    return false;
                };
                if !ctx.matches_prop(need, PlayerId(0), ZoneType::Hand, object) {
                    return false;
                }
                let source_ready = ctx.source_for(key).is_some();
                match timing {
                    BurnTiming::WithSource => source_ready,
                    BurnTiming::BeforeEntry(min) => ctx.on_board.is_none() && life_lost < min,
                    BurnTiming::BeforeEndStep(min) => {
                        source_ready
                            && life_lost < min
                            && game.state.turn.active_player == PlayerId(0)
                            && game.state.turn.current_step_kind() < StepKind::End
                    }
                    BurnTiming::NoncombatDamage => {
                        (source_ready || ctx.in_graveyard(key))
                            && game.state.turn.history[1].noncombat_damage_taken == 0
                    }
                }
            })
    }
}

struct Combat {
    raid: bool,
    training: bool,
    animate_vehicle: bool,
    saddle_source: bool,
    crewed_by_source: bool,
    attacking_source: Option<PermanentId>,
}

impl Combat {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        let game = ctx.game;
        let raid = ctx.followup.is_some()
            && (ctx.priority
                || matches!(
                    ctx.space.kind,
                    ActionSpaceKind::DeclareAttacker | ActionSpaceKind::DeclareBlocker
                ))
            && !game.state.turn.history[0].attacked
            && ctx.has_need(Need::Raid);
        let animate_vehicle = ctx.followup.is_some()
            && ctx.has_need(Need::AnimateVehicle)
            && ctx
                .on_board
                .is_some_and(|(source, _)| !game.characteristics(source).is_creature());
        let saddle_source = ctx.followup.is_some()
            && ctx.has_need(Need::SaddleSource)
            && ctx.on_board.is_some_and(|(source, _)| {
                !game
                    .effects_on(source)
                    .any(|effect| effect.modification == Modification::Saddled)
            });
        let crewed_by_source = match (ctx.on_board, ctx.crew_partner) {
            (Some((_, source)), Some((_, vehicle))) => game.state.turn.crewed_by(source, vehicle),
            _ => false,
        };
        let attacking_source = if ctx.crew_attack {
            ctx.crew_partner
                .filter(|_| crewed_by_source)
                .map(|(vehicle, _)| vehicle)
        } else {
            ctx.combat_source().filter(|_| !saddle_source)
        };
        Self {
            raid,
            training: ctx.combat && ctx.has_need(Need::Train),
            animate_vehicle,
            saddle_source,
            crewed_by_source,
            attacking_source,
        }
    }

    fn own_tap_cost(&self, ctx: &ChoiceContext<'_>, permanent: PermanentId) -> Option<Toward> {
        if ctx.on_board.is_some_and(|(source, _)| source == permanent) {
            if self.animate_vehicle {
                Some(Toward::Crew)
            } else if self.saddle_source {
                Some(Toward::Saddle)
            } else {
                None
            }
        } else if ctx
            .crew_partner
            .is_some_and(|(vehicle, _)| vehicle == permanent)
            && !self.crewed_by_source
            && ctx.on_board.is_some_and(|(source, _)| {
                ctx.game.state.permanents[source]
                    .as_ref()
                    .is_some_and(|row| !row.tapped)
                    && ctx.game.characteristics(source).is_creature()
            })
        {
            Some(Toward::Crew)
        } else {
            None
        }
    }
}

struct CastProps {
    wants_discard: bool,
    needs_life_before_entry: bool,
    wants_friendly_target: bool,
    damage_planeswalker: bool,
}

impl CastProps {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        Self {
            wants_discard: ctx.followup == Some(ZoneType::Hand)
                && ctx.player
                && ctx.has_need(Need::Cast(CastProp::DiscardSource)),
            needs_life_before_entry: ctx.followup == Some(ZoneType::Hand)
                && ctx.priority
                && ctx.player
                && ctx.game.state.turn.history[0].life_gained == 0
                && ctx.has_need(Need::Cast(CastProp::LifeBeforeEntry)),
            wants_friendly_target: ctx.followup.is_some()
                && ctx.player
                && ctx.has_need(Need::Cast(CastProp::TargetSource)),
            damage_planeswalker: ctx.followup.is_some()
                && ctx.player
                && ctx.has_need(Need::Cast(CastProp::DamagePlaneswalker)),
        }
    }

    fn preferred_spell(&self, ctx: &ChoiceContext<'_>, object: ObjectId) -> bool {
        [
            (CastProp::DiscardSource, self.wants_discard),
            (CastProp::LifeBeforeEntry, self.needs_life_before_entry),
            (CastProp::DamagePlaneswalker, self.damage_planeswalker),
            (
                CastProp::TargetSource,
                self.wants_friendly_target && ctx.on_board.is_some(),
            ),
        ]
        .iter()
        .any(|(prop, wanted)| {
            *wanted && ctx.matches_prop(&Need::Cast(*prop), PlayerId(0), ZoneType::Hand, object)
        })
    }
}

struct Walker {
    loyalty_to_remove: Option<i32>,
    spending_loyalty: bool,
}

impl Walker {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        Self {
            loyalty_to_remove: if ctx.priority && ctx.followup.is_some() {
                ctx.space.player.and_then(|actor| {
                    ctx.active_needs()
                        .filter_map(|need| match *need {
                            Need::Planeswalker {
                                who,
                                use_walker: WalkerUse::Activate(min),
                            } if who.includes(PlayerId(0), actor) => Some(min),
                            _ => None,
                        })
                        .max()
                })
            } else {
                None
            },
            spending_loyalty: ctx.player
                && ctx.followup == Some(ZoneType::Battlefield)
                && matches!(&ctx.game.pending_choice, Some(PendingChoice::ActivationX { ability, permanent, .. })
                    if ability.loyalty_cost() == Some(LoyaltyCost::MinusX)
                        && ctx.game.permanent_object(*permanent).is_some_and(|object| ctx.is_card(object))),
        }
    }

    fn target_for_damage(ctx: &ChoiceContext<'_>, controller: PlayerId, object: ObjectId) -> bool {
        ctx.active_needs().any(|need| {
            matches!(
                need,
                Need::Planeswalker {
                    use_walker: WalkerUse::Die,
                    ..
                }
            ) && ctx.matches_prop(need, controller, ZoneType::Battlefield, object)
        })
    }
}

struct Deaths {
    wants_fodder: bool,
    wants_creature_deaths: bool,
    paying_sacrifice: bool,
    sacrifice_source: bool,
    exploiting: bool,
}

impl Deaths {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        let game = ctx.game;
        let paying_sacrifice = matches!(&game.pending_choice, Some(PendingChoice::Pay { payment, .. })
            if matches!(payment.owed.first(), Some(CostComponent::Sacrifice(..))));
        Self {
            wants_fodder: ctx.followup == Some(ZoneType::Battlefield)
                && ctx.priority
                && ctx.player
                && ctx
                    .keyed_needs()
                    .any(|(key, need)| *need == Need::Fodder && ctx.source_for(key).is_some()),
            wants_creature_deaths: ctx.player && {
                let deaths = game.state.turn.history[0].creatures_died;
                ctx.keyed_needs().any(|(key, need)| {
                    matches!(need, Need::CreatureDeaths(count) if deaths < *count)
                        && (ctx.followup == Some(ZoneType::Battlefield) || ctx.in_graveyard(key))
                })
            },
            paying_sacrifice,
            sacrifice_source: ctx.followup == Some(ZoneType::Battlefield)
                && ctx.player
                && paying_sacrifice
                && ctx.has_need(Need::SacrificeSource),
            exploiting: ctx.player
                && ctx.followup.is_some()
                && ctx.has_need(Need::Exploit)
                && game
                    .state
                    .suspended_decision
                    .as_ref()
                    .is_some_and(|suspended| {
                        matches!(&suspended.decision, Decision::ChooseObject { effect, .. }
                        if matches!(effect.as_ref(), Effect::Sacrifice { exploit: true, .. }))
                    }),
        }
    }
}

struct StagedCasts {
    aiming_cast: Option<ObjectId>,
    wants_chosen_color: bool,
    choose_entry_color: bool,
}

impl StagedCasts {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        // Giant Growth is staged for the player whose cast can trigger the ability.
        let wants_chosen_color = ctx.followup.is_some()
            && ctx
                .active_needs()
                .any(|need| matches!(need, Need::CastChosenColor(_)));
        Self {
            aiming_cast: if ctx.choose_target && ctx.player && ctx.followup.is_some() {
                match &ctx.game.pending_choice {
                    Some(PendingChoice::ChooseTargets { targeting, .. })
                        if targeting.player == PlayerId(0)
                            && targeting.cast.profile == SpellProfile::Front =>
                    {
                        Some(targeting.object)
                    }
                    _ => None,
                }
            } else {
                None
            },
            wants_chosen_color,
            choose_entry_color: ctx.player
                && wants_chosen_color
                && ctx
                    .game
                    .state
                    .suspended_decision
                    .as_ref()
                    .is_some_and(|suspended| {
                        matches!(&suspended.decision, Decision::ChooseEntryValue { question, .. }
                        if question.kind == EntryChoiceKind::Color
                            && question.object.is_some_and(|object| ctx.is_card(object)))
                    }),
        }
    }

    fn ready(
        ctx: &ChoiceContext<'_>,
        caster: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
    ) -> Option<bool> {
        ctx.followup?;
        let game = ctx.game;
        ctx.keyed_needs()
            .filter_map(|(key, need)| {
                if !ctx.matches_prop(need, caster, ZoneType::Hand, object) {
                    return None;
                }
                let source = || ctx.source_for(key);
                let ready = match *need {
                    Need::TargetedCast(_) | Need::CharacteristicCast(_)
                        if profile == SpellProfile::Front =>
                    {
                        source().is_some()
                    }
                    Need::LibraryEvent { event, .. } => {
                        (source().is_some() || ctx.in_graveyard(key)) && event.ready(game, caster)
                    }
                    Need::TimedCast(window) => {
                        source().is_some_and(|(permanent, _)| match window {
                            CastWindow::SourceAttacking => game.state.permanents[permanent]
                                .as_ref()
                                .is_some_and(|source| source.attacking),
                            CastWindow::OpponentsTurn => game.state.turn.active_player != caster,
                        })
                    }
                    Need::CastFromExile => {
                        source().is_some()
                            && matches!(
                                (profile, game.state.zones.zone_of(object)),
                                (SpellProfile::Adventure, Some(ZoneType::Hand))
                                    | (SpellProfile::Front, Some(ZoneType::Exile))
                            )
                    }
                    _ => return None,
                };
                Some(ready)
            })
            .max()
    }

    fn aims_at(&self, ctx: &ChoiceContext<'_>, target: Target) -> bool {
        self.aiming_cast.is_some_and(|object| {
            ctx.keyed_needs().any(|(key, need)| {
                matches!(*need, Need::TargetedCast(aim)
                if ctx.matches_prop(need, PlayerId(0), ZoneType::Hand, object)
                    && ctx.source_for(key).is_some_and(|(permanent, _)| {
                        aim.matches(ctx.game, permanent, target)
                    }))
            })
        })
    }

    fn casts_chosen_color(&self, ctx: &ChoiceContext<'_>, object: ObjectId) -> bool {
        self.wants_chosen_color
            && ctx.space.player.is_some_and(|caster| {
                ctx.active_needs().any(|need| {
                    matches!(need, Need::CastChosenColor(_))
                        && ctx.matches_prop(need, caster, ZoneType::Hand, object)
                })
            })
    }
}

struct Opposition {
    wants_target: bool,
    wants_cast: bool,
    protect_source: bool,
}

impl Opposition {
    fn from_ctx(ctx: &ChoiceContext<'_>) -> Self {
        let opponent_followup = ctx.followup.is_some() && !ctx.player;
        let wants_target = opponent_followup && ctx.has_need(Need::OpposingTarget);
        Self {
            wants_target,
            wants_cast: opponent_followup && ctx.has_need(Need::OpposingCast),
            protect_source: opponent_followup && !wants_target && !ctx.has_need(Need::ExposeSource),
        }
    }
}

struct Chooser<'a> {
    ctx: ChoiceContext<'a>,
    wait: Wait<'a>,
    offers: Offers,
    host: Host<'a>,
    life: Life,
    combat: Combat,
    cast_props: CastProps,
    walker: Walker,
    deaths: Deaths,
    staged: StagedCasts,
    opposition: Opposition,
}

impl<'a> Chooser<'a> {
    fn new(ctx: ChoiceContext<'a>) -> Self {
        Self {
            wait: Wait::from_ctx(&ctx),
            offers: Offers::from_ctx(&ctx),
            host: Host::from_ctx(&ctx),
            life: Life::from_ctx(&ctx),
            combat: Combat::from_ctx(&ctx),
            cast_props: CastProps::from_ctx(&ctx),
            walker: Walker::from_ctx(&ctx),
            deaths: Deaths::from_ctx(&ctx),
            staged: StagedCasts::from_ctx(&ctx),
            opposition: Opposition::from_ctx(&ctx),
            ctx,
        }
    }

    fn score(&self, action: &Action) -> i32 {
        match *action {
            Action::PassPriority { player } => self.score_pass(player),
            Action::CastSpell {
                player,
                object,
                profile,
                ..
            } => self.score_cast(action, player, object, profile),
            Action::PlayLand {
                object, profile, ..
            } => self.score_land(object, profile),
            Action::Foretell { object, .. } | Action::TurnFaceUp { object, .. } => {
                self.score_card_play(object)
            }
            Action::ActivateAbility {
                permanent,
                ability_index,
                ..
            } => self.score_activate(action, permanent, ability_index),
            Action::TapForMana { permanent, .. } => self.score_tap_for_mana(action, permanent),
            Action::ChooseMode { mode, .. } => self.score_mode(mode),
            Action::ChooseTarget { player, target } => self.score_target(player, target),
            Action::SelectCard { object, .. } => self.score_select_card(object),
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } => self.score_attacker(permanent),
            Action::DeclareBlocker {
                blocker,
                attacker: Some(attacker),
                ..
            } => self.score_blocker(blocker, attacker),
            Action::Decline { .. } if self.deaths.exploiting => -1,
            Action::PayCost { .. } => 2,
            Action::ActivateCardAbility { .. } if self.wanted_offer(action) => 8,
            _ => 0,
        }
    }

    fn wanted_offer(&self, action: &Action) -> bool {
        let ctx = &self.ctx;
        ctx.player
            && ctx
                .game
                .coverage_offer_matches(action, |key| ctx.wants(key))
    }

    fn score_pass(&self, player: PlayerId) -> i32 {
        if self.wait.pass {
            9
        } else if self.ctx.followup == Some(ZoneType::Battlefield)
            || self.host.exercise_host
            || !self.ctx.game.mana_float_mode(player).is_off()
        {
            1
        } else {
            0
        }
    }

    fn score_cast(
        &self,
        action: &Action,
        caster: PlayerId,
        object: ObjectId,
        profile: SpellProfile,
    ) -> i32 {
        let ctx = &self.ctx;
        let game = ctx.game;
        if self
            .wait
            .cast_for_upkeep
            .is_some_and(|need| ctx.matches_prop(need, PlayerId(0), ZoneType::Hand, object))
        {
            return 10;
        }
        let own_card = ctx.player && ctx.is_card(object);
        if own_card
            && (self.cast_props.wants_discard
                || self.cast_props.needs_life_before_entry
                || self.life.waiting_for_burn
                || (self.combat.raid
                    && ctx.on_board.is_none()
                    && game.state.turn.current_step_kind() == StepKind::Main))
        {
            return -2;
        }
        if own_card && self.offers.wants_back && profile == SpellProfile::BackFace {
            return 8;
        }
        let inset = matches!(profile, SpellProfile::Adventure | SpellProfile::Omen);
        if (!inset || !self.offers.wants_main_face) && self.wanted_offer(action) {
            return 8;
        }
        if let Some(ready) = StagedCasts::ready(ctx, caster, object, profile) {
            return if ready { 5 } else { -1 };
        }
        if self.staged.casts_chosen_color(ctx, object) {
            return if ctx.on_board.is_some() { 5 } else { -1 };
        }
        if own_card {
            return if self.offers.wants_inset && !inset {
                -2
            } else if inset {
                4
            } else {
                6
            };
        }
        if Life::burn_opponent(ctx, object) {
            return 6;
        }
        if ctx.player && self.cast_props.preferred_spell(ctx, object) {
            return 5;
        }
        if profile == SpellProfile::Front && ctx.enters_for_source(object, true) {
            return 5;
        }
        let name = game.state[object].name.as_str();
        if ctx.player && SUPPORT_SPELLS.contains(&name) {
            return if !self.offers.wants_mana
                && !self.offers.advance_turn
                && !self.host.exercise_host
                && (ctx.on_board.is_some() || ctx.followup == Some(ZoneType::Graveyard))
            {
                3
            } else {
                -1
            };
        }
        if !ctx.player && self.opposition.wants_target && OPPONENT_INTERACTION.contains(&name) {
            return match (ctx.combat_source(), name) {
                (Some(target), FRIENDLY_TARGET_SPELL)
                    if game.characteristics(target).types.is_creature() =>
                {
                    5
                }
                (Some(_), _) => 4,
                (None, _) => -1,
            };
        }
        if !ctx.player
            && (ctx.followup == Some(ZoneType::Battlefield)
                || self.offers.wants_mana
                || self.host.exercise_host)
            && self.opposition.protect_source
            && !self.opposition.wants_cast
        {
            return -1;
        }
        if self.opposition.wants_cast && ctx.on_board.is_none() {
            return -1;
        }
        if !ctx.player {
            3
        } else {
            0
        }
    }

    fn score_land(&self, object: ObjectId, profile: SpellProfile) -> i32 {
        let ctx = &self.ctx;
        if ctx.player && ctx.is_card(object) {
            if self.offers.wants_back && profile == SpellProfile::BackFace {
                return 8;
            }
            return if self.offers.wants_inset { -2 } else { 6 };
        }
        if ctx.enters_for_source(object, false) {
            return 4;
        }
        if ctx.large_board && BASIC_LANDS.contains(&ctx.game.state[object].name.as_str()) {
            return -1;
        }
        0
    }

    fn score_card_play(&self, object: ObjectId) -> i32 {
        if self.ctx.player && self.ctx.is_card(object) {
            if self.offers.wants_inset {
                -2
            } else {
                6
            }
        } else {
            0
        }
    }

    fn score_activate(&self, action: &Action, permanent: PermanentId, ability_index: usize) -> i32 {
        let ctx = &self.ctx;
        let game = ctx.game;
        if self.wanted_offer(action) {
            return 8;
        }
        if ctx.player && ctx.followup.is_some() && game.state.stack_objects.is_empty() {
            if self.host.can_sacrifice_host && self.host.sacrifice_outlet(ctx, permanent) {
                return 7;
            }
            if self.life.wants_food
                && game.permanent_object(permanent).is_some_and(|object| {
                    ctx.pack
                        .definition(game.state[object].definition_id)
                        .is_some_and(|row| row.key == FOOD_TOKEN)
                })
            {
                return 7;
            }
            if game
                .permanent_object(permanent)
                .is_some_and(|object| ctx.wants_exiler(object))
            {
                return 7;
            }
            if self
                .combat
                .own_tap_cost(ctx, permanent)
                .is_some_and(|toward| {
                    game.characteristics(permanent).activated_abilities[ability_index]
                        .tap_power()
                        .is_some_and(|(_, cost)| cost == toward)
                })
            {
                return 7;
            }
        }
        if ctx.player && game.coverage_offer_matches(action, |key| ctx.reaches_with(key)) {
            return 7;
        }
        if self.offers.wants_opposing_mana
            && game.coverage_offer_matches(action, |key| ctx.granted_mana(key))
        {
            return 8;
        }
        if let Some(min) = self.walker.loyalty_to_remove {
            return match game.characteristics(permanent).activated_abilities[ability_index]
                .loyalty_cost()
            {
                Some(LoyaltyCost::Fixed(cost)) if min == 0 && cost >= 0 => 5,
                Some(LoyaltyCost::Fixed(cost)) if -i32::from(cost) >= min => 4,
                _ => 0,
            };
        }
        if self.deaths.wants_fodder || self.deaths.wants_creature_deaths {
            let Some(object) = game.permanent_object(permanent) else {
                return 0;
            };
            let row = &game.state[object];
            return if (row.name == SACRIFICE_OUTLET && !self.combat.animate_vehicle)
                || (self.deaths.wants_fodder
                    && ctx
                        .pack
                        .definition(row.definition_id)
                        .is_some_and(|row| SUPPORT_TOKENS.contains(&row.key)))
            {
                4
            } else {
                0
            };
        }
        if ctx.priority
            && !ctx.player
            && game
                .permanent_object(permanent)
                .is_some_and(|object| game.state[object].name == "Waterbending Scroll")
        {
            return -1;
        }
        0
    }

    fn score_tap_for_mana(&self, action: &Action, permanent: PermanentId) -> i32 {
        if self.wanted_offer(action) {
            8
        } else if self.ctx.player && self.offers.wants_bonus_mana {
            let view = self.ctx.game.characteristics(permanent);
            i32::from(view.types.is_land() && view.types.is_creature()) * 3
        } else {
            0
        }
    }

    fn score_mode(&self, mode: usize) -> i32 {
        if self.walker.spending_loyalty {
            // Exercise the effect while saving loyalty for another ability.
            if mode == 0 {
                i32::MIN
            } else {
                -(mode as i32)
            }
        } else if self.staged.choose_entry_color && Color::COLORS.get(mode) == Some(&Color::Green) {
            5
        } else {
            0
        }
    }

    fn score_target(&self, player: PlayerId, target: Target) -> i32 {
        let ctx = &self.ctx;
        let game = ctx.game;
        if self.staged.aims_at(ctx, target) {
            return 7;
        }
        if self.life.aiming_burn && target == Target::Player(PlayerId(1)) {
            return 6;
        }
        let Target::Permanent(permanent) = target else {
            return 0;
        };
        let Some(object) = game.permanent_object(permanent) else {
            return 0;
        };
        let controller = game.state.permanents[permanent]
            .as_ref()
            .unwrap()
            .controller;
        if self.cast_props.damage_planeswalker && Walker::target_for_damage(ctx, controller, object)
        {
            5
        } else if self.host.targeting_host
            && controller == player
            && game.characteristics(permanent).is_creature()
        {
            4 + i32::from(ctx.attack_with_host && game.characteristics(permanent).power > 2)
        } else if controller == player && sacrifices_target(game, object) {
            -2
        } else if player == PlayerId(0)
            && self.cast_props.wants_friendly_target
            && ctx.combat_source() == Some(permanent)
        {
            3
        } else if player != PlayerId(0)
            && (ctx.is_card(object)
                || (self.opposition.wants_target && ctx.host == Some(permanent)))
        {
            if self.opposition.protect_source {
                -1
            } else {
                3
            }
        } else {
            0
        }
    }

    fn score_select_card(&self, object: ObjectId) -> i32 {
        let ctx = &self.ctx;
        if ctx
            .crew_partner
            .is_some_and(|(vehicle, _)| ctx.paying_crew == Some(vehicle))
            && ctx.on_board.is_some_and(|(_, source)| object == source)
        {
            return 6;
        }
        if ctx.space.kind == ActionSpaceKind::Discard {
            if (self.wait.night_entry && ctx.is_card(object))
                || Wait::reserve_upkeep_spell(ctx, object)
            {
                return -2;
            }
            if self.cast_props.wants_discard && ctx.is_card(object) {
                return 5;
            }
        }
        if self.deaths.wants_creature_deaths
            && self.deaths.paying_sacrifice
            && ctx
                .pack
                .definition(ctx.game.state[object].definition_id)
                .is_some_and(|row| row.key == SACRIFICE_CREATURE)
        {
            return 6;
        }
        if self.deaths.sacrifice_source && ctx.is_card(object) {
            return 5;
        }
        if self
            .host
            .host_to_pay
            .is_some_and(|host| ctx.game.state.permanent_of(object) == Some(host))
        {
            return 6;
        }
        if self.deaths.exploiting && !ctx.is_card(object) {
            return 3;
        }
        0
    }

    fn score_attacker(&self, permanent: PermanentId) -> i32 {
        let ctx = &self.ctx;
        if self.wait.night_entry {
            return -1;
        }
        if (!ctx.player && ctx.defending) || (ctx.player && self.combat.raid) {
            return 3;
        }
        if ctx.player && ctx.combat {
            if self.combat.attacking_source.is_some_and(|tested| {
                tested == permanent
                    || (self.combat.training
                        && ctx.game.characteristics(permanent).power
                            > ctx.game.characteristics(tested).power)
            }) {
                return 3;
            }
            return if ctx.attack_with_host { -1 } else { 0 };
        }
        if ctx.attack_with_host
            || ((ctx.followup == Some(ZoneType::Battlefield) || self.offers.wants_mana)
                && !ctx.combat
                && !ctx.defending)
        {
            return -1;
        }
        0
    }

    fn score_blocker(&self, blocker: PermanentId, attacker: PermanentId) -> i32 {
        let ctx = &self.ctx;
        if ctx.player && ctx.defending && ctx.combat_source() == Some(blocker) {
            return 3;
        }
        if !ctx.player
            && (self.combat.raid || (ctx.combat && self.combat.attacking_source == Some(attacker)))
        {
            return -1;
        }
        if ctx.attack_with_host
            || ((ctx.followup == Some(ZoneType::Battlefield) || self.offers.wants_mana)
                && !ctx.combat
                && !ctx.defending)
        {
            return -1;
        }
        0
    }
}

fn sacrifices_target(game: &Game, object: ObjectId) -> bool {
    fn matches_sacrifice(
        game: &Game,
        object: ObjectId,
        source: ObjectId,
        cost: &PaymentCost,
    ) -> bool {
        match cost {
            PaymentCost::Sacrifice(cost) => {
                game.object_matches_predicate(object, &cost.predicate, Asker::Source(source))
            }
            PaymentCost::All(costs) => costs
                .iter()
                .any(|cost| matches_sacrifice(game, object, source, cost)),
            _ => false,
        }
    }
    match &game.pending_choice {
        Some(PendingChoice::ActivatedTarget(activation)) => {
            let source = match activation.source {
                ActivationSource::Permanent(id) => game.permanent_object(id),
                ActivationSource::Card(id) => Some(game.state.object_of(id)),
            };
            source.is_some_and(|source| {
                (source == object && activation.ability.sacrifices_source())
                    || activation
                        .ability
                        .costs
                        .iter()
                        .any(|cost| matches_sacrifice(game, object, source, cost))
            })
        }
        Some(PendingChoice::ChooseTargets { targeting, .. }) => targeting
            .cast
            .spell(&game.state[targeting.object])
            .payment_costs()
            .any(|cost| matches_sacrifice(game, object, targeting.object, cost)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        case_clock, needs, run_case, start_for, Actions, CardDestination, Case, CastAim,
        GameStateEdit, LibraryEvent, PriorCasts, Start, DISCARD_SPELL,
    };
    use super::*;
    use crate::conformance::bounded::DEFAULT_CASE_TIMEOUT_MS;
    use crate::state::ability::Actor;
    use rand::SeedableRng;

    fn cast_named(game: &Game, action: &Action, name: &str) -> bool {
        matches!(*action, Action::CastSpell { object, .. } if game.state[object].name == name)
    }

    fn check_choice(
        card: CardDefId,
        wanted: &Exercise<'_>,
        origin: ZoneType,
        start: Start,
        mut inspect: impl FnMut(&Game, &ActionSpace, &Action) -> bool,
    ) {
        let mut checked = false;
        let outcome = run_case(
            Case::new(start, 24301, 0, 48, DEFAULT_CASE_TIMEOUT_MS, false),
            Actions::Choose(&mut |game, space, rng| {
                let index = choose(game, space, rng, card, wanted, Some(origin))?;
                checked = inspect(game, space, &space.actions[index]);
                (!checked).then_some(index)
            }),
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            |_| {},
        );
        if let Some(failure) = outcome.failure {
            panic!("{}", failure.error);
        }
        assert!(checked, "the fixture never published the expected decision");
    }

    #[test]
    fn upkeep_props_take_priority_over_passing() {
        let card = default_content_pack()
            .definition_id("Afflicted Deserter")
            .unwrap();
        let setup = [Need::UpkeepTransform {
            face: card,
            casts: PriorCasts::TwoByOnePlayer,
        }];
        let wanted = Exercise::from([(
            CoverageKey(card, AbilityKind::Triggered, 0),
            setup.as_slice(),
        )]);
        let origin = ZoneType::Battlefield;
        check_choice(
            card,
            &wanted,
            origin,
            start_for(card, Some((origin, &wanted))),
            |game, space, chosen| {
                let is_prop = |action| {
                    cast_named(game, action, "Opt") || cast_named(game, action, "Consider")
                };
                if !space.actions.iter().any(is_prop) {
                    return false;
                }
                assert!(space
                    .actions
                    .iter()
                    .any(|action| matches!(action, Action::PassPriority { .. })));
                assert!(is_prop(chosen), "{chosen:?}");
                true
            },
        );
    }

    #[test]
    fn discard_setup_holds_back_a_wanted_spell_offer() {
        let card = default_content_pack()
            .definition_id("Edgar's Awakening")
            .unwrap();
        let trigger = CoverageKey(card, AbilityKind::Triggered, 0);
        let spell = CoverageKey(card, AbilityKind::Spell, 0);
        let setup = needs(card, trigger);
        let wanted = Exercise::from([(trigger, setup.as_slice()), (spell, &[])]);
        let origin = ZoneType::Hand;
        check_choice(
            card,
            &wanted,
            origin,
            start_for(card, Some((origin, &wanted))),
            |game, space, chosen| {
                if !space
                    .actions
                    .iter()
                    .any(|action| game.coverage_offer_matches(action, |key| key == spell))
                {
                    return false;
                }
                assert!(space
                    .actions
                    .iter()
                    .any(|action| cast_named(game, action, DISCARD_SPELL)));
                assert!(cast_named(game, chosen, DISCARD_SPELL), "{chosen:?}");
                true
            },
        );
    }

    #[test]
    fn opponent_holds_staged_cast_until_the_source_is_ready() {
        let pack = default_content_pack();
        let card = pack.definition_id("Gnarlback Rhino").unwrap();
        let setup = [Need::LibraryEvent {
            who: Actor::Opponent,
            event: LibraryEvent::Scry,
        }];
        let wanted = Exercise::from([(
            CoverageKey(card, AbilityKind::Triggered, 0),
            setup.as_slice(),
        )]);
        let origin = ZoneType::Hand;
        let mut start = start_for(card, Some((origin, &wanted)));
        start.edits.retain(|edit| {
            !matches!(
                edit,
                GameStateEdit::MoveCard {
                    player: 1,
                    to: CardDestination::Hand,
                    ..
                }
            )
        });
        start.edits.extend([
            GameStateEdit::ClearHand { player: 1 },
            GameStateEdit::MoveCard {
                player: 1,
                name: "Opt".into(),
                zone: None,
                to: CardDestination::Hand,
            },
        ]);
        check_choice(card, &wanted, origin, start, |game, space, chosen| {
            if space.player != Some(PlayerId(1))
                || !space
                    .actions
                    .iter()
                    .any(|action| cast_named(game, action, "Opt"))
            {
                return false;
            }
            assert!(!game
                .battlefield_permanents(PlayerId(0))
                .iter()
                .any(|&permanent| {
                    game.permanent_object(permanent)
                        .is_some_and(|object| game.state[object].definition_id == card)
                }));
            assert!(matches!(chosen, Action::PassPriority { .. }), "{chosen:?}");
            true
        });
    }

    #[test]
    fn targeted_cast_aims_at_the_tested_creature() {
        let card = default_content_pack()
            .definition_id("Gnarlback Rhino")
            .unwrap();
        let setup = [Need::TargetedCast(CastAim::Source)];
        let wanted = Exercise::from([(
            CoverageKey(card, AbilityKind::Triggered, 0),
            setup.as_slice(),
        )]);
        let origin = ZoneType::Battlefield;
        check_choice(
            card,
            &wanted,
            origin,
            start_for(card, Some((origin, &wanted))),
            |game, space, chosen| {
                if space.player != Some(PlayerId(0)) || space.kind != ActionSpaceKind::ChooseTarget
                {
                    return false;
                }
                assert!(space.actions.len() > 1);
                let Action::ChooseTarget {
                    target: Target::Permanent(permanent),
                    ..
                } = *chosen
                else {
                    panic!("expected a creature target, got {chosen:?}");
                };
                let object = game.permanent_object(permanent).unwrap();
                assert_eq!(game.state[object].name, "Gnarlback Rhino");
                true
            },
        );
    }

    #[test]
    fn pays_sacrifice_outlet_with_the_enchanted_creature() {
        let pack = default_content_pack();
        let card = pack.definition_id("Angelic Destiny").unwrap();
        let key = CoverageKey(card, AbilityKind::Triggered, 0);
        let setup = needs(card, key);
        assert!(setup.contains(&Need::SacrificeHost));
        let wanted = Exercise::from([(key, setup.as_slice())]);
        let origin = ZoneType::Hand;
        check_choice(
            card,
            &wanted,
            origin,
            start_for(card, Some((origin, &wanted))),
            |game, space, _| {
                let Some((_, payment, CostComponent::Sacrifice(..))) = game.paying() else {
                    return false;
                };
                let Operation::Activation {
                    source: ActivationSource::Permanent(outlet),
                    ..
                } = payment.operation
                else {
                    return false;
                };
                let outlet_object = game.permanent_object(outlet).unwrap();
                assert_eq!(game.state[outlet_object].name, SACRIFICE_OUTLET);
                assert_eq!(space.kind, ActionSpaceKind::LookAndSelect);
                assert!(space.actions.len() > 1);
                let aura = game
                    .battlefield_permanents(PlayerId(0))
                    .into_iter()
                    .find(|&permanent| {
                        game.permanent_object(permanent)
                            .is_some_and(|object| game.state[object].definition_id == card)
                    })
                    .unwrap();
                let host = game.state.permanents[aura]
                    .as_ref()
                    .unwrap()
                    .attached_to
                    .unwrap()
                    .object()
                    .unwrap();
                for seed in 0..8 {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let index = choose(game, space, &mut rng, card, &wanted, Some(origin)).unwrap();
                    assert!(
                        matches!(space.actions[index], Action::SelectCard { object, .. } if object == host),
                        "seed {seed} chose {:?}",
                        space.actions[index],
                    );
                }
                true
            },
        );
    }

    #[test]
    fn upkeep_reservation_overrides_discarding_the_tested_card() {
        let pack = default_content_pack();
        let card = pack.definition_id("Opt").unwrap();
        let discard_spell = pack.definition_id("Seize the Spoils").unwrap();
        let setup = [
            Need::Cast(CastProp::DiscardSource),
            Need::CharacteristicCast("Seize the Spoils"),
            Need::UpkeepTransform {
                face: card,
                casts: PriorCasts::TwoByOnePlayer,
            },
        ];
        let wanted = Exercise::from([
            (CoverageKey(card, AbilityKind::Spell, 0), setup.as_slice()),
            (CoverageKey(discard_spell, AbilityKind::Spell, 0), &[]),
        ]);
        let origin = ZoneType::Hand;
        check_choice(
            card,
            &wanted,
            origin,
            start_for(card, Some((origin, &wanted))),
            |game, space, chosen| {
                if space.kind != ActionSpaceKind::Discard {
                    return false;
                }
                let is_opt = |action: &Action| matches!(*action, Action::SelectCard { object, .. } if game.state[object].name == "Opt");
                assert!(space.actions.iter().any(is_opt));
                assert!(
                    matches!(chosen, Action::SelectCard { .. }) && !is_opt(chosen),
                    "{chosen:?}"
                );
                true
            },
        );
    }
}
