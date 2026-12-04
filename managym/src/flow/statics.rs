//! Derived characteristics and rules questions. `layers::evaluate_board` owns
//! CR 613 evaluation; this module caches its immutable board and exposes the one
//! public view. Activation prices and dynamic mana outputs are finalized afterwards.
use crate::{
    flow::{
        decision::EffectFrame,
        game::{Game, Revisions},
        layers::{
            evaluate_board, matches_view, EnteringPermanent, EntryLayers, EntryMoment, SourceSeed,
            StateReads,
        },
        mana::BoardArithmeticProfile,
        triggers::TriggerIndex,
        turn::RecordedCast,
    },
    state::{
        ability::{
            AbilityOrigin, Aggregate, Condition, EffectValue, EffectiveTrigger, HistoryTurn,
            LinkedAbilitySource, ObjectProperty, ObjectSelector, PaymentCost, PropertyValue, Scope,
        },
        card::{
            ActivatedAbilityDefinition, CardTypes, CombatRule, Keyword, Keywords,
            PrintedCharacteristics, Restriction, SpellProfile, StaticAbility, StaticRestriction,
            StaticScope,
        },
        effect::Modification,
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::Color,
        permanent::{CounterKind, EntryChoice},
        predicate::{CardPredicate, GraveyardArrival, PredicateSource},
        subtype::{is_creature_type, CreatureTypes},
        zone::ZoneType,
    },
};
use std::{
    collections::BTreeMap,
    ops::Deref,
    sync::{Arc, OnceLock},
};
/// The ability or rules operation asking whether a candidate matches.
#[derive(Clone, Copy)]
pub(crate) enum Asker<'a> {
    /// An ability of this exact object appearance, live or departed.
    Source(ObjectId),
    /// The exact object and set that own a linked ability.
    Linked(LinkedAbilitySource),
    /// An ability of an entering object with its prospective entry choice.
    Entering(ObjectId, &'a EntryChoice),
    /// A spell copy choosing targets before it has an appearance.
    /// A chosen-type check fails until that choice exists on the copy.
    PendingSpell(&'a PrintedCharacteristics),
    /// A resolving frame. A frame made by the rules can have no source.
    Frame(&'a EffectFrame),
    /// An ability predicate evaluated without a retained source.
    /// The catalog audit rejects source relations in this authored slot.
    SourceNotKept,
    /// An engine-built predicate that never reads an ability source.
    Rules,
}

impl Asker<'_> {
    /// Use the ability's exact object when available. The slot is audited
    /// because the evaluator can run without that object, such as after it leaves.
    pub(crate) fn if_present(source: Option<ObjectId>) -> Self {
        source.map_or(Self::SourceNotKept, Self::Source)
    }

    fn object(self) -> Option<ObjectId> {
        match self {
            Self::Source(object) | Self::Entering(object, _) => Some(object),
            Self::Frame(frame) => frame.source(),
            Self::Linked(linked) => Some(linked.creator),
            Self::PendingSpell(_) | Self::SourceNotKept | Self::Rules => None,
        }
    }
}

/// Stop as soon as the threshold is met. Ordinary counts never read a name.
pub(super) fn controlled_threshold<T, N: AsRef<str> + Ord>(
    matching: impl Iterator<Item = T>,
    count: usize,
    distinct_names: bool,
    name: impl FnMut(T) -> N,
) -> bool {
    if distinct_names {
        let mut names = std::collections::BTreeSet::new();
        matching
            .map(name)
            .filter(|n| !n.as_ref().is_empty())
            .filter_map(|n| names.insert(n).then_some(()))
            .take(count)
            .count()
            == count
    } else {
        matching.take(count).count() == count
    }
}

/// CoW-shared heap fields of [`Characteristics`] (identity, types, subtypes,
/// colors, and ability lists). Kept behind an `Arc` so frequent layer 6/7
/// keyword, counter, and P/T updates clone only the small flat outer struct.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CharacteristicDetails {
    pub mana_abilities: Vec<crate::state::card::ManaAbility>,
    pub triggered_mana_abilities: Vec<crate::state::card::TriggeredManaAbility>,
    pub colors: crate::state::mana::Colors,
    pub static_abilities: Vec<StaticAbility>,
    pub triggered_abilities: Vec<crate::state::ability::EffectiveTrigger>,
    /// Set by a characteristic-setting Aura, or printed (CR 201.2).
    pub name: String,
    /// Every subtype it has: printed or set, then added by records.
    pub subtypes: Vec<String>,
    /// Subtypes added on top of its printed or set ones (layer 4), in record
    /// order; creature types a record replaced are in `creature_types`.
    pub added_subtypes: Vec<String>,
    /// Its creature types (CR 205.3m); none unless it is a creature.
    pub creature_types: CreatureTypes,
    /// Layer 4 card types: printed, added by static type grants, and
    /// Creature when animated.
    pub types: CardTypes,
    /// Its printed ward cost (layer 6), unless it has lost its abilities.
    pub ward: Option<PaymentCost>,
    /// Effective activations in layer/timestamp order, with current costs.
    /// Its index binds offers and payments; stacking captures the chosen effects.
    pub activated_abilities: Vec<ActivatedAbilityDefinition>,
}

fn empty_details() -> Arc<CharacteristicDetails> {
    static EMPTY: OnceLock<Arc<CharacteristicDetails>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::new(CharacteristicDetails::default())))
}

/// A battlefield permanent's characteristics with every static ability and
/// continuous-effect record applied (CR 613). A permanent that has left the
/// battlefield reads as the default: nameless, typeless, 0/0, no abilities.
#[derive(Clone, Debug, PartialEq)]
pub struct Characteristics {
    /// Whether a layer 3 effect set its name.
    pub name_set: bool,
    /// Whether a layer 4 effect replaced its creature types (Kellan's
    /// upgrades, a Citizen, a Skeleton) or removed them with Creature. A
    /// later grant of all creature types clears it, so it never accompanies
    /// `CreatureTypes::All`.
    pub creature_types_set: bool,
    /// Layer 4 supertype: its copiable values' legendary supertype, unless a
    /// `Modification::Nonlegendary` record removes it. The legend rule and
    /// the card row read this.
    pub is_legendary: bool,
    /// A creature by something other than its printed type: earthbend, its
    /// own counter threshold, or an effect.
    pub is_animated: bool,
    /// Layer 6 keywords.
    pub keywords: Keywords,
    /// Sources of effective keywords supplied from outside the permanent.
    pub keyword_grants: Vec<(Keyword, AbilityOrigin)>,
    /// Firebending N granted by records after any ability loss, summed.
    pub firebending: u8,
    /// Whether it has lost all abilities (a record, or a characteristic-
    /// setting Aura); grants with later timestamps still apply.
    pub abilities_lost: bool,
    /// State-based actions this permanent is exempt from via layer 6.
    pub exempt_sbas: crate::state::card::StateBasedActions,
    pub power: i32,
    pub toughness: i32,
    pub(super) details: Arc<CharacteristicDetails>,
}

impl Default for Characteristics {
    fn default() -> Self {
        Self {
            name_set: false,
            creature_types_set: false,
            is_legendary: false,
            is_animated: false,
            keywords: Keywords::default(),
            keyword_grants: Vec::new(),
            firebending: 0,
            abilities_lost: false,
            exempt_sbas: Default::default(),
            power: 0,
            toughness: 0,
            details: empty_details(),
        }
    }
}

impl Deref for Characteristics {
    type Target = CharacteristicDetails;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.details
    }
}

fn default_characteristics_slot() -> &'static Arc<Characteristics> {
    static DEFAULT: OnceLock<Arc<Characteristics>> = OnceLock::new();
    DEFAULT.get_or_init(|| Arc::new(Characteristics::default()))
}

impl Characteristics {
    #[inline]
    pub(super) fn details_mut(&mut self) -> &mut CharacteristicDetails {
        Arc::make_mut(&mut self.details)
    }

    /// Dynamic outputs and reductions can change without changing source plans.
    pub(super) fn has_dynamic_activations(&self) -> bool {
        self.activated_abilities.iter().any(|ability| {
            ability.restrictions.power_up
                || ability.reduce_by_source_power
                || ability.cost_reduction_per.is_some()
                || ability.has_dynamic_mana_output()
        })
    }

    /// Hexproof from any quality counts as hexproof when counting distinct
    /// keyword abilities (CR 702.11). Layers supply the statics at this point.
    pub(super) fn keyword_abilities<'a>(
        &self,
        statics: impl IntoIterator<Item = &'a StaticAbility>,
    ) -> Keywords {
        let mut keywords = self.keywords;
        if statics
            .into_iter()
            .any(|ability| matches!(ability, StaticAbility::HexproofFrom(_)))
        {
            keywords.insert(Keyword::Hexproof);
        }
        keywords
    }

    /// Layer 6 appends grants after the surviving printed abilities.
    pub(super) fn granted_triggers(&self, face: &PrintedCharacteristics) -> &[EffectiveTrigger] {
        let printed = if self.abilities_lost {
            0
        } else {
            face.abilities.len()
        };
        self.triggered_abilities.get(printed..).unwrap_or_default()
    }

    pub(crate) fn final_chapter(&self) -> Option<u8> {
        if !self.has_subtype("Saga") {
            return None;
        }
        self.triggered_abilities
            .iter()
            .filter_map(|ability| match &ability.ability {
                crate::state::ability::Ability::Triggered {
                    condition: crate::state::ability::TriggerCondition::Chapter { chapter },
                    ..
                } => Some(*chapter),
                _ => None,
            })
            .max()
    }

    pub(super) fn has_abilities(
        &self,
        statics_present: Option<bool>,
        printing: &PrintedCharacteristics,
    ) -> bool {
        let Self {
            name_set: _,
            creature_types_set: _,
            is_legendary: _,
            is_animated: _,
            keywords,
            keyword_grants: _,
            firebending,
            abilities_lost,
            exempt_sbas: _,
            power: _,
            toughness: _,
            details,
        } = self;
        let CharacteristicDetails {
            mana_abilities,
            triggered_mana_abilities,
            colors: _,
            static_abilities,
            triggered_abilities,
            name: _,
            subtypes: _,
            added_subtypes: _,
            creature_types: _,
            types: _,
            ward,
            activated_abilities,
        } = details.as_ref();
        *keywords != Keywords::default()
            || !triggered_abilities.is_empty()
            || statics_present.unwrap_or(!static_abilities.is_empty())
            || (!abilities_lost && !printing.replacement_effects.is_empty())
            || !mana_abilities.is_empty()
            || !triggered_mana_abilities.is_empty()
            || !activated_abilities.is_empty()
            || ward.is_some()
            || *firebending > 0
    }

    pub fn pt(&self) -> (i32, i32) {
        (self.power, self.toughness)
    }

    #[inline]
    pub fn is_creature(&self) -> bool {
        self.types.is_creature()
    }

    /// Whether it has every creature type. Mid-pass, `CreatureTypes::All`
    /// marks the grant, which requires a corresponding card type (CR 205.3d).
    #[inline]
    pub fn has_all_creature_types(&self) -> bool {
        self.creature_types.is_all() && self.types.has_creature_subtypes()
    }

    /// Whether a summoning-sick permanent with these characteristics can't
    /// attack or pay {T} (CR 302.6): it is a creature without haste.
    #[inline]
    pub fn restricted_by_summoning_sickness(&self) -> bool {
        self.is_creature() && !self.keywords.has(Keyword::Haste)
    }

    /// Printed or granted land.
    #[inline]
    pub fn is_land(&self) -> bool {
        self.types.is_land()
    }

    /// Whether it has this subtype, counting all creature types.
    #[inline]
    pub fn has_subtype(&self, subtype: &str) -> bool {
        self.subtypes.iter().any(|s| s == subtype)
            || (self.has_all_creature_types() && is_creature_type(subtype))
    }
}

/// Battlefield aggregates requested by dynamic mana outputs and activation costs.
#[derive(Clone, Default)]
struct BattlefieldTotals {
    colors: [Option<u8>; 2],
    activation_discounts: BTreeMap<Box<CardPredicate>, [Option<u8>; 2]>,
}

/// Revision-scoped derived values. The raw board feeds explicit rules reads;
/// final entries additionally price activations and materialize mana outputs.
#[derive(Clone, Default)]
pub(crate) struct DerivedCache {
    revisions: Revisions,
    board: Option<Arc<LayerBoard>>,
    totals: Option<Arc<BattlefieldTotals>>,
    /// Copiable payloads survive unrelated board revisions and are shared by forks.
    sources: Vec<Option<Arc<SourceSeed>>>,
    /// Indexed by PermanentId, as are the authoritative permanent slots.
    characteristics: Vec<Option<Arc<Characteristics>>>,
    pub(super) trigger_index: Option<Arc<TriggerIndex>>,
    /// Live `BoardScan`s of this game; a fork starts with none.
    #[cfg(debug_assertions)]
    scans: ScanCount,
}

/// Clones to zero: a `BoardScan` borrows one game and says nothing of its forks.
#[cfg(debug_assertions)]
#[derive(Default)]
struct ScanCount(u32);
#[cfg(debug_assertions)]
impl Clone for ScanCount {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// One immutable scan of the game. Debug recomputes the cached board on read to
/// catch a write that advanced no revision. The guard's shared borrow excludes
/// every such write while it lives, so the board is validated when the scan
/// begins and its reads skip the repeat. Scans that read the board per source or
/// per ability would otherwise rebuild it hundreds of times per decision.
pub(crate) struct BoardScan<'a> {
    #[cfg(debug_assertions)]
    game: &'a Game,
    #[cfg(not(debug_assertions))]
    game: std::marker::PhantomData<&'a Game>,
}
#[cfg(debug_assertions)]
impl Drop for BoardScan<'_> {
    fn drop(&mut self) {
        self.game.derived.borrow_mut().scans.0 -= 1;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LibraryTopAccess {
    #[default]
    Hidden,
    Controller,
    Public,
}

/// Static rules affecting this player’s plays and activations on the evaluated board.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct PlayerPlayRules {
    pub library_top: LibraryTopAccess,
    reveals_opponents_hands: bool,
    pub cast_prohibitions: Vec<CastProhibition>,
    pub loyalty_adjustment: i32,
    pub free_from_hand: Vec<Option<EffectValue>>,
    pub cast_only_from_hand: bool,
    has_activated_cost_reduction: bool,
    reuse_exhaust: bool,
    station_rules: Vec<(CardPredicate, ObjectId)>,
    pub graveyard_flashback: bool,
    pub library_spells: Vec<(ObjectId, CardPredicate)>,
    pub flash_spells: Vec<(ObjectId, CardPredicate)>,
    /// Each permanent letting this player play a permanent spell or land of
    /// each permanent type from their graveyard once per turn (Muldrotha):
    /// its object and public id.
    pub graveyard_type_sources: Vec<(ObjectId, crate::state::game_object::PublicId)>,
    /// Counter kinds marking exiled cards this player doesn't own that they
    /// may play during their turn, spending mana of any type (Tinybones).
    pub exile_counter_plays: Vec<CounterKind>,
    /// Land plays beyond the first this turn (CR 305.2) granted by
    /// permanents: the seat's own grants plus each "each player" grant.
    pub extra_land_plays: u32,
}

/// Sources with a static ability that functions in their current zone. Runtime
/// conditions are evaluated by consumers and never affect membership.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StaticSources {
    /// Effective battlefield statics after layer evaluation, in battlefield
    /// order by committed controller. A control change invalidates the board.
    battlefield: [Vec<PermanentId>; 2],
    /// Functioning command-zone objects (CR 114.4 emblems) carrying static
    /// abilities, per seat.
    command: [Vec<ObjectId>; 2],
}

impl StaticSources {
    fn order_battlefield(&mut self, game: &Game) {
        for seat in [PlayerId(0), PlayerId(1)] {
            let list = &mut self.battlefield[seat.0];
            if list.len() > 1 {
                // compute_board visits permanent slots in ascending order.
                let by_slot = std::mem::take(list);
                *list = game
                    .iter_battlefield_including_phased_out(seat)
                    .filter(|id| by_slot.binary_search(id).is_ok())
                    .collect();
            }
        }
    }

    pub(super) fn battlefield_ids(
        &self,
        controller: Option<PlayerId>,
    ) -> impl Iterator<Item = PermanentId> + '_ {
        super::functioning_abilities::seats(controller)
            .iter()
            .flat_map(|seat| self.battlefield[seat.0].iter().copied())
    }

    pub(super) fn command_objects(
        &self,
        controller: Option<PlayerId>,
    ) -> impl Iterator<Item = (PlayerId, ObjectId)> + '_ {
        super::functioning_abilities::seats(controller)
            .iter()
            .copied()
            .flat_map(|seat| {
                self.command[seat.0]
                    .iter()
                    .copied()
                    .map(move |object| (seat, object))
            })
    }
}

/// Which rarely present static kinds function somewhere on the board, so a
/// reader that scans every functioning static for one skips the scan when
/// none exists. Conditions are still read when one does.
#[derive(Debug, Default, PartialEq)]
pub(super) struct StaticKinds {
    pub(super) combat_rules: bool,
    pub(super) entry_trigger_suppression: bool,
    /// Forbids casting spells and activating nonmana abilities (CR 101.2).
    pub(super) nonmana_lock: bool,
    /// Makes spells cost more (CR 601.2f).
    pub(super) spell_cost_increase: bool,
    /// Makes spells cost less by a condition or amount read from the game
    /// (CR 601.2f), which can change when the spell moves to the stack.
    pub(super) board_read_spell_cost_reduction: bool,
    /// Grants keywords to its controller's spells.
    pub(super) spell_keyword_grant: bool,
}

impl StaticKinds {
    fn note(&mut self, ability: &StaticAbility) {
        match ability {
            StaticAbility::CombatRule { .. } => self.combat_rules = true,
            StaticAbility::SuppressEntersTriggers(_) => self.entry_trigger_suppression = true,
            StaticAbility::Prohibit {
                what: crate::state::card::ProhibitedAction::CastOrActivateNonmana,
                ..
            } => self.nonmana_lock = true,
            StaticAbility::SpellsCostMore { .. } => self.spell_cost_increase = true,
            StaticAbility::SpellsCostLess(reduction)
                if reduction.condition != Condition::Always
                    || !matches!(reduction.generic, EffectValue::Fixed(_)) =>
            {
                self.board_read_spell_cost_reduction = true
            }
            StaticAbility::KeywordGrant(grant)
                if matches!(grant.scope, StaticScope::SpellsYouControl(_)) =>
            {
                self.spell_keyword_grant = true
            }
            _ => {}
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct LayerBoard {
    pub(super) player_modifications: [Vec<Modification>; 2],
    control_changes: Vec<(PermanentId, PlayerId)>,
    objects: Vec<Option<Arc<Characteristics>>>,
    /// Static play rules indexed by the player they affect.
    pub play_rules: [PlayerPlayRules; 2],
    restrictions: Vec<(PermanentId, PlayerId, StaticRestriction)>,
    /// Filtered functioning static generators (`O(|generators|)` downstream
    /// gathers across the battlefield and command zone).
    pub(super) static_sources: StaticSources,
    /// See [`EvaluatedBoard::removes_abilities`](super::layers::EvaluatedBoard).
    pub(super) removes_abilities: bool,
    has_layer_effects: bool,
    pub(super) static_kinds: StaticKinds,
    /// State revisions that invalidate this board. Per-node field reads only
    /// order dependencies during layer evaluation.
    reads: StateReads,
    /// Finalization can inspect state beyond the raw layer view. Ordinary
    /// fixed activations retain their finalized entry across state writes
    /// that leave the board unchanged.
    dynamic_activations: bool,
    pub(super) arithmetic: BoardArithmeticProfile,
    /// Phased-in permanents with daybound or nightbound (CR 702.145), in
    /// slot order: the only ones day and night reconcile, so a board
    /// without any skips that scan.
    pub(super) day_night_bound: Vec<PermanentId>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CastProhibition {
    pub source: ObjectId,
    pub spells: CardPredicate,
}

impl LayerBoard {
    pub(super) fn has_blocking_requirements(&self) -> bool {
        self.restrictions
            .iter()
            .any(|(_, _, rule)| rule.kind == Restriction::BlocksEachCombat)
    }

    #[inline]
    pub(super) fn get(&self, id: PermanentId) -> Option<&Characteristics> {
        self.objects.get(id.0).and_then(Option::as_deref)
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (PermanentId, &Characteristics)> {
        self.objects
            .iter()
            .enumerate()
            .filter_map(|(slot, view)| Some((PermanentId(slot), view.as_deref()?)))
    }

    /// Resolve the asking source against this board once for the whole scan.
    pub(super) fn matching_permanents<'a>(
        &'a self,
        game: &'a Game,
        player: PlayerId,
        predicate: &'a CardPredicate,
        asker: Asker<'a>,
    ) -> impl Iterator<Item = (PermanentId, &'a Characteristics)> + 'a {
        let source = game.object_predicate_source(asker, predicate, |id| Some(self.view(id)));
        game.iter_battlefield_permanents(player)
            .filter_map(|id| self.get(id).map(|view| (id, view)))
            .filter(move |&(id, view)| matches_view(game, id, predicate, view, source))
    }

    #[inline]
    pub(super) fn view(&self, id: PermanentId) -> &Characteristics {
        self.get(id)
            .unwrap_or_else(|| default_characteristics_slot().as_ref())
    }

    #[inline]
    pub(super) fn view_arc(&self, id: PermanentId) -> Arc<Characteristics> {
        self.objects
            .get(id.0)
            .and_then(Clone::clone)
            .unwrap_or_else(|| Arc::clone(default_characteristics_slot()))
    }

    #[inline]
    fn needs_finalization(&self) -> bool {
        self.dynamic_activations
            || self
                .play_rules
                .iter()
                .any(|rules| rules.has_activated_cost_reduction)
    }

    #[inline]
    fn needs_finalization_for(&self, player: PlayerId) -> bool {
        self.dynamic_activations || self.play_rules[player.0].has_activated_cost_reduction
    }
}

/// Borrowed raw board view when activation finalization is a no-op, or an owned
/// finalized `Arc<Characteristics>` otherwise.
pub(super) enum CharacteristicsRef<'a> {
    Borrowed(&'a Characteristics),
    Owned(Arc<Characteristics>),
}

impl Deref for CharacteristicsRef<'_> {
    type Target = Characteristics;

    #[inline]
    fn deref(&self) -> &Characteristics {
        match self {
            Self::Borrowed(view) => view,
            Self::Owned(view) => view,
        }
    }
}
impl std::fmt::Debug for DerivedCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DerivedCache")
    }
}
impl DerivedCache {
    #[inline]
    pub(super) fn at(&mut self, revisions: Revisions) -> &mut Self {
        if self.revisions != revisions {
            self.invalidate(revisions);
        }
        self
    }

    fn totals_mut(&mut self) -> &mut BattlefieldTotals {
        Arc::make_mut(self.totals.get_or_insert_default())
    }

    fn invalidate(&mut self, revisions: Revisions) {
        let state_changed = StateReads {
            hand: self.revisions.hand != revisions.hand,
            mana: self.revisions.mana_pools != revisions.mana_pools,
            tapped: self.revisions.tapped != revisions.tapped,
            life: self.revisions.life != revisions.life,
            counters: self.revisions.counters != revisions.counters,
            history: self.revisions.history != revisions.history,
        };
        #[cfg(feature = "benchmark")]
        if state_changed.mana {
            crate::benchmark_layers::record(|m| m.mana_invalidations += 1);
        }
        let board_changed = self.revisions.characteristics != revisions.characteristics
            || self
                .board
                .as_ref()
                .is_some_and(|board| board.reads.overlaps(state_changed));
        if board_changed
            || (state_changed.any()
                && self
                    .board
                    .as_ref()
                    .is_some_and(|board| board.dynamic_activations))
        {
            self.characteristics.clear();
        }
        // Event kinds come from raw layered triggers. Activation prices and
        // mana outputs cannot change that index; matching still reads live LKI.
        if board_changed || self.revisions.triggers != revisions.triggers {
            self.trigger_index = None;
        }
        if board_changed {
            self.board = None;
            self.totals = None;
        } else if let Some(totals) = self
            .totals
            .as_ref()
            .filter(|t| !t.activation_discounts.is_empty())
        {
            // Only the color unions survive. Drop this fork's reference without
            // copying the discount table just to clear it.
            let colors = totals.colors;
            self.totals = colors.iter().any(Option::is_some).then(|| {
                Arc::new(BattlefieldTotals {
                    colors,
                    ..Default::default()
                })
            });
        }
        self.revisions = revisions;
    }
}
impl Game {
    pub(super) fn entering_characteristics(
        &self,
        entry: &EnteringPermanent,
        moment: EntryMoment,
    ) -> Arc<Characteristics> {
        let evaluate = |sources: Option<&mut Vec<Option<Arc<SourceSeed>>>>| {
            evaluate_board(
                EntryLayers {
                    game: self,
                    permanent: entry,
                    moment,
                },
                sources,
                |mut board| {
                    board
                        .take_slot(board.len() - 1)
                        .expect("proposed permanent")
                        .view
                },
            )
        };
        let unmodified = (!self.layer_board().has_layer_effects)
            .then(|| entry.unmodified_view())
            .flatten();
        let view = unmodified.unwrap_or_else(|| {
            let mut sources = std::mem::take(&mut self.derived.borrow_mut().sources);
            let view = evaluate(Some(&mut sources));
            // Only the existing permanents have reusable source plans.
            sources.pop();
            self.derived.borrow_mut().sources = sources;
            view
        });
        debug_assert_eq!(view, evaluate(None), "stale prospective layer view");
        view
    }

    fn compute_board(&self, sources: Option<&mut Vec<Option<Arc<SourceSeed>>>>) -> LayerBoard {
        let use_seed_summaries = sources.is_some();
        evaluate_board(self, sources, |mut evaluated| {
            let mut objects = Vec::with_capacity(evaluated.len());
            let mut restrictions = Vec::new();
            let mut control_changes = Vec::new();
            let mut player_modifications: [Vec<Modification>; 2] = Default::default();
            let mut land_plays_each_player = 0;
            let mut play_rules: [PlayerPlayRules; 2] = Default::default();
            let mut dynamic_activations = false;
            let mut static_kinds = StaticKinds::default();
            let mut arithmetic = BoardArithmeticProfile::default();
            for effect in self.state.effects.as_slice() {
                arithmetic.add_effect(&effect.modification);
            }
            let mut apply_play_static =
                |ability: &StaticAbility,
                 controller: PlayerId,
                 object_id: ObjectId,
                 public_id: crate::state::game_object::PublicId| {
                    let permissions = &mut play_rules[controller.0];
                    match ability {
                        StaticAbility::ControllerHas(grant) => {
                            player_modifications[controller.0].push((**grant).clone())
                        }
                        StaticAbility::AdditionalLandPlayEachPlayer => land_plays_each_player += 1,
                        StaticAbility::AdditionalLandPlay => permissions.extra_land_plays += 1,
                        StaticAbility::PlayUnownedExiledWithCounter(kind) => {
                            if !permissions.exile_counter_plays.contains(kind) {
                                permissions.exile_counter_plays.push(*kind)
                            }
                        }
                        StaticAbility::PlayGraveyardByPermanentType => permissions
                            .graveyard_type_sources
                            .push((object_id, public_id)),
                        StaticAbility::LookAtLibraryTop => {
                            permissions.library_top =
                                permissions.library_top.max(LibraryTopAccess::Controller)
                        }
                        StaticAbility::RevealLibraryTop => {
                            permissions.library_top = LibraryTopAccess::Public;
                        }
                        StaticAbility::OpponentsRevealHands => {
                            permissions.reveals_opponents_hands = true;
                        }
                        StaticAbility::CantCast { who, spells } => {
                            for (seat, rules) in play_rules.iter_mut().enumerate() {
                                if who.includes(controller, PlayerId(seat)) {
                                    rules.cast_prohibitions.push(CastProhibition {
                                        source: object_id,
                                        spells: spells.clone(),
                                    });
                                }
                            }
                        }
                        StaticAbility::LoyaltyAbilitiesCostAdditional(delta) => {
                            permissions.loyalty_adjustment += delta;
                        }
                        StaticAbility::CastFromHandWithoutManaCost { max_mv } => {
                            permissions.free_from_hand.push(max_mv.clone())
                        }
                        StaticAbility::OpponentsCastOnlyFromHand => {
                            play_rules[1 - controller.0].cast_only_from_hand = true
                        }
                        StaticAbility::GraveyardSpellsHaveFlashback => {
                            permissions.graveyard_flashback = true
                        }
                        StaticAbility::CastFromLibraryTop(predicate) => permissions
                            .library_spells
                            .push((object_id, predicate.clone())),
                        StaticAbility::CastSpellsAsThoughFlash(predicate) => permissions
                            .flash_spells
                            .push((object_id, predicate.clone())),
                        StaticAbility::ReuseExhaustOnceEachTurn => permissions.reuse_exhaust = true,
                        StaticAbility::CombatRule {
                            scope: StaticScope::YouControl(affected),
                            rule: CombatRule::StationWithToughnessWhenGreater,
                            condition: None,
                        } => permissions
                            .station_rules
                            .push((affected.clone(), object_id)),
                        StaticAbility::ActivatedAbilitiesCostLess { .. } => {
                            permissions.has_activated_cost_reduction = true;
                        }
                        _ => {}
                    }
                };
            let mut battlefield: [Vec<PermanentId>; 2] = Default::default();
            let mut day_night_bound = Vec::new();
            for slot in 0..evaluated.len() {
                let Some(entry) = evaluated.take_slot(slot) else {
                    objects.push(None);
                    continue;
                };
                let id = PermanentId(slot);
                let permanent = self.state.permanents[id].as_ref().unwrap();
                if entry.controller != permanent.controller && !self.is_phased_out(id) {
                    control_changes.push((id, entry.controller));
                }
                if use_seed_summaries && entry.shares_seed_details {
                    dynamic_activations |= entry.seed.has_dynamic_activations;
                    arithmetic.merge(entry.seed.arithmetic);
                } else {
                    dynamic_activations =
                        dynamic_activations || entry.view.has_dynamic_activations();
                    arithmetic.merge(BoardArithmeticProfile::of(
                        &entry.view,
                        &self.copiable_printed(permanent.object).replacement_effects,
                    ));
                }
                if !entry.view.static_abilities.is_empty() {
                    let controller = entry.controller;
                    let mut has_static = false;
                    for (_, ability) in self.functioning_battlefield_statics(
                        permanent.object,
                        &entry.view.static_abilities,
                    ) {
                        has_static = true;
                        static_kinds.note(ability);
                        if let StaticAbility::Restriction(rule) = ability {
                            restrictions.push((id, controller, rule.clone()));
                        } else {
                            apply_play_static(ability, controller, permanent.object, permanent.id);
                        }
                    }
                    if has_static {
                        battlefield[permanent.controller.0].push(id);
                    }
                }
                if (entry.view.keywords.has(Keyword::Daybound)
                    || entry.view.keywords.has(Keyword::Nightbound))
                    && !self.is_phased_out(id)
                {
                    day_night_bound.push(id);
                }
                objects.push(Some(entry.view));
            }
            let mut static_sources = StaticSources {
                battlefield,
                command: evaluated.command_static_sources,
            };
            for (controller, object) in static_sources.command_objects(None) {
                let record_id = self.state[object].id;
                for ability in self.functioning_object_statics(object) {
                    arithmetic.add_static(ability);
                    static_kinds.note(ability);
                    apply_play_static(ability, controller, object, record_id);
                }
            }
            for (_, object) in self.functioning_command_objects(None) {
                for replacement in &self.state[object].replacement_effects {
                    arithmetic.add_replacement(replacement);
                }
            }
            static_sources.order_battlefield(self);
            #[cfg(debug_assertions)]
            {
                for seat in [PlayerId(0), PlayerId(1)] {
                    let expected = self.iter_battlefield_permanents(seat).filter(|id| {
                        let object = self.live_permanent(*id).object;
                        objects[id.0]
                            .as_ref()
                            .unwrap()
                            .static_abilities
                            .iter()
                            .any(|ability| self.static_ability_functions(object, ability))
                    });
                    debug_assert!(
                        static_sources.battlefield_ids(Some(seat)).eq(expected),
                        "StaticSources differs from functioning battlefield statics for {seat:?}"
                    );
                }
                for (seat, object) in self.functioning_command_objects(None) {
                    if self.functioning_object_statics(object).next().is_some() {
                        debug_assert!(
                            static_sources.command[seat.0].contains(&object),
                            "StaticSources missed functioning command-zone static {object:?}"
                        );
                    }
                }
            }
            for permissions in &mut play_rules {
                permissions.extra_land_plays += land_plays_each_player;
            }
            arithmetic.reads.merge(evaluated.reads);
            LayerBoard {
                player_modifications,
                control_changes,
                reads: evaluated.reads,
                dynamic_activations,
                arithmetic,
                restrictions,
                static_sources,
                removes_abilities: evaluated.removes_abilities,
                has_layer_effects: evaluated.has_layer_effects,
                static_kinds,
                objects,
                play_rules,
                day_night_bound,
            }
        })
    }

    pub(super) fn reveals_opponent_hand(&self, viewer: PlayerId) -> bool {
        self.with_layer_board(|board| board.play_rules[viewer.0].reveals_opponents_hands)
    }

    /// Skip layer evaluation at instruction boundaries in games with no
    /// potential visibility grant. The board still decides which grants apply.
    pub(super) fn may_have_visibility_statics(&self) -> bool {
        let derived = self.derived.borrow();
        if derived.revisions == self.state.revisions() {
            if let Some(board) = &derived.board {
                return board.play_rules.iter().any(|p| {
                    p.library_top != LibraryTopAccess::Hidden || p.reveals_opponents_hands
                });
            }
        }
        let grants_access = |ability: &StaticAbility| match ability {
            StaticAbility::LookAtLibraryTop
            | StaticAbility::RevealLibraryTop
            | StaticAbility::OpponentsRevealHands => true,
            StaticAbility::Continuous(effect) => effect
                .modifications
                .iter()
                .any(|modification| matches!(modification, Modification::GrantStatic(_))),
            _ => false,
        };
        self.state.permanents.iter().flatten().any(|p| {
            self.state[p.object].statics.iter().any(grants_access)
        }) || [PlayerId(0), PlayerId(1)].into_iter().any(|player| {
            self.state.zones.zone_objects(ZoneType::Command, player)
                .iter().any(|&object| self.state[object].statics.iter().any(grants_access))
        }) || self.state.effects.iter().any(|effect| {
            matches!(&effect.modification, Modification::GrantStatic(ability) if grants_access(ability))
        })
    }

    pub(crate) fn library_top_access(&self) -> [LibraryTopAccess; 2] {
        self.with_layer_board(|board| {
            [PlayerId(0), PlayerId(1)].map(|owner| {
                self.visible_library_top_access(owner, board.play_rules[owner.0].library_top)
            })
        })
    }

    fn visible_library_top_access(
        &self,
        owner: PlayerId,
        access: LibraryTopAccess,
    ) -> LibraryTopAccess {
        if self
            .state
            .library_top_announcement
            .as_ref()
            .is_some_and(|announcement| {
                announcement.conceals(owner, self.state.zones.top(ZoneType::Library, owner))
            })
        {
            LibraryTopAccess::Hidden
        } else {
            access
        }
    }

    #[inline]
    pub(super) fn library_top_access_for(&self, owner: PlayerId) -> LibraryTopAccess {
        self.visible_library_top_access(
            owner,
            self.with_layer_board(|board| board.play_rules[owner.0].library_top),
        )
    }

    pub(crate) fn looks_at_library_top(&self, owner: PlayerId) -> bool {
        self.library_top_access_for(owner) != LibraryTopAccess::Hidden
    }

    pub(crate) fn sees_library_top(&self, viewer: PlayerId, owner: PlayerId) -> bool {
        match self.library_top_access_for(owner) {
            LibraryTopAccess::Public => true,
            LibraryTopAccess::Controller => self.shares_information(viewer, owner),
            LibraryTopAccess::Hidden => false,
        }
    }

    /// Begin an immutable scan; see `BoardScan`. Release builds do nothing.
    pub(crate) fn board_scan(&self) -> BoardScan<'_> {
        #[cfg(debug_assertions)]
        {
            self.layer_board();
            self.derived.borrow_mut().scans.0 += 1;
            BoardScan { game: self }
        }
        #[cfg(not(debug_assertions))]
        BoardScan {
            game: std::marker::PhantomData,
        }
    }

    /// Borrow the cached [`LayerBoard`] without atomic `Arc::clone`/`Arc::drop`
    /// on revision hits. Callers must not invoke `self.derived.borrow_mut()`
    /// (e.g., `characteristics()`, `board_scan()`, or trigger indexing) inside `f`.
    #[inline]
    pub(super) fn with_layer_board<R>(&self, f: impl FnOnce(&LayerBoard) -> R) -> R {
        let revisions = self.state.revisions();
        #[cfg(debug_assertions)]
        {
            let needs_populate_or_validate = {
                let derived = self.derived.borrow();
                derived.revisions != revisions || derived.board.is_none() || derived.scans.0 == 0
            };
            if needs_populate_or_validate {
                let _ = self.layer_board();
            }
            let derived = self.derived.borrow();
            f(derived
                .board
                .as_deref()
                .expect("layer_board populated cache"))
        }
        #[cfg(not(debug_assertions))]
        {
            {
                let derived = self.derived.borrow();
                if derived.revisions == revisions {
                    if let Some(board) = derived.board.as_deref() {
                        return f(board);
                    }
                }
            }
            let board = self.layer_board();
            f(&board)
        }
    }

    #[inline]
    pub(super) fn with_layer_view<R>(
        &self,
        id: PermanentId,
        f: impl FnOnce(&Characteristics) -> R,
    ) -> R {
        self.with_layer_board(|board| f(board.view(id)))
    }

    pub(super) fn layer_board(&self) -> Arc<LayerBoard> {
        let revisions = self.state.revisions();
        {
            let derived = self.derived.borrow();
            if derived.revisions == revisions {
                if let Some(board) = derived.board.as_ref() {
                    let board = Arc::clone(board);
                    #[cfg(debug_assertions)]
                    let should_check = derived.scans.0 == 0;
                    drop(derived);
                    #[cfg(debug_assertions)]
                    if should_check {
                        assert_eq!(*board, self.compute_board(None), "stale layer context");
                    }
                    return board;
                }
            }
        }
        let cached = self.derived.borrow_mut().at(revisions).board.clone();
        if let Some(board) = cached {
            #[cfg(debug_assertions)]
            if self.derived.borrow().scans.0 == 0 {
                assert_eq!(*board, self.compute_board(None), "stale layer context");
            }
            return board;
        }
        let mut sources = std::mem::take(&mut self.derived.borrow_mut().sources);
        let board = Arc::new(self.compute_board(Some(&mut sources)));
        self.derived.borrow_mut().sources = sources;
        debug_assert_eq!(*board, self.compute_board(None), "stale layer source plan");
        self.derived.borrow_mut().at(revisions).board = Some(board.clone());
        board
    }
    /// Commit layer 2 before subsequent instructions, triggers or choices.
    /// A change can end an effect lasting while its source is controlled.
    pub(crate) fn refresh_control(&mut self) {
        self.refresh_control_with(None, None);
    }

    pub(crate) fn refresh_control_with(
        &mut self,
        returned: Option<bool>,
        rule: Option<crate::experience::PresentationRule>,
    ) {
        loop {
            let revisions = self.state.revisions();
            #[cfg(not(debug_assertions))]
            {
                let derived = self.derived.borrow();
                if derived.revisions == revisions {
                    if let Some(board) = derived.board.as_deref() {
                        if board.control_changes.is_empty() {
                            return;
                        }
                    }
                }
            }
            let cached = self.derived.borrow_mut().at(revisions).board.clone();
            // Most games have no layer-2 instruction. When another write
            // invalidated the board, scan permanents directly before rebuilding
            // every layer solely to check control. A phased-out control source
            // conservatively falls through to `layer_board`, which handles
            // phasing accurately. Granted statics start in layer 6, after
            // control has been determined.
            if cached.is_none()
                && !self
                    .state
                    .effects
                    .iter()
                    .any(|e| e.modification == Modification::Control)
                && !self.state.permanents.iter().flatten().any(|p| {
                    p.control_differs_from_entry
                        || self.state[p.object].statics.iter().any(|ability| {
                            matches!(ability, StaticAbility::Continuous(effect)
                                if effect.modifications.contains(&Modification::Control))
                        })
                })
            {
                return;
            }
            let board = cached.unwrap_or_else(|| self.layer_board());
            if board.control_changes.is_empty() {
                return;
            }
            for &(id, controller) in &board.control_changes {
                self.commit_control_change(id, controller, returned, rule);
            }
        }
    }

    pub(super) fn layer_view(&self, id: PermanentId) -> Arc<Characteristics> {
        self.with_layer_board(|board| board.view_arc(id))
    }

    pub(super) fn colors_among_permanents(
        &self,
        player: PlayerId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> u8 {
        let scan = || {
            self.with_layer_board(|board| {
                board
                    .matching_permanents(self, player, predicate, asker)
                    .fold(0, |colors, (_, view)| colors | Color::bits(&view.colors))
            })
        };
        // A predicate can read live status (e.g. tapped) even when that
        // status doesn't invalidate the board's layered characteristics.
        if *predicate != CardPredicate::default() {
            return scan();
        }
        let revisions = self.state.revisions();
        let cached = self
            .derived
            .borrow_mut()
            .at(revisions)
            .totals
            .as_ref()
            .and_then(|totals| totals.colors[player.0]);
        if let Some(colors) = cached {
            debug_assert_eq!(colors, scan(), "stale permanent colors");
            return colors;
        }
        let colors = scan();
        self.derived.borrow_mut().totals_mut().colors[player.0] = Some(colors);
        colors
    }

    pub(super) fn activation_discount(
        &self,
        controller: PlayerId,
        predicate: &CardPredicate,
        source: ObjectId,
    ) -> u8 {
        let scan = || {
            let count =
                self.count_battlefield_matching(controller, predicate, Asker::Source(source));
            u8::try_from(count).unwrap_or(u8::MAX)
        };
        if predicate.reads_source() {
            return scan();
        }
        let revisions = self.state.revisions();
        let cached = self
            .derived
            .borrow_mut()
            .at(revisions)
            .totals
            .as_ref()
            .and_then(|totals| totals.activation_discounts.get(predicate))
            .and_then(|counts| counts[controller.0]);
        if let Some(count) = cached {
            debug_assert_eq!(count, scan(), "stale activation discount");
            return count;
        }
        let count = scan();
        self.derived
            .borrow_mut()
            .totals_mut()
            .activation_discounts
            .entry(Box::new(predicate.clone()))
            .or_default()[controller.0] = Some(count);
        count
    }

    /// One immutable board read for a whole-board consumer. In debug this
    /// validates the entire board once, rather than once per permanent.
    pub(super) fn layer_views(
        &self,
        ids: impl Iterator<Item = PermanentId>,
    ) -> impl Iterator<Item = (PermanentId, Arc<Characteristics>)> {
        let board = self.layer_board();
        ids.filter_map(move |id| {
            board
                .objects
                .get(id.0)
                .and_then(Clone::clone)
                .map(|view| (id, view))
        })
    }
    pub fn characteristics(&self, id: PermanentId) -> Arc<Characteristics> {
        let fast = self.with_layer_board(|board| {
            let raw = board.view(id);
            if !board.needs_finalization() || raw.activated_abilities.is_empty() {
                Some(board.view_arc(id))
            } else {
                None
            }
        });
        if let Some(view) = fast {
            #[cfg(debug_assertions)]
            {
                let _scan = self.board_scan();
                debug_assert_eq!(
                    view,
                    self.finalize_characteristics(id, self.layer_view(id)),
                    "characteristics fast path diverged"
                );
            }
            return view;
        }
        self.characteristics_from(id, || self.layer_view(id))
    }
    /// Read several final views at one immutable game state, preserving the
    /// caller's order. The shared raw board is validated once, and each cached
    /// finalized view still has its independent debug recomputation.
    pub(crate) fn characteristics_many<'a>(
        &'a self,
        ids: impl Iterator<Item = PermanentId> + 'a,
    ) -> impl Iterator<Item = (PermanentId, Arc<Characteristics>)> + 'a {
        let board = self.layer_board();
        let needs_finalization = board.needs_finalization();
        ids.filter_map(move |id| {
            let raw = board.objects.get(id.0).and_then(Clone::clone)?;
            let view = if !needs_finalization || raw.activated_abilities.is_empty() {
                #[cfg(debug_assertions)]
                {
                    let _scan = self.board_scan();
                    debug_assert_eq!(
                        raw,
                        self.finalize_characteristics(id, raw.clone()),
                        "characteristics_many fast path diverged"
                    );
                }
                raw
            } else {
                self.characteristics_from(id, || raw)
            };
            Some((id, view))
        })
    }
    /// Borrow `raw` directly when `board` needs no activation finalization for
    /// `player` (zero `Arc` refcount traffic); otherwise read or compute the
    /// cached finalized view.
    #[inline]
    pub(super) fn finalized_view<'a>(
        &self,
        board: &'a LayerBoard,
        player: PlayerId,
        id: PermanentId,
        raw: &'a Characteristics,
    ) -> CharacteristicsRef<'a> {
        if board.needs_finalization_for(player) && !raw.activated_abilities.is_empty() {
            CharacteristicsRef::Owned(self.characteristics_from(id, || board.view_arc(id)))
        } else {
            #[cfg(debug_assertions)]
            if !raw.activated_abilities.is_empty() {
                let _scan = self.board_scan();
                debug_assert_eq!(
                    *raw,
                    *self.finalize_characteristics(id, board.view_arc(id)),
                    "finalized_view fast path diverged"
                );
            }
            CharacteristicsRef::Borrowed(raw)
        }
    }

    fn characteristics_from(
        &self,
        id: PermanentId,
        raw: impl FnOnce() -> Arc<Characteristics>,
    ) -> Arc<Characteristics> {
        let revisions = self.state.revisions();
        let fast = {
            let derived = self.derived.borrow();
            if derived.revisions == revisions {
                Some(derived.characteristics.get(id.0).and_then(Clone::clone))
            } else {
                None
            }
        };
        let cached = match fast {
            Some(hit) => hit,
            None => self
                .derived
                .borrow_mut()
                .at(revisions)
                .characteristics
                .get(id.0)
                .and_then(Clone::clone),
        };
        if let Some(view) = cached {
            #[cfg(debug_assertions)]
            {
                let _scan = self.board_scan();
                debug_assert_eq!(
                    view,
                    self.finalize_characteristics(id, raw()),
                    "stale characteristics"
                );
            }
            return view;
        }
        let view = self.finalize_characteristics(id, raw());
        let mut derived = self.derived.borrow_mut();
        let cache = &mut derived.at(revisions).characteristics;
        cache.resize(self.state.permanents.len(), None);
        if let Some(slot) = cache.get_mut(id.0) {
            *slot = Some(view.clone());
        }
        view
    }
    fn finalize_characteristics(
        &self,
        id: PermanentId,
        mut view: Arc<Characteristics>,
    ) -> Arc<Characteristics> {
        // Only activations need finalization. Every other view is already
        // complete and can share the board's immutable allocation across reads.
        if view.activated_abilities.is_empty() {
            return view;
        }
        let Some(permanent) = self.state.permanents.get(id.0).and_then(Option::as_ref) else {
            return view;
        };
        let reduction = self.activated_cost_reduction(id, permanent.controller, &view);
        // Preserve the shared allocation when finalization would write nothing.
        if reduction == 0 && !view.has_dynamic_activations() {
            return view;
        }

        let power = view.power.clamp(0, u8::MAX.into()) as u8;
        for ability in &mut Arc::make_mut(&mut view).details_mut().activated_abilities {
            if ability.has_dynamic_mana_output() {
                let mut frame = EffectFrame::new(permanent.controller, Vec::new());
                frame.bind_source(Some(permanent.object), Some(permanent.object));
                if let Some(output) = self.current_mana_output(
                    &ability.effects[0],
                    &frame,
                    permanent.chosen.as_deref(),
                ) {
                    ability.effects[0] = output;
                }
            }
            if ability.restrictions.power_up
                && permanent.entered_this_turn(self.state.turn.turn_number)
            {
                if let Some(cost) = &self.state[permanent.object].mana_cost {
                    ability.mana_cost = ability.mana_cost.reduced_by(cost);
                }
            }
            if ability.reduce_by_source_power {
                ability.mana_cost = ability.mana_cost.reduced_generic(power);
            }
            self.price_activation(
                permanent.controller,
                &mut ability.mana_cost,
                ability.cost_reduction_per.as_ref(),
                permanent.object,
            );
            let floor = ability.mana_cost.mana_value.saturating_sub(1);
            ability.mana_cost = ability.mana_cost.reduced_generic(reduction.min(floor));
        }
        view
    }

    /// Generic mana the controller's "activated abilities of [predicate] you
    /// control cost less" statics take off each activation of `id`.
    fn activated_cost_reduction(
        &self,
        id: PermanentId,
        controller: PlayerId,
        view: &Characteristics,
    ) -> u8 {
        self.with_layer_board(|board| {
            if !board.play_rules[controller.0].has_activated_cost_reduction {
                return 0;
            }
            let mut total = 0u8;
            let mut apply = |object, ability: &StaticAbility| {
                if let StaticAbility::ActivatedAbilitiesCostLess { predicate, generic } = ability {
                    let source =
                        self.object_predicate_source(Asker::Source(object), predicate, |id| {
                            Some(board.view(id))
                        });
                    if matches_view(self, id, predicate, view, source) {
                        total = total.saturating_add(*generic);
                    }
                }
            };
            for source_id in board.static_sources.battlefield_ids(Some(controller)) {
                if let Some(source_view) = board.get(source_id) {
                    for ability in &source_view.static_abilities {
                        apply(self.live_permanent(source_id).object, ability);
                    }
                }
            }
            for (_, object) in board.static_sources.command_objects(Some(controller)) {
                for ability in self.functioning_object_statics(object) {
                    apply(object, ability);
                }
            }
            total
        })
    }
    pub(super) fn layer_state_condition(
        &self,
        condition: &Condition,
        controller: PlayerId,
        source: ObjectId,
    ) -> bool {
        debug_assert!(!matches!(
            condition,
            Condition::Compare { .. }
                | Condition::ControlsAtLeast { .. }
                | Condition::BattlefieldAtLeast { .. }
                | Condition::AllOf(_)
                | Condition::AnyOf(_)
                | Condition::Not(_)
        ));
        self.condition_holds(condition, controller, None, Some(source), None)
    }
    /// Power and toughness in the object's current zone (CR 604.3): a
    /// characteristic-defining ability applies everywhere. On the stack
    /// "you" means the spell's controller; elsewhere off the battlefield it
    /// means the owner (CR 109.5), including owned outside-game copies.
    pub fn object_pt(&self, object_id: ObjectId) -> (i32, i32) {
        if let Some(permanent) = self.state.permanent_of(object_id) {
            return self.with_layer_view(permanent, Characteristics::pt);
        }
        // An outside-game card is allocated but in no zone.
        let object = self
            .state
            .object(object_id)
            .unwrap_or_else(|_| self.state.entry_object(object_id));
        let printed = (object.power.unwrap_or(0), object.toughness.unwrap_or(0));
        let Some((power, toughness)) = object.pt_cda().filter(|_| {
            self.object_ability_functions(
                object_id,
                crate::flow::functioning_abilities::FunctionZones::AllZones,
            )
        }) else {
            return printed;
        };
        let controller = self
            .spell_on_stack(object_id)
            .map(|spell| spell.controller)
            .unwrap_or(object.owner);
        (
            power.map_or(printed.0, |v| {
                self.off_battlefield_layer_value(v, object, controller)
            }),
            toughness.map_or(printed.1, |v| {
                self.off_battlefield_layer_value(v, object, controller)
            }),
        )
    }

    /// Contextual predicates must read CDA power rather than a printed star's
    /// placeholder. Layer computation itself uses its explicit board context.
    pub(crate) fn object_matches_predicate(
        &self,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        if let Some(id) = self.state.permanent_of(object) {
            return self.permanent_matches_predicate(id, predicate, asker);
        }
        self.with_predicate_source(asker, predicate, |source| {
            let matches =
                self.off_battlefield_matcher(predicate, source, |id| self.object_pt(id).0);
            matches(object)
        })
    }

    /// Supply the source's effective name and entry choice for this appearance.
    /// Layer computation supplies its current view instead of reading the final board.
    pub(super) fn object_predicate_source<'a>(
        &'a self,
        asker: Asker<'a>,
        predicate: &CardPredicate,
        view: impl FnOnce(PermanentId) -> Option<&'a Characteristics>,
    ) -> Option<PredicateSource<'a>> {
        if !predicate.reads_source() {
            return None;
        }
        if let Asker::PendingSpell(face) = asker {
            return Some(PredicateSource {
                name: &face.name,
                chosen: None,
                has_exiled_name: None,
            });
        }
        let object = asker.object()?;
        let permanent = self.state.permanent_of(object);
        let name = permanent
            .and_then(view)
            .map(|view| view.name.as_str())
            .or_else(|| {
                self.object_lki(object)
                    .map(|lki| lki.battlefield.name.as_str())
            })
            .unwrap_or_else(|| self.state.source_base(object).1.name.as_str());
        let entry_choice = || permanent.and_then(|id| self.live_permanent(id).chosen.as_deref());
        let chosen = match asker {
            Asker::Entering(_, chosen) => Some(chosen),
            Asker::Frame(frame) => frame.chosen_value.as_deref().or_else(entry_choice),
            _ => entry_choice(),
        };
        Some(PredicateSource {
            name,
            chosen,
            has_exiled_name: None,
        })
    }

    /// Keep the live source's layer view borrowed for this match. The lookup
    /// runs only when the predicate needs it, outside partial layer evaluation.
    pub(super) fn with_predicate_source(
        &self,
        asker: Asker<'_>,
        predicate: &CardPredicate,
        matches: impl FnOnce(Option<PredicateSource<'_>>) -> bool,
    ) -> bool {
        let mut view = None;
        let source = self.object_predicate_source(asker, predicate, |id| {
            Some(view.insert(self.layer_view(id)))
        });
        // CR 607.2a reads exiled cards. Tokens cease to exist once out of play.
        let has_exiled_name = |name: &str| {
            let linked = match asker {
                Asker::Linked(linked) => Some(linked),
                Asker::Frame(frame) => self.linked_ability_source(frame),
                _ => None,
            };
            linked.is_some_and(|linked| {
                self.state.exiled_with(linked).any(|object| {
                    self.state.card_of(object).is_some() && self.state[object].name == name
                })
            })
        };
        matches(source.map(|source| PredicateSource {
            has_exiled_name: Some(&has_exiled_name),
            ..source
        }))
    }

    fn graveyard_arrival(&self, object: ObjectId, reads_arrival: bool) -> GraveyardArrival {
        if reads_arrival && self.state.zones.zone_of(object) == Some(ZoneType::Graveyard) {
            GraveyardArrival {
                from_battlefield_this_turn: self.state.turn.in_graveyard_from_battlefield(object),
                put_into_graveyard_this_turn: self.state.turn.in_graveyard_this_turn(object),
            }
        } else {
            GraveyardArrival::default()
        }
    }

    /// Inspect the predicate once per scan. Each matching attempt reads that card's
    /// values, with CDA power supplied by the caller's current layer.
    pub(super) fn off_battlefield_matcher<'a>(
        &'a self,
        predicate: &'a CardPredicate,
        source: Option<PredicateSource<'a>>,
        power: impl Fn(ObjectId) -> i32 + 'a,
    ) -> impl Fn(ObjectId) -> bool + 'a {
        let reads_mana_value = predicate.reads_mana_value();
        let reads_power = predicate.reads_power();
        let reads_arrival = predicate.reads_graveyard_arrival();
        move |id| {
            let object = &self.state[id];
            predicate.matches_printing_with_source(
                object,
                object.kind(),
                if reads_mana_value {
                    self.object_mana_value(id)
                } else {
                    0
                },
                if reads_power { power(id) } else { 0 },
                self.graveyard_arrival(id, reads_arrival),
                source,
            )
        }
    }

    pub(super) fn exhaust_reuse_available(&self, player: PlayerId) -> bool {
        self.active_player() == player
            && self.state.turn.history[player.0].exhaust_abilities_activated == 0
            && self.with_layer_board(|board| board.play_rules[player.0].reuse_exhaust)
    }

    /// Read the amount assigned without changing the creature's own power.
    fn station_power(&self, board: &LayerBoard, id: PermanentId) -> i32 {
        let view = board.view(id);
        let controller = self.live_permanent(id).controller;
        self.power_or_toughness(board, controller, view.pt(), |predicate, source| {
            let source = self.object_predicate_source(Asker::Source(source), predicate, |id| {
                Some(board.view(id))
            });
            matches_view(self, id, predicate, view, source)
        })
    }

    fn power_or_toughness(
        &self,
        board: &LayerBoard,
        controller: PlayerId,
        (power, toughness): (i32, i32),
        matches: impl Fn(&CardPredicate, ObjectId) -> bool,
    ) -> i32 {
        if toughness > power
            && board.play_rules[controller.0]
                .station_rules
                .iter()
                .any(|(predicate, source)| matches(predicate, *source))
        {
            toughness
        } else {
            power.max(0)
        }
    }

    /// Station reads the paid creature as it is or last existed (CR 608.2h),
    /// with the statics that are functioning when the amount is read.
    pub(super) fn station_amount(&self, object: ObjectId) -> i32 {
        self.with_layer_board(|board| {
            if let Some(id) = self.state.permanent_of(object) {
                return self.station_power(board, id);
            }
            self.object_lki(object).map_or(0, |lki| {
                self.power_or_toughness(
                    board,
                    lki.controller,
                    (lki.power, lki.toughness),
                    |predicate, source| {
                        let source =
                            self.object_predicate_source(Asker::Source(source), predicate, |id| {
                                Some(board.view(id))
                            });
                        super::layers::matches_departure(
                            lki,
                            predicate,
                            source,
                            self.state.turn.turn_number,
                        )
                    },
                )
            })
        })
    }

    pub(super) fn lki_matches_predicate(
        &self,
        lki: &crate::state::game_object::ObjectLki,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        self.with_predicate_source(asker, predicate, |source| {
            super::layers::matches_departure(lki, predicate, source, self.state.turn.turn_number)
        })
    }

    /// A recorded event can still ask what its departed card was. Read the
    /// retained base and LKI independently of the object's later appearances.
    pub(super) fn recorded_object_matches_predicate(
        &self,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        if self.state.live(object).is_some() {
            return self.object_matches_predicate(object, predicate, asker);
        }
        if let Some(lki) = self.object_lki(object) {
            return self.lki_matches_predicate(lki, predicate, asker);
        }
        self.printing_matches_predicate(object, predicate, asker)
    }

    pub(crate) fn printing_matches_predicate(
        &self,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        let (_, printing) = self
            .state
            .objects
            .retained_base(object)
            .expect("retained printing");
        let (_, owner, kind) = self
            .state
            .objects
            .provenance(object)
            .expect("recorded provenance");
        let power = if predicate.reads_power() {
            self.printed_power(printing, owner)
        } else {
            0
        };
        self.with_predicate_source(asker, predicate, |source| {
            predicate.matches_printing_with_source(
                printing,
                kind,
                printing
                    .mana_cost
                    .as_ref()
                    .map_or(0, |cost| cost.mana_value),
                power,
                GraveyardArrival::default(),
                source,
            )
        })
    }

    /// A cast this turn asks what was cast. A departed Adventure still
    /// matches as the inset spell recorded at cast time.
    pub(super) fn recorded_cast_matches_predicate(
        &self,
        cast: RecordedCast,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        self.recorded_spell_matches_predicate(cast.object, cast.profile, predicate, asker)
    }

    /// A departed spell uses the profile of that exact stack incarnation.
    pub(super) fn spell_matches_predicate(
        &self,
        object: ObjectId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        let profile = self
            .state
            .spell_lki
            .get(&object)
            .map_or(SpellProfile::Front, |spell| spell.profile);
        self.recorded_spell_matches_predicate(object, profile, predicate, asker)
    }

    /// The printed spell `object` was cast as (front face, inset Adventure or
    /// Omen, or back face) from its retained base.
    pub(crate) fn recorded_spell_printing(
        &self,
        object: ObjectId,
        profile: SpellProfile,
    ) -> &crate::state::card::PrintedCharacteristics {
        let (definition, printing) = self.state.source_base(object);
        crate::cards::content_pack::default_content_pack()
            .recorded_spell(definition, printing, profile)
    }

    fn recorded_spell_matches_predicate(
        &self,
        object: ObjectId,
        profile: SpellProfile,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        if profile.is_front() || self.state.live(object).is_some() {
            return self.recorded_object_matches_predicate(object, predicate, asker);
        }
        let (_, _, kind) = self
            .state
            .objects
            .provenance(object)
            .expect("recorded provenance");
        let spell = self.recorded_spell_printing(object, profile);
        self.with_predicate_source(asker, predicate, |source| {
            predicate.matches_printed_spell(spell, kind, source)
        })
    }

    fn creature_count(&self, controller: PlayerId) -> usize {
        self.with_layer_board(|board| {
            self.iter_battlefield_permanents(controller)
                .filter(|&id| board.view(id).is_creature())
                .count()
        })
    }

    /// Power as printed, with a characteristic-defining ability evaluated
    /// for `you` (CR 604.3) instead of the printed star's placeholder.
    pub(super) fn printed_power(&self, printing: &PrintedCharacteristics, you: PlayerId) -> i32 {
        printing.pt_cda().and_then(|(power, _)| power).map_or_else(
            || printing.power.unwrap_or(0),
            |value| self.off_battlefield_layer_value(value, printing, you),
        )
    }

    /// A static amount read for a card off the battlefield, whose own
    /// characteristic-defining ability applies in every zone (CR 604.3).
    /// `printing` is the affected object; amounts with no reading here
    /// resolve as `controller`'s.
    fn off_battlefield_layer_value(
        &self,
        value: &EffectValue,
        printing: &PrintedCharacteristics,
        controller: PlayerId,
    ) -> i32 {
        // A retained printing has no bound asking appearance.
        let asker = Asker::SourceNotKept;
        let read = |value| self.off_battlefield_layer_value(value, printing, controller);
        match value {
            EffectValue::Fixed(n) => *n,
            EffectValue::Scaled {
                factor,
                divisor,
                value,
            } => EffectValue::scale(read(value), *factor, *divisor),
            EffectValue::Sum(values) => values.iter().map(read).sum(),
            EffectValue::Min(values) => values.iter().map(read).min().unwrap_or(0),
            EffectValue::Property {
                of,
                property,
                aggregate,
            } if **of == ObjectSelector::Affected => {
                aggregate.properties(std::iter::once(printed_property(printing, *property)))
            }
            // Off the battlefield the source has no counters or board view.
            EffectValue::Property { of, .. } if **of == ObjectSelector::This => 0,
            EffectValue::Property {
                of,
                property,
                aggregate,
            } => match (each_you_control(of), property, aggregate) {
                (Some(predicate), ObjectProperty::Colors, Aggregate::Distinct) => {
                    self.colors_among_permanents(controller, predicate, asker)
                        .count_ones() as i32
                }
                (Some(predicate), property, aggregate) => self.with_layer_board(|board| {
                    aggregate.properties(
                        board
                            .matching_permanents(self, controller, predicate, asker)
                            .map(|(id, view)| self.permanent_property(id, *property, || view)),
                    )
                }),
                (None, ..) => self.controller_value(value, controller),
            },
            EffectValue::Objects {
                of,
                predicate: None,
                in_zone: None,
            } if let Some(predicate) = each_you_control(of) => {
                self.count_battlefield_matching(controller, predicate, asker) as i32
            }
            EffectValue::Objects {
                of,
                predicate: None,
                in_zone: None,
            } if let ObjectSelector::ZoneMatching {
                zone: ZoneType::Graveyard,
                owner,
                predicate,
                except: None,
            } = of.as_ref() =>
            {
                [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .filter(|&player| owner.includes(controller, player))
                    .map(|player| self.count_graveyard_matching(player, predicate, asker))
                    .sum::<usize>() as i32
            }
            value => self.controller_value(value, controller),
        }
    }

    pub(crate) fn spell_keywords(&self, object: ObjectId, controller: PlayerId) -> Keywords {
        let mut keywords = self.state[object].keywords;
        // Mana spent on the spell can give it a keyword (CR 106.6).
        if let Some(spell) = self.spell_on_stack(object) {
            keywords = keywords.union(spell.spent.keywords_gained());
        }
        if !self.layer_board().static_kinds.spell_keyword_grant {
            return keywords;
        }
        self.for_each_functioning_static(Some(controller), |source, ability| {
            if let StaticAbility::KeywordGrant(grant) = ability {
                if let StaticScope::SpellsYouControl(predicate) = &grant.scope {
                    if self.object_matches_predicate(
                        object,
                        predicate,
                        Asker::Source(source.object),
                    ) && grant
                        .condition
                        .as_ref()
                        .is_none_or(|c| self.check_static_condition(c, controller))
                    {
                        keywords = keywords.union(grant.keywords);
                    }
                }
            }
        });
        keywords
    }
    pub(crate) fn static_scope_applies(
        &self,
        scope: &StaticScope,
        source: PermanentId,
        controller: PlayerId,
        target: PermanentId,
    ) -> bool {
        let Some(permanent) = self.state.permanents[target].as_ref() else {
            return false;
        };
        super::layers::matches_static_scope(
            scope,
            Some(source),
            controller,
            self.attached_permanent(source),
            target,
            permanent.controller,
            |predicate| {
                self.permanent_matches_predicate(
                    target,
                    predicate,
                    Asker::Source(self.live_permanent(source).object),
                )
            },
        )
    }

    /// Read a permanent while it remains on the battlefield, or from its last
    /// known information after departure (CR 608.2h).
    pub(crate) fn with_permanent_or_lki<T>(
        &self,
        id: PermanentId,
        live: impl FnOnce(&crate::state::permanent::Permanent) -> T,
        departed: impl FnOnce(&crate::state::game_object::ObjectLki) -> T,
    ) -> Option<T> {
        match self.state.permanents[id].as_ref() {
            Some(permanent) => Some(live(permanent)),
            None => self.departed_permanent_lki(id).map(departed),
        }
    }

    /// The permanent's current controller, or its last known controller after departure.
    pub(crate) fn last_known_controller(&self, id: PermanentId) -> Option<PlayerId> {
        self.with_permanent_or_lki(id, |p| p.controller, |lki| lki.controller)
    }

    /// Whether the permanent is attacking or blocking (CR 506.4).
    pub(crate) fn permanent_in_combat(&self, permanent_id: PermanentId) -> bool {
        self.state.permanents[permanent_id]
            .as_ref()
            .is_some_and(|permanent| permanent.attacking)
            || self.state.combat.as_ref().is_some_and(|combat| {
                combat
                    .attacker_to_blockers
                    .values()
                    .any(|blockers| blockers.contains(&permanent_id))
            })
    }

    /// The permanent an Aura or Equipment is attached to, if that exact
    /// object is still on the battlefield.
    pub(crate) fn attached_permanent(&self, source: PermanentId) -> Option<PermanentId> {
        let attached = self.state.permanents[source].as_ref()?.attached_to?;
        self.lookup_current_permanent(attached).ok()
    }

    /// The attached permanent, if it is still a creature.
    pub(crate) fn attached_creature(&self, source: PermanentId) -> Option<PermanentId> {
        self.attached_permanent(source)
            .filter(|&creature| self.with_layer_view(creature, Characteristics::is_creature))
    }

    /// The power of the creature `source` is attached to, at least 0; 0 when
    /// it is attached to no creature (`EffectValue::AttachedCreaturePower`).
    pub(crate) fn attached_creature_power(&self, source: PermanentId) -> i32 {
        self.attached_creature(source).map_or(0, |creature| {
            self.with_layer_view(creature, |v| v.power.max(0))
        })
    }

    /// `value` as a static ability of `source` reads it: values relative to
    /// that permanent, else as its controller's quantity.
    pub(crate) fn static_value(
        &self,
        value: &EffectValue,
        source: PermanentId,
        controller: PlayerId,
    ) -> i32 {
        match value {
            EffectValue::AttachedCreaturePower => self.attached_creature_power(source),
            value => self.controller_value(value, controller),
        }
    }

    pub(super) fn blocker_requirements(&self, board: &LayerBoard, target: PermanentId) -> usize {
        self.restriction_sources(board, target, Restriction::BlocksEachCombat)
            .count()
    }

    pub(crate) fn has_restriction(&self, target: PermanentId, kind: Restriction) -> bool {
        if self.with_layer_board(|board| !board.restrictions.iter().any(|(_, _, r)| r.kind == kind))
        {
            return false;
        }
        self.restriction_sources(&self.layer_board(), target, kind)
            .next()
            .is_some()
    }

    pub(crate) fn external_restriction_sources(
        &self,
        target: PermanentId,
        kind: Restriction,
    ) -> Vec<PermanentId> {
        if self.with_layer_board(|board| !board.restrictions.iter().any(|(_, _, r)| r.kind == kind))
        {
            return Vec::new();
        }
        self.restriction_sources(&self.layer_board(), target, kind)
            .filter(|source| *source != target)
            .collect()
    }

    pub(super) fn restriction_sources<'a>(
        &'a self,
        board: &'a LayerBoard,
        target: PermanentId,
        kind: Restriction,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        board
            .restrictions
            .iter()
            .filter_map(move |(source, controller, rule)| {
                (rule.kind == kind
                    && rule.unless.as_ref().is_none_or(|condition| {
                        !self.check_static_condition(condition, *controller)
                    })
                    && self.static_scope_applies(&rule.scope, *source, *controller, target))
                .then_some(*source)
            })
    }

    /// Static prohibitions follow the source's current name in its zone.
    pub(super) fn nonmana_activation_prohibited(&self, player: PlayerId, object: ObjectId) -> bool {
        self.nonmana_priority_locked(player) || self.nonmana_source_prohibited(object)
    }

    /// The source-specific half of `nonmana_activation_prohibited`, for
    /// offer scans that answer the player-wide lock once.
    pub(super) fn nonmana_source_prohibited(&self, object: ObjectId) -> bool {
        if let Some(id) = self.state.permanent_of(object) {
            return self.has_restriction(id, Restriction::CantActivateNonmanaAbilities);
        }
        self.layer_board().restrictions.iter().any(|(source, controller, rule)| {
            rule.kind == Restriction::CantActivateNonmanaAbilities &&
            rule.unless.as_ref().is_none_or(|c| !self.check_static_condition(c, *controller)) &&
            matches!(&rule.scope, StaticScope::All(p) if self.object_matches_predicate(object, p, Asker::Source(self.live_permanent(*source).object)))
        })
    }

    /// "attacks each combat if able" (CR 508.1d): the declaration offers it
    /// no choice to stay home.
    pub(crate) fn must_attack(&self, attacker: PermanentId) -> bool {
        self.has_restriction(attacker, Restriction::AttacksEachCombat)
    }

    pub(crate) fn greatest_shared_creature_type(&self, controller: PlayerId) -> usize {
        // A creature with all creature types shares each listed one.
        self.with_layer_board(|board| {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut all = 0;
            for id in self.iter_battlefield_permanents(controller) {
                match &board.view(id).creature_types {
                    CreatureTypes::All => all += 1,
                    CreatureTypes::Listed(listed) => {
                        for creature_type in listed {
                            *counts.entry(creature_type.clone()).or_default() += 1;
                        }
                    }
                }
            }
            counts.into_values().max().unwrap_or(0) + all
        })
    }
    /// Instant timing for `player` casting `card`: printed instant or flash,
    /// or a conditional "as though it had flash" that currently holds.
    pub(crate) fn has_instant_timing(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: crate::flow::game::CastChoices,
    ) -> bool {
        let granted_flash = cast.grant(self, object).is_some_and(|grant| grant.flash);
        let spell = cast.spell(&self.state[object]);
        cast.flash_surcharge
            || granted_flash
            || spell.is_instant_speed()
            || (!self.with_layer_board(|board| board.play_rules[player.0].flash_spells.is_empty())
                && self.layer_board().play_rules[player.0]
                    .flash_spells
                    .iter()
                    .any(|(source, predicate)| {
                        cast.matches_spell(self, object, predicate, Asker::Source(*source))
                    }))
            || (spell.types.is_creature() && self.has_next_creature_cast_flash(player))
            || spell.flash_if().is_some_and(|condition| {
                self.object_ability_functions(
                    object,
                    crate::flow::functioning_abilities::FunctionZones::Casting,
                ) && self.check_static_condition(condition, player)
            })
    }

    /// Answer a game-state condition for `controller` ("you"): statics and
    /// `ActiveIf`. Resolution-only and source questions have no frame or
    /// source here and answer false; definition checks keep them out of
    /// these contexts.
    pub(crate) fn check_static_condition(
        &self,
        condition: &Condition,
        controller: PlayerId,
    ) -> bool {
        debug_assert!(
            !condition.is_resolution_only() && !condition.reads_source(),
            "resolution-only or source condition outside Effect::If: {condition:?}"
        );
        self.condition_holds(condition, controller, None, None, None)
    }

    /// Answer an intervening "if" (CR 603.4) of the ability of the exact
    /// battlefield object `source`, as its event occurs and as it resolves.
    /// `triggering` is the permanent whose event fired it.
    pub(crate) fn check_intervening_if(
        &self,
        condition: &Condition,
        controller: PlayerId,
        source: ObjectId,
        triggering: Option<Target>,
    ) -> bool {
        debug_assert!(
            !condition.is_resolution_only(),
            "resolution-only condition outside Effect::If: {condition:?}"
        );
        self.condition_holds(condition, controller, None, Some(source), triggering)
    }

    /// Answer `condition` for `controller`, reading `frame` for the
    /// resolution-only questions (CR 608.2c).
    pub(crate) fn check_condition(
        &self,
        condition: &Condition,
        controller: PlayerId,
        frame: Option<&EffectFrame>,
    ) -> bool {
        self.condition_holds(
            condition,
            controller,
            frame,
            frame.and_then(|frame| frame.source_ref()),
            frame.and_then(|frame| frame.context),
        )
    }

    /// The source questions read `source`, the ability's exact object, which
    /// answers nothing once it has left the battlefield; the triggering
    /// questions read `triggering`, as it is or last existed.
    pub(crate) fn condition_holds(
        &self,
        condition: &Condition,
        controller: PlayerId,
        frame: Option<&EffectFrame>,
        source: Option<ObjectId>,
        triggering: Option<Target>,
    ) -> bool {
        let source_id = || source.and_then(|source| self.lookup_current_permanent(source).ok());
        let source_permanent = || source_id().and_then(|id| self.state.permanents[id].as_ref());
        let asker = frame
            .filter(|frame| frame.source().is_some())
            .map_or_else(|| Asker::if_present(source), Asker::Frame);
        match condition {
            Condition::OwnsMeldPair { partner } => source.is_some_and(|object| {
                self.meld_partners(controller, object, partner)
                    .next()
                    .is_some()
            }),
            Condition::AtMostHalfStartingLife => {
                let player = &self.state.players[controller.0];
                player.life <= player.starting_life / 2
            }
            Condition::Compare { left, op, right } => {
                let context;
                let frame = match frame {
                    Some(frame) => frame,
                    None => {
                        context = EffectFrame {
                            source_identity: crate::state::game_object::AbilitySource::optional(
                                source, source,
                            ),
                            context: triggering,
                            ..EffectFrame::new(controller, Vec::new())
                        };
                        &context
                    }
                };
                op.test(
                    self.effect_value(left, frame),
                    self.effect_value(right, frame),
                )
            }
            Condition::Always => true,
            Condition::DuringCombat => {
                self.state.turn.current_phase_kind() == crate::flow::turn::PhaseKind::Combat
            }
            Condition::YourTurn => self.active_player() == controller,
            Condition::DayNight(when) => self.state.turn.day_night == Some(*when),
            Condition::GraveyardAtLeast { count, predicate } => {
                self.count_graveyard_matching(controller, predicate, asker) >= *count
            }
            Condition::AnyGraveyardAtLeast { count } => [PlayerId(0), PlayerId(1)]
                .into_iter()
                .any(|player| self.state.zones.size(ZoneType::Graveyard, player) >= *count),
            Condition::ControlsAtLeast {
                count,
                predicate,
                distinct_names,
            } => self.with_layer_board(|board| {
                let matching = board.matching_permanents(self, controller, predicate, asker);
                controlled_threshold(matching, *count, *distinct_names, |(_, view)| {
                    view.name.as_str()
                })
            }),
            Condition::OpponentControlsMoreCreatures => {
                self.creature_count(PlayerId(1 - controller.0)) > self.creature_count(controller)
            }
            Condition::BattlefieldAtLeast { count, predicate } => self.with_layer_board(|board| {
                [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .flat_map(|player| board.matching_permanents(self, player, predicate, asker))
                    .take(*count)
                    .count()
                    == *count
            }),
            Condition::ControlsUnownedAtLeast { count } => {
                self.iter_battlefield_permanents(controller)
                    .filter(|&id| {
                        self.state.permanents[id].as_ref().is_some_and(|permanent| {
                            self.state[permanent.object].owner != controller
                        })
                    })
                    .take(*count)
                    .count()
                    == *count
            }
            Condition::OpponentHasMoreCardsInHand => {
                self.state
                    .zones
                    .size(ZoneType::Hand, PlayerId(1 - controller.0))
                    > self.state.zones.size(ZoneType::Hand, controller)
            }
            Condition::CardsInHandAtLeast { count } => {
                self.state.zones.size(ZoneType::Hand, controller) >= *count
            }
            Condition::LifeAtLeast { amount } => self.state.players[controller.0].life >= *amount,
            Condition::UnspentManaAtLeast { count } => {
                u32::from(self.pooled_mana(controller).total()) >= *count
            }
            Condition::AttackedThisTurn => self.state.turn.history[controller.0].attacked,
            Condition::CastThisTurn(predicate) => self.state.turn.casts.this_turn[controller.0]
                .iter()
                .any(|&cast| self.recorded_cast_matches_predicate(cast, predicate, asker)),
            Condition::LandEnteredThisTurn => self.state.turn.history[controller.0].land_entered,
            Condition::PermanentLeftThisTurn { who, nonland } => {
                self.state
                    .turn
                    .any_history(*who, controller, HistoryTurn::ThisTurn, |history| {
                        if *nonland {
                            history.nonland_permanents_left > 0
                        } else {
                            history.permanents_left > 0
                        }
                    })
            }
            Condition::WarpedThisTurn { who } => {
                self.state
                    .turn
                    .any_history(*who, controller, HistoryTurn::ThisTurn, |history| {
                        history.warped_this_turn
                    })
            }
            Condition::BentAllFourThisTurn => self.state.turn.history[controller.0].bent == 0b1111,
            Condition::PerformedThisTurn { who, any_of } => {
                self.state
                    .turn
                    .any_history(*who, controller, HistoryTurn::ThisTurn, |history| {
                        any_of.iter().any(|action| history.performed(*action))
                    })
            }
            Condition::DealtNoncombatDamage { who, turn } => {
                self.state
                    .turn
                    .any_history(*who, controller, *turn, |history| {
                        history.noncombat_damage_taken > 0
                    })
            }
            Condition::SourceDealtCombatDamage => {
                source_permanent().is_some_and(|permanent| permanent.damage_history.dealt_combat())
            }
            Condition::AllOf(conditions) => conditions.iter().all(|condition| {
                self.condition_holds(condition, controller, frame, source, triggering)
            }),
            Condition::AnyOf(conditions) => conditions.iter().any(|condition| {
                self.condition_holds(condition, controller, frame, source, triggering)
            }),
            Condition::Not(condition) => {
                !self.condition_holds(condition, controller, frame, source, triggering)
            }
            Condition::CastFrom { zone, owner } => source
                .and_then(|object| self.spell_on_stack(object))
                .is_some_and(|spell| {
                    self.state[spell.object].is_card()
                        && spell.controller == controller
                        && self.cast_from_matches(
                            spell.object,
                            controller,
                            spell.cast_from,
                            *zone,
                            *owner,
                        )
                }),
            Condition::Kicked => frame.map_or_else(
                || {
                    source
                        .and_then(|object| self.state.spell_entry(object))
                        .is_some_and(|entry| entry.kicked)
                },
                |frame| frame.kicked,
            ),
            Condition::TargetMatches(predicate) => frame
                .and_then(EffectFrame::primary_target)
                .is_some_and(|target| match target {
                    Target::Permanent(id) => self
                        .with_permanent_or_lki(
                            id,
                            |_| self.permanent_matches_predicate(id, predicate, asker),
                            |lki| self.lki_matches_predicate(lki, predicate, asker),
                        )
                        .unwrap_or(false),
                    _ => false,
                }),
            // A departed source answers from its last known information
            // (CR 603.10a; Nine-Lives Familiar's intervening-if).
            Condition::SourceCountersAtLeast { kind, count } => source_permanent()
                .map(|permanent| permanent.counter_count(*kind))
                .or_else(|| {
                    source
                        .and_then(|object| self.object_lki(object))
                        .map(|lki| lki.counters.get(*kind))
                })
                .is_some_and(|n| n >= *count),
            Condition::AttachedMatches(predicate) => source_id()
                .and_then(|id| self.attached_permanent(id))
                .is_some_and(|id| self.permanent_matches_predicate(id, predicate, asker)),
            Condition::SourceMatches(predicate) => asker.object().is_some_and(|object| {
                self.recorded_object_matches_predicate(object, predicate, asker)
            }),
            Condition::SourceUnprepared => {
                source_permanent().is_some_and(|p| self.prepared_copy(p.object).is_none())
            }
            Condition::SourceTapped => source_permanent()
                .map(|permanent| permanent.tapped)
                .or_else(|| {
                    source
                        .and_then(|object| self.object_lki(object))
                        .map(|lki| lki.battlefield.tapped)
                })
                .unwrap_or(false),
            Condition::SourceSaddled => source_id().is_some_and(|id| {
                self.permanent_has_modification(id, &crate::state::effect::Modification::Saddled)
            }),
            Condition::TriggeringHadCounters => matches!(triggering, Some(Target::Permanent(id))
                if self.with_permanent_or_lki(
                    id,
                    |permanent| permanent.has_counters(),
                    |lki| !lki.counters.is_empty(),
                ).unwrap_or(false)),
            Condition::TriggeringMatches(predicate) => {
                matches!(triggering, Some(Target::Permanent(id))
                if self.with_permanent_or_lki(
                    id,
                    |_| self.permanent_matches_predicate(id, predicate, asker),
                    |lki| self.lki_matches_predicate(lki, predicate, asker),
                ).unwrap_or(false))
            }
            Condition::Moved => frame.is_some_and(|frame| !frame.moved.is_empty()),
            Condition::AttachedCountersAtLeast { kind, count } => frame
                .and_then(|frame| self.frame_attached(frame))
                .and_then(|id| self.state.permanents[id].as_ref())
                .is_some_and(|permanent| permanent.counter_count(*kind) >= *count),
            Condition::TargetControlledByYou => {
                let Some(Target::Permanent(permanent_id)) =
                    frame.and_then(EffectFrame::primary_target)
                else {
                    return false;
                };
                self.last_known_controller(permanent_id) == Some(controller)
            }
            Condition::CardsThisWayMatch(predicate) => frame.is_some_and(|frame| {
                frame
                    .this_way
                    .iter()
                    .any(|object| self.recorded_object_matches_predicate(*object, predicate, asker))
            }),
            Condition::ObjectsShareColor { of } => frame.is_some_and(|frame| {
                // Multiple target clauses can name the same object.
                let mut first = [None; Color::COLORS.len()];
                self.select(of, frame).into_iter().any(|object| {
                    let colors = self.state.permanent_of(object).map_or_else(
                        || self.state[object].color_bits(),
                        |permanent| Color::bits(&self.layer_view(permanent).colors),
                    );
                    first.iter_mut().zip(Color::COLORS).any(|(seen, color)| {
                        colors & color.bit() != 0 && *seen.get_or_insert(object) != object
                    })
                })
            }),
            Condition::TriggeringSpellMatches(predicate) => matches!(
                triggering,
                Some(Target::StackSpell(object_id)) if self.spell_matches_predicate(object_id, predicate, asker)
            ),
            Condition::TargetCardExiled(predicate) => {
                let Some(Target::GraveyardCard(object)) =
                    frame.and_then(EffectFrame::primary_target)
                else {
                    return false;
                };
                // CR 400.7j: the exiled object the targeted card became.
                self.state.zones.successor(object).is_some_and(|exiled| {
                    self.state.zones.zone_of(exiled) == Some(ZoneType::Exile)
                        && self.object_matches_predicate(exiled, predicate, asker)
                })
            }
            Condition::TargetDealtDamageThisTurn => {
                let Some(Target::Permanent(permanent_id)) =
                    frame.and_then(EffectFrame::primary_target)
                else {
                    return false;
                };
                // A departed target answers from its last known information.
                self.with_permanent_or_lki(
                    permanent_id,
                    |permanent| permanent.damage_history.taken_this_turn(),
                    |lki| lki.dealt_damage_this_turn,
                )
                .unwrap_or(false)
            }
        }
    }

    pub(crate) fn permanent_is_battlefield_creature(&self, id: PermanentId) -> bool {
        self.with_layer_view(id, Characteristics::is_creature)
    }
    pub(super) fn cast_from_matches(
        &self,
        object: ObjectId,
        controller: PlayerId,
        from: ZoneType,
        required: Option<ZoneType>,
        owner: Option<crate::state::ability::Actor>,
    ) -> bool {
        required.is_none_or(|zone| zone == from)
            && owner
                .is_none_or(|who| who.includes(controller, self.state.entry_object(object).owner))
    }

    pub(crate) fn permanent_matches_predicate(
        &self,
        id: PermanentId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> bool {
        self.with_layer_board(|board| {
            let source = self.object_predicate_source(asker, predicate, |id| Some(board.view(id)));
            matches_view(self, id, predicate, board.view(id), source)
        })
    }

    /// Whether an ability's "tap [its grantor]" cost can be paid: the
    /// granting permanent is untapped. Summoning sickness doesn't matter
    /// (CR 302.6). True for an ability without that cost.
    pub(crate) fn can_tap_grantor(&self, ability: &ActivatedAbilityDefinition) -> bool {
        !ability.taps_grantor()
            || ability
                .granted_by
                .and_then(|grant| self.state.permanent_of(grant.grantor))
                .and_then(|id| self.state.permanents[id].as_ref())
                .is_some_and(|grantor| !grantor.tapped)
    }

    /// Whether the permanent can pay a {T} cost or attack (CR 302.6): it is
    /// untapped, and a creature under its controller's control since the
    /// turn began or with haste, as its characteristics report it. A
    /// temporary grant must not erase the restriction that applies again when
    /// the grant expires (CR 702.10).
    pub(crate) fn permanent_can_tap(&self, permanent_id: PermanentId) -> bool {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return false;
        };
        if permanent.tapped {
            return false;
        }
        !permanent.summoning_sick
            || !self.with_layer_view(
                permanent_id,
                Characteristics::restricted_by_summoning_sickness,
            )
    }

    /// Lethal-damage check (CR 704.5g) against the permanent's
    /// `characteristics`.
    pub(crate) fn has_lethal_damage(
        &self,
        permanent_id: PermanentId,
        characteristics: &Characteristics,
    ) -> bool {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return false;
        };
        if !characteristics.is_creature() {
            return false;
        }
        if permanent.deathtouch_damage && permanent.damage > 0 {
            return true;
        }
        permanent.damage >= characteristics.toughness
    }
}

/// The predicate of "each [predicate] you control" without further restrictions.
pub(super) fn each_you_control(of: &ObjectSelector) -> Option<&CardPredicate> {
    match of {
        ObjectSelector::Each {
            of: Scope::YouControl,
            predicate,
            except: None,
            max_mana_value: None,
            exact_mana_value: None,
        } => Some(predicate),
        _ => None,
    }
}

/// A printed characteristic, before any continuous effect. Power and
/// toughness read as printed so a characteristic-defining ability never
/// reads itself.
fn printed_property(printing: &PrintedCharacteristics, property: ObjectProperty) -> PropertyValue {
    match property {
        ObjectProperty::Power => PropertyValue::Number(printing.power.unwrap_or(0)),
        ObjectProperty::Toughness => PropertyValue::Number(printing.toughness.unwrap_or(0)),
        ObjectProperty::ManaValue => PropertyValue::Number(
            printing
                .mana_cost
                .as_ref()
                .map_or(0, |cost| i32::from(cost.mana_value)),
        ),
        ObjectProperty::Colors => PropertyValue::colors(&printing.colors()),
        ObjectProperty::BasicLandTypes => PropertyValue::basic_land_types(&printing.subtypes),
        ObjectProperty::Subtypes(category) => PropertyValue::subtypes(
            category,
            &printing.subtypes,
            printing.has_all_creature_types(),
        ),
        ObjectProperty::Counters(_) => PropertyValue::Number(0),
        ObjectProperty::CardTypes => PropertyValue::card_types(&printing.types),
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::state::{
        ability::{Actor, Effect, EffectValue, PaymentCost},
        card::StaticContinuous,
        effect::{EffectDuration, Modification},
        mana::Mana,
        payment::How,
        player::PlayerConfig,
    };

    fn grant_pt_static(
        game: &mut Game,
        on: PermanentId,
        scope: StaticScope,
        condition: Option<Condition>,
        bonus: i32,
    ) {
        let affected = game.affected_permanent(on).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantStatic(Box::new(StaticAbility::Continuous(StaticContinuous {
                scope,
                condition,
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(bonus),
                    toughness: EffectValue::Fixed(bonus),
                }],
            }))),
            EffectDuration::Indefinite,
        );
    }

    /// A game whose cached board disagrees with its state at the same
    /// revisions, as a write that advanced no revision would leave it.
    #[cfg(debug_assertions)]
    fn with_stale_board(game: &Game) {
        let mut board = game.compute_board(None);
        board.reads.mana = !board.reads.mana;
        game.derived.borrow_mut().at(game.state.revisions()).board = Some(Arc::new(board));
    }

    #[cfg(debug_assertions)]
    fn scan_fixture() -> Game {
        let deck: std::collections::BTreeMap<String, usize> = [("Mountain".into(), 40)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck.clone()),
                PlayerConfig::new("b", deck),
            ],
            244,
            true,
        );
        game.play().unwrap();
        game
    }

    #[cfg(debug_assertions)]
    fn rejects_stale_board(read: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(read)).is_err_and(|panic| {
            panic
                .downcast_ref::<String>()
                .is_some_and(|m| m.contains("stale"))
        })
    }

    #[cfg(debug_assertions)]
    #[test]
    fn a_stale_board_is_rejected_by_a_plain_read_and_by_a_new_scan() {
        let game = scan_fixture();
        with_stale_board(&game);
        assert!(rejects_stale_board(|| {
            game.layer_board();
        }));
        assert!(rejects_stale_board(|| {
            let _scan = game.board_scan();
        }));
        assert_eq!(game.derived.borrow().scans.0, 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn validation_resumes_only_when_every_nested_scan_ends() {
        let game = scan_fixture();
        let outer = game.board_scan();
        let inner = game.board_scan();
        with_stale_board(&game);
        game.layer_board();
        drop(inner);
        game.layer_board();
        drop(outer);
        assert!(rejects_stale_board(|| {
            game.layer_board();
        }));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn a_fork_taken_during_a_scan_validates_its_own_reads() {
        let game = scan_fixture();
        let _scan = game.board_scan();
        let fork = game.clone();
        with_stale_board(&fork);
        assert!(rejects_stale_board(|| {
            fork.layer_board();
        }));
    }

    #[test]
    fn activation_discount_reads_the_grantors_chosen_subtype() {
        use crate::state::{mana::ManaCost, predicate::SourceRelation};

        let player = PlayerId(0);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Forest".into(), 38), ("Gray Ogre".into(), 2)].into()),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            true,
        );
        game.keep_opening_hands();
        let grantor = game
            .scenario_force_battlefield(player, "Forest", true)
            .unwrap();
        let wizard = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let other = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let grantor_object = game.live_permanent(grantor).object;
        let wizard_object = game.live_permanent(wizard).object;
        let other_object = game.live_permanent(other).object;
        game.state.permanents[grantor].as_mut().unwrap().chosen =
            Some(Arc::new(EntryChoice::CreatureType("Wizard".into())));
        game.state[grantor_object]
            .statics
            .push(StaticAbility::ActivatedAbilitiesCostLess {
                predicate: CardPredicate::creature().with_source(SourceRelation::ChosenSubtype),
                generic: 1,
            });
        game.state[wizard_object].subtypes.push("Wizard".into());
        for object in [wizard_object, other_object] {
            game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("2R"),
                effects: vec![Effect::add_mana(Mana::parse("G"))],
                ..Default::default()
            }];
        }

        assert_eq!(
            game.characteristics(wizard).activated_abilities[0]
                .mana_cost
                .cost,
            ManaCost::parse("1R").cost,
        );
        assert_eq!(
            game.characteristics(other).activated_abilities[0]
                .mana_cost
                .cost,
            ManaCost::parse("2R").cost,
        );
    }

    #[test]
    fn permanent_colors_follow_control_and_phasing_in_each_fork() {
        let first = PlayerId(0);
        let second = PlayerId(1);
        let deck = [("Gray Ogre".into(), 40)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Forest".into(), 40)].into()),
            ],
            418,
            true,
        );
        game.play().unwrap();
        let ogre = game
            .scenario_force_battlefield(first, "Gray Ogre", true)
            .unwrap();
        let any = CardPredicate::default();
        let tapped = CardPredicate {
            tapped: true,
            ..Default::default()
        };
        let red = Color::Red.bit();
        assert_eq!(game.colors_among_permanents(first, &any, Asker::Rules), red);
        assert_eq!(game.colors_among_permanents(second, &any, Asker::Rules), 0);
        assert_eq!(
            game.colors_among_permanents(first, &tapped, Asker::Rules),
            0
        );
        game.tap_permanent(ogre, false);
        assert_eq!(
            game.colors_among_permanents(first, &tapped, Asker::Rules),
            red
        );

        let mut fork = game.clone();
        let affected = fork.affected_permanent(ogre).unwrap();
        fork.apply_continuous(
            None,
            second,
            [affected],
            Modification::Control,
            EffectDuration::Indefinite,
        );
        assert_eq!(fork.colors_among_permanents(first, &any, Asker::Rules), 0);
        assert_eq!(
            fork.colors_among_permanents(second, &any, Asker::Rules),
            red
        );
        fork.apply_continuous(
            None,
            second,
            [affected],
            Modification::PhasedOut,
            EffectDuration::Indefinite,
        );
        assert_eq!(fork.colors_among_permanents(second, &any, Asker::Rules), 0);
        assert_eq!(game.colors_among_permanents(first, &any, Asker::Rules), red);
        assert_eq!(game.colors_among_permanents(second, &any, Asker::Rules), 0);
    }

    fn announce_from_hand(game: &mut Game) {
        let player = PlayerId(0);
        let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let hand_size = game.hand_size(player);
        let spell = game.push_spell_to_stack(card, player, vec![], vec![], Default::default());
        assert_eq!(game.state.zones.zone_of(spell), Some(ZoneType::Stack));
        assert_eq!(game.hand_size(player), hand_size - 1);
    }

    fn assert_cast_reuses_board(game: &mut Game) {
        let board = game.layer_board();
        game.snapshot_trigger_sources();
        let triggers = game.derived.borrow().trigger_index.clone().unwrap();
        announce_from_hand(game);
        assert!(Arc::ptr_eq(&board, &game.layer_board()));
        game.snapshot_trigger_sources();
        assert!(Arc::ptr_eq(
            &triggers,
            game.derived.borrow().trigger_index.as_ref().unwrap()
        ));
    }

    #[test]
    fn announcing_a_spell_reuses_boards_with_counters_and_resolved_animation() {
        let opponent = PlayerId(1);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Gray Ogre".into(), 40)].into()),
                PlayerConfig::new(
                    "b",
                    [("Helpful Hunter".into(), 20), ("Mountain".into(), 20)].into(),
                ),
            ],
            244,
            false,
        );
        game.keep_opening_hands();
        game.scenario_force_battlefield(opponent, "Helpful Hunter", true)
            .unwrap();
        let land = game
            .scenario_force_battlefield(opponent, "Mountain", true)
            .unwrap();
        assert_cast_reuses_board(&mut game);

        let object = game.permanent_object(land).unwrap();
        assert!(game.commit_counter_change(object, CounterKind::PlusOnePlusOne, 1, None));
        assert_cast_reuses_board(&mut game);

        game.animate_permanent(land, None, opponent);
        assert_cast_reuses_board(&mut game);
        let view = game.characteristics(land);
        assert!(view.is_creature() && view.keywords.has(Keyword::Haste));
        assert_eq!(view.pt(), (1, 1));

        game.apply_continuous(
            None,
            opponent,
            [game.affected_permanent(land).unwrap()],
            Modification::pump(2, 1),
            EffectDuration::EndOfTurn,
        );
        assert_cast_reuses_board(&mut game);
        assert_eq!(game.characteristics(land).pt(), (3, 2));
    }

    #[test]
    fn announcing_a_spell_reuses_subtype_bonuses_with_and_without_a_lesson() {
        let opponent = PlayerId(1);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Gray Ogre".into(), 40)].into()),
                PlayerConfig::new(
                    "b",
                    [
                        ("First-Time Flyer".into(), 10),
                        ("White Lotus Reinforcements".into(), 10),
                        ("Firebending Lesson".into(), 20),
                    ]
                    .into(),
                ),
            ],
            244,
            false,
        );
        game.keep_opening_hands();
        let flyer = game
            .scenario_force_battlefield(opponent, "First-Time Flyer", true)
            .unwrap();
        let lotus = game
            .scenario_force_battlefield(opponent, "White Lotus Reinforcements", true)
            .unwrap();
        assert_eq!(game.characteristics(flyer).pt(), (2, 3));
        assert_eq!(game.characteristics(lotus).pt(), (2, 3));
        assert_cast_reuses_board(&mut game);

        let lesson = game
            .state
            .zones
            .zone_objects(ZoneType::Library, opponent)
            .iter()
            .copied()
            .find(|&id| game.state[id].name == "Firebending Lesson")
            .unwrap();
        game.move_object(lesson, ZoneType::Graveyard);
        assert_eq!(game.characteristics(flyer).pt(), (3, 4));
        assert_cast_reuses_board(&mut game);
    }

    #[test]
    fn announcing_a_spell_reuses_type_counts_until_the_counted_zones_change() {
        let player = PlayerId(0);
        let mut game = Game::new(
            vec![
                PlayerConfig::new(
                    "a",
                    [
                        ("Dragonfly Swarm".into(), 10),
                        ("Suki, Kyoshi Warrior".into(), 10),
                        ("Firebending Lesson".into(), 10),
                        ("Maro".into(), 10),
                    ]
                    .into(),
                ),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            false,
        );
        game.keep_opening_hands();
        let swarm = game
            .scenario_force_battlefield(player, "Dragonfly Swarm", true)
            .unwrap();
        assert_eq!(game.characteristics(swarm).power, 0);
        assert_cast_reuses_board(&mut game);
        let suki = game
            .scenario_force_battlefield(player, "Suki, Kyoshi Warrior", true)
            .unwrap();
        assert_eq!(game.characteristics(suki).power, 2);
        assert_cast_reuses_board(&mut game);

        let lesson = game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .find(|&id| game.state[id].name == "Firebending Lesson")
            .unwrap();
        game.move_object(lesson, ZoneType::Graveyard);
        assert_eq!(game.characteristics(swarm).power, 1);
        assert_cast_reuses_board(&mut game);

        let maro = game
            .scenario_force_battlefield(player, "Maro", true)
            .unwrap();
        assert_eq!(game.characteristics(suki).power, 3);
        let before = game.characteristics(maro).power;
        announce_from_hand(&mut game);
        assert_eq!(game.characteristics(maro).power, before - 1);
        assert_eq!(game.characteristics(swarm).power, 1);
        assert_eq!(game.characteristics(suki).power, 3);
    }

    #[test]
    fn announcing_a_spell_refreshes_direct_and_indirect_hand_thresholds() {
        let player = PlayerId(0);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Maro".into(), 30), ("Gray Ogre".into(), 10)].into()),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            false,
        );
        game.keep_opening_hands();
        let ogre = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let maro = game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .find(|&id| game.state[id].name == "Maro")
            .unwrap();
        game.move_object(maro, ZoneType::Graveyard);
        let hand_size = game.hand_size(player);
        for condition in [
            Condition::CardsInHandAtLeast {
                count: hand_size as usize,
            },
            Condition::GraveyardAtLeast {
                count: 1,
                predicate: CardPredicate {
                    min_power: Some(hand_size),
                    ..CardPredicate::subtype("Elemental")
                },
            },
        ] {
            let mut fork = game.clone();
            let object = fork.live_permanent(ogre).object;
            fork.state[object].statics.push(StaticAbility::continuous(
                StaticScope::This,
                Some(condition),
                vec![Modification::pump(1, 1)],
            ));
            fork.apply_continuous(
                None,
                player,
                [fork.affected_permanent(ogre).unwrap()],
                Modification::pump(2, 0),
                EffectDuration::EndOfTurn,
            );
            assert_eq!(fork.characteristics(ogre).pt(), (5, 3));
            announce_from_hand(&mut fork);
            assert_eq!(fork.characteristics(ogre).pt(), (4, 2));
        }

        // Count graveyard creatures excluding those whose power is at the
        // threshold. Casting makes Maro cross it without changing graveyards.
        let predicate = CardPredicate::creature().and_not(CardPredicate {
            min_power: Some(hand_size),
            ..CardPredicate::creature()
        });
        let object = game.live_permanent(ogre).object;
        game.state[object]
            .statics
            .push(StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(ObjectSelector::graveyard(Actor::You, predicate).count()),
                toughness: None,
            }]));
        assert_eq!(game.characteristics(ogre).power, 0);
        announce_from_hand(&mut game);
        assert_eq!(game.characteristics(ogre).power, 1);
    }

    #[test]
    fn announcing_a_spell_updates_power_read_through_a_graveyard_card() {
        let player = PlayerId(0);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Maro".into(), 40)].into()),
                PlayerConfig::new("b", [("Gray Ogre".into(), 40)].into()),
            ],
            244,
            false,
        );
        game.keep_opening_hands();
        let ogre = game
            .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
            .unwrap();
        let maro = game.state.zones.top(ZoneType::Library, player).unwrap();
        game.move_object(maro, ZoneType::Graveyard);
        let affected = game.affected_permanent(ogre).unwrap();
        // The Ogre reads the graveyard. Maro, the only creature card there,
        // defines its power from its owner's current hand even in that zone.
        let power = ObjectSelector::graveyard(Actor::AnyPlayer, CardPredicate::creature())
            .property(ObjectProperty::Power, Aggregate::Sum);
        game.apply_continuous(
            None,
            player,
            [affected],
            Modification::GrantStatic(Box::new(StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::SetBasePt {
                    power: Some(power),
                    toughness: None,
                }],
            ))),
            EffectDuration::Indefinite,
        );
        let hand_size = game.hand_size(player);
        assert_eq!(game.characteristics(ogre).power, hand_size);
        let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        game.push_spell_to_stack(card, player, vec![], vec![], Default::default());
        assert_eq!(game.characteristics(ogre).power, hand_size - 1);
    }

    #[test]
    fn recording_creature_damage_reuses_the_layer_board() {
        use crate::flow::proposed_event::ProposedDamageTarget;

        let player = PlayerId(0);
        let deck = [("Gray Ogre".into(), 40)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            418,
            true,
        );
        game.play().unwrap();
        let source = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let target = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let source = game.permanent_object(source).unwrap();
        let target = game.permanent_object(target).unwrap();
        let board = game.layer_board();

        assert!(
            game.commit_damage(Some(source), ProposedDamageTarget::Object(target), 1, true)
                .committed
        );
        assert!(game.state.turn.damage_pairs.contains(source, target));
        assert!(Arc::ptr_eq(&board, &game.layer_board()));
    }

    #[test]
    fn mana_revision_reuses_independent_board_but_reprices_dynamic_outputs() {
        let deck = [("Mountain".into(), 24), ("Gray Ogre".into(), 16)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            true,
        );
        game.play().unwrap();
        let id = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let raw = game.layer_view(id);
        assert!(Arc::ptr_eq(&raw, &game.characteristics(id)));
        *game.state.mana_pool_mut(PlayerId(0)) = Mana::parse("R").into();
        assert!(Arc::ptr_eq(&raw, &game.characteristics(id)));
        let affected = game.affected_permanent(id).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::If {
                    condition: Condition::UnspentManaAtLeast { count: 2 },
                    then: vec![Effect::add_mana(Mana::parse("RR"))],
                    otherwise: vec![Effect::add_mana(Mana::parse("R"))],
                }],
                ..Default::default()
            })),
            EffectDuration::Indefinite,
        );
        let board = game.layer_board();
        let before = game.characteristics(id);
        let mut branch = game.clone();
        *branch.state.mana_pool_mut(PlayerId(0)) = Mana::parse("RR").into();
        let after = branch.characteristics(id);
        assert!(Arc::ptr_eq(&board, &branch.layer_board()));
        assert_eq!(
            before.activated_abilities[0].mana_choices(),
            Some(vec![Mana::parse("R")])
        );
        assert_eq!(
            after.activated_abilities[0].mana_choices(),
            Some(vec![Mana::parse("RR")])
        );
        assert_eq!(
            game.characteristics(id),
            before,
            "clone owns its mana and finalized view"
        );

        // A granted static whose nested condition reads mana must invalidate
        // layers, including when the condition was previously false.
        let affected = branch.affected_permanent(id).unwrap();
        branch.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantStatic(Box::new(StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(Condition::AnyOf(vec![Condition::UnspentManaAtLeast {
                    count: 3,
                }])),
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(2),
                    toughness: EffectValue::Fixed(2),
                }],
            }))),
            EffectDuration::Indefinite,
        );
        assert_eq!(branch.characteristics(id).pt(), (2, 2));
        *branch.state.mana_pool_mut(PlayerId(0)) = Mana::parse("RRR").into();
        assert_eq!(branch.characteristics(id).pt(), (4, 4));
        *branch.state.mana_pool_mut(PlayerId(0)) = Mana::default().into();
        assert_eq!(branch.characteristics(id).pt(), (2, 2));
    }

    #[test]
    fn power_comparison_uses_layer_creatures_and_invalidates_on_tap() {
        use crate::state::ability::{Aggregate, CompareOp, ObjectProperty, ObjectSelector};
        let deck = [("Gray Ogre".into(), 40)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            true,
        );
        game.play().unwrap();
        let id = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let other = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let affected = game.affected_permanent(id).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantStatic(Box::new(StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(Condition::compare(
                    ObjectSelector::each_you_control(CardPredicate {
                        tapped: true,
                        ..CardPredicate::creature()
                    })
                    .property(ObjectProperty::Power, Aggregate::Sum),
                    CompareOp::Ge,
                    2,
                )),
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(1),
                    toughness: EffectValue::Fixed(0),
                }],
            }))),
            EffectDuration::Indefinite,
        );
        assert_eq!(game.characteristics(id).power, 2);
        game.state.tap(other);
        assert_eq!(game.characteristics(id).power, 3);
        game.state.untap(other);
        assert_eq!(game.characteristics(id).power, 2);
    }

    #[test]
    fn tap_revision_tracks_nested_granted_predicates_and_stun_counters() {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Gray Ogre".into(), 40)].into()),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            true,
        );
        game.play().unwrap();
        let id = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let board = game.layer_board();
        let mut branch = game.clone();
        branch.state.tap(id);
        assert!(Arc::ptr_eq(&board, &branch.layer_board()));
        assert!(!game.state.permanents[id].as_ref().unwrap().tapped);

        let affected = branch.affected_permanent(id).unwrap();
        branch.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::parse("R"))],
                ..Default::default()
            })),
            EffectDuration::Indefinite,
        );
        let fixed = branch.characteristics(id);
        branch.state.untap(id);
        *branch.state.mana_pool_mut(PlayerId(0)) = Mana::parse("R").into();
        assert!(Arc::ptr_eq(&fixed, &branch.characteristics(id)));

        let affected = branch.affected_permanent(id).unwrap();
        branch.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::If {
                    condition: Condition::ControlsAtLeast {
                        distinct_names: false,
                        count: 1,
                        predicate: CardPredicate {
                            tapped: true,
                            ..Default::default()
                        },
                    },
                    then: vec![Effect::add_mana(Mana::parse("RR"))],
                    otherwise: vec![Effect::add_mana(Mana::parse("R"))],
                }],
                ..Default::default()
            })),
            EffectDuration::Indefinite,
        );
        let before = branch.characteristics(id);
        let board = branch.layer_board();
        branch.state.tap(id);
        let after = branch.characteristics(id);
        assert!(Arc::ptr_eq(&board, &branch.layer_board()));
        assert_eq!(
            before.activated_abilities[1].effects,
            vec![Effect::add_mana(Mana::parse("R"))]
        );
        assert_eq!(
            after.activated_abilities[1].effects,
            vec![Effect::add_mana(Mana::parse("RR"))]
        );

        // Both a nested target predicate and a nested source condition must
        // invalidate, even when the granting node itself reads neither.
        for in_scope in [true, false] {
            let mut branch = game.clone();
            let tapped = CardPredicate {
                any_of: vec![CardPredicate {
                    tapped: true,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let affected = branch.affected_permanent(id).unwrap();
            branch.apply_continuous(
                None,
                PlayerId(0),
                [affected],
                Modification::GrantStatic(Box::new(StaticAbility::Continuous(StaticContinuous {
                    scope: if in_scope {
                        StaticScope::YouControl(tapped.clone())
                    } else {
                        StaticScope::This
                    },
                    condition: (!in_scope)
                        .then(|| Condition::AnyOf(vec![Condition::SourceMatches(tapped)])),
                    characteristic_defining: false,
                    modifications: vec![Modification::ModifyPt {
                        power: EffectValue::Fixed(2),
                        toughness: EffectValue::Fixed(2),
                    }],
                }))),
                EffectDuration::Indefinite,
            );
            assert_eq!(branch.characteristics(id).pt(), (2, 2));
            branch.state.tap(id);
            assert_eq!(branch.characteristics(id).pt(), (4, 4));
            branch.state.untap(id);
            assert_eq!(branch.characteristics(id).pt(), (2, 2));
        }

        // Untapping through a stun counter keeps the tap state and reuses an
        // unrelated board, while evicting a board with a counter-reading static.
        let permanent = game.state.permanents[id].as_mut().unwrap();
        permanent.tapped = true;
        permanent.change_counters(CounterKind::Stun, 1);
        let board = game.layer_board();
        game.state.untap(id);
        assert!(game.state.permanents[id].as_ref().unwrap().tapped);
        assert_eq!(
            game.state.permanents[id]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Stun),
            0
        );
        assert!(Arc::ptr_eq(&board, &game.layer_board()));

        grant_pt_static(
            &mut game,
            id,
            StaticScope::YouControl(CardPredicate {
                no_counters: true,
                ..Default::default()
            }),
            None,
            2,
        );
        let permanent = game.state.permanents[id].as_mut().unwrap();
        permanent.tapped = true;
        permanent.change_counters(CounterKind::Stun, 1);
        assert_eq!(game.characteristics(id).pt(), (2, 2));
        let board = game.layer_board();
        game.state.untap(id);
        assert!(!Arc::ptr_eq(&board, &game.layer_board()));
        assert_eq!(game.characteristics(id).pt(), (4, 4));
    }

    #[test]
    fn counter_revision_reuses_unrelated_board_and_evicts_counter_readers() {
        use crate::flow::proposed_event::ProposedDamageTarget;
        use crate::state::ability::{
            Aggregate, CompareOp, ObjectProperty, ObjectSelector, PlayerSelector, Scope, TurnCount,
        };

        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Gray Ogre".into(), 40)].into()),
                PlayerConfig::new(
                    "b",
                    [
                        ("Mountain".into(), 36),
                        ("Liliana, Dreadhorde General".into(), 4),
                    ]
                    .into(),
                ),
            ],
            430,
            true,
        );
        game.play().unwrap();
        let attacker = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let walker = game
            .scenario_force_battlefield(PlayerId(1), "Liliana, Dreadhorde General", true)
            .unwrap();
        let attacker_obj = game.permanent_object(attacker).unwrap();
        let walker_obj = game.permanent_object(walker).unwrap();
        assert!(game.commit_counter_change(walker_obj, CounterKind::Loyalty, 4, None));
        let starting_loyalty = 4;

        // Damaging a player records life_lost in turn history without evicting
        // an unrelated layer board, while evicting a board that reads life loss.
        let board = game.layer_board();
        assert!(
            game.commit_damage(
                Some(attacker_obj),
                ProposedDamageTarget::Player(PlayerId(1)),
                2,
                true,
            )
            .committed
        );
        assert_eq!(game.state.turn.history[1].life_lost, 2);
        assert!(Arc::ptr_eq(&board, &game.layer_board()));

        let mut life_loss_branch = game.clone();
        grant_pt_static(
            &mut life_loss_branch,
            attacker,
            StaticScope::This,
            Some(Condition::this_turn_at_least(
                PlayerSelector::EachOpponent,
                TurnCount::LifeLost,
                4,
            )),
            2,
        );
        assert_eq!(life_loss_branch.characteristics(attacker).pt(), (2, 2));
        assert!(
            life_loss_branch
                .commit_damage(
                    Some(attacker_obj),
                    ProposedDamageTarget::Player(PlayerId(1)),
                    2,
                    true,
                )
                .committed
        );
        assert_eq!(life_loss_branch.characteristics(attacker).pt(), (4, 4));

        // Damaging a planeswalker sets dealt_damage_this_turn and removes
        // loyalty counters; neither evicts an unrelated layer board.
        let board = game.layer_board();
        assert!(
            game.commit_damage(
                Some(attacker_obj),
                ProposedDamageTarget::Object(walker_obj),
                1,
                true,
            )
            .committed
        );
        assert!(game.state.permanents[walker]
            .as_ref()
            .unwrap()
            .damage_history
            .taken_this_turn());
        assert_eq!(
            game.state.permanents[walker]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::Loyalty),
            starting_loyalty - 1
        );
        assert!(Arc::ptr_eq(&board, &game.layer_board()));

        // +1/+1, -1/-1, and keyword counters always evict characteristics.
        assert!(game.commit_counter_change(attacker_obj, CounterKind::PlusOnePlusOne, 1, None));
        assert!(!Arc::ptr_eq(&board, &game.layer_board()));
        assert_eq!(game.characteristics(attacker).pt(), (3, 3));
        let board = game.layer_board();
        assert!(game.commit_counter_change(attacker_obj, CounterKind::Trample, 1, None));
        assert!(!Arc::ptr_eq(&board, &game.layer_board()));
        assert!(game
            .characteristics(attacker)
            .keywords
            .has(Keyword::Trample));

        // Counter-reading statics (SourceCountersAtLeast, ObjectProperty::Counters,
        // and no_counters) set reads.counters and evict on non-P/T counter writes.
        let mut quest_branch = game.clone();
        grant_pt_static(
            &mut quest_branch,
            attacker,
            StaticScope::This,
            Some(Condition::SourceCountersAtLeast {
                kind: CounterKind::Quest,
                count: 1,
            }),
            2,
        );
        assert_eq!(quest_branch.characteristics(attacker).pt(), (3, 3));
        assert!(quest_branch.commit_counter_change(attacker_obj, CounterKind::Quest, 1, None));
        assert_eq!(quest_branch.characteristics(attacker).pt(), (5, 5));

        let mut loyalty_branch = game.clone();
        grant_pt_static(
            &mut loyalty_branch,
            attacker,
            StaticScope::This,
            Some(Condition::compare(
                ObjectSelector::each(Scope::Battlefield, CardPredicate::default()).property(
                    ObjectProperty::Counters(CounterKind::Loyalty),
                    Aggregate::Sum,
                ),
                CompareOp::Ge,
                starting_loyalty - 1,
            )),
            1,
        );
        assert_eq!(loyalty_branch.characteristics(attacker).pt(), (4, 4));
        assert!(loyalty_branch.commit_counter_change(walker_obj, CounterKind::Loyalty, -1, None));
        assert_eq!(loyalty_branch.characteristics(attacker).pt(), (3, 3));
    }

    #[test]
    fn static_source_index_scales_and_checks_command_zone_predicates() {
        use crate::state::{ability::EffectValue, card::CardType};

        let mut game = Game::new(
            vec![
                PlayerConfig::new(
                    "a",
                    [("Gray Ogre".into(), 39), ("Hare Apparent".into(), 1)].into(),
                ),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            431,
            true,
        );
        game.play().unwrap();

        // Populate 64 vanilla tokens alongside 1 battlefield anthem and 1 command-zone emblem.
        let mut tokens = Vec::new();
        for _ in 0..64 {
            tokens.push(game.create_token("token.ally", PlayerId(0)).unwrap());
        }
        let hare = game
            .scenario_force_battlefield(PlayerId(0), "Hare Apparent", true)
            .unwrap();
        let anthem = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let anthem_obj = game.permanent_object(anthem).unwrap();
        game.state[anthem_obj].statics = vec![StaticAbility::continuous(
            StaticScope::YouControl(CardPredicate::creature()),
            Some(Condition::ControlsAtLeast {
                count: 1,
                predicate: CardPredicate::card_type(CardType::Artifact),
                distinct_names: false,
            }),
            vec![Modification::ModifyPt {
                power: EffectValue::Fixed(1),
                toughness: EffectValue::Fixed(1),
            }],
        )];
        let emblem = game.create_emblem("emblem.chandra_torch_of_defiance", PlayerId(0));
        // The emblem has no name, so it cannot be its own namesake.
        assert!(game.state[emblem].name.is_empty());
        game.state[emblem].statics = vec![StaticAbility::continuous(
            StaticScope::YouControl(CardPredicate::creature()),
            Some(Condition::SourceMatches(CardPredicate::excluding(
                CardPredicate::namesake(),
            ))),
            vec![Modification::ModifyPt {
                power: EffectValue::Fixed(0),
                toughness: EffectValue::Fixed(1),
            }],
        )];

        // The deck-construction ability survives on the Hare. Only the
        // conditional anthem and the emblem function in their current zones.
        assert_eq!(
            game.characteristics(hare).static_abilities,
            [StaticAbility::AnyNumberInDeck]
        );
        let board = game.layer_board();
        assert_eq!(board.static_sources.battlefield[0], vec![anthem]);
        assert!(board.static_sources.battlefield[1].is_empty());
        assert_eq!(board.static_sources.command[0], vec![emblem]);
        assert!(board.static_sources.command[1].is_empty());
        assert_eq!(game.characteristics(tokens[0]).pt(), (1, 2));
        assert_eq!(game.characteristics(tokens[63]).pt(), (1, 2));

        // Adding Artifact type in Layer 4 flips the anthem's condition to true
        // during the same layer rebuild, proving condition-independence.
        let affected_token = game.affected_permanent(tokens[0]).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_token],
            Modification::AddTypes(vec![CardType::Artifact]),
            EffectDuration::Indefinite,
        );
        assert_eq!(game.characteristics(tokens[0]).pt(), (2, 3));
        assert_eq!(game.characteristics(tokens[63]).pt(), (2, 3));

        // A layer-6 grant makes the Hare a source alongside the anthem.
        grant_pt_static(
            &mut game,
            hare,
            StaticScope::YouControl(CardPredicate::creature()),
            None,
            1,
        );
        let board = game.layer_board();
        assert_eq!(board.static_sources.battlefield[0], [hare, anthem]);
        let mut functioning_slots = Vec::new();
        game.for_each_functioning_static(Some(PlayerId(0)), |source, _| {
            if source.permanent == Some(hare) {
                functioning_slots.push(source.index);
            }
        });
        assert_eq!(functioning_slots, [1]);
        assert_eq!(game.characteristics(tokens[63]).pt(), (3, 4));

        // Losing all abilities removes the Hare from the finalized static index.
        let affected_granted = game.affected_permanent(hare).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_granted],
            Modification::LoseAllAbilities,
            EffectDuration::Indefinite,
        );
        let board = game.layer_board();
        assert_eq!(board.static_sources.battlefield[0], vec![anthem]);
        assert_eq!(game.characteristics(tokens[63]).pt(), (2, 3));

        // Phasing out the anthem removes it from the index (CR 702.26b).
        let affected_anthem = game.affected_permanent(anthem).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_anthem],
            Modification::PhasedOut,
            EffectDuration::EndOfTurn,
        );
        let board = game.layer_board();
        assert!(board.static_sources.battlefield[0].is_empty());
        assert_eq!(game.characteristics(tokens[63]).pt(), (1, 2));
    }

    #[test]
    fn play_routes_evaluates_conditional_grant_outside_layer_borrow() {
        use crate::{
            flow::cast_permission::{PlayGrant, PlayRoute},
            state::ability::{Aggregate, CompareOp, ObjectProperty, ObjectSelector},
        };
        let deck = [("Gray Ogre".into(), 40)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            244,
            true,
        );
        game.play().unwrap();
        let player = PlayerId(0);
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let card = game
            .state
            .zone_cards(ZoneType::Hand, player)
            .next()
            .expect("opening hand card");
        let object = game.state.object_of(card);
        let object = game.move_object(object, ZoneType::Exile);
        game.state.cast_permissions.grant(PlayGrant {
            this_turn: true,
            condition: Some(Condition::compare(
                ObjectSelector::each_you_control(CardPredicate::creature())
                    .property(ObjectProperty::Power, Aggregate::Sum),
                CompareOp::Ge,
                2,
            )),
            ..PlayGrant::new(object, player)
        });
        // Warm the layer board so `with_layer_board` takes the `RefCell::borrow()`
        // fast path; a reentrant `live_grants` inside it would panic with BorrowMutError.
        let _board = game.layer_board();
        let routes = game.play_routes(player, object);
        assert!(routes.iter().any(|r| matches!(r, PlayRoute::Grant(_))));
    }

    #[test]
    fn fixed_entry_choice_mana_resolves_in_layers_without_finalization_clone() {
        use crate::state::{mana::Color, permanent::EntryChoice};
        let deck = [
            ("Secluded Courtyard".into(), 4),
            ("Heraldic Banner".into(), 4),
            ("Uncharted Haven".into(), 4),
            ("Mountain".into(), 28),
        ]
        .into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Mountain".into(), 40)].into()),
            ],
            431,
            true,
        );
        game.keep_opening_hands();
        let courtyard = game
            .scenario_force_battlefield(PlayerId(0), "Secluded Courtyard", true)
            .unwrap();
        let banner = game
            .scenario_force_battlefield(PlayerId(0), "Heraldic Banner", true)
            .unwrap();
        let haven = game
            .scenario_force_battlefield(PlayerId(0), "Uncharted Haven", true)
            .unwrap();
        game.state.permanents[courtyard].as_mut().unwrap().chosen =
            Some(Arc::new(EntryChoice::CreatureType("Cat".into())));
        game.state.permanents[banner].as_mut().unwrap().chosen =
            Some(Arc::new(EntryChoice::Color(Color::Green)));
        game.state.permanents[haven].as_mut().unwrap().chosen =
            Some(Arc::new(EntryChoice::Color(Color::Blue)));

        let board = game.layer_board();
        assert!(!board.dynamic_activations);
        for id in [courtyard, banner, haven] {
            let raw = game.layer_view(id);
            let final_view = game.characteristics(id);
            assert!(Arc::ptr_eq(&raw, &final_view));
            assert!(!final_view.has_dynamic_activations());
        }
        assert_eq!(
            game.characteristics(banner).activated_abilities[0].mana_choices(),
            Some(vec![Mana::parse("G")])
        );
        assert_eq!(
            game.characteristics(haven).activated_abilities[0].mana_choices(),
            Some(vec![Mana::parse("U")])
        );
        assert_eq!(
            game.characteristics(courtyard).activated_abilities[0]
                .mana_choices()
                .unwrap()
                .len(),
            5
        );

        // Pool and tap revisions preserve the shared Arc view without cloning.
        let banner_before = game.characteristics(banner);
        *game.state.mana_pool_mut(PlayerId(0)) = Mana::parse("R").into();
        game.state.tap(haven);
        assert!(Arc::ptr_eq(&banner_before, &game.characteristics(banner)));

        // Updating `chosen` invalidates the retained `SourceSeed` cleanly.
        game.state.permanents[banner].as_mut().unwrap().chosen =
            Some(Arc::new(EntryChoice::Color(Color::White)));
        assert_eq!(
            game.characteristics(banner).activated_abilities[0].mana_choices(),
            Some(vec![Mana::parse("W")])
        );
    }
}
