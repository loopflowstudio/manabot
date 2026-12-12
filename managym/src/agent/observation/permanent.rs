//! Viewer-relative permanent state. The scalar observation carries display text,
//! full mana costs and its list of applied effects. Packed rows need only the
//! printed mana value and use the board's shared-effect table.
use super::{CardTypeData, ContinuousEffectData, CopyData, Game, KeywordData, ManaCost};
use crate::state::card::ActivatedAbilityDefinition;
use crate::state::game_object::PermanentId;
use std::{collections::BTreeMap, fmt::Debug, sync::Arc};

pub trait Detail {
    const SCALAR: bool;

    type Name: Clone + Debug + Default + Eq;
    type Text: Clone + Debug + Default + Eq;
    type Cost: Clone + Debug + Default + Eq;
    type Effects: Clone + Debug + Default + Eq;

    fn name(name: &str) -> Self::Name;
    fn text(text: &Arc<str>) -> Self::Text;
    fn cost(cost: Option<&ManaCost>) -> Self::Cost;
    fn mana_value(cost: &Self::Cost) -> u8;
    fn effects(game: &Game, id: PermanentId) -> Self::Effects;
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScalarDetail;

impl Detail for ScalarDetail {
    const SCALAR: bool = true;

    type Name = String;
    type Text = Arc<str>;
    type Cost = ManaCost;
    type Effects = Vec<ContinuousEffectData>;

    fn name(name: &str) -> String {
        name.to_owned()
    }
    fn text(text: &Arc<str>) -> Arc<str> {
        Arc::clone(text)
    }
    fn cost(cost: Option<&ManaCost>) -> ManaCost {
        cost.cloned().unwrap_or_default()
    }
    fn mana_value(cost: &ManaCost) -> u8 {
        cost.mana_value
    }
    fn effects(game: &Game, id: PermanentId) -> Self::Effects {
        ContinuousEffectData::list(game, game.affected_permanent(id))
    }
}

pub(in crate::agent) struct PackedDetail;

impl Detail for PackedDetail {
    const SCALAR: bool = false;

    type Name = ();
    type Text = ();
    type Cost = u8;
    type Effects = ();

    fn name(_: &str) {}
    fn text(_: &Arc<str>) {}
    fn cost(cost: Option<&ManaCost>) -> u8 {
        cost.map_or(0, |cost| cost.mana_value)
    }
    fn mana_value(cost: &u8) -> u8 {
        *cost
    }
    fn effects(_: &Game, _: PermanentId) {}
}

/// Viewer-safe characteristics, effective on the battlefield. Rules text and
/// mana cost describe the definition; this is not the engine's full layered view.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CharacteristicsData<D: Detail> {
    pub printed_loyalty: Option<i32>,
    pub name: D::Name,
    /// Printed rules text, not a rendering of effective abilities.
    pub text_box: D::Text,
    /// Effective P/T, including counters and continuous effects on the battlefield.
    pub power: i32,
    pub toughness: i32,
    pub is_legendary: bool,
    pub is_ally: bool,
    pub is_lesson: bool,
    /// Mana value of ward (zero without ward and for a ward paid in life).
    pub ward_cost: i32,
    /// The life ward costs ("Ward—Pay 7 life."); zero otherwise.
    pub ward_life: i32,
    /// A ward price `ward_cost` cannot state, in the learning-token
    /// vocabulary its definition uses; empty otherwise.
    pub ward_program: Vec<(u16, i32)>,
    /// Printed optional kicker cost; payment is stack state.
    pub kicker_cost: i32,
    pub card_types: CardTypeData,
    pub keywords: KeywordData,
    pub mana_cost: D::Cost,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PermanentData<D: Detail> {
    pub chosen: Option<crate::state::permanent::ValueChoice>,
    /// Mana value from the front of a transformed permanent (CR 202.3b).
    pub front_mana_value: Option<u8>,
    /// Which physical face is up, when the object shows one of two faces.
    pub back_face_up: Option<bool>,
    pub characteristics: CharacteristicsData<D>,
    /// Underlying object identity; absent only during historical decoding.
    pub object_id: Option<i32>,
    pub owner_id: i32,
    pub is_token: bool,
    /// Effective colors when a layer changes the copiable colors. An empty list means colorless.
    pub colors: Option<Vec<String>>,
    pub keyword_counter_timestamps: BTreeMap<String, i32>,
    /// Transformations of this exact permanent; repeated flips still count.
    pub transforms: u32,
    pub id: i32,
    /// Definition of the backing card, in the match's bound content pack.
    pub registry_key: i32,
    pub controller_id: i32,
    pub tapped: bool,
    pub damage: i32,
    pub is_summoning_sick: bool,
    pub plus1_counters: i32,
    pub cant_be_blocked_this_turn: bool,
    /// A creature only through an effect: earthbend (a land that's also a
    /// 0/0 creature), crew, or another type-changing effect.
    pub is_animated: bool,
    /// This permanent holds cards in exile until it leaves (Jailer).
    pub has_exile_link: bool,
    pub exile_if_dies_this_turn: bool,
    /// Declared as an attacker in the current combat. Omitted when false, so
    /// observations retained before this field stay canonical.
    pub attacking: bool,
    pub blocked: bool,
    /// Public player ID of the controller this permanent entered under
    /// (CR 110.2), present only when it differs from `controller_id`.
    pub entry_controller_id: Option<i32>,
    pub first_strike_participant: bool,
    pub dealt_combat_damage: bool,
    /// Exhaust abilities this object has activated at least once.
    pub exhausted_abilities: i32,
    /// Number of power-up activations on this permanent, including repeats.
    pub power_up_activations: u32,
    /// Phased out (CR 110.5, 702.26): treated as though it doesn't exist.
    pub phased_out: bool,
    /// Designations it holds (CR 701.60 suspected, 701.64 harnessed, 723.3
    /// prepared), by lowercase name; an open vocabulary.
    pub designations: Vec<String>,
    /// Class level (CR 717.2d); `0` means level 1 or not a Class.
    pub class_level: u8,
    /// Indices of the modes a modal trigger already chose on this permanent
    /// and may not choose again.
    pub chosen_modes: Vec<usize>,
    /// "Once each turn" abilities this object has used this turn: activated
    /// abilities, once-each-turn triggers that fired and "do this only once
    /// each turn" options taken.
    pub once_each_turn_used: i32,
    pub loyalty_activated_this_turn: bool,
    /// Firebending granted until end of turn, summed over grants.
    pub granted_firebending: i32,
    pub temp_subtypes: Vec<String>,
    /// Counters other than +1/+1 by kind (CR 122.1; `CounterKind` names in
    /// snake case), only the kinds present.
    pub counters: BTreeMap<String, i32>,
    /// Counter kinds (`CounterKind` names in snake case) this permanent's
    /// controller put on this appearance this turn (CR 122.6, 400.7).
    pub counters_put_this_turn: Vec<String>,
    /// The permanent or player this Aura or Equipment is attached to (CR 301.5,
    /// 303.4); a player is named by its player id.
    pub attached_to: Option<i32>,
    /// The name a layer 1 effect set (Honest Work, Witness Protection);
    /// absent while the printed one applies.
    pub name: Option<String>,
    /// The creature types a layer 4 effect set (Eaten by Piranhas), each
    /// independent of the name; absent while the printed ones apply.
    pub creature_types: Option<Vec<String>>,
    /// A land only through an effect (a static land-type grant).
    pub is_granted_land: bool,
    /// The attacking creature this one blocks (CR 509.1).
    pub blocking: Option<i32>,
    pub attacked_permanent: Option<i32>,
    /// It has lost all abilities (CR 613.1f), until end of turn or while an
    /// Aura sets its characteristics.
    pub abilities_lost: bool,
    /// Labels of the activated abilities still had after losing abilities
    /// (CR 613.1f); empty while the printed ones apply or nothing survives.
    pub remaining_activated_abilities: Vec<String>,
    /// Typed source of `remaining_activated_abilities` on a live projection.
    /// Lost by serialization.
    #[doc(hidden)]
    pub remaining_activations: Vec<ActivatedAbilityDefinition>,
    pub hexproof_from: Vec<String>,
    pub protection_from: Vec<String>,
    /// Landwalk qualities (CR 702.14), each as "<quality>walk" (e.g. "Islandwalk").
    pub landwalk: Vec<String>,
    /// Face down (CR 708.2): a manifest, even one an effect names. A face-up
    /// copy of a manifest is nameless but not face down.
    pub face_down: bool,
    /// Activated abilities (indices in its ability list) whose limit is
    /// spent: once per object (exhaust CR 702.177a, power-up, "activate
    /// only once") or once each turn (CR 602.5b).
    pub used_abilities: Vec<usize>,
    pub combat_damage_to_players: Vec<usize>,
    pub damaged_permanents: Vec<i32>,
    /// The live Vehicles this exact permanent crewed this turn (CR 702.122a).
    pub crewed_vehicles: Vec<i32>,
    /// The live permanents this one chose, for its linked abilities (CR 607.2).
    pub chosen_permanents: Vec<i32>,
    pub ability_resolutions: Vec<(usize, u32)>,
    /// Resolutions this turn of counted activated abilities, by index into its activated abilities.
    pub activation_resolutions: Vec<(usize, u32)>,
    /// It was dealt damage this turn, whether or not that damage is still
    /// marked.
    pub dealt_damage_this_turn: bool,
    pub entered_this_turn: bool,
    pub attacked_this_turn: bool,
    /// It was cast with an optional additional cost paid (kicker; CR 400.7d
    /// keeps the choice on the permanent). Hidden while face down.
    pub kicked: bool,
    /// The keyword whose alternative cost paid for the cast (`Sneak`).
    /// Hidden while face down.
    pub cast_with: Option<String>,
    /// Continuous effects on this permanent, in timestamp order; the
    /// effective values above already apply them.
    pub effects: D::Effects,
    /// Its timestamp (CR 613.7d/e), the order its static abilities apply in
    /// among the records; absent while it is `id`, the timestamp it entered
    /// with (an attachment renews it).
    pub timestamp: Option<i32>,
    /// The copy effect that made it a copy; absent for an original.
    pub copy: Option<CopyData>,
}

impl<D: Detail> PermanentData<D> {
    pub fn mana_value(&self) -> u8 {
        self.front_mana_value
            .unwrap_or_else(|| D::mana_value(&self.characteristics.mana_cost))
    }

    /// Its timestamp: renewed by an attachment, otherwise its id.
    pub fn timestamp(&self) -> i32 {
        self.timestamp.unwrap_or(self.id)
    }
}
