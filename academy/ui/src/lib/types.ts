import type { GameNumbers } from './numbers';
export interface CardTypes {
  is_creature: boolean;
  is_land: boolean;
  is_spell: boolean;
  is_artifact: boolean;
  is_enchantment: boolean;
  is_planeswalker: boolean;
  is_battle: boolean;
}

export interface CardPreview {
  name: string | null;
  text_box?: string;
  power: number | null;
  toughness: number | null;
}

export interface CardState {
  printed_loyalty?: number | null;
  text_box?: string;
  id: number;
  registry_key: number;
  definition_key?: string;
  name: string;
  zone: string;
  owner_id: number;
  power: number;
  toughness: number;
  mana_value: number;
  types: CardTypes;
  /** Face down in exile; only views of players who may look at it list it. */
  face_down?: boolean;
  drawn_this_turn?: boolean;
  put_into_graveyard_this_turn?: boolean;
  from_battlefield_this_turn?: boolean;
  discarded_this_turn?: boolean;
  /** The permission to play this card from its current zone, when it has one. */
  cast_permission?: CastPermission;
  cast_permissions?: CastPermission[];
  /** The value of X announced for this spell on the stack. */
  x?: number;
  /** Counters on the card off the battlefield ("with a stash counter on it"), by kind. */
  counters?: Record<string, number>;
  /** The creature type an emblem was created with. */
  chosen_creature_type?: string | null;
  /** Effective colors when a global effect adds one (Painter's Servant). */
  colors?: string[] | null;
  /** Public continuous effects on it off the battlefield, such as a suspended creature's haste. */
  effects?: ContinuousEffect[];
}

/** A public permission to play a card in its current zone; only set terms are present. */
export interface CastPermission {
  player_id: number;
  /** Mana symbols paid to cast it; absent for a land play. */
  cost?: string;
  this_turn?: boolean;
  /** Ends with the permitted player's next turn. */
  through_next_turn?: boolean;
  own_turn_only?: boolean;
  /** Usable only on a turn numbered after this one. */
  after_turn?: number;
  /** The public permanent sustaining this grant. */
  source_permanent_id?: number;
  flash?: boolean;
  any_mana?: boolean;
  waterbend?: boolean;
  foretold?: boolean;
  flashback?: boolean;
  harmonize?: boolean;
  follows_source_controller?: boolean;
  on_adventure?: boolean;
  /** This exact exiled copy stays prepared while linked to its source. */
  prepared?: boolean;
  /** Face down in exile without Foretell. */
  face_down?: boolean;
  /** A land face may be played with it; otherwise it casts spells only. */
  play_lands?: boolean;
  /** Casting with it pays life equal to mana value rather than the mana cost. */
  pay_life?: boolean;
  /** This turn the permitted player put a lore counter on the permanent that granted it. */
  put_lore_counter_on_source?: boolean;
  /** Ends as the permitted player's next end step begins. */
  until_your_next_end_step?: boolean;
  one_of?: boolean;
  /** What must hold to use it, such as "you control a Wizard". */
  condition?: string;
  /** Added to the cost of a spell cast with it; `cost` does not include it. */
  cost_increase?: string;
  /** A land played with it enters tapped. */
  lands_enter_tapped?: boolean;
  /** Its card was exiled by warp. */
  warped?: boolean;
}

/** Mana spendable only on the named spell or ability-source subtypes. */
export interface RestrictedMana {
  spells?: string[];
  abilities?: string[];
  /** Spendable on anything but casting nonartifact spells (Powerstone). */
  except_nonartifact_spells?: boolean;
  mana: number[];
}

/** One continuous-effect record on a permanent or player (CR 611, 613). */
export interface ContinuousEffect {
  /** The rule variant, including the inner name of a restriction or replacement. */
  modification: string;
  /** Display text for the rule. */
  description?: string;
  power?: number;
  toughness?: number;
  amount?: number;
  keywords?: string[];
  subtypes?: string[];
  color?: string;
  /** `EndOfTurn`, `Indefinite`, `WhileYouControlSource` or `UntilYourNextTurn`. */
  duration: string;
  /** The source's printed name. */
  source?: string;
  /** Timestamp order (CR 613.7); larger is later. */
  timestamp: number;
}

export interface AbilityGrantView {
  effect_timestamp?: number;
  source?: string;
  counter?: boolean;
}

export interface KeywordAbilityView {
  source?: string;
  effect_timestamp?: number;
  label: string;
  granted?: boolean;
}

export type PermanentRestriction =
  | 'cant_be_blocked'
  | 'cant_block'
  | 'cant_attack_or_block'
  | 'doesnt_untap'
  | 'must_attack'
  | 'cant_attack_alone'
  | 'cant_attack'
  | 'cant_become_untapped'
  | 'min_blockers'
  | 'cant_have_counters_put_on_it'
  | 'cant_be_sacrificed'
  | 'cant_be_beamed_up';

export interface RestrictionView {
  kind: PermanentRestriction;
  source?: string;
  amount?: number;
}

export interface PermanentState {
  /** Effective colors when a layer changes the copiable colors. An empty list means colorless. */
  colors?: string[] | null;
  definition_key?: string;
  printed_loyalty?: number | null;
  loyalty_activated_this_turn?: boolean;
  attacked_permanent?: number;
  /** Effective evergreen grants, keyed by keyword: granting permanent, effect timestamp, or counter. */
  keyword_grants?: Record<string, AbilityGrantView>;
  keyword_abilities?: KeywordAbilityView[];
  /** Activated abilities still had after losing abilities (CR 613.1f). */
  remaining_activated_abilities?: KeywordAbilityView[];
  attacks_despite_defender?: boolean;
  restrictions?: RestrictionView[];
  types?: CardTypes;
  is_token?: boolean;
  chosen?: string;
  temp_subtypes?: string[];
  exile_if_dies_this_turn?: boolean;
  /** Exhaust abilities this object has used. */
  transforms?: number;
  exhausted_abilities?: number;
  /** Power-up activations this object has used. */
  power_up_activations?: number;
  phased_out?: boolean;
  /** Designations held, by lowercase name: harnessed, suspected, prepared. */
  designations?: string[];
  /** Class level; absent is level 1 or not a Class. */
  class_level?: number;
  /** Modes a modal trigger already chose on this permanent. */
  chosen_modes?: number[];
  /** "Once each turn" abilities this object has used this turn. */
  once_each_turn_used?: number;
  /** Firebending granted until end of turn. */
  granted_firebending?: number;
  text_box?: string;
  id: number;
  name: string | null;
  controller_id: number;
  tapped: boolean;
  damage: number;
  summoning_sick: boolean;
  power: number | null;
  toughness: number | null;
  base_power: number | null;
  base_toughness: number | null;
  plus1_counters: number;
  /** Counters other than +1/+1, by kind (stun, fire, double_strike). */
  counters?: Record<string, number>;
  /** Counter kinds its controller put on it this turn (CR 122.6). */
  counters_put_this_turn?: string[];
  /** The permanent or player this Aura or Equipment is attached to (CR 303.4). */
  attached_to?: number;
  /** Creature types set by an effect; `name` is then the set name. */
  creature_types?: string[];
  /** A land only through an effect. */
  is_granted_land?: boolean;
  /** Attacking in the current combat. */
  attacking?: boolean;
  blocked?: boolean;
  /** Public player ID of the controller this permanent entered under (CR 110.2), omitted while unchanged. */
  entry_controller_id?: number;
  first_strike_participant?: boolean;
  dealt_combat_damage?: boolean;
  attacked_this_turn?: boolean;
  /** Cast with an optional additional cost such as kicker (CR 118.8). */
  kicked?: boolean;
  /** The keyword whose alternative cost paid for the cast, such as `Sneak`. */
  cast_with?: string;
  /** The attacking permanent this one blocks. */
  blocking?: number;
  /** It has lost all abilities. */
  abilities_lost?: boolean;
  protection_from?: string[];
  hexproof_from?: string[];
  /** Face down (CR 708.2). */
  face_down?: boolean;
  /** The orientation of a face-up double-faced permanent. */
  back_face_up?: boolean;
  /** Keywords it has after continuous effects; absent when it has none. */
  keywords?: string[];
  /** Activated abilities (indices in its ability list) whose limit is spent. */
  used_abilities?: number[];
  combat_damage_to_players?: number[];
  damaged_permanents?: number[];
  /** The Vehicles it crewed this turn. */
  crewed_vehicles?: number[];
  /** The permanents it chose, for its linked abilities. */
  chosen_permanents?: number[];
  ability_resolutions?: [number, number][];
  activation_resolutions?: [number, number][];
  /** It was dealt damage this turn. */
  dealt_damage_this_turn?: boolean;
  entered_this_turn?: boolean;
  /** Continuous effects on it, in timestamp order. */
  effects?: ContinuousEffect[];
  /** The copy effect that made it a copy (CR 707.2). */
  copy_of?: CopyEffect;
}

/** A copy effect: the printed card it copies and the exceptions in its copiable values (CR 707.9b). */
export interface CopyEffect {
  name: string;
  exceptions?: ContinuousEffect[];
}

export interface SideboardCard {
  text_box?: string;
  candidate_id: number;
  owner_id: number;
  registry_key: number;
  name: string;
}

export interface PlayerTurnHistory {
  attacked?: boolean;
  permanents_sacrificed?: number;
  land_entered?: boolean;
  cards_drawn?: number;
  /** Bending kinds done this turn: bits water 1, earth 2, fire 4, air 8. */
  bent?: number;
  /** Life lost this turn (CR 119.3). */
  life_lost?: number;
  life_gains?: number;
  life_gained?: number;
  creatures_died?: number;
  permanents_left?: number;
  nonland_permanents_left?: number;
  warped_this_turn?: boolean;
  loyalty_abilities_activated?: number;
  exhaust_abilities_activated?: number;
  /** The inherent speed trigger already fired this turn (CR 702.179d). */
  speed_trigger_fired?: boolean;
  mana_spent_casting?: number;
  cards_discarded?: number;
  cards_from_library_to_graveyard?: number;
  scried?: boolean;
  surveilled?: boolean;
  proliferated?: boolean;
  flipped_coin?: boolean;
  plays_outside_hand?: number;
  cards_left_graveyard?: number;
  cards_put_into_exile?: number;
  tokens_created?: number;
  dilemmas_faced?: number;
  plus_one_counters_put_on_creatures?: number;
  counters_put_on_creatures?: number;
  searched_library?: boolean;
  noncombat_damage_taken?: number;
  combat_damage_taken?: number;
  equip_abilities_activated?: number;
  max_attack_batch_power?: number;
  combat_phases?: number;
  end_steps?: number;
}

export type ManaExpiry = 'step' | 'end_of_combat' | 'end_of_turn';

export interface PlayerState {
  pooled_mana_classes?: { mana: number[]; effect?: string | null; restriction?: string | null; combat: boolean; expiry?: ManaExpiry }[];
  mana?: number[];
  lesson_mana?: number[];
  /** `lesson_mana` split by restriction class. */
  restricted_mana?: RestrictedMana[];
  /** Player id whose next turn ends this player's hand-only casting. */
  spent_graveyard_types?: [number, string][];
  /** Each source that dealt this player combat damage this turn, as it was then: registry key (null face down) and legendary. */
  combat_damage_sources?: [number | null, boolean][];
  hand_only_until?: number;
  hexproof?: boolean;
  no_maximum_hand_size?: boolean;
  enduring_story?: boolean;
  /** Speed (CR 702.179); absent means no speed. */
  speed?: number;
  counters?: Record<string, number>;
  combat_mana?: number;
  inspected?: CardState[];
  sideboard?: SideboardCard[];
  known_hand?: Record<string, number>;
  /** Zero-based position from the top to definition, as this viewer knows it. */
  known_library?: Record<string, number>;
  /** Decklist counts, present only when the viewer knows this player's
   *  decklist (its own, or an open opponent's). Absent means closed. */
  main_counts?: Record<string, number>;
  unseen_counts?: Record<string, number>;
  sideboard_counts?: Record<string, number>;
  remaining_sideboard_counts?: Record<string, number>;
  player_index: number;
  id: number;
  is_active: boolean;
  is_agent: boolean;
  life: number;
  /** Arena recordings omit zone counts that the log leaves unobserved. */
  zone_counts: Partial<Record<string, number>>;
  library_count: number;
  hand_hidden_count?: number;
  /** Unspent red mana stays until end of turn. */
  keeps_red_mana?: boolean;
  /** What this player has done this turn. */
  turn_history?: PlayerTurnHistory;
  noncombat_damage_taken_last_turn?: number;
  /** Spells this player cast this turn. */
  spells_cast?: number;
  /** Spells this player cast during the preceding turn. */
  spells_cast_last_turn?: number;
  /** Extra turns this player will take after this one. */
  extra_turns?: number;
  /** Extra turns this player has begun this game. */
  extra_turns_begun?: number;
  /** Whether this player has cast a spell in an earlier turn of the game. */
  cast_in_earlier_turn?: boolean;
  /** Additional combat phases still to come this turn. */
  additional_combats?: number;
  /** Additional upkeep steps still to come this turn. */
  additional_upkeep_steps?: number;
  /** Additional end steps still to come this turn. */
  additional_end_steps?: number;
  /** Continuous effects on this player, in timestamp order. */
  effects?: ContinuousEffect[];
  hand: CardState[];
  graveyard: CardState[];
  exile: CardState[];
  command?: CardState[];
  stack: CardState[];
  battlefield: PermanentState[];
}

export interface DecisionObjectView {
  entity_id: number;
  subject: SubjectRef;
  display_id: number;
  label: string;
}

export interface OfferSubjectView {
  role: string;
  object: DecisionObjectView;
}

export interface DecisionTargetView {
  clause: number;
  object: DecisionObjectView;
}

/** One object's payment toward the pending cost: "sacrificed Gray Ogre". */
export interface PaidView {
  phrase: string;
  /** That object as it is now; absent when nothing visible remains of it. */
  object?: DecisionObjectView;
}

export interface KeepTargetView {
  target: DecisionObjectView | null;
}

export type RetargetSubjectView =
  | { kind: 'stack'; id: number; label: string }
  | { kind: 'copy'; label: string; original?: number | null };

export interface RetargetView {
  subject: RetargetSubjectView;
  /** Chosen slots in order, including slots without a live reference. */
  chosen: (DecisionObjectView | null)[];
  keep?: KeepTargetView | null;
}

export interface DecisionContextView {
  pending?: string[];
  recent_facts: string[];
  actor: number;
  stage: string;
  instruction: string;
  source: DecisionObjectView | null;
  targets: DecisionTargetView[];
  reserved_sacrifice: DecisionObjectView | null;
  mana_cost: string | null;
  mana_progress?: { remaining: string; floating: string } | null;
  /** Life the pending payment costs. */
  life_cost?: number;
  chosen_mode: number | null;
  /** `source` is being announced, so it is on the stack by the rules (CR 601.2a, 602.2a). */
  announcing?: 'spell' | 'activated_ability';
  /** Contributions paid or reserved for the pending cost, in chosen order. */
  paid?: PaidView[];
  /** Targets of committed spell copies, in resolution order. */
  copy_order?: DecisionObjectView[];
  retarget?: RetargetView | null;
}

export interface StackEntryView {
  mana_spent?: number;
  combat_damage_to_players?: number[];
  ability_resolutions?: number;
  id: number;
  kind: string;
  controller: number;
  label: string;
  /** A spell's object id: the `id` of its card in the owner's `stack` list. Absent in older frames. */
  object_id?: number;
  source_permanent?: number;
  /** An ability's source while that exact appearance is in a public zone other
   *  than the stack: the `id` the board draws for it. Absent once it has left. */
  source_object?: number;
  ability_index?: number;
  chosen_mode?: number;
  /** What the spell or ability targets, in the order chosen. */
  targets?: SubjectRef[];
  /** The announced value of X, when above zero. */
  x?: number;
  /** The player or permanent a Sneak spell enters attacking. */
  sneak_defender?: SubjectRef;
  /** A prepare spell, including copies of a prepare spell. */
  from_prepared?: boolean;
  /** A spell cast with flashback, exiled as it leaves the stack. */
  flashback?: boolean;
  /** The keyword whose alternative cost paid for the spell, such as `Harmonize`. */
  cast_with?: string;
  /** The creature type chosen as the spell was cast. */
  chosen_creature_type?: string | null;
  /** Effective colors when a global effect adds one (Painter's Servant). */
  colors?: string[] | null;
}

export interface PlayerControlView {
  player: number;
  controller: number;
  whole_turn: boolean;
  active: boolean;
  effective: boolean;
}

export interface CombatView {
  player_index: number;
  /** Absent means no additional attacker restriction; legal offers still govern. */
  attackers?: string;
  /** An additional main phase follows this combat. */
  followed_by_main?: boolean;
  /** Pending: begins after the current main phase, with no main phase between combats. */
  after_main?: boolean;
}

export interface ScheduleView {
  extra_turns: number[];
  resume_with?: number;
  current_combat?: CombatView;
  additional_combats: CombatView[];
  additional_upkeep_steps?: number;
  additional_end_steps?: number;
}

export interface Observation {
  /** Missing on historical captures means unknown, not an empty schedule. */
  schedule?: ScheduleView;
  player_controls?: PlayerControlView[];
  stack_objects?: StackEntryView[];
  decision_context?: DecisionContextView;
  definition_names?: Record<string, string>;
  game_over: boolean;
  won: boolean;
  turn: {
    turn_number: number;
    creature_died_this_turn?: boolean;
    day_night?: 'day' | 'night';
    phase: string;
    step: string;
    active_player_id: number;
    last_turn_player_id?: number | null;
    agent_player_id: number;
  };
  agent: PlayerState;
  opponent: PlayerState;
}

export interface ActionOption {
  index: number;
  type: string;
  focus: number[];
  /** Native yes/no declaration intent for combat prompts. */
  declared?: boolean | null;
  description: string;
}

export interface PromptView {
  id: number;
  actor: number;
  kind: string;
  title: string;
  instruction: string;
}

export interface ObjectRenderId {
  entity: number;
  incarnation: number;
}

export type SubjectRef =
  | { kind: 'object'; id: ObjectRenderId }
  | { kind: 'stack'; id: number }
  | { kind: 'player'; id: number };

export const OFFER_VERBS = [
  'cast',
  'play_land',
  'activate',
  'pass_priority',
  'declare_attackers',
  'declare_blockers',
  'choose',
  'pay',
  'special',
] as const;

export type OfferVerb = (typeof OFFER_VERBS)[number];

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
export type CandidateValue =
  | { kind: 'subject'; subject: SubjectRef }
  | { kind: 'mode'; key: string }
  | { kind: 'payment_plan'; id: string }
  | { kind: 'boolean'; value: boolean };

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
export interface Candidate {
  id: number;
  value: CandidateValue;
  label: string;
  help: string | null;
  preview: string | null;
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
export interface CandidateSource {
  id: number;
  depends_on: number[];
  initial: Candidate[] | null;
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
export type ChoiceStep =
  | {
      kind: 'select';
      role: number;
      label: string;
      candidates: CandidateSource;
      min: number;
      max: number;
      ordered: boolean;
      distinct: boolean;
    }
  | { kind: 'number'; role: number; label: string; min: number; max: number }
  | {
      kind: 'assign';
      role: number;
      label: string;
      sources: CandidateSource;
      destinations: CandidateSource;
      min_per_source: number;
      max_per_source: number;
    }
  | { kind: 'order'; role: number; label: string; candidates: CandidateSource }
  | {
      kind: 'payment';
      role: number;
      label: string;
      plans: CandidateSource;
      allow_auto: boolean;
    };

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
export type ChoiceAnswer =
  | { kind: 'candidates'; role: number; candidates: number[] }
  | { kind: 'number'; role: number; value: number }
  | { kind: 'assignments'; role: number; pairs: [number, number][] }
  | { kind: 'order'; role: number; candidates: number[] }
  | { kind: 'payment'; role: number; plan: string };

// Each offer binds one current native decision. Raw action_type/focus remain
// for retained readers and outside-game Learn candidate navigation.
export interface InteractionOffer {
  subjects?: OfferSubjectView[];
  /** Live in-zone copies folded into this offer, omitted when empty. */
  aliases?: SubjectRef[];
  id: number;
  actor: number;
  verb: OfferVerb;
  source: SubjectRef | null;
  label: string;
  help: string | null;
  choices: ChoiceStep[];
  confirm_label: string;
  action_type: string;
  focus: number[];
}

export interface ExperienceFrame {
  protocol: ProtocolVersion;
  match_id: string;
  revision: number;
  frame_hash: string;
  content_hash: string;
  asset_manifest_hash: string;
  status: AuthorityStatus;
  prompt: PromptView | null;
  projection: Observation;
  offers: InteractionOffer[];
  winner: number | null;
  action_space: string;
  stops: StopsConfig;
  deck_names?: DeckNames;
  asset_pack?: AssetPackReference | null;
  log?: LogLine[];
  auto_passed?: number;
}

export interface Command {
  command_id: string;
  match_id: string;
  expected_revision: number;
  prompt_id: number;
  offer_id: number;
  answers: ChoiceAnswer[];
}

export interface CommandReceipt {
  command_id: string;
  actor: number;
  accepted_at: number;
  resulting_revision: number;
  resulting_frame_hash: string;
}

export const PROTOCOL_VERSION = 1 as const;
export type ProtocolVersion = typeof PROTOCOL_VERSION;

export const AUTHORITY_STATUSES = [
  'ready',
  'thinking',
  'resolving',
  'reconnecting',
  'game_over',
] as const;
export type AuthorityStatus = (typeof AUTHORITY_STATUSES)[number];

export const PRESENTATION_IMPORTANCES = [
  'ambient',
  'normal',
  'emphasized',
  'critical',
] as const;
export type PresentationImportance = (typeof PRESENTATION_IMPORTANCES)[number];

export const PRESENTATION_KIND_NAMES = [
  'cast',
  'targeted',
  'resolved',
  'damage',
  'destroyed',
  'died',
  'attack_group',
  'blocked',
  'turn_started',
  'land_played',
  'drew',
  'mill_skipped',
  'milled',
  'discarded',
  'revealed',
  'activated',
  'triggered',
  'ability_resolved',
  'countered',
  'passed',
  'counters',
  'searched',
  'looked',
  'sacrificed',
  'lost',
  'life',
  'exiled',
  'day_night',
  'token_created',
  'pt_changed',
  'control_changed',
] as const;

export const PRESENTATION_RULES = [
  'draw_step',
  'cleanup',
  'lethal_damage',
  'zero_toughness',
  'zero_loyalty',
  'zero_defense',
  'legend_rule',
  'unattached_aura',
  'role_rule',
  'zero_life',
  'empty_library',
  'poison',
  'illegal_targets',
] as const;
/** The state-based, turn-based, or resolution rule (CR 704.5, 504, 514, 608.2b) that did what an event tells. */
export type PresentationRule = (typeof PRESENTATION_RULES)[number];

export type LookAction = 'scry' | 'surveil';

/**
 * Protocol-v1 semantic theater. Targeted/resolved are the first explicit
 * additions beyond the original design sketch, because a target choice and a
 * spell leaving the stack must not be reconstructed from snapshot diffs.
 */
export type PresentationKind =
  | { kind: 'drew'; player: number; object?: ObjectRenderId }
  | {
      kind: 'cast';
      object: ObjectRenderId;
      controller: number;
      stack: number;
    }
  | {
      kind: 'targeted';
      source: SubjectRef;
      target: SubjectRef;
    }
  | {
      kind: 'resolved';
      stack: number;
    }
  | {
      kind: 'damage';
      source: SubjectRef | null;
      target: SubjectRef;
      amount: number;
    }
  | {
      kind: 'destroyed';
      objects: ObjectRenderId[];
    }
  | {
      /** Actual creature death, including lethal damage and zero toughness. */
      kind: 'died';
      objects: ObjectRenderId[];
    }
  | {
      kind: 'attack_group';
      attackers: ObjectRenderId[];
      defender: SubjectRef;
    }
  | {
      kind: 'blocked';
      attacker: ObjectRenderId;
      blockers: ObjectRenderId[];
    }
  | {
      kind: 'turn_started';
      player: number;
      turn_number: number;
    }
  | {
      kind: 'land_played';
      object: ObjectRenderId;
      player: number;
    }
  | { kind: 'mill_skipped'; player: number; count: number }
  | { kind: 'milled'; player: number; objects: ObjectRenderId[] }
  | {
      kind: 'discarded';
      objects: ObjectRenderId[];
      player: number;
    }
  | {
      /** Cards revealed to every player, by name: a reveal has no public object. */
      kind: 'revealed';
      cards: string[];
      player: number;
    }
  | {
      kind: 'activated';
      source: ObjectRenderId;
      controller: number;
      stack: number;
    }
  | {
      kind: 'triggered';
      source: ObjectRenderId;
      controller: number;
      stack: number;
    }
  | {
      /** An activated or triggered ability began to resolve. */
      kind: 'ability_resolved';
      source: ObjectRenderId;
      stack: number;
    }
  | {
      /** A spell or ability left the stack without resolving. */
      kind: 'countered';
      stack: number;
    }
  | {
      /** A player passed priority. */
      kind: 'passed';
      player: number;
    }
  | {
      kind: 'counters';
      object: ObjectRenderId;
      counter: string;
      count: number;
      /** The permanent's count of that kind after. */
      total: number;
    }
  | {
      kind: 'searched';
      player: number;
    }
  | {
      kind: 'looked';
      player: number;
      action: LookAction;
    }
  | {
      kind: 'sacrificed';
      objects: ObjectRenderId[];
      player: number;
    }
  | {
      kind: 'lost';
      player: number;
    }
  | {
      /** Life gained (positive `amount`) or lost other than by damage; `total` after. */
      kind: 'life';
      player: number;
      amount: number;
      total: number;
    }
  | {
      kind: 'exiled';
      objects: ObjectRenderId[];
    }
  | {
      /** It became day or night (CR 732.2). */
      kind: 'day_night';
      to: 'day' | 'night';
    }
  | {
      kind: 'token_created';
      objects: ObjectRenderId[];
      player: number;
    }
  | {
      kind: 'pt_changed';
      objects: ObjectRenderId[];
      power: number;
      toughness: number;
    }
  | {
      kind: 'control_changed';
      object: ObjectRenderId;
      controller: number;
      returned: boolean;
    };

export interface PresentationEvent {
  seq: number;
  from_revision: number;
  to_revision: number;
  caused_by: string | null;
  group: number;
  importance: PresentationImportance;
  suggested_ms: number;
  sound: string | null;
  kind: PresentationKind;
  /** The earlier event on this track this one follows from; absent for a root. */
  cause?: number;
  rule?: PresentationRule;
  labels?: Partial<Pick<PresentationLabels, 'objects' | 'stacks' | 'object_keys' | 'stack_keys'>>;
}

export interface FrameUpdate {
  base_revision: number;
  frame: ExperienceFrame;
  presentation: PresentationEvent[];
  receipt: CommandReceipt | null;
  /** Compatibility narration stays outside the immutable canonical frame. */
  log?: LogLine[];
  auto_passed?: number;
  /** The person's board after each step of this batch, as patches back from the frame (`board/boards.ts`). */
  boards?: StepBoardPatch[];
}

/** One step board on the wire: the board after presentation events `first`..`last`. */
export interface StepBoardPatch {
  first: number;
  last: number;
  /** A `PatchNode` (`board/boards.ts`) onto the board after this one, or the frame's. */
  patch: unknown;
}

export interface RecoveryEnvelope {
  protocol: ProtocolVersion;
  engine_version: string;
  content_hash: string;
  asset_manifest_hash: string;
  reason: RecoveryReason;
  frame: ExperienceFrame;
  /** Sequence address of the first tail event, or the next sequence when empty. */
  presentation_cursor: number;
  presentation_tail: PresentationEvent[];
  accepted_commands: CommandReceipt[];
  replay_cursor: number;
  checkpoint: string | null;
}

/** Root of the checked-in Rust-generated cross-language fixture. */
export interface ProtocolV1ConformanceBundle {
  recovery: RecoveryEnvelope;
  command: Command;
}

export const RECOVERY_REASONS = [
  'initial_connect',
  'explicit_resync',
  'revision_gap',
  'reconnect',
  'duplicate_command',
  'stale_command',
  'authority_restart',
] as const;
export type RecoveryReason = (typeof RECOVERY_REASONS)[number];

export interface CommandRejection {
  command_id: string;
  code: string;
  message: string;
  current_revision: number;
  current_prompt: number | null;
  refused?: import('./decision-group').DecisionGroupRefusal | null;
}

/** One line of the server's narration: either player's move, an automated action, or a system note, in the turn it was taken. */
export interface LogLine {
  actor: 'hero' | 'villain' | 'auto' | 'system';
  turn: number;
  text: string;
}

/** One move of the board's log; automation is its own actor, never the person's. */
export interface GameLogEntry {
  id: string;
  actor: 'hero' | 'villain' | 'auto' | 'system';
  /** The turn the move was made in; null for notes outside any turn. */
  turn: number | null;
  text: string;
}

export interface PolicyRuntimeIdentity {
  id: string;
  provider: string;
  runner: string;
  artifacts: Record<string, string>;
  config: Record<string, unknown>;
  supports_search: boolean;
  contract_version?: number;
}

export interface RecordedPlayer {
  seat: number;
  player_id: string;
  kind: 'human' | 'bot';
  name: string;
  deck: string;
  /** The deck's display name ("GW Allies"); the recording index supplies it. */
  deck_name?: string;
  version: string | null;
  inference: (Record<string, unknown> & { runtime?: PolicyRuntimeIdentity }) | null;
}

export interface GameSummary extends TraceSummary {
  /** `active` is a game in progress; a legacy record may still say `interrupted`. */
  status: 'active' | 'completed' | 'stopped';
  /** An unfinished played game: `/?game=<id>` takes it up again. */
  resumable: boolean;
  ended_at: string | null;
  players: RecordedPlayer[];
  origin: string;
  record_version: number;
  revision: number | null;
  /** The game's numbers once it is over and has been counted (`$lib/numbers`). */
  numbers?: GameNumbers | null;
}

export interface TraceSummary {
  id: string;
  timestamp: string | null;
  winner: number | null;
  end_reason: string | null;
  num_events: number;
}

export type VillainType = 'passive' | 'random' | 'search' | 'policy';

// Provider-authored presentation from GET /api/opponents.
export interface TrainedOpponent {
  supports_search?: boolean;
  search_reason?: string | null;
  policy?: PolicyRuntimeIdentity;
  sha256: string;
  name: string;
  /** How it decides: "scripted", "checkpoint", "search". */
  kind?: string;
  producer: string;
  group: string;
  details: { label: string; value: string }[];
  available: boolean;
  reason: string | null;
  recommended?: boolean;
  summary?: string | null;
  trained_settings?: Record<string, number> | null;
  aliases?: string[];
}

export interface BuiltinOpponentEntry {
  id: string;
  name: string;
  kind: string;
  group: string;
  summary: string;
  requires_open_decklists: boolean;
}

export interface SettingsFitReport {
  status: 'match' | 'mismatch' | 'unknown';
  summary: string | null;
  warnings: string[];
}

export interface OpponentCatalog {
  extension?: string | null;
  watch_players?: string[];
  default_opponent?: string;
  builtins?: BuiltinOpponentEntry[];
  opponents: TrainedOpponent[];
  catalog_error: string | null;
}

export interface OpponentConfig {
  villain_type: VillainType;
  villain_sims?: number;
  opponent_sha256?: string;
}

/** What a game recorded about its policy; an unrecorded value is absent. */
export interface CheckpointProvenance {
  policy?: PolicyRuntimeIdentity;
  source?: string | null;
  world?: string | null;
  model?: string | null;
  step?: number | null;
}

/** A registered policy in the opponent's seat; `base_sha256` names it without its search wrapper. */
export interface GameOpponent { name: string; sha256: string; producer?: string; base_sha256?: string | null }

export interface TraceConfig {
  opponent?: GameOpponent | null;
  opponent_checkpoint?: CheckpointProvenance | null;
  watch_players?: string[] | null;
  mirror?: import('./search').SearchConfig | null;
  hero_deck: Record<string, number>;
  villain_deck: Record<string, number>;
  villain_type: string;
  seed?: number | null;
  hero_deck_name?: string;
  villain_deck_name?: string;
  hero_sideboard?: Record<string, number>;
  villain_sideboard?: Record<string, number>;
  villain_sims?: number | null;
  villain_checkpoint?: string | null;
  villain_deterministic?: boolean;
  asset_pack?: AssetPackReference | null;
  decklists?: Decklists;
}

/** Open: both players know each other's main deck and sideboard. Closed: neither. */
export type Decklists = 'open' | 'closed';

export interface AssetPackReference {
  id: string;
  version: string;
  manifest_sha256: string;
}

// Display names for the current matchup, echoed by the server on every
// observation/game_over payload.
export interface DeckNames {
  hero: string;
  villain: string;
}

export interface TraceEvent {
  auto?: boolean;
  actor: 'hero' | 'villain';
  observation: Observation;
  actions: ActionOption[];
  action: number;
  action_description: string;
  reward: number;
  /** Optional for backwards compatibility with traces written before v1. */
  presentation?: PresentationEvent[];
}

export interface Trace {
  players?: RecordedPlayer[];
  record_version?: number;
  origin?: string;
  id?: string;
  config: TraceConfig;
  events: TraceEvent[];
  final_observation: Observation;
  winner: number | null;
  end_reason: string;
  timestamp: string;
}

/** Viewer-safe names captured from authoritative projections around a beat. */
export interface PresentationLabels {
  object_keys?: Record<string, string>;
  stack_keys?: Record<string, string>;
  objects: Record<string, string>;
  players: Record<string, string>;
  stacks: Record<string, string>;
}

export type StopSide = 'my' | 'opponent';

// Effective priority-stop configuration; the server echoes this on every
// observation/game_over payload (see gui/server.py: _stops_payload).
export interface StopsConfig {
  my: string[];
  opponent: string[];
  stop_on_stack: boolean;
  auto_pass: boolean;
}

export type WorkStatus = {
  operation_id: string;
  sequence: number;
  kind: 'load' | 'choose' | 'search' | 'advance';
  started_at: number;
  state: 'running' | 'complete' | 'failed';
} & ({
  scope: 'setup';
  setup_id: string;
  loading_seat: number | null;
  match_id: null;
  revision: null;
  chooser: null;
} | {
  scope: 'match';
  setup_id: null;
  loading_seat: null;
  match_id: string;
  revision: number;
  chooser: number | null;
});

export type ServerMessage = (
  | { type: 'work_status'; game: string | null; work: WorkStatus }

  | ({
      recovery: RecoveryEnvelope;
      auto_passed?: number;
      boards?: StepBoardPatch[];
    } & (
      | { type: 'observation'; analysis?: { policy: import('./analysis').AnalysisPolicy } }
      | { type: 'game_over' }
    ))
  | ({ type: 'command_outcome' } & (
      | { status: 'accepted'; update: FrameUpdate }
      | {
          status: 'duplicate';
          receipt: CommandReceipt;
          recovery: RecoveryEnvelope;
        }
      | {
          status: 'rejected';
          rejection: CommandRejection;
          recovery?: RecoveryEnvelope;
        }
    ))
  | { type: 'error'; message: string; game_stopped?: boolean }
  | { type: 'control_error'; code: string; message: string }
  | { type: 'open_hands_state' }
  | import('./analysis').LiveAnalysisState
  | import('./analysis').LiveAnalysisMessage
) & {
  work?: WorkStatus | null;
  mirror_retry?: import('./search').PendingSearch | null;
  mirror?: import('./search').SearchConfig | null;
  /** The game this reply belongs to, with its opponent and the setup it was started with. */
  game?: string;
  opponent?: GameOpponent | null;
  opponent_label?: string | null;
  setup?: Record<string, unknown>;
  decision_group?: import('./decision-group').LiveDecisionGroup | null;
  /** The bot's hand beside this reply's frame while open hands is on; null while it is off. */
  open_hand?: OpenHand | null;
  launch?: string;
  launch_setup?: LaunchSetup;
};

export interface LaunchSetup {
  mirror?: import('./search').SearchConfig | null;
  hero_deck?: string;
  villain_deck?: string;
  villain_type: string;
  villain_sims?: number;
  opponent_sha256?: string;
  decklists: Decklists;
  deck_import?: { hero: { source: string; filename: string; name?: string }; villain: { source: string; filename: string; name?: string } };
}

/** The bot's hand as it holds it at `revision`, sent on `/ws/play` while open hands is on. Never part of a frame. */
export interface OpenHand {
  revision: number;
  hand: CardState[];
}

/** What the browser sends on `/ws/play` (`managym/academy/play_protocol.py`). */
export type ClientMessage =
  | { type: 'resume'; game: string; presentation_cursor?: number | null; take_over?: boolean }
  | { type: 'new_game'; config?: Record<string, unknown> }
  | { type: 'rematch'; game: string; intent: 'rematch' | 'swap_sides'; config?: Record<string, unknown> }
  | { type: 'swap_sides'; request_id: string; match_id: string; expected_revision: number }
  | { type: 'command'; command: Command }
  | { type: 'decision_group_command'; command: import('./decision-group').DecisionGroupCommand }
  | { type: 'pass_turn' }
  | { type: 'retry_mirror'; match_id: string; expected_revision: number }
  | { type: 'set_stops'; stops?: Record<string, string[]> | null; stop_on_stack?: boolean | null; auto_pass?: boolean | null }
  | { type: 'show_analysis'; shown: boolean; policy?: string | null }
  | { type: 'set_open_hands'; open: boolean };

export type ConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'reconnecting';
