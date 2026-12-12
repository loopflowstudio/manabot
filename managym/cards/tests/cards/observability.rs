//! Every mechanic reaches the policy three ways: match state through the
//! observation tensor (`agent::observation_encoder`), card
//! rules through learning tokens (`cards::tokens`), and both through the
//! LLM text (`manabot/semantic/text_observation.py`, guarded in Python).
//! Legacy `v11` tensor columns are frozen for `0.4.0` removal — do not widen
//! `observation_layout.rs`; record new state fields with `Seen::Via(...)` and
//! `Encoded::Excluded("v11 policy inputs are frozen")` while projecting them
//! into `Observation`, `Experience`, `Scene`, `text_observation`, and `Academy`.
//! The guards destructure or match exhaustively, with no wildcard, so a new
//! keyword, counter kind, `Observation`, `Permanent` or `Player` field, or
//! `Effect`, `Ability`, `TriggerCondition`, `StaticAbility` or `AdditionalCost`
//! variant does not compile until it
//! names where the policy sees it; every listed column is checked against the
//! row widths and every row column must be claimed. Directed tests put a game
//! into each state and check that the named column or token changes against
//! an otherwise equal baseline.
//! Viewer-safety tests check hidden cards change neither.

use managym::state::card::SourceQuality;
use managym::state::cost_modification::{CostModification, CostSubject};
use managym::state::permission::{PlayDuration, PlayScope, PlayTerms, StaticPlay};

use crate::support::game::move_card;
use crate::support::inspect::{current_object, zone_of};
use crate::support::{
    game::{
        clear_summoning_sickness, deck, five_color_setup, five_color_unfunded_setup,
        force_new_card_in_hand, move_to_hand, protection, put_onto_battlefield, until_end_of_turn,
        ur_lessons_setup, Scenario,
    },
    inspect::{card_of, library_card},
    play::{
        activate, cast, cast_card, choose, choose_mode, pass_until, resolve_top, settle,
        spend_colorless, tap_for_mana, target_opponent,
    },
};
use managym::agent::observation_layout::{
    action, card, fact, permanent, player, relation, stack, turn_state,
};
use managym::flow::zones::TransformCause;
use managym::state::ability::{
    AbilitySet, AbilitySlot, EntersUnder, ExileStop, ManaTypeSource, Modes, Program,
};
use managym::state::game_object::ObjectKind;
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        continuation::{
            delayed_event_code, ClauseTarget, ContinuationFrame, ManaOutput, VisibleReference,
            MAX_DELAYED_EVENT_CODE, RELATION_DIM,
        },
        observation::{
            ActionOption, ActionSpaceData, CardData, CardTypeData, CastPermissionData,
            CharacteristicsData, ContinuousEffectData, CopyData, EventData, Observation,
            PermanentData, PlayerData, PooledManaClassData, RestrictedManaData, SideboardCardData,
            SpellData, StackObjectData, StackTargetData, TurnData, KEYWORD_COUNT,
        },
        observation_encoder::{
            FactKind, ObservationEncoderConfig, CARD_DIM, FACT_DIM, PERMANENT_DIM, PLAYER_DIM,
            STACK_DIM, TURN_STATE_DIM,
        },
        observation_rows::InputRows,
        record_vocabulary::missing_program_tokens,
        shared_effects::{EffectMembership, EffectObject, SharedEffectData},
    },
    flow::{
        trigger::DelayedTriggerEvent,
        turn::{PlayerTurnHistory, StepKind, TurnState},
    },
    state::{
        effect::{Affected, CopyException, EffectDuration, MaxHandSize, Modification},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::Color,
        permanent::CounterKind,
        zone::ZoneType,
    },
};
use managym::{
    cards::{
        content_pack::default_content_pack,
        tokens::{
            catalog_tokens, definition_tokens, definition_tokens_unchecked, name_value,
            rules_tokens_unchecked, TokenKind,
        },
    },
    state::{
        ability::{
            Ability, Actor, AdditionalStep, Aggregate, AttackSize, BoundController, CastFrom,
            CastManaValue, CastWindow, Condition, DamageKind, DamageRecipientFilter, DayNight,
            DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue, Except,
            KeywordAction, LinkedChooser, LinkedExile, ObjectClause, ObjectProperty,
            ObjectSelector, PaymentCost, Per, PlayerQuantity, PlayerSelector, SpellTargetFilter,
            SpellTargetQuantifier, TargetRelation, TargetRequirement, TargetSpec, TriggerCondition,
            TriggerSubject, TurnOccurrence, TurnStep, Whose,
        },
        card::{
            ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost,
            AdditionalTriggerEvent, AdditionalTriggers, AlternativeCost, BlockRestriction,
            CardType, DamageRecipient, DamageSource, DamageTransform, EntryScope, GiftKind,
            InheritedAbilitySource, InsetSpell, Keyword, Keywords, ManaPaymentAssist,
            ObjectDefinition, PrintedCharacteristics, ReplacementEffect, Restriction,
            SacrificeCost, SetCharacteristics, StaticAbility, StaticKeywordGrant, StaticLandType,
            StaticRestriction, StaticScope, StaticTriggeredGrant, StaticTypeGrant,
            TriggeredManaAbility, TriggeredManaOutput,
        },
        mana::{Mana, ManaCost, ManaSpending},
        payment::How,
        permanent::Permanent,
        player::Player,
        predicate::{CardPredicate, SourceRelation},
        subtype::SubtypeCategory,
    },
    Game, PlayerConfig,
};
use std::collections::BTreeSet;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Where each piece of state is observed.

/// How the policy sees one state field.
#[derive(Clone, Copy, Debug)]
enum Seen {
    /// Permanent tensor column.
    Permanent(usize),
    /// Card tensor column.
    Card(usize),
    /// Player tensor columns `start..end`.
    Player(usize, usize),
    /// Fact rows of this kind (`FACT_*`).
    Fact(FactKind),
    /// Observed through another field named here.
    Via(&'static str),
    /// Changes which actions are legal (the action tensor), as described.
    Actions(&'static str),
    /// Never visible at a decision point, with the reason.
    Transient(&'static str),
    /// Object identity or bookkeeping rather than game state.
    Identity,
}

/// Evergreen keywords have fixed columns. Changeling, split second,
/// daybound, nightbound, storied, shroud and decayed use keyword facts.
fn keyword_columns(keyword: Keyword) -> Option<(usize, usize)> {
    Some(match keyword {
        Keyword::Changeling
        | Keyword::SplitSecond
        | Keyword::Daybound
        | Keyword::Nightbound
        | Keyword::Storied
        | Keyword::StartYourEngines
        | Keyword::Wither
        | Keyword::Decayed
        | Keyword::Infect
        | Keyword::Suspend
        | Keyword::Rebound
        | Keyword::Storm
        | Keyword::Shadow
        | Keyword::Fear
        | Keyword::Shroud => return None,
        Keyword::Flying => (card::FLYING, permanent::FLYING),
        Keyword::Reach => (card::REACH, permanent::REACH),
        Keyword::Haste => (card::HASTE, permanent::HASTE),
        Keyword::Flash => (card::FLASH, permanent::FLASH),
        Keyword::Vigilance => (card::VIGILANCE, permanent::VIGILANCE),
        Keyword::Trample => (card::TRAMPLE, permanent::TRAMPLE),
        Keyword::FirstStrike => (card::FIRST_STRIKE, permanent::FIRST_STRIKE),
        Keyword::DoubleStrike => (card::DOUBLE_STRIKE, permanent::DOUBLE_STRIKE),
        Keyword::Deathtouch => (card::DEATHTOUCH, permanent::DEATHTOUCH),
        Keyword::Lifelink => (card::LIFELINK, permanent::LIFELINK),
        Keyword::Defender => (card::DEFENDER, permanent::DEFENDER),
        Keyword::Menace => (card::MENACE, permanent::MENACE),
        Keyword::Hexproof => (card::HEXPROOF, permanent::HEXPROOF),
        Keyword::Indestructible => (card::INDESTRUCTIBLE, permanent::INDESTRUCTIBLE),
    })
}

fn permanent_fields(permanent: &Permanent) -> Vec<(&'static str, Seen)> {
    let Permanent {
        chosen: _,
        entered_face_down: _,

        transforms: _,
        id: _,
        object: _,
        controller: _,
        control_differs_from_entry: _,
        tapped: _,
        phased_out: _,
        designations: _,
        class_level: _,
        chosen_modes: _,
        chosen_modes_this_turn: _,
        without_continuous_control: _,
        damage: _,
        deathtouch_damage: _,
        entry_turn: _,
        history: _,
        timestamp: _,
        counters: _,
        attacking: _,
        spell_entry: _,
        attached_to: _,
        spent_abilities: _,
        loyalty_activated_this_turn: _,
        keyword_counter_timestamps: _,
    } = permanent;
    vec![
        (
            "chosen",
            Seen::Via("chosen color, creature type or card name fact"),
        ),
        ("id", Seen::Identity),
        (
            "entered_this_turn",
            Seen::Permanent(permanent::ENTERED_THIS_TURN),
        ),
        ("card", Seen::Permanent(permanent::DEFINITION)),
        (
            "manifested",
            Seen::Via("face_down column and viewer-specific definition and object reference"),
        ),
        ("controller", Seen::Permanent(permanent::IS_MINE)),
        (
            "control_differs_from_entry",
            Seen::Permanent(permanent::CONTROL_DIFFERS_FROM_ENTRY),
        ),
        ("transforms", Seen::Via("Transforms fact rows")),
        ("tapped", Seen::Permanent(permanent::TAPPED)),
        ("summoning_sick", Seen::Permanent(permanent::SUMMONING_SICK)),
        ("damage", Seen::Permanent(permanent::DAMAGE)),
        (
            "deathtouch_damage",
            Seen::Transient("the state-based action check consumes the record before priority"),
        ),
        (
            "dealt_damage_this_turn",
            Seen::Permanent(permanent::DEALT_DAMAGE_THIS_TURN),
        ),
        (
            "dealt_combat_damage",
            Seen::Permanent(permanent::DEALT_COMBAT_DAMAGE),
        ),
        ("timestamp", Seen::Permanent(permanent::TIMESTAMP)),
        ("counters", Seen::Fact(FactKind::Counter)),
        (
            "keyword_counter_timestamps",
            Seen::Fact(FactKind::KeywordCounterTimestamp),
        ),
        ("attacking", Seen::Permanent(permanent::ATTACKING)),
        (
            "spell_entry",
            Seen::Transient("its own entering trigger captures the spell's choices and payment"),
        ),
        ("attached_to", Seen::Permanent(permanent::ATTACHED_TO)),
        ("spent_abilities", Seen::Fact(FactKind::UsedAbility)),
        (
            "loyalty_activated_this_turn",
            Seen::Permanent(permanent::LOYALTY_ACTIVATED_THIS_TURN),
        ),
    ]
}

fn player_fields(player: &Player) -> Vec<(&'static str, Seen)> {
    let Player {
        id: _,
        index: _,
        deck: _,
        sideboard: _,
        known_hand: _,
        known_library: _,
        name: _,
        life: _,
        starting_life: _,
        drew_when_empty: _,
        enduring_story: _,
        speed: _,
        counters: _,
        mana_pool: _,
    } = player;
    vec![
        ("id", Seen::Identity),
        ("index", Seen::Identity),
        (
            "deck",
            Seen::Via("decklists tensor (main and unseen counts)"),
        ),
        (
            "sideboard",
            Seen::Via("decklists tensor (sideboard counts)"),
        ),
        ("known_hand", Seen::Via("known_hand tensor")),
        ("known_library", Seen::Via("known_library tensor")),
        ("name", Seen::Identity),
        ("life", Seen::Player(player::LIFE, player::IS_ACTIVE)),
        (
            "starting_life",
            Seen::Actions("activations gated on life above it are offered or withheld"),
        ),
        (
            "drew_when_empty",
            Seen::Transient("the player loses at the next state-based check"),
        ),
        (
            "enduring_story",
            Seen::Player(player::ENDURING_STORY, player::ENDURING_STORY + 1),
        ),
        (
            "speed",
            Seen::Via("Observation, Experience, Scene, text, and Academy (v11 frozen)"),
        ),
        ("counters", Seen::Fact(FactKind::Counter)),
        (
            "mana_pool",
            Seen::Player(player::MANA_WHITE, player::RESTRICTED_LESSON_WHITE),
        ),
    ]
}

/// A witness's record form: fixed amounts only.
fn resolved(modification: &Modification<EffectValue>) -> Modification {
    modification.resolve(|value| match value {
        EffectValue::Fixed(amount) => *amount,
        other => panic!("witness amounts are fixed: {other:?}"),
    })
}

/// One value of every `Modification` variant, with whether it affects a
/// player.
fn modification_witnesses() -> Vec<(bool, Modification<EffectValue>)> {
    let pack = default_content_pack();
    let definition_id = pack.definition_id("Gray Ogre").unwrap();
    let copy = std::sync::Arc::new(managym::state::game_object::CopiableValues {
        definition_id: Some(definition_id),
        definition: pack.definition(definition_id).unwrap().clone(),
        faces: None,
        copy_overrides_faces: false,
        copy: None,
    });
    let permanent = |modification| (false, modification);
    let mut witnesses = vec![
        permanent(Modification::Copy(copy)),
        (
            true,
            Modification::StateBasedActionDoesntApply(
                managym::state::card::StateBasedAction::LegendRule,
            ),
        ),
        permanent(Modification::SetCreatureTypes(vec!["Bear".into()])),
        permanent(Modification::AddTypes(vec![CardType::Artifact])),
        permanent(Modification::LoseLandTypes),
        permanent(Modification::SetTypes {
            types: vec![CardType::Land],
            subtypes: vec![],
        }),
        permanent(Modification::SetColors([Color::Red].into_iter().collect())),
        permanent(Modification::SetChosenColor),
        permanent(Modification::AddChosenColor),
        permanent(Modification::AddChosenCreatureType),
        permanent(Modification::AddColors([Color::Blue].into_iter().collect())),
        permanent(Modification::GrantActivated(Box::default())),
        permanent(Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
        }))),
        permanent(Modification::GrantStatic(Box::new(
            StaticAbility::controller_has(Modification::MaxHandSize(MaxHandSize::Unlimited)),
        ))),
        permanent(Modification::SwitchPt),
        permanent(Modification::LoseNonManaAbilities),
        permanent(Modification::AddSubtypes(vec!["Ally".into()])),
        permanent(Modification::BecomeCreature),
        permanent(Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))),
        permanent(Modification::Nonlegendary),
        permanent(Modification::Legendary),
        permanent(Modification::LoseAllAbilities),
        permanent(Modification::Firebending(2)),
        permanent(Modification::base_pt(Some(4), None)),
        permanent(Modification::pump(2, 1)),
        permanent(Modification::Saddled),
        (true, Modification::Hexproof),
        permanent(Modification::LoseKeywords(Keywords::of(&[
            Keyword::Hexproof,
        ]))),
        permanent(Modification::replacement(
            ReplacementEffect::exile_this_instead_of_dying(),
        )),
        permanent(Modification::replacement(ReplacementEffect::Regenerate)),
        permanent(Modification::replacement(ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::This,
            kind: DamageKind::Combat,
            transform: DamageTransform::PreventAll,
        })),
        permanent(Modification::replacement(ReplacementEffect::ExileInstead)),
        permanent(Modification::replacement(
            ReplacementEffect::ExileOnResolve {
                counter: CounterKind::Dream,
            },
        )),
        (true, Modification::KeepUnspentMana(Color::Red)),
        (true, Modification::MaxHandSize(MaxHandSize::Unlimited)),
        (true, Modification::AdditionalLandPlay),
        (true, Modification::LoyaltyAtInstantSpeed(Box::default())),
        (true, Modification::NextCreatureCastFlash),
        (true, Modification::NextSpellFree(Box::default())),
        (true, Modification::NextSpellHasStorm(Box::default())),
        (
            true,
            Modification::CreatureRule(
                managym::state::card::CreatureRule::AssignDamageWithAbsolutePower,
            ),
        ),
        permanent(Modification::BlockRestriction(Box::new(
            BlockRestriction::CantBeBlockedBy(Default::default()),
        ))),
        (
            true,
            Modification::SpellCost(std::sync::Arc::new(CostModification::reduce(
                CostSubject::spells(Default::default()),
                1,
            ))),
        ),
        (
            true,
            Modification::NextSpellCost(std::sync::Arc::new(CostModification::reduce(
                CostSubject::spells(Default::default()),
                1,
            ))),
        ),
        (
            true,
            Modification::replacement(ReplacementEffect::Skip {
                who: Actor::You,
                what: managym::state::card::Skipped::CombatPhases,
            }),
        ),
        (true, Modification::LifeTotalCantChange),
        (true, Modification::CantGainLife),
        (true, Modification::CantDraw),
        (true, Modification::CastOnlyFromHand),
        (true, Modification::CastOnlyAsSorcery),
        permanent(Modification::RemoveTypes(vec![CardType::Creature])),
        (true, Modification::CantCastOrActivateNonmana),
        (true, Modification::FirstCoinFlipWins),
        (true, Modification::ReuseExhaustOnceEachTurn),
        (true, Modification::ExtraPowerUpActivation),
        (true, Modification::SeesOpponentsHands),
        (true, Modification::PayLifeForMana(Color::Black)),
        (true, Modification::SpendAnyManaToCast(Box::default())),
        (true, Modification::CantLoseAndOpponentsCantWin),
        (true, Modification::DamageLifeFloor),
        (true, Modification::CantActivatePowerUp),
        (true, Modification::CantCast(Box::default())),
        (
            true,
            Modification::CantCastMoreThan {
                spells: Box::default(),
                each_turn: 1,
            },
        ),
        permanent(Modification::Control),
        permanent(Modification::HasAbilitiesOfSource),
        permanent(Modification::SetName("Humble Merchant".into())),
        permanent(Modification::AllCreatureTypes),
        permanent(Modification::GrantEmbalm),
        permanent(Modification::TriggersAdditionalTime),
        permanent(Modification::NoManaCost),
        (
            true,
            Modification::replacement(ReplacementEffect::MultiplyTokens {
                multiplier: 2,
                controlled_by: Actor::You,
            }),
        ),
        (
            true,
            Modification::replacement(ReplacementEffect::ModifyCounters {
                controlled_by: Actor::You,
                effects_only: false,
                kind: None,
                predicate: CardPredicate::default(),
                multiplier: 1,
                additional: 1,
                who: Actor::AnyPlayer,
            }),
        ),
        (true, Modification::DamageCantBePrevented(DamageKind::Any)),
        (true, Modification::NothingCanBeCountered),
        (true, Modification::EachCreatureAttacksAndAvoidsController),
        permanent(Modification::replacement(
            ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: None,
            },
        )),
    ];
    witnesses.extend(
        Restriction::ALL
            .into_iter()
            .map(|kind| permanent(Modification::Restriction(kind))),
    );
    witnesses
}

/// The fact-row duration code of each `EffectDuration`; no wildcard.
fn duration_code(duration: EffectDuration) -> f32 {
    match duration {
        EffectDuration::EndOfTurn => 1.0,
        EffectDuration::Indefinite => 2.0,
        EffectDuration::WhileYouControlSource => 3.0,
        EffectDuration::UntilYourNextTurn => 4.0,
        EffectDuration::UntilSourceCastFromExile => 5.0,
        EffectDuration::ControllersNextUntapStep => 6.0,
        EffectDuration::WhileSourceOnBattlefield => 7.0,
        EffectDuration::UntilEndOfYourNextTurn => 8.0,
        EffectDuration::WhileAffectedHasCounter(_) => 9.0,
        EffectDuration::EndOfCombat => 10.0,
        EffectDuration::YourNextUntapStep => 11.0,
        EffectDuration::WhileYouControlAffected => 12.0,
        EffectDuration::WhileSourceTapped => 13.0,
    }
}

/// The token each `ObjectSelector` contributes; no wildcard.
fn selector_token(selector: &ObjectSelector) -> &'static str {
    match selector {
        ObjectSelector::This => "ObjectSelector::This",
        ObjectSelector::Affected => "ObjectSelector::Affected",
        ObjectSelector::ClauseTarget(_) => "ObjectSelector::ClauseTarget",
        ObjectSelector::AllTargets => "ObjectSelector::AllTargets",
        ObjectSelector::Target(_) => "ObjectSelector::Target",
        ObjectSelector::Targets => "ObjectSelector::Targets",
        ObjectSelector::TargetAndSameName(_) => "ObjectSelector::TargetAndSameName",
        ObjectSelector::Triggering => "ObjectSelector::Triggering",
        ObjectSelector::TriggeringSpellTargets => "ObjectSelector::TriggeringSpellTargets",
        ObjectSelector::Stack { .. } => "ObjectSelector::Stack",
        ObjectSelector::Attached => "ObjectSelector::Attached",
        ObjectSelector::AttachedTo(_) => "ObjectSelector::AttachedTo",
        ObjectSelector::CanEquip { .. } => "ObjectSelector::CanEquip",
        ObjectSelector::CreatedThisWay => "ObjectSelector::CreatedThisWay",
        ObjectSelector::Amassed => "ObjectSelector::Amassed",
        ObjectSelector::LibraryTop(_) => "ObjectSelector::LibraryTop",
        ObjectSelector::LibraryTopOf { .. } => "ObjectSelector::LibraryTopOf",
        ObjectSelector::LibraryExceptBottom => "ObjectSelector::LibraryExceptBottom",
        ObjectSelector::ExiledWithSource => "ObjectSelector::ExiledWithSource",
        ObjectSelector::Remembered => "ObjectSelector::Remembered",
        ObjectSelector::Grantor => "ObjectSelector::Grantor",
        ObjectSelector::Moved => "ObjectSelector::Moved",
        ObjectSelector::CountersPutThisWay => "ObjectSelector::CountersPutThisWay",
        ObjectSelector::CardsThisWay => "ObjectSelector::CardsThisWay",
        ObjectSelector::DamagedThisWay => "ObjectSelector::DamagedThisWay",
        ObjectSelector::Selected => "ObjectSelector::Selected",
        ObjectSelector::DrawnThisTurn => "ObjectSelector::DrawnThisTurn",
        ObjectSelector::Unselected => "ObjectSelector::Unselected",
        ObjectSelector::Paid(_) => "ObjectSelector::Paid",
        ObjectSelector::Matching { .. } => "ObjectSelector::Matching",
        ObjectSelector::Zone(_) => "ObjectSelector::Zone",
        ObjectSelector::OutsideGame => "ObjectSelector::OutsideGame",
        ObjectSelector::ZoneOf { .. } => "ObjectSelector::ZoneOf",
        ObjectSelector::Union(_) => "ObjectSelector::Union",
        ObjectSelector::Players(_) => "ObjectSelector::Players",
        ObjectSelector::NextSpellYouCast => "ObjectSelector::NextSpellYouCast",
        ObjectSelector::Chosen { .. } => "ObjectSelector::Chosen",
        ObjectSelector::Each { .. } => "ObjectSelector::Each",
    }
}

fn selector_witnesses() -> Vec<ObjectSelector> {
    vec![
        ObjectSelector::Affected,
        ObjectSelector::This,
        ObjectSelector::target(TargetSpec::creature()),
        ObjectSelector::Targets,
        ObjectSelector::ClauseTarget(0),
        ObjectSelector::AllTargets,
        ObjectSelector::TargetAndSameName(Some(Box::new(TargetSpec::creature()))),
        ObjectSelector::Triggering,
        ObjectSelector::TriggeringSpellTargets,
        ObjectSelector::Stack {
            controller: Actor::Opponent,
        },
        ObjectSelector::Attached,
        ObjectSelector::AttachedTo(Box::new(ObjectSelector::target(TargetSpec::creature()))),
        ObjectSelector::CanEquip {
            equipment: Box::new(ObjectSelector::Remembered),
            hosts: Box::new(ObjectSelector::each_you_control(CardPredicate::subtype(
                "Samurai",
            ))),
        },
        ObjectSelector::CreatedThisWay,
        ObjectSelector::Amassed,
        ObjectSelector::Remembered,
        ObjectSelector::LibraryExceptBottom,
        ObjectSelector::ExiledWithSource,
        ObjectSelector::Grantor,
        ObjectSelector::Moved,
        ObjectSelector::CountersPutThisWay,
        ObjectSelector::CardsThisWay,
        ObjectSelector::DamagedThisWay,
        ObjectSelector::Selected,
        ObjectSelector::DrawnThisTurn,
        ObjectSelector::Unselected,
        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(3))),
        ObjectSelector::Paid(How::Sacrificed),
        ObjectSelector::Matching {
            of: Box::new(ObjectSelector::CardsThisWay),
            predicate: Box::new(CardPredicate::creature()),
            in_zone: None,
        },
        ObjectSelector::Zone(ZoneType::Hand),
        ObjectSelector::OutsideGame,
        ObjectSelector::ZoneOf {
            player: PlayerSelector::target(TargetSpec::opponent()),
            zone: ZoneType::Library,
        },
        ObjectSelector::ZoneOf {
            player: PlayerSelector::TargetClause(0),
            zone: ZoneType::Hand,
        },
        ObjectSelector::Union(vec![ObjectSelector::This, ObjectSelector::Selected]),
        ObjectSelector::Players(PlayerSelector::You),
        ObjectSelector::NextSpellYouCast,
        ObjectSelector::another_chosen(CardPredicate::creature()),
        ObjectSelector::Each {
            clause: Box::new(ObjectClause::creature_you_control()),
            controller: None,
            except: None,
            max_mana_value: Some(Box::new(EffectValue::X)),
            exact_mana_value: None,
            max_toughness: None,
        },
        ObjectSelector::graveyard(Actor::AnyPlayer, CardPredicate::creature()),
    ]
}

/// The token each `Except` contributes; no wildcard.
fn except_token(except: &Except) -> &'static str {
    match except {
        Except::This => "Except::This",
        Except::Triggering => "Except::Triggering",
        Except::Moved => "Except::Moved",
        Except::Target => "Except::Target",
        Except::CreatedThisWay => "Except::CreatedThisWay",
        Except::Remembered => "Except::Remembered",
        Except::SelectedAndKin => "Except::SelectedAndKin",
        Except::Matching { .. } => "Except::Matching",
    }
}

/// The token each `PlayerSelector` contributes; no wildcard.
fn player_selector_token(player: &PlayerSelector) -> &'static str {
    match player {
        PlayerSelector::You => "PlayerSelector::You",
        PlayerSelector::EachOpponent => "PlayerSelector::EachOpponent",
        PlayerSelector::EachPlayer => "PlayerSelector::EachPlayer",
        PlayerSelector::TriggeringPlayer => "PlayerSelector::TriggeringPlayer",
        PlayerSelector::TriggeringPlayersOpponents => "PlayerSelector::TriggeringPlayersOpponents",
        PlayerSelector::TriggeringController => "PlayerSelector::TriggeringController",
        PlayerSelector::TargetClause(_) => "PlayerSelector::TargetClause",
        PlayerSelector::Target(_) => "PlayerSelector::Target",
        PlayerSelector::TargetController => "PlayerSelector::TargetController",
        PlayerSelector::TargetOwner => "PlayerSelector::TargetOwner",
        PlayerSelector::Accepting => "PlayerSelector::Accepting",
        PlayerSelector::Declining => "PlayerSelector::Declining",
        PlayerSelector::EnchantedPlayer => "PlayerSelector::EnchantedPlayer",
        PlayerSelector::SourceOwner => "PlayerSelector::SourceOwner",
        PlayerSelector::OwnerOf(_) => "PlayerSelector::OwnerOf",
        PlayerSelector::DamagedThisWay => "PlayerSelector::DamagedThisWay",
    }
}

fn player_selector_witnesses() -> Vec<PlayerSelector> {
    vec![
        PlayerSelector::You,
        PlayerSelector::EachOpponent,
        PlayerSelector::EachPlayer,
        PlayerSelector::TriggeringPlayer,
        PlayerSelector::TriggeringPlayersOpponents,
        PlayerSelector::TriggeringController,
        PlayerSelector::target(TargetSpec::player()),
        PlayerSelector::TargetClause(0),
        PlayerSelector::TargetController,
        PlayerSelector::TargetOwner,
        PlayerSelector::OwnerOf(Box::new(ObjectSelector::ExiledWithSource)),
        PlayerSelector::Accepting,
        PlayerSelector::Declining,
        PlayerSelector::EnchantedPlayer,
        PlayerSelector::SourceOwner,
        PlayerSelector::DamagedThisWay,
    ]
}

/// Turn-scoped state. Per-player turn history reaches each player's row.
fn turn_fields(turn: &TurnState) -> Vec<(&'static str, Seen)> {
    let TurnState {
        player_controls: _,
        active_player: _,
        turn_number: _,
        turns_completed: _,
        phase_segments_completed: _,
        lands_played: _,
        casts,
        history,
        graveyard_arrivals: _,
        drawn_this_turn: _,
        entered_this_turn: _,
        ability_uses_this_turn: _,
        attacks_this_turn: _,
        crewed_this_turn: _,
        counters_put_this_turn: _,
        damage_pairs: _,
        combat_hit_sources: _,
        ability_resolutions_this_turn: _,
        extra_turns: _,
        extra_turns_begun: _,
        beginning: _,
        resume_with: _,
        additional_combats: _,
        combat_followed_by_main: _,
        extra_main_resume: _,
        additional_upkeep_steps: _,
        additional_end_steps: _,
        in_additional_upkeep: _,
        combat_attackers: _,
        day_night: _,
        current_phase: _,
        current_step: _,
        step_initialized: _,
        turn_based_actions_complete: _,
        cleanup_priority: _,
        active_drew_this_step: _,
    } = turn;
    let managym::flow::turn::TurnCasts {
        this_turn: _,
        unidentified: _,
        cast_in_earlier_turn: _,
        previous,
    } = casts.as_ref();
    if let Some(previous) = previous.as_deref() {
        let managym::flow::turn::CompletedTurn {
            active_player: _,
            casts: _,
            unidentified: _,
            history: _,
        } = previous;
    }
    let PlayerTurnHistory {
        attacked: _,
        permanents_sacrificed: _,
        land_entered: _,
        cards_drawn: _,
        bent: _,
        life_gains: _,
        mana_spent_casting: _,
        life_gained: _,
        creatures_died: _,
        permanents_left: _,
        nonland_permanents_left: _,
        warped_this_turn: _,
        loyalty_abilities_activated: _,
        exhaust_abilities_activated: _,
        speed_trigger_fired: _,
        cards_discarded: _,
        cards_from_library_to_graveyard: _,
        scried: _,
        surveilled: _,
        proliferated: _,
        flipped_coin: _,
        plays_outside_hand: _,
        cards_left_graveyard: _,
        cards_put_into_exile: _,
        tokens_created: _,
        dilemmas_faced: _,
        permanents_returned_to_hand: _,
        plus_one_counters_put_on_creatures: _,
        counters_put_on_creatures: _,
        searched_library: _,
        noncombat_damage_taken: _,
        combat_damage_taken: _,
        equip_abilities_activated: _,
        max_attack_batch_power: _,
        combat_phases: _,
        end_steps: _,
        life_lost: _,
    } = history[0];
    vec![
        ("player_controls", Seen::Via("v5 relations kind 13: controller, affected player, duration, active/pending, creation order")),
        ("drawn_this_turn", Seen::Via("recorded draw history on viewer-authorized hand cards")),
        ("attacks_this_turn", Seen::Via("exact attacking permanent")),
        ("active_player", Seen::Player(player::IS_ACTIVE, player::LIBRARY_COUNT)),
        (
            "turn_number",
            Seen::Player(player::TURN, player::TURN + 1),
        ),
        (
            "lands_played",
            Seen::Via("the land-play action is offered only while one remains"),
        ),
        (
            "day_night",
            Seen::Player(player::IS_DAY, player::IS_NIGHT + 1),
        ),
        (
            "casts.this_turn",
            Seen::Via("player_turn_state column 1 (PlayerData.spells_cast)"),
        ),
        ("casts.unidentified", Seen::Via("PlayerData.spells_cast")),
        ("history.exhaust_abilities_activated", Seen::Via("player turn state")),
        (
            "history.speed_trigger_fired",
            Seen::Transient("the engine queues the speed trigger itself; it is never offered as a choice"),
        ),
        ("history.equip_abilities_activated", Seen::Via("player turn state")),
        ("history.max_attack_batch_power", Seen::Via("player turn state")),
        ("history.combat_phases", Seen::Via("player turn state")),
        ("history.end_steps", Seen::Via("player turn state")),
        ("history.flipped_coin", Seen::Via("player turn state")),
        ("history.plays_outside_hand", Seen::Via("player turn state")),
        ("history.cards_left_graveyard", Seen::Via("PlayerData.turn_history")),
        ("history.cards_put_into_exile", Seen::Via("PlayerData.turn_history")),
        (
            "history.tokens_created",
            Seen::Via("Scene turn facts and the optional replacement offer that reads it"),
        ),
        ("history.dilemmas_faced", Seen::Via("Scene turn facts")),
        ("history.permanents_returned_to_hand", Seen::Via("Scene turn facts")),
        ("casts.previous.casts", Seen::Via("PlayerData.spells_cast_last_turn")),
        ("casts.previous.unidentified", Seen::Via("PlayerData.spells_cast_last_turn")),
        ("casts.previous.active_player", Seen::Via("TurnData.last_turn_player_id")),
        (
            "history",
            Seen::Via("each player's history columns, listed next"),
        ),
        (
            "extra_turns",
            Seen::Player(player::EXTRA_TURNS, player::EXTRA_TURNS + 1),
        ),
        ("extra_turns_begun", Seen::Via("Scene player facts")),
        ("casts.cast_in_earlier_turn", Seen::Via("Scene player facts")),
        (
            "beginning",
            Seen::Via("the scheduled-turn continuation program until the turn starts, then its records and delayed triggers"),
        ),
        (
            "additional_combats",
            Seen::Player(
                player::ADDITIONAL_COMBATS,
                player::ADDITIONAL_COMBATS + 1,
            ),
        ),
        (
            "additional_end_steps",
            Seen::Player(
                player::ADDITIONAL_END_STEPS,
                player::ADDITIONAL_END_STEPS + 1,
            ),
        ),
        (
            "combat_attackers",
            Seen::Actions("attack offers omit creatures the additional combat excludes"),
        ),
        (
            "resume_with",
            Seen::Via("the player after the interrupted turn: the extra-turn columns and the active player"),
        ),
        (
            "history.life_gained", Seen::Via("player turn state"),
        ),
        (
            "history.creatures_died", Seen::Via("player turn state"),
        ),
        (
            "history.permanents_left", Seen::Via("player turn state"),
        ),
        (
            "history.nonland_permanents_left", Seen::Via("player turn state"),
        ),
        (
            "history.warped_this_turn", Seen::Via("player turn state"),
        ),
        (
            "history.loyalty_abilities_activated", Seen::Via("player turn state"),
        ),
        (
            "history.cards_discarded", Seen::Via("player turn state"),
        ),
        (
            "history.cards_from_library_to_graveyard", Seen::Via("player turn state"),
        ),
        (
            "history.scried", Seen::Via("player turn state"),
        ),
        (
            "history.surveilled", Seen::Via("player turn state"),
        ),
        (
            "history.searched_library", Seen::Via("player turn state"),
        ),
        (
            "history.noncombat_damage_taken", Seen::Via("player turn state"),
        ),
        (
            "history.combat_damage_taken", Seen::Via("player turn state"),
        ),
        (
            "casts.previous.history", Seen::Via("preceding turn's noncombat damage in player turn state"),
        ),
        (
            "history.mana_spent_casting",
            Seen::Via("mana_spent_casting fact on the player"),
        ),
        (
            "history.life_gains",
            Seen::Via("life_gains fact on the player"),
        ),
        (
            "history.cards_drawn",
            Seen::Player(player::CARDS_DRAWN, player::CARDS_DRAWN + 1),
        ),
        (
            "history.bent",
            Seen::Player(player::BENT_WATER, player::BENT_WATER + 4),
        ),
        (
            "history.life_lost",
            Seen::Via("player_turn_state column 0"),
        ),
        (
            "entered_this_turn",
            Seen::Via("permanent column entered_this_turn while the permanent is on the battlefield"),
        ),
        (
            "graveyard_arrivals",
            Seen::Via("card column put_into_graveyard_this_turn, card_turn_state (from_battlefield_this_turn), and mayhem cast offers for discarded cards (play route codes 7 and 9)"),
        ),
        (
            "history.attacked",
            Seen::Player(player::ATTACKED, player::ATTACKED + 1),
        ),
        (
            "history.permanents_sacrificed",
            Seen::Player(player::PERMANENTS_SACRIFICED, player::PERMANENTS_SACRIFICED + 1),
        ),
        (
            "history.land_entered",
            Seen::Player(player::LAND_ENTERED, player::LAND_ENTERED + 1),
        ),
        (
            "ability_triggers_this_turn",
            Seen::Via("used once-each-turn limits on permanent rows"),
        ),
        (
            "damage_pairs", Seen::Via("damage source and recipient relation"),
        ),
        (
            "counters_put_this_turn",
            Seen::Via("counter_put_this_turn fact rows on the permanent and the put_lore_counter_on_source term of each play grant"),
        ),
        (
            "crewed_this_turn",
            Seen::Via("crewer and crewed Vehicle relation"),
        ),
        (
            "combat_hit_sources",
            Seen::Via("combat_damage_source facts on the damaged player's row"),
        ),
        (
            "ability_resolutions_this_turn",
            Seen::Via("ability_resolution facts on live sources and prior resolutions on stack rows"),
        ),
        ("current_phase", Seen::Player(player::PHASE_BEGINNING, player::STEP_UNTAP)),
        ("current_step", Seen::Player(player::STEP_UNTAP, player::GRAVEYARD_LESSONS)),
        ("step_initialized", Seen::Identity),
        ("turn_based_actions_complete", Seen::Identity),
        ("cleanup_priority", Seen::Identity),
        (
            "active_drew_this_step",
            Seen::Via("the draw step's turn-based draw precedes its priority: the step and the cards-drawn column"),
        ),
    ]
}

// One list drives both the exhaustive match and the witness coverage check.
macro_rules! effect_variants {
    ($($variant:ident $(as $serialized:ident)?),+ $(,)?) => {
        fn effect_token(effect: &Effect) -> &'static str {
            match effect {
                $(Effect::$variant { .. } => effect_variants!(@name $variant $($serialized)?),)+
            }
        }

        const EFFECT_TOKENS: &[&str] = &[$(effect_variants!(@name $variant $($serialized)?)),+];
    };
    // Tokens carry the serialized variant name.
    (@name $variant:ident) => {
        concat!("Effect::", stringify!($variant))
    };
    (@name $variant:ident $serialized:ident) => {
        concat!("Effect::", stringify!($serialized))
    };
}

effect_variants! {
    CreateTokenCopy,
    ExileMeldPair,
    MeldExiled,
    Transform,
    SetDayNight,
    ControlPlayer,
    TakeExtraTurn,
    ChangeSpeed,
    WinGame,
    LoseGame,
    EndTheTurn,
    AdditionalCombatPhase,
    AdditionalStep,
    Paradigm,
    PayLifeBid,
    EachPlayerChooses,
    NameAndExileFromTargetPlayer,
    ExileNamed,
    SearchAndExileNamed,
    OptionalManaPaymentX,
    MayExileTriggeringWithSource,
    ChooseExiledWithSource,
    HaveAbilitiesOf,
    ApplyContinuous,
    ShareAbilities,
    OptionalPayment,
    Sacrifice,
    DrainLife,
    ExchangeLifeTotals,
    SetLifeTotal,
    RevealTopCrossLoseLife,
    MillCards,
    MillUntil,
    SelectObjects as SelectCards,
    TargetClause,
    SelectTargetRequirement,
    Destroy,
    DiscardHand,
    Discard,
    Reveal,
    RevealUntil,
    ExileUntil,
    If,
    RepeatWhile,
    DealDamage,
    Counter,
    DrawCards,
    EachPlayerMay,
    ChooseValue,
    OpponentChoosesRevealed,
    LoseLife,
    CreateEmblem,
    MayCast,
    CreateToken,
    Amass,
    Endure,
    PutCounters,
    AddSpellEntryCounters,
    PutCountersFrom,
    MoveCounters,
    Train,
    Move,
    Prepare,
    Unprepare,
    Harness,
    Suspect,
    PhaseOut,
    Tap,
    Untap,
    Unattach,
    RemoveAllCounters,
    GainLife,
    Repeat,
    OnNthResolutionThisTurn,
    Scry,
    ManifestDread,
    SeparatePiles,
    Proliferate,
    AddCounterOfEachKind,
    AddAnotherCounter,
    RememberChoice,
    FlipCoins,
    RollDie,
    Surveil,
    RevealLibraryTop,
    PutTopCardsInHand,
    Learn,
    May,
    ChooseOne,
    DiscardCards,
    CounterUnlessPays,
    Earthbend,
    AddMana,
    ForEachTarget,
    Simultaneously,
    Airbend,
    GrantPlay,
    ExileLinked,
    CumulativeUpkeep,
    ShuffleLibrary,
    ShuffleAndPlace,
    ShuffleIntoLibrary,
    ShuffleGraveyardIntoLibrary,
    OwnerPutsIntoLibrary,
    RevealHandDiscardChosen,
    MayOnceEachTurn,
    WhenYouDo,
    Attach,
    DistributeCountersToTappedOpponentCreatures,
    CreateDelayedTrigger,
    ForPlayer,
    RestoreController,
    ForEachColor,
    BindColor,
    GainControl,
    ExchangeControl,
    CopyTriggeringObject,
    CopySpell,
    BecomeCopy,
    ChangeTarget,
    AddOneColorManaValue,
    AddManaCombination,
    AddManaPerColor,
    AddManaOfType,
    Fight,
    RemoveCounters,
    Remember,
    SetClassLevel,
    RecordSourceChoice,
    MayLookAtWhileExiled,
    Connive,
    ChooseDamageSource,
}

/// One value of every `Effect` variant.
fn effect_witnesses() -> Vec<Effect> {
    let creature = CardPredicate::creature;
    let target = || TargetSpec::creature();
    let value = || {
        ObjectSelector::each_you_control(CardPredicate {
            with_counter: Some(CounterKind::PlusOnePlusOne),
            ..CardPredicate::creature()
        })
        .count()
    };
    let draw = || vec![Effect::draw_cards(EffectValue::Fixed(1))];
    vec![
        Effect::Amass {
            subtype: "Goblin".into(),
            token: "token.goblin_army".into(),
            count: EffectValue::X,
        },
        Effect::CreateTokenCopy {
            count: 1.into(),
            of: ObjectSelector::target(TargetSpec::creature()),
            exceptions: vec![CopyException::Nonlegendary],
            tapped: false,
            tapped_and_attacking: false,
        },
        Effect::BecomeCopy {
            what: ObjectSelector::This,
            of: ObjectSelector::Triggering,
            exceptions: vec![],
            retain_ability: true,
            duration: None,
        },
        Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1)),
        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
        Effect::PutCountersFrom {
            from: ObjectSelector::Triggering,
            on: ObjectSelector::This,
        },
        Effect::MoveCounters {
            from: ObjectSelector::This,
            to: ObjectSelector::target(target()),
            kind: Some(CounterKind::PlusOnePlusOne),
            count: EffectValue::X,
        },
        Effect::AddSpellEntryCounters {
            spell: ObjectSelector::Triggering,
            kind: CounterKind::PlusOnePlusOne,
            amount: ObjectSelector::Triggering
                .property(ObjectProperty::ColorsSpent, Aggregate::Sum),
        },
        Effect::Train,
        Effect::ShareAbilities {
            among: ObjectSelector::Each {
                clause: Box::new(ObjectClause::creature_you_control()),
                controller: None,
                except: None,
                max_mana_value: None,
                exact_mana_value: None,
                max_toughness: None,
            },
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Fear]),
            protection: true,
            landwalk: true,
            duration: EffectDuration::EndOfTurn,
        },
        Effect::may_sacrifice(CardPredicate::creature(), true),
        Effect::exile_linked(
            ObjectSelector::target(target()),
            LinkedExile::UntilSourceLeaves,
        ),
        Effect::tap(ObjectSelector::Attached),
        Effect::untap(ObjectSelector::This),
        Effect::unattach(ObjectSelector::This),
        Effect::Prepare {
            what: ObjectSelector::This,
        },
        Effect::Unprepare {
            what: ObjectSelector::Attached,
        },
        Effect::Harness {
            what: ObjectSelector::This,
        },
        Effect::Suspect {
            what: ObjectSelector::This,
        },
        Effect::PhaseOut {
            what: ObjectSelector::This,
        },
        Effect::Connive {
            what: ObjectSelector::This,
        },
        Effect::Endure {
            what: ObjectSelector::This,
            count: EffectValue::X,
            token: "token.spirit_x_w".into(),
        },
        Effect::RemoveAllCounters {
            from: ObjectSelector::Attached,
            kind: Some(CounterKind::Bloodline),
        },
        Effect::RemoveCounters {
            from: ObjectSelector::target(target()),
            count: EffectValue::X,
            optional: true,
            chosen: None,
        },
        Effect::MayLookAtWhileExiled {
            what: ObjectSelector::Moved,
            viewer: managym::state::ability::ExileViewer::You,
            condition: None,
        },
        Effect::OptionalPayment {
            cost: Box::new(PaymentCost::waterbend(2)),
            if_paid: draw(),
            if_declined: vec![Effect::discard()],
        },
        Effect::mill(2),
        Effect::MillUntil {
            player: PlayerSelector::EachOpponent,
            predicate: Box::new(CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            }),
        },
        Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::CardsThisWay,
            predicate: Box::new(creature()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 0,
            max: EffectValue::Fixed(2),
            effects: draw(),
            if_declined: draw(),
            slot_per_color: false,
        },
        Effect::DrainLife { amount: value() },
        Effect::ExchangeLifeTotals {
            with: PlayerSelector::EachOpponent,
        },
        Effect::SetLifeTotal {
            who: PlayerSelector::You,
            amount: value(),
        },
        Effect::RevealTopCrossLoseLife {
            players: PlayerSelector::EachPlayer,
        },
        Effect::TargetClause {
            requirement: Box::new(TargetRequirement::one(target())),
            effects: draw(),
        },
        Effect::SelectTargetRequirement { index: 0 },
        Effect::destroy(ObjectSelector::target(target())),
        Effect::DiscardHand {
            who: PlayerSelector::EachOpponent,
        },
        Effect::Discard {
            who: PlayerSelector::target(TargetSpec::opponent()),
            count: 2.into(),
        },
        Effect::DiscardCards {
            what: ObjectSelector::Selected,
        },
        Effect::Reveal {
            what: ObjectSelector::Selected,
        },
        Effect::reveal_until_to(CardPredicate::creature(), ZoneType::Hand),
        Effect::ExileUntil {
            player: PlayerSelector::You,
            until: Box::new(ExileStop::Card(CardPredicate::creature())),
            max_mana_value: None,
            linked: false,
            effects: vec![],
        },
        Effect::If {
            condition: Box::new(Condition::YourTurn),
            then: draw(),
            otherwise: vec![],
        },
        Effect::deal_damage(value(), ObjectSelector::target(target())),
        Effect::Counter {
            what: ObjectSelector::target(TargetSpec::spell()),
            exile_if: Some(Box::new(CardPredicate::default())),
        },
        Effect::DrawCards {
            who: PlayerSelector::Accepting,
            count: value(),
        },
        Effect::EachPlayerMay { effects: draw() },
        Effect::ChooseValue {
            kind: managym::state::card::ValueChoiceKind::CreatureType,
            effects: draw(),
        },
        Effect::OpponentChoosesRevealed {
            from: ObjectSelector::Selected,
            count: 1,
            effects: draw(),
        },
        Effect::LoseLife {
            player: PlayerSelector::TriggeringPlayer,
            amount: EffectValue::Fixed(2),
        },
        Effect::CreateEmblem {
            key: "emblem.vivien_reid".into(),
        },
        Effect::MayCast(Box::new(CastWindow {
            if_none_cast: vec![Effect::gain_life(1)],
            ..CastWindow::new(CastFrom::Objects(ObjectSelector::Moved))
        })),
        Effect::MayCast(Box::new(
            CastWindow {
                mana_value: Some(CastManaValue::Below(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Mountain")).count(),
                )),
                ..CastWindow::new(CastFrom::UntilNonland)
            }
            .free(),
        )),
        Effect::MayCast(Box::new(CastWindow {
            any_number: true,
            ..CastWindow::new(CastFrom::EachLibraryTop).free()
        })),
        Effect::MayCast(Box::new(CastWindow {
            mana_value: Some(CastManaValue::TotalAtMost(6.into())),
            any_number: true,
            ..CastWindow::new(CastFrom::CopiesOf(ObjectSelector::Moved)).free()
        })),
        Effect::MayCast(Box::new(CastWindow::new(CastFrom::Cascade).free())),
        Effect::MayCast(Box::new(CastWindow {
            leave_stack: managym::state::permission::LeaveStack::ExileInsteadOfGraveyard,
            ..CastWindow::new(CastFrom::Graveyard)
        })),
        Effect::MayCast(Box::new(CastWindow {
            predicate: CardPredicate::card_type(CardType::Instant),
            ..CastWindow::new(CastFrom::Hand).free()
        })),
        Effect::MayCast(Box::new(CastWindow::new(CastFrom::LibraryTop).free())),
        Effect::MayCast(Box::new(CastWindow {
            predicate: CardPredicate::subtype("Ally"),
            ..CastWindow::new(CastFrom::ExiledWithSource { owner: Actor::You })
        })),
        Effect::create_tokens("token.clue", value()),
        Effect::gain_life(value()),
        Effect::Repeat {
            count: value(),
            effect: Box::new(Effect::CopyTriggeringObject),
        },
        Effect::RepeatWhile {
            effects: draw(),
            condition: Box::new(Condition::Moved),
            optional: false,
        },
        Effect::OnNthResolutionThisTurn {
            n: 2,
            effect: Box::new(Effect::draw_cards(EffectValue::Fixed(1))),
        },
        Effect::Scry { count: 1 },
        Effect::ManifestDread,
        Effect::SeparatePiles {
            look: 5,
            public: false,
        },
        Effect::surveil(1),
        Effect::Proliferate,
        Effect::AddCounterOfEachKind {
            what: ObjectSelector::This,
        },
        Effect::AddAnotherCounter {
            what: ObjectSelector::This,
            kind: None,
        },
        Effect::RememberChoice {
            on: ObjectSelector::This,
        },
        Effect::FlipCoins { count: 1 },
        Effect::RollDie { sides: 20 },
        Effect::RevealLibraryTop,
        Effect::PutTopCardsInHand { count: 1 },
        Effect::Learn,
        Effect::ChooseDamageSource {
            effects: vec![Effect::ApplyContinuous {
                affected: ObjectSelector::you(),
                modification: Modification::replacement(ReplacementEffect::ModifyDamage {
                    source: DamageSource::Selected,
                    recipient: DamageRecipient::This,
                    kind: DamageKind::Any,
                    transform: DamageTransform::PreventNext {
                        then: vec![Effect::Learn],
                    },
                }),
                duration: EffectDuration::EndOfTurn,
            }],
        },
        Effect::May { effects: draw() },
        Effect::ChooseOne {
            options: vec![draw(), vec![Effect::discard()]],
        },
        Effect::CounterUnlessPays {
            what: ObjectSelector::target(TargetSpec::spell()),
            x: None,
            cost: Box::new(PaymentCost::Mana(ManaCost::parse("{2}"))),
            exile_if: Some(Box::new(CardPredicate::default())),
            if_paid: draw(),
        },
        Effect::Earthbend {
            count: EffectValue::Fixed(1),
            what: ObjectSelector::target(TargetSpec::land_you_control()),
        },
        Effect::AddMana {
            mana: Mana::parse("R"),
            amount: EffectValue::ExcessDamage,
            until_end_of_combat: true,
        },
        Effect::ForEachTarget { effects: draw() },
        Effect::Simultaneously { effects: draw() },
        Effect::Airbend {
            what: ObjectSelector::Each {
                clause: Box::new(ObjectClause::creature()),
                controller: None,
                except: Some(Except::Target),
                max_mana_value: None,
                exact_mana_value: None,
                max_toughness: None,
            },
        },
        Effect::GrantPlay {
            what: ObjectSelector::Moved,
            until: PlayDuration::WhileInZone,
            terms: Box::new(PlayTerms {
                play_lands: true,
                spending: Some(ManaSpending::AnyColor),
                condition: Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Wizard")).count(),
                    1,
                )),
                ..PlayTerms::default()
            }),
            to_owner: false,
            keyword: Some(managym::state::permission::PlayKeyword::Harmonize),
        },
        Effect::Remember {
            what: ObjectSelector::chosen(CardPredicate::creature()),
        },
        Effect::SetClassLevel(2),
        Effect::RecordSourceChoice {
            what: ObjectSelector::Selected,
        },
        Effect::ExileLinked {
            chooser: LinkedChooser::Owner,
            zone: ZoneType::Battlefield,
            predicate: Box::new(CardPredicate {
                card_type: Some(CardType::Creature),
                ..Default::default()
            }),
            up_to: false,
            until: PlayDuration::WhileControllingSource,
            terms: Box::new(PlayTerms {
                own_turn_only: true,
                flash: true,
                spending: Some(managym::state::mana::ManaSpending::AnyType),
                ..PlayTerms::default()
            }),
            player: PlayerSelector::target(TargetSpec::opponent()),
        },
        Effect::CumulativeUpkeep {
            each: ManaCost::parse("{1}"),
        },
        Effect::ShuffleLibrary,
        Effect::shuffle_and_place(
            ObjectSelector::Selected,
            managym::state::ability::LibraryEnd::Top,
        ),
        Effect::ShuffleIntoLibrary {
            player: PlayerSelector::TargetClause(0),
            what: ObjectSelector::ClauseTarget(1),
        },
        Effect::ShuffleGraveyardIntoLibrary,
        Effect::OwnerPutsIntoLibrary {
            if_top: Vec::new(),
            top: false,
            target: Some(Box::new(TargetSpec::permanent(CardPredicate {
                card_types_any: vec![CardType::Creature, CardType::Enchantment],
                ..Default::default()
            }))),
        },
        Effect::RevealHandDiscardChosen {
            player: PlayerSelector::target(TargetSpec::opponent()),
            predicate: Box::new(CardPredicate {
                none_of: vec![
                    CardPredicate::card_type(CardType::Land),
                    CardPredicate::card_type(CardType::Instant),
                    CardPredicate::card_type(CardType::Sorcery),
                ],
                ..Default::default()
            }),
            optional: true,
        },
        Effect::MayOnceEachTurn { effects: draw() },
        Effect::WhenYouDo {
            x: None,
            program: draw().into(),
        },
        Effect::Fight {
            first: ObjectSelector::This,
            second: ObjectSelector::target(target()),
        },
        Effect::Attach {
            attachment: ObjectSelector::Remembered,
            what: ObjectSelector::target(TargetSpec::creature_you_control()),
            optional: false,
        },
        Effect::ExchangeControl {
            what: ObjectSelector::Targets,
        },
        Effect::DistributeCountersToTappedOpponentCreatures {
            kind: CounterKind::Stun,
            count: 3,
        },
        Effect::CreateDelayedTrigger {
            intervening_if: None,
            x: None,
            remember: None,
            event: DelayedEvent::Whenever(Box::new(TriggerCondition::dies(
                TriggerSubject::matching(Actor::AnyPlayer, CardPredicate::creature(), false),
            ))),
            frequency: DelayedFrequency::EachMatch,
            expiry: DelayedExpiry::ThisTurn,
            program: vec![Effect::gain_life(1)].into(),
        },
        Effect::ForPlayer {
            player: PlayerSelector::TargetController,
            effects: vec![Effect::discard()],
        },
        Effect::RestoreController(PlayerId(0)),
        Effect::ForEachColor {
            effects: vec![Effect::discard()],
        },
        Effect::BindColor {
            color: Some(Color::White),
            iterating: true,
        },
        Effect::EachPlayerChooses {
            from: ObjectSelector::each(ObjectClause::creature()),
            own: true,
            starting_with_you: true,
            chooser: PlayerSelector::EachPlayer,
            by_you: true,
            per_chooser: false,
            min: 0.into(),
            max: Some(1.into()),
            max_total_power: Some(4),
            effects: vec![Effect::Sacrifice {
                who: PlayerSelector::EachPlayer,
                what: ObjectSelector::Unselected,
                optional: false,
                exploit: false,
            }],
        },
        Effect::ExileMeldPair {
            partner: "Fang, Fearless l'Cie".into(),
        },
        Effect::MeldExiled {
            fronts: [
                "Vanille, Cheerful l'Cie".into(),
                "Fang, Fearless l'Cie".into(),
            ],
            result: "Ragnarok, Divine Deliverance".into(),
        },
        Effect::transform_this(),
        Effect::SetDayNight(DayNight::Night),
        Effect::ControlPlayer {
            player: PlayerSelector::target(TargetSpec::opponent()),
            duration: managym::state::ability::PlayerControlDuration::NextCombat,
        },
        Effect::take_extra_turn(),
        Effect::ChangeSpeed {
            player: PlayerSelector::You,
            delta: 1,
            floor: 1,
        },
        Effect::TakeExtraTurn {
            during: vec![Effect::LoseGame],
        },
        Effect::WinGame,
        Effect::LoseGame,
        Effect::EndTheTurn,
        Effect::AdditionalCombatPhase {
            attackers: Some(Box::new(CardPredicate::creature())),
            followed_by_main: false,
            after_main: true,
        },
        Effect::AdditionalStep {
            step: AdditionalStep::Upkeep,
        },
        Effect::Paradigm,
        Effect::PayLifeBid {
            token: "token.black_rat".to_string(),
        },
        Effect::NameAndExileFromTargetPlayer {
            player: PlayerSelector::target(TargetSpec::opponent()),
            count: Some(4),
            artifact_only: false,
        },
        Effect::SearchAndExileNamed {
            player: PlayerSelector::TargetController,
            named: ObjectSelector::target(TargetSpec::permanent(CardPredicate::card_type(
                CardType::Artifact,
            ))),
        },
        Effect::ExileNamed {
            name: "Gray Ogre".into(),
            player: PlayerSelector::target(TargetSpec::opponent()),
            count: Some(4),
        },
        Effect::OptionalManaPaymentX {
            min: 0,
            max: None,
            if_paid: vec![Effect::discard()],
        },
        Effect::MayExileTriggeringWithSource,
        Effect::ChooseExiledWithSource {
            predicate: Box::new(CardPredicate::creature()),
        },
        Effect::HaveAbilitiesOf {
            definition: managym::state::card::CardDefId(0),
        },
        Effect::GainControl {
            player: PlayerSelector::You,
            what: ObjectSelector::target(TargetSpec::creature()),
            duration: EffectDuration::EndOfTurn,
        },
        Effect::CopyTriggeringObject,
        Effect::CopySpell {
            what: ObjectSelector::Triggering,
            exceptions: Vec::new(),
            targets: managym::state::ability::CopyTargets::Each(
                ObjectSelector::each_other_you_control(CardPredicate::creature()),
            ),
        },
        Effect::ChangeTarget {
            may_keep: false,
            what: ObjectSelector::target(TargetSpec::spell_or_ability_with_single_target()),
        },
        Effect::AddOneColorManaValue {
            chosen_color: false,
            restriction: None,
            creature_purposes: vec![],
            amount: ObjectSelector::each_you_control(CardPredicate::default()).property(
                ObjectProperty::Subtypes(SubtypeCategory::Creature),
                Aggregate::MostCommon,
            ),
        },
        Effect::AddManaCombination {
            amount: ObjectSelector::This
                .property(ObjectProperty::Power, Aggregate::Sum)
                .non_negative(),
            colors: [Color::Blue, Color::Red].into(),
            restriction: None,
        },
        Effect::AddManaCombination {
            amount: 2.into(),
            colors: Color::COLORS.into_iter().collect(),
            restriction: Some(managym::state::mana::ManaRestriction::OnlySpellsFrom(
                ZoneType::Exile,
            )),
        },
        Effect::AddManaPerColor {
            predicate: Box::new(creature()),
        },
        Effect::AddManaOfType {
            of: ManaTypeSource::ColorsAmong(Box::new(creature())),
        },
    ]
}

/// The token every triggered-ability condition contributes.
fn trigger_token(condition: &TriggerCondition) -> &'static str {
    match condition {
        TriggerCondition::AnyOf(_) => "TriggerCondition::AnyOf",
        TriggerCondition::WasCast { .. } => "TriggerCondition::WasCast",
        TriggerCondition::WasCreated { .. } => "TriggerCondition::WasCreated",
        TriggerCondition::Sacrificed { .. } => "TriggerCondition::Sacrificed",
        TriggerCondition::Exploits { .. } => "TriggerCondition::Exploits",
        TriggerCondition::Championed { .. } => "TriggerCondition::Championed",
        TriggerCondition::Trains { .. } => "TriggerCondition::Trains",
        TriggerCondition::OnceEachTurn { .. } => "TriggerCondition::OnceEachTurn",
        TriggerCondition::Expend(_) => "TriggerCondition::Expend",
        TriggerCondition::YouCycleThis => "TriggerCondition::YouCycleThis",
        TriggerCondition::YouCastThis => "TriggerCondition::YouCastThis",
        TriggerCondition::ChosenPlayerLoses => "TriggerCondition::ChosenPlayerLoses",
        TriggerCondition::State(_) => "TriggerCondition::State",
        TriggerCondition::SpellTargetsOnlyThis { .. } => "TriggerCondition::SpellTargetsOnlyThis",
        TriggerCondition::FromZone { .. } => "TriggerCondition::FromZone",
        TriggerCondition::EnteredOrCastFrom { .. } => "TriggerCondition::EnteredOrCastFrom",
        TriggerCondition::Prepared { .. } => "TriggerCondition::Prepared",
        TriggerCondition::EntersTheBattlefield { .. } => "TriggerCondition::EntersTheBattlefield",
        TriggerCondition::Transforms { .. } => "TriggerCondition::Transforms",
        TriggerCondition::ControlChanged { .. } => "TriggerCondition::ControlChanged",
        TriggerCondition::Dies { .. } => "TriggerCondition::Dies",
        TriggerCondition::Attacks { .. } => "TriggerCondition::Attacks",
        TriggerCondition::CrewsOrSaddles { .. } => "TriggerCondition::CrewsOrSaddles",
        TriggerCondition::Blocks { .. } => "TriggerCondition::Blocks",
        TriggerCondition::BecomesBlocked { .. } => "TriggerCondition::BecomesBlocked",
        TriggerCondition::BecomesTapped { .. } => "TriggerCondition::BecomesTapped",
        TriggerCondition::BecomesClassLevel(_) => "TriggerCondition::BecomesClassLevel",
        TriggerCondition::BecomesUntapped { .. } => "TriggerCondition::BecomesUntapped",
        TriggerCondition::TappedForMana { .. } => "TriggerCondition::TappedForMana",
        TriggerCondition::BecomesTargeted { .. } => "TriggerCondition::BecomesTargeted",
        TriggerCondition::LeavesTheBattlefield { .. } => "TriggerCondition::LeavesTheBattlefield",
        TriggerCondition::While { .. } => "TriggerCondition::While",
        TriggerCondition::InGraveyard { .. } => "TriggerCondition::InGraveyard",
        TriggerCondition::YourAttackingCreatureTriggers => {
            "TriggerCondition::YourAttackingCreatureTriggers"
        }
        TriggerCondition::NthCounter { .. } => "TriggerCondition::NthCounter",
        TriggerCondition::LastCounterRemoved { .. } => "TriggerCondition::LastCounterRemoved",
        TriggerCondition::Chapter { .. } => "TriggerCondition::Chapter",
        TriggerCondition::Casts { .. } => "TriggerCondition::Casts",
        TriggerCondition::Draws { .. } => "TriggerCondition::Draws",
        TriggerCondition::CopiesSpell { .. } => "TriggerCondition::CopiesSpell",
        TriggerCondition::ActivatesAbility { .. } => "TriggerCondition::ActivatesAbility",
        TriggerCondition::ActivatesLoyaltyAbility { .. } => {
            "TriggerCondition::ActivatesLoyaltyAbility"
        }
        TriggerCondition::GainsLife { .. } => "TriggerCondition::GainsLife",
        TriggerCondition::LosesLife { .. } => "TriggerCondition::LosesLife",
        TriggerCondition::PutsCountersOn { .. } => "TriggerCondition::PutsCountersOn",
        TriggerCondition::BeginningOf { .. } => "TriggerCondition::BeginningOf",
        TriggerCondition::Performs { .. } => "TriggerCondition::Performs",
        TriggerCondition::Discards { .. } => "TriggerCondition::Discards",
        TriggerCondition::PutIntoGraveyard { .. } => "TriggerCondition::PutIntoGraveyard",
        TriggerCondition::LeavesGraveyard { .. } => "TriggerCondition::LeavesGraveyard",
        TriggerCondition::PutIntoExile { .. } => "TriggerCondition::PutIntoExile",
        TriggerCondition::DealsCombatDamage { .. } => "TriggerCondition::DealsCombatDamage",
        TriggerCondition::DealsDamage { .. } => "TriggerCondition::DealsDamage",
        TriggerCondition::IsDealtDamage { .. } => "TriggerCondition::IsDealtDamage",
        TriggerCondition::PlaysExiledWithThis { .. } => "TriggerCondition::PlaysExiledWithThis",
        TriggerCondition::PlaysLand { .. } => "TriggerCondition::PlaysLand",
    }
}

fn trigger_witnesses() -> Vec<TriggerCondition> {
    let this = || TriggerSubject::This;
    let enters = || {
        Box::new(TriggerCondition::EntersTheBattlefield {
            subject: this(),
            per: managym_state::ability::Per::Object,
        })
    };
    vec![
        TriggerCondition::AnyOf(vec![
            TriggerCondition::EntersTheBattlefield {
                subject: this(),
                per: managym_state::ability::Per::Object,
            },
            TriggerCondition::dies(this()),
        ]),
        TriggerCondition::YouCycleThis,
        TriggerCondition::Transforms {
            subject: this(),
            into: Some(CardPredicate {
                named: Some("Huntmaster of the Fells".into()),
                ..Default::default()
            }),
            or_enters: true,
        },
        TriggerCondition::ControlChanged {
            subject: TriggerSubject::Remembered,
            from: Actor::You,
            to: Actor::AnyPlayer,
        },
        TriggerCondition::crews_or_saddles(this()),
        TriggerCondition::Blocks {
            subject: this(),
            attacker: None,
        },
        TriggerCondition::Blocks {
            subject: this(),
            attacker: Some(CardPredicate::default()),
        },
        TriggerCondition::BecomesBlocked {
            subject: this(),
            by: None,
        },
        TriggerCondition::BecomesBlocked {
            subject: this(),
            by: Some(CardPredicate {
                colors_any: vec![Color::White],
                ..Default::default()
            }),
        },
        TriggerCondition::WasCast {
            condition: enters(),
        },
        TriggerCondition::WasCreated {
            condition: enters(),
        },
        TriggerCondition::Casts {
            owner: Default::default(),
            who: Actor::Opponent,
            predicate: CardPredicate::creature(),
            nth: Some(2),
            targets: SpellTargetFilter::Any,
            cast_from: None,
            cast_outside_hand: false,
            not_owned_by_caster: false,
        },
        TriggerCondition::Casts {
            owner: Default::default(),
            who: Actor::You,
            predicate: CardPredicate::default(),
            nth: None,
            targets: SpellTargetFilter::Matches {
                quantifier: SpellTargetQuantifier::Any,
                player: None,
                permanent: Some(TriggerSubject::This),
            },
            cast_from: None,
            cast_outside_hand: false,
            not_owned_by_caster: false,
        },
        TriggerCondition::GainsLife {
            who: Actor::You,
            nth: Some(1),
        },
        TriggerCondition::LosesLife {
            who: Actor::Opponent,
        },
        TriggerCondition::PutsCountersOn {
            who: Actor::You,
            kind: Some(CounterKind::PlusOnePlusOne),
            subject: TriggerSubject::This,
            per: managym_state::ability::Per::Object,
            players: false,
            first_this_turn: false,
        },
        TriggerCondition::ActivatesAbility {
            who: Actor::You,
            source: CardPredicate::creature(),
            exhaust_only: true,
            nonmana_only: false,
        },
        TriggerCondition::Dies {
            subject: TriggerSubject::another(CardPredicate::creature()),
            per: Per::Batch,
        },
        TriggerCondition::Draws {
            who: Actor::AnyPlayer,
            nth: None,
        },
        TriggerCondition::ActivatesLoyaltyAbility {
            who: Actor::You,
            min_counters_removed: 2,
        },
        TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
        TriggerCondition::Performs {
            who: Actor::Opponent,
            any_of: vec![KeywordAction::Search],
        },
        TriggerCondition::Discards {
            who: Actor::AnyPlayer,
            per: Per::Batch,
            card: TriggerSubject::any(CardPredicate::default()),
        },
        TriggerCondition::Discards {
            who: Actor::You,
            per: Per::Object,
            card: TriggerSubject::This,
        },
        TriggerCondition::PutIntoGraveyard {
            whose: Actor::Opponent,
            predicate: CardPredicate::default(),
            except_from: Some(ZoneType::Battlefield),
            per: managym_state::ability::Per::Object,
        },
        TriggerCondition::LeavesGraveyard {
            whose: Actor::You,
            predicate: CardPredicate::creature(),
            per: Per::Object,
        },
        TriggerCondition::PutIntoExile {
            from: managym::state::zone::ZoneSet::of(&[ZoneType::Graveyard, ZoneType::Battlefield]),
        },
        TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::any(CardPredicate::creature()),
            to: Some(Actor::You),
            per: Per::Batch,
        },
        TriggerCondition::DealsDamage {
            kind: DamageKind::Noncombat,
            source: TriggerSubject::you_control(CardPredicate::default()),
            to: DamageRecipientFilter::Player(Actor::Opponent),
            per: managym_state::ability::Per::Object,
            min_amount: None,
        },
        TriggerCondition::DealsDamage {
            kind: DamageKind::Combat,
            source: TriggerSubject::you_control(CardPredicate::creature()),
            to: DamageRecipientFilter::Any,
            per: managym_state::ability::Per::Object,
            min_amount: None,
        },
        TriggerCondition::DealsDamage {
            kind: DamageKind::Combat,
            source: TriggerSubject::any(CardPredicate::creature()),
            to: DamageRecipientFilter::EnchantedPlayer,
            per: managym_state::ability::Per::Object,
            min_amount: None,
        },
        TriggerCondition::DealsDamage {
            kind: DamageKind::Any,
            source: this(),
            to: DamageRecipientFilter::Permanent(Box::new(TriggerSubject::any(CardPredicate {
                subtype: Some("Vampire".into()),
                ..Default::default()
            }))),
            per: managym_state::ability::Per::Object,
            min_amount: Some(4),
        },
        TriggerCondition::PlaysExiledWithThis { who: Actor::You },
        TriggerCondition::plays_land(
            Actor::AnyPlayer,
            CardPredicate::default()
                .with_source(SourceRelation::SharesCardTypeWithExiledWithSource),
        ),
        TriggerCondition::plays_land(Actor::You, CardPredicate::default())
            .from_zone(ZoneType::Exile),
        TriggerCondition::plays_land(Actor::You, CardPredicate::default()).from_outside_hand(),
        TriggerCondition::IsDealtDamage {
            subject: TriggerSubject::This,
            kind: DamageKind::Any,
        },
        TriggerCondition::IsDealtDamage {
            subject: TriggerSubject::you_control(CardPredicate::permanent()),
            kind: DamageKind::Combat,
        },
        TriggerCondition::Sacrificed {
            subject: TriggerSubject::another_you_control(CardPredicate::creature()),
        },
        TriggerCondition::Exploits {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            sacrificed: CardPredicate::nontoken(),
        },
        TriggerCondition::Championed {
            subject: this(),
            exiled: CardPredicate::subtype("Faerie"),
        },
        TriggerCondition::Trains { subject: this() },
        TriggerCondition::OnceEachTurn {
            condition: enters(),
        },
        TriggerCondition::EntersTheBattlefield {
            subject: this(),
            per: managym_state::ability::Per::Object,
        },
        TriggerCondition::dies(this()),
        TriggerCondition::attacks(this(), Per::Object),
        TriggerCondition::Blocks {
            subject: TriggerSubject::matching(
                Actor::Opponent,
                CardPredicate {
                    max_toughness: Some(1),
                    ..CardPredicate::creature()
                },
                false,
            ),
            attacker: None,
        },
        TriggerCondition::BecomesTapped {
            subject: this(),
            toward: None,
            per: managym_state::ability::Per::Object,
            first_this_turn: false,
        },
        TriggerCondition::BecomesUntapped {
            subject: TriggerSubject::Attached,
        },
        TriggerCondition::BecomesClassLevel(2),
        TriggerCondition::TappedForMana { subject: this() },
        TriggerCondition::BecomesTargeted {
            subject: this(),
            by: Actor::You,
            spell: Some(CardPredicate::subtype("Aura")),
            players: false,
            abilities_only: false,
            spells: true,
        },
        TriggerCondition::PutsCountersOn {
            who: Actor::You,
            kind: None,
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            per: managym_state::ability::Per::Object,
            players: false,
            first_this_turn: false,
        },
        TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
            to: None,
        },
        TriggerCondition::While {
            holds: Condition::YourTurn,
            condition: enters(),
        },
        TriggerCondition::SpellTargetsOnlyThis {
            predicate: CardPredicate::creature(),
        },
        TriggerCondition::FromZone {
            zone: ZoneType::Exile,
            condition: enters(),
        },
        TriggerCondition::EnteredOrCastFrom {
            zone: ZoneType::Graveyard,
            condition: enters(),
        },
        TriggerCondition::Prepared {
            condition: Box::new(TriggerCondition::casts(
                Actor::You,
                CardPredicate::default(),
            )),
        },
        TriggerCondition::InGraveyard {
            condition: Box::new(TriggerCondition::Draws {
                who: Actor::You,
                nth: Some(2),
            }),
        },
        TriggerCondition::YourAttackingCreatureTriggers,
        TriggerCondition::NthCounter {
            kind: CounterKind::Plan,
            nth: 7,
        },
        TriggerCondition::LastCounterRemoved {
            subject: TriggerSubject::This,
            kind: CounterKind::Time,
        },
        TriggerCondition::Chapter { chapter: 2 },
        TriggerCondition::YouCastThis,
        TriggerCondition::ChosenPlayerLoses,
        TriggerCondition::Expend(4),
        TriggerCondition::State(Condition::at_least(
            ObjectSelector::This
                .property(ObjectProperty::Counters(CounterKind::Page), Aggregate::Sum),
            4,
        )),
    ]
}

fn ability_token(ability: &Ability) -> &'static str {
    match ability {
        Ability::Triggered { .. } => "Ability::Triggered",
    }
}

/// The token every `Condition` variant contributes. No wildcard.
fn condition_token(condition: &Condition) -> &'static str {
    match condition {
        Condition::YourTurn => "Condition::YourTurn",
        Condition::HasEnduringStory => "Condition::HasEnduringStory",
        Condition::HasMaxSpeed => "Condition::HasMaxSpeed",
        Condition::DayNight(_) => "Condition::DayNight",
        Condition::DuringCombat => "Condition::DuringCombat",
        Condition::BeforeCombatDamage => "Condition::BeforeCombatDamage",
        Condition::DuringMainPhase => "Condition::DuringMainPhase",
        Condition::DuringEndStep => "Condition::DuringEndStep",
        Condition::FirstOfTurn(_) => "Condition::FirstOfTurn",
        Condition::Always => "Condition::Always",
        Condition::AnyGraveyardAtLeast { .. } => "Condition::AnyGraveyardAtLeast",
        Condition::ControlsDistinctNamesAtLeast { .. } => "Condition::ControlsDistinctNamesAtLeast",
        Condition::UnspentManaAtLeast { .. } => "Condition::UnspentManaAtLeast",
        Condition::SourceDamagedCreatureThisTurn => "Condition::SourceDamagedCreatureThisTurn",
        Condition::AttackedThisTurn(_) => "Condition::AttackedThisTurn",
        Condition::AttackedThisCombat(_) => "Condition::AttackedThisCombat",
        Condition::AttackingYou(_) => "Condition::AttackingYou",
        Condition::BentAllFourThisTurn => "Condition::BentAllFourThisTurn",
        Condition::PermanentEnteredThisTurn(_) => "Condition::PermanentEnteredThisTurn",
        Condition::PermanentLeftThisTurn { .. } => "Condition::PermanentLeftThisTurn",
        Condition::WarpedThisTurn { .. } => "Condition::WarpedThisTurn",
        Condition::CastThisTurn { .. } => "Condition::CastThisTurn",
        Condition::CastAnotherThisTurn(_) => "Condition::CastAnotherThisTurn",
        Condition::FirstSpellOfGame => "Condition::FirstSpellOfGame",
        Condition::AllOf(_) => "Condition::AllOf",
        Condition::Compare { .. } => "Condition::Compare",
        Condition::PerformedThisTurn { .. } => "Condition::PerformedThisTurn",
        Condition::SourceDealtCombatDamage => "Condition::SourceDealtCombatDamage",
        Condition::SourceDealtDamage => "Condition::SourceDealtDamage",
        Condition::DealtCombatDamageBy { .. } => "Condition::DealtCombatDamageBy",
        Condition::AnyOf(_) => "Condition::AnyOf",
        Condition::CastFrom { .. } => "Condition::CastFrom",
        Condition::Not(_) => "Condition::Not",
        Condition::Kicked => "Condition::Kicked",
        Condition::PaidToward(_) => "Condition::PaidToward",
        Condition::CastWithKeyword(_) => "Condition::CastWithKeyword",
        Condition::AllTargetsLegal => "Condition::AllTargetsLegal",
        Condition::TargetMatches { .. } => "Condition::TargetMatches",
        Condition::OwnsMeldPair { .. } => "Condition::OwnsMeldPair",
        Condition::SourceMatches(_) => "Condition::SourceMatches",
        Condition::SourceUnprepared => "Condition::SourceUnprepared",
        Condition::SourceHarnessed => "Condition::SourceHarnessed",
        Condition::SourceTapped => "Condition::SourceTapped",
        Condition::SourceAttackingAlone => "Condition::SourceAttackingAlone",
        Condition::SourceAttacking => "Condition::SourceAttacking",
        Condition::SourceSaddled => "Condition::SourceSaddled",
        Condition::TargetCardExiled(_) => "Condition::TargetCardExiled",
        Condition::TriggeringHadCounters => "Condition::TriggeringHadCounters",
        Condition::TriggeringMatches(_) => "Condition::TriggeringMatches",
        Condition::CardsThisWayMatch(_) => "Condition::CardsThisWayMatch",
        Condition::MovedMatching { .. } => "Condition::MovedMatching",
        Condition::ObjectsShareColor { .. } => "Condition::ObjectsShareColor",
        Condition::ObjectsShareCardType { .. } => "Condition::ObjectsShareCardType",
        Condition::AttachedTo { .. } => "Condition::AttachedTo",
        Condition::TriggeringSpellMatches(_) => "Condition::TriggeringSpellMatches",
        Condition::TriggeringSpellManaFrom(_) => "Condition::TriggeringSpellManaFrom",
        Condition::Moved => "Condition::Moved",
        Condition::WonFlip => "Condition::WonFlip",
        Condition::CountersPut => "Condition::CountersPut",
        Condition::PutCounterOnSourceThisTurn { .. } => "Condition::PutCounterOnSourceThisTurn",
        Condition::SourceClassLevel(_) => "Condition::SourceClassLevel",
        Condition::SourceClassLevelAtLeast(_) => "Condition::SourceClassLevelAtLeast",
        Condition::SourceChosenAnchorWord(_) => "Condition::SourceChosenAnchorWord",
        Condition::SourceOnBattlefield => "Condition::SourceOnBattlefield",
        Condition::RememberedAttackersAtYou(_) => "Condition::RememberedAttackersAtYou",
    }
}

/// One value of every `Condition` variant.
fn condition_witnesses() -> Vec<Condition> {
    vec![
        Condition::YourTurn,
        Condition::HasEnduringStory,
        Condition::HasMaxSpeed,
        Condition::DayNight(DayNight::Day),
        Condition::DuringCombat,
        Condition::BeforeCombatDamage,
        Condition::DuringMainPhase,
        Condition::DuringEndStep,
        Condition::FirstOfTurn(TurnOccurrence::EndStep),
        Condition::Always,
        Condition::AnyGraveyardAtLeast { count: 20 },
        Condition::ControlsDistinctNamesAtLeast {
            count: 1,
            predicate: CardPredicate::creature(),
        },
        Condition::UnspentManaAtLeast { count: 3 },
        Condition::SourceDamagedCreatureThisTurn,
        Condition::attacked_this_turn(),
        Condition::AttackedThisCombat(CardPredicate::creature()),
        Condition::AttackingYou(CardPredicate::creature()),
        Condition::PermanentEnteredThisTurn(CardPredicate::creature()),
        Condition::PermanentLeftThisTurn {
            who: Actor::You,
            nonland: false,
        },
        Condition::WarpedThisTurn {
            who: Actor::AnyPlayer,
        },
        Condition::CastThisTurn {
            who: Actor::You,
            spell: CardPredicate {
                card_types_any: vec![CardType::Instant, CardType::Sorcery],
                ..Default::default()
            },
        },
        Condition::CastAnotherThisTurn(CardPredicate::default()),
        Condition::FirstSpellOfGame,
        Condition::BentAllFourThisTurn,
        Condition::AllOf(vec![Condition::YourTurn]),
        Condition::Compare {
            left: Box::new(EffectValue::player(
                PlayerSelector::You,
                PlayerQuantity::LifeTotal,
            )),
            op: managym::state::ability::CompareOp::Ge,
            right: Box::new(1.into()),
        },
        Condition::PerformedThisTurn {
            who: Actor::You,
            any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
        },
        Condition::SourceDealtCombatDamage,
        Condition::SourceDealtDamage,
        Condition::PutCounterOnSourceThisTurn { kind: None },
        Condition::SourceClassLevel(2),
        Condition::SourceClassLevelAtLeast(2),
        Condition::DealtCombatDamageBy {
            who: Actor::Opponent,
            source: CardPredicate::creature(),
        },
        Condition::AnyOf(vec![Condition::YourTurn]),
        Condition::CastFrom {
            zone: Some(ZoneType::Hand),
            owner: Some(Actor::You),
        },
        Condition::not(Condition::YourTurn),
        Condition::Kicked,
        Condition::PaidToward(managym::state::payment::Toward::Alternative),
        Condition::CastWithKeyword(managym::state::permission::PlayKeyword::Mayhem),
        Condition::AllTargetsLegal,
        Condition::target_matches(CardPredicate::creature()),
        Condition::SourceHarnessed,
        Condition::OwnsMeldPair {
            partner: "Fang, Fearless l'Cie".into(),
        },
        Condition::SourceUnprepared,
        Condition::SourceTapped,
        Condition::SourceAttackingAlone,
        Condition::SourceAttacking,
        Condition::SourceSaddled,
        Condition::SourceMatches(CardPredicate {
            modified: true,
            ..CardPredicate::subtype("Scout")
        }),
        Condition::TargetCardExiled(CardPredicate::creature()),
        Condition::TriggeringHadCounters,
        Condition::TriggeringMatches(CardPredicate {
            attacking: true,
            ..CardPredicate::default()
        }),
        Condition::CardsThisWayMatch(CardPredicate::creature()),
        Condition::MovedMatching {
            whose: Default::default(),
            predicate: CardPredicate::creature(),
        },
        Condition::ObjectsShareColor {
            of: Box::new(ObjectSelector::CardsThisWay),
        },
        Condition::ObjectsShareCardType {
            of: Box::new(ObjectSelector::CardsThisWay),
        },
        Condition::TriggeringSpellMatches(CardPredicate::subtype("Lesson")),
        Condition::TriggeringSpellManaFrom(CardPredicate::subtype("Treasure")),
        Condition::AttachedTo {
            attachment: Box::new(ObjectSelector::This),
            host: Whose::controlled_by(Actor::You),
            predicate: CardPredicate::creature(),
        },
        Condition::Moved,
        Condition::WonFlip,
        Condition::CountersPut,
        Condition::SourceChosenAnchorWord("Abzan".into()),
        Condition::SourceOnBattlefield,
        Condition::RememberedAttackersAtYou(2),
    ]
}

/// One static ability or additional cost: its learning token, where its
/// effect is seen beyond that token, and the real card whose directed test in
/// `tests/cards/<file>.rs` runs it.
struct Witnessed {
    token: &'static str,
    seen: Seen,
    card: &'static str,
    file: &'static str,
    test: &'static str,
}

const fn witnessed(
    token: &'static str,
    seen: Seen,
    card: &'static str,
    file: &'static str,
    test: &'static str,
) -> Witnessed {
    Witnessed {
        token,
        seen,
        card,
        file,
        test,
    }
}

/// No wildcard: a new `StaticAbility` must be named here.
fn static_seen(ability: &StaticAbility) -> Witnessed {
    match ability {
        StaticAbility::HasChosenCreatureType => witnessed("StaticAbility::HasChosenCreatureType", Seen::Via("effective subtype and entry choice fact"), "Adaptive Automaton", "m12", "entry_choice_adaptive_automaton"),
        StaticAbility::HasChosenBasicLandType => witnessed("StaticAbility::HasChosenBasicLandType", Seen::Via("effective subtype and entry choice fact"), "Multiversal Passage", "spm", "multiversal_passage_is_the_chosen_type_and_asks_before_the_life_payment"),
        StaticAbility::BeginOnBattlefield => witnessed("StaticAbility::BeginOnBattlefield", Seen::Actions("retained opening card can enter"), "Leyline Axe", "fdn", "leyline_axe_moves_its_grants_when_equipped_again"),
        StaticAbility::BeginOnBattlefieldWith { .. } => witnessed("StaticAbility::BeginOnBattlefieldWith", Seen::Actions("retained opening card can enter, then the exile it owes"), "Gemstone Caverns", "tsp", "beginning_with_caverns_puts_a_luck_counter_on_it_and_exiles_a_card"),
        StaticAbility::AnyNumberInDeck => witnessed(
            "StaticAbility::AnyNumberInDeck",
            Seen::Via("the definition's learning tokens and the Constructed unlimited mask"),
            "Hare Apparent",
            "fdn",
            "hare_apparent_can_exceed_the_constructed_copy_limit",
        ),
        StaticAbility::SpellsHaveConspire { .. } => witnessed(
            "StaticAbility::SpellsHaveConspire",
            Seen::Actions("conspire is offered as the spell is cast"),
            "Raiding Schemes",
            "ecl",
            "raiding_schemes_conspire_taps_two_sharing_a_color_and_copies_once",
        ),
        StaticAbility::Continuous(_) => witnessed(
            "StaticAbility::Continuous",
            Seen::Permanent(permanent::POWER),
            "Beorn the Fierce",
            "hob",
            "beorn_adds_bear_and_keeps_trample_after_kellan_replaces_types",
        ),
        StaticAbility::PlayPermission(_) => witnessed(
            "StaticAbility::PlayPermission", Seen::Actions("paid and free hand casts have distinct prices"), "Omniscience", "m13", "omniscience_offers_paid_and_free_casts_with_optional_costs",
        ),
        StaticAbility::CastSpellsAsThoughFlash { .. } => witnessed(
            "StaticAbility::CastSpellsAsThoughFlash", Seen::Actions("instant timing still requires permission for the zone"), "High Fae Trickster", "fdn", "high_fae_trickster_changes_timing_after_zone_permission",
        ),
        StaticAbility::GrantsAnyColorManaAbility(_) => witnessed(
            "StaticAbility::GrantsAnyColorManaAbility",
            Seen::Actions("granted mana abilities make more costs payable"),
            "Great Divide Guide",
            "tla",
            "guide_grants_tap_mana_with_sickness_and_removes_it_on_departure",
        ),
        StaticAbility::HasActivatedAbilitiesOf {
            source: InheritedAbilitySource::ExiledWithSource,
            ..
        } => witnessed(
            "StaticAbility::HasActivatedAbilitiesOf",
            Seen::Actions("abilities of exiled creature cards are offered"),
            "Patchwork Crawler",
            "vow",
            "patchwork_crawler_has_the_abilities_of_creature_cards_it_exiled",
        ),
        StaticAbility::HasActivatedAbilitiesOf {
            source: InheritedAbilitySource::Graveyard(_),
            ..
        } => witnessed(
            "StaticAbility::HasActivatedAbilitiesOf",
            Seen::Actions("abilities of Elf cards in your graveyard are offered"),
            "Thranduil, the Elvenking",
            "hob",
            "thranduil_graveyard_elf_abilities_owner_zone_and_lost_regained_links",
        ),
        StaticAbility::BlockRestriction(_) => witnessed(
            "StaticAbility::BlockRestriction",
            Seen::Actions("block offers omit forbidden pairs"),
            "token.spirit",
            "tla",
            "spirit_tokens_cannot_block_or_be_blocked_by_nonspirits",
        ),
        StaticAbility::CostModification(_) => witnessed(
            "StaticAbility::CostModification",
            Seen::Actions("casts become affordable at the reduced cost"),
            "Gran-Gran",
            "tla",
            "gran_gran_reduction_threshold_noncreature_and_generic_floor",
        ),
        StaticAbility::HexproofFrom(_) => witnessed("StaticAbility::HexproofFrom", Seen::Via("its learning tokens and the legal actions"), "Knight of Grace", "dom", "knights_restrict_opposing_sources_and_count_either_battlefield"),
        StaticAbility::AbilitiesCantTarget(_) => witnessed("StaticAbility::AbilitiesCantTarget", Seen::Via("its learning tokens and the legal actions"), "Species 8472", "trk", "species_8472_cannot_be_targeted_by_opponents_artifact_abilities"),
        StaticAbility::Landwalk(_) => witnessed("StaticAbility::Landwalk", Seen::Via("its learning tokens and the legal blocks"), "Lord of Atlantis", "lea", "lord_of_atlantis_gives_other_merfolk_islandwalk_against_an_island_controller"),
        StaticAbility::Protection(_) => witnessed("StaticAbility::Protection", Seen::Via("its learning tokens and the legal actions"), "Progenitus", "con", "progenitus_protection_covers_targets_blocks_damage_and_attachments"),
        StaticAbility::PlayerHas { .. } => witnessed("StaticAbility::PlayerHas", Seen::Via("its learning tokens and the legal actions"), "Crystal Barricade", "fdn", "crystal_barricade_gives_its_controller_hexproof"),
        StaticAbility::SpellsCantBeCountered(_) => witnessed("StaticAbility::SpellsCantBeCountered", Seen::Via("its learning tokens and the legal actions"), "Sphinx of the Final Word", "ogw", "sphinx_keeps_its_controllers_instant_on_the_stack"),
        StaticAbility::CantBeCountered => witnessed(
            "StaticAbility::CantBeCountered",
            Seen::Via("the spell's learning tokens; a counter leaves it on the stack"),
            "Rending Volley",
            "dtk",
            "rending_volley_targets_white_or_blue_creatures_and_cannot_be_countered",
        ),
        StaticAbility::CantBeCopied => witnessed(
            "StaticAbility::CantBeCopied",
            Seen::Via("the spell's learning tokens; a copy effect adds nothing to the stack"),
            "Choreographed Sparks",
            "sos",
            "spell_copy_sparks_cannot_be_copied",
        ),
        StaticAbility::FlashIf(_) => witnessed(
            "StaticAbility::FlashIf",
            Seen::Actions("the cast is offered at instant timing"),
            "Serpent of the Pass",
            "tla",
            "serpent_of_the_pass_is_cheaper_per_graveyard_spell_and_flashes_with_three_lessons",
        ),
        StaticAbility::CardsInHandHaveMiracle { .. } => witnessed(
            "StaticAbility::CardsInHandHaveMiracle",
            Seen::Actions("the first card drawn each turn is offered a reveal"),
            "Lorehold, the Historian",
            "sos",
            "lorehold_miracle_reveals_before_the_second_draw_and_casts_for_two",
        ),
        StaticAbility::Foretell(_) => witnessed(
            "StaticAbility::Foretell",
            Seen::Actions("foretelling is offered from hand; then the foretold permission columns"),
            "Sozin's Comet",
            "tla",
            "sozins_comet_foretells_face_down_and_casts_on_a_later_turn",
        ),
        StaticAbility::Suspend { .. } => witnessed(
            "StaticAbility::Suspend",
            Seen::Actions("suspending is offered from hand; then time counters on the exiled card"),
            "Living End",
            "tsp",
            "suspend_exiles_the_card_face_up_without_using_the_stack",
        ),
        StaticAbility::Morph(_) => witnessed(
            "StaticAbility::Morph",
            Seen::Actions("a face-down cast is its own offer; then the turn-up action"),
            "Grim Haruspex",
            "ktk",
            "morph_is_castable_face_down_without_the_printed_colors",
        ),
        StaticAbility::Vanishing(_) => witnessed(
            "StaticAbility::Vanishing",
            Seen::Fact(FactKind::Counter),
            "Flesh Duplicate",
            "who",
            "flesh_duplicate_vanishes_after_three_of_its_controllers_upkeeps",
        ),
        StaticAbility::Ward(_) => witnessed(
            "StaticAbility::Ward",
            Seen::Permanent(permanent::WARD_COST),
            "Waterfall Aerialist",
            "stx",
            "ward_asks_spell_controller_and_counters_on_decline",
        ),
        StaticAbility::ActivateAbilitiesAsThoughHaste(_) => witnessed(
            "StaticAbility::ActivateAbilitiesAsThoughHaste",
            Seen::Actions("a {T} ability is offered the turn its creature entered"),
            "Shang-Chi, Master of Kung Fu",
            "msh",
            "shang_chi_lets_summoning_sick_creatures_activate_tap_abilities_but_not_attack",
        ),
        StaticAbility::RevealLibraryTop => witnessed(
            "StaticAbility::RevealLibraryTop",
            Seen::Via("both viewers see the top card only"),
            "Melek, Izzet Paragon", "dgm", "cr_601_3e_melek_and_garruks_horde_adventure_faces",
        ),
        StaticAbility::LookAtLibraryTop => witnessed(
            "StaticAbility::LookAtLibraryTop",
            Seen::Via("the controller's library top is a visible CardData row"),
            "Hakoda, Selfless Commander",
            "tla",
            "hakoda_reveals_the_top_card_to_you_and_casts_allies_from_it",
        ),
        StaticAbility::AttachedHas(_) => witnessed(
            "StaticAbility::AttachedHas",
            Seen::Actions("the attached creature is offered the granted activation"),
            "Trusty Boomerang",
            "tla",
            "trusty_boomerang_grants_its_creature_a_tap_ability_that_returns_it",
        ),
        StaticAbility::AttachedSetsCharacteristics(_) => witnessed(
            "StaticAbility::AttachedSetsCharacteristics",
            Seen::Via(
                "the enchanted creature's characteristics-set, P/T and lost-abilities columns",
            ),
            "Honest Work",
            "tla",
            "honest_work_turns_the_creature_into_a_humble_merchant",
        ),
        StaticAbility::KeywordGrant(_) => witnessed(
            "StaticAbility::KeywordGrant",
            Seen::Via("the granted permanents' keyword columns"),
            "Badgermole",
            "tla",
            "badgermole_earthbends_and_grants_trample_to_countered_creatures",
        ),
        StaticAbility::Restriction(_) => witnessed(
            "StaticAbility::Restriction",
            Seen::Actions("attack, block and untap offers omit what it forbids"),
            "Flopsie, Bumi's Buddy",
            "tla",
            "flopsie_counters_your_team_and_limits_big_attackers_to_one_blocker",
        ),
        StaticAbility::CastOnlyIf(_) => witnessed(
            "StaticAbility::CastOnlyIf", Seen::Actions("threshold opens the cast"), "Proft, Sinister Mastermind", "fra", "proft_needs_threshold_to_cast_but_not_to_activate",
        ),
        StaticAbility::SpellsHaveCasualty { .. } => witnessed(
            "StaticAbility::SpellsHaveCasualty",
            Seen::Actions("the casualty choice, its labelled sacrifice and the copy trigger on the stack"),
            "Silverquill, the Disputant",
            "sos",
            "silverquill_granted_spell_casualty_copies_only_when_paid",
        ),
        StaticAbility::SpellsHaveAssist { .. } => witnessed(
            "StaticAbility::SpellsHaveAssist",
            Seen::Actions("a spell castable only with the granted help is offered; then its taps or exiles, each a receipt reference"),
            "Teval, Arbiter of Virtue",
            "tdm",
            "teval_grants_delve_and_takes_life_equal_to_mana_value",
        ),
        StaticAbility::SpellsHaveAlternative { .. } => witnessed(
            "StaticAbility::SpellsHaveAlternative",
            Seen::Actions("the granted alternative cost is offered as a cast choice for matching spells"),
            "Amazing Spider-Man",
            "spm",
            "amazing_spider_man_grants_web_slinging_to_colored_legendary_spells",
        ),
        StaticAbility::MayNotUntap => witnessed(
            "StaticAbility::MayNotUntap",
            Seen::Via("the untap step's choice and the permanent's tapped column"),
            "Lwaxana Troi, Charming Guest",
            "trk",
            "lwaxana_asks_at_untap_and_staying_tapped_keeps_the_doubling_across_turns",
        ),
        StaticAbility::UntapsDuringOtherUntapSteps => witnessed(
            "StaticAbility::UntapsDuringOtherUntapSteps",
            Seen::Via("the permanent's tapped column after another player's untap step"),
            "Bender's Waterskin",
            "tla",
            "benders_waterskin_untaps_during_the_other_players_untap_step",
        ),
        StaticAbility::SuppressEntersTriggers(_) => witnessed(
            "StaticAbility::SuppressEntersTriggers", Seen::Via("affected entry triggers never reach the stack"),
            "Karn, Argent Defender", "fra", "karn_suppresses_simultaneous_creature_entry_triggers"),
        StaticAbility::TypeGrant(_) => witnessed(
            "StaticAbility::TypeGrant",
            Seen::Via("the granted permanents' card type columns"),
            "Toph, the First Metalbender",
            "tla",
            "toph_makes_your_nontoken_artifacts_lands_and_earthbends_at_your_end_step",
        ),
        StaticAbility::CreatureRule { .. } => witnessed(
            "StaticAbility::CreatureRule",
            Seen::Actions("the defender is offered as an attacker while it holds"),
            "Platypus-Bear",
            "tla",
            "platypus_bear_mills_two_and_attacks_once_a_lesson_is_in_your_graveyard",
        ),
        StaticAbility::AttackTax { .. } => witnessed(
            "StaticAbility::AttackTax",
            Seen::Actions("attacks offered only while the total tax stays payable, then its payment"),
            "Dáin, Lord of the Iron Hills",
            "hob",
            "dain_taxes_attacks_on_its_controller_once_storied",
        ),
        StaticAbility::TriggersAdditionalTime(_) => witnessed(
            "StaticAbility::TriggersAdditionalTime",
            Seen::Via("each additional occurrence's stack row"),
            "Katara, the Fearless",
            "tla",
            "katara_the_fearless_makes_ally_triggers_trigger_an_additional_time",
        ),
        StaticAbility::KeepMarkedDamage => witnessed(
            "StaticAbility::KeepMarkedDamage",
            Seen::Via("the permanent's damage column, which survives cleanup"),
            "Ancient Adamantoise",
            "fin",
            "adamantoise_takes_damage_for_its_controller_and_keeps_it_through_cleanup",
        ),
        StaticAbility::SetsLandType(_) => witnessed(
            "StaticAbility::SetsLandType",
            Seen::Via("the land's abilities-lost column and added-subtype fact row"),
            "Zhao, the Moon Slayer",
            "tla",
            "zhao_taps_nonbasic_lands_and_makes_them_mountains_once_he_conquers",
        ),
        StaticAbility::TriggeredGrant(_) => witnessed(
            "StaticAbility::TriggeredGrant",
            Seen::Via("the granted ability's stack rows and their effects"),
            "Sokka, Tenacious Tactician",
            "tla",
            "sokka_tenacious_tactician_gives_allies_menace_and_prowess_and_makes_allies",
        ),
    }
}

fn block_restriction_token(restriction: &BlockRestriction) -> &'static str {
    match restriction {
        BlockRestriction::CantBlock(_) => "BlockRestriction::CantBlock",
        BlockRestriction::CantBeBlockedBy(_) => "BlockRestriction::CantBeBlockedBy",
    }
}

/// No wildcard: a new `AdditionalCost` must be named here.
fn cost_seen(cost: &AdditionalCost) -> Witnessed {
    match cost {
        AdditionalCost::Pay(_) => witnessed(
            "AdditionalCost::Pay",
            Seen::Actions("the spell offers each payable way to pay (sacrifice, discard, life, forage, waterbend, mana, behold), then that cost's choices; what paid is a receipt reference"),
            "Countersculpt",
            "fra",
            "countersculpt_announces_payable_additional_costs",
        ),
        AdditionalCost::FlashSurcharge(_) => witnessed("AdditionalCost::FlashSurcharge", Seen::Actions("timing-dependent total casting cost"), "Harbinger of the Tides","ori","harbinger_requires_its_surcharge_only_for_its_own_flash_permission"),
        AdditionalCost::Kicker(_) => witnessed(
            "AdditionalCost::Kicker",
            Seen::Card(card::KICKER_COST),
            "Firebending Lesson",
            "tla",
            "firebending_lesson_kicked_deals_five",
        ),
        AdditionalCost::Optional(PaymentCost::Waterbend { .. }) => witnessed(
            "AdditionalCost::Optional",
            Seen::Card(card::KICKER_COST),
            "Spirit Water Revival",
            "tla",
            "spirit_water_revival_waterbends_its_additional_cost",
        ),
        AdditionalCost::Optional(_) => witnessed(
            "AdditionalCost::Optional",
            Seen::Actions("the cast offers a yes-or-no optional additional cost; paying it marks the spell kicked, then that cost's choices"),
            "Cinder Strike",
            "ecl",
            "cinder_strike_blights_a_chosen_creature_to_deal_four",
        ),
        AdditionalCost::Replicate(_) => witnessed(
            "AdditionalCost::Replicate",
            Seen::Actions("the announcement offers each payable replicate count; the stack spell's announced X shows it"),
            "Shattering Spree",
            "gpt",
            "shattering_spree_replicated_twice_destroys_three_artifacts",
        ),
        AdditionalCost::Gift(_) => witnessed(
            "AdditionalCost::Gift",
            Seen::Actions("promising the gift is a cast choice; the promise is the spell's kicked flag"),
            "Bilbo's Gambit",
            "hob",
            "bilbos_gambit_gift_order_uncounterable_return_and_prohibition",
        ),
        AdditionalCost::Bargain => witnessed(
            "AdditionalCost::Bargain",
            Seen::Actions("bargain is a cast choice when a permanent can be sacrificed; the sacrifice is an action and a receipt reference"),
            "Archon's Glory",
            "woe",
            "archons_glory_gains_flying_and_lifelink_only_when_bargained",
        ),
    }
}

/// No wildcard: a new `AlternativeCost` must be named here.
fn alternative_cost_seen(cost: &AlternativeCost) -> Witnessed {
    match cost {
        AlternativeCost::Evoke(_) => witnessed(
            "AlternativeCost::Evoke",
            Seen::Actions("the cast offers a yes-or-no evoke cost taken rather than the mana cost; the evoked permanent is sacrificed as it enters"),
            "Catharsis",
            "ecl",
            "catharsis_evoked_with_white_makes_kithkin_then_is_sacrificed",
        ),
        AlternativeCost::Sneak(_) => witnessed(
            "AlternativeCost::Sneak",
            Seen::Actions("the cast is offered at its caster's declare blockers step while they control an unblocked attacker; paying returns that attacker, a receipt reference"),
            "Elektra, Daughter of the Hand",
            "msh",
            "elektra_sneaks_in_tapped_and_attacking_by_returning_an_unblocked_attacker",
        ),
        AlternativeCost::Pay { cost: PaymentCost::ExileFromHand(_), .. } => witnessed(
            "AlternativeCost::Pay",
            Seen::Actions("the alternative is offered only while another matching card is in hand outside your turn, then its exile choices"),
            "Force of Negation",
            "mh1",
            "force_of_negation_offers_its_alternative_only_outside_your_turn",
        ),
        AlternativeCost::Pay { .. } => witnessed(
            "AlternativeCost::Pay",
            Seen::Actions("the alternative is a cast choice only while its condition holds; the receipt holds the mana paid"),
            "Blasphemous Edict",
            "fdn",
            "blasphemous_edict_costs_one_black_at_thirteen_creatures",
        ),
        AlternativeCost::WebSlinging(_) => witnessed(
            "AlternativeCost::WebSlinging",
            Seen::Actions("web-slinging is a cast choice while a tapped creature can be returned; the returned creature is an action"),
            "Spider-Man, Web-Slinger",
            "spm",
            "web_slinging_returns_a_tapped_creature_for_the_alternative_cost",
        ),
        AlternativeCost::Cleave(_) => witnessed(
            "AlternativeCost::Cleave",
            Seen::Actions("a cleaved cast is its own offer with the cleaved spell profile, which announcement frames and stack rows also carry"),
            "Lantern Flare",
            "vow",
            "lantern_flare_cleave_announces_x_keeps_mana_value_and_casts_from_exile",
        ),
        AlternativeCost::Dash(_) => witnessed(
            "AlternativeCost::Dash",
            Seen::Actions("a dashed cast is a yes-or-no cast choice; the dashed permanent has haste and returns to hand at the next end step"),
            "Ragavan, Nimble Pilferer",
            "mh2",
            "dashed_ragavan_returns_to_hand_at_the_end_step",
        ),
        AlternativeCost::Overload(_) => witnessed(
            "AlternativeCost::Overload",
            Seen::Actions("an overloaded cast is its own offer with the changed spell profile"),
            "Cyclonic Rift",
            "rtr",
            "cyclonic_rift_overload_is_castable_with_no_legal_target",
        ),
    }
}

/// One witness per `StaticAbility` variant and `BlockRestriction` side.
fn static_witnesses() -> Vec<StaticAbility> {
    let creature = CardPredicate::creature;
    vec![
        StaticAbility::HasChosenCreatureType,
        StaticAbility::HasChosenBasicLandType,
        StaticAbility::BeginOnBattlefield,
        StaticAbility::AnyNumberInDeck,
        StaticAbility::Continuous(managym::state::card::StaticContinuous {
            scope: StaticScope::This,
            condition: None,
            characteristic_defining: false,
            modifications: vec![Modification::ModifyPt {
                power: EffectValue::Fixed(2),
                toughness: EffectValue::Fixed(2),
            }],
        }),
        StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
            PlayScope::LibraryTop { owner: Actor::You },
            PlayTerms::default(),
        ))),
        StaticAbility::cast_as_though_flash(CardPredicate::default()),
        StaticAbility::GrantsAnyColorManaAbility(creature()),
        StaticAbility::HasActivatedAbilitiesOf {
            source: InheritedAbilitySource::ExiledWithSource,
            predicate: creature(),
        },
        StaticAbility::HasActivatedAbilitiesOf {
            source: InheritedAbilitySource::Graveyard(Actor::You),
            predicate: CardPredicate::subtype("Elf"),
        },
        StaticAbility::BlockRestriction(BlockRestriction::CantBlock(creature())),
        StaticAbility::BlockRestriction(BlockRestriction::CantBeBlockedBy(creature())),
        CostModification::reduce(
            CostSubject::spells(CardPredicate::default()),
            EffectValue::Fixed(1),
        )
        .into(),
        StaticAbility::HexproofFrom(managym::state::card::SourceQuality::Color(Color::Black)),
        StaticAbility::AbilitiesCantTarget(managym::state::card::SourceQuality::CardType(
            CardType::Artifact,
        )),
        StaticAbility::Protection(managym::state::card::SourceQuality::Everything),
        StaticAbility::Landwalk(CardPredicate::subtype("Island")),
        StaticAbility::controller_has(Modification::Hexproof),
        StaticAbility::SpellsCantBeCountered(CardPredicate::instant_or_sorcery()),
        StaticAbility::CantBeCountered,
        StaticAbility::CantBeCopied,
        StaticAbility::FlashIf(Condition::YourTurn),
        StaticAbility::Foretell(ManaCost::parse("{2}")),
        StaticAbility::Ward(PaymentCost::waterbend(4)),
        StaticAbility::Vanishing(3),
        StaticAbility::Suspend {
            time: 3,
            cost: ManaCost::parse("{2}"),
        },
        StaticAbility::Morph(ManaCost::parse("{B}")),
        StaticAbility::LookAtLibraryTop,
        StaticAbility::RevealLibraryTop,
        StaticAbility::ActivateAbilitiesAsThoughHaste(CardPredicate::creature()),
        StaticAbility::AttachedHas(ActivatedAbilityDefinition::default()),
        StaticAbility::AttachedSetsCharacteristics(SetCharacteristics {
            named: "Humble Merchant".into(),
            creature_types: vec!["Citizen".into()],
            power: 1,
            toughness: 1,
        }),
        StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope: StaticScope::This,
            condition: None,
            keywords: Keywords::of(&[Keyword::Trample]),
        }),
        StaticAbility::Restriction(StaticRestriction {
            scope: StaticScope::This,
            kind: Restriction::DoesntUntap,
            unless: None,
        }),
        StaticAbility::Restriction(StaticRestriction {
            scope: StaticScope::This,
            kind: Restriction::CantBecomeUntapped,
            unless: None,
        }),
        StaticAbility::UntapsDuringOtherUntapSteps,
        StaticAbility::MayNotUntap,
        StaticAbility::SpellsHaveCasualty {
            predicate: CardPredicate::default(),
            power: 1,
        },
        StaticAbility::SpellsHaveAssist {
            predicate: CardPredicate::default(),
            assist: ManaPaymentAssist::Delve,
        },
        StaticAbility::SpellsHaveAlternative {
            who: Actor::You,
            predicate: CardPredicate::default(),
            cost: Box::new(AlternativeCost::WebSlinging(ManaCost::parse("{W}"))),
        },
        StaticAbility::CastOnlyIf(Condition::YourTurn),
        StaticAbility::TypeGrant(StaticTypeGrant {
            scope: StaticScope::This,
            types: vec![CardType::Creature],
            subtypes: Vec::new(),
            condition: Some(Condition::at_least(
                ObjectSelector::This
                    .property(ObjectProperty::Counters(CounterKind::Fire), Aggregate::Sum),
                3,
            )),
        }),
        StaticAbility::CreatureRule {
            scope: StaticScope::This,
            rule: managym::state::card::CreatureRule::AttacksDespiteDefender,
            condition: Some(Condition::YourTurn),
        },
        StaticAbility::AttackTax {
            cost: ManaCost::parse("{1}"),
            condition: Some(Condition::HasEnduringStory),
        },
        StaticAbility::SuppressEntersTriggers(CardPredicate::creature()),
        StaticAbility::TriggersAdditionalTime(AdditionalTriggers::of(StaticScope::you_control(
            CardPredicate::subtype("Ally"),
        ))),
        StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
            condition: Some(Condition::HasEnduringStory),
            ..AdditionalTriggers::of(StaticScope::you_control(CardPredicate::subtype("Dwarf")))
        }),
        StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
            on: Some(AdditionalTriggerEvent::CreatureDies),
            include_own_emblems: true,
            ..AdditionalTriggers::of(StaticScope::Attached)
        }),
        StaticAbility::KeepMarkedDamage,
        StaticAbility::SetsLandType(StaticLandType {
            predicate: CardPredicate::creature(),
            subtype: "Mountain".into(),
            condition: Some(Condition::at_least(
                ObjectSelector::This.property(
                    ObjectProperty::Counters(CounterKind::Conqueror),
                    Aggregate::Sum,
                ),
                1,
            )),
        }),
        StaticAbility::TriggeredGrant(StaticTriggeredGrant {
            scope: StaticScope::This,
            ability: Box::new(Ability::Triggered {
                condition: TriggerCondition::Performs {
                    who: Actor::You,
                    any_of: vec![KeywordAction::Scry],
                },
                intervening_if: None,
                program: vec![Effect::discard()].into(),
            }),
        }),
    ]
}

fn cost_witnesses() -> Vec<AdditionalCost> {
    vec![
        AdditionalCost::Pay(PaymentCost::Discard),
        AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::creature(),
            another: false,
            attached_to_source: false,
        })),
        AdditionalCost::kicker(ManaCost::parse("{4}")),
        AdditionalCost::FlashSurcharge(PaymentCost::Mana(ManaCost::parse("{2}"))),
        AdditionalCost::Optional(PaymentCost::waterbend(6)),
        AdditionalCost::Optional(PaymentCost::Blight(1)),
        AdditionalCost::Pay(PaymentCost::Waterbend { generic: 0, x: 1 }),
        AdditionalCost::Replicate(ManaCost::parse("{R}")),
        AdditionalCost::Pay(PaymentCost::AnyOf(vec![
            PaymentCost::Life(5),
            PaymentCost::Mana(ManaCost::parse("{2}")),
        ])),
        AdditionalCost::Bargain,
        AdditionalCost::Gift(GiftKind::Treasure),
        AdditionalCost::Pay(PaymentCost::AnyOf(vec![
            PaymentCost::Reveal(CardPredicate::subtype("Merfolk")),
            PaymentCost::Mana(ManaCost::parse("{3}")),
        ])),
        AdditionalCost::Pay(PaymentCost::AnyOf(vec![
            PaymentCost::Forage,
            PaymentCost::Mana(ManaCost::parse("{B}")),
        ])),
    ]
}

fn alternative_cost_witnesses() -> Vec<AlternativeCost> {
    vec![
        AlternativeCost::Evoke(ManaCost::parse("{2}{W}")),
        AlternativeCost::Sneak(ManaCost::parse("{1}{B}{B}")),
        AlternativeCost::exile_from_hand_off_turn(CardPredicate::default()),
        AlternativeCost::pay_mana(ManaCost::parse("{B}"), Condition::Always),
        AlternativeCost::WebSlinging(ManaCost::parse("{W}")),
        AlternativeCost::Cleave(ManaCost::parse("{X}{R}{W}")),
        AlternativeCost::Overload(ManaCost::parse("{6}{U}")),
    ]
}

// ---------------------------------------------------------------------------
// Fixtures.

/// Player 0 controls one Gray Ogre; both libraries are otherwise Mountains.
fn ogre_game() -> (Game, PermanentId) {
    let mut game = Game::new(
        vec![
            PlayerConfig::new("agent", deck(&[("Gray Ogre", 4), ("Mountain", 36)])),
            PlayerConfig::new("opponent", deck(&[("Mountain", 40)])),
        ],
        7,
        false,
    );
    game.step(0).unwrap();
    game.step(0).unwrap();
    let ogre = game
        .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
        .unwrap();
    (game, ogre)
}

fn observe(game: &Game, viewer: usize) -> (Observation, InputRows) {
    let observation = Observation::for_player(game, PlayerId(viewer));
    let encoded = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    (observation, encoded)
}

fn permanent_row(encoded: &InputRows) -> &[f32] {
    encoded.row("agent_permanents", 0)
}

fn battlefield_row<'a>(
    game: &Game,
    observation: &Observation,
    encoded: &'a InputRows,
    permanent: PermanentId,
) -> &'a [f32] {
    let slot = permanent_slot(game, observation, permanent);
    encoded.row("agent_permanents", slot)
}

/// The permanent's slot among the agent's permanents.
fn permanent_slot(game: &Game, observation: &Observation, permanent: PermanentId) -> usize {
    let id = game.state.permanents[permanent].as_ref().unwrap().id.0 as i32;
    observation
        .agent_permanents
        .iter()
        .position(|row| row.id == id)
        .unwrap()
}

fn changed(before: &[f32], after: &[f32]) -> Vec<usize> {
    (0..before.len())
        .filter(|&column| before[column] != after[column])
        .collect()
}

fn tokens_of(definition: &ObjectDefinition) -> Vec<(TokenKind, i32)> {
    definition_tokens(definition, default_content_pack()).unwrap()
}

fn spell(effects: Vec<Effect>) -> ObjectDefinition {
    ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        spell_effects: effects.into(),
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------
// (a) Guards name a real place for every variant and field.

#[test]
fn every_effect_variant_reaches_the_learning_tokens() {
    // `MayCast` has one witness for each place its window finds cards.
    let witnesses = effect_witnesses();
    let names: BTreeSet<_> = witnesses.iter().map(effect_token).collect();
    let missing: Vec<_> = EFFECT_TOKENS
        .iter()
        .filter(|name| !names.contains(**name))
        .collect();
    assert!(missing.is_empty(), "missing effect witnesses: {missing:?}");
    let pack = default_content_pack();
    // Check both serialization paths against the printed and runtime union.
    let mut missing = BTreeSet::new();
    for effect in witnesses {
        let tokens = definition_tokens_unchecked(&spell(vec![effect.clone()]), pack).unwrap();
        let name = effect_token(&effect);
        let expected = (TokenKind::Variant as u16, name_value(name));
        assert!(tokens.contains(&expected), "{effect:?}");
        for (path, tokens) in [
            ("spell", tokens),
            ("rules", rules_tokens_unchecked(&effect, pack).unwrap()),
        ] {
            for (kind, value) in missing_program_tokens(&tokens) {
                missing.insert(format!(
                    "{name} ({path}): {:?} (kind {kind}), value {value} (0x{:08x})",
                    TokenKind::of(kind),
                    value as u32
                ));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "unregistered effect tokens:\n{}",
        missing.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn every_trigger_condition_and_ability_reaches_the_learning_tokens() {
    for condition in trigger_witnesses() {
        let ability = Ability::Triggered {
            intervening_if: None,
            condition: condition.clone(),
            program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
        };
        let definition = ObjectDefinition::face(PrintedCharacteristics {
            name: "Gray Ogre".into(),
            abilities: vec![ability.clone()],
            ..Default::default()
        });
        let tokens = tokens_of(&definition);
        for name in [trigger_token(&condition), ability_token(&ability)] {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(name))),
                "{name}"
            );
        }
        let (field, present) = match condition {
            TriggerCondition::Blocks { attacker, .. } => ("attacker", attacker.is_some()),
            TriggerCondition::BecomesBlocked { by, .. } => ("by", by.is_some()),
            _ => continue,
        };
        assert_eq!(
            tokens.contains(&(TokenKind::Field, name_value(field))),
            present
        );
        assert!(!tokens.contains(&(TokenKind::Field, name_value("per"))));
    }
}

/// A triggered mana ability's tapping actor and each output reach the
/// learning tokens.
#[test]
fn every_triggered_mana_output_and_actor_reaches_the_learning_tokens() {
    fn output_token(output: &TriggeredManaOutput) -> &'static str {
        match output {
            TriggeredManaOutput::Fixed(_) => "TriggeredManaOutput::Fixed",
            TriggeredManaOutput::FixedIfProduced { .. } => "TriggeredManaOutput::FixedIfProduced",
            TriggeredManaOutput::OneProducedType => "TriggeredManaOutput::OneProducedType",
            TriggeredManaOutput::ChosenColor => "TriggeredManaOutput::ChosenColor",
        }
    }
    for (who, actor) in [
        (Actor::You, "Actor::You"),
        (Actor::AnyPlayer, "Actor::AnyPlayer"),
    ] {
        for output in [
            TriggeredManaOutput::Fixed(Mana::parse("G")),
            TriggeredManaOutput::FixedIfProduced {
                produced: Color::Colorless,
                mana: Mana::parse("C"),
            },
            TriggeredManaOutput::OneProducedType,
            TriggeredManaOutput::ChosenColor,
        ] {
            let definition = ObjectDefinition::face(PrintedCharacteristics {
                name: "Gray Ogre".into(),
                triggered_mana_abilities: vec![TriggeredManaAbility {
                    who,
                    enchanted: false,
                    predicate: CardPredicate::default(),
                    output: output.clone(),
                }],
                ..Default::default()
            });
            let tokens = tokens_of(&definition);
            for name in [actor, output_token(&output)] {
                assert!(
                    tokens.contains(&(TokenKind::Variant, name_value(name))),
                    "{name} in {output:?}"
                );
            }
        }
    }
}

/// Every trigger actor, step, keyword action and batching choice is a
/// parameter of one event and reaches the learning tokens.
#[test]
fn every_trigger_event_parameter_reaches_the_learning_tokens() {
    let steps = [
        TurnStep::Upkeep,
        TurnStep::Draw,
        TurnStep::FirstMain,
        TurnStep::Combat,
        TurnStep::End,
        TurnStep::EndOfCombat,
    ];
    let mut actions = vec![
        KeywordAction::Search,
        KeywordAction::Scry,
        KeywordAction::Surveil,
        KeywordAction::Proliferate,
    ];
    actions.extend(KeywordAction::BENDING);
    let mut conditions = Vec::new();
    let mut expected = Vec::new();
    for who in [Actor::You, Actor::Opponent, Actor::AnyPlayer] {
        conditions.push(TriggerCondition::Draws { who, nth: None });
        expected.push(format!("Actor::{who:?}"));
    }
    for step in steps {
        conditions.push(TriggerCondition::BeginningOf {
            step,
            whose: Actor::You,
            attached_controller: false,
        });
        expected.push(format!("TurnStep::{step:?}"));
    }
    conditions.push(TriggerCondition::Performs {
        who: Actor::You,
        any_of: actions.clone(),
    });
    expected.extend(
        actions
            .iter()
            .map(|action| format!("KeywordAction::{action:?}")),
    );
    for subject in [TriggerSubject::Attached] {
        expected.push(format!("TriggerSubject::{subject:?}"));
        conditions.push(TriggerCondition::DealsCombatDamage {
            subject,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        });
    }
    for per in [Per::Object, Per::Batch] {
        conditions.push(TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per,
        });
        expected.push(format!("Per::{per:?}"));
    }
    conditions.push(TriggerCondition::CopiesSpell {
        who: Actor::You,
        predicate: CardPredicate::default(),
    });
    conditions.push(TriggerCondition::Casts {
        owner: Default::default(),
        who: Actor::You,
        predicate: CardPredicate::default(),
        nth: None,
        targets: SpellTargetFilter::Matches {
            quantifier: SpellTargetQuantifier::Any,
            player: Some(Actor::Opponent),
            permanent: Some(TriggerSubject::matching(
                Actor::Opponent,
                CardPredicate {
                    max_toughness: Some(1),
                    ..CardPredicate::creature()
                },
                false,
            )),
        },
        cast_from: None,
        cast_outside_hand: false,
        not_owned_by_caster: false,
    });
    expected.push("SpellTargetFilter::Matches".into());
    for attackers in [
        AttackSize::Any,
        AttackSize::Alone,
        AttackSize::AloneAtDefender,
        AttackSize::AtLeast(2),
        AttackSize::MatchingAtLeast(2),
        AttackSize::WithGreaterPower,
        AttackSize::Exact(2),
        AttackSize::TotalPowerAtLeast(12),
    ] {
        conditions.push(TriggerCondition::Attacks {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            per: Per::Batch,
            attackers,
            attacked: Actor::AnyPlayer,
            attacked_kind: Default::default(),
            nth: None,
        });
        expected.push(match attackers {
            AttackSize::AtLeast(_) => "AttackSize::AtLeast".to_string(),
            AttackSize::MatchingAtLeast(_) => "AttackSize::MatchingAtLeast".to_string(),
            AttackSize::Exact(_) => "AttackSize::Exact".to_string(),
            AttackSize::TotalPowerAtLeast(_) => "AttackSize::TotalPowerAtLeast".to_string(),
            _ => format!("AttackSize::{attackers:?}"),
        });
    }
    let definition = ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        abilities: conditions
            .into_iter()
            .map(|condition| Ability::Triggered {
                intervening_if: None,
                condition,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            })
            .collect(),
        ..Default::default()
    });
    let tokens = tokens_of(&definition);
    assert!(tokens.contains(&(TokenKind::Field, name_value("max_toughness"))));
    for name in expected {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(&name))),
            "{name}"
        );
    }

    // Each controller and "another" combination has a distinct token stream.
    // The unrestricted subject omits its default restriction.
    let mut subjects: Vec<Vec<(TokenKind, i32)>> = Vec::new();
    for controlled_by in [Actor::You, Actor::Opponent, Actor::AnyPlayer] {
        for another in [false, true] {
            let tokens = tokens_of(&ObjectDefinition::face(PrintedCharacteristics {
                name: "Gray Ogre".into(),
                abilities: vec![Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::dies(TriggerSubject::matching(
                        controlled_by,
                        CardPredicate::creature(),
                        another,
                    )),
                    program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
                }],
                ..Default::default()
            }));
            let restricted = controlled_by != Actor::AnyPlayer;
            for (kind, name) in [
                (TokenKind::Field, "whose".to_string()),
                (TokenKind::Field, "controlled_by".to_string()),
                (TokenKind::Variant, format!("Actor::{controlled_by:?}")),
            ] {
                assert_eq!(
                    tokens.contains(&(kind, name_value(&name))),
                    restricted,
                    "{controlled_by:?} {name}"
                );
            }
            assert!(!subjects.contains(&tokens), "{controlled_by:?} {another}");
            subjects.push(tokens);
        }
    }
}

#[test]
fn every_condition_reaches_the_learning_tokens() {
    let witnesses = condition_witnesses();
    let names: BTreeSet<_> = witnesses.iter().map(condition_token).collect();
    assert_eq!(names.len(), witnesses.len(), "one witness per variant");
    for condition in witnesses {
        let tokens = tokens_of(&spell(vec![Effect::If {
            condition: Box::new(condition.clone()),
            then: vec![Effect::discard()],
            otherwise: vec![],
        }]));
        let expected = (TokenKind::Variant, name_value(condition_token(&condition)));
        assert!(tokens.contains(&expected), "{condition:?}");
    }
}

#[test]
fn trigger_program_projects_legacy_effect_lists_and_named_modal_rules() {
    use managym::cards::{content_pack::default_content_pack, tokens::rules_tokens};
    use managym::state::ability::{Program, TriggerRuleBody};
    let pack = default_content_pack();
    let effects = vec![Effect::discard()];
    let plain = TriggerRuleBody::new(effects.clone());
    assert_eq!(
        rules_tokens(&plain, pack).unwrap(),
        rules_tokens(&effects, pack).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::to_value(&effects).unwrap()
    );

    let modal = TriggerRuleBody {
        intervening_if: Some(Condition::attacked_this_turn()),
        program: Program::Modes(Modes {
            modes: vec![effects, vec![Effect::Scry { count: 1 }]],
            ..Default::default()
        }),
    };
    let tokens = rules_tokens(&modal, pack).unwrap();
    for (kind, name) in [
        (TokenKind::Structure, "TriggerRuleBody"),
        (TokenKind::Field, "intervening_if"),
        (TokenKind::Variant, "Condition::AttackedThisTurn"),
        (TokenKind::Field, "effects"),
        (TokenKind::Variant, "Program::Modes"),
        (TokenKind::Structure, "/Program::Modes"),
    ] {
        assert!(tokens.contains(&(kind as u16, name_value(name))), "{name}");
    }
    assert!(!tokens.contains(&(TokenKind::Variant as u16, name_value("Effect::If"))));
}

#[test]
fn an_intervening_if_reaches_the_learning_tokens() {
    let definition = ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::attacked_this_turn()),
            program: vec![Effect::discard()].into(),
        }],
        ..Default::default()
    });
    let expected = (
        TokenKind::Variant,
        name_value(condition_token(&Condition::attacked_this_turn())),
    );
    assert!(tokens_of(&definition).contains(&expected));
}

#[test]
fn every_permanent_and_player_field_names_where_it_is_seen() {
    let (game, ogre) = ogre_game();
    let permanent = game.state.permanents[ogre].as_ref().unwrap();
    let player = &game.state.players[0];
    let fields = permanent_fields(permanent)
        .into_iter()
        .map(|(field, seen)| (field, seen, PERMANENT_DIM))
        .chain(
            player_fields(player)
                .into_iter()
                .chain(turn_fields(&game.state.turn))
                .map(|(field, seen)| (field, seen, PLAYER_DIM)),
        );
    for (field, seen, width) in fields {
        match seen {
            Seen::Permanent(column) => {
                assert!(column < width && column != permanent::VALID, "{field}")
            }
            Seen::Player(start, end) => assert!(start < end && end <= width, "{field}"),
            Seen::Card(column) => assert!(column < CARD_DIM, "{field}"),
            Seen::Via(place) | Seen::Actions(place) | Seen::Transient(place) => {
                assert!(!place.is_empty(), "{field}")
            }
            // Fact rows of a kind that states a permanent's field.
            Seen::Fact(kind) => assert!(fact_field(kind).starts_with("PermanentData."), "{field}"),
            Seen::Identity => {}
        }
    }
}

#[test]
fn every_continuous_effect_variant_reaches_the_learning_tokens() {
    use strum::VariantNames;

    let witnesses = modification_witnesses();
    let kinds: BTreeSet<_> = witnesses.iter().map(|(_, rule)| rule.into_str()).collect();
    assert_eq!(
        kinds,
        Modification::<EffectValue>::VARIANTS
            .iter()
            .copied()
            .collect()
    );

    let variants = managym::agent::observation::MODIFICATION_NAMES;
    let names: BTreeSet<_> = witnesses
        .iter()
        .map(|(_, rule)| rule.record_name())
        .collect();
    assert_eq!(witnesses.len(), variants.len());
    assert_eq!(
        names,
        BTreeSet::from(variants),
        "one witness per observed modification"
    );
    let records = managym::agent::record_vocabulary::record_names();
    for (on_player, modification) in witnesses {
        let name = format!("Modification::{}", modification.record_name());
        if matches!(modification, Modification::Copy(_)) {
            // The resolved snapshot is a shared effect, not a card program.
            assert!(managym::agent::record_vocabulary::runtime_tokens()
                .iter()
                .any(|token| token.name == name));
            continue;
        }
        let affected = if on_player {
            ObjectSelector::you()
        } else {
            ObjectSelector::This
        };
        let effect = Effect::ApplyContinuous {
            affected,
            modification: modification.clone(),
            duration: EffectDuration::EndOfTurn,
        };
        let tokens = tokens_of(&spell(vec![effect]));
        let expected = match modification {
            Modification::Restriction(kind) => format!("Restriction::{}", kind.name()),
            Modification::Replacement(effect) => format!("ReplacementEffect::{}", effect.name()),
            _ => {
                let token = Some((TokenKind::Variant as u16, name_value(&name)));
                assert!(
                    records.iter().any(|r| r.name == name && r.token == token),
                    "{name}"
                );
                name
            }
        };
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(&expected))),
            "{expected}"
        );
    }
    for duration in [
        EffectDuration::EndOfTurn,
        EffectDuration::Indefinite,
        EffectDuration::UntilYourNextTurn,
        EffectDuration::UntilSourceCastFromExile,
        EffectDuration::ControllersNextUntapStep,
        EffectDuration::WhileSourceOnBattlefield,
        EffectDuration::EndOfCombat,
    ] {
        let effect = Effect::ApplyContinuous {
            affected: ObjectSelector::This,
            modification: Modification::Restriction(Restriction::CantBeBlocked),
            duration,
        };
        let name = format!("EffectDuration::{duration:?}");
        assert!(tokens_of(&spell(vec![effect])).contains(&(TokenKind::Variant, name_value(&name))));
        assert!(duration_code(duration) > 0.0);
    }
    let tokens_for = |affected| {
        tokens_of(&spell(vec![Effect::ApplyContinuous {
            affected,
            modification: Modification::Restriction(Restriction::CantBeBlocked),
            duration: EffectDuration::EndOfTurn,
        }]))
    };
    for controller in [
        BoundController::TargetPlayer,
        BoundController::ChosenPlayer,
        BoundController::DamagedBySourceInCombat,
    ] {
        let tokens = tokens_for(ObjectSelector::each_controlled_by(
            controller,
            CardPredicate::creature(),
        ));
        let name = format!("BoundController::{controller:?}");
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(&name))),
            "{name}"
        );
    }
    for except in [
        Except::This,
        Except::Triggering,
        Except::Target,
        Except::Moved,
        Except::CreatedThisWay,
        Except::Remembered,
        Except::Matching {
            whose: Whose::controlled_by(Actor::You),
            predicate: Box::new(CardPredicate {
                token: true,
                ..Default::default()
            }),
        },
    ] {
        let name = except_token(&except);
        let tokens = tokens_for(ObjectSelector::Each {
            clause: Box::new(ObjectClause::creature()),
            controller: None,
            except: Some(except),
            max_mana_value: None,
            exact_mana_value: None,
            max_toughness: None,
        });
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(name))),
            "{name}"
        );
    }
}

/// Every selector a verb can act through, every player a verb can name and
/// both exile links reach the tokens, and two verbs that differ only in
/// their selector are different token sequences of one shape.
#[test]
fn every_object_and_player_selector_reaches_the_learning_tokens() {
    for selector in selector_witnesses() {
        let name = selector_token(&selector);
        let tokens = tokens_of(&spell(vec![Effect::tap(selector)]));
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(name))),
            "{name}"
        );
    }
    // Witness the layer-only selector on its own.
    let affected = ObjectSelector::Affected;
    let tokens = rules_tokens_unchecked(&affected, default_content_pack()).unwrap();
    assert!(tokens.contains(&(
        TokenKind::Variant as u16,
        name_value(selector_token(&affected)),
    )));

    for player in player_selector_witnesses() {
        let name = player_selector_token(&player);
        let effect = Effect::Move {
            unrevealed: false,
            face_down: false,
            library_end: None,
            what: ObjectSelector::Moved,
            to: ZoneType::Battlefield,
            tapped: false,
            transformed: false,
            attacking: false,
            under: Some(EntersUnder::Player(player)),
            with_counters: Vec::new(),
            entry_modifications: Vec::new(),
            linked: None,
            optional: false,
            attacking_player: None,
            attach_to: None,
        };
        assert!(
            tokens_of(&spell(vec![effect])).contains(&(TokenKind::Variant, name_value(name))),
            "{name}"
        );
    }
    for linked in [
        LinkedExile::WithSource,
        LinkedExile::UntilSourceLeaves,
        LinkedExile::Champion,
    ] {
        let effect = Effect::exile_linked(ObjectSelector::This, linked);
        let name = format!("LinkedExile::{linked:?}");
        assert!(tokens_of(&spell(vec![effect])).contains(&(TokenKind::Variant, name_value(&name))));
    }
    let this = tokens_of(&spell(vec![Effect::exile(ObjectSelector::This)]));
    let attached = tokens_of(&spell(vec![Effect::exile(ObjectSelector::Attached)]));
    assert_ne!(this, attached);
    assert_eq!(this.len(), attached.len(), "the verb's shape is shared");
}

#[test]
fn every_target_relation_reaches_the_learning_tokens() {
    for relation in [
        TargetRelation::DistinctFromEarlier,
        TargetRelation::AttachedToEarlier(0),
        TargetRelation::DifferentControllerFrom(0),
        TargetRelation::OwnedByEarlier(0),
    ] {
        let name = format!("TargetRelation::{relation:?}");
        let name = name.split('(').next().unwrap();
        let clause = Effect::TargetClause {
            requirement: Box::new(TargetRequirement {
                relation: Some(relation),
                ..TargetRequirement::one(TargetSpec::creature())
            }),
            effects: vec![Effect::gain_life(1)],
        };
        assert!(
            tokens_of(&spell(vec![clause])).contains(&(TokenKind::Variant, name_value(name))),
            "{name}"
        );
    }
    let loaming = tokens_of(&card_definition("Loaming Shaman"));
    for name in [
        "TargetRelation::OwnedByEarlier",
        "Effect::ShuffleIntoLibrary",
    ] {
        assert!(loaming.contains(&(TokenKind::Variant, name_value(name))));
    }
}

// ---------------------------------------------------------------------------
// (b) Directed: each mechanic moves its named column or token.

#[test]
fn printed_and_granted_keywords_set_their_permanent_columns_and_tokens() {
    let (base_game, ogre) = ogre_game();
    let (base_obs, base) = observe(&base_game, 0);
    let bare = tokens_of(&ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        ..Default::default()
    }));
    for keyword in Keyword::ALL {
        let name = keyword.name();
        let keywords = Keywords::of(&[keyword]);

        if let Some((_, permanent_column)) = keyword_columns(keyword) {
            let mut granted = base_game.clone();
            let affected = granted.affected_permanent(ogre).unwrap();
            granted.apply_continuous(
                None,
                PlayerId(0),
                [affected],
                Modification::AddKeywords(keywords),
                EffectDuration::EndOfTurn,
            );
            let (_, after) = observe(&granted, 0);
            assert_eq!(
                changed(permanent_row(&base), permanent_row(&after)),
                [permanent_column],
                "{name}"
            );

            let mut printed = base_game.clone();
            let object = printed.state.permanents[ogre].as_ref().unwrap().object;
            printed.state[object].keywords = keywords;
            let (obs, after) = observe(&printed, 0);
            assert!(
                changed(
                    battlefield_row(&base_game, &base_obs, &base, ogre),
                    battlefield_row(&printed, &obs, &after, ogre),
                )
                .contains(&permanent_column),
                "{name}"
            );
        }

        let definition = ObjectDefinition::face(PrintedCharacteristics {
            name: "Gray Ogre".into(),
            keywords,
            ..Default::default()
        });
        let keyword_token = (TokenKind::Variant, name_value(&format!("Keyword::{name}")));
        let tokens = tokens_of(&definition);
        let at = tokens
            .iter()
            .position(|token| *token == (TokenKind::Field, name_value("keywords")))
            .unwrap();
        assert_eq!(
            &tokens[at + 1..at + 4],
            [
                (TokenKind::Structure, name_value("[")),
                keyword_token,
                (TokenKind::Structure, name_value("/[")),
            ],
            "{name}"
        );
        assert!(!bare.contains(&keyword_token), "{name}");
    }
}

#[test]
fn sorcery_timing_reaches_the_activated_ability_tokens() {
    let definition = ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        activated_abilities: vec![ActivatedAbilityDefinition {
            restrictions: ActivationRestrictions::sorcery(),
            effects: vec![Effect::surveil(1)],
            ..Default::default()
        }],
        ..Default::default()
    });
    let tokens = tokens_of(&definition);
    let at = tokens
        .iter()
        .position(|token| *token == (TokenKind::Field, name_value("sorcery_timing")))
        .expect("sorcery_timing token");
    assert_eq!(tokens[at + 1], (TokenKind::Boolean, 1));
}

#[test]
fn an_uncopiable_ability_reaches_the_activated_ability_tokens() {
    let definition = ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        activated_abilities: vec![ActivatedAbilityDefinition {
            cant_be_copied: true,
            effects: vec![Effect::surveil(1)],
            ..Default::default()
        }],
        ..Default::default()
    });
    let tokens = tokens_of(&definition);
    let at = tokens
        .iter()
        .position(|token| *token == (TokenKind::Field, name_value("cant_be_copied")))
        .expect("cant_be_copied token");
    assert_eq!(tokens[at + 1], (TokenKind::Boolean, 1));
}

#[test]
fn each_permanent_status_moves_its_named_column() {
    let (base_game, ogre) = ogre_game();
    let (_, base) = observe(&base_game, 0);
    let fields = permanent_fields(base_game.state.permanents[ogre].as_ref().unwrap());
    let mutate = |field: &str, permanent: &mut Permanent| match field {
        "loyalty_activated_this_turn" => permanent.loyalty_activated_this_turn = true,
        "control_differs_from_entry" => permanent.control_differs_from_entry = true,
        "tapped" => permanent.tapped = !permanent.tapped,
        "summoning_sick" => {
            permanent.without_continuous_control = !permanent.without_continuous_control
        }
        "damage" => permanent.damage = 1,
        "entered_this_turn" => permanent.entry_turn = base_game.state.turn.turn_number,
        "dealt_damage_this_turn" => {
            permanent.history.record_taken();
        }
        "dealt_combat_damage" => {
            permanent.history.record_dealt_combat();
        }
        "attacking" => permanent.attacking = true,
        other => panic!("no directed mutation for {other}"),
    };
    for (field, seen) in fields {
        let Seen::Permanent(column) = seen else {
            continue;
        };
        if matches!(field, "card" | "controller") {
            continue; // Identity of the row itself; covered by the encoder's own tests.
        }
        if matches!(field, "attached_to" | "timestamp") {
            // Need a real attachment, or other timestamps to be ranked
            // among; the directed v5 tests below reach these states.
            continue;
        }
        let mut game = base_game.clone();
        mutate(field, game.state.permanents[ogre].as_mut().unwrap());
        let (_, after) = observe(&game, 0);
        assert!(
            changed(permanent_row(&base), permanent_row(&after)).contains(&column),
            "{field} did not move column {column}"
        );
    }
}

#[test]
fn player_life_and_mana_move_their_named_columns() {
    let (base_game, _) = ogre_game();
    let (_, base) = observe(&base_game, 0);
    let fields = player_fields(&base_game.state.players[0]);
    for (field, seen) in fields {
        let Seen::Player(start, end) = seen else {
            continue;
        };
        let mut game = base_game.clone();
        let player = &mut game.state.players[0];
        match field {
            "life" => player.life = 7,
            "mana_pool" => player.mana_pool = Mana::parse("R").into(),
            "enduring_story" => player.enduring_story = true,
            other => panic!("no directed mutation for {other}"),
        }
        let (_, after) = observe(&game, 0);
        let moved = changed(base.row("agent_player", 0), after.row("agent_player", 0));
        assert!(
            moved.iter().any(|column| (start..end).contains(column)),
            "{field} moved {moved:?}, expected {start}..{end}"
        );
    }
}

#[test]
fn turn_history_moves_each_players_named_column() {
    let (base_game, _) = ogre_game();
    let (_, base) = observe(&base_game, 0);
    for (field, seen) in turn_fields(&base_game.state.turn) {
        let Seen::Player(start, end) = seen else {
            continue;
        };
        if start < player::KEEPS_RED_MANA && field != "turn_number" && field != "day_night" {
            continue; // Phase, step and the active player: the turn structure itself.
        }
        let mut game = base_game.clone();
        let turn = &mut game.state.turn;
        let history = &mut turn.history[0];
        match field {
            "turn_number" => turn.turn_number += 1,
            "day_night" => turn.day_night = Some(DayNight::Night),
            "history.cards_drawn" => history.cards_drawn += 1,
            "history.bent" => history.bent = 0b0101,
            "history.attacked" => history.attacked = true,
            "history.permanents_sacrificed" => history.permanents_sacrificed = 2,
            "history.land_entered" => history.land_entered = true,
            "extra_turns" => turn
                .extra_turns
                .push(managym::flow::turn::ExtraTurn::plain(PlayerId(0))),
            "additional_combats" => {
                turn.additional_combats
                    .push(managym::flow::turn::AdditionalCombat {
                        attackers: None,
                        followed_by_main: false,
                        after_main: false,
                    })
            }
            "additional_end_steps" => turn.additional_end_steps = 1,
            other => panic!("no directed mutation for {other}"),
        }
        let (_, after) = observe(&game, 0);
        let moved = changed(base.row("agent_player", 0), after.row("agent_player", 0));
        assert!(
            moved.iter().any(|column| (start..end).contains(column)),
            "{field} moved {moved:?}, expected {start}..{end}"
        );
        if field != "turn_number" && field != "day_night" {
            // Player 0's history is not the opponent's.
            assert!(
                changed(
                    base.row("opponent_player", 0),
                    after.row("opponent_player", 0)
                )
                .is_empty(),
                "{field}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// (c) Viewer safety: hidden cards change neither the tensor nor the catalog.

#[test]
fn opponent_hidden_cards_do_not_reach_the_viewer_tensor() {
    let game = |opponent: &[(&str, usize)]| {
        Game::new(
            vec![
                PlayerConfig::new("agent", deck(&[("Gray Ogre", 4), ("Mountain", 36)])),
                PlayerConfig::new("opponent", deck(opponent)),
            ],
            11,
            false,
        )
    };
    let mountains = game(&[("Mountain", 40)]);
    let ogres = game(&[("Gray Ogre", 20), ("Mountain", 20)]);
    let hand = |game: &Game| {
        let mut names = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(1))
            .iter()
            .map(|object| game.state[*object].name.clone())
            .collect::<Vec<_>>();
        names.sort();
        names
    };
    assert_ne!(hand(&mountains), hand(&ogres), "the hidden hands differ");
    let (_, left) = observe(&mountains, 0);
    let (_, right) = observe(&ogres, 0);
    for table in [
        "agent_player",
        "opponent_player",
        "agent_cards",
        "opponent_cards",
        "opponent_permanents",
        "known_hand",
        "known_library",
        "semantic_cards",
    ] {
        for seat in 0..2 {
            assert_eq!(left.seat(table, seat), right.seat(table, seat), "{table}");
        }
    }
}

#[test]
fn adventure_learning_tokens_encode_damage_without_printed_identity() {
    let pack = default_content_pack();
    let mut card = card_definition("Smaug, the Great Calamity");
    let original = definition_tokens(&card, pack).unwrap();
    let printed = std::sync::Arc::make_mut(&mut card.printed);
    let Some(managym::state::card::InsetSpell::Adventure(spell)) = printed.inset.as_mut() else {
        panic!("Smaug has an Adventure")
    };
    let spell = std::sync::Arc::make_mut(spell);
    spell.name = "Different name".into();
    spell.text_box = "Different wording".into();
    assert_eq!(original, definition_tokens(&card, pack).unwrap());
    let printed = std::sync::Arc::make_mut(&mut card.printed);
    let Some(managym::state::card::InsetSpell::Adventure(spell)) = printed.inset.as_mut() else {
        panic!("Smaug has an Adventure")
    };
    let spell = std::sync::Arc::make_mut(spell);
    spell.spell_effects.effects_mut().unwrap()[0] =
        Effect::deal_damage(4, ObjectSelector::target(TargetSpec::creature()));
    assert_ne!(original, definition_tokens(&card, pack).unwrap());
}

#[test]
fn object_replacements_project_whose_in_printed_programs() {
    use managym::state::card::{DamageRecipient, DamageSource};

    let assert_control_scope = |card: &ObjectDefinition, variant: &str, actor: &str| {
        let expected = [
            (TokenKind::Variant, name_value(variant)),
            (TokenKind::Field, name_value("whose")),
            (TokenKind::Structure, name_value("Whose")),
            (TokenKind::Field, name_value("controlled_by")),
            (TokenKind::Variant, name_value(actor)),
            (TokenKind::Structure, name_value("/Whose")),
        ];
        assert!(
            tokens_of(card)
                .windows(expected.len())
                .any(|w| w == expected),
            "{variant} on {}",
            card.registry_name()
        );
    };
    for (name, variant, actor) in [
        ("Head of the Hunt", "ExileIfWouldDie", "Actor::Opponent"),
        (
            "Garruk, Veiled Butcher",
            "ExileIfWouldDie",
            "Actor::Opponent",
        ),
        ("The Darkness Crystal", "ExileIfWouldDie", "Actor::Opponent"),
        ("Leader, Super-Genius", "ConniveInstead", "Actor::You"),
    ] {
        let card = card_definition(name);
        assert_control_scope(&card, &format!("ReplacementEffect::{variant}"), actor);
        let [effect] = card.printed.replacement_effects.as_slice() else {
            panic!("{name} should have one printed replacement");
        };
        let mut effect = effect.clone();
        match &mut effect {
            ReplacementEffect::ExileIfWouldDie { whose, .. }
            | ReplacementEffect::ConniveInstead { whose, .. } => *whose = Whose::ANY,
            _ => panic!("unexpected replacement on {name}"),
        }
        let program = serde_json::to_value(effect).unwrap();
        assert!(program[variant].get("whose").is_none(), "{name}");
    }

    for (name, variant) in [
        ("Twinflame Tyrant", "DamageSource::Matching"),
        ("Crystal Barricade", "DamageRecipient::Matching"),
    ] {
        assert_control_scope(&card_definition(name), variant, "Actor::You");
    }

    assert_eq!(
        DamageSource::matching(Whose::controlled_by(Actor::You), CardPredicate::default()),
        DamageSource::controlled_by(Actor::You),
    );
    assert_eq!(
        serde_json::to_value(DamageRecipient::player(Actor::You)).unwrap(),
        serde_json::json!({ "Matching": { "players": "You" } }),
    );
}

#[test]
fn learning_tokens_never_carry_names_or_printed_text() {
    let pack = default_content_pack();
    for (_, definition) in pack.definition_entries() {
        let tokens = definition_tokens(definition, pack).unwrap();
        for field in ["key", "scryfall_id", "name", "text_box"] {
            assert!(
                !tokens.contains(&(TokenKind::Field, name_value(field))),
                "{}: {field}",
                definition.name
            );
        }
        if !definition.text_box.is_empty() {
            assert!(!tokens.contains(&(TokenKind::Text, name_value(&definition.text_box))));
        }
    }
}

// ---------------------------------------------------------------------------
// Static abilities and additional costs.

/// The definition of the card named `name`, or of the token keyed `name`
/// (`token.*`), in the default pack.
fn card_definition(name: &str) -> ObjectDefinition {
    let pack = default_content_pack();
    let id = if name.starts_with("token.") {
        pack.token_id(name)
    } else {
        pack.definition_id(name)
    }
    .unwrap_or_else(|| panic!("{name}"));
    pack.definition(id).unwrap().clone()
}

/// The source of `fn name(` through the next top-level `fn` in `source`.
fn function_body<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let signature = format!("fn {name}(");
    if let Some(at) = source.find(&format!("\n{signature}")) {
        let start = at + 1;
        let end = source[start..]
            .find("\nfn ")
            .map_or(source.len(), |offset| start + offset);
        return Some(&source[start..end]);
    }
    // A test inside a top-level module shares that module's card constants
    // and setup helpers, so the module is its body.
    let test = source.find(&format!("\n    {signature}"))?;
    let start = source[..test].rfind("\nmod ")? + 1;
    let end = start + source[start..].find("\n}\n")?;
    Some(&source[start..end])
}

/// The cost a static ability gives other spells ("spells you cast have
/// delve"): its card prints that cost as much as a spell with the keyword.
fn granted_cost(ability: &StaticAbility) -> Option<&AlternativeCost> {
    match ability {
        StaticAbility::SpellsHaveAlternative { cost, .. } => Some(cost),
        _ => None,
    }
}

/// The statics an entry copy grants through its exceptions (CR 707.9b).
fn copy_exception_statics(
    effect: &managym::state::card::ReplacementEffect,
) -> impl Iterator<Item = &StaticAbility> {
    let exceptions = match effect {
        managym::state::card::ReplacementEffect::EntersAsCopy { exceptions, .. } => &exceptions[..],
        _ => &[],
    };
    exceptions.iter().filter_map(|exception| match exception {
        CopyException::GrantStatic(granted) | CopyException::GrantStaticIfAbsent(granted) => {
            Some(&**granted)
        }
        _ => None,
    })
}

/// The statics a card's continuous statics grant (Lord of Atlantis's islandwalk).
fn continuously_granted_statics(ability: &StaticAbility) -> impl Iterator<Item = &StaticAbility> {
    let modifications = match ability {
        StaticAbility::Continuous(continuous) => &continuous.modifications[..],
        _ => &[],
    };
    modifications
        .iter()
        .filter_map(|modification| match modification {
            Modification::GrantStatic(granted) => Some(&**granted),
            _ => None,
        })
}

/// Every variant is witnessed by a real card that prints it, and that card's
/// named directed test exists in its card test file and names the card.
#[test]
fn every_static_and_cost_variant_names_a_real_card_and_its_behavior_test() {
    let statics = static_witnesses().into_iter().map(|ability| {
        let row = static_seen(&ability);
        let card = card_definition(row.card);
        // A copy exception's grant (Flesh Duplicate's vanishing) prints it too.
        let printed = card
            .statics
            .iter()
            .chain(card.statics.iter().flat_map(continuously_granted_statics))
            .chain(
                card.replacement_effects
                    .iter()
                    .flat_map(copy_exception_statics),
            )
            .any(|candidate| std::mem::discriminant(candidate) == std::mem::discriminant(&ability));
        (row, printed)
    });
    let costs = cost_witnesses().into_iter().map(|cost| {
        let row = cost_seen(&cost);
        let card = card_definition(row.card);
        let printed = card
            .additional_costs
            .iter()
            .any(|candidate| std::mem::discriminant(candidate) == std::mem::discriminant(&cost));
        (row, printed)
    });
    let alternatives = alternative_cost_witnesses().into_iter().map(|cost| {
        let row = alternative_cost_seen(&cost);
        let card = card_definition(row.card);
        let printed = card
            .alternative_costs
            .iter()
            .chain(card.statics.iter().filter_map(granted_cost))
            .any(|candidate| std::mem::discriminant(candidate) == std::mem::discriminant(&cost));
        (row, printed)
    });
    for (row, printed) in statics.chain(costs).chain(alternatives) {
        assert!(printed, "{} does not print {}", row.card, row.token);
        let path = format!("{}/tests/cards/{}.rs", env!("CARGO_MANIFEST_DIR"), row.file);
        let source = std::fs::read_to_string(&path).unwrap();
        let body = function_body(&source, row.test)
            .unwrap_or_else(|| panic!("{path} has no test {}", row.test));
        // The test names the card itself or through a setup helper it calls.
        let card = format!("{:?}", row.card);
        let runs_card = body.contains(&card)
            || source
                .match_indices("\nfn ")
                .filter_map(|(at, _)| source[at + 4..].split('(').next())
                .any(|helper| {
                    body.contains(&format!("{helper}("))
                        && function_body(&source, helper).is_some_and(|it| it.contains(&card))
                });
        assert!(runs_card, "{} does not run {}", row.test, row.card);
        match row.seen {
            Seen::Permanent(column) => assert!(
                column < PERMANENT_DIM && column != permanent::VALID,
                "{}",
                row.token
            ),
            Seen::Card(column) => assert!(column < CARD_DIM, "{}", row.token),
            Seen::Player(start, end) => assert!(start < end && end <= PLAYER_DIM, "{}", row.token),
            Seen::Via(place) | Seen::Actions(place) | Seen::Transient(place) => {
                assert!(!place.is_empty(), "{}", row.token)
            }
            Seen::Fact(kind) => assert!(!fact_field(kind).is_empty(), "{}", row.token),
            Seen::Identity => panic!("{} is rules, not identity", row.token),
        }
    }
}

/// Each variant's token is in the real card's tokens, and removing the
/// ability from the card removes the token and changes the card's tokens.
#[test]
fn every_static_and_cost_variant_reaches_the_learning_tokens() {
    let variant = |name: &str| (TokenKind::Variant, name_value(name));
    for ability in static_witnesses() {
        let row = static_seen(&ability);
        let card = card_definition(row.card);
        let mut names = vec![row.token];
        if let StaticAbility::BlockRestriction(restriction) = &ability {
            names.push(block_restriction_token(restriction));
        }
        let tokens = tokens_of(&card);
        let mut stripped = card.clone();
        let printed = Arc::make_mut(&mut stripped.printed);
        printed.statics.retain(|candidate| {
            std::mem::discriminant(candidate) != std::mem::discriminant(&ability)
        });
        for candidate in &mut printed.statics {
            if let StaticAbility::Continuous(continuous) = candidate {
                continuous.modifications.retain(|modification| {
                    !matches!(modification, Modification::GrantStatic(granted)
                        if std::mem::discriminant(&**granted) == std::mem::discriminant(&ability))
                });
            }
        }
        // A copy exception granting the same static (Sakashima) goes too.
        for effect in &mut printed.replacement_effects {
            if let managym::state::card::ReplacementEffect::EntersAsCopy { exceptions, .. } = effect
            {
                exceptions.retain(|exception| {
                    !matches!(exception, CopyException::GrantStatic(granted)
                        | CopyException::GrantStaticIfAbsent(granted)
                        if std::mem::discriminant(&**granted) == std::mem::discriminant(&ability))
                });
            }
        }
        let without = tokens_of(&stripped);
        assert_ne!(tokens, without, "{}", row.card);
        for name in names {
            assert!(tokens.contains(&variant(name)), "{} lacks {name}", row.card);
            assert!(!without.contains(&variant(name)), "{name}");
        }
        // The token also appears for a bare definition with only this ability.
        let bare = ObjectDefinition::face(PrintedCharacteristics {
            name: "Gray Ogre".into(),
            statics: vec![ability.clone()],
            ..Default::default()
        });
        assert!(
            tokens_of(&bare).contains(&variant(row.token)),
            "{ability:?}"
        );
    }
    for cost in cost_witnesses() {
        let row = cost_seen(&cost);
        let card = card_definition(row.card);
        let tokens = tokens_of(&card);
        let mut stripped = card.clone();
        let differs = |candidate: &AdditionalCost| {
            std::mem::discriminant(candidate) != std::mem::discriminant(&cost)
        };
        let printed = Arc::make_mut(&mut stripped.printed);
        printed.additional_costs.retain(differs);
        let without = tokens_of(&stripped);
        assert_ne!(tokens, without, "{}", row.card);
        assert!(tokens.contains(&variant(row.token)), "{}", row.card);
        assert!(!without.contains(&variant(row.token)), "{}", row.token);
    }
    for cost in alternative_cost_witnesses() {
        let row = alternative_cost_seen(&cost);
        let card = card_definition(row.card);
        let tokens = tokens_of(&card);
        let mut stripped = card.clone();
        let differs = |candidate: &AlternativeCost| {
            std::mem::discriminant(candidate) != std::mem::discriminant(&cost)
        };
        let printed = Arc::make_mut(&mut stripped.printed);
        printed.alternative_costs.retain(differs);
        printed
            .statics
            .retain(|ability| granted_cost(ability).is_none_or(|cost| differs(cost)));
        // The changed text keeps its keyword ability (CR 702.96a, 702.148a).
        if let Some(InsetSpell::Cleave(swapped) | InsetSpell::Overload(swapped)) =
            printed.inset.as_mut()
        {
            Arc::make_mut(swapped).alternative_costs.retain(differs);
        }
        let without = tokens_of(&stripped);
        assert_ne!(tokens, without, "{}", row.card);
        assert!(tokens.contains(&variant(row.token)), "{}", row.card);
        assert!(!without.contains(&variant(row.token)), "{}", row.token);
    }
}

/// Every variant whose row names a tensor column moves that column when the
/// ogre gains it: ward, kicker, optional waterbend and pay-life-or-mana set card
/// columns; a continuous P/T effect moves the permanent's power column.
#[test]
fn tensor_visible_statics_and_costs_move_their_named_columns() {
    let (mut base_game, ogre) = ogre_game();
    base_game
        .scenario_force_card_in_hand(PlayerId(0), "Gray Ogre")
        .unwrap();
    let hand = *base_game
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(0))
        .iter()
        .find(|&&id| base_game.state[id].name == "Gray Ogre")
        .unwrap();
    let (base_obs, base) = observe(&base_game, 0);
    let object = base_game.state.permanents[ogre].as_ref().unwrap().object;
    let edits = static_witnesses()
        .into_iter()
        .map(|ability| {
            let row = static_seen(&ability);
            let edit: Box<dyn Fn(&mut PrintedCharacteristics)> =
                Box::new(move |definition| definition.statics.push(ability.clone()));
            (row, edit)
        })
        .chain(cost_witnesses().into_iter().map(|cost| {
            let row = cost_seen(&cost);
            let edit: Box<dyn Fn(&mut PrintedCharacteristics)> =
                Box::new(move |definition| definition.additional_costs.push(cost.clone()));
            (row, edit)
        }))
        .chain(alternative_cost_witnesses().into_iter().map(|cost| {
            let row = alternative_cost_seen(&cost);
            let edit: Box<dyn Fn(&mut PrintedCharacteristics)> =
                Box::new(move |definition| definition.alternative_costs.push(cost.clone()));
            (row, edit)
        }));
    let mut checked = 0;
    for (row, edit) in edits {
        let mut game = base_game.clone();
        edit(
            &mut game.state[if matches!(row.seen, Seen::Card(_)) {
                hand
            } else {
                object
            }],
        );
        let (obs, after) = observe(&game, 0);
        let moved = match row.seen {
            Seen::Card(column) => changed(
                &listed_card_row(&base_obs, base_game.state[hand].id.0 as i32).unwrap(),
                &listed_card_row(&obs, base_game.state[hand].id.0 as i32).unwrap(),
            )
            .contains(&column),
            Seen::Permanent(column) => {
                changed(permanent_row(&base), permanent_row(&after)).contains(&column)
            }
            _ => continue,
        };
        assert!(moved, "{} did not move its column", row.token);
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// With no maximum hand size, the hand-count column keeps its size through
/// cleanup; without it, the controller discards to seven.
#[test]
fn no_maximum_hand_size_keeps_the_hand_count_column_through_cleanup() {
    let hand_column = |has_static: bool| {
        let mut s = ur_lessons_setup();
        let proft = put_onto_battlefield(&mut s, 0, "Proft's Eidetic Memory");
        s.pass_priority();
        resolve_top(&mut s);
        if !has_static {
            let object = card_of(&s, proft);
            move_card(&mut s, object, ZoneType::Hand);
        }
        s.game_mut().draw_cards(PlayerId(0), 5);
        s.advance_to_active_step(0, StepKind::End);
        resolve_top(&mut s);
        while s.action_space().kind == ActionSpaceKind::Discard {
            s.step_action(0);
        }
        s.advance_to_active_step(1, StepKind::Upkeep);
        let (_, encoded) = observe(s.game(), 0);
        let row = encoded.row("agent_player", 0);
        assert_eq!(row[player::NO_MAXIMUM_HAND_SIZE], 0.0);
        row[player::HAND_COUNT]
    };
    let kept = hand_column(true);
    let discarded = hand_column(false);
    assert_eq!(discarded, 7.0 / 60.0);
    assert!(kept > discarded, "{kept} vs {discarded}");
}

/// June's conditional unblockability removes the blocks against it from the
/// defending player's action tensor.
#[test]
fn cant_be_blocked_if_removes_blocks_from_the_action_tensor() {
    let valid_actions = |draws: usize| {
        let mut s = five_color_setup(&["June, Bounty Hunter", "Callous Inspector"]);
        let june = s.force_permanent_on_battlefield(0, "June, Bounty Hunter");
        s.force_permanent_on_battlefield(1, "Callous Inspector");
        clear_summoning_sickness(&mut s, june);
        s.game_mut().draw_cards(PlayerId(0), draws);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        s.declare_attack();
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let (_, encoded) = observe(s.game(), 1);
        encoded.count("actions")
    };
    assert!(valid_actions(2) < valid_actions(0));
}

// ---------------------------------------------------------------------------
// Tokens.

/// Every `token.*` definition is a definition reference from a card that
/// creates it, and a created token's observation carries its characteristics.
#[test]
fn every_token_is_referenced_by_its_creator_and_observed_with_its_characteristics() {
    let pack = default_content_pack();
    let catalog = catalog_tokens(pack).unwrap();
    let tokens = managym_cards::token_catalog();
    assert!(!tokens.is_empty());
    for definition in tokens {
        let row = pack.token_id(definition.key).unwrap();
        let token = pack.definition(row).unwrap();
        assert!(
            token.kind == managym_state::game_object::ObjectKind::Token,
            "{}",
            token.key
        );
        let row = row.0 as i32;
        let referencing = catalog
            .definition_ref_source_tokens
            .iter()
            .zip(&catalog.definition_ref_target_rows)
            .filter(|(_, &target)| target == row)
            .count();
        assert!(
            referencing > 0,
            "{}: {referencing} creating references",
            token.key
        );

        let (mut game, ogre) = ogre_game();
        if token.types.is_enchantment() && token.subtypes.iter().any(|name| name == "Aura") {
            game.create_token_attached(token.key, PlayerId(0), ogre);
        } else {
            game.create_token(token.key, PlayerId(0));
        }
        let (observation, encoded) = observe(&game, 0);
        let slot = observation
            .agent_permanents
            .iter()
            .position(|permanent| {
                permanent.characteristics.name == token.name && permanent.is_token
            })
            .unwrap_or_else(|| panic!("{} is not observed", token.key));
        let row = encoded.row("agent_permanents", slot);
        assert_eq!(
            row[permanent::IS_TOKEN],
            1.0,
            "{} is_token column",
            token.key
        );
        assert_eq!(
            row[permanent::IS_CREATURE],
            f32::from(token.types.is_creature())
        );
        assert_eq!(
            row[permanent::IS_ARTIFACT],
            f32::from(token.types.is_artifact())
        );
        assert_eq!(
            row[permanent::FLYING],
            f32::from(token.keywords.has(Keyword::Flying))
        );
    }
}

// ---------------------------------------------------------------------------
// Policy input: every `Observation` field.

// ---------------------------------------------------------------------------
// Guard
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Buffer {
    Player,
    Card,
    Permanent,
    Relation,
    Action,
    Facts,
    /// `player_turn_state`: one row per seat.
    PlayerTurnState,
    /// `card_turn_state`: one value per card row.
    CardTurnState,
    /// Input v11 `stack`: one row per spell or ability.
    Stack,
}

impl Buffer {
    /// Row width.
    fn width(self) -> usize {
        match self {
            Buffer::Player => PLAYER_DIM,
            Buffer::Card => CARD_DIM,
            Buffer::Permanent => PERMANENT_DIM,
            Buffer::Relation => RELATION_DIM,
            Buffer::Action => managym::agent::observation_encoder::ACTION_DIM,
            Buffer::Facts => FACT_DIM,
            Buffer::PlayerTurnState => TURN_STATE_DIM,
            Buffer::CardTurnState => 1,
            Buffer::Stack => STACK_DIM,
        }
    }

    /// The row's validity column; player validity is a buffer of its own.
    fn validity(self) -> Option<usize> {
        match self {
            Buffer::Player | Buffer::PlayerTurnState | Buffer::CardTurnState => None,
            Buffer::Stack => Some(stack::VALID),
            Buffer::Relation => Some(relation::VALID),
            Buffer::Facts => Some(fact::VALID),
            Buffer::Action => Some(action::VALID),
            Buffer::Permanent => Some(permanent::VALID),
            Buffer::Card => Some(card::VALID),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Encoded {
    /// Columns `start..start + len` of the named row buffer.
    Columns(Buffer, usize, usize),
    /// Object index + 1 of another object: a join, never a magnitude.
    Join(Buffer, usize),
    /// Fixed by the card definition, which its row's definition reference names.
    Definition,
    /// Which seat's buffer holds the row, or the agent-relative view itself.
    Side,
    /// The object-table key that focus and joins resolve to.
    Identity,
    /// Rows of their own: cards, permanents, relations, events, actions,
    /// action focus, known hand or definition references.
    Rows(&'static str),
    /// Fact rows of this kind, joined to the field's object.
    Fact(FactKind),
    /// A further ordered occurrence of a fact kind another field owns,
    /// separated by an ordinal reset.
    FactOccurrence(FactKind),
    /// Not a decision input, for the stated reason.
    Excluded(&'static str),
}

/// The field each fact kind states; no wildcard, so a new kind must name it.
fn fact_field(kind: FactKind) -> &'static str {
    match kind {
        FactKind::ContinuationProgram => "ContinuationFrame.program",
        FactKind::EffectProgram => "ContinuousEffectData.program",
        FactKind::ChosenColor
        | FactKind::ChosenSubtype
        | FactKind::ChosenName
        | FactKind::ChosenOpponent
        | FactKind::ChosenParity => "PermanentData.chosen",
        FactKind::CombatDamageSource => "PlayerData.combat_damage_sources",
        FactKind::CounterPutThisTurn => "PermanentData.counters_put_this_turn",
        FactKind::EffectiveColor => "PermanentData.colors",
        FactKind::KeywordCounterTimestamp => "PermanentData.keyword_counter_timestamps",
        FactKind::Counter => "PermanentData.counters",
        FactKind::AddedSubtype => "PermanentData.temp_subtypes",
        FactKind::SetName => "PermanentData.name",
        FactKind::SetCreatureType => "PermanentData.creature_types",
        FactKind::Keyword => "CharacteristicsData.keywords",
        FactKind::TriggeringAmount => "ContinuationFrame.triggering_amount",
        FactKind::AbilityResolution => "PermanentData.ability_resolutions",
        FactKind::UsedAbility => "PermanentData.used_abilities",
        FactKind::Copy => "PermanentData.copy",
        FactKind::CopyException => "CopyData.exceptions",
        FactKind::Transforms => "PermanentData.transforms",
        FactKind::CombatRestriction => "ContinuationFrame.attackers",
    }
}

fn column(buffer: Buffer, index: usize) -> Encoded {
    Encoded::Columns(buffer, index, 1)
}

/// `(field, encodings)` for every field of `$ty`. The pattern is exhaustive,
/// so a new field fails to compile until it is listed here.
macro_rules! encoding {
    ($ty:ident { $($field:ident => [$($encoded:expr),+ $(,)?]),* $(,)? }) => {{
        #[allow(dead_code)]
        fn exhaustive(value: &$ty) {
            let $ty { $($field: _),* } = value;
        }
        vec![$((concat!(stringify!($ty), ".", stringify!($field)), vec![$($encoded),+])),*]
    }};
}

const HISTORY: &str = "zone and incarnation metadata belong to the public history rows \
    (policy_history_version 1); the v0 event tensor is frozen";

fn guard() -> Vec<(&'static str, Vec<Encoded>)> {
    use Buffer::*;
    use Encoded::*;
    let mut fields = encoding!(Observation {
        shared_effects => [Rows("v7 effects, effect_details, effect_members")],
        continuation => [Rows("relations")],
        decision => [Excluded("typed holder for the built-in heuristic; relations carry its facts")],
        decklists_closed => [column(Player, player::DECKLISTS_OPEN)],
        game_over => [Excluded("no decision follows the end of the game")],
        won => [Excluded("no decision follows the end of the game")],
        turn => [Rows("player")],
        action_space => [Rows("actions")],
        agent => [Rows("agent_player")],
        agent_cards => [Rows("agent_cards")],
        agent_sideboard => [Rows("agent_cards")],
        agent_permanents => [Rows("agent_permanents")],
        opponent => [Rows("opponent_player")],
        opponent_cards => [Rows("opponent_cards")],
        opponent_permanents => [Rows("opponent_permanents")],
        stack_objects => [Rows("stack"), Rows("relations")],
        recent_events => [Rows("events")],
        policy_history => [Rows("events")],
        decision_memory => [Rows("decision_records, decision_references, decision_reference_details and decision_members")],
    });
    fields.extend(encoding!(SharedEffectData {
        effect => [Rows("v7 effects columns 0..10, 11 and effect_details")],
        controller_id => [Rows("v7 effects column 10: exact player join")],
        source => [Rows("v7 effects column 12: exact source join")],
        members => [Rows("v7 effects columns 15/16 index effect_members")],
    }));
    fields.extend(encoding!(EffectObject {
        object_id => [Identity, Rows("v7 controller/source/member joins")],
        incarnation => [Identity, Rows("native exact-reference admission, never a numeric identity feature")],
    }));
    fields.extend(encoding!(EffectMembership {
        target => [Rows("v7 effect_members column 0: exact affected object")],
        order => [Rows("v7 effect_members column 1: reversible native record order")],
    }));
    fields.extend(encoding!(TurnData {
        creature_died_this_turn => [column(PlayerTurnState, turn_state::CREATURES_DIED)],
        day_night => [Columns(Player, player::IS_DAY, 2)],
        turn_number => [column(Player, player::TURN)],
        phase => [Columns(Player, player::PHASE_BEGINNING, 5)],
        step => [
            Columns(Player, player::STEP_UNTAP, 12),
            column(Player, player::STEP_FIRST_STRIKE_COMBAT_DAMAGE),
        ],
        active_player_id => [column(Player, player::IS_ACTIVE)],
        agent_player_id => [Side],
        last_turn_player_id => [column(PlayerTurnState, turn_state::WAS_ACTIVE_LAST_TURN)],
    }));
    fields.extend(encoding!(PlayerData {
        player_index => [column(Player, player::SEAT)],
        id => [Identity],
        is_agent => [Side],
        is_active => [column(Player, player::IS_ACTIVE)],
        life => [column(Player, player::LIFE)],
        counters => [FactOccurrence(FactKind::Counter)],
        zone_counts => [Columns(Player, player::LIBRARY_COUNT, 7)],
        graveyard_lessons => [column(Player, player::GRAVEYARD_LESSONS)],
        combat_mana => [column(Player, player::COMBAT_MANA)],
        mana => [Columns(Player, player::MANA_WHITE, 6)],
        lesson_mana => [Columns(Player, player::LESSON_MANA_WHITE, 6)],
        restricted_mana => [Rows("restricted mana below")],
        pooled_mana_classes => [Rows("pooled mana classes below")],
        spent_graveyard_types => [FactOccurrence(FactKind::EffectProgram)],
        combat_damage_sources => [Fact(FactKind::CombatDamageSource)],
        hand_only_until => [column(Player, player::HAND_ONLY)],
        known_hand => [Rows("known_hand")],
        known_library => [Rows("known_library")],
        main_counts => [Rows("decklists")],
        unseen_counts => [Rows("decklists")],
        sideboard_counts => [Rows("decklists")],
        remaining_sideboard_counts => [Rows("decklists")],
        keeps_red_mana => [column(Player, player::KEEPS_RED_MANA)],
        hexproof => [column(Player, player::HEXPROOF)],
        no_maximum_hand_size => [column(Player, player::NO_MAXIMUM_HAND_SIZE)],
        enduring_story => [column(Player, player::ENDURING_STORY)],
        speed => [Encoded::Excluded("v11 policy inputs are frozen")],
        effects => [Rows("shared-effect rows, ContinuousEffectData below")],
        turn_history => [Rows("turn history below")],
        noncombat_damage_taken_last_turn => [column(PlayerTurnState, turn_state::NONCOMBAT_DAMAGE_TAKEN_LAST_TURN)],
        spells_cast => [column(PlayerTurnState, turn_state::SPELLS_CAST)],
        spells_cast_last_turn => [column(PlayerTurnState, turn_state::SPELLS_CAST_LAST_TURN)],
        extra_turns => [column(Player, player::EXTRA_TURNS)],
        extra_turns_begun => [Encoded::Excluded("v11 columns are frozen; the Scene player facts carry it")],
        cast_in_earlier_turn => [Encoded::Excluded("v11 columns are frozen; the Scene player facts carry it")],
        additional_combats => [column(Player, player::ADDITIONAL_COMBATS)],
        additional_upkeep_steps => [Encoded::Excluded("v11 columns are frozen; the Scene turn schedule carries it")],
        additional_end_steps => [column(Player, player::ADDITIONAL_END_STEPS)],
    }));
    fields.extend(encoding!(PlayerTurnHistory {
        attacked => [column(Player, player::ATTACKED)],
        permanents_sacrificed => [column(Player, player::PERMANENTS_SACRIFICED)],
        land_entered => [column(Player, player::LAND_ENTERED)],
        cards_drawn => [column(Player, player::CARDS_DRAWN)],
        bent => [Columns(Player, player::BENT_WATER, 4)],
        life_gains => [column(PlayerTurnState, turn_state::LIFE_GAINS)],
        life_gained => [column(PlayerTurnState, turn_state::LIFE_GAINED)],
        mana_spent_casting => [column(PlayerTurnState, turn_state::MANA_SPENT_CASTING)],
        creatures_died => [column(PlayerTurnState, turn_state::CREATURES_DIED)],
        permanents_left => [column(PlayerTurnState, turn_state::PERMANENTS_LEFT)],
        nonland_permanents_left => [column(PlayerTurnState, turn_state::NONLAND_PERMANENTS_LEFT)],
        warped_this_turn => [column(PlayerTurnState, turn_state::WARPED_THIS_TURN)],
        loyalty_abilities_activated => [column(PlayerTurnState, turn_state::LOYALTY_ABILITIES_ACTIVATED)],
        exhaust_abilities_activated => [column(PlayerTurnState, turn_state::EXHAUST_ABILITIES_ACTIVATED)],
        speed_trigger_fired => [Encoded::Excluded("the engine queues the speed trigger itself; it is never offered as a choice")],
        cards_discarded => [column(PlayerTurnState, turn_state::CARDS_DISCARDED)],
        cards_from_library_to_graveyard => [column(PlayerTurnState, turn_state::CARDS_FROM_LIBRARY_TO_GRAVEYARD)],
        scried => [column(PlayerTurnState, turn_state::SCRIED)],
        surveilled => [column(PlayerTurnState, turn_state::SURVEILLED)],
        proliferated => [column(PlayerTurnState, turn_state::PROLIFERATED)],
        flipped_coin => [column(PlayerTurnState, turn_state::FLIPPED_COIN)],
        plays_outside_hand => [column(PlayerTurnState, turn_state::PLAYS_OUTSIDE_HAND)],
        cards_left_graveyard => [Encoded::Excluded("v11 policy inputs are frozen")],
        cards_put_into_exile => [Encoded::Excluded("v11 policy inputs are frozen")],
        tokens_created => [Encoded::Excluded("a fixed column would widen the frozen player turn state; the Scene turn fact carries it, and the offer to replace shows the window is open")],
        dilemmas_faced => [Encoded::Excluded("a fixed column would widen the frozen player turn state; the Scene turn fact carries it")],
        permanents_returned_to_hand => [Encoded::Excluded("a fixed column would widen the frozen player turn state; the Scene turn fact carries it")],
        plus_one_counters_put_on_creatures => [column(PlayerTurnState, turn_state::PLUS_ONE_COUNTERS_PUT_ON_CREATURES)],
        counters_put_on_creatures => [Excluded("v11 columns are frozen; the Scene turn-history fact carries it")],
        searched_library => [column(PlayerTurnState, turn_state::SEARCHED_LIBRARY)],
        noncombat_damage_taken => [column(PlayerTurnState, turn_state::NONCOMBAT_DAMAGE_TAKEN)],
        combat_damage_taken => [column(PlayerTurnState, turn_state::COMBAT_DAMAGE_TAKEN)],
        equip_abilities_activated => [column(PlayerTurnState, turn_state::EQUIP_ABILITIES_ACTIVATED)],
        max_attack_batch_power => [column(PlayerTurnState, turn_state::MAX_ATTACK_BATCH_POWER)],
        combat_phases => [column(PlayerTurnState, turn_state::COMBAT_PHASES)],
        end_steps => [column(PlayerTurnState, turn_state::END_STEPS)],

        life_lost => [column(PlayerTurnState, turn_state::LIFE_LOST)],
    }));
    fields.extend(encoding!(CharacteristicsData {
        name => [Definition],
        text_box => [Definition],
        power => [column(Card, card::POWER), column(Permanent, permanent::POWER), column(Stack, stack::POWER)],
        printed_loyalty => [column(Card, card::PRINTED_LOYALTY), column(Permanent, permanent::PRINTED_LOYALTY), column(Stack, stack::PRINTED_LOYALTY)],
        toughness => [column(Card, card::TOUGHNESS), column(Permanent, permanent::TOUGHNESS), column(Stack, stack::TOUGHNESS)],
        is_legendary => [
            column(Card, card::IS_LEGENDARY),
            column(Permanent, permanent::IS_LEGENDARY),
            column(Stack, stack::IS_LEGENDARY),
        ],
        is_ally => [column(Card, card::IS_ALLY), column(Permanent, permanent::IS_ALLY)],
        is_lesson => [column(Card, card::IS_LESSON), column(Permanent, permanent::IS_LESSON)],
        ward_cost => [Columns(Card, card::HAS_WARD, 2), Columns(Permanent, permanent::HAS_WARD, 2)],
        ward_life => [
            column(Card, card::HAS_WARD),
            column(Permanent, permanent::HAS_WARD),
            FactOccurrence(FactKind::EffectProgram),
        ],
        ward_program => [FactOccurrence(FactKind::EffectProgram)],
        kicker_cost => [Columns(Card, card::HAS_KICKER, 2)],
        card_types => [Rows("card types below")],
        keywords => [Rows("evergreen keyword columns"), Fact(FactKind::Keyword)],
        mana_cost => [
            column(Card, card::MANA_VALUE),
            column(Permanent, permanent::MANA_VALUE),
            column(Stack, stack::MANA_VALUE),
            Definition,
        ],
        // Face-down cards are foretold, and only their owner sees them.
    }));
    fields.extend(encoding!(CardData {
        characteristics => [Rows("CharacteristicsData below")],
        zone => [Columns(Card, card::ZONE_LIBRARY, 7)],
        owner_id => [column(Card, card::IS_MINE), Side],
        id => [Identity],
        registry_key => [Rows("semantic_cards")],
        is_token => [
            column(Card, card::IS_TOKEN),
            column(Permanent, permanent::IS_TOKEN),
            column(Stack, stack::IS_COPY),
        ],
        face_down => [column(Card, card::PERMISSION_FORETOLD), FactOccurrence(FactKind::EffectProgram)],
        cast_permissions => [Rows("cast permission below"), FactOccurrence(FactKind::EffectProgram)],
        x => [Columns(Card, card::HAS_X, 2), Columns(Stack, stack::HAS_X, 2)],
        from_battlefield_this_turn => [column(CardTurnState, 0)],
        put_into_graveyard_this_turn => [column(Card, card::PUT_INTO_GRAVEYARD_THIS_TURN)],
        discarded_this_turn => [Excluded("v11 policy inputs are frozen")],
        drawn_this_turn => [Excluded("v11 policy inputs are frozen")],
        counters => [FactOccurrence(FactKind::Counter)],
        chosen_creature_type => [FactOccurrence(FactKind::ChosenSubtype)],
        colors => [FactOccurrence(FactKind::EffectiveColor)],
    }));
    fields.extend(encoding!(CastPermissionData {
        player_id => [Columns(Card, card::PERMISSION, 2)],
        cost => [Columns(Card, card::PERMISSION_HAS_COST, 2)],
        this_turn => [column(Card, card::PERMISSION_THIS_TURN)],
        own_turn_only => [column(Card, card::PERMISSION_OWN_TURN_ONLY)],
        after_turn => [column(Card, card::PERMISSION_NOT_YET)],
        source_permanent_id => [column(Card, card::PERMISSION_HAS_SOURCE)],
        flash => [column(Card, card::PERMISSION_FLASH)],
        any_mana => [column(Card, card::PERMISSION_ANY_MANA)],
        waterbend => [column(Card, card::PERMISSION_WATERBEND)],
        flashback => [FactOccurrence(FactKind::EffectProgram)],
        follows_source_controller => [FactOccurrence(FactKind::EffectProgram)],
        harmonize => [FactOccurrence(FactKind::EffectProgram)],
        on_adventure => [FactOccurrence(FactKind::EffectProgram)],
        prepared => [FactOccurrence(FactKind::EffectProgram)],
        face_down => [FactOccurrence(FactKind::EffectProgram)],
        play_lands => [FactOccurrence(FactKind::EffectProgram)],
        pay_life => [FactOccurrence(FactKind::EffectProgram)],
        put_lore_counter_on_source => [FactOccurrence(FactKind::EffectProgram)],
        until_your_next_end_step => [FactOccurrence(FactKind::EffectProgram)],
        one_of => [FactOccurrence(FactKind::EffectProgram)],
        condition => [FactOccurrence(FactKind::EffectProgram)],
        foretold => [column(Card, card::PERMISSION_FORETOLD)],
        through_next_turn => [column(Card, card::PERMISSION_THROUGH_NEXT_TURN)],
        cost_increase => [FactOccurrence(FactKind::EffectProgram)],
        lands_enter_tapped => [FactOccurrence(FactKind::EffectProgram)],
        warped => [FactOccurrence(FactKind::EffectProgram)],
    }));
    fields.extend(encoding!(PooledManaClassData {
        combat => [FactOccurrence(FactKind::EffectProgram)],
        expiry => [FactOccurrence(FactKind::EffectProgram)],
        restriction => [FactOccurrence(FactKind::EffectProgram)],
        effect => [FactOccurrence(FactKind::EffectProgram)],
        mana => [
            FactOccurrence(FactKind::EffectProgram),
            Columns(Player, player::MANA_WHITE, 6),
        ],
        program => [FactOccurrence(FactKind::EffectProgram)],
    }));
    fields.extend(encoding!(RestrictedManaData {
        spells => [Columns(Player, player::RESTRICTED_LESSON_WHITE, 18)],
        abilities => [Columns(Player, player::RESTRICTED_LESSON_WHITE, 18)],
        except_nonartifact_spells => [Columns(PlayerTurnState, turn_state::NONARTIFACT_MANA_WHITE, 6)],
        mana => [
            Columns(Player, player::RESTRICTED_LESSON_WHITE, 18),
            Columns(Player, player::LESSON_MANA_WHITE, 6),
            Columns(PlayerTurnState, turn_state::NONARTIFACT_MANA_WHITE, 6),
        ],
    }));
    fields.extend(encoding!(CardTypeData {
        is_castable => [Definition],
        is_permanent => [Definition],
        is_non_land_permanent => [Definition],
        is_non_creature_permanent => [Definition],
        is_spell => [Definition],
        is_creature => [
            column(Card, card::IS_CREATURE),
            column(Permanent, permanent::IS_CREATURE),
            column(Stack, stack::IS_CREATURE),
        ],
        is_land => [
            column(Card, card::IS_LAND),
            column(Permanent, permanent::IS_LAND),
            column(Stack, stack::IS_LAND),
        ],
        is_planeswalker => [
            column(Card, card::IS_PLANESWALKER),
            column(Permanent, permanent::IS_PLANESWALKER),
            column(Stack, stack::IS_PLANESWALKER),
        ],
        is_enchantment => [
            column(Card, card::IS_ENCHANTMENT),
            column(Permanent, permanent::IS_ENCHANTMENT),
            column(Stack, stack::IS_ENCHANTMENT),
        ],
        is_artifact => [
            column(Card, card::IS_ARTIFACT),
            column(Permanent, permanent::IS_ARTIFACT),
            column(Stack, stack::IS_ARTIFACT),
        ],
        is_kindred => [Definition],
        is_battle => [
            column(Card, card::IS_BATTLE),
            column(Permanent, permanent::IS_BATTLE),
            column(Stack, stack::IS_BATTLE),
        ],
    }));
    fields.extend(encoding!(SideboardCardData {
        candidate_id => [Identity, column(Card, card::OUTSIDE)],
        owner_id => [column(Card, card::IS_MINE)],
        registry_key => [Rows("semantic_cards")],
        name => [Definition],
        text_box => [Definition],
    }));
    fields.extend(encoding!(PermanentData {
        chosen => [Fact(FactKind::ChosenColor), Fact(FactKind::ChosenSubtype), Fact(FactKind::ChosenName), Fact(FactKind::ChosenOpponent), Fact(FactKind::ChosenParity)],
        front_mana_value => [column(Permanent, permanent::MANA_VALUE)],
        back_face_up => [column(Permanent, permanent::DOUBLE_FACED_ORIENTATION)],
        colors => [Fact(FactKind::EffectiveColor)],
        keyword_counter_timestamps => [Fact(FactKind::KeywordCounterTimestamp)],
        transforms => [Fact(FactKind::Transforms)],
        id => [Identity],
        registry_key => [Join(Permanent, permanent::DEFINITION)],
        controller_id => [column(Permanent, permanent::IS_MINE), Side],
        tapped => [column(Permanent, permanent::TAPPED)],
        damage => [column(Permanent, permanent::DAMAGE)],
        is_summoning_sick => [column(Permanent, permanent::SUMMONING_SICK)],
        plus1_counters => [column(Permanent, permanent::PLUS_ONE_COUNTERS), Rows("Counter fact rows")],
        cant_be_blocked_this_turn => [column(Permanent, permanent::CANT_BE_BLOCKED_THIS_TURN)],
        is_animated => [column(Permanent, permanent::ANIMATED)],
        has_exile_link => [column(Permanent, permanent::HAS_EXILE_LINK)],
        exile_if_dies_this_turn => [column(Permanent, permanent::EXILE_IF_DIES_THIS_TURN)],
        blocked => [column(Permanent, permanent::BLOCKED)],
        entry_controller_id => [column(Permanent, permanent::CONTROL_DIFFERS_FROM_ENTRY)],
        first_strike_participant => [column(Permanent, permanent::FIRST_STRIKE_PARTICIPANT)],
        dealt_combat_damage => [column(Permanent, permanent::DEALT_COMBAT_DAMAGE)],
        attacking => [column(Permanent, permanent::ATTACKING)],
        exhausted_abilities => [column(Permanent, permanent::EXHAUSTED_ABILITIES)],
        power_up_activations => [Excluded("v11 policy inputs are frozen")],
        phased_out => [Excluded("v11 policy inputs are frozen")],
        designations => [Excluded("v11 policy inputs are frozen")],
        class_level => [Excluded("v11 policy inputs are frozen")],
        chosen_modes => [Excluded("v11 policy inputs are frozen")],
        loyalty_activated_this_turn => [column(Permanent, permanent::LOYALTY_ACTIVATED_THIS_TURN)],
        once_each_turn_used => [column(Permanent, permanent::ONCE_EACH_TURN_USED)],
        granted_firebending => [column(Permanent, permanent::GRANTED_FIREBENDING)],
        temp_subtypes => [
            column(Permanent, permanent::ADDED_AVATAR),
            Fact(FactKind::AddedSubtype),
            Columns(Facts, fact::ID_HIGH, 2),
        ],
        counters => [
            Fact(FactKind::Counter),
            Columns(Facts, fact::ID_HIGH, 2),
            column(Facts, fact::VALUE),
        ],
        counters_put_this_turn => [Fact(FactKind::CounterPutThisTurn)],
        attached_to => [
            Join(Permanent, permanent::ATTACHED_TO),
            column(Permanent, permanent::ATTACHED_TO_ME),
            column(Permanent, permanent::ATTACHED_TO_OPPONENT),
        ],
        name => [Fact(FactKind::SetName)],
        creature_types => [Fact(FactKind::SetCreatureType)],
        is_granted_land => [column(Permanent, permanent::GRANTED_LAND)],
        attacked_permanent => [Join(Permanent, permanent::ATTACKED_PERMANENT)],
        blocking => [Join(Permanent, permanent::BLOCKING)],
        hexproof_from => [FactOccurrence(FactKind::EffectProgram)],
        protection_from => [FactOccurrence(FactKind::EffectProgram)],
        landwalk => [FactOccurrence(FactKind::EffectProgram)],
        abilities_lost => [column(Permanent, permanent::ABILITIES_LOST)],
        remaining_activated_abilities => [Encoded::Excluded("v11 policy inputs are frozen")],
        remaining_activations => [Encoded::Excluded("typed source of remaining_activated_abilities for the built-in heuristic")],
        face_down => [column(Permanent, permanent::FACE_DOWN)],
        attacked_this_turn => [column(Permanent, permanent::ATTACKED_THIS_TURN)],
        kicked => [column(Permanent, permanent::KICKED)],
        cast_with => [Excluded("v11 policy inputs are frozen")],
        entered_this_turn => [column(Permanent, permanent::ENTERED_THIS_TURN)],
        dealt_damage_this_turn => [column(Permanent, permanent::DEALT_DAMAGE_THIS_TURN)],
        combat_damage_to_players => [column(Permanent, permanent::COMBAT_DAMAGE_TO_ME), column(Permanent, permanent::COMBAT_DAMAGE_TO_OPPONENT)],
        damaged_permanents => [Rows("Damage source and recipient relation")],
        crewed_vehicles => [Rows("Crewer and crewed Vehicle relation")],
        chosen_permanents => [Rows("Chooser and chosen permanent relation")],
        ability_resolutions => [Fact(FactKind::AbilityResolution)],
        activation_resolutions => [Encoded::Excluded("v11 policy inputs are frozen")],
        used_abilities => [Fact(FactKind::UsedAbility)],
        effects => [Rows("shared-effect rows, ContinuousEffectData below")],
        timestamp => [column(Permanent, permanent::TIMESTAMP)],
        copy => [Fact(FactKind::Copy)],
        object_id => [Identity],
        owner_id => [Side],
        is_token => [column(Permanent, permanent::IS_TOKEN)],
        characteristics => [Rows("CharacteristicsData below")],
    }));
    fields.extend(encoding!(CopyData {
        registry_key => [Join(Facts, fact::SOURCE_DEFINITION)],
        name => [Definition],
        exceptions => [Fact(FactKind::CopyException)],
    }));
    fields.extend(encoding!(ContinuousEffectData {
        program => [Fact(FactKind::EffectProgram)],
        description => [Definition],
        modification => [
            Rows("effects columns 0-1; a copy exception's fact id"),
            Columns(Facts, fact::ID_HIGH, 2),
        ],
        power => [column(Facts, fact::VALUE)],
        toughness => [column(Facts, fact::VALUE + 1)],
        amount => [column(Facts, fact::VALUE)],
        keywords => [Columns(Facts, fact::DETAIL_HIGH, 2)],
        subtypes => [Columns(Facts, fact::DETAIL_HIGH, 2)],
        color => [Columns(Facts, fact::DETAIL_HIGH, 2)],
        duration => [column(Facts, fact::DURATION)],
        source_registry_key => [Join(Facts, fact::SOURCE_DEFINITION)],
        source_name => [Definition],
        timestamp => [column(Facts, fact::TIMESTAMP)],
    }));
    fields.extend(encoding!(StackObjectData {
        combat_damage_to_players => [column(Stack, stack::COMBAT_DAMAGE_TO_ME), column(Stack, stack::COMBAT_DAMAGE_TO_OPPONENT)],
        mana_spent => [column(Stack, stack::MANA_SPENT)],
        source_power => [column(Stack, stack::SOURCE_POWER)],
        paid_amount => [column(Stack, stack::PAID_AMOUNT)],
        ability_resolutions => [column(Stack, stack::ABILITY_RESOLUTIONS)],
        description => [Definition],
        stack_object_id => [Identity, Rows("relations")],
        kind => [Columns(Stack, stack::SPELL, 3), column(Relation, relation::FRAME_KIND)],
        controller_id => [column(Stack, stack::IS_MINE), column(Relation, relation::CONTROLLER)],
        source_card_registry_key => [
            Join(Stack, stack::DEFINITION),
            Join(Relation, relation::SOURCE_DEFINITION),
        ],
        source_permanent_id => [Join(Stack, stack::SOURCE), Join(Relation, relation::SOURCE)],
        chosen_mode => [column(Stack, stack::MODE), column(Relation, relation::MODE)],
        ability_index => [column(Stack, stack::ABILITY), column(Relation, relation::ABILITY)],
        targets => [Rows("relations")],
        x => [Columns(Stack, stack::HAS_X, 2), column(Relation, relation::X)],
        granted_keywords => [
            Columns(Stack, stack::FLYING, KEYWORD_COUNT),
            Columns(Relation, relation::FLYING, KEYWORD_COUNT),
        ],
        kicked => [column(Stack, stack::KICKED), column(Relation, relation::KICKED)],
        cast_with => [Excluded("v11 policy inputs are frozen")],
        sneak_defender => [Join(Stack, stack::SNEAK_DEFENDER)],
        from_prepared => [column(Stack, stack::FROM_PREPARED)],
        flashback => [column(Stack, stack::FLASHBACK)],
        chosen_creature_type => [FactOccurrence(FactKind::ChosenSubtype)],
        colors => [FactOccurrence(FactKind::EffectiveColor)],
        spell => [Identity, Rows("SpellData below")],
    }));
    fields.extend(encoding!(SpellData {
        object_id => [Identity],
        owner_id => [Side],
        registry_key => [Join(Stack, stack::DEFINITION)],
        is_copy => [column(Stack, stack::IS_COPY)],
        cast_from_graveyard => [column(Stack, stack::CAST_FROM_GRAVEYARD)],
        has_announced_x => [column(Stack, stack::HAS_X)],
        effective_mana_value => [column(Stack, stack::EFFECTIVE_MANA_VALUE)],
        characteristics => [Rows("CharacteristicsData below")],
    }));
    fields.extend(encoding!(StackTargetData {
        kind => [column(Relation, relation::REFERENCE_PLAYER), Join(Relation, relation::REFERENCE)],
        player_id => [column(Relation, relation::REFERENCE_PLAYER)],
        permanent_id => [Join(Relation, relation::REFERENCE)],
        stack_object_id => [Join(Relation, relation::REFERENCE)],
        card_id => [Join(Relation, relation::REFERENCE)],
    }));
    fields.extend(encoding!(ContinuationFrame {
        effect_execution => [FactOccurrence(FactKind::ContinuationProgram)],
        effect_execution_references => [Rows("v8 effect execution reference slots, relation kind 10")],
        effect_execution_description => [Definition],
        effect_execution_summary => [Definition],
        program => [Fact(FactKind::ContinuationProgram)],
        program_description => [Definition],
        remembered => [Rows("v5 captured object reference relations, kind 8")],
        inherited_from => [Rows("v5 inherited-ability definition relation, kind 7")],
        attackers => [Fact(FactKind::CombatRestriction)],
        trigger_damage => [Rows("ContinuationProgram effect execution, trigger damage")],
        source_transforms => [Rows("Transforms fact rows, id = frame index + 1")],
        kind => [column(Relation, relation::FRAME_KIND)],
        decision => [column(Relation, relation::DECISION)],
        parent => [column(Relation, relation::PARENT)],
        controller => [column(Relation, relation::CONTROLLER)],
        source => [Join(Relation, relation::SOURCE_DEFINITION), Join(Relation, relation::SOURCE)],
        mode => [column(Relation, relation::MODE)],
        ability => [column(Relation, relation::ABILITY)],
        kicked => [column(Relation, relation::KICKED)],
        spell_profile => [column(Relation, relation::SPELL_PROFILE)],
        active_clause => [column(Relation, relation::ACTIVE_CLAUSE)],
        targets => [column(Relation, relation::KIND), column(Relation, relation::ORDINAL)],
        context => [column(Relation, relation::KIND)],
        sacrifice => [column(Relation, relation::KIND)],
        cost => [column(Relation, relation::HAS_COST), Columns(Relation, relation::MANA_WHITE, 7)],
        hybrid => [Columns(Relation, relation::HYBRID_FIRST, 2)],
        phyrexian => [Rows("kind 5 payment pip with its color and a zero second option")],
        phyrexian_any => [Rows("kind 5 payment pip with both options encoded as zero")],
        mana_remaining => [column(Relation, relation::MANA_REMAINING)],
        lesson => [column(Relation, relation::RESTRICTED)],
        waterbend => [column(Relation, relation::WATERBEND)],
        can_decline => [column(Relation, relation::CAN_DECLINE)],
        mana_outputs => [column(Relation, relation::MODE), Columns(Relation, relation::MANA_WHITE, 6), column(Relation, relation::RESTRICTED)],
        triggering_amount => [Fact(FactKind::TriggeringAmount)],
        resolutions_this_turn => [column(Relation, relation::RESOLUTIONS_THIS_TURN)],
        x => [column(Relation, relation::X)],
        division_remaining => [column(Relation, relation::DIVISION)],
        granted_keywords => [Columns(Relation, relation::FLYING, KEYWORD_COUNT)],
        this_turn => [column(Relation, relation::THIS_TURN)],
        until_next_turn => [column(Relation, relation::UNTIL_NEXT_TURN)],
        delayed_frequency => [Rows("v5/v6 delayed frequency relation kind 9, code in column 28")],
    }));
    fields.extend(encoding!(ClauseTarget {
        reference => [Rows("VisibleReference below")],
        clause => [column(Relation, relation::CLAUSE)],
        legal_at_resolution_start => [column(Relation, relation::LEGAL_AT_RESOLUTION_START)],
        division => [column(Relation, relation::DIVISION)],
    }));
    fields.extend(encoding!(VisibleReference {
        object => [Join(Relation, relation::REFERENCE)],
        definition => [Join(Relation, relation::REFERENCE_DEFINITION)],
        player => [column(Relation, relation::REFERENCE_PLAYER)],
    }));
    fields.extend(encoding!(ManaOutput {
        mode => [column(Relation, relation::MODE)],
        mana => [Columns(Relation, relation::MANA_WHITE, 6)],
        lesson => [Columns(Relation, relation::MANA_WHITE, 6), column(Relation, relation::RESTRICTED)],
    }));
    fields.extend(encoding!(ActionSpaceData {
        action_space_type => [Excluded("implied by the offered action types")],
        actions => [Rows("actions")],
        focus => [Rows("action_focus")],
    }));
    fields.extend(encoding!(ActionOption {
        description => [Excluded("text for the selectors encoded beside it")],
        action_type => [Columns(Action, action::PLAY_LAND, 17)],
        focus => [Rows("action_focus")],
        declared => [column(Action, action::DECLARED)],
        mode_index => [column(Action, action::MODE), column(Action, action::X)],
        name_definition => [Rows("name_candidates columns 0-1")],
        name_index => [Rows("name_candidates columns 0-1")],
        name_group => [Rows("name_candidates columns 2-3")],
        name_group_artifact_only => [Rows("name_candidates column 4")],
        ability_index => [column(Action, action::ABILITY)],
        continuation_index => [column(Action, action::CONTINUATION)],
        pays_directly => [column(Action, action::PAYS_DIRECTLY)],
        is_mana_ability => [Excluded("implied by action_type/pays_directly and the permanent's activated ability definition")],
        spell_profile => [column(Action, action::SPELL_PROFILE)],
        route_mana_value => [column(Action, action::HAS_ROUTE_COST), column(Action, action::ROUTE_MANA_VALUE)],
        quota_type => [column(Action, action::QUOTA_TYPE)],
        play_route => [column(Action, action::PLAY_ROUTE)],
        announces_x => [column(Action, action::HAS_X)],
        division_amount => [column(Action, action::DIVISION)],
    }));
    fields.extend(encoding!(EventData {
        event_type => [Rows("events")],
        source_kind => [Rows("events")],
        source_id => [Rows("events")],
        target_kind => [Rows("events")],
        target_id => [Rows("events")],
        amount => [Rows("events")],
        controller_id => [Rows("events")],
        from_zone => [Excluded(HISTORY)],
        to_zone => [Excluded(HISTORY)],
        source_incarnation => [Excluded(HISTORY)],
        target_incarnation => [Excluded(HISTORY)],
    }));
    fields
}

/// Structural fact columns: the object join and the row kind.
const FACT_STRUCTURE: [usize; 2] = [fact::OBJECT, fact::KIND];

/// Structural relation columns: row kind, frame index and reference ordinal.
const RELATION_STRUCTURE: [usize; 3] = [relation::KIND, relation::FRAME, relation::ORDINAL];

#[test]
fn every_observed_field_names_its_encoding_and_every_column_is_claimed() {
    let mut claimed: BTreeSet<(Buffer, usize)> = BTreeSet::new();
    let mut fact_kinds: BTreeSet<u8> = BTreeSet::new();
    for (field, encodings) in guard() {
        for encoded in encodings {
            let (buffer, start, len) = match encoded {
                Encoded::Fact(kind) => {
                    assert_eq!(fact_field(kind), field, "{kind:?} states another field");
                    fact_kinds.insert(kind as u8);
                    continue;
                }
                Encoded::FactOccurrence(kind) => {
                    assert_ne!(fact_field(kind), field, "{kind:?} is this field's own");
                    continue;
                }
                Encoded::Columns(buffer, start, len) => (buffer, start, len),
                Encoded::Join(buffer, index) => (buffer, index, 1),
                Encoded::Rows(reason) | Encoded::Excluded(reason) => {
                    assert!(!reason.is_empty(), "{field}: name its rows or reason");
                    continue;
                }
                Encoded::Definition | Encoded::Side | Encoded::Identity => continue,
            };
            assert!(len > 0, "{field}: empty column run");
            for index in start..start + len {
                assert!(
                    index < buffer.width() && Some(index) != buffer.validity(),
                    "{field}: {buffer:?} column {index} is not a feature column"
                );
                claimed.insert((buffer, index));
            }
        }
    }
    for keyword in Keyword::ALL {
        let Some((object, permanent)) = keyword_columns(keyword) else {
            continue;
        };
        for (buffer, index) in [(Buffer::Card, object), (Buffer::Permanent, permanent)] {
            assert!(
                index < buffer.width() && Some(index) != buffer.validity(),
                "{keyword:?}: {buffer:?} {index}"
            );
            claimed.insert((buffer, index));
        }
    }
    for offset in 0..KEYWORD_COUNT {
        claimed.insert((Buffer::Relation, relation::FLYING + offset));
    }
    assert_eq!(
        fact_kinds,
        FactKind::ALL.iter().map(|kind| *kind as u8).collect(),
        "every fact kind is claimed by the field it states"
    );
    for index in FACT_STRUCTURE {
        claimed.insert((Buffer::Facts, index));
    }
    for index in RELATION_STRUCTURE {
        claimed.insert((Buffer::Relation, index));
    }
    for buffer in [
        Buffer::Player,
        Buffer::Card,
        Buffer::Permanent,
        Buffer::Relation,
        Buffer::Action,
        Buffer::Facts,
        Buffer::PlayerTurnState,
        Buffer::CardTurnState,
        Buffer::Stack,
    ] {
        for index in (0..buffer.width()).filter(|i| Some(*i) != buffer.validity()) {
            assert!(
                claimed.contains(&(buffer, index)),
                "{buffer:?} column {index} encodes no listed field"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Where a card row's values come from on the battlefield.

/// Where a `CardData` field reads while its card is on the battlefield (Jack
/// Heart, 2026-11-02). A layered field reads `Game::characteristics` there
/// and the printed card plus its CDAs elsewhere; a printed field never states a
/// characteristic continuous effects change. The pattern is exhaustive, so a
/// new field does not compile until it is classified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardSource {
    Layered,
    Printed(&'static str),
}

macro_rules! sources {
    ($ty:ident { $($field:ident => $source:expr),* $(,)? }) => {{
        #[allow(dead_code)]
        fn exhaustive(value: &$ty) {
            let $ty { $($field: _),* } = value;
        }
        vec![$((stringify!($field), $source)),*]
    }};
}

fn card_sources() -> Vec<(&'static str, CardSource)> {
    use CardSource::*;
    sources!(CharacteristicsData {
        name => Layered,
        text_box => Printed("the printed text names the definition; lost abilities are \
            PermanentData.abilities_lost"),
        power => Layered,
        printed_loyalty => Printed("starting loyalty on the copiable face"),
        toughness => Layered,
        is_legendary => Layered,
        is_ally => Layered,
        is_lesson => Layered,
        ward_cost => Layered,
        ward_life => Layered,
        ward_program => Layered,
        kicker_cost => Printed("a cost paid when casting"),
        card_types => Layered,
        keywords => Layered,
        mana_cost => Printed("a cost paid when casting; a copy carries the copied cost"),

    })
}

/// The card row of `permanent` as the viewer's JSON observation states it.
fn card_json(s: &Scenario, viewer: usize, permanent: PermanentId) -> serde_json::Value {
    let id = s.game().state[card_of(s, permanent)].id.0 as i64;
    let observation: serde_json::Value =
        serde_json::from_str(&Observation::for_player(s.game(), PlayerId(viewer)).to_json())
            .unwrap();
    let permanent_cards = ["agent_permanents", "opponent_permanents"]
        .into_iter()
        .flat_map(|rows| observation[rows].as_array().unwrap().clone())
        .map(|permanent| permanent["card"].clone());
    ["agent_cards", "opponent_cards"]
        .into_iter()
        .flat_map(|rows| observation[rows].as_array().unwrap().clone())
        .chain(permanent_cards)
        .find(|object| object["id"].as_i64() == Some(id))
        .expect("card row")
}

/// Every layered card field moves under some continuous effect while its
/// card is on the battlefield, and no printed field moves: records change
/// Gran-Gran's supertype, P/T, keywords, subtypes and types, Dragonfly
/// Swarm loses its ward, Sire of Seven Deaths its ward paid in life, and
/// Honest Work renames the Drake.
#[test]
fn layered_card_fields_read_characteristics_on_the_battlefield() {
    let mut s = five_color_setup(&[
        "Gran-Gran",
        "Dragonfly Swarm",
        "Honest Work",
        "Wind Drake",
        "Sire of Seven Deaths",
    ]);
    let gran = s.force_permanent_on_battlefield(0, "Gran-Gran");
    let swarm = s.force_permanent_on_battlefield(0, "Dragonfly Swarm");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let sire = s.force_permanent_on_battlefield(1, "Sire of Seven Deaths");
    let witnesses = [gran, swarm, drake, sire];
    let before = witnesses.map(|id| card_json(&s, 0, id));
    let gran_card = s.game().state.permanents[gran].as_ref().unwrap().object;
    s.game_mut().state[gran_card]
        .statics
        .push(StaticAbility::TypeGrant(StaticTypeGrant {
            scope: StaticScope::This,
            types: vec![CardType::Artifact],
            subtypes: Vec::new(),
            condition: None,
        }));
    for modification in [
        Modification::Nonlegendary,
        Modification::ModifyPt {
            power: 1,
            toughness: 1,
        },
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
        Modification::AddSubtypes(vec!["Lesson".into()]),
        Modification::BecomeCreature,
    ] {
        until_end_of_turn(&mut s, gran, modification);
    }
    until_end_of_turn(&mut s, swarm, Modification::LoseAllAbilities);
    until_end_of_turn(&mut s, sire, Modification::LoseAllAbilities);
    until_end_of_turn(
        &mut s,
        swarm,
        Modification::AddSubtypes(vec!["Ally".into()]),
    );
    cast(&mut s, "Honest Work");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    let after = witnesses.map(|id| card_json(&s, 0, id));

    let mut moved = BTreeSet::new();
    for (before, after) in before.iter().zip(&after) {
        for (field, value) in before.as_object().unwrap() {
            if after[field] != *value {
                moved.insert(field.as_str());
            }
        }
    }
    for (field, source) in card_sources() {
        match source {
            CardSource::Layered => assert!(
                moved.contains(field),
                "{field} is layered, so one of these effects must move it"
            ),
            CardSource::Printed(_) => {
                assert!(!moved.contains(field), "{field} is printed by definition")
            }
        }
    }
    let swarm_row = &after[1];
    assert_eq!(
        swarm_row["ward_cost"], 0,
        "ward is an ability the record removed"
    );
    assert_eq!(swarm_row["is_ally"], true);
    assert_eq!(before[3]["ward_life"], 7);
    assert!(after[3].get("ward_life").is_none());
    let drake_row = &after[2];
    assert_eq!(drake_row["name"], "Humble Merchant");
    assert_eq!(
        (drake_row["power"].clone(), drake_row["toughness"].clone()),
        (1.into(), 1.into())
    );
}

/// Off the battlefield the row is the printed card: the same records leave a
/// card's row unchanged once it is in the graveyard.
#[test]
fn card_rows_off_the_battlefield_read_the_printed_card() {
    let mut s = five_color_setup(&["Gran-Gran"]);
    let gran = s.force_permanent_on_battlefield(0, "Gran-Gran");
    let object = card_of(&s, gran);
    assert!(s.game().state[object].is_legendary());
    until_end_of_turn(&mut s, gran, Modification::Nonlegendary);
    assert_eq!(card_json(&s, 0, gran)["is_legendary"], false);
    let object = move_card(&mut s, object, ZoneType::Graveyard);
    let id = s.game().state[object].id.0 as i32;
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let row = observation
        .agent_cards
        .iter()
        .find(|row| row.id == id)
        .unwrap();
    assert_eq!(row.zone, ZoneType::Graveyard);
    assert!(
        row.is_legendary,
        "printed again once it has left the battlefield"
    );
}

/// A `Nonlegendary` record outside a copy (CR 205.4): the legend rule
/// spares the permanent and its legendary flag clears, both from
/// `Characteristics::is_legendary`.
#[test]
fn a_nonlegendary_record_clears_the_legend_rule_and_legendary_flag_together() {
    let mut s = ur_lessons_setup();
    let first = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    let (observation, encoded) = observe(s.game(), 0);
    assert_eq!(
        battlefield_row(s.game(), &observation, &encoded, first)[permanent::IS_LEGENDARY],
        1.0
    );
    until_end_of_turn(&mut s, first, Modification::Nonlegendary);
    assert!(!s.game().characteristics(first).is_legendary);
    let (observation, encoded) = observe(s.game(), 0);
    assert_eq!(
        battlefield_row(s.game(), &observation, &encoded, first)[permanent::IS_LEGENDARY],
        0.0
    );
    let second = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    s.pass_priority();
    assert_ne!(s.action_space().kind, ActionSpaceKind::LegendRule);
    for id in [first, second] {
        assert_eq!(zone_of(&s, card_of(&s, id)), Some(ZoneType::Battlefield));
    }
}

// ---------------------------------------------------------------------------
// Directed states
// ---------------------------------------------------------------------------

fn encoded(s: &Scenario, viewer: usize) -> InputRows {
    let observation = Observation::for_player(s.game(), PlayerId(viewer));
    InputRows::read(&observation, &ObservationEncoderConfig::default()).expect("encodes")
}

/// `viewer`'s encoding and its shared-effect header row for the modification
/// `name`.
fn effect_row(s: &Scenario, viewer: usize, name: &str) -> (InputRows, Vec<f32>) {
    let encoded = encoded(s, viewer);
    let id = id_columns(name_value(name));
    let row = encoded
        .rows("effects")
        .into_iter()
        .find(|row| row[17] == 1.0 && row[..2] == id)
        .unwrap_or_else(|| panic!("no shared effect {name}"))
        .to_vec();
    (encoded, row)
}

/// The object, relation, action and event cells by table and seat; fact and
/// shared-effect rows are compared separately.
fn flat(encoded: &InputRows) -> Vec<Vec<f32>> {
    [
        "relations",
        "semantic_cards",
        "known_hand",
        "known_library",
        "agent_player",
        "opponent_player",
        "agent_cards",
        "opponent_cards",
        "agent_permanents",
        "opponent_permanents",
        "actions",
        "events",
        "action_focus",
    ]
    .into_iter()
    .flat_map(|table| (0..2).map(move |seat| encoded.seat(table, seat).concat()))
    .collect()
}

/// Cells that differ between two [`flat`] encodings, reading a row one
/// encoding lacks as zeros.
fn differing_cells(before: &[Vec<f32>], after: &[Vec<f32>]) -> usize {
    before
        .iter()
        .zip(after)
        .map(|(before, after)| {
            (0..before.len().max(after.len()))
                .filter(|&i| before.get(i).unwrap_or(&0.0) != after.get(i).unwrap_or(&0.0))
                .count()
        })
        .sum()
}

/// `(side, row)` of a permanent in `viewer`'s observation; side 0 is the agent.
fn permanent_row_of(s: &Scenario, viewer: usize, id: PermanentId) -> (usize, usize) {
    let observed = s.game().state.permanents[id].as_ref().unwrap().id.0 as i32;
    let observation = Observation::for_player(s.game(), PlayerId(viewer));
    let found = [
        &observation.agent_permanents,
        &observation.opponent_permanents,
    ]
    .into_iter()
    .enumerate()
    .find_map(|(side, rows)| {
        rows.iter()
            .position(|p| p.id == observed)
            .map(|row| (side, row))
    })
    .expect("permanent observed");
    found
}

fn permanent_value(s: &Scenario, viewer: usize, id: PermanentId, column: usize) -> f32 {
    let (side, row) = permanent_row_of(s, viewer, id);
    let encoded = encoded(s, viewer);
    let table = if side == 0 {
        "agent_permanents"
    } else {
        "opponent_permanents"
    };
    encoded.row(table, row)[column]
}

/// Object index of a permanent row, as action focus and joins use it.
fn object_index(s: &Scenario, viewer: usize, id: PermanentId) -> usize {
    let defaults = ObservationEncoderConfig::default();
    let (side, row) = permanent_row_of(s, viewer, id);
    2 + 2 * defaults.layout.limits.cards_per_player
        + side * defaults.layout.limits.permanents_per_player
        + row
}

/// Two states that differ exactly at `column` of `id`.
fn assert_column_alone_sees(
    baseline: &Scenario,
    changed: &Scenario,
    viewer: usize,
    id: PermanentId,
    column: usize,
) {
    assert_column_sees(baseline, changed, viewer, id, column, 1);
}

/// As [`assert_column_alone_sees`], when the change also shows in other columns.
fn assert_column_sees(
    baseline: &Scenario,
    changed: &Scenario,
    viewer: usize,
    id: PermanentId,
    column: usize,
    differences: usize,
) {
    let (before, after) = (
        permanent_value(baseline, viewer, id, column),
        permanent_value(changed, viewer, id, column),
    );
    assert_ne!(before, after, "column {column} misses the change");
    let differing = differing_cells(
        &flat(&encoded(baseline, viewer)),
        &flat(&encoded(changed, viewer)),
    );
    assert_eq!(differing, differences, "columns that differ");
}

/// Record a continuous effect on `affected`, as a resolving spell would.
fn apply(s: &mut Scenario, affected: Affected, modification: Modification) {
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        modification,
        EffectDuration::EndOfTurn,
    );
}

fn on_permanent(s: &Scenario, id: PermanentId) -> Affected {
    s.game().affected_permanent(id).expect("on the battlefield")
}

/// `viewer`'s fact rows about the object at `object_index`.
fn facts_about(s: &Scenario, viewer: usize, object_index: usize) -> Vec<Vec<f32>> {
    encoded(s, viewer)
        .seat("facts", 0)
        .iter()
        .filter(|row| row[fact::VALID] == 1.0 && row[fact::OBJECT] == (object_index + 1) as f32)
        .cloned()
        .collect()
}

/// A vocabulary id in fact-row form (16-bit halves).
fn id_columns(id: i32) -> [f32; 2] {
    let id = id as u32;
    [(id >> 16) as f32, (id & 0xffff) as f32]
}

/// The fact row of `kind` naming `id` among `rows`.
fn fact_row(rows: &[Vec<f32>], kind: FactKind, id: i32) -> Vec<f32> {
    rows.iter()
        .find(|row| {
            row[fact::KIND] == kind as u8 as f32
                && row[fact::ID_HIGH..fact::ID_HIGH + 2] == id_columns(id)
        })
        .unwrap_or_else(|| panic!("no {kind:?} fact {id}: {rows:?}"))
        .clone()
}

#[test]
fn qualified_abilities_and_player_hexproof_reach_policy_rows() {
    let mut s = five_color_setup(&[
        "Knight of Grace",
        "Progenitus",
        "Crystal Barricade",
        "Katilda, Dawnhart Martyr",
    ]);
    let knight = s.force_permanent_on_battlefield(0, "Knight of Grace");
    let hydra = s.force_permanent_on_battlefield(1, "Progenitus");
    let katilda = s.force_permanent_on_battlefield(0, "Katilda, Dawnhart Martyr");
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    for viewer in 0..2 {
        let observation = encoded(&s, viewer);
        assert_eq!(
            observation.row("agent_player", 0)[player::HEXPROOF],
            viewer as f32
        );
        assert_eq!(
            observation.row("opponent_player", 0)[player::HEXPROOF],
            (1 - viewer) as f32
        );
        // A subtype quality is a catalog string token; the others are variants.
        for (permanent, ability, quality, kind) in [
            (
                knight,
                "StaticAbility::HexproofFrom",
                "Color::Black",
                TokenKind::Variant,
            ),
            (
                hydra,
                "StaticAbility::Protection",
                "SourceQuality::Everything",
                TokenKind::Variant,
            ),
            (
                katilda,
                "StaticAbility::Protection",
                "Vampire",
                TokenKind::Text,
            ),
        ] {
            let rows = facts_about(&s, viewer, object_index(&s, viewer, permanent));
            let row = fact_row(&rows, FactKind::EffectProgram, name_value(ability));
            assert_eq!(
                row[fact::DETAIL_HIGH..fact::DETAIL_HIGH + 2],
                id_columns(name_value(quality))
            );
            assert_eq!(row[fact::VALUE], kind as u16 as f32);
        }
    }
}

/// Two states only the fact rows tell apart: every object, relation, action
/// and event buffer is equal.
fn assert_facts_alone_see(baseline: &Scenario, changed: &Scenario, viewer: usize) {
    assert_eq!(
        flat(&encoded(baseline, viewer)),
        flat(&encoded(changed, viewer)),
        "a column tells the states apart"
    );
    assert_ne!(
        encoded(baseline, viewer).seat("facts", 0),
        encoded(changed, viewer).seat("facts", 0),
        "the fact rows miss the change"
    );
}

/// Gray Ogres for both players, tapped, in player 0's main phase.
fn ogre_state() -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    (s, ogre)
}

#[test]
fn poison_counters_join_the_affected_player_for_both_viewers() {
    let (mut s, _) = ogre_state();
    s.game_mut().state.players[1]
        .counters
        .change(CounterKind::Poison, 8);
    let token = name_value("CounterKind::poison");
    for viewer in [0, 1] {
        let owner = 1 - viewer;
        let row = fact_row(&facts_about(&s, viewer, owner), FactKind::Counter, token);
        assert_eq!(row[fact::VALUE], 0.8);
        assert!(facts_about(&s, viewer, 1 - owner)
            .iter()
            .all(|row| row[fact::ID_HIGH..fact::ID_HIGH + 2] != id_columns(token)));
    }
}

#[test]
fn each_counter_kind_reaches_a_fact_row() {
    for kind in CounterKind::ALL {
        let (mut baseline, ogre) = ogre_state();
        let (mut changed, _) = ogre_state();
        if let Some(keyword) = kind.keyword() {
            // CR 122.1b: the counter grants its keyword, which the keyword
            // columns see; grant it in both states so only the counter differs.
            let grant = Modification::AddKeywords(Keywords::of(&[keyword]));
            for s in [&mut baseline, &mut changed] {
                let affected = on_permanent(s, ogre);
                apply(s, affected, grant.clone());
            }
        }
        changed.game_mut().state.permanents[ogre]
            .as_mut()
            .unwrap()
            .change_counters(kind, 1);
        let index = object_index(&changed, 0, ogre);
        let id = name_value(&format!("CounterKind::{}", kind.name()));
        let row = fact_row(&facts_about(&changed, 0, index), FactKind::Counter, id);
        assert_eq!(row[fact::VALUE], 0.1, "{kind:?}");
        if matches!(
            kind,
            CounterKind::PlusOnePlusOne | CounterKind::MinusOneMinusOne
        ) {
            continue; // Columns see these counters and the power and toughness they change.
        }
        assert_facts_alone_see(&baseline, &changed, 0);
    }
}

#[test]
fn a_counter_put_this_turn_reaches_a_fact_row_the_prior_turn_does_not() {
    let (baseline, ogre) = ogre_state();
    let (mut changed, _) = ogre_state();
    let object = changed.game().permanent_object(ogre).unwrap();
    changed
        .game_mut()
        .state
        .turn
        .record_counter_put(object, PlayerId(1), CounterKind::Lore);
    let index = object_index(&changed, 0, ogre);
    let id = name_value(&format!("CounterKind::{}", CounterKind::Lore.name()));
    let row = fact_row(
        &facts_about(&changed, 0, index),
        FactKind::CounterPutThisTurn,
        id,
    );
    assert_eq!(row[fact::VALUE], 1.0);
    assert!(
        facts_about(&baseline, 0, object_index(&baseline, 0, ogre))
            .iter()
            .all(|row| row[fact::KIND] != FactKind::CounterPutThisTurn as u8 as f32),
        "a counter from a prior turn leaves no row"
    );
    assert_facts_alone_see(&baseline, &changed, 0);
}

#[test]
fn a_stunned_tapped_creature_differs_from_an_unstunned_one() {
    let (baseline, ogre) = ogre_state();
    let (mut stunned, _) = ogre_state();
    stunned.game_mut().state.permanents[ogre]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::Stun, 1);
    assert_facts_alone_see(&baseline, &stunned, 0);
}

fn equipped(on_first: bool) -> (Scenario, PermanentId, [PermanentId; 2]) {
    let mut s = five_color_unfunded_setup(&["Trusty Boomerang", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let boomerang = s.force_permanent_on_battlefield(0, "Trusty Boomerang");
    let host = s
        .game()
        .permanent_object(if on_first { first } else { second });
    s.game_mut().state.permanents[boomerang]
        .as_mut()
        .unwrap()
        .attached_to = host.map(managym::state::game_object::AttachmentTarget::Permanent);
    (s, boomerang, [first, second])
}

/// Curse of Hospitality enchanting `seat`.
fn cursed(seat: usize) -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Curse of Hospitality"]);
    let curse = s.force_permanent_on_battlefield(0, "Curse of Hospitality");
    s.game_mut().state.permanents[curse]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::of_player(
        PlayerId(seat),
    ));
    (s, curse)
}

#[test]
fn a_curse_on_the_viewer_differs_from_a_curse_on_the_opponent() {
    let (on_me, curse) = cursed(0);
    let (on_opponent, _) = cursed(1);
    for (s, me, opponent) in [(&on_me, 1.0, 0.0), (&on_opponent, 0.0, 1.0)] {
        assert_eq!(permanent_value(s, 0, curse, permanent::ATTACHED_TO_ME), me);
        assert_eq!(
            permanent_value(s, 0, curse, permanent::ATTACHED_TO_OPPONENT),
            opponent
        );
        // The opponent's view mirrors it.
        assert_eq!(
            permanent_value(s, 1, curse, permanent::ATTACHED_TO_ME),
            opponent
        );
    }
}

#[test]
fn equipment_on_one_creature_differs_from_equipment_on_another() {
    let (on_first, boomerang, [first, second]) = equipped(true);
    let (on_second, ..) = equipped(false);
    assert_eq!(
        permanent_value(&on_first, 0, boomerang, permanent::ATTACHED_TO),
        (object_index(&on_first, 0, first) + 1) as f32
    );
    assert_eq!(
        permanent_value(&on_second, 0, boomerang, permanent::ATTACHED_TO),
        (object_index(&on_second, 0, second) + 1) as f32
    );
    assert_column_alone_sees(&on_first, &on_second, 0, boomerang, permanent::ATTACHED_TO);
}

fn united_front_with_x(x: usize) -> Scenario {
    let mut s = five_color_setup(&["United Front", "Gray Ogre"]);
    s.set_player_mana_pool(0, &format!("{x}WW"));
    cast(&mut s, "United Front");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, x);
    s
}

#[test]
fn stack_x_one_and_three_differ() {
    let one = united_front_with_x(1);
    let three = united_front_with_x(3);
    let x = |s: &Scenario| encoded(s, 0).row("relations", 0)[relation::X];
    assert_eq!((x(&one), x(&three)), (1.0, 3.0), "the stack frame is row 0");
    // The opponent sees the announced X of a spell on the stack too.
    let opponent_x = |s: &Scenario| encoded(s, 1).row("relations", 0)[relation::X];
    assert_eq!((opponent_x(&one), opponent_x(&three)), (1.0, 3.0));
}

/// Announcing X offers numbers, not options: each offer names its value in
/// the action row's `has_x`/`x`, as the stack row does once it is cast.
#[test]
fn announced_x_offers_carry_their_value() {
    let mut s = five_color_setup(&["United Front", "Gray Ogre"]);
    s.set_player_mana_pool(0, "3WW");
    let priority = encoded(&s, 0);
    assert!(priority
        .rows("actions")
        .into_iter()
        .all(|row| row[action::HAS_X] == 0.0 && row[action::X] == 0.0));
    cast(&mut s, "United Front");
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let offers = &observation.action_space.actions;
    assert!(offers.len() > 1 && offers.iter().all(|offer| offer.announces_x));
    let rows = encoded(&s, 0);
    assert_eq!(rows.count("actions"), offers.len());
    for (offer, row) in offers.iter().zip(rows.rows("actions")) {
        let mode = offer.mode_index.expect("an X offer has its value") as f32;
        assert_eq!(offer.description, Some(format!("X = {mode}")));
        assert_eq!(
            (row[action::HAS_X], row[action::X], row[action::MODE]),
            (1.0, mode / 10.0, mode + 1.0)
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TophState {
    Absent,
    Present,
    Abilityless,
}

fn tile_beside(toph: TophState) -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Toph, the First Metalbender", "White Lotus Tile"]);
    let tile = s.force_permanent_on_battlefield(0, "White Lotus Tile");
    if toph != TophState::Absent {
        let permanent = s.force_permanent_on_battlefield(0, "Toph, the First Metalbender");
        if toph == TophState::Abilityless {
            let affected = on_permanent(&s, permanent);
            apply(&mut s, affected, Modification::LoseAllAbilities);
        }
    }
    (s, tile)
}

/// A granted land type sets both the permanent's land flag and its granted-land flag. Removing Toph's abilities in layer 6 cannot undo the type effect
/// that already applied in layer 4 (CR 613.6).
#[test]
fn a_toph_granted_land_sets_the_permanents_land_and_granted_flags() {
    let (plain, tile) = tile_beside(TophState::Absent);
    let (granted, _) = tile_beside(TophState::Present);
    let (abilityless, _) = tile_beside(TophState::Abilityless);
    let land = |s: &Scenario| permanent_value(s, 0, tile, permanent::IS_LAND);
    let granted_land = |s: &Scenario| permanent_value(s, 0, tile, permanent::GRANTED_LAND);
    assert_eq!(
        (land(&plain), land(&granted), land(&abilityless)),
        (0.0, 1.0, 1.0)
    );
    assert_eq!(
        (
            granted_land(&plain),
            granted_land(&granted),
            granted_land(&abilityless),
        ),
        (0.0, 1.0, 1.0)
    );
}

#[test]
fn granted_firebending_reaches_its_permanent_column_and_an_effect_row() {
    let (baseline, ogre) = ogre_state();
    let (mut changed, _) = ogre_state();
    let affected = on_permanent(&changed, ogre);
    apply(&mut changed, affected, Modification::Firebending(4));
    assert_eq!(
        permanent_value(&changed, 0, ogre, permanent::GRANTED_FIREBENDING),
        0.4
    );
    let (_, row) = effect_row(&changed, 0, "Modification::Firebending");
    assert!(row[2..5].contains(&0.4));
    assert_column_alone_sees(&baseline, &changed, 0, ogre, permanent::GRANTED_FIREBENDING);
}

#[test]
fn entry_choice_is_public_in_permanent_facts_and_printed_rules() {
    for (card, choice, kind, id, rule) in [
        (
            "Heraldic Banner",
            "Green",
            FactKind::ChosenColor,
            ["Color::Green"; 2],
            "EntryChoiceKind::Color",
        ),
        (
            "Adaptive Automaton",
            "Atog",
            FactKind::ChosenSubtype,
            ["Atog"; 2],
            "EntryChoiceKind::CreatureType",
        ),
        (
            "Sorcerous Spyglass",
            "Forest",
            FactKind::ChosenName,
            ["Forest"; 2],
            "Restriction::CantActivateNonmanaAbilities",
        ),
        (
            "Lost Order of Jarkeld",
            "opponent",
            FactKind::ChosenOpponent,
            ["ChosenOpponent::OtherPlayer", "ChosenOpponent::Viewer"],
            "EntryChoiceKind::Opponent",
        ),
        (
            "Gollum, Riddle Master",
            "even",
            FactKind::ChosenParity,
            ["Parity::Even"; 2],
            "EntryChoiceKind::Parity",
        ),
    ] {
        let mut s = five_color_setup(&[card]);
        cast(&mut s, card);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        for frame in &Observation::for_player(s.game(), PlayerId(0)).continuation {
            assert_execution_tokens_registered(frame);
        }
        crate::support::play::choose_entry_value(&mut s, choice);
        let permanent = s.battlefield_permanents_named(0, card)[0];
        for (viewer, id) in id.into_iter().enumerate() {
            let facts = facts_about(&s, viewer, object_index(&s, viewer, permanent));
            fact_row(&facts, kind, name_value(id));
        }
        let tokens = tokens_of(&card_definition(card));
        for name in ["ReplacementEffect::AsEntersChoose", rule] {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(name))),
                "{card}: {name}"
            );
        }
    }
}

#[test]
fn each_added_subtype_reaches_a_fact_row() {
    for subtype in ["Plains", "Construct", "Citizen"] {
        let (baseline, ogre) = ogre_state();
        let (mut changed, _) = ogre_state();
        let affected = on_permanent(&changed, ogre);
        apply(
            &mut changed,
            affected,
            Modification::AddSubtypes(vec![subtype.into()]),
        );
        let rows = facts_about(&changed, 0, object_index(&changed, 0, ogre));
        fact_row(&rows, FactKind::AddedSubtype, name_value(subtype));
        let (encoded, header) = effect_row(&changed, 0, "Modification::AddSubtypes");
        assert_eq!(header[14], 1.0, "one detail: the subtype");
        let detail = encoded.row("effect_details", header[13] as usize);
        assert_eq!(detail[0], 2.0);
        assert_eq!(detail[1..3], id_columns(name_value(subtype)));
        assert_facts_alone_see(&baseline, &changed, 0);
    }
}

#[test]
fn honest_work_marks_set_characteristics_and_joins_the_aura_to_its_host() {
    let mut s = five_color_setup(&["Honest Work", "Wind Drake"]);
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let set_facts = |s: &Scenario| {
        facts_about(s, 0, object_index(s, 0, drake))
            .into_iter()
            .filter(|row| {
                [FactKind::SetName, FactKind::SetCreatureType]
                    .map(|kind| kind as u8 as f32)
                    .contains(&row[fact::KIND])
            })
            .count()
    };
    assert_eq!(set_facts(&s), 0);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Honest Work");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(drake)));
    settle(&mut s);
    let work = s.battlefield_permanents_named(0, "Honest Work")[0];
    let rows = facts_about(&s, 0, object_index(&s, 0, drake));
    fact_row(&rows, FactKind::SetName, name_value("Humble Merchant"));
    fact_row(&rows, FactKind::SetCreatureType, name_value("Citizen"));
    assert_eq!(set_facts(&s), 2, "the name and its creature type");
    assert_eq!(
        permanent_value(&s, 0, work, permanent::ATTACHED_TO),
        (object_index(&s, 0, drake) + 1) as f32
    );
}

/// A layer 1 name and a layer 4 creature type reach their own fact rows:
/// Witness Protection sets both, Eaten by Piranhas only the creature type.
#[test]
fn set_name_and_set_creature_types_reach_independent_fact_rows() {
    for (aura, name, subtype) in [
        (
            "Witness Protection",
            Some("Legitimate Businessperson"),
            "Citizen",
        ),
        ("Eaten by Piranhas", None, "Skeleton"),
    ] {
        let mut s = five_color_setup(&[aura, "Juggernaut"]);
        let juggernaut = s.force_permanent_on_battlefield(1, "Juggernaut");
        cast(&mut s, aura);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(juggernaut)));
        settle(&mut s);
        let rows = facts_about(&s, 0, object_index(&s, 0, juggernaut));
        let of_kind = |kind: FactKind| {
            rows.iter()
                .filter(|row| row[fact::KIND] == kind as u8 as f32)
                .count()
        };
        fact_row(&rows, FactKind::SetCreatureType, name_value(subtype));
        assert_eq!(of_kind(FactKind::SetCreatureType), 1, "{aura}");
        match name {
            Some(name) => {
                fact_row(&rows, FactKind::SetName, name_value(name));
            }
            None => assert_eq!(of_kind(FactKind::SetName), 0, "{aura} keeps its name"),
        }
    }
}

/// Card and permanent keyword columns are checked by
/// `printed_and_granted_keywords_set_their_permanent_columns_and_tokens`;
/// this checks the v5 relation block for keywords granted to a stack object.
#[test]
fn every_keyword_reaches_its_relation_column() {
    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let observation = Observation::for_player(s.game(), PlayerId(0));
    for position in 0..KEYWORD_COUNT {
        let mut flags = [false; KEYWORD_COUNT];
        flags[position] = true;
        let mut changed = observation.clone();
        let mut frame = ContinuationFrame {
            kind: 1,
            granted_keywords: flags,
            ..ContinuationFrame::default()
        };
        frame.controller = 0;
        changed.continuation = vec![frame];
        let encoded = InputRows::read(&changed, &ObservationEncoderConfig::default()).unwrap();
        let relation = &encoded.row("relations", 0)[relation::FLYING..][..KEYWORD_COUNT];
        assert_eq!(relation.iter().position(|v| *v == 1.0), Some(position));
        assert_eq!(relation.iter().sum::<f32>(), 1.0, "{position}");
    }
}

#[test]
fn lo_and_li_grant_lifelink_to_a_lesson_on_the_stack() {
    let lifelink = relation::FLYING + 9;
    let lesson = |with_lo_and_li: bool| {
        let mut s = five_color_unfunded_setup(&[
            "Lo and Li, Twin Tutors",
            "Firebending Lesson",
            "Gray Ogre",
        ]);
        if with_lo_and_li {
            s.force_permanent_on_battlefield(0, "Lo and Li, Twin Tutors");
        }
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Firebending Lesson");
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
        encoded(&s, 1).row("relations", 0).to_vec()
    };
    let (granted, plain) = (lesson(true), lesson(false));
    assert_eq!(granted[3], 1.0, "the top frame is the spell");
    assert_eq!((granted[lifelink], plain[lifelink]), (1.0, 0.0));
}

#[test]
fn every_delayed_trigger_event_has_its_own_relation_code() {
    let watched = managym::state::zone::ZoneManager::default().allocate();
    let events =
        [
            DelayedTriggerEvent::Leaves {
                watched,
                or_exiled: false,
                controller: Actor::AnyPlayer,
            },
            DelayedTriggerEvent::Leaves {
                watched,
                or_exiled: true,
                controller: Actor::AnyPlayer,
            },
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::dies(
                TriggerSubject::matching(Actor::AnyPlayer, CardPredicate::creature(), false),
            ))),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::End,
                Actor::AnyPlayer,
            ))),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::End,
                Actor::You,
            ))),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::casts(
                Actor::You,
                CardPredicate::subtype("Lesson"),
            ))),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::Upkeep,
                Actor::AnyPlayer,
            ))),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::TappedForMana {
                subject: TriggerSubject::you_control(CardPredicate::subtype("Mountain")),
            })),
            DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::Attacks {
                subject: TriggerSubject::any(CardPredicate::creature()),
                per: Per::Batch,
                attackers: AttackSize::Any,
                attacked: Actor::Opponent,
                attacked_kind: managym::state::ability::AttackedKind::Player,
                nth: None,
            })),
            DelayedTriggerEvent::OnTurn {
                turn: 1,
                condition: Box::new(TriggerCondition::beginning_of(TurnStep::End, Actor::You)),
            },
        ];
    // Frozen v11 relation codes, in the order the events are listed.
    let codes: Vec<u8> = events.iter().map(delayed_event_code).collect();
    assert_eq!(codes, [1, 2, 3, 4, 7, 5, 6, 9, 8, MAX_DELAYED_EVENT_CODE]);
}

/// Fatal Fissure's waiting trigger is a public relation row for both
/// viewers — its source, controller, event, watched creature and "this turn"
/// — until it fires or ends at cleanup.
#[test]
fn a_waiting_delayed_trigger_is_observed_until_it_fires_or_expires() {
    let waiting = |s: &Scenario, viewer: usize| -> Option<(f32, f32, f32, f32)> {
        let encoded = encoded(s, viewer);
        let rows = encoded.rows("relations");
        let header = rows
            .iter()
            .position(|row| row[0] == 1.0 && row[3] == 10.0)?;
        let context = rows
            .iter()
            .find(|row| row[0] == 3.0 && row[3] == 10.0)
            .map_or(0.0, |row| row[24]);
        let row = rows[header];
        Some((row[4], row[28], row[relation::THIS_TURN], context))
    };
    let setup = || {
        let mut s = five_color_setup(&["Fatal Fissure", "Lightning Strike", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Forest");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        assert_eq!(waiting(&s, 0), None);
        cast(&mut s, "Fatal Fissure");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        (s, ogre)
    };
    let (mut s, ogre) = setup();
    let fissure = s.game().state.delayed_triggers[0].source_object();
    for viewer in [0, 1] {
        let (controller, event, this_turn, watched) = waiting(&s, viewer).expect("visible");
        assert_eq!(
            (controller, event, this_turn),
            (if viewer == 0 { 1.0 } else { 2.0 }, 1.0, 1.0)
        );
        assert!(watched > 0.0, "the watched creature is joined");
        let observation = encoded(&s, viewer);
        let remembered = observation
            .rows("relations")
            .into_iter()
            .find(|row| row[0] == 8.0 && row[3] == 10.0)
            .expect("captured subject row");
        assert_eq!(
            remembered[24], watched,
            "capture and event watch are distinct relations"
        );
        assert!(definitions_seen(&s, viewer).contains(&current_object(&s, fissure).definition_id.0));
    }
    let frame = Observation::for_player(s.game(), PlayerId(1))
        .continuation
        .into_iter()
        .find(|frame| frame.kind == 10)
        .unwrap();
    assert_eq!(
        frame.context.and_then(|c| c.object),
        s.game().state.permanents[ogre]
            .as_ref()
            .map(|permanent| permanent.id.0 as i32),
        "the watched permanent"
    );
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(waiting(&s, 0), None, "ended at cleanup");

    let (mut s, ogre) = setup();
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(waiting(&s, 0), None, "fired");
}

#[test]
fn creature_death_counts_for_the_departing_controller_in_either_view() {
    let (mut game, ogre) = ogre_game();
    let permanent = game.state.permanents[ogre].as_ref().unwrap();
    let controller = permanent.controller.0;
    game.move_object(permanent.object, ZoneType::Graveyard);
    for viewer in 0..2 {
        let (_, encoded) = observe(&game, viewer);
        let counts: Vec<_> = encoded
            .rows("player_turn_state")
            .into_iter()
            .map(|row| row[turn_state::CREATURES_DIED])
            .collect();
        let seat = usize::from(controller != viewer);
        assert_eq!(counts[seat], 1.0);
        assert_eq!(counts[1 - seat], 0.0);
    }
}

#[test]
fn turn_number_and_seat_reach_the_player_rows() {
    let mut s = five_color_unfunded_setup(&[]);
    let turn = |s: &Scenario, viewer: usize| {
        let encoded = encoded(s, viewer);
        (
            encoded.row("agent_player", 0)[player::TURN],
            encoded.row("agent_player", 0)[player::SEAT],
            encoded.row("opponent_player", 0)[player::SEAT],
        )
    };
    let first = s.game().state.turn.turn_number;
    assert_eq!(turn(&s, 0), (first as f32 / 20.0, 0.0, 1.0));
    assert_eq!(turn(&s, 1).1, 1.0, "seat 1 is on the draw");
    s.advance_to_active_step(1, StepKind::Main);
    assert_ne!(turn(&s, 0).0, first as f32 / 20.0, "a new turn");
}

// ---------------------------------------------------------------------------
// Viewer safety
// ---------------------------------------------------------------------------

/// Every definition reference anywhere in `viewer`'s v5 encoding.
fn definitions_seen(s: &Scenario, viewer: usize) -> BTreeSet<u32> {
    let encoded = encoded(s, viewer);
    let mut seen = BTreeSet::new();
    let mut add = |value: f32| {
        if value > 0.0 {
            seen.insert(value as u32 - 1);
        }
    };
    encoded
        .cells("semantic_cards")
        .into_iter()
        .for_each(&mut add);
    encoded
        .rows("known_hand")
        .into_iter()
        .for_each(|row| add(row[0]));
    for table in ["agent_permanents", "opponent_permanents"] {
        encoded.rows(table).into_iter().for_each(|row| add(row[24]));
    }
    encoded.rows("relations").into_iter().for_each(|row| {
        add(row[5]);
        add(row[23]);
    });
    seen
}

#[test]
fn foretold_and_hand_cards_never_reach_the_opponents_encoding() {
    let mut s = five_color_setup(&["Sozin's Comet", "United Front"]);
    let comet = library_card(&s, 0, "Sozin's Comet");
    let comet = move_card(&mut s, comet, ZoneType::Hand);
    let front = move_to_hand(&mut s, "United Front");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == comet),
    );
    assert_eq!(zone_of(&s, comet), Some(ZoneType::Exile));
    let hidden = [comet, front].map(|object| current_object(&s, object).definition_id.0);

    let owner = encoded(&s, 0);
    let face_down = owner
        .rows("agent_cards")
        .into_iter()
        .filter(|row| row[card::PERMISSION_FORETOLD] == 1.0)
        .count();
    assert_eq!(face_down, 1, "its owner sees the foretold card");
    for definition in hidden {
        assert!(definitions_seen(&s, 0).contains(&definition));
        assert!(
            !definitions_seen(&s, 1).contains(&definition),
            "definition {definition} leaks to the opponent"
        );
    }
    let opponent = encoded(&s, 1);
    assert!(opponent
        .rows("opponent_cards")
        .into_iter()
        .all(|row| row[card::PERMISSION_FORETOLD] == 0.0));
}

// ---------------------------------------------------------------------------
// Combat, lost abilities, used activations and player state
// ---------------------------------------------------------------------------

/// Two ogres for player 1 and one for player 0, in player 0's main phase.
fn combat_state() -> (Scenario, PermanentId, [PermanentId; 2]) {
    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let blocker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let first = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    (s, blocker, [first, second])
}

fn declare(
    s: &mut Scenario,
    attackers: &[PermanentId],
    blocks: Option<(PermanentId, PermanentId)>,
) {
    for attacker in attackers {
        s.game_mut().state.permanents[*attacker]
            .as_mut()
            .unwrap()
            .attacking = true;
    }
    s.game_mut().state.combat = Some(Box::new(managym::flow::combat::CombatState {
        attack_targets: attackers
            .iter()
            .map(|&id| {
                (
                    id,
                    Some(managym::flow::combat::AttackTarget::Player(PlayerId(0))),
                )
            })
            .collect(),
        attacker_to_blockers: blocks
            .map(|(attacker, blocker)| (attacker, vec![blocker]))
            .into_iter()
            .collect(),
        blocked: blocks.map(|(attacker, _)| attacker).into_iter().collect(),
        ..Default::default()
    }));
}

/// Attacking has been a permanent column since v4 (column 27).
#[test]
fn attacking_creatures_differ_from_idle_ones_at_column_27() {
    let (idle, _, [first, _]) = combat_state();
    let (mut attacking, ..) = combat_state();
    declare(&mut attacking, &[first], None);
    assert_eq!(permanent_value(&idle, 0, first, 27), 0.0);
    assert_eq!(permanent_value(&attacking, 0, first, 27), 1.0);
}

#[test]
fn blocking_one_attacker_differs_from_blocking_another() {
    let (mut on_first, blocker, [first, second]) = combat_state();
    let (mut on_second, ..) = combat_state();
    declare(&mut on_first, &[first, second], Some((first, blocker)));
    declare(&mut on_second, &[first, second], Some((second, blocker)));
    assert_eq!(
        permanent_value(&on_first, 0, blocker, permanent::BLOCKING),
        (object_index(&on_first, 0, first) + 1) as f32
    );
    assert_eq!(
        permanent_value(&on_first, 0, first, permanent::BLOCKED),
        1.0
    );
    assert_eq!(
        permanent_value(&on_first, 0, second, permanent::BLOCKED),
        0.0
    );
    // Switching the block moves `blocker.blocking` plus each attacker's `blocked` bit.
    assert_column_sees(&on_first, &on_second, 0, blocker, permanent::BLOCKING, 3);
}

#[test]
fn a_creature_that_lost_its_abilities_differs() {
    let (baseline, ogre) = ogre_state();
    let (mut changed, _) = ogre_state();
    let affected = on_permanent(&changed, ogre);
    apply(&mut changed, affected, Modification::LoseAllAbilities);
    assert_column_alone_sees(&baseline, &changed, 0, ogre, permanent::ABILITIES_LOST);
}

fn mai(exhausted: bool) -> (Scenario, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Mai, Jaded Edge"]);
    let mai = s.force_permanent_on_battlefield(1, "Mai, Jaded Edge");
    if exhausted {
        let face = s.game().state[card_of(&s, mai)].definition_id;
        s.game_mut().state.permanents[mai]
            .as_mut()
            .unwrap()
            .spent_abilities = Box::new([(AbilitySet::Printed(face), AbilitySlot::Activated(0))]);
    }
    (s, mai)
}

#[test]
fn a_spent_exhaust_ability_differs_from_an_unused_one() {
    let (unused, mai_id) = mai(false);
    let (spent, _) = mai(true);
    let rows = facts_about(&spent, 0, object_index(&spent, 0, mai_id));
    // Mai's only activated ability is exhaust: index 0.
    fact_row(&rows, FactKind::UsedAbility, 0);
    assert_eq!(
        permanent_value(&spent, 0, mai_id, permanent::EXHAUSTED_ABILITIES),
        1.0,
        "the exhausted count moves with it"
    );
    assert_column_alone_sees(&unused, &spent, 0, mai_id, permanent::EXHAUSTED_ABILITIES);
}

#[test]
fn kept_red_mana_and_no_hand_size_reach_the_player_rows() {
    for column in [player::KEEPS_RED_MANA, player::NO_MAXIMUM_HAND_SIZE] {
        let (baseline, _) = ogre_state();
        let (mut changed, _) = ogre_state();
        let modification = if column == player::KEEPS_RED_MANA {
            Modification::KeepUnspentMana(Color::Red)
        } else {
            Modification::MaxHandSize(MaxHandSize::Unlimited)
        };
        apply(&mut changed, Affected::Player(PlayerId(1)), modification);
        let (before, after) = (encoded(&baseline, 0), encoded(&changed, 0));
        assert_eq!(before.rows("agent_player"), after.rows("agent_player"));
        assert_eq!(
            (
                before.row("opponent_player", 0)[column],
                after.row("opponent_player", 0)[column]
            ),
            (0.0, 1.0)
        );
    }
}

#[test]
fn sacrifices_this_turn_reach_the_player_row() {
    let (baseline, _) = ogre_state();
    let (mut changed, _) = ogre_state();
    // Sacrifice-count bookkeeping itself is covered by Phoenix Fleet
    // Airship's tests; this checks only the encoding.
    changed.game_mut().state.turn.history[1].permanents_sacrificed = 1;
    let (before, after) = (encoded(&baseline, 0), encoded(&changed, 0));
    assert_eq!(
        (
            before.row("opponent_player", 0)[player::PERMANENTS_SACRIFICED],
            after.row("opponent_player", 0)[player::PERMANENTS_SACRIFICED]
        ),
        (0.0, 0.1)
    );
}

// ---------------------------------------------------------------------------
// Cast permissions, restricted mana and announced X
// ---------------------------------------------------------------------------

fn encoded_default(observation: &Observation) -> InputRows {
    InputRows::read(observation, &ObservationEncoderConfig::default()).expect("v5 encodes")
}

fn object_id(s: &Scenario, object: ObjectId) -> i32 {
    current_object(s, object).id.0 as i32
}

/// The encoded row of `card` on either side of `observation`, if listed.
fn listed_card_row(observation: &Observation, object: i32) -> Option<Vec<f32>> {
    let encoded = encoded_default(observation);
    for (objects, table) in [
        (&observation.agent_cards, "agent_cards"),
        (&observation.opponent_cards, "opponent_cards"),
    ] {
        if let Some(slot) = objects.iter().position(|c| c.id == object) {
            return Some(encoded.row(table, slot).to_vec());
        }
    }
    None
}

fn permission_columns(row: &[f32]) -> &[f32] {
    &row[card::PERMISSION..card::PERMISSION_THROUGH_NEXT_TURN]
}

/// Airbend's permission is public: both players see who may cast the exiled
/// card and for how much, with "viewer may cast" set only for its owner.
#[test]
fn airbend_permission_reaches_both_viewers_tensors() {
    let mut s = five_color_setup(&["Airbending Lesson", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let id = object_id(&s, ogre_card);
    cast(&mut s, "Airbending Lesson");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    let airbender = Observation::for_player(s.game(), PlayerId(0));
    let listed = airbender
        .opponent_cards
        .iter()
        .find(|c| c.id == id)
        .expect("the exiled Ogre is public");
    let permission = listed.cast_permissions.first().expect("a permission");
    assert_eq!(permission.player_id, airbender.opponent.id);
    assert_eq!(permission.cost.as_ref().map(|c| c.mana_value), Some(2));
    assert!(airbender.to_json().contains("\"cast_permission\""));

    let row = listed_card_row(&airbender, id).unwrap();
    assert_eq!(
        permission_columns(&row),
        &[1.0, 0.0, 1.0, 0.2, 0., 0., 0., 0., 0., 0., 0., 0.]
    );
    let owner = listed_card_row(&Observation::for_player(s.game(), PlayerId(1)), id).unwrap();
    assert_eq!(
        owner[card::PERMISSION_IS_MINE],
        1.0,
        "the owner may cast it"
    );
}

/// Avatar's Wrath's lock is on the restricted player's row for both viewers,
/// and the permissions it overrides stay visible.
#[test]
fn hand_only_lock_reaches_both_viewers_tensors() {
    let mut s = five_color_setup(&["Avatar's Wrath", "Gray Ogre", "Craw Wurm"]);
    let spared = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_id = object_id(&s, card_of(&s, wurm));
    let baseline = encoded_default(&Observation::for_player(s.game(), PlayerId(0)));
    assert_eq!(baseline.row("opponent_player", 0)[player::HAND_ONLY], 0.0);
    cast(&mut s, "Avatar's Wrath");
    assert!(s.choose_target(Target::Permanent(spared)));
    settle(&mut s);

    let caster = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(caster.opponent.hand_only_until, Some(caster.agent.id));
    assert_eq!(
        encoded_default(&caster).row("opponent_player", 0)[player::HAND_ONLY],
        1.0
    );
    assert_eq!(
        encoded_default(&caster).row("agent_player", 0)[player::HAND_ONLY],
        0.0
    );
    let locked = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(
        encoded_default(&locked).row("agent_player", 0)[player::HAND_ONLY],
        1.0
    );
    assert_eq!(
        listed_card_row(&locked, wurm_id).unwrap()[card::PERMISSION],
        1.0
    );
}

/// Restricted mana is split by what it may pay for: Jasmine Dragon Tea
/// Shop's green counts under Ally only.
#[test]
fn restricted_mana_is_encoded_by_spending_subtype() {
    let mut s = five_color_setup(&["Jasmine Dragon Tea Shop"]);
    s.allow_priority_floats();
    let shop = s.force_permanent_on_battlefield(0, "Jasmine Dragon Tea Shop");
    s.set_player_mana_pool(0, "");
    activate(&mut s, shop, 0);
    choose_mode(&mut s, 4);

    let observation = Observation::for_player(s.game(), PlayerId(0));
    let classes = &observation.agent.restricted_mana;
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].spells, ["Ally"]);
    assert_eq!(classes[0].abilities, ["Ally"]);
    assert_eq!(classes[0].mana, [0, 0, 0, 0, 1, 0]);
    let player = encoded_default(&observation)
        .row("agent_player", 0)
        .to_vec();
    let by_subtype = &player[player::RESTRICTED_LESSON_WHITE..player::HAND_ONLY];
    let mut expected = [0.0; 18];
    expected[12 + 4] = 0.1; // Ally, green
    assert_eq!(by_subtype, expected);
}

/// Animal Attendant's mana counts as ordinary green and states its spend
/// effect as a program on its player, in catalog tokens, for both viewers.
#[test]
fn pooled_mana_classes_are_programs_on_their_player() {
    let mut s = five_color_setup(&["Animal Attendant"]);
    s.allow_priority_floats();
    let attendant = s.force_permanent_on_battlefield(0, "Animal Attendant");
    clear_summoning_sickness(&mut s, attendant);
    s.set_player_mana_pool(0, "");
    activate(&mut s, attendant, 0);
    choose_mode(&mut s, 4);

    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let owner = if viewer == 0 {
            &observation.agent
        } else {
            &observation.opponent
        };
        assert_eq!(owner.mana, [0, 0, 0, 0, 1, 0]);
        assert_eq!(owner.lesson_mana, [0; 6]);
        let classes = &owner.pooled_mana_classes;
        assert_eq!(classes.len(), 1);
        assert_eq!(classes[0].mana, [0, 0, 0, 0, 1, 0]);
        assert!(classes[0]
            .effect
            .as_ref()
            .is_some_and(|effect| effect.contains("non-Human creature spell")));
        assert_eq!(
            managym::agent::observation_encoder::unrepresentable_state(&observation),
            None
        );

        let encoded = encoded_default(&observation);
        let pooled = id_columns(name_value(managym::agent::observation_encoder::POOLED_MANA));
        let rows: Vec<&[f32]> = encoded
            .rows("facts")
            .into_iter()
            .filter(|row| {
                row[fact::KIND] == FactKind::EffectProgram as u8 as f32
                    && row[fact::ID_HIGH..fact::ID_HIGH + 2] == pooled
            })
            .collect();
        assert_eq!(rows.len(), classes[0].program.len());
        let owner_row = if viewer == 0 { 1.0 } else { 2.0 };
        for (ordinal, (row, &(kind, value))) in rows.iter().zip(&classes[0].program).enumerate() {
            assert_eq!(row[fact::OBJECT], owner_row);
            assert_eq!(row[fact::VALUE], f32::from(kind));
            assert_eq!(row[fact::VALUE + 1], ordinal as f32);
            assert_eq!(
                row[fact::DETAIL_HIGH..fact::DETAIL_HIGH + 2],
                id_columns(value)
            );
        }
        // Every program token is one the Attendant's own definition spells.
        let definition = managym_cards::catalog()
            .iter()
            .find(|definition| definition.name == "Animal Attendant")
            .unwrap();
        let tokens = tokens_of(&ObjectDefinition::card(definition));
        for &(kind, value) in &classes[0].program {
            assert!(
                TokenKind::of(kind).is_numeric()
                    || tokens.iter().any(|&(k, v)| k as u16 == kind && v == value),
                "program token ({kind}, {value}) is outside the definition's vocabulary"
            );
        }
    }
}

/// Sire of Seven Deaths' "Ward—Pay 7 life." is no mana value: the ward
/// columns say it has ward at no mana, and the price is a program on the
/// permanent in the tokens its definition spells, for both viewers.
#[test]
fn a_ward_paid_in_life_is_a_program_on_its_permanent() {
    let mut s = five_color_setup(&["Sire of Seven Deaths", "Tolarian Terror"]);
    s.force_permanent_on_battlefield(0, "Sire of Seven Deaths");
    s.force_permanent_on_battlefield(0, "Tolarian Terror");
    s.game_mut().scenario_refresh_priority().unwrap();

    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let permanents = if viewer == 0 {
            &observation.agent_permanents
        } else {
            &observation.opponent_permanents
        };
        let named = |name: &str| {
            permanents
                .iter()
                .position(|permanent| permanent.characteristics.name == name)
                .unwrap()
        };
        let sire = &permanents[named("Sire of Seven Deaths")].characteristics;
        assert_eq!((sire.ward_cost, sire.ward_life), (0, 7));
        // Variant, amount, close: the serialization of `PaymentCost::Life(7)`.
        assert_eq!(
            sire.ward_program[..2],
            [
                (TokenKind::Variant as u16, name_value("PaymentCost::Life")),
                (TokenKind::Integer as u16, 7)
            ]
        );
        // A mana ward stays in its column and states no program.
        let terror = &permanents[named("Tolarian Terror")].characteristics;
        assert_eq!((terror.ward_cost, terror.ward_life), (2, 0));
        assert!(terror.ward_program.is_empty());

        let encoded = encoded_default(&observation);
        let rows: Vec<&[f32]> = encoded
            .rows("agent_permanents")
            .into_iter()
            .chain(encoded.rows("opponent_permanents"))
            .filter(|row| row[permanent::HAS_WARD] == 1.0)
            .collect();
        let mut costs: Vec<f32> = rows.iter().map(|row| row[permanent::WARD_COST]).collect();
        costs.sort_by(f32::total_cmp);
        assert_eq!(
            costs,
            [0.0, 0.2],
            "both have ward; only the Terror's is mana"
        );

        let ward = id_columns(name_value(managym::agent::observation_encoder::WARD));
        let rows: Vec<&[f32]> = encoded
            .rows("facts")
            .into_iter()
            .filter(|row| {
                row[fact::KIND] == FactKind::EffectProgram as u8 as f32
                    && row[fact::ID_HIGH..fact::ID_HIGH + 2] == ward
            })
            .collect();
        assert_eq!(rows.len(), sire.ward_program.len());
        for (ordinal, (row, &(kind, value))) in rows.iter().zip(&sire.ward_program).enumerate() {
            assert_eq!(row[fact::OBJECT], rows[0][fact::OBJECT]);
            assert_eq!(row[fact::VALUE], f32::from(kind));
            assert_eq!(row[fact::VALUE + 1], ordinal as f32);
            assert_eq!(
                row[fact::DETAIL_HIGH..fact::DETAIL_HIGH + 2],
                id_columns(value)
            );
        }
        let definition = managym_cards::catalog()
            .iter()
            .find(|definition| definition.name == "Sire of Seven Deaths")
            .unwrap();
        let tokens = tokens_of(&ObjectDefinition::card(definition));
        for &(kind, value) in &sire.ward_program {
            assert!(
                kind == TokenKind::Integer as u16
                    || tokens.iter().any(|&(k, v)| k as u16 == kind && v == value),
                "program token ({kind}, {value}) is outside the definition's vocabulary"
            );
        }
    }
}

/// A stack frame shows of its receipt only what it does not already say. The
/// mana spent to cast a spell that counts it (converge) is an execution
/// occurrence of the frame for both viewers, in registered tokens; mana no
/// rule reads adds nothing, and neither does a source paying its own printed
/// {T} or sacrifice. Another object that paid is shown
/// (`payment_contributions_reach_the_stack_frame_as_references`).
#[test]
fn cast_receipt_reaches_the_stack_frame_only_when_a_rule_reads_it() {
    let mut s = five_color_setup(&["Uncle's Musings", "Kyoshi Warrior Guard"]);
    s.set_player_mana_pool(0, "WUGG");
    cast(&mut s, "Uncle's Musings");
    let marker = (TokenKind::Text as u16, name_value("mana spent"));
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let frame = &observation.continuation[0];
        assert_eq!(frame.kind, 1);
        assert!(frame.effect_execution.contains(&marker));
        assert_execution_tokens_registered(frame);
        let rows = encoded_default(&observation).cells("facts");
        let programs = rows
            .chunks(FACT_DIM)
            .filter(|row| row[fact::KIND] == FactKind::ContinuationProgram as u8 as f32)
            .count();
        assert_eq!(programs, frame.effect_execution.len());
    }

    let mut s = five_color_setup(&["Kyoshi Warrior Guard"]);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Kyoshi Warrior Guard");
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(observation.continuation[0].kind, 1);
    assert!(observation.continuation[0].effect_execution.is_empty());

    // Airship Engine Room's "{4}, {T}, Sacrifice this land": the receipt holds
    // the land's tap and sacrifice, and the frame repeats neither.
    let mut s = five_color_setup(&["Airship Engine Room"]);
    let room = s.force_permanent_on_battlefield(0, "Airship Engine Room");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, room, 0);
    let ability = crate::support::inspect::top_activation(&s);
    assert_eq!(ability.paid.contributions().len(), 2);
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let frame = &observation.continuation[0];
        assert_eq!(frame.kind, 2, "the activated ability's stack frame");
        assert!(frame.effect_execution.is_empty());
        assert!(frame.effect_execution_references.is_empty());
    }
}

/// Use the runtime emission guard's admission rules for the projected frame.
fn assert_execution_tokens_registered(frame: &ContinuationFrame) {
    let missing = missing_program_tokens(&frame.effect_execution);
    assert!(
        missing.is_empty(),
        "unregistered execution tokens: {missing:?}"
    );
}

/// A choice interrupts the parent after it has drained three life. Its
/// discard branch drains a different amount in a child result scope.
#[test]
fn life_lost_this_way_survives_a_private_choice_and_its_child_scope() {
    use crate::support::play::{fork_choosing, fork_selecting};

    let mut s = five_color_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    let lose = |amount| Effect::LoseLife {
        player: PlayerSelector::EachOpponent,
        amount: EffectValue::Fixed(amount),
    };
    let gain = Effect::gain_life(EffectValue::LifeLostThisWay);
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![
                lose(3),
                Effect::may_discard(1, vec![lose(1), gain.clone()]),
                gain,
            ],
            ..Default::default()
        });
    let fodder = move_to_hand(&mut s, "Plains");
    activate(&mut s, ogre, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);

    let actor = Observation::for_player(s.game(), PlayerId(0));
    let capture = s.game().capture_decision(PlayerId(0), 0).unwrap();
    assert!(capture.frames.iter().any(|frame| frame
        .effect_execution_description
        .as_deref()
        .is_some_and(|description| description.contains("life lost this way: 3"))));
    let retained = [
        (TokenKind::Text as u16, name_value("life lost this way")),
        (TokenKind::Integer as u16, 3),
    ];
    let frame = actor
        .continuation
        .iter()
        .find(|frame| {
            frame
                .effect_execution
                .windows(2)
                .any(|tokens| tokens == retained)
        })
        .expect("the acting viewer can read the pending gain");
    assert_execution_tokens_registered(frame);
    let facts = encoded_default(&actor).cells("facts");
    let tokens: Vec<_> = facts
        .chunks_exact(FACT_DIM)
        .filter(|row| row[fact::KIND] == FactKind::ContinuationProgram as u8 as f32)
        .map(|row| {
            (
                row[fact::VALUE],
                [row[fact::DETAIL_HIGH], row[fact::DETAIL_HIGH + 1]],
            )
        })
        .collect();
    let encoded = retained.map(|(kind, value)| (f32::from(kind), id_columns(value)));
    assert!(tokens.windows(2).any(|pair| pair == encoded));

    let root = s.game().state.deterministic_hash();
    assert_eq!(s.action_space().actions.len(), 2);
    for (mut fork, lost) in [
        (
            fork_choosing(&s, |action| matches!(action, Action::Decline { .. })),
            3,
        ),
        (fork_selecting(&s, fodder), 4),
    ] {
        settle(&mut fork);
        fork.assert_life(0, 20 + lost);
        fork.assert_life(1, 20 - lost);
    }
    assert_eq!(s.game().state.deterministic_hash(), root);
    s.assert_life(0, 20);
    s.assert_life(1, 17);
}

/// An object that paid a cost other than with mana is a public fact of the
/// receipt: the stack frame references it for both players, with what was
/// done to it, and keeps naming what it was after it has left (Hungry Ghoul,
/// `fdn::hungry_ghoul_receipt_names_the_sacrificed_creature_after_it_has_left`).
/// A receipt of mana alone that no rule reads still adds nothing.
#[test]
fn payment_contributions_reach_the_stack_frame_as_references() {
    let mut s = five_color_setup(&["Hungry Ghoul", "Gray Ogre"]);
    let ghoul = s.force_permanent_on_battlefield(0, "Hungry Ghoul");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_definition = s.game().state[card_of(&s, ogre)].definition_id.0;
    s.set_player_mana_pool(0, "1");
    activate(&mut s, ghoul, 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    let sacrificed = (TokenKind::Variant as u16, name_value("How::Sacrificed"));
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let frame = &observation.continuation[0];
        assert_eq!(frame.kind, 2, "the activated ability's stack frame");
        assert!(frame.effect_execution.contains(&sacrificed));
        assert_execution_tokens_registered(frame);
        // The departed Ogre is referenced by what it last was.
        assert!(frame
            .effect_execution_references
            .iter()
            .any(|reference| reference.definition == Some(ogre_definition)));
        let rows = encoded_default(&observation).cells("facts");
        let programs = rows
            .chunks(FACT_DIM)
            .filter(|row| row[fact::KIND] == FactKind::ContinuationProgram as u8 as f32)
            .count();
        assert_eq!(programs, frame.effect_execution.len());
    }
}

/// A tap or exiled card that pays part of a spell's mana cost is a
/// contribution like any other: the stack frame says which keyword it paid
/// under (convoke, `ecl::appeal_to_eirdu_convokes_for_generic_and_for_white`;
/// improvise, `msh::ironheart_improvises_with_artifacts_and_grants_it_to_noncreature_spells`;
/// delve, `tdm::teval_grants_delve_and_takes_life_equal_to_mana_value`).
#[test]
fn help_paying_a_mana_cost_reaches_the_stack_frame_by_keyword() {
    for (spell, helper, how, toward) in [
        ("Hill Giant", "Savannah Lions", "Exiled", "Delve"),
        ("Appeal to Eirdu", "Savannah Lions", "Tapped", "Convoke"),
        ("Dramatic Reversal", "Glider Staff", "Tapped", "Improvise"),
    ] {
        let mut s = five_color_unfunded_setup(&[
            spell,
            helper,
            "Teval, Arbiter of Virtue",
            "Ironheart, Clever Champion",
        ]);
        let land = match toward {
            "Delve" => {
                s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
                for _ in 0..3 {
                    crate::support::game::plant_in_graveyard(&mut s, 0, helper);
                }
                "Mountain"
            }
            "Improvise" => {
                s.force_permanent_on_battlefield(0, "Ironheart, Clever Champion");
                s.force_permanent_on_battlefield(0, helper);
                "Island"
            }
            _ => {
                for _ in 0..3 {
                    s.force_permanent_on_battlefield(0, helper);
                }
                "Plains"
            }
        };
        s.force_permanent_on_battlefield(0, land);
        let card = crate::support::game::force_new_card_in_hand(&mut s, 0, spell);
        crate::support::play::cast_card(&mut s, card);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            s.step_action(0);
            if s.action_space().kind == ActionSpaceKind::ChooseTarget {
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            }
        }
        // Take every help on offer, a convoking creature paying what it is
        // first offered; the land pays what is left.
        while let Some(help) = s.action_space().actions.iter().position(|a| {
            matches!(
                a,
                Action::WaterbendTap { .. } | Action::SelectCard { .. } | Action::ChooseMode { .. }
            )
        }) {
            s.step_action(help);
        }
        let paid = [
            (
                TokenKind::Variant as u16,
                name_value(&format!("How::{how}")),
            ),
            (
                TokenKind::Variant as u16,
                name_value(&format!("Toward::{toward}")),
            ),
        ];
        for viewer in [0, 1] {
            let observation = Observation::for_player(s.game(), PlayerId(viewer));
            let frame = observation
                .continuation
                .iter()
                .find(|frame| frame.kind == 1)
                .unwrap_or_else(|| panic!("{spell} is on the stack: {:?}", s.action_space()));
            for token in paid {
                assert!(frame.effect_execution.contains(&token), "{spell}");
            }
            assert!(!frame.effect_execution_references.is_empty());
            assert_execution_tokens_registered(frame);
        }
    }
}

/// Station's tap is a contribution toward `Station`, and the resolving
/// ability reads its power from the same receipt: the stack frame names the
/// tapped creature for both players, and the definition's tokens carry the
/// keyword and the value its effect reads (Lumen-Class Frigate,
/// `eoe::lumen_class_frigate_stations_for_the_tapped_creatures_power`).
#[test]
fn a_station_tap_reaches_the_stack_frame_and_the_definition_tokens() {
    let mut s = five_color_unfunded_setup(&["Lumen-Class Frigate", "Gray Ogre"]);
    let frigate = s.force_permanent_on_battlefield(0, "Lumen-Class Frigate");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_definition = s.game().state[card_of(&s, ogre)].definition_id.0;
    activate(&mut s, frigate, 0);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    let paid = ["How::Tapped", "Toward::Station"]
        .map(|name| (TokenKind::Variant as u16, name_value(name)));
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let frame = &observation.continuation[0];
        assert_eq!(frame.kind, 2, "the activated ability's stack frame");
        for token in paid {
            assert!(frame.effect_execution.contains(&token));
        }
        assert!(frame
            .effect_execution_references
            .iter()
            .any(|reference| reference.definition == Some(ogre_definition)));
        assert_execution_tokens_registered(frame);
        let description = observation.stack_objects[0].description.as_deref().unwrap();
        assert!(description.contains("the tapped creature’s contribution to station"));
        assert!(description.contains("from what paid its cost: 2"));
    }

    let pack = default_content_pack();
    let definition = pack
        .definition(pack.definition_id("Lumen-Class Frigate").unwrap())
        .unwrap();
    let rules = tokens_of(definition);
    for variant in [
        "PaymentCost::Tap",
        "Toward::Station",
        "EffectValue::StationAmount",
    ] {
        assert!(
            rules.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
}

/// A permanent sacrificed to bargain or to forage is a contribution toward
/// that cost on the spell's stack frame, for both players
/// (`woe::archons_glory_gains_flying_and_lifelink_only_when_bargained`,
/// `blb::feed_the_cycle_forages_with_a_food_or_three_cards_or_pays_black`).
#[test]
fn bargain_and_forage_sacrifices_reach_the_stack_frame() {
    for (spell, token, land, toward) in [
        ("Archon's Glory", "token.treasure", "Plains", "Bargain"),
        ("Feed the Cycle", "token.food", "Swamp", "Forage"),
    ] {
        let mut s = five_color_unfunded_setup(&[spell, "Gray Ogre"]);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(0, land);
        s.force_permanent_on_battlefield(0, "Mountain");
        s.game_mut().create_token(token, PlayerId(0)).unwrap();
        let card = crate::support::game::force_new_card_in_hand(&mut s, 0, spell);
        crate::support::play::cast_card(&mut s, card);
        // Bargain, the target, the sacrifice, then whatever mana is left.
        for _ in 0..8 {
            if s.game().state.stack_objects.len() == 1
                && s.action_space().kind == ActionSpaceKind::Priority
            {
                break;
            }
            let wanted = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::PayCost { .. } | Action::SelectCard { .. }));
            s.step_action(wanted.unwrap_or(0));
        }
        let paid = (
            TokenKind::Variant as u16,
            name_value(&format!("Toward::{toward}")),
        );
        for viewer in [0, 1] {
            let observation = Observation::for_player(s.game(), PlayerId(viewer));
            let frame = observation
                .continuation
                .iter()
                .find(|frame| frame.kind == 1)
                .unwrap_or_else(|| panic!("{spell} is on the stack: {:?}", s.action_space()));
            assert!(frame.effect_execution.contains(&paid), "{spell}");
            assert_execution_tokens_registered(frame);
        }
    }
}

/// A spend rider is visible before and after it applies: the pooled unit
/// states it as a program in its definition's tokens, and the cast spell's
/// stack frame states what it did (Carnelian Orb's haste,
/// `clb::carnelian_orb_gives_haste_only_to_a_dragon_its_mana_paid_for`;
/// Pyromancer's Goggles's copy,
/// `ori::pyromancers_goggles_copies_a_red_instant_its_mana_paid_for`).
#[test]
fn spend_riders_reach_the_pool_program_and_the_cast_receipt() {
    for (source, spell, rider, outcome) in [
        (
            "Carnelian Orb of Dragonkind",
            "Shivan Dragon",
            "SpellGainsKeyword",
            "gains",
        ),
        (
            "Pyromancer's Goggles",
            "Lightning Bolt",
            "CopySpell",
            "copies",
        ),
    ] {
        let mut s = five_color_setup(&[source, spell]);
        let permanent = s.force_permanent_on_battlefield(0, source);
        // Five ordinary red beside the rider unit: enough for the Dragon.
        s.set_player_mana_pool(0, "RRRRR");
        s.allow_priority_floats();
        tap_for_mana(&mut s, permanent);
        let definition = managym_cards::catalog()
            .iter()
            .find(|definition| definition.name == source)
            .unwrap();
        let tokens = tokens_of(&ObjectDefinition::card(definition));
        let variant = (
            TokenKind::Variant,
            name_value(&format!("SpendEffect::{rider}")),
        );
        assert!(tokens.contains(&variant), "{source} spells {rider}");
        for viewer in [0, 1] {
            let observation = Observation::for_player(s.game(), PlayerId(viewer));
            let owner = if viewer == 0 {
                &observation.agent
            } else {
                &observation.opponent
            };
            let [class] = &owner.pooled_mana_classes[..] else {
                panic!("{source}'s unit is its own class")
            };
            assert!(class.program.contains(&(variant.0 as u16, variant.1)));
            assert_eq!(
                managym::agent::observation_encoder::unrepresentable_state(&observation),
                None
            );
        }

        tap_for_mana_spent(&mut s, spell);
        let field = (TokenKind::Field as u16, name_value(outcome));
        for viewer in [0, 1] {
            let observation = Observation::for_player(s.game(), PlayerId(viewer));
            let frame = observation
                .continuation
                .iter()
                .find(|frame| frame.kind == 1)
                .expect("the spell's stack frame");
            assert!(
                frame.effect_execution.contains(&field),
                "{spell}: {outcome}"
            );
            assert_execution_tokens_registered(frame);
        }
    }
}

/// Cast `spell`, spending the rider unit first whenever a unit is offered.
fn tap_for_mana_spent(s: &mut Scenario, spell: &str) {
    cast(s, spell);
    for _ in 0..16 {
        // On the stack since its announcement (CR 601.2a); cast at 601.2i.
        if !s.game().state.turn.casts.this_turn[0].is_empty() {
            return;
        }
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            target_opponent(s);
            continue;
        }
        // The spending decision's own frame, receipt so far included, stays
        // inside the registered vocabulary.
        for frame in &Observation::for_player(s.game(), PlayerId(0)).continuation {
            assert_execution_tokens_registered(frame);
        }
        let frame = s.game().semantic_decision_frame().unwrap();
        let rider = frame
            .offers
            .iter()
            .position(|offer| offer.label.contains("(puts"))
            .unwrap_or(0);
        s.step_action(rider);
    }
    panic!("{spell} was not cast: {:?}", s.action_space());
}

/// A spell on the stack shows its announced X on its stack row, its one row.
#[test]
fn announced_x_reaches_the_stack_row() {
    let mut s = five_color_setup(&["United Front"]);
    s.set_player_mana_pool(0, "3WW");
    let front = cast(&mut s, "United Front");
    choose_mode(&mut s, 3);
    let id = object_id(&s, front);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        let (slot, spell) = observation
            .stack_objects
            .iter()
            .enumerate()
            .find(|(_, object)| {
                object
                    .spell
                    .as_ref()
                    .is_some_and(|spell| spell.object_id == id)
            })
            .unwrap();
        assert!(spell.spell.as_ref().unwrap().has_announced_x);
        assert_eq!(spell.x, 3);
        assert!(listed_card_row(&observation, id).is_none());
        let encoded = encoded_default(&observation);
        let row = encoded.row("stack", slot);
        assert_eq!(&row[stack::HAS_X..stack::HAS_X + 2], &[1.0, 0.3]);
        assert_eq!(row[stack::SPELL], 1.0);
        assert_eq!(spell.effective_mana_value(), Some(5));
        assert_eq!(row[stack::MANA_VALUE], 0.2);
        assert_eq!(row[stack::EFFECTIVE_MANA_VALUE], 0.5);
    }
}

// --- Viewer safety -------------------------------------------------------

/// A foretold card and its permission reach only its owner: the owner's
/// tensor marks it foretold and not yet castable; the opponent's tensor and
/// JSON hold no trace of it beyond the exile count.
#[test]
fn foretold_card_and_permission_reach_only_the_owner() {
    let mut s = five_color_setup(&["Sozin's Comet"]);
    let comet = library_card(&s, 0, "Sozin's Comet");
    let comet = move_card(&mut s, comet, ZoneType::Hand);
    s.set_player_mana_pool(0, "2");
    let opponent_before = encoded_default(&Observation::for_player(s.game(), PlayerId(1)));
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == comet),
    );
    let id = object_id(&s, comet);

    let owner = Observation::for_player(s.game(), PlayerId(0));
    let row = listed_card_row(&owner, id).expect("the owner sees it");
    assert_eq!(row[card::PERMISSION], 1.0);
    assert_eq!(
        row[card::PERMISSION_NOT_YET],
        1.0,
        "castable only on a later turn"
    );
    assert_eq!(row[card::PERMISSION_FORETOLD], 1.0, "foretold");

    let opponent = Observation::for_player(s.game(), PlayerId(1));
    assert!(listed_card_row(&opponent, id).is_none());
    let json = opponent.to_json();
    assert!(!json.contains("Sozin") && !json.contains("foretold") && !json.contains("face_down"));
    let after = encoded_default(&opponent);
    for table in ["agent_cards", "opponent_cards"] {
        assert!(after
            .rows(table)
            .into_iter()
            .all(|row| row[card::PERMISSION_FORETOLD] == 0.0 && row[card::PERMISSION] == 0.0));
    }
    assert_eq!(
        after.rows("opponent_cards"),
        opponent_before.rows("opponent_cards")
    );

    // On its owner's next turn the later-turn term clears.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let row = listed_card_row(&Observation::for_player(s.game(), PlayerId(0)), id).unwrap();
    assert_eq!(row[card::PERMISSION_NOT_YET], 0.0);
}

// ---------------------------------------------------------------------------
// Continuous-effect records
// ---------------------------------------------------------------------------

#[test]
fn phased_out_prepared_designation_reaches_observation() {
    let mut s = five_color_setup(&["Goblin Glasswright"]);
    let prepared = crate::support::game::enter_battlefield(&mut s, "Goblin Glasswright");
    let unprepared = s.force_permanent_on_battlefield(0, "Goblin Glasswright");
    s.game_mut().phase_out([prepared, unprepared]);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.assert_zone_size(0, ZoneType::Exile, 0);
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        for id in [prepared, unprepared] {
            let observed_id = crate::support::inspect::permanent(&s, id).id.0 as i32;
            let permanent = observation
                .agent_permanents
                .iter()
                .chain(&observation.opponent_permanents)
                .find(|row| row.id == observed_id)
                .unwrap();
            assert!(permanent.phased_out);
            assert_eq!(
                permanent.designations,
                if id == prepared {
                    vec!["prepared".to_string()]
                } else {
                    vec![]
                }
            );
        }
    }
}

#[test]
fn each_modification_reaches_a_shared_effect_row_with_its_duration_and_order() {
    for (on_player, modification) in modification_witnesses() {
        let (mut s, ogre) = ogre_state();
        let affected = if on_player {
            Affected::Player(PlayerId(1))
        } else {
            on_permanent(&s, ogre)
        };
        let record = resolved(&modification);
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [affected],
            record.clone(),
            EffectDuration::Indefinite,
        );
        let name = format!("Modification::{}", modification.record_name());
        // The opponent sees every record too.
        for viewer in [0, 1] {
            let (_, header) = effect_row(&s, viewer, &name);
            assert_eq!(
                header[8],
                duration_code(EffectDuration::Indefinite),
                "{name}"
            );
            assert!(header[9] > 0.0, "{name}: the record is ordered");
            assert_eq!(header[16], 1.0, "{name}: one affected object");
        }
    }
}

#[test]
fn maximum_hand_size_effect_program_distinguishes_setting_and_adjustment() {
    for (change, variant, amount, description) in [
        (
            MaxHandSize::Set(5),
            "Set",
            Some(5),
            "maximum hand size is 5",
        ),
        (
            MaxHandSize::Adjust(5),
            "Adjust",
            Some(5),
            "maximum hand size is increased by 5",
        ),
        (
            MaxHandSize::Unlimited,
            "Unlimited",
            None,
            "no maximum hand size",
        ),
    ] {
        let (mut s, _) = ogre_state();
        apply(
            &mut s,
            Affected::Player(PlayerId(1)),
            Modification::MaxHandSize(change),
        );
        let (observation, _) = observe(s.game(), 0);
        let records = observation.shared_effects.unwrap();
        let effect = &records[0].effect;
        assert_eq!(effect.modification, "MaxHandSize");
        assert_eq!(effect.amount, amount);
        assert!(effect
            .description
            .as_deref()
            .unwrap()
            .ends_with(description));
        assert!(effect.program.contains(&(
            TokenKind::Variant as u16,
            name_value(&format!("MaxHandSize::{variant}")),
        )));
        assert!(missing_program_tokens(&effect.program).is_empty());
    }
}

#[test]
fn a_token_copy_reaches_copy_and_exception_fact_rows_for_both_viewers() {
    let mut s = five_color_setup(&["Ran and Shaw", "Waterbending Lesson"]);
    for _ in 0..3 {
        let lesson = library_card(&s, 0, "Waterbending Lesson");
        move_card(&mut s, lesson, ZoneType::Graveyard);
    }
    cast(&mut s, "Ran and Shaw");
    settle(&mut s);
    let dragons = s.battlefield_permanents_named(0, "Ran and Shaw");
    let is_tok = |id: PermanentId| s.game().state[card_of(&s, id)].kind() == ObjectKind::Token;
    let token = *dragons.iter().find(|id| is_tok(**id)).unwrap();
    let source = *dragons.iter().find(|id| !is_tok(**id)).unwrap();
    let key = s.game().state[card_of(&s, source)].registry_key.0 as f32;
    for viewer in [0, 1] {
        let rows = facts_about(&s, viewer, object_index(&s, viewer, token));
        let copy = fact_row(&rows, FactKind::Copy, name_value("CopyEffect"));
        assert_eq!(
            copy[fact::SOURCE_DEFINITION],
            key + 1.0,
            "joined to the copied definition"
        );
        assert!(
            copy[fact::TIMESTAMP] > 0.0,
            "ordered by the copy's timestamp"
        );
        let exception = fact_row(
            &rows,
            FactKind::CopyException,
            name_value("Modification::Nonlegendary"),
        );
        assert_eq!(exception[fact::SOURCE_DEFINITION], key + 1.0);
        let original = facts_about(&s, viewer, object_index(&s, viewer, source));
        assert!(
            original
                .iter()
                .all(|row| row[fact::KIND] != FactKind::Copy as u8 as f32),
            "the original is not a copy"
        );
    }
}

#[test]
fn a_later_record_has_a_later_order_than_an_earlier_one() {
    let (mut s, ogre) = ogre_state();
    let affected = on_permanent(&s, ogre);
    apply(&mut s, affected, Modification::LoseAllAbilities);
    apply(
        &mut s,
        affected,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
    let order = |name: &str| effect_row(&s, 0, name).1[9];
    assert!(order("Modification::AddKeywords") > order("Modification::LoseAllAbilities"));
    assert!(
        permanent_value(&s, 0, ogre, permanent::TIMESTAMP)
            < order("Modification::LoseAllAbilities")
    );
    // CR 613.7: the later grant survives the earlier loss.
    assert!(
        managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
            .opponent_permanents[0]
            .keywords
            .has(Keyword::Flying)
    );
}

#[test]
fn transforms_and_scheduled_combat_restrictions_reach_policy_facts() {
    let mut s = five_color_setup(&["Aang, Swift Savior"]);
    let aang = s.force_permanent_on_battlefield(0, "Aang, Swift Savior");
    let baseline = encoded(&s, 0);
    s.game_mut()
        .transform_permanent(aang, TransformCause::Instruction);
    s.game_mut()
        .transform_permanent(aang, TransformCause::Instruction);
    let flipped = encoded(&s, 0);
    assert_ne!(
        baseline.rows("facts"),
        flipped.rows("facts"),
        "a round trip is visible"
    );
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(managym::flow::turn::AdditionalCombat {
            attackers: Some(CardPredicate::creature()),
            followed_by_main: false,
            after_main: false,
        });
    let scheduled = encoded(&s, 0);
    assert_ne!(flipped.rows("facts"), scheduled.rows("facts"));
    assert_ne!(flipped.rows("relations"), scheduled.rows("relations"));
    let before = Observation::for_player(s.game(), PlayerId(0));
    s.game_mut().state.turn.extra_turns = vec![
        managym::flow::turn::ExtraTurn::plain(PlayerId(0)),
        managym::flow::turn::ExtraTurn::plain(PlayerId(1)),
    ]
    .into();
    let order = encoded(&s, 0).cells("relations");
    s.game_mut().state.turn.extra_turns.make_mut().reverse();
    assert_ne!(
        order,
        encoded(&s, 0).cells("relations"),
        "same turn counts, different order"
    );
    assert!(before
        .continuation
        .iter()
        .any(|f| f.kind == 12 && f.attackers.is_some()));
}

#[test]
fn off_battlefield_cda_power_reaches_card_tensor_and_learning_tokens() {
    let mut s = five_color_setup(&["Suki, Kyoshi Warrior", "Gray Ogre"]);
    s.force_card_in_hand(0, "Suki, Kyoshi Warrior");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let suki = observation
        .agent_cards
        .iter()
        .find(|c| c.name == "Suki, Kyoshi Warrior" && c.zone == ZoneType::Hand)
        .unwrap();
    let row = listed_card_row(&observation, suki.id).unwrap();
    assert_eq!(row[8], 0.2);
    let tokens = tokens_of(&card_definition("Suki, Kyoshi Warrior"));
    assert!(tokens.contains(&(TokenKind::Variant, name_value("EffectValue::Objects"))));
}

#[test]
fn library_order_and_any_target_are_distinct_learning_rules() {
    let effect = |rest| {
        Effect::look_at_top(
            3,
            CardPredicate::default(),
            1,
            1,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            rest,
        )
    };
    assert_ne!(
        tokens_of(&spell(vec![effect(
            managym::state::ability::LibraryEnd::Bottom
        )])),
        tokens_of(&spell(vec![effect(
            managym::state::ability::LibraryEnd::BottomRandom
        )]))
    );
    let tokens = tokens_of(&card_definition("Lightning Strike"));
    assert!(tokens.contains(&(TokenKind::Structure, name_value("TargetSpec"))));
    assert!(tokens.contains(&(TokenKind::Field, name_value("players"))));
    assert!(tokens.contains(&(TokenKind::Variant, name_value("ZoneType::Battlefield"))));
}

#[test]
fn target_clause_fields_reach_the_learning_vocabulary() {
    let pack = default_content_pack();
    for (spec, field) in [
        (TargetSpec::player(), "players"),
        (TargetSpec::spell(), "zones"),
        (TargetSpec::creature_you_control(), "controlled_by"),
        (
            TargetSpec::permanent_you_own(CardPredicate::creature()),
            "owned_by",
        ),
        (TargetSpec::ability(), "abilities"),
        (
            TargetSpec::spell_or_ability_with_single_target(),
            "single_target",
        ),
        (TargetSpec::creature(), "predicate"),
        (TargetSpec::creature_or_spell(), "any_of"),
    ] {
        let tokens = rules_tokens_unchecked(&spec, pack).unwrap();
        let missing = missing_program_tokens(&tokens);
        assert!(missing.is_empty(), "{field}: {missing:?}");
        assert!(tokens.contains(&(TokenKind::Field as u16, name_value(field))));
    }
}

#[test]
fn object_clause_tokens_match_across_targets_choices_batches_and_copies() {
    use managym::state::card::EntryCopyScope;

    let pack = default_content_pack();
    let clause = ObjectClause::any_of(vec![
        ObjectClause::creature_opponent_controls(),
        ObjectClause::permanent_you_control(CardPredicate::card_type(CardType::Artifact)),
    ]);
    let expected = rules_tokens_unchecked(&clause, pack).unwrap();
    assert_eq!(
        expected.first(),
        Some(&(TokenKind::Structure as u16, name_value("ObjectClause")))
    );
    let selectors = [
        ObjectSelector::target(clause.clone().into()),
        ObjectSelector::chosen_matching(clause.clone()),
        ObjectSelector::each(clause.clone()),
    ];
    let copy = EntryCopyScope::This(clause);
    for tokens in selectors
        .iter()
        .map(|selector| rules_tokens_unchecked(selector, pack).unwrap())
        .chain([rules_tokens_unchecked(&copy, pack).unwrap()])
    {
        assert!(tokens
            .windows(expected.len())
            .any(|inner| inner == expected));
        assert!(missing_program_tokens(&tokens).is_empty());
    }
}

/// A random pick (Getaway Barrel, Curse-Marred Demon) and a random bottom
/// order are rules the policy reads, distinct from a chosen pick and order.
#[test]
fn random_selection_and_random_bottom_order_are_distinct_learning_rules() {
    use managym::state::ability::{LibraryEnd, ObjectSelector};
    let look = |rest| {
        Effect::look_at_top(
            3,
            CardPredicate::default(),
            0,
            1,
            Effect::move_to(
                ObjectSelector::Selected,
                managym::state::zone::ZoneType::Hand,
            ),
            rest,
        )
    };
    assert_ne!(
        tokens_of(&spell(vec![look(LibraryEnd::Bottom)])),
        tokens_of(&spell(vec![look(LibraryEnd::BottomRandom)]))
    );
    let mut random = look(LibraryEnd::Bottom);
    if let Effect::SelectObjects { random: flag, .. } = &mut random {
        *flag = true;
    }
    assert_ne!(
        tokens_of(&spell(vec![look(LibraryEnd::Bottom)])),
        tokens_of(&spell(vec![random]))
    );
    let barrel = tokens_of(&card_definition("Getaway Barrel"));
    assert!(barrel.contains(&(TokenKind::Field, name_value("random"))));
    assert!(barrel.contains(&(TokenKind::Variant, name_value("LibraryEnd::BottomRandom"))));
}

/// Secret of Bloodbending's scheduled/active authority is public state;
/// the paid and unpaid durations have distinct rule tokens and tensor rows.
#[test]
fn secret_of_bloodbending_control_reaches_tokens_and_native_policy_relations() {
    use managym::flow::turn::PlayerControl;
    use managym::state::ability::PlayerControlDuration;
    let mut s = five_color_setup(&["Secret of Bloodbending"]);
    let baseline = encoded(&s, 0);
    s.game_mut().state.turn.player_controls.push(PlayerControl {
        player: PlayerId(1),
        controller: PlayerId(0),
        duration: PlayerControlDuration::NextCombat,
        active: false,
    });
    let pending = encoded(&s, 0);
    assert_ne!(pending.rows("relations"), baseline.rows("relations"));
    s.game_mut().state.turn.player_controls.make_mut()[0].duration =
        PlayerControlDuration::NextTurn;
    let whole_turn = encoded(&s, 0);
    assert_ne!(pending.rows("relations"), whole_turn.rows("relations"));
    s.game_mut().state.turn.player_controls.make_mut()[0].active = true;
    let active = encoded(&s, 0);
    assert_ne!(active.rows("relations"), whole_turn.rows("relations"));
    let headers: Vec<_> = active
        .rows("relations")
        .into_iter()
        .filter(|r| r[0] == 1.0 && r[3] == 13.0)
        .collect();
    assert_eq!(headers.len(), 1);
    assert_eq!(
        (headers[0][4], headers[0][7], headers[0][28]),
        (1.0, 2.0, 2.0)
    );
    assert!(active
        .rows("relations")
        .into_iter()
        .any(|r| r[0] == 3.0 && r[3] == 13.0 && r[25] == 2.0));
    let tokens = tokens_of(&card_definition("Secret of Bloodbending"));
    for variant in [
        "Effect::ControlPlayer",
        "PlayerControlDuration::NextCombat",
        "PlayerControlDuration::NextTurn",
    ] {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
}

#[test]
fn delayed_lifetime_reaches_tokens_and_relation_rows_independently() {
    for frequency in [DelayedFrequency::Once, DelayedFrequency::EachMatch] {
        for expiry in [
            DelayedExpiry::ThisTurn,
            DelayedExpiry::UntilYourNextTurn,
            DelayedExpiry::Never,
        ] {
            let tokens = tokens_of(&spell(vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::Upkeep,
                    Actor::AnyPlayer,
                ))),
                frequency,
                expiry,
                remember: None,
                program: vec![Effect::gain_life(1)].into(),
            }]));
            assert!(tokens.contains(&(
                TokenKind::Variant,
                name_value(match frequency {
                    DelayedFrequency::Once => "DelayedFrequency::Once",
                    DelayedFrequency::EachMatch => "DelayedFrequency::EachMatch",
                })
            )));
            assert!(tokens.contains(&(
                TokenKind::Variant,
                name_value(match expiry {
                    DelayedExpiry::ThisTurn => "DelayedExpiry::ThisTurn",
                    DelayedExpiry::UntilYourNextTurn => "DelayedExpiry::UntilYourNextTurn",
                    DelayedExpiry::Never => "DelayedExpiry::Never",
                })
            )));
            let code = if frequency == DelayedFrequency::Once {
                1
            } else {
                2
            };
            let frame = ContinuationFrame {
                kind: 10,
                decision: 6,
                delayed_frequency: Some(code),
                this_turn: expiry == DelayedExpiry::ThisTurn,
                until_next_turn: expiry == DelayedExpiry::UntilYourNextTurn,
                ..Default::default()
            };
            let rows = managym::agent::continuation::encode_rows(&[frame], 0, &Default::default())
                .unwrap();
            assert_eq!(rows[0][28], 6, "event code stays on header");
            assert_eq!(rows[1][0], 9);
            assert_eq!(rows[1][28], i64::from(code));
            assert_eq!(
                rows[1][relation::THIS_TURN],
                i64::from(expiry == DelayedExpiry::ThisTurn)
            );
            assert_eq!(
                rows[1][relation::UNTIL_NEXT_TURN],
                i64::from(expiry == DelayedExpiry::UntilYourNextTurn)
            );
        }
    }
}

/// Replacement definitions reach the same catalog as spell programs; these
/// two cards differ in both causal applicability and transformation, not text.
#[test]
fn counter_and_creation_replacements_reach_learning_tokens() {
    let doubling = tokens_of(&card_definition("Doubling Season"));
    let caradora = tokens_of(&card_definition("Caradora, Heart of Alacria"));
    for variant in [
        "ReplacementEffect::ModifyCounters",
        "ReplacementEffect::MultiplyTokens",
    ] {
        assert!(doubling.contains(&(TokenKind::Variant, name_value(variant))));
    }
    assert!(caradora.contains(&(
        TokenKind::Variant,
        name_value("ReplacementEffect::ModifyCounters")
    )));
    assert!(tokens_of(&card_definition("Nyxbloom Ancient")).contains(&(
        TokenKind::Variant,
        name_value("ReplacementEffect::MultiplyTappedMana")
    )));
    assert!(caradora.contains(&(TokenKind::Text, name_value("Vehicle"))));
    let mut definition = card_definition("Doubling Season");
    let managym::state::card::ReplacementEffect::ModifyCounters { effects_only, .. } =
        Arc::make_mut(&mut definition.printed)
            .replacement_effects
            .get_mut(1)
            .unwrap()
    else {
        panic!("counter rule")
    };
    *effects_only = false;
    assert_ne!(doubling, tokens_of(&definition));
}

#[test]
fn merchant_counted_tap_cost_reaches_learning_tokens() {
    let definition = managym_cards::catalog()
        .iter()
        .find(|object| object.name == "The Cabbage Merchant")
        .unwrap();
    let tokens = tokens_of(&ObjectDefinition::card(definition));
    let cost = tokens
        .iter()
        .position(|token| *token == (TokenKind::Structure, name_value("TapCost")))
        .unwrap();
    let count = tokens[cost..]
        .iter()
        .position(|token| *token == (TokenKind::Field, name_value("count")))
        .unwrap()
        + cost;
    assert_eq!(tokens[count + 1], (TokenKind::Integer, 2));
    assert!(tokens[cost..count].contains(&(TokenKind::Text, name_value("Food"))));
}

#[test]
fn turn_state_records_life_spells_graveyard_entries_and_restricted_mana() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::card_of,
        play::{cast, settle},
    };
    let encoded = |s: &Scenario| {
        InputRows::read(
            &Observation::for_player(s.game(), PlayerId(0)),
            &ObservationEncoderConfig::default(),
        )
        .unwrap()
    };

    // Life and spells are counted per seat.
    let mut s = five_color_setup(&["Bloodchief Ascension", "Lightning Strike"]);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Bloodchief Ascension");
    let row = encoded(&s).cells("player_turn_state");
    assert_eq!(row[turn_state::LIFE_LOST], 0.0);
    assert_eq!(row[TURN_STATE_DIM + turn_state::LIFE_LOST], 3.0 / 20.0);
    assert_eq!(row[turn_state::SPELLS_CAST], 0.1);
    assert_eq!(row[TURN_STATE_DIM + turn_state::SPELLS_CAST], 0.0);

    // A graveyard card put there from the battlefield, read by Brought Back
    // in the viewer's hand.
    let mut s = five_color_setup(&["Brought Back", "Gray Ogre", "Lightning Strike"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    force_new_card_in_hand(&mut s, 0, "Brought Back");
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let slot = observation
        .agent_cards
        .iter()
        .position(|object| object.id == current_object(&s, ogre_card).id.0 as i32)
        .expect("graveyard row");
    let objects = encoded(&s).cells("card_turn_state");
    assert_eq!(objects[slot], 1.0);
    assert_eq!(objects.iter().sum::<f32>(), 1.0);

    // Powerstone mana in a pool (its production is exercised by the
    // castability test in `tests/cards/bro.rs`).
    let mut s = five_color_setup(&["Gray Ogre"]);
    s.game_mut().state.players[0].mana_pool = managym::state::mana::Mana::restricted_to(
        managym::state::mana::ManaRestriction::ExceptNonartifactSpells,
        [0, 0, 0, 0, 0, 1],
    )
    .into();
    let row = encoded(&s).cells("player_turn_state");
    assert_eq!(row[turn_state::NONARTIFACT_MANA_COLORLESS], 0.1);
}

#[test]
fn release_and_lita_tokens_preserve_identity_and_expose_their_rules() {
    let pack = default_content_pack();
    let plain = pack
        .definition(pack.token_id("token.plain_spirit").unwrap())
        .unwrap();
    let tla = pack
        .definition(pack.token_id("token.spirit").unwrap())
        .unwrap();
    assert_ne!(tokens_of(plain), tokens_of(tla));
    let zeppelin = pack
        .definition(pack.token_id("token.zeppelin").unwrap())
        .unwrap();
    assert!(tokens_of(zeppelin).contains(&(TokenKind::Variant, name_value("Keyword::flying"))));
    for variant in ["PaymentCost::TapPower", "Toward::Crew"] {
        assert!(
            tokens_of(zeppelin).contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }

    let release = pack
        .definition(pack.definition_id("Release to Memory").unwrap())
        .unwrap();
    let rules = tokens_of(release);
    for variant in [
        "EffectValue::Objects",
        "ObjectSelector::Moved",
        "CardType::Creature",
    ] {
        assert!(
            rules.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
    assert!(rules.contains(&(TokenKind::Field, name_value("predicate"))));

    let (mut game, _) = ogre_game();
    let plain_id = game.create_token(plain.key, PlayerId(0)).unwrap();
    let tla_id = game.create_token(tla.key, PlayerId(0)).unwrap();
    let vehicle = game.create_token(zeppelin.key, PlayerId(0)).unwrap();
    let (observation, encoded) = observe(&game, 0);
    let plain_row = battlefield_row(&game, &observation, &encoded, plain_id);
    let tla_row = battlefield_row(&game, &observation, &encoded, tla_id);
    // Shared printed names still bind distinct catalog rows and programs.
    let definition = |permanent| {
        let slot = permanent_slot(&game, &observation, permanent);
        encoded.row("agent_permanents", slot)[permanent::DEFINITION]
    };
    assert_ne!(definition(plain_id), definition(tla_id));
    assert_eq!(plain_row[permanent::FLYING], 0.0);
    assert_eq!(tla_row[permanent::FLYING], 0.0);
    let vehicle_row = battlefield_row(&game, &observation, &encoded, vehicle);
    assert_eq!(vehicle_row[permanent::FLYING], 1.0);
    assert_eq!(vehicle_row[permanent::IS_CREATURE], 0.0);
    assert_eq!(vehicle_row[permanent::IS_ARTIFACT], 1.0);
    assert_eq!(vehicle_row[permanent::POWER], 0.5);
    assert_eq!(vehicle_row[permanent::TOUGHNESS], 0.5);
}

#[test]
fn pooled_mana_expiry_preserves_totals_beyond_one_class_capacity() {
    let mut s = five_color_setup(&["Animal Attendant"]);
    s.set_player_mana_pool(0, "255");
    s.game_mut().state.players[0].mana_pool.add(
        &managym::state::mana::Mana::parse("1")
            .with_expiry(managym::state::mana::ManaExpiry::EndOfCombat),
        None,
    );
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        let player = if viewer == 0 {
            &observation.agent
        } else {
            &observation.opponent
        };
        assert_eq!(player.mana[5], 256);
        assert_eq!(player.combat_mana, 1);
        assert_eq!(player.pooled_mana_classes.len(), 1);
        assert!(player.pooled_mana_classes[0].combat);
        assert_eq!(player.pooled_mana_classes[0].expiry, "end_of_combat");
        assert_eq!(player.pooled_mana_classes[0].mana[5], 1);
        let class = &player.pooled_mana_classes[0];
        assert_eq!(class.effect, None);
        assert_eq!(class.restriction, None);
        let serialized = serde_json::to_value(class).unwrap();
        assert!(serialized.get("effect").is_none());
        assert!(serialized.get("restriction").is_none());
        assert_eq!(
            serde_json::from_value::<managym::agent::observation::PooledManaClassData>(serialized)
                .unwrap(),
            *class
        );
        encoded_default(&observation);
    }
}

#[test]
fn library_knowledge_positions_reach_their_named_rows() {
    let mut s = five_color_setup(&["Hakoda, Selfless Commander"]);
    s.force_permanent_on_battlefield(0, "Hakoda, Selfless Commander");
    s.game_mut().scenario_refresh_priority().unwrap();
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let definition = observation.agent.known_library[&0];
    let encoded = InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    assert_eq!(
        encoded.rows("known_library"),
        [&[(definition + 1) as f32, 1.0][..]]
    );
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(other.opponent.known_library.is_empty());
}

#[test]
fn lunar_insight_catalog_tokens_describe_its_draw_amount() {
    let tokens = tokens_of(&card_definition("Lunar Insight"));
    for variant in [
        "Effect::DrawCards",
        "EffectValue::Property",
        "ObjectProperty::ManaValue",
        "Aggregate::Distinct",
        "ObjectSelector::Each",
        "CardType::Land",
    ] {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
    assert!(tokens.contains(&(TokenKind::Field, name_value("none_of"))));
}

#[test]
fn felling_blow_catalog_tokens_describe_both_instructions() {
    let tokens = tokens_of(&card_definition("Felling Blow"));
    for variant in ["Effect::PutCounters", "Effect::DealDamage"] {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
}

#[test]
fn drake_hatcher_catalog_tokens_bind_damage_and_price_the_drake() {
    let tokens = tokens_of(&card_definition("Drake Hatcher"));
    for variant in [
        "EffectValue::TriggeringAmount",
        "Effect::PutCounters",
        "Effect::CreateToken",
    ] {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
    assert!(tokens.contains(&(
        TokenKind::Variant,
        name_value("PaymentCost::RemoveCounters")
    )));
}

#[test]
fn self_entry_adds_to_the_learning_tokens_for_another_nontoken_cat() {
    let another = TriggerSubject::another_you_control(
        CardPredicate::subtype("Cat").and_not(CardPredicate::token()),
    );
    let encode = |subject| {
        tokens_of(&ObjectDefinition::face(PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.cat_1_1_w", 1)].into(),
            }],
            ..Default::default()
        }))
    };
    assert_ne!(
        encode(another.clone()),
        encode(TriggerSubject::ThisOr(Box::new(another)))
    );
}

#[test]
fn every_static_and_cost_variant_covers_the_cost_modification_parts() {
    let witnesses: &[(&str, &[&str])] = &[
        ("Allies at Last", &["CostSubject::This"]),
        (
            "Aang, Master of Elements",
            &[
                "CostSubject::Spells",
                "CastOrigin::Any",
                "CostChange::Reduce",
                "ManaAmount::Mana",
            ],
        ),
        (
            "Bilbo, Thief in the Night",
            &["CastOrigin::OutsideHand", "ManaAmount::Generic"],
        ),
        ("Training Grounds", &["CostSubject::Activated"]),
        ("Firion, Wild Rose Warrior", &["CostSubject::ThisActivated"]),
        ("Dwarven Mauler", &["CostTarget::This"]),
        ("Warrior's Blades", &["CostTarget::Matching"]),
        ("Thalia, the Survivor", &["CostChange::Increase"]),
        (
            "Kíli the Resourceful",
            &["CostChange::Alternative", "TurnCount::EquipActivations"],
        ),
        ("Carth the Lion", &["CostChange::Loyalty"]),
    ];
    for (card, expected) in witnesses {
        let tokens = tokens_of(&card_definition(card));
        for name in *expected {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(name))),
                "{card} lacks {name}"
            );
        }
        assert!(
            tokens.contains(&(TokenKind::Structure, name_value("CostModification"))),
            "{card}"
        );
    }
}

#[test]
fn player_control_card_costs_and_trigger_threshold_reach_learning_tokens() {
    let bracelet = tokens_of(&card_definition("The Dominion Bracelet"));
    assert!(bracelet.contains(&(TokenKind::Field, name_value("cost_modifications"))));
    for variant in [
        "CostSubject::This",
        "CostChange::Reduce",
        "ManaAmount::Generic",
        "ObjectProperty::Power",
        "PaymentCost::Object",
        "ObjectSelector::Grantor",
        "How::Exiled",
    ] {
        assert!(
            bracelet.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
    let cube = tokens_of(&card_definition("Construct a Cosmic Cube"));
    assert!(cube.contains(&(
        TokenKind::Variant,
        name_value("TriggerCondition::NthCounter")
    )));
    assert!(cube.contains(&(TokenKind::Variant, name_value("Effect::WhenYouDo"))));
}

#[test]
fn mazes_end_exposes_its_distinct_name_threshold_and_win_instruction() {
    let maze = tokens_of(&card_definition("Maze's End"));
    let passage = tokens_of(&card_definition("Fabled Passage"));
    let condition = (
        TokenKind::Variant,
        name_value("Condition::ControlsDistinctNamesAtLeast"),
    );
    let threshold = [
        condition,
        (TokenKind::Field, name_value("count")),
        (TokenKind::Integer, 10),
    ];
    assert!(maze
        .windows(threshold.len())
        .any(|tokens| tokens == threshold));
    assert!(!passage.contains(&condition));
    assert!(maze.contains(&(TokenKind::Variant, name_value("Effect::WinGame"))));
}

#[test]
fn power_batch_catalog_tokens_distinguish_source_target_and_total() {
    for (name, selector) in [
        ("Halana and Alena, Partners", "ObjectSelector::This"),
        ("Surrak, the Hunt Caller", "ObjectSelector::Each"),
        ("Bulk Up", "ObjectSelector::Target"),
    ] {
        let tokens = tokens_of(&card_definition(name));
        for variant in [
            selector,
            "EffectValue::Property",
            "ObjectProperty::Power",
            "Aggregate::Sum",
        ] {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(variant))),
                "{name}: {variant}"
            );
        }
    }
}

#[test]
fn counter_costs_state_and_untap_triggers_and_counter_counts_reach_the_tokens() {
    let tome = tokens_of(&card_definition("Mazemind Tome"));
    let amulet = tokens_of(&card_definition("Ravenous Amulet"));
    assert!(tome.contains(&(TokenKind::Variant, name_value("PaymentCost::AddCounters"))));
    assert!(tome.contains(&(TokenKind::Variant, name_value("TriggerCondition::State"))));
    assert!(tome.contains(&(TokenKind::Variant, name_value("Condition::Compare"))));
    assert!(amulet.contains(&(TokenKind::Variant, name_value("ObjectProperty::Counters"))));
    let pole = tokens_of(&card_definition("Fishing Pole"));
    for variant in [
        "PaymentCost::Object",
        "ObjectSelector::Grantor",
        "How::Tapped",
        "TriggerCondition::BecomesUntapped",
        "TriggerSubject::Attached",
    ] {
        assert!(
            pole.contains(&(TokenKind::Variant, name_value(variant))),
            "{variant}"
        );
    }
    for (tokens, kind) in [
        (&tome, "CounterKind::page"),
        (&amulet, "CounterKind::soul"),
        (&pole, "CounterKind::bait"),
    ] {
        assert!(
            tokens.contains(&(TokenKind::Variant, name_value(kind))),
            "{kind}"
        );
    }
}

/// A 17/3 trampling War Mammoth blocked by Llanowar Elves, paused on the
/// first combat damage assignment (1 through 17 to the Elves).
fn trample_assignment() -> (Scenario, PermanentId, PermanentId) {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("War Mammoth", 16)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        70213,
    );
    let mammoth = s.force_permanent_on_battlefield(0, "War Mammoth");
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    clear_summoning_sickness(&mut s, mammoth);
    until_end_of_turn(&mut s, mammoth, Modification::pump(14, 0));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    pass_until(&mut s, ActionSpaceKind::Modal);
    (s, mammoth, elves)
}

/// Combat damage is an announced amount: each offer writes its number in
/// `has_x`/`x`, so 15 and 16 stay distinct where the mode index saturates,
/// keeps its "assigns" wording, and focuses the attacker and the blocker.
#[test]
fn combat_damage_amounts_carry_their_value_and_focus_attacker_and_blocker() {
    let (s, mammoth, elves) = trample_assignment();
    let observation = Observation::for_player(s.game(), PlayerId(0));
    let offers = &observation.action_space.actions;
    assert_eq!(offers.len(), 17);
    let rows = encoded(&s, 0);
    let combatants = [mammoth, elves];
    let public_ids =
        combatants.map(|id| s.game().state.permanents[id].as_ref().unwrap().id.0 as i32);
    let focus_rows = combatants.map(|id| object_index(&s, 0, id) as f32);
    for (index, offer) in offers.iter().enumerate() {
        let amount = index + 1;
        assert!(offer.announces_x);
        assert_eq!(offer.mode_index, Some(amount));
        assert_eq!(
            offer.description,
            Some(format!(
                "War Mammoth assigns {amount} to Llanowar Elves, {} to defending player",
                17 - amount
            ))
        );
        let row = rows.row("actions", index);
        assert_eq!(row[action::HAS_X], 1.0);
        assert_eq!(row[action::X], amount as f32 / 10.0);
        assert_eq!(offer.focus, public_ids);
        assert_eq!(rows.row("action_focus", index)[..2], focus_rows);
    }
}

/// The attacker, blocker and assigned damage are public battlefield state, so
/// a defender's possible world keeps the attacker's pending assignment.
#[test]
fn a_possible_world_keeps_a_pending_combat_damage_assignment() {
    use managym::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    let (s, ..) = trample_assignment();
    let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(1));
    assert!(!space.worlds().is_empty());
    let expected = Observation::for_player(s.game(), PlayerId(0)).action_space;
    for index in 0..space.worlds().len().min(4) {
        let branch = space
            .materialize_index(
                s.game(),
                index,
                17,
                MaterializeMode::RefreshOpponentCommitment,
            )
            .expect("an assignment is a supported acting prompt");
        assert_eq!(
            branch.action_space().unwrap().actions,
            s.game().action_space().unwrap().actions
        );
        assert_eq!(
            Observation::for_player(&branch, PlayerId(0)).action_space,
            expected
        );
    }
}

#[test]
fn foundations_piles_and_target_divisions_are_in_the_card_programs() {
    for (name, kind) in [
        ("Curator of Destinies", "Effect::SeparatePiles"),
        ("Biogenic Upgrade", "EffectValue::TargetDivision"),
    ] {
        assert!(tokens_of(&card_definition(name)).contains(&(TokenKind::Variant, name_value(kind))));
    }
    assert!(tokens_of(&card_definition("Biogenic Upgrade"))
        .contains(&(TokenKind::Field, name_value("division"))));
}

#[test]
fn daybound_and_nightbound_are_keyword_facts_for_both_viewers() {
    let mut s = five_color_setup(&["Fearful Villager"]);
    let villager = s.force_permanent_on_battlefield(0, "Fearful Villager");
    for viewer in [0, 1] {
        let rows = facts_about(&s, viewer, object_index(&s, viewer, villager));
        fact_row(&rows, FactKind::Keyword, name_value("daybound"));
    }
    s.game_mut().scenario_set_day_night(DayNight::Night);
    for viewer in [0, 1] {
        let rows = facts_about(&s, viewer, object_index(&s, viewer, villager));
        fact_row(&rows, FactKind::Keyword, name_value("nightbound"));
        let encoded = encoded(&s, viewer);
        for row in ["agent_player", "opponent_player"] {
            let player = encoded.row(row, 0);
            assert_eq!(
                (player[player::IS_DAY], player[player::IS_NIGHT]),
                (0.0, 1.0)
            );
        }
    }
}

#[test]
fn changeling_is_a_keyword_fact_for_both_viewers() {
    let mut s = five_color_setup(&["Taurean Mauler"]);
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    for viewer in [0, 1] {
        let rows = facts_about(&s, viewer, object_index(&s, viewer, mauler));
        fact_row(&rows, FactKind::Keyword, name_value("changeling"));
    }
}

#[test]
fn shroud_is_a_keyword_fact_and_learning_token_for_both_viewers() {
    let (mut s, ogre) = ogre_state();
    let affected = on_permanent(&s, ogre);
    apply(
        &mut s,
        affected,
        Modification::AddKeywords(Keywords::of(&[Keyword::Shroud])),
    );
    for viewer in [0, 1] {
        let rows = facts_about(&s, viewer, object_index(&s, viewer, ogre));
        let row = fact_row(&rows, FactKind::Keyword, name_value("shroud"));
        assert_eq!(row[fact::VALUE], 1.0);
        effect_row(&s, viewer, "Modification::AddKeywords");
    }
    let shrouded = ObjectDefinition::face(PrintedCharacteristics {
        name: "Gray Ogre".into(),
        keywords: Keywords::of(&[Keyword::Shroud]),
        ..Default::default()
    });
    assert!(tokens_of(&shrouded).contains(&(TokenKind::Variant, name_value("Keyword::shroud"))));
}

#[test]
fn counted_bonuses_read_counters_on_the_source() {
    let mut s = five_color_setup(&["Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let recipient = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, source);
    let bonus = ObjectSelector::This.property(
        ObjectProperty::Counters(CounterKind::Charge),
        Aggregate::Sum,
    );
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::other_you_control(CardPredicate::creature()),
            None,
            vec![Modification::ModifyPt {
                power: bonus.clone(),
                toughness: bonus,
            }],
        ));
    crate::support::game::set_counters(&mut s, recipient, CounterKind::Charge, 5);
    assert_eq!(s.game().characteristics(recipient).pt(), (2, 2));
    crate::support::game::set_counters(&mut s, source, CounterKind::Charge, 2);
    for viewer in [0, 1] {
        assert_eq!(
            permanent_value(&s, viewer, recipient, permanent::POWER),
            0.4
        );
        assert_eq!(
            permanent_value(&s, viewer, recipient, permanent::TOUGHNESS),
            0.4
        );
    }
}

#[test]
fn graveyard_replacements_encode_the_mover_destination_and_reveal_instruction() {
    for (name, mover, redirect) in [
        ("Progenitus", "This", "OwnerLibrary"),
        ("Darksteel Colossus", "This", "OwnerLibrary"),
        ("Gravebane Zombie", "ThisPermanent", "OwnerLibrary"),
        ("Dryad Militant", "Matching", "Exile"),
        ("Necrodominance", "Matching", "Exile"),
    ] {
        let tokens = tokens_of(&card_definition(name));
        for variant in [
            "ReplacementEffect::GraveyardInstead".to_owned(),
            format!("GraveyardMover::{mover}"),
            format!("ReplacementZone::{redirect}"),
        ] {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(&variant))),
                "{name}: {variant}"
            );
        }
        if redirect == "OwnerLibrary" {
            assert!(tokens.contains(&(TokenKind::Field, name_value("reveal"))));
        }
        if mover == "Matching" {
            let includes_tokens =
                tokens.contains(&(TokenKind::Field, name_value("include_tokens")));
            assert_eq!(includes_tokens, name == "Necrodominance", "{name}");
        }
    }
}

#[test]
fn entry_scopes_encode_whose_permanents_enter_tapped() {
    for (name, scope) in [
        ("Orb of Dreams", "Matching"),
        ("Authority of the Consuls", "Matching"),
        ("Radiant Restraints", "EnchantedPlayer"),
        ("Zhao, the Moon Slayer", "Matching"),
    ] {
        let tokens = tokens_of(&card_definition(name));
        for variant in [
            "ReplacementEffect::EntersTapped".to_owned(),
            format!("EntryScope::{scope}"),
        ] {
            assert!(
                tokens.contains(&(TokenKind::Variant, name_value(&variant))),
                "{name}: {variant}"
            );
        }
    }
}

#[test]
fn foundations_replacement_programs_identify_their_subject_and_amount() {
    for (name, variants) in [
        (
            "Wilt-Leaf Liege",
            &["ReplacementEffect::DiscardedInstead"][..],
        ),
        (
            "Eruth, Tormented Prophet",
            &["ReplacementEffect::DrawInstead", "Effect::GrantPlay"][..],
        ),
        (
            "Kaya, Geist Hunter",
            &["ReplacementEffect::MultiplyTokens"][..],
        ),
        (
            "Myojin of Night's Reach",
            &["Condition::CastFrom", "Effect::DiscardHand"][..],
        ),
        (
            "Giada, Font of Hope",
            &[
                "EntryScope::Matching",
                "EffectValue::Objects",
                "ObjectSelector::Each",
            ][..],
        ),
        (
            "Prime Speaker Zegana",
            &[
                "EffectValue::Property",
                "ObjectProperty::Power",
                "Aggregate::Max",
                "ObjectSelector::Each",
            ][..],
        ),
        (
            "Banner of Kinship",
            &[
                "ReplacementEffect::AsEntersChoose",
                "EntryChoiceKind::CreatureType",
            ][..],
        ),
        ("Wildwood Scourge", &["EffectValue::X"][..]),
        (
            "Necrodominance",
            &[
                "ReplacementEffect::Skip",
                "StaticAbility::PlayerHas",
                "Modification::MaxHandSize",
                "MaxHandSize::Set",
                "Effect::ChooseValue",
                "EntryChoiceKind::LifeToPay",
                "EffectValue::ChosenNumber",
            ][..],
        ),
        (
            "Angel of Vitality",
            &["ReplacementEffect::ModifyLifeGain"][..],
        ),
        ("Crystal Barricade", &["DamageTransform::PreventAll"][..]),
        (
            "Magma Pummeler",
            &["DamageTransform::PreventAndRemoveCounters"][..],
        ),
        ("Angel's Grace", &["Modification::DamageLifeFloor"][..]),
        (
            "Deflecting Palm",
            &[
                "Effect::ChooseDamageSource",
                "DamageSource::Selected",
                "DamageTransform::PreventNext",
            ][..],
        ),
        (
            "Library of Leng",
            &["ReplacementEffect::DiscardedInstead"][..],
        ),
        ("Pongify", &["Effect::Destroy", "Effect::CreateToken"][..]),
    ] {
        let program = tokens_of(&card_definition(name));
        for variant in variants {
            assert!(
                program.contains(&(TokenKind::Variant, name_value(variant))),
                "{name}: {variant}"
            );
        }
    }
}

/// A kicker paid by returning a land is part of the card's learning tokens
/// (not only a mana kicker), and the PayOrNot offer reaches the action rows.
#[test]
fn a_return_to_hand_kicker_reaches_the_learning_tokens_and_the_offer() {
    let card = card_definition("Chocobo Kick");
    let mut stripped = card.clone();
    Arc::make_mut(&mut stripped.printed)
        .additional_costs
        .clear();
    assert_ne!(tokens_of(&card), tokens_of(&stripped));

    let mut s = five_color_unfunded_setup(&[
        "Chocobo Kick",
        "Forest",
        "Mountain",
        "Hill Giant",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let kick = force_new_card_in_hand(&mut s, 0, "Chocobo Kick");
    cast_card(&mut s, kick);
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(observation.action_space.actions.len(), 2);
    assert_eq!(encoded(&s, 0).count("actions"), 2);
}

/// A Tiered spell's tier prices reach the learning tokens: removing them
/// changes the definition's tokens.
#[test]
fn tiered_prices_reach_the_learning_tokens() {
    let card = card_definition("Fire Magic");
    let mut stripped = card.clone();
    let printed = Arc::make_mut(&mut stripped.printed);
    let Program::Modes(rule) = &mut printed.spell_effects else {
        panic!("a Tiered spell has modes");
    };
    rule.costs.clear();
    assert_ne!(tokens_of(&card), tokens_of(&stripped));
}

#[test]
fn moment_of_reckoning_reoffers_the_same_mode_under_trivial_skipping() {
    use crate::support::game::response_priority_setup;

    let mut s = response_priority_setup(&["Moment of Reckoning", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3WWBB");
    cast(&mut s, "Moment of Reckoning");
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let observed = Observation::for_player(s.game(), PlayerId(0)).action_space;
    assert_eq!(
        observed
            .actions
            .iter()
            .map(|a| a.mode_index)
            .collect::<Vec<_>>(),
        [Some(0), None],
        "the viewer can repeat the selected mode or finish"
    );
    s.assert_exact_restore(|s| choose_mode(s, 0));
}

/// A player's granted protection reads as the same program a permanent's
/// does, described by its holder.
#[test]
fn player_protection_records_share_the_permanent_grants_program() {
    let observed = |quality| {
        let mut s = five_color_setup(&["Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let grant = protection(quality);
        apply(&mut s, Affected::Player(PlayerId(0)), grant.clone());
        let permanent = on_permanent(&s, ogre);
        apply(&mut s, permanent, grant);
        let observation = Observation::for_player(s.game(), PlayerId(0));
        let player = observation.agent.effects[0].clone();
        let granted = observation
            .agent_permanents
            .iter()
            .find_map(|permanent| permanent.effects.first())
            .expect("the permanent's grant")
            .clone();
        assert_eq!(player.modification, "GrantStatic");
        assert_eq!(player.program, granted.program);
        (player.program, player.description.unwrap())
    };
    let (everything, everything_text) = observed(SourceQuality::Everything);
    let (opponents, opponents_text) = observed(SourceQuality::Opponents);
    assert_ne!(everything, opponents);
    assert_eq!(everything_text, "You: protection from everything");
    assert_eq!(opponents_text, "You: protection from each opponent");
}
