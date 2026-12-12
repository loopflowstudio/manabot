//! Human descriptions derived from the same ability/effect definitions that resolve.
//! Offers, public stack inspection and text capture share this projection. It never
//! evaluates hidden state or predicts an outcome; unbound quantities remain symbolic.
use crate::state::ability::{Program, TriggerCarrier, TriggerRuleBody};
use crate::state::permission::{LeaveStack, PlayCost, PlayDuration, PlayKeyword};

use crate::cards::content_pack::default_content_pack;
use crate::state::ability::{Modes, WhenKicked, SELECT_EXACTLY_MAX};
use crate::state::payment::Toward;
use crate::state::{
    ability::{
        Ability, Actor, Aggregate, ArithmeticOp, AttachHost, AttackSize, BoundController, CastFrom,
        CastManaValue, CastWindow, CompareOp, Condition, CopyTargets, DamageKind,
        DamageRecipientFilter, DayNight, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
        EffectValue, EntersUnder, EntryCounters, Except, ExileStop, ExileViewer, HistoryTurn,
        KeywordAction, LibraryEnd, LinkedChooser, LinkedExile, ManaTypeSource, ObjectClause,
        ObjectProperty, ObjectSelector, PaymentCost, Per, PlayerQuantity, PlayerSelector,
        SpellTargetFilter, SpellTargetQuantifier, StackAbilityKind, TargetRequirement, TargetSpec,
        TargetsTogether, TriggerCondition, TriggerRule, TriggerSubject, TurnCount, TurnOccurrence,
        TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, BlockRestriction,
        CardType, DamageRecipient, DamageSource, DamageTransform, Keyword, Keywords, NameFilter,
        ReplacementEffect, ReplacementZone, Restriction, Skipped, SourceQuality, StateBasedAction,
        StaticAbility, StaticRestriction, StaticScope, ValueChoiceKind,
    },
    cost_modification::{
        CastOrigin, CostChange, CostModification, CostSubject, CostTarget, ManaAmount,
    },
    effect::{CopyException, EffectDuration, MaxHandSize, Modification},
    mana::{Color, Mana, ManaCost, ManaSpending, SpendEffect},
    payment::How,
    permanent::CounterKind,
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

mod static_ability;
pub(crate) use static_ability::{
    landwalk_description, play_terms_description, static_ability_description, ward_description,
};

/// Bindings available when describing a particular occurrence of a trigger.
#[derive(Clone, Copy)]
struct TriggerText<'a> {
    noun: &'static str,
    amount: i32,
    /// The event counted something other than damage or life lost, so an
    /// unbound triggering amount reads "that many".
    amount_counted: bool,
    x: Option<(&'static str, i32)>,
    /// Bit `n` set: target clause `n` may choose more than one player, so
    /// `PlayerSelector::TargetClause(n)` reads "each target player".
    multi_player_clauses: u64,
    /// The spec a back-reference such as `ObjectSelector::Target(None)` reads.
    active_target: Option<&'a TargetSpec>,
}

impl TriggerText<'_> {
    fn symbolic(noun: &'static str) -> Self {
        Self {
            noun,
            amount: 0,
            amount_counted: false,
            x: None,
            multi_player_clauses: 0,
            active_target: None,
        }
    }

    /// "target creature", whether this use declares it or refers back to it.
    fn chosen(self, declared: &Option<Box<TargetSpec>>) -> Option<String> {
        declared
            .as_deref()
            .or(self.active_target)
            .map(target_description)
    }

    /// The symbolic context for an instruction's amount, which reads the
    /// enclosing targeting clause and nothing else of the trigger.
    fn targeting_only(self) -> Self {
        TriggerText {
            active_target: self.active_target,
            ..TriggerText::symbolic("permanent")
        }
    }
}

pub(crate) fn pending_trigger_description(
    game: &crate::flow::game::Game,
    trigger: &crate::flow::trigger::PendingTrigger,
) -> Option<String> {
    let chosen = trigger.modes_chosen || !trigger.chosen_modes.is_empty();
    Some(trigger_description(
        game.pending_trigger_face(trigger),
        trigger
            .source_object()
            .map_or("Player", |source| game.unnamed_label(source)),
        game.pending_trigger_rule(trigger)?,
        chosen.then_some(trigger.chosen_modes.as_slice()),
        trigger.x,
        trigger.triggering_amount,
    ))
}

pub(super) fn stacked_trigger_description(
    game: &crate::flow::game::Game,
    trigger: &crate::state::stack_object::TriggeredAbilityOnStack,
) -> String {
    let rule = crate::flow::resolution::stacked_trigger_rule(trigger);
    // A spell's cast trigger it acquired from a static names its grantor.
    let grantor = matches!(
        rule.event,
        TriggerCarrier::Condition(condition) if *condition.leaf() == TriggerCondition::YouCastThis
    )
    .then(|| game.state.permanents[trigger.acquired?.grantor()?].as_ref())
    .flatten();
    let text = trigger_description(
        crate::flow::resolution::stacked_trigger_face(trigger),
        trigger
            .source_object()
            .map_or("Player", |source| game.unnamed_label(source)),
        rule,
        Some(&trigger.chosen_modes),
        trigger.x,
        trigger.triggering_amount,
    );
    match grantor {
        Some(permanent) => format!(
            "{text} (granted by {})",
            game.observed_object_name(permanent.object)
        ),
        None => text,
    }
}

/// A triggered ability's text with its X filled in where its event binds
/// one (`bound_x`). A trigger announces no X (CR 107.3); an entering
/// permanent's own trigger reads its spell's X (CR 107.3m).
fn trigger_description(
    object: Option<&crate::state::card::PrintedCharacteristics>,
    unnamed: &str,
    rule: TriggerRule<'_>,
    chosen_modes: Option<&[usize]>,
    x: i32,
    triggering_amount: i32,
) -> String {
    let name = match object {
        Some(object) if !object.name.is_empty() => &object.name,
        _ => unnamed,
    };
    let (event, triggering) = match rule.event {
        TriggerCarrier::Condition(condition) => {
            let attached = if object
                .is_some_and(|object| object.subtypes.iter().any(|subtype| subtype == "Equipment"))
            {
                "equipped creature"
            } else {
                "enchanted creature"
            };
            (
                Some(condition_description(condition, attached)),
                TriggerText {
                    noun: triggering_noun(condition),
                    amount: triggering_amount,
                    amount_counted: matches!(
                        condition.leaf(),
                        TriggerCondition::GainsLife { .. }
                            | TriggerCondition::PutsCountersOn { .. }
                            | TriggerCondition::NthCounter { .. }
                            | TriggerCondition::Chapter { .. }
                    ),
                    x: bound_x(condition).map(|label| (label, x)),
                    multi_player_clauses: 0,
                    active_target: None,
                },
            )
        }
        event => (
            matches!(event, TriggerCarrier::Delayed).then(|| "delayed ability".into()),
            TriggerText {
                noun: "permanent",
                amount: triggering_amount,
                amount_counted: false,
                x: Some(("that many", x)),
                multi_player_clauses: 0,
                active_target: None,
            },
        ),
    };
    let intervening = rule
        .intervening_if
        .map(|condition| condition_text_in(triggering, condition));
    // A chosen modal trigger reads as the modes it will run (CR 700.2).
    let program = match (rule.modes(), chosen_modes) {
        (Some(_), Some([])) => "no modes chosen".into(),
        (Some(_), Some(chosen_modes)) => {
            let modes: Vec<_> = chosen_modes
                .iter()
                .map(|mode| (mode + 1).to_string())
                .collect();
            format!(
                "chosen mode {}: {}",
                modes.join(", "),
                effects_description_in(triggering, &rule.program.selected(chosen_modes))
            )
        }
        _ => trigger_program_description_in(triggering, rule.program),
    };
    match (event, intervening) {
        (Some(event), Some(if_text)) => format!("{name} — {event}, if {if_text}: {program}"),
        (Some(event), None) => format!("{name} — {event}: {program}"),
        (None, Some(if_text)) => format!("{name} — if {if_text}: {program}"),
        (None, None) => format!("{name} — {program}"),
    }
}

pub(super) fn trigger_body_description(body: &TriggerRuleBody) -> String {
    let triggering = TriggerText::symbolic("permanent");
    let program = trigger_program_description_in(triggering, &body.program);
    match &body.intervening_if {
        Some(condition) => format!("If {}, {program}", condition_text_in(triggering, condition)),
        None => program,
    }
}

fn trigger_program_description_in(triggering: TriggerText, program: &Program) -> String {
    match program {
        Program::Effects(effects) => effects_description_in(triggering, effects),
        Program::Modes(modes) => modes_description(triggering, modes),
    }
}

fn modes_description(triggering: TriggerText, rule: &Modes) -> String {
    let Modes {
        modes,
        min,
        up_to,
        unchosen,
        unchosen_this_turn,
        allow_repeat,
        when_kicked,
        costs,
    } = rule;
    let unchosen = *unchosen || *unchosen_this_turn;
    if let (Some(WhenKicked::Instead), [unkicked, kicked]) = (when_kicked, modes.as_slice()) {
        return format!(
            "{}. If this spell was cast using teamwork, instead {}",
            effects_description_in(triggering, unkicked),
            effects_description_in(triggering, kicked)
        );
    }
    let kicked_rider = match when_kicked {
        Some(WhenKicked::ChooseAll) => {
            ". If this spell was cast using teamwork, choose all of them instead"
        }
        Some(WhenKicked::Instead) => {
            ". If this spell was cast using teamwork, use the second instead"
        }
        None => "",
    };
    let repeat = if *allow_repeat {
        ". You may choose the same mode more than once."
    } else {
        ""
    };
    format!(
        "Choose {}{repeat} — {}{kicked_rider}",
        match (min, up_to, &unchosen) {
            (min, Some(EffectValue::Fixed(max)), _) if *min > 0 && *min == *max as usize => {
                format!("{min}")
            }
            (min, Some(value), _) if *min > 0 =>
                format!("{min} to {}", value_description(triggering, value)),
            (_, Some(value), _) => format!("up to {}", value_description(triggering, value)),
            (_, None, true) if *unchosen_this_turn =>
                "one that hasn't been chosen this turn".into(),
            (_, None, true) => "one that hasn't been chosen".into(),
            (_, None, false) => "one".into(),
        },
        modes
            .iter()
            .enumerate()
            .map(|(index, mode)| match costs.get(index) {
                Some(cost) => format!(
                    "{} — {}",
                    cost_description(cost),
                    effects_description_in(triggering, mode)
                ),
                None => effects_description_in(triggering, mode),
            })
            .collect::<Vec<_>>()
            .join("; or ")
    )
}

/// What a trigger's event calls its triggering object: a cast's spell, a
/// graveyard arrival's card, otherwise a permanent.
fn triggering_noun(condition: &TriggerCondition) -> &'static str {
    match condition.leaf() {
        TriggerCondition::Casts { .. }
        | TriggerCondition::YouCastThis
        | TriggerCondition::SpellTargetsOnlyThis { .. } => "spell",
        TriggerCondition::PutIntoGraveyard { .. } => "card",
        TriggerCondition::AnyOf(_) => "object",
        TriggerCondition::BecomesTargeted { spell: Some(_), .. } => "spell",
        TriggerCondition::BecomesTargeted {
            abilities_only: true,
            ..
        } => "ability",
        TriggerCondition::BecomesTargeted { .. } => "spell or ability",
        _ => "permanent",
    }
}

/// An entering permanent reads its spell's X (CR 107.3m).
fn bound_x(condition: &TriggerCondition) -> Option<&'static str> {
    match condition.leaf() {
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::This,
            ..
        } => Some("X"),
        _ => None,
    }
}

/// `attached` names the object an attached source watches ("enchanted
/// creature" for an Aura, "equipped creature" for Equipment).
fn condition_description(condition: &TriggerCondition, attached: &str) -> String {
    match condition {
        TriggerCondition::AnyOf(alternatives) => alternatives
            .iter()
            .map(|alternative| condition_description(alternative, attached))
            .collect::<Vec<_>>()
            .join(" or "),
        TriggerCondition::WasCast { condition } => {
            format!("{} (if this was cast)", condition_description(condition, attached))
        }
        TriggerCondition::WasCreated { condition } => {
            format!("{} (if it was created)", condition_description(condition, attached))
        }
        TriggerCondition::OnceEachTurn { condition } => {
            format!("{} (once each turn)", condition_description(condition, attached))
        }
        TriggerCondition::While { holds, condition } => format!(
            "{} (while {})",
            condition_description(condition, attached),
            condition_text(triggering_noun(condition), holds)
        ),
        TriggerCondition::Sacrificed { subject } => {
            format!("Whenever {} is sacrificed", subject_description(subject, attached))
        }
        TriggerCondition::Trains { subject } => {
            format!("Whenever {} trains", subject_description(subject, attached))
        }
        TriggerCondition::Exploits { subject, sacrificed } => format!(
            "Whenever {} exploits a {}",
            subject_description(subject, attached),
            predicate_description(sacrificed, "creature")
        ),
        TriggerCondition::Championed { subject, exiled } => format!(
            "When {} is championed with {}",
            predicate_description(exiled, "permanent"),
            subject_description(subject, attached)
        ),
        TriggerCondition::Expend(amount) => format!("Whenever you expend {amount}"),
        TriggerCondition::YouCastThis => "When you cast this spell".into(),
        TriggerCondition::YouCycleThis => "When you cycle this card".into(),
        TriggerCondition::ChosenPlayerLoses => "When the chosen player loses the game".into(),
        TriggerCondition::State(condition) => {
            format!("When {}", condition_text("this", condition))
        }
        TriggerCondition::SpellTargetsOnlyThis { predicate } => format!(
            "Whenever a player casts a {} that targets only this",
            predicate_description(predicate, "spell")
        ),
        TriggerCondition::EntersTheBattlefield { subject, per } => match per {
            Per::Object => format!(
                "When {} enters the battlefield",
                subject_description(subject, attached)
            ),
            Per::Batch => format!(
                "Whenever {} enter the battlefield",
                one_or_more(subject, "permanents", attached)
            ),
        },
        TriggerCondition::Transforms { subject, into, or_enters } => {
            let who = subject_description(subject, attached);
            let enters = if *or_enters { "enters or " } else { "" };
            let into = into.as_ref().map_or_else(String::new, |predicate| {
                if let Some(name) = &predicate.named {
                    let named = CardPredicate {
                        named: Some(name.clone()),
                        ..Default::default()
                    };
                    if *predicate == named {
                        return format!(" into {name}");
                    }
                }
                let face = predicate_description(predicate, "permanent");
                format!(" into {}", with_indefinite_article(&face))
            });
            format!("Whenever {who} {enters}transforms{into}")
        }
        TriggerCondition::Dies {
            subject,
            per: Per::Object,
        } => format!("When {} dies", subject_description(subject, attached)),
        TriggerCondition::Dies {
            subject,
            per: Per::Batch,
        } => format!("Whenever {} die", one_or_more(subject, "permanents", attached)),
        TriggerCondition::ControlChanged { subject, from, to } => {
            let subject = subject_description(subject, attached);
            let side = |actor: &Actor| match actor {
                Actor::You => "you",
                Actor::Opponent => "an opponent",
                Actor::AnyPlayer => "a player",
            };
            format!(
                "Whenever {} loses control of {subject} to {}",
                side(from),
                side(to)
            )
        }
        TriggerCondition::CrewsOrSaddles {
            subject,
            crew,
            saddle,
        } => {
            let subject = subject_description(subject, attached);
            match (crew, saddle) {
                (true, true) => format!("Whenever {subject} saddles a Mount or crews a Vehicle"),
                (false, true) => format!("Whenever {subject} saddles a Mount"),
                _ => format!("Whenever {subject} crews a Vehicle"),
            }
        }
        TriggerCondition::Blocks { subject, attacker } => {
            let subject = subject_description(subject, attached);
            match attacker {
                Some(predicate) => format!(
                    "Whenever {subject} blocks {}",
                    with_indefinite_article(&predicate_description(predicate, "creature"))
                ),
                None => format!("Whenever {subject} blocks"),
            }
        }
        TriggerCondition::BecomesBlocked { subject, by } => {
            let subject = subject_description(subject, attached);
            match by {
                Some(predicate) => format!(
                    "Whenever {subject} becomes blocked by {}",
                    with_indefinite_article(&predicate_description(predicate, "creature"))
                ),
                None => format!("Whenever {subject} becomes blocked"),
            }
        }
        TriggerCondition::Attacks {
            subject,
            per,
            attackers, nth, attacked, attacked_kind,
        } => {
            let attack = match per {
                Per::Object => format!("{} attacks", subject_description(subject, attached)),
                Per::Batch => format!("{} attack", one_or_more(subject, "permanents", attached)),
            };
            let attack = attack_with_defender(attack, *attacked, *attacked_kind);
            let prefix = nth.map_or_else(|| "Whenever".to_string(), |n| format!("On attack {n} this turn, when"));
            match attackers {
                AttackSize::Any => format!("{prefix} {attack}"),
                AttackSize::Alone => format!("{prefix} {attack} alone"),
                AttackSize::AloneAtDefender => format!("{prefix} {attack} as that defender’s only attacker"),
                AttackSize::AtLeastAtDefender(n) => {
                    format!("{prefix} {attack} with at least {n} attackers at that defender")
                }
                AttackSize::AtLeastAtPlayerAndPlaneswalkers(n) => {
                    format!("{prefix} {attack} with at least {n} attackers at that player and their planeswalkers")
                }
                AttackSize::AtLeast(n) => {
                    format!("{prefix} {attack} with at least {n} attackers")
                }
                AttackSize::MatchingAtLeast(n) => {
                    format!("{prefix} {attack} with at least {n} matching attackers")
                }
                AttackSize::WithGreaterPower => {
                    format!("{prefix} {attack} with another creature with greater power")
                }
                AttackSize::Exact(n) => {
                    format!("{prefix} {attack} with exactly {n} attackers")
                }
                AttackSize::TotalPowerAtLeast(n) => {
                    let first = if nth.is_some() { " for the first time this turn" } else { "" };
                    format!("Whenever {attack} with total power {n} or greater{first}")
                }
            }
        }
        TriggerCondition::FromZone { zone, condition } => format!(
            "{} (from {})",
            condition_description(condition, attached),
            format!("{zone:?}").to_lowercase()
        ),
        TriggerCondition::EnteredOrCastFrom { zone, condition } => format!(
            "{} (entered or cast from {})",
            condition_description(condition, attached),
            format!("{zone:?}").to_lowercase()
        ),
        TriggerCondition::Prepared { condition } => {
            format!("{} (a prepared spell)", condition_description(condition, attached))
        }
        TriggerCondition::BecomesTapped { subject, toward, per, first_this_turn } => {
            let paying = match toward {
                None => String::new(),
                Some(Toward::Teamwork) => " to pay a teamwork cost".into(),
                Some(other) => format!(" to pay a {} cost", toward_words(*other)),
            };
            let paying = if *first_this_turn {
                format!("{paying} for the first time each turn")
            } else {
                paying
            };
            match per {
                Per::Object => format!(
                    "When {} becomes tapped{paying}",
                    subject_description(subject, attached)
                ),
                Per::Batch => format!(
                    "Whenever {} become tapped{paying}",
                    one_or_more(subject, "permanents", attached)
                ),
            }
        }
        TriggerCondition::BecomesUntapped { subject } => {
            format!("When {} becomes untapped", subject_description(subject, attached))
        }
        TriggerCondition::TappedForMana { subject } => {
            format!("When {} is tapped for mana", subject_description(subject, attached))
        }
        TriggerCondition::BecomesTargeted { subject, by, spell, players, abilities_only, spells } => {
            let targeting = spell.as_ref().map_or_else(
                || if *abilities_only { "ability" } else { "spell or ability" }.to_string(),
                |predicate| predicate_description(predicate, "spell"),
            );
            let controlled = match by {
                Actor::You => " you control",
                Actor::Opponent => " an opponent controls",
                Actor::AnyPlayer => "",
            };
            let subject = if *players {
                format!("a player or {}", subject_description(subject, attached))
            } else if *spells {
                format!(
                    "{} or a spell like it",
                    subject_description(subject, attached)
                )
            } else {
                subject_description(subject, attached)
            };
            format!(
                "When {} becomes the target of {}{controlled}",
                subject,
                with_indefinite_article(&targeting)
            )
        }
        TriggerCondition::YourAttackingCreatureTriggers => "Whenever a creature you control attacking causes a triggered ability of that creature to trigger".into(),
        TriggerCondition::BecomesClassLevel(level) => format!("When this Class becomes level {level}"),
        TriggerCondition::LastCounterRemoved { subject, kind } => format!(
            "When the last {} counter is removed from {}",
            kind.name(),
            subject_description(subject, attached)
        ),
        TriggerCondition::NthCounter { kind, nth } => format!("When the number of {} counters on this reaches {}", kind.name(), nth),
        TriggerCondition::Chapter { chapter } => format!("Chapter {}", roman(*chapter)),
        TriggerCondition::LeavesTheBattlefield { subject, to } => {
            let suffix = to.map_or_else(String::new, |zone| format!(" and is put into {}", zone_phrase(zone)));
            format!(
                "When {} leaves the battlefield{}",
                subject_description(subject, attached),
                suffix
            )
        }
        TriggerCondition::PutsCountersOn { who, kind, subject, first_this_turn, .. } => format!(
            "Whenever {} one or more {}counters on {}{}",
            actor_does(*who, "put", "puts"),
            kind.map_or_else(String::new, |kind| format!("{} ", counter_description(kind))),
            subject_description(subject, attached),
            if *first_this_turn { " for the first time this turn" } else { "" }
        ),
        TriggerCondition::ActivatesAbility {
            who,
            source,
            exhaust_only,
            nonmana_only,
        } => format!(
            "Whenever {} {} of {}",
            actor_does(*who, "activate", "activates"),
            match (*exhaust_only, *nonmana_only) {
                (true, true) => "an exhaust ability that isn't a mana ability",
                (true, false) => "an exhaust ability",
                (false, true) => "an ability that isn't a mana ability",
                (false, false) => "an ability",
            },
            with_indefinite_article(&predicate_description(source, "permanent"))
        ),
        TriggerCondition::CopiesSpell { who, predicate } => format!(
            "Whenever {} {}",
            match who {
                Actor::You => "you copy",
                Actor::Opponent => "an opponent copies",
                Actor::AnyPlayer => "a player copies",
            },
            with_indefinite_article(&predicate_description(predicate, "spell"))
        ),
        TriggerCondition::Casts {
            owner,
            who,
            predicate,
            nth,
            targets,
            cast_from,
            cast_outside_hand,
            not_owned_by_caster,
        } => {
            let spell = describe_play_origin(
                predicate_description(predicate, "spell"),
                *who,
                *cast_from,
                *cast_outside_hand,
            );
            let spell = match owner {
                Actor::AnyPlayer => spell,
                Actor::You => format!("{spell} you own"),
                Actor::Opponent => format!("{spell} you don't own"),
            };
            let spell = if *not_owned_by_caster {
                format!("{spell} that player doesn't own")
            } else {
                spell
            };
            let spell = match targets {
                SpellTargetFilter::Any => spell,
                SpellTargetFilter::Single => format!("{spell} with a single target"),
                SpellTargetFilter::Matches { quantifier, player, permanent } => {
                    let only = match quantifier {
                        SpellTargetQuantifier::Any => "",
                        SpellTargetQuantifier::Only => " only",
                    };
                    let player = player.map(|who| actor_noun(who).to_owned());
                    let permanent = permanent.as_ref().map(|subject| {
                        subject_description(subject, "the attached permanent")
                    });
                    let subjects = player.into_iter().chain(permanent).collect::<Vec<_>>();
                    format!("{spell} that targets{only} {}", subjects.join(" or "))
                }
            };
            match nth {
                None => format!("Whenever {} a {spell}", actor_does(*who, "cast", "casts")),
                Some(n) => format!(
                    "Whenever {} {} {} {spell} each turn",
                    actor_does(*who, "cast", "casts"),
                    actor_possessive(*who),
                    ordinal(*n),
                ),
            }
        }
        TriggerCondition::LosesLife { who } => format!("Whenever {} life", actor_does(*who, "lose", "loses")),
        TriggerCondition::GainsLife { who, nth } => format!("Whenever {} life{}", actor_does(*who,"gain","gains"), nth.map_or_else(String::new, |n| format!(" for the {} time each turn",ordinal(n)))),
        TriggerCondition::ActivatesLoyaltyAbility {
            who,
            min_counters_removed,
        } => {
            let activates = format!(
                "Whenever {} a loyalty ability",
                actor_does(*who, "activate", "activates")
            );
            match min_counters_removed {
                0 => activates,
                n => format!(
                    "{activates}, if {} removed {} or more loyalty counters to activate it",
                    match who {
                        Actor::You => "you",
                        Actor::Opponent | Actor::AnyPlayer => "that player",
                    },
                    n
                ),
            }
        }
        TriggerCondition::Draws { who, nth: None } => {
            format!("Whenever {} a card", actor_does(*who, "draw", "draws"))
        }
        TriggerCondition::Draws { who, nth: Some(n) } => format!(
            "Whenever {} {} {} card each turn",
            actor_does(*who, "draw", "draws"),
            actor_possessive(*who),
            ordinal(*n)
        ),
        TriggerCondition::BeginningOf {
            step,
            whose,
            attached_controller,
        } => {
            let whose = match whose {
                // A player Aura's host already names the player.
                _ if *attached_controller && attached.contains("player") => format!("{attached}'s"),
                _ if *attached_controller => format!("{attached}'s controller's"),
                Actor::You => "your".into(),
                Actor::Opponent => "each opponent's".into(),
                Actor::AnyPlayer => "each player's".into(),
            };
            let step = match step {
                TurnStep::Upkeep => "upkeep",
                TurnStep::Draw => "draw step",
                TurnStep::FirstMain => "first main phase",
                TurnStep::Combat => "combat",
                TurnStep::End => "end step",
                TurnStep::EndOfCombat => "end of combat step",
                TurnStep::SecondMain => "second main phase",
            };
            format!("At the beginning of {whose} {step}")
        }
        TriggerCondition::Performs { who, any_of } => {
            let actions: Vec<String> = any_of
                .iter()
                .map(|action| keyword_action_text(*who, *action))
                .collect();
            format!(
                "Whenever {} {}",
                actor_noun(*who),
                alternatives(&actions)
            )
        }
        TriggerCondition::Discards { who, per, card } => {
            let verb = if *who == Actor::You { "discard" } else { "discards" };
            match card {
                TriggerSubject::This => format!("When {} {verb} this card", actor_noun(*who)),
                _ => {
                    let (quantity, cards) = match per {
                        Per::Batch => (["one or more", "one or more other"], "cards"),
                        Per::Object => (["a", "another"], "card"),
                    };
                    format!(
                        "Whenever {} {verb} {}",
                        actor_noun(*who),
                        subject_phrase(card, quantity, cards, attached)
                    )
                }
            }
        }
        TriggerCondition::PutIntoGraveyard {
            whose,
            predicate,
            except_from,
            per } => format!(
            "Whenever {} {} into {} from anywhere{}",
            match per {
                Per::Object => format!("a {}", predicate_description(predicate, "card")),
                Per::Batch => format!("one or more {}", predicate_description(predicate, "cards")),
            },
            match per {
                Per::Object => "is put",
                Per::Batch => "are put",
            },
            match whose {
                Actor::You => "your graveyard",
                Actor::Opponent => "an opponent's graveyard",
                Actor::AnyPlayer => "a graveyard",
            },
            except_from.map_or(String::new(), |zone| format!(" other than {}", zone_phrase(zone)))
        ),
        TriggerCondition::LeavesGraveyard { whose, predicate, per } => {
            let graveyard = match whose {
                Actor::You => "your graveyard",
                Actor::Opponent => "an opponent's graveyard",
                Actor::AnyPlayer => "a graveyard",
            };
            match per {
                Per::Object => format!(
                    "Whenever a {} leaves {graveyard}",
                    predicate_description(predicate, "card")
                ),
                Per::Batch => format!(
                    "Whenever one or more {} leave {graveyard}",
                    predicate_description(predicate, "cards")
                ),
            }
        }
        TriggerCondition::PutIntoExile { from } => {
            let zones: Vec<_> = from.iter().map(|zone| match zone {
                ZoneType::Graveyard => "graveyards".to_string(),
                ZoneType::Battlefield => "the battlefield".to_string(),
                zone => zone_phrase(zone).to_string(),
            }).collect();
            format!(
                "Whenever one or more cards are put into exile from {}",
                zones.join(" and/or ")
            )
        }
        TriggerCondition::DealsCombatDamage { subject, to, per } => {
            let to = to
                .map(|to| format!(" to {}", actor_noun(to)))
                .unwrap_or_default();
            match per {
                Per::Object => format!(
                    "Whenever {} deals combat damage{to}",
                    subject_description(subject, attached)
                ),
                Per::Batch => format!(
                    "Whenever {} deal combat damage{to}",
                    one_or_more(subject, "creatures", attached)
                ),
            }
        }
        TriggerCondition::DealsDamage { kind, source, to, per, min_amount } => {
            let kind = match kind {
                DamageKind::Any => "",
                DamageKind::Combat => "combat ",
                DamageKind::Noncombat => "noncombat ",
            };
            let to = match to {
                DamageRecipientFilter::Player(who) => actor_noun(*who).to_string(),
                DamageRecipientFilter::This => "this permanent".to_string(),
                DamageRecipientFilter::Any => "a player or permanent".to_string(),
                DamageRecipientFilter::EnchantedPlayer => "enchanted player".to_string(),
                DamageRecipientFilter::Permanent(recipient) => {
                    subject_description(recipient, attached)
                }
            };
            let kind = match min_amount {
                Some(n) => format!("{n} or more {kind}"),
                None => kind.to_string(),
            };
            match per {
                Per::Batch if matches!(source, TriggerSubject::This) => format!(
                    "Whenever {} deals {kind}damage",
                    subject_phrase(source, ["a", "another"], "source", attached)
                ),
                Per::Object => format!(
                    "Whenever {} deals {kind}damage to {to}",
                    subject_phrase(source, ["a", "another"], "source", attached)
                ),
                Per::Batch => format!(
                    "Whenever {} deal {kind}damage to {to}",
                    one_or_more(source, "sources", attached)
                ),
            }
        }
        TriggerCondition::IsDealtDamage { subject, kind } => {
            let kind = match kind {
                DamageKind::Any => "",
                DamageKind::Combat => "combat ",
                DamageKind::Noncombat => "noncombat ",
            };
            format!(
                "Whenever {} is dealt {kind}damage",
                subject_phrase(subject, ["a", "another"], "permanent", attached)
            )
        }
        TriggerCondition::PlaysExiledWithThis { who } => format!(
            "Whenever {} a card exiled with this",
            actor_does(*who, "play", "plays")
        ),
        TriggerCondition::PlaysLand {
            who,
            predicate,
            played_from,
            outside_hand,
        } => {
            let land = describe_play_origin(
                predicate_description(predicate, "land"),
                *who,
                *played_from,
                *outside_hand,
            );
            format!("Whenever {} a {land}", actor_does(*who, "play", "plays"))
        }
        TriggerCondition::InGraveyard { condition } => {
            format!(
                "{} (while this is in your graveyard)",
                condition_description(condition, attached)
            )
        }
    }
}

fn subject_description(subject: &TriggerSubject, attached: &str) -> String {
    subject_phrase(subject, ["a", "another"], "permanent", attached)
}

/// A subject read as a batch ("one or more other Allies you control"); a
/// single object reads as itself.
fn one_or_more(subject: &TriggerSubject, plural: &str, attached: &str) -> String {
    subject_phrase(
        subject,
        ["one or more", "one or more other"],
        plural,
        attached,
    )
}

/// "[quantity] [objects] [controller controls]", where `quantity` is the
/// words for any object and for another one; any player's objects name no
/// controller.
fn subject_phrase(
    subject: &TriggerSubject,
    quantity: [&str; 2],
    objects: &str,
    attached: &str,
) -> String {
    match subject {
        TriggerSubject::ThisOr(other) => {
            format!(
                "this or {}",
                subject_phrase(other, quantity, objects, attached)
            )
        }
        TriggerSubject::This => "this".into(),
        TriggerSubject::CreatureDamagedByThis => {
            "a creature dealt damage by this creature this turn".into()
        }
        TriggerSubject::CrewedByThis { predicate } => format!(
            "{} {} crewed by this this turn",
            quantity[0],
            predicate_description(predicate, objects)
        ),
        TriggerSubject::GreatestPower(inner) => format!(
            "{} with the greatest power among creatures its controller controls",
            subject_phrase(inner, quantity, objects, attached)
        ),
        TriggerSubject::Attached => attached.into(),
        TriggerSubject::Remembered => "that permanent".into(),
        TriggerSubject::ChosenBySource => "the chosen creature".into(),
        TriggerSubject::Matching {
            whose,
            predicate,
            another,
        } => format!(
            "{} {}{}",
            quantity[usize::from(*another)],
            predicate_description(predicate, objects),
            whose_description(*whose, false),
        ),
    }
}

fn whose_description(whose: Whose, collective: bool) -> String {
    let controlled = match whose.controlled_by {
        Actor::You => " you control",
        Actor::Opponent if collective => " your opponents control",
        Actor::Opponent => " an opponent controls",
        Actor::AnyPlayer => "",
    };
    let owned = match whose.owned_by {
        Actor::You => " you own",
        Actor::Opponent if collective => " your opponents own",
        Actor::Opponent => " an opponent owns",
        Actor::AnyPlayer => "",
    };
    match (whose.controlled_by, whose.owned_by) {
        (Actor::AnyPlayer, _) => owned.into(),
        (_, Actor::AnyPlayer) => controlled.into(),
        (Actor::Opponent, Actor::You) => format!("{owned} that{controlled}"),
        _ => format!("{controlled} that{owned}"),
    }
}

/// A trigger actor as the subject of a sentence.
fn actor_noun(who: Actor) -> &'static str {
    match who {
        Actor::You => "you",
        Actor::Opponent => "an opponent",
        Actor::AnyPlayer => "a player",
    }
}

fn attack_with_defender(
    attack: String,
    attacked: Actor,
    attacked_kind: crate::state::ability::AttackedKind,
) -> String {
    use crate::state::ability::AttackedKind;
    match (attacked, attacked_kind) {
        (Actor::AnyPlayer, AttackedKind::Any) => attack,
        (who, AttackedKind::Player) => format!("{attack} {}", actor_noun(who)),
        (Actor::You, AttackedKind::Any) => {
            format!("{attack} you or a planeswalker you control")
        }
        (Actor::Opponent, AttackedKind::Any) => {
            format!("{attack} an opponent or a planeswalker they control")
        }
    }
}

fn actor_possessive(who: Actor) -> &'static str {
    match who {
        Actor::You => "your",
        Actor::Opponent | Actor::AnyPlayer => "their",
    }
}

/// The verb form agreeing with its actor: "cast" for you, "casts" otherwise.
fn agree<'a>(who: Actor, plain: &'a str, third_person: &'a str) -> &'a str {
    if who == Actor::You {
        plain
    } else {
        third_person
    }
}

/// "you cast", "an opponent casts".
fn actor_does(who: Actor, plain: &str, third_person: &str) -> String {
    format!("{} {}", actor_noun(who), agree(who, plain, third_person))
}

/// A keyword action's verb phrase agreeing with its actor.
fn keyword_action_text(who: Actor, action: KeywordAction) -> String {
    let (plain, third_person) = match action {
        KeywordAction::Search => {
            return format!(
                "{} {} library",
                agree(who, "search", "searches"),
                actor_possessive(who)
            );
        }
        KeywordAction::Scry => ("scry", "scries"),
        KeywordAction::Proliferate => ("proliferate", "proliferates"),
        KeywordAction::Surveil => ("surveil", "surveils"),
        KeywordAction::Connive => ("connive", "connives"),
        KeywordAction::Waterbend => ("waterbend", "waterbends"),
        KeywordAction::Earthbend => ("earthbend", "earthbends"),
        KeywordAction::Firebend => ("firebend", "firebends"),
        KeywordAction::Airbend => ("airbend", "airbends"),
        KeywordAction::Discard => ("discard a card", "discards a card"),
        KeywordAction::FaceDilemma => ("face a dilemma", "faces a dilemma"),
    };
    agree(who, plain, third_person).into()
}

/// "a or b"; "a, b, or c".
fn alternatives(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [first, second] => format!("{first} or {second}"),
        [rest @ .., last] => format!("{}, or {last}", rest.join(", ")),
    }
}

/// "second", as printed in "your second spell each turn".
fn ordinal(n: u32) -> String {
    match n {
        1 => "first".into(),
        2 => "second".into(),
        3 => "third".into(),
        4 => "fourth".into(),
        5 => "fifth".into(),
        n => format!("{n}th"),
    }
}

/// A this-turn count threshold in printed form ("2 or more creatures died
/// this turn"): one clause per `TurnCount`, with an integer `> k` read as
/// `>= k + 1`. Thresholds that always hold, and readers without a plain
/// subject (a chosen target), keep the general comparison.
fn turn_history_at_least_text(
    left: &EffectValue,
    op: CompareOp,
    right: &EffectValue,
) -> Option<String> {
    let (
        EffectValue::TurnHistory {
            who,
            count,
            turn,
            aggregate,
        },
        EffectValue::Fixed(k),
    ) = (left, right)
    else {
        return None;
    };
    if *turn == HistoryTurn::LastTurn && *count != TurnCount::NoncombatDamageTaken {
        return None;
    }
    let n = match op {
        CompareOp::Ge => *k,
        CompareOp::Gt => k.checked_add(1)?,
        _ => return None,
    };
    if n < 1 {
        return None;
    }
    let subject = match (who, aggregate) {
        (PlayerSelector::You, Aggregate::Sum) => "you",
        (PlayerSelector::EachOpponent, Aggregate::Sum) => "an opponent",
        (PlayerSelector::EachPlayer, Aggregate::Sum) => "players",
        (PlayerSelector::TriggeringPlayer, Aggregate::Sum) => "that player",
        // The greatest single player's count reaching it.
        (PlayerSelector::EachPlayer, Aggregate::Max) if *count == TurnCount::CombatDamageTaken => {
            "a player"
        }
        _ => return None,
    };
    // "a creature" at one, "2 or more creatures" above.
    let amount = |one: &str, many: &str| {
        if n == 1 {
            one.to_string()
        } else {
            format!("{n} or more {many}")
        }
    };
    let clause = match count {
        TurnCount::SpellsCast => return None,
        TurnCount::LifeGained => format!("{subject} gained {}", amount("life", "life")),
        TurnCount::LifeLost => format!("{subject} lost {}", amount("life", "life")),
        TurnCount::DamageTaken | TurnCount::CombatDamageTaken | TurnCount::NoncombatDamageTaken => {
            let were = if matches!(subject, "you" | "players") {
                "were"
            } else {
                "was"
            };
            let damage = match count {
                TurnCount::CombatDamageTaken => "combat damage",
                TurnCount::NoncombatDamageTaken => "noncombat damage",
                _ => "damage",
            };
            format!("{subject} {were} dealt {}", amount(damage, damage))
        }
        TurnCount::LoyaltyActivations => format!(
            "{subject} activated {}",
            amount("a loyalty ability", "loyalty abilities")
        ),
        TurnCount::CardsLeftGraveyard => format!(
            "{} left {} graveyard",
            amount("a card", "cards"),
            match who {
                PlayerSelector::You => "your",
                PlayerSelector::EachPlayer => "a",
                PlayerSelector::EachOpponent => "an opponent's",
                _ => "that player's",
            }
        ),
        TurnCount::CardsPutIntoExile => {
            let cards = amount("a card was", "cards were");
            match who {
                PlayerSelector::EachPlayer => format!("{cards} put into exile"),
                _ => format!("{cards} {subject} owned put into exile"),
            }
        }
        TurnCount::PlaysOutsideHand => format!(
            "{subject} played {}",
            amount(
                "a land or cast a spell from anywhere other than a hand",
                "lands or spells from anywhere other than a hand"
            )
        ),
        TurnCount::TokensCreated => format!("{subject} created {}", amount("a token", "tokens")),
        TurnCount::DilemmasFaced => {
            format!("{subject} faced {}", amount("a dilemma", "dilemmas"))
        }
        TurnCount::PermanentsReturnedToHand => format!(
            "{} returned to {} hand from the battlefield",
            amount("a permanent was", "permanents were"),
            match who {
                PlayerSelector::You => "your",
                PlayerSelector::EachPlayer => "a player's",
                PlayerSelector::EachOpponent => "an opponent's",
                _ => "that player's",
            }
        ),
        TurnCount::EquipActivations => format!(
            "{subject} activated {}",
            amount("an equip ability", "equip abilities")
        ),
        TurnCount::CardsDiscarded => {
            format!("{subject} discarded {}", amount("a card", "cards"))
        }
        TurnCount::CardsDrawn => format!("{subject} drew {}", amount("a card", "cards")),
        TurnCount::PermanentsSacrificed => format!(
            "{subject} sacrificed {}",
            amount("a permanent", "permanents")
        ),
        TurnCount::CountersPutOnCreatures => format!(
            "{subject} put {}",
            amount("a counter on a creature", "counters on creatures")
        ),
        TurnCount::PlusOneCountersPutOnCreatures => format!(
            "{subject} put {}",
            amount(
                "one or more +1/+1 counters on a creature",
                "+1/+1 counters on creatures"
            )
        ),
        TurnCount::CreaturesDied => {
            let creatures = amount("a creature", "creatures");
            match who {
                PlayerSelector::EachPlayer => format!("{creatures} died"),
                _ => format!("{creatures} {subject} controlled died"),
            }
        }
        TurnCount::CardsFromLibraryToGraveyard => {
            let cards = amount("a card was", "cards were");
            let route = match who {
                PlayerSelector::You => "your graveyard from your library",
                PlayerSelector::EachPlayer => "graveyards from libraries",
                PlayerSelector::EachOpponent => "an opponent's graveyard from their library",
                _ => "that player's graveyard from their library",
            };
            format!("{cards} put into {route}")
        }
    };
    Some(format!("{clause} {}", history_turn_text(*turn)))
}

pub(crate) fn condition_text(noun: &'static str, condition: &Condition) -> String {
    condition_text_in(TriggerText::symbolic(noun), condition)
}

fn condition_text_in(triggering: TriggerText, condition: &Condition) -> String {
    match condition {
        Condition::YourTurn => "it is your turn".into(),
        Condition::PutCounterOnSourceThisTurn { kind: None } => {
            "you put a counter on this permanent this turn".into()
        }
        Condition::PutCounterOnSourceThisTurn { kind: Some(kind) } => {
            format!(
                "you put a {} counter on this permanent this turn",
                counter_description(*kind)
            )
        }
        Condition::HasEnduringStory => "you have an enduring story".into(),
        Condition::HasMaxSpeed => "your speed is 4".into(),
        Condition::DayNight(DayNight::Day) => "it's day".into(),
        Condition::DayNight(DayNight::Night) => "it's night".into(),
        Condition::Always => "always".into(),
        Condition::DuringCombat => "during combat".into(),
        Condition::BeforeCombatDamage => "before the combat damage step".into(),
        Condition::AttackingYou(predicate) => format!(
            "{} is attacking you",
            with_indefinite_article(&predicate_description(predicate, "creature"))
        ),
        Condition::RememberedAttackersAtYou(n) => format!(
            "{n} or more of those creatures are attacking you and/or planeswalkers you control"
        ),
        Condition::DuringMainPhase => "during a main phase".into(),
        Condition::DuringEndStep => "during an end step".into(),
        Condition::FirstOfTurn(TurnOccurrence::CombatPhase) => {
            "it's the first combat phase of the turn".into()
        }
        Condition::FirstOfTurn(TurnOccurrence::Upkeep) => {
            "it's the first upkeep of the turn".into()
        }
        Condition::FirstOfTurn(TurnOccurrence::EndStep) => {
            "it's the first end step of the turn".into()
        }
        Condition::AnyGraveyardAtLeast { count } => {
            format!("a graveyard has {count} or more cards in it")
        }
        Condition::ControlsDistinctNamesAtLeast { count, predicate } => format!(
            "you control {count} or more {}s with different names",
            predicate_description(predicate, "permanent")
        ),
        Condition::UnspentManaAtLeast { count } => {
            format!("you have {count} or more unspent mana")
        }
        Condition::AttackedThisTurn(predicate) if predicate.is_default() => {
            "you attacked this turn".into()
        }
        Condition::CastThisTurn { who, spell } => format!(
            "{} cast {} this turn",
            match who {
                Actor::You => "you've",
                Actor::Opponent => "an opponent has",
                Actor::AnyPlayer => "a player has",
            },
            with_indefinite_article(&predicate_description(spell, "spell"))
        ),
        Condition::FirstSpellOfGame => "this spell is the first spell you've cast this game".into(),
        Condition::CastAnotherThisTurn(predicate) => format!(
            "you've cast another {} this turn",
            predicate_description(predicate, "spell")
        ),
        Condition::PermanentEnteredThisTurn(predicate) => format!(
            "{} entered the battlefield under your control this turn",
            with_indefinite_article(&predicate_description(predicate, "permanent"))
        ),
        Condition::AttackedThisTurn(predicate) => format!(
            "you attacked with {} this turn",
            with_indefinite_article(&predicate_description(predicate, "creature"))
        ),
        Condition::AttackedThisCombat(predicate) => format!(
            "{} attacked this combat",
            with_indefinite_article(&predicate_description(predicate, "creature"))
        ),
        Condition::BentAllFourThisTurn => {
            "you've waterbent, earthbent, firebent and airbent this turn".into()
        }
        Condition::PermanentLeftThisTurn { who, nonland } => format!(
            "a {}permanent{} left the battlefield this turn",
            if *nonland { "nonland " } else { "" },
            match who {
                Actor::You => " you controlled",
                Actor::Opponent => " an opponent controlled",
                Actor::AnyPlayer => "",
            }
        ),
        Condition::WarpedThisTurn { who } => {
            format!("{} cast a spell for warp this turn", actor_noun(*who))
        }
        Condition::PerformedThisTurn { who, any_of } => format!(
            "{} {} this turn",
            actor_noun(*who),
            alternatives(
                &any_of
                    .iter()
                    .map(|action| {
                        match action {
                            KeywordAction::Search => {
                                format!("searched {} library", actor_possessive(*who))
                            }
                            KeywordAction::Scry => "scried".into(),
                            KeywordAction::Surveil => "surveilled".into(),
                            KeywordAction::Connive => "connived".into(),
                            KeywordAction::Waterbend => "waterbent".into(),
                            KeywordAction::Earthbend => "earthbent".into(),
                            KeywordAction::Firebend => "firebent".into(),
                            KeywordAction::Airbend => "airbent".into(),
                            KeywordAction::Discard => "discarded a card".into(),
                            KeywordAction::Proliferate => "proliferated".into(),
                            KeywordAction::FaceDilemma => "faced a dilemma".into(),
                        }
                    })
                    .collect::<Vec<_>>()
            )
        ),
        Condition::Compare { .. }
            if let Some((predicate, count)) = condition.control_count_threshold()
                && count > 0 =>
        {
            if count == 1 {
                format!(
                    "you control a {}",
                    predicate_description(predicate, "permanent")
                )
            } else {
                format!(
                    "you control {count} or more {}",
                    predicate_description(predicate, "permanents")
                )
            }
        }
        Condition::Compare {
            left,
            op: CompareOp::Ge,
            right,
        } if let (
            EffectValue::Property {
                of,
                property: ObjectProperty::Counters(kind),
                aggregate: Aggregate::Sum,
            },
            EffectValue::Fixed(count),
        ) = (left.as_ref(), right.as_ref())
            && matches!(of.as_ref(), ObjectSelector::This | ObjectSelector::Attached) =>
        {
            format!(
                "{} has {count} or more {} counters",
                selector_description(triggering, of),
                counter_description(*kind)
            )
        }
        Condition::Compare {
            left,
            op: CompareOp::Eq,
            right,
        } if let (
            EffectValue::Property {
                of,
                property: ObjectProperty::Counters(kind),
                aggregate: Aggregate::Sum,
            },
            EffectValue::Fixed(0),
        ) = (left.as_ref(), right.as_ref())
            && matches!(of.as_ref(), ObjectSelector::This | ObjectSelector::Attached) =>
        {
            format!(
                "{} has no {} counters on it",
                selector_description(triggering, of),
                counter_description(*kind)
            )
        }
        Condition::Compare { left, op, right }
            if let Some(text) = turn_history_at_least_text(left, *op, right) =>
        {
            text
        }
        Condition::Compare { left, op, right } => format!(
            "{} {} {}",
            value_description(triggering, left),
            match op {
                CompareOp::Eq => "is",
                CompareOp::Ge => "is at least",
                CompareOp::Le => "is at most",
                CompareOp::Gt => "is greater than",
                CompareOp::Lt => "is less than",
            },
            value_description(triggering, right)
        ),
        Condition::DealtCombatDamageBy { who, source } => format!(
            "{} {} dealt combat damage by {} this turn",
            actor_noun(*who),
            agree(*who, "were", "was"),
            with_indefinite_article(&predicate_description(source, "creature"))
        ),
        Condition::SourceDealtCombatDamage => "this permanent has dealt combat damage".into(),
        Condition::SourceDealtDamage => "this permanent has dealt damage".into(),
        Condition::SourceDamagedCreatureThisTurn => {
            "this permanent dealt damage to another creature this turn".into()
        }
        Condition::AllOf(conditions) => conditions
            .iter()
            .map(|condition| condition_text_in(triggering, condition))
            .collect::<Vec<_>>()
            .join(" and "),
        Condition::AnyOf(conditions) => conditions
            .iter()
            .map(|condition| condition_text_in(triggering, condition))
            .collect::<Vec<_>>()
            .join(" or "),
        Condition::CastFrom { zone, owner } => match (zone, owner) {
            (None, None) => "you cast it".into(),
            (None, Some(Actor::You)) => "you cast it from a zone you own".into(),
            (None, Some(Actor::Opponent)) => "you cast it from an opponent's zone".into(),
            (None, Some(Actor::AnyPlayer)) => "it was cast".into(),
            (Some(zone), None | Some(Actor::AnyPlayer)) => {
                format!("this spell was cast from {}", zone_phrase(*zone))
            }
            (Some(zone), Some(who @ (Actor::You | Actor::Opponent))) => {
                let owner = if *who == Actor::You {
                    "your"
                } else {
                    "an opponent's"
                };
                format!(
                    "you cast it from {owner} {}",
                    format!("{zone:?}").to_lowercase()
                )
            }
        },
        Condition::Not(condition) => match condition.as_ref() {
            Condition::YourTurn => "it's an opponent's turn".into(),
            condition => format!("not ({})", condition_text_in(triggering, condition)),
        },
        Condition::Kicked => "it was kicked".into(),
        Condition::PaidToward(Toward::Alternative) => {
            "it was cast using an alternative cost's payment".into()
        }
        Condition::PaidToward(toward) => {
            format!("it paid a {} cost", toward_words(*toward))
        }
        Condition::CastWithKeyword(keyword) => {
            format!("its {} cost was paid", play_keyword_words(*keyword))
        }
        Condition::AllTargetsLegal => "all targets are still legal".into(),
        Condition::TargetMatches {
            whose,
            another,
            predicate,
        } => {
            if *whose == Whose::controlled_by(Actor::You) && !another && predicate.is_default() {
                return "you controlled that target".into();
            }
            let kind = predicate_description(predicate, "permanent");
            let target = if *another {
                format!("another {kind}")
            } else {
                with_indefinite_article(&kind)
            };
            format!(
                "that target is {target}{}",
                whose_description(*whose, false)
            )
        }
        Condition::OwnsMeldPair { partner } => {
            format!("you own and control this and a creature named {partner}")
        }
        Condition::SourceMatches(predicate) => {
            format!("this is {}", predicate_description(predicate, "permanent"))
        }
        Condition::SourceUnprepared => "this is unprepared".into(),
        Condition::SourceHarnessed => "this is harnessed".into(),
        Condition::SourceTapped => "this is tapped".into(),
        Condition::SourceOnBattlefield => "this is on the battlefield".into(),
        Condition::SourceAttackingAlone => "it's attacking alone".into(),
        Condition::SourceAttacking => "it's attacking".into(),
        Condition::SourceSaddled => "this is saddled".into(),
        Condition::SourceClassLevel(level) => format!("this Class is level {level}"),
        Condition::SourceChosenAnchorWord(word) => format!("{word} was chosen"),
        Condition::SourceClassLevelAtLeast(level) => {
            format!("this Class is level {level} or greater")
        }
        Condition::TriggeringHadCounters => "it had counters on it".into(),
        Condition::TriggeringMatches(predicate) => {
            format!("it was {}", predicate_description(predicate, "permanent"))
        }
        Condition::MovedMatching { whose, predicate } => {
            let whose = if whose.is_any() {
                ""
            } else if *whose == Whose::controlled_by(Actor::You) {
                " you controlled"
            } else {
                " of that player"
            };
            format!(
                "{}{whose} was moved this way",
                with_indefinite_article(&predicate_description(predicate, "permanent"))
            )
        }
        Condition::CardsThisWayMatch(predicate) => format!(
            "the cards found this way include a {}",
            predicate_description(predicate, "card")
        ),
        Condition::AttachedTo {
            attachment,
            host,
            predicate,
        } if attachment.is_this() && host.is_any() => format!(
            "the attached permanent is {}",
            predicate_description(predicate, "permanent")
        ),
        Condition::AttachedTo {
            attachment,
            host,
            predicate,
        } => format!(
            "{} is attached to {}{}",
            selector_description(triggering, attachment),
            with_indefinite_article(&predicate_description(predicate, "permanent")),
            whose_description(*host, false)
        ),
        Condition::ObjectsShareColor { of } => format!(
            "at least two of {} share a color",
            selector_description(triggering, of)
        ),
        Condition::ObjectsShareCardType { of } => format!(
            "all of {} share a card type",
            selector_description(triggering, of)
        ),
        Condition::TriggeringSpellManaFrom(predicate) => format!(
            "mana from a {} was spent to cast it",
            predicate_description(predicate, "permanent")
        ),
        Condition::TriggeringSpellMatches(predicate) => format!(
            "that spell is a {}",
            predicate_description(predicate, "spell")
        ),
        Condition::TargetCardExiled(predicate) => format!(
            "a {} was exiled this way",
            predicate_description(predicate, "card")
        ),
        Condition::Moved => "you do".into(),
        Condition::WonFlip => "you win the flip".into(),
        Condition::CountersPut => "you put counters this way".into(),
    }
}

pub(crate) fn card_type(t: CardType) -> &'static str {
    match t {
        CardType::Creature => "creature",
        CardType::Instant => "instant",
        CardType::Sorcery => "sorcery",
        CardType::Planeswalker => "planeswalker",
        CardType::Land => "land",
        CardType::Enchantment => "enchantment",
        CardType::Artifact => "artifact",
        CardType::Kindred => "kindred",
        CardType::Battle => "battle",
    }
}

pub(crate) fn color_word(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Blue => "blue",
        Color::Black => "black",
        Color::Red => "red",
        Color::Green => "green",
        Color::Colorless => "colorless",
        Color::Generic => "generic",
    }
}

pub(crate) fn with_indefinite_article(phrase: &str) -> String {
    let article = if phrase.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    };
    format!("{article} {phrase}")
}

/// "If [a matching] spell is countered this way, exile it instead ..."
fn countered_exile_description(exile_if: Option<&CardPredicate>) -> String {
    let Some(predicate) = exile_if else {
        return String::new();
    };
    let subject = if *predicate == CardPredicate::default() {
        "it".into()
    } else {
        with_indefinite_article(&predicate_description(predicate, "spell"))
    };
    format!(". If {subject} is countered this way, exile it instead of putting it into its owner's graveyard")
}

pub(crate) fn predicate_description(p: &CardPredicate, noun: &str) -> String {
    let CardPredicate {
        source_relation,
        named,
        keyword,
        counters,
        in_combat,
        attacking_alone,
        blocking,
        blocked,
        token,
        with_counter,
        attacking,
        tapped,
        entered_this_turn,
        from_battlefield_this_turn,
        put_into_graveyard_this_turn,
        discarded_this_turn,
        warped,
        subtypes_any,
        colors_any,
        min_colors,
        has_mana_symbol,
        has_x_in_mana_cost,
        no_abilities,
        play_keyword,
        cast_with,
        even_mana_value,
        supertype,
        any_of,
        none_of,
        min_power,
        min_toughness,
        card_type: kind,
        card_types_any,
        subtype,
        max_power,
        max_toughness,
        max_power_plus_toughness,
        toughness_greater_than_power,
        attacked_this_turn,
        dealt_damage_this_turn,
        has_dealt_damage_this_turn,
        counter_put_by_you_this_turn,
        crewed_source_this_turn,
        equipped,
        modified,
        min_mana_value,
        max_mana_value,
    } = p;
    let mut terms = Vec::new();
    if *tapped {
        terms.push("tapped".into());
    }
    if *equipped {
        terms.push("equipped".into());
    }
    if *modified {
        terms.push("modified".into());
    }
    if !colors_any.is_empty() {
        terms.push(
            colors_any
                .iter()
                .map(|color| color_word(*color))
                .collect::<Vec<_>>()
                .join(" or "),
        );
    }
    if let Some(count) = min_colors {
        terms.push(match count {
            2 => "multicolored".into(),
            count => format!("{count}-or-more-color"),
        });
    }
    if let Some(keyword) = keyword {
        terms.push(keyword.printed().into());
    }
    terms.extend(supertype.iter().map(ToString::to_string));
    let mut suffixes = Vec::new();
    for excluded in none_of {
        if *excluded == CardPredicate::keyword(Keyword::Flying) {
            suffixes.push("without flying".into());
        } else {
            terms.push(exclusion_description(excluded));
        }
    }
    terms.extend(subtype.iter().cloned());
    if !subtypes_any.is_empty() {
        terms.push(format!("({})", subtypes_any.join(" or ")));
    }
    // A noun naming the same card type replaces it ("one or more creatures").
    if let Some(t) = kind.filter(|t| noun.strip_suffix('s').unwrap_or(noun) != card_type(*t)) {
        let name = card_type(t);
        terms.push(match (noun, t) {
            ("permanents", CardType::Sorcery) => "sorceries".into(),
            ("permanents", _) => format!("{name}s"),
            _ => name.into(),
        });
    }
    if !any_of.is_empty() {
        terms.push(format!(
            "({})",
            any_of
                .iter()
                .map(|alternative| predicate_description(alternative, ""))
                .map(|text| text.trim().to_string())
                .collect::<Vec<_>>()
                .join(" or ")
        ));
    }
    if !card_types_any.is_empty() {
        terms.push(format!(
            "({})",
            card_types_any
                .iter()
                .map(|t| card_type(*t))
                .collect::<Vec<_>>()
                .join(" or ")
        ));
    }
    if !noun.is_empty() && (kind.is_none() || !matches!(noun, "permanent" | "permanents")) {
        terms.push(noun.into());
    }
    if let Some(relation) = source_relation {
        terms.push(
            match relation {
                SourceRelation::Namesake => "with the same name as this permanent",
                SourceRelation::ChosenColor => "of the chosen color",
                SourceRelation::ChosenSubtype => "of the chosen type",
                SourceRelation::ChosenCardType => "of the chosen card type",
                SourceRelation::ChosenName => "with the chosen name",
                SourceRelation::ExiledWithSourceName => {
                    "with the same name as a card exiled with this"
                }
                SourceRelation::SharesCardTypeWithExiledWithSource => {
                    "that shares a card type with a card exiled with this"
                }
                SourceRelation::SharesNoLandTypeWithYourLands => {
                    "that doesn't share a land type with a land you control"
                }
                SourceRelation::ChosenParity => "with mana value of the chosen quality",
                SourceRelation::ManaValueEqualsChosenNumber => {
                    "with mana value equal to the chosen number"
                }
                SourceRelation::ManaValueAtMostSourcePower => {
                    "with mana value less than or equal to this permanent's power"
                }
                SourceRelation::ManaValueEqualsSourcePower => {
                    "with mana value equal to this permanent's power"
                }
                SourceRelation::PowerGreaterThanSource => {
                    "with power greater than this permanent's power"
                }
                SourceRelation::PowerLessThanSource => {
                    "with power less than this permanent's power"
                }
                SourceRelation::NamesakeOfLegendaryYouControl => {
                    "with the same name as a legendary permanent you control"
                }
            }
            .into(),
        );
    }
    if let Some(name) = named {
        terms.push(format!("named {name}"));
    }
    if *token {
        terms.push("token".into());
    }
    if let Some(n) = min_power {
        terms.push(format!("with power at least {n}"));
    }
    if let Some(n) = max_power {
        terms.push(format!("with power at most {n}"));
    }
    if *attacked_this_turn {
        terms.push("that attacked this turn".into());
    }
    if *dealt_damage_this_turn {
        terms.push("that was dealt damage this turn".into());
    }
    if *has_dealt_damage_this_turn {
        terms.push("that dealt damage this turn".into());
    }
    if let Some(kind) = counter_put_by_you_this_turn {
        terms.push(format!(
            "that you put a {} counter on this turn",
            counter_description(*kind)
        ));
    }
    if *crewed_source_this_turn {
        terms.push("that crewed it this turn".into());
    }
    if let Some(n) = min_toughness {
        terms.push(format!("with toughness {n} or greater"));
    }
    if let Some(n) = max_toughness {
        terms.push(format!("with toughness {n} or less"));
    }
    if let Some(n) = max_power_plus_toughness {
        terms.push(format!("with total power and toughness {n} or less"));
    }
    if *toughness_greater_than_power {
        terms.push("with toughness greater than its power".into());
    }
    if *no_abilities {
        terms.push("with no abilities".into());
    }
    if let Some(keyword) = play_keyword {
        terms.push(format!("with {}", play_keyword_words(*keyword)));
    }
    if let Some(keyword) = cast_with {
        terms.push(format!(
            "that was cast for its {} cost",
            play_keyword_words(*keyword)
        ));
    }
    if *even_mana_value {
        terms.push("with even mana value".into());
    }
    if *has_x_in_mana_cost {
        terms.push("with {X} in its mana cost".into());
    }
    if let Some(color) = has_mana_symbol {
        terms.push(format!(
            "with one or more {} mana symbols in its mana cost",
            color_word(*color)
        ));
    }
    terms.extend(suffixes);
    if let Some(n) = max_mana_value {
        terms.push(format!("with mana value {n} or less"));
    }
    if let Some(n) = min_mana_value {
        terms.push(format!("with mana value at least {n}"));
    }
    match counters {
        crate::state::predicate::CounterPresence::Unconstrained => {}
        crate::state::predicate::CounterPresence::Absent => {
            terms.push("with no counters on it".into())
        }
        crate::state::predicate::CounterPresence::Present => {
            terms.push("with one or more counters on it".into())
        }
    }
    if let Some(kind) = with_counter {
        terms.push(format!(
            "with a {} counter on it",
            counter_description(*kind)
        ));
    }
    if *entered_this_turn {
        terms.push("that entered this turn".into());
    }
    if *from_battlefield_this_turn {
        terms.push("put into a graveyard from the battlefield this turn".into());
    }
    if *put_into_graveyard_this_turn {
        terms.push("put into a graveyard this turn".into());
    }
    if *discarded_this_turn {
        terms.push("discarded this turn".into());
    }
    if *warped {
        terms.insert(0, "warped".into());
    }
    if *attacking {
        terms.insert(0, "attacking".into());
    }
    if *attacking_alone {
        terms.insert(0, "attacking alone".into());
    }
    if *blocked {
        terms.insert(0, "blocked".into());
    }
    if *blocking {
        terms.insert(0, "blocking".into());
    }
    if *in_combat {
        terms.insert(0, "attacking or blocking".into());
    }
    terms.join(" ")
}

fn exclusion_description(excluded: &CardPredicate) -> String {
    if !excluded.colors_any.is_empty()
        && *excluded
            == (CardPredicate {
                colors_any: excluded.colors_any.clone(),
                ..Default::default()
            })
    {
        match excluded.colors_any.as_slice() {
            [color] => return format!("non{}", color_word(*color)),
            colors if colors == Color::COLORS => return "colorless".into(),
            _ => {}
        }
    }
    if *excluded == CardPredicate::token() {
        return "nontoken".into();
    }
    if let Some(kind) = excluded.card_type {
        if *excluded == CardPredicate::card_type(kind) {
            return format!("non{}", card_type(kind));
        }
    }
    if let Some(kind) = &excluded.subtype {
        if *excluded == CardPredicate::subtype(kind) {
            return format!("non-{kind}");
        }
    }
    if let Some(kind) = &excluded.supertype {
        if *excluded == CardPredicate::supertype(kind) {
            return format!("non{kind}");
        }
    }
    format!(
        "not ({})",
        predicate_description(excluded, "permanent").trim()
    )
}

pub(crate) fn counter_description(kind: CounterKind) -> &'static str {
    match kind {
        CounterKind::PlusOnePlusOne => "+1/+1",
        CounterKind::MinusOneMinusOne => "-1/-1",
        CounterKind::DoubleStrike => "double strike",
        CounterKind::Indestructible => "indestructible",
        CounterKind::FirstStrike => "first strike",
        _ => kind.name(),
    }
}

/// How a clause's targets stand to each other, as a suffix of the clause.
fn together_description(together: TargetsTogether) -> &'static str {
    match together {
        TargetsTogether::ShareCreatureType => " that share a creature type",
        TargetsTogether::ShareCardType => " that share a card type",
        TargetsTogether::DistinctCardTypes => " that each have a different card type",
        TargetsTogether::DistinctNames => " with different names",
        TargetsTogether::SameGraveyard => " from a single graveyard",
    }
}

fn relation_description(relation: Option<crate::state::ability::TargetRelation>) -> String {
    use crate::state::ability::TargetRelation;
    match relation {
        None => String::new(),
        Some(TargetRelation::DistinctFromEarlier) => ", other than the earlier targets".into(),
        Some(TargetRelation::AttachedToEarlier(clause)) => {
            format!(" attached to the target of clause {}", clause + 1)
        }
        Some(TargetRelation::SameControllerAs(clause)) => {
            format!(
                ", controlled by the player or permanent's controller from clause {}",
                clause + 1
            )
        }
        Some(TargetRelation::OtherThanHost) => {
            " other than the enchanted or equipped permanent".into()
        }
        Some(TargetRelation::OwnedByEarlier(clause)) => {
            format!(" owned by the player targeted in clause {}", clause + 1)
        }
        Some(TargetRelation::DifferentControllerFrom(clause)) => {
            format!(
                " controlled by a different player than the target of clause {}",
                clause + 1
            )
        }
    }
}

/// A single bounded target moved to the battlefield can be named in the
/// instruction itself. Clauses with other choices retain the separate prompt.
fn bounded_return_description(
    triggering: TriggerText,
    requirement: &TargetRequirement,
    effects: &[Effect],
) -> Option<String> {
    let TargetRequirement {
        spec,
        min: 1,
        max: 1,
        another,
        max_mana_value: Some(max),
        exact_mana_value: None,
        together: None,
        max_x: false,
        max_value: None,
        up_to_if_kicked: None,
        total_mana_value_at_most: None,
        opponent_chooses: false,
        division: None,
        relation: None,
    } = requirement
    else {
        return None;
    };
    let [Effect::Move {
        what: ObjectSelector::Target(moved),
        to: ZoneType::Battlefield,
        tapped,
        transformed: false,
        attacking: false,
        under: None,
        with_counters,
        entry_modifications,
        linked: None,
        optional: false,
        library_end: None,
        unrevealed: false,
        face_down: false,
        attacking_player: None,
        attach_to: None,
    }] = effects
    else {
        return None;
    };
    if !entry_modifications.is_empty() || !with_counters.is_empty() {
        return None;
    }
    if moved.as_deref().is_some_and(|moved| moved != spec)
        || !spec.accepts_zone(ZoneType::Graveyard)
    {
        return None;
    }
    let another = if *another { "another " } else { "" };
    let tapped = if *tapped { " tapped" } else { "" };
    let target = target_description(spec);
    let max = value_description(triggering, max);
    Some(format!(
        "Put {another}{target} with mana value at most {max} onto the battlefield{tapped}"
    ))
}

fn target_description(spec: &TargetSpec) -> String {
    if spec.is_any_target() {
        return "target any target".into();
    }
    let mut choices = Vec::new();
    if let Some(actor) = spec.player_selector() {
        choices.push(
            match actor {
                Actor::You => "you",
                Actor::Opponent => "opponent",
                Actor::AnyPlayer => "player",
            }
            .into(),
        );
    }
    let count = if spec.single_target {
        " with a single target"
    } else {
        ""
    };
    let nonstack = spec.permanent_clause().is_some();
    let combine_stack = spec.abilities.as_ref().is_some_and(|ability| {
        ability.kind.is_none()
            && spec.objects.branch_admits_zone(ZoneType::Stack)
            && spec.objects.any_of.is_empty()
            && spec.objects.predicate.is_default()
            && ability.source.is_none()
            && spec.objects.whose == Whose::controlled_by(ability.controller)
            && !spec.objects.not_cast_from_owners_hand
    });
    if let Some(ability) = spec.abilities.as_ref().filter(|_| !combine_stack) {
        let noun = match ability.kind {
            Some(StackAbilityKind::Activated) => "activated ability",
            Some(StackAbilityKind::Triggered) => "triggered ability",
            None => "activated or triggered ability",
        };
        let whose = whose_description(Whose::controlled_by(ability.controller), false);
        let from = ability.source.as_deref().map_or(String::new(), |source| {
            format!(" from {}", predicate_description(source, "source"))
        });
        choices.push(format!("{noun}{whose}{from}{count}"));
    }
    for branch in spec.objects.branches() {
        let spells = branch.branch_admits_zone(ZoneType::Stack);
        let permanents = nonstack && branch.branch_admits_zone(ZoneType::Battlefield);
        let graveyard = nonstack && branch.branch_admits_zone(ZoneType::Graveyard);
        let whose = whose_description(branch.whose, false);
        let origin = if branch.not_cast_from_owners_hand {
            " that wasn't cast from its owner's hand"
        } else {
            ""
        };
        if spells && combine_stack {
            let noun = if spec.single_target {
                "spell or ability"
            } else {
                "spell, activated ability, or triggered ability"
            };
            choices.push(format!("{noun}{whose}{count}"));
        } else if spells && permanents && !graveyard && origin.is_empty() {
            let object = predicate_description(&branch.predicate, "spell or permanent");
            choices.push(format!("{object}{whose}"));
            continue;
        } else if spells {
            let spell = predicate_description(&branch.predicate, "spell");
            let aimed = spec
                .targets_permanent
                .as_deref()
                .map_or(String::new(), |clause| {
                    let target = predicate_description(&clause.predicate, "permanent");
                    format!(
                        " that targets {}{}",
                        target,
                        whose_description(clause.whose, false)
                    )
                });
            choices.push(format!("{spell}{whose}{aimed}{count}{origin}"));
        }
        if permanents {
            let permanent = predicate_description(&branch.predicate, "permanent");
            let zone = if graveyard {
                " from the battlefield"
            } else {
                ""
            };
            choices.push(format!("{permanent}{whose}{zone}"));
        }
        if graveyard {
            let card = predicate_description(&branch.predicate, "card");
            let zone = match branch.whose.owned_by {
                Actor::You => " in your graveyard",
                Actor::Opponent => " from that player's graveyard",
                Actor::AnyPlayer => " from a graveyard",
            };
            choices.push(format!("{card}{zone}"));
        }
        if spec.exiled_with_source && branch.branch_admits_zone(ZoneType::Exile) {
            let card = predicate_description(&branch.predicate, "card");
            choices.push(format!("{card} exiled with this permanent"));
        }
    }
    format!("target {}", choices.join(" or "))
}

fn describe_play_origin(
    mut subject: String,
    who: Actor,
    from: Option<ZoneType>,
    outside_hand: bool,
) -> String {
    if outside_hand {
        subject.push_str(&format!(
            " from anywhere other than {} hand",
            actor_possessive(who)
        ));
    }
    if let Some(zone) = from {
        subject.push_str(" from ");
        subject.push_str(zone_phrase(zone));
    }
    subject
}

pub(crate) fn zone_word(zone: ZoneType) -> &'static str {
    match zone {
        ZoneType::Library => "library",
        ZoneType::Hand => "hand",
        ZoneType::Battlefield => "battlefield",
        ZoneType::Graveyard => "graveyard",
        ZoneType::Exile => "exile",
        ZoneType::Stack => "stack",
        ZoneType::Command => "command zone",
    }
}

fn zone_phrase(zone: ZoneType) -> &'static str {
    match zone {
        ZoneType::Graveyard => "a graveyard",
        ZoneType::Hand => "a hand",
        ZoneType::Library => "a library",
        ZoneType::Exile => "exile",
        ZoneType::Battlefield => "the battlefield",
        ZoneType::Stack => "the stack",
        ZoneType::Command => "the command zone",
    }
}

/// "you" -> "your"; any other noun phrase takes 's.
fn possessive(noun: &str) -> String {
    if noun == "you" {
        "your".into()
    } else {
        format!("{noun}'s")
    }
}

fn player_description(triggering: TriggerText, player: &PlayerSelector) -> String {
    match player {
        PlayerSelector::You => "you".into(),
        PlayerSelector::EachOpponent => "each opponent".into(),
        PlayerSelector::EachPlayer => "each player".into(),
        PlayerSelector::TriggeringPlayer => "that player".into(),
        PlayerSelector::TriggeringPlayersOpponents => "each of that player's opponents".into(),
        PlayerSelector::DamagedThisWay => "each player dealt damage this way".into(),
        PlayerSelector::Accepting => "each player who accepts".into(),
        PlayerSelector::Declining => "each player who doesn't".into(),
        PlayerSelector::TargetOwner => "its owner".into(),
        PlayerSelector::TargetController => "its controller".into(),
        PlayerSelector::TriggeringController => "that object's controller".into(),
        PlayerSelector::TargetClause(index)
            if *index < 64 && triggering.multi_player_clauses & 1 << index != 0 =>
        {
            "each target player".into()
        }
        PlayerSelector::TargetClause(_) => "target player".into(),
        PlayerSelector::Target(target) => triggering
            .chosen(target)
            .unwrap_or_else(|| "target player".into()),
        PlayerSelector::EnchantedPlayer => "enchanted player".into(),
        PlayerSelector::SourceOwner => "this object's owner".into(),
        PlayerSelector::OwnerOf(what) => {
            format!(
                "{} owner",
                possessive(&selector_description(triggering, what))
            )
        }
    }
}

/// "Put X on top of / second from the top of / on the bottom of its owner's library".
fn library_placement(what: &str, end: LibraryEnd) -> String {
    match end {
        LibraryEnd::Top => format!("Put {what} on top of its owner's library"),
        LibraryEnd::Bottom => format!("Put {what} on the bottom of its owner's library"),
        LibraryEnd::BottomRandom => {
            format!("Put {what} on the bottom of its owner's library in a random order")
        }
        LibraryEnd::FromTop(n) => {
            format!(
                "Put {what} into its owner's library {} from the top",
                ordinal(n.into())
            )
        }
    }
}

fn selector_description(triggering: TriggerText, selector: &ObjectSelector) -> String {
    describe_selector(triggering, selector, false)
}

fn describe_selector(
    triggering: TriggerText,
    selector: &ObjectSelector,
    collection: bool,
) -> String {
    let each = if collection { "" } else { "each " };
    match selector {
        ObjectSelector::AllTargets => "all targets".into(),
        ObjectSelector::ClauseTarget(index) => format!("the targets of clause {}", index + 1),
        ObjectSelector::This => "this".into(),
        ObjectSelector::Affected => "the affected object".into(),
        ObjectSelector::Target(target) => triggering
            .chosen(target)
            .unwrap_or_else(|| "that target".into()),
        ObjectSelector::Targets => format!(
            "each chosen {}",
            triggering
                .active_target
                .map_or_else(|| "target".into(), target_description)
        ),
        ObjectSelector::TargetAndSameName(declared) => {
            let target = declared.as_deref().or(triggering.active_target);
            let permanent = target.is_some_and(|spec| spec.permanent_clause().is_some());
            let (noun, that) = if permanent {
                ("permanents", "permanent")
            } else {
                ("cards", "card")
            };
            format!(
                "{} and all other {noun} with the same name as that {that}",
                target.map_or_else(|| "that target".into(), target_description)
            )
        }
        ObjectSelector::Triggering => format!("that {}", triggering.noun),
        ObjectSelector::TriggeringSpellTargets => "the creatures it targeted".into(),
        ObjectSelector::Stack { controller } => match controller {
            Actor::You => "all spells and abilities you control".into(),
            Actor::Opponent => "all spells and abilities your opponents control".into(),
            _ => "all spells and abilities".into(),
        },
        ObjectSelector::Attached => "the permanent this is attached to".into(),
        ObjectSelector::AttachedTo(of) => format!(
            "the permanents attached to {}",
            describe_selector(triggering, of, false)
        ),
        ObjectSelector::CanEquip { equipment, hosts } => format!(
            "Equipment among {} that can attach to {}",
            describe_selector(triggering, equipment, true),
            describe_selector(triggering, hosts, true),
        ),
        ObjectSelector::CreatedThisWay => "that token".into(),
        ObjectSelector::Amassed => "the amassed Army".into(),
        ObjectSelector::LibraryExceptBottom => "all but the bottom card of your library".into(),
        ObjectSelector::ExiledWithSource => "the cards exiled with this permanent".into(),
        ObjectSelector::Remembered => "the remembered objects".into(),
        ObjectSelector::Grantor => "the permanent granting this ability".into(),
        ObjectSelector::Moved => "it".into(),
        ObjectSelector::CountersPutThisWay => "the permanents you put counters on this way".into(),
        ObjectSelector::CardsThisWay => "cards moved by the latest mill or discard".into(),
        ObjectSelector::DamagedThisWay => "each permanent dealt damage this way".into(),
        ObjectSelector::Selected => "the selected cards".into(),
        ObjectSelector::Unselected => "the unselected cards".into(),
        ObjectSelector::DrawnThisTurn => "cards in your hand drawn this turn".into(),
        ObjectSelector::LibraryTop(count) => {
            format!(
                "the top {} cards of your library",
                value_description(triggering.targeting_only(), count)
            )
        }
        ObjectSelector::LibraryTopOf { player, count } => format!(
            "the top {} cards of {} library",
            value_description(triggering.targeting_only(), count),
            possessive(&player_description(triggering, player))
        ),
        ObjectSelector::Paid(how) => {
            format!("the permanent {} to pay", format!("{how:?}").to_lowercase())
        }
        ObjectSelector::OutsideGame => "cards you own outside the game".into(),
        ObjectSelector::Matching {
            of,
            predicate,
            in_zone,
        } => format!(
            "{}{} among {}{}",
            if collection { "" } else { "all " },
            predicate_description(predicate, if collection { "cards" } else { "card" }),
            describe_selector(triggering, of, collection),
            in_zone.map_or_else(String::new, |zone| format!(
                " now in {}",
                format!("{zone:?}").to_lowercase()
            ))
        ),
        ObjectSelector::Zone(zone) if collection => {
            format!("cards in your {}", format!("{zone:?}").to_lowercase())
        }
        ObjectSelector::Zone(zone) => format!("your {}", format!("{zone:?}").to_lowercase()),
        ObjectSelector::ZoneOf { player, zone } => format!(
            "{} {}",
            possessive(&player_description(triggering, player)),
            format!("{zone:?}").to_lowercase()
        ),
        ObjectSelector::Union(members) => members
            .iter()
            .map(|member| describe_selector(triggering, member, collection))
            .collect::<Vec<_>>()
            .join(if collection { " or " } else { " and " }),
        ObjectSelector::Players(who) => player_description(triggering, who),
        ObjectSelector::NextSpellYouCast => "the next spell you cast".into(),
        ObjectSelector::Chosen { clause, except } => {
            let choices = clause
                .branches_in(ZoneType::Battlefield)
                .map(|branch| {
                    let noun = predicate_description(&branch.predicate, "permanent");
                    let whose = if branch.whose == Whose::controlled_by(Actor::You) {
                        String::new()
                    } else {
                        whose_description(branch.whose, false)
                    };
                    format!("{noun}{whose}")
                })
                .collect::<Vec<_>>()
                .join(" or ");
            let article = if except.is_some() { "another" } else { "a" };
            format!("{article} {choices}")
        }
        ObjectSelector::Each {
            clause,
            controller,
            except,
            max_mana_value,
            exact_mana_value,
            max_toughness,
        } => {
            let toughness = max_toughness.as_ref().map_or_else(String::new, |value| {
                format!(
                    " with toughness {} or less",
                    value_description(triggering, value)
                )
            });
            let mana = match (max_mana_value, exact_mana_value) {
                (Some(value), _) => format!(
                    " with mana value {} or less",
                    value_description(triggering, value)
                ),
                (None, Some(value)) => {
                    format!(" with mana value {}", value_description(triggering, value))
                }
                _ => String::new(),
            };
            let bound = match controller {
                None => "",
                Some(BoundController::DamagedBySourceInCombat) => {
                    " controlled by a player dealt combat damage by this source this turn"
                }
                Some(BoundController::ChosenPlayer) => " the chosen player controls",
                Some(BoundController::TargetPlayer) => " target player controls",
            };
            let mut choices = Vec::new();
            for branch in clause.branches() {
                for zone in ObjectClause::BATCH_ZONES {
                    if !branch.branch_admits_zone(zone)
                        || (controller.is_some() && zone != ZoneType::Battlefield)
                    {
                        continue;
                    }
                    let predicate = &branch.predicate;
                    if zone == ZoneType::Battlefield {
                        let other = if except.is_some() { "other " } else { "" };
                        let noun = predicate_description(
                            predicate,
                            if collection {
                                "permanents"
                            } else {
                                "permanent"
                            },
                        );
                        let whose = whose_description(branch.whose, true);
                        choices.push(format!("{other}{noun}{mana}{toughness}{whose}{bound}"));
                        continue;
                    }
                    let zone = format!("{zone:?}").to_lowercase();
                    let location = match branch.whose.owned_by {
                        Actor::You => format!("your {zone}"),
                        Actor::Opponent => format!("your opponents' {zone}s"),
                        Actor::AnyPlayer => format!("all {zone}s"),
                    };
                    let noun =
                        predicate_description(predicate, if collection { "cards" } else { "card" });
                    let excluded = match except {
                        Some(Except::Moved) => " except the cards just moved".to_string(),
                        Some(Except::This) => " except this card".to_string(),
                        Some(Except::Triggering) => {
                            format!(" except that {}", triggering.noun)
                        }
                        Some(Except::Target) => " except the target".to_string(),
                        Some(Except::CreatedThisWay) => {
                            " except the tokens just created".to_string()
                        }
                        Some(Except::Remembered) => " except the remembered cards".to_string(),
                        Some(Except::SelectedAndKin) => {
                            " except each chosen creature and those sharing a type with it"
                                .to_string()
                        }
                        Some(Except::Matching { .. }) | None => String::new(),
                    };
                    choices.push(format!("{noun}{mana}{toughness} in {location}{excluded}"));
                }
            }
            format!("{each}{}", choices.join(" or "))
        }
    }
}

/// A selector as the subject of a sentence.
fn selector_subject(triggering: TriggerText, selector: &ObjectSelector) -> String {
    capitalized(match selector {
        ObjectSelector::Triggering => "It".to_string(),
        other => selector_description(triggering, other),
    })
}

pub(crate) fn capitalized(mut text: String) -> String {
    if let Some(first) = text.get(..1) {
        text.replace_range(..1, &first.to_uppercase());
    }
    text
}

/// One sentence for a `Move`: the verb the destination implies, then its
/// terms.
fn move_description(
    triggering: TriggerText,
    what: &ObjectSelector,
    to: ZoneType,
    tapped: bool,
    transformed: bool,
    attacking: Option<Option<&PlayerSelector>>,
    under: Option<&EntersUnder>,
    with_counters: &[EntryCounters],
    linked: Option<LinkedExile>,
) -> String {
    // A card returning itself (Earthbend, flicker) reads as a return; its
    // owner's control is the natural reading and goes unsaid.
    let returns_itself = matches!(what, ObjectSelector::This);
    // Moved unmarked, another player's card enters under your control
    // (CR 110.2a), which its owner's graveyard doesn't suggest.
    let takes = matches!(what, ObjectSelector::Target(declared)
    if declared.as_deref().or(triggering.active_target).is_some_and(|spec| {
        spec.objects.branches().any(|branch| {
            branch.branch_admits_zone(ZoneType::Graveyard) && branch.whose.owned_by != Actor::You
        })
    }));
    let what = selector_description(triggering, what);
    match to {
        ZoneType::Hand => format!("Return {what} to its owner's hand"),
        ZoneType::Battlefield => {
            let mut text = if returns_itself {
                "Return this card to the battlefield".to_string()
            } else {
                format!("Put {what} onto the battlefield")
            };
            if tapped {
                text.push_str(" tapped");
            }
            if transformed {
                text.push_str(" transformed");
            }
            if let Some(attacked) = attacking {
                text.push_str(if tapped {
                    " and attacking"
                } else {
                    " attacking"
                });
                if let Some(player) = attacked {
                    text.push_str(&format!(" {}", player_description(triggering, player)));
                }
            }
            if takes && under.is_none() {
                text.push_str(" under your control");
            }
            for (index, entry) in with_counters.iter().enumerate() {
                text.push_str(if index == 0 { " with " } else { " and " });
                let kind = counter_description(entry.kind);
                if entry.count == EffectValue::Fixed(1) {
                    text.push_str(&format!("a {kind} counter"));
                } else {
                    text.push_str(&format!(
                        "{} {kind} counters",
                        value_description(triggering, &entry.count)
                    ));
                }
                if index + 1 == with_counters.len() {
                    text.push_str(" on it");
                }
            }
            match under {
                None => {}
                Some(EntersUnder::Owner) if returns_itself => {}
                Some(EntersUnder::Owner) => text.push_str(" under its owner's control"),
                Some(EntersUnder::Player(player)) => text.push_str(&format!(
                    " under the control of {}",
                    player_description(triggering, player)
                )),
            }
            text
        }
        ZoneType::Exile => {
            let mut text = format!("Exile {what}");
            match linked {
                Some(LinkedExile::WithSource) => text.push_str(" with this"),
                Some(LinkedExile::Champion) => text.push_str(" with this (champion)"),
                Some(LinkedExile::UntilSourceLeaves) => {
                    text.push_str(" until this leaves the battlefield")
                }
                None => {}
            }
            text
        }
        ZoneType::Library => format!("Shuffle {what} into its owner's library"),
        ZoneType::Graveyard => format!("Put {what} into its owner's graveyard"),
        ZoneType::Stack | ZoneType::Command => format!("Put {what} into the {to:?} zone"),
    }
}

pub(crate) fn describe_value(value: &EffectValue) -> String {
    value_description(TriggerText::symbolic("permanent"), value)
}

fn value_description(triggering: TriggerText, value: &EffectValue) -> String {
    match value {
        EffectValue::SharedCardTypesWithExiledWithSource => {
            "the number of card types it shares with cards exiled with this".into()
        }
        EffectValue::MostPermanentsSharingName(predicate) => format!(
            "the greatest number of {} you control with the same name",
            predicate_description(predicate, "permanents"),
        ),
        EffectValue::DistinctPermanentNames(predicate) => format!(
            "the number of differently named {} you control",
            predicate_description(predicate, "permanents"),
        ),
        EffectValue::PermanentsEnteredThisTurn { predicate, another } => format!(
            "the number of {}{} that entered the battlefield under your control this turn",
            if *another { "other " } else { "" },
            predicate_description(predicate, "permanents"),
        ),
        EffectValue::AttackedThisTurn(predicate) => format!(
            "the number of {} you attacked with this turn",
            predicate_description(predicate, "creatures"),
        ),
        EffectValue::ChosenNumber => "the chosen number".into(),
        EffectValue::GraveyardsAtLeast { cards } => {
            format!("the number of graveyards with {cards} or more cards in them")
        }
        EffectValue::Devotion { who, colors } => {
            let whose = match who {
                PlayerSelector::You => "your".to_string(),
                _ => format!("{}'s", player_description(triggering, who)),
            };
            let colors = colors
                .iter()
                .map(|color| color_word(*color))
                .collect::<Vec<_>>()
                .join(" and ");
            format!("{whose} devotion to {colors}")
        }
        EffectValue::Fixed(value) => value.to_string(),
        EffectValue::Arithmetic { op, left, right } => {
            let operand = |value: &EffectValue| {
                let text = value_description(triggering, value);
                if matches!(value, EffectValue::Arithmetic { .. }) {
                    format!("({text})")
                } else {
                    text
                }
            };
            let l = operand(left);
            let r = operand(right);
            match op {
                ArithmeticOp::Add => format!("{l} plus {r}"),
                ArithmeticOp::Rem => format!("the remainder of {l} divided by {r}"),
                ArithmeticOp::Sub if **left == EffectValue::Fixed(0) => format!("minus {r}"),
                ArithmeticOp::Sub => format!("{l} minus {r}"),
                ArithmeticOp::Mul => format!("{l} times {r}"),
                ArithmeticOp::Pow => format!("{l} to the power of {r}"),
                ArithmeticOp::DivDown if **right == EffectValue::Fixed(2) => {
                    format!("half of {l}, rounded down")
                }
                ArithmeticOp::DivUp if **right == EffectValue::Fixed(2) => {
                    format!("half of {l}, rounded up")
                }
                ArithmeticOp::DivDown => format!("{l} divided by {r}, rounded down"),
                ArithmeticOp::DivUp => format!("{l} divided by {r}, rounded up"),
                ArithmeticOp::Min => format!("{l}, to a maximum of {r}"),
                ArithmeticOp::Max => format!("{l}, to a minimum of {r}"),
            }
        }
        EffectValue::Player { who, quantity } => {
            player_value_description(triggering, who, *quantity)
        }
        EffectValue::X => match triggering.x {
            Some((label, x)) => format!("{label} ({x})"),
            None => "the announced value of X".into(),
        },
        EffectValue::Property {
            of,
            property,
            aggregate,
        } => {
            let objects = describe_selector(triggering, of, true);
            if let (ObjectProperty::Keywords(Some(listed)), Aggregate::Distinct) =
                (property, aggregate)
            {
                return format!(
                    "the number of abilities from among {} found among {objects}",
                    keywords_description(listed),
                );
            }
            let noun = match property {
                ObjectProperty::Power => "power".into(),
                ObjectProperty::Toughness => "toughness".into(),
                ObjectProperty::ManaValue => "mana value".into(),
                ObjectProperty::AnnouncedX => "announced X".into(),
                ObjectProperty::ManaSpent => "mana spent to cast".into(),
                ObjectProperty::ColorsSpent => "colors of mana spent to cast".into(),
                ObjectProperty::ManaSymbols(color) => {
                    format!(
                        "number of {} mana symbols in the mana cost",
                        color_word(*color)
                    )
                }
                ObjectProperty::Keywords(_) => "keywords".into(),
                ObjectProperty::Colors => "colors".into(),
                ObjectProperty::BasicLandTypes => "basic land types".into(),
                ObjectProperty::Subtypes(category) => format!("{category:?} types").to_lowercase(),
                ObjectProperty::Counters(kind) => {
                    format!("number of {} counters", counter_description(*kind))
                }
                ObjectProperty::TotalCounters => "number of counters".into(),
                ObjectProperty::CounterKinds => "kinds of counters".into(),
                ObjectProperty::CardTypes => "card types".into(),
            };
            let is_set = matches!(
                property,
                ObjectProperty::Colors
                    | ObjectProperty::BasicLandTypes
                    | ObjectProperty::CardTypes
                    | ObjectProperty::Keywords(_)
                    | ObjectProperty::Subtypes(_)
                    | ObjectProperty::CounterKinds
            );
            let count = if is_set { "number of " } else { "" };
            match aggregate {
                Aggregate::Distinct => {
                    let property = match property {
                        ObjectProperty::Colors => "colors".into(),
                        ObjectProperty::ManaValue => "different mana values".into(),
                        _ if is_set => format!("different {noun}"),
                        _ => format!("different {noun} values"),
                    };
                    format!("the number of {property} among {objects}")
                }
                Aggregate::MostCommon => {
                    let common = match property {
                        ObjectProperty::Colors => "a color".into(),
                        ObjectProperty::BasicLandTypes => "a basic land type".into(),
                        ObjectProperty::CardTypes => "a card type".into(),
                        ObjectProperty::Subtypes(category) => {
                            format!("the same {category:?} type").to_lowercase()
                        }
                        ObjectProperty::Keywords(_) => "a keyword".into(),
                        _ => format!("the same {noun}"),
                    };
                    format!("the largest number of {objects} sharing {common}")
                }
                Aggregate::Max => format!("the greatest {count}{noun} of {objects}"),
                Aggregate::Min => format!("the least {count}{noun} among {objects}"),
                Aggregate::Sum if *property == ObjectProperty::ManaSpent => {
                    format!("the mana spent to cast {objects}")
                }
                Aggregate::Sum if *property == ObjectProperty::ColorsSpent => {
                    format!("the number of colors of mana spent to cast {objects}")
                }
                // "this permanent's power": power and toughness belong to one
                // creature, so the single-object reads take a possessive.
                Aggregate::Sum
                    if matches!(property, ObjectProperty::Power | ObjectProperty::Toughness)
                        && matches!(
                            of.as_ref(),
                            ObjectSelector::This
                                | ObjectSelector::Target(_)
                                | ObjectSelector::Triggering
                                | ObjectSelector::Attached
                        ) =>
                {
                    let owner = match of.as_ref() {
                        ObjectSelector::This => "this permanent".into(),
                        ObjectSelector::Triggering => "that creature".into(),
                        _ => objects,
                    };
                    format!("{owner}'s {noun}")
                }
                Aggregate::Sum
                    if matches!(
                        of.as_ref(),
                        ObjectSelector::This
                            | ObjectSelector::Affected
                            | ObjectSelector::Target(_)
                            | ObjectSelector::Triggering
                            | ObjectSelector::Attached
                    ) =>
                {
                    format!("the {count}{noun} of {objects}")
                }
                Aggregate::Sum => format!("the total {count}{noun} of {objects}"),
            }
        }
        EffectValue::Objects { of, in_zone } => {
            let (base, predicate) = match of.as_ref() {
                ObjectSelector::Matching { of, predicate, .. } => (of.as_ref(), Some(predicate)),
                selector => (selector, None),
            };
            if matches!(base, ObjectSelector::Moved)
                || matches!(base, ObjectSelector::CardsThisWay) && in_zone.is_some()
            {
                let noun = if in_zone.is_some() {
                    "cards"
                } else {
                    "objects"
                };
                let objects = predicate.map_or_else(
                    || noun.into(),
                    |predicate| predicate_description(predicate, "cards"),
                );
                return match in_zone {
                    None => format!("the number of {objects} moved this way"),
                    Some(zone) => format!(
                        "the number of {objects} put into {} this way",
                        zone_phrase(*zone)
                    ),
                };
            }
            let objects = describe_selector(triggering, of, true);
            match in_zone {
                Some(zone) => format!("the number of {objects} now in {}", zone_phrase(*zone)),
                None => format!("the number of {objects}"),
            }
        }
        EffectValue::CardsDrawnThisWay => "the number of cards drawn this way".into(),
        EffectValue::CountersRemovedThisWay => "the number of counters removed this way".into(),
        EffectValue::CountersMovedThisWay => "the number of counters moved this way".into(),
        EffectValue::CoinsHeads => "the number of coins that came up heads".into(),
        EffectValue::DieResult => "the result".into(),
        EffectValue::CounteredThisWay => {
            "the number of spells and abilities countered this way".into()
        }
        EffectValue::ExcessDamage => "the excess damage dealt this way".into(),
        EffectValue::TriggeringAmount if triggering.amount > 0 => {
            format!("that many ({})", triggering.amount)
        }
        EffectValue::TriggeringAmount if triggering.amount_counted => "that many".into(),
        EffectValue::TriggeringAmount => {
            "the amount of the triggering event (damage dealt or life lost)".into()
        }
        EffectValue::LifeLostThisWay => "the life lost this way".into(),
        EffectValue::ManaSpentToCast { color: None } => {
            "the amount of mana spent to cast it".into()
        }
        EffectValue::ManaSpentToCast { color: Some(color) } => {
            format!("the amount of {{{}}} spent to cast it", color.symbol())
        }
        EffectValue::ColorsSpentToCast => "the number of colors of mana spent to cast it".into(),
        EffectValue::StationAmount => "the tapped creature’s contribution to station".into(),
        EffectValue::SpellsCastBeforeTriggering { who, spells } => format!(
            "the number of {}{} cast before the triggering spell this turn",
            predicate_description(spells, "spells"),
            match who {
                Actor::You => " you",
                Actor::Opponent => " your opponents",
                Actor::AnyPlayer => "",
            }
        ),
        EffectValue::TurnHistory {
            who,
            count,
            turn,
            aggregate,
        } => turn_history_description(triggering, who, *count, *turn, *aggregate),
        EffectValue::TargetDivision => "the divided amount".into(),
    }
}

fn history_turn_text(turn: HistoryTurn) -> &'static str {
    match turn {
        HistoryTurn::ThisTurn => "this turn",
        HistoryTurn::LastTurn => "last turn",
    }
}

fn turn_history_description(
    triggering: TriggerText,
    who: &PlayerSelector,
    count: TurnCount,
    turn: HistoryTurn,
    aggregate: Aggregate,
) -> String {
    let when = history_turn_text(turn);
    let player = player_description(triggering, who);
    let prefix = match aggregate {
        Aggregate::Sum => "",
        Aggregate::Max => "the greatest count for one of ",
        Aggregate::Min => "the least count for one of ",
        Aggregate::MostCommon => "the most common count for ",
        Aggregate::Distinct => "the distinct counts for ",
    };
    let by_player = |quantity| format!("{quantity} {when} by {prefix}{player}");
    let this_turn_sum = turn == HistoryTurn::ThisTurn && aggregate == Aggregate::Sum;
    match count {
        TurnCount::SpellsCast => match (who, aggregate) {
            (PlayerSelector::You, Aggregate::Sum) => {
                format!("the number of spells you've cast {when}")
            }
            (PlayerSelector::EachPlayer, Aggregate::Sum) => {
                format!("the number of spells cast {when}")
            }
            (PlayerSelector::EachPlayer, Aggregate::Max) => {
                format!("the most spells one player cast {when}")
            }
            (_, Aggregate::Sum) => format!("the number of spells cast by {player} {when}"),
            (_, Aggregate::Max) => format!("the most spells cast by any of {player} {when}"),
            (_, Aggregate::Min) => format!("the fewest spells cast by any of {player} {when}"),
            (_, Aggregate::MostCommon) => format!(
                "the number of players with the most common spell count among {player} {when}"
            ),
            (_, Aggregate::Distinct) => {
                format!("the number of distinct spell counts for {player} {when}")
            }
        },
        TurnCount::CreaturesDied if this_turn_sum && *who == PlayerSelector::EachPlayer => {
            "the number of creatures that died this turn".into()
        }
        TurnCount::CreaturesDied => format!(
            "the number of creatures that died under the control of {prefix}{player} {when}"
        ),
        TurnCount::CardsFromLibraryToGraveyard => format!(
            "the number of cards put into the graveyard from the library of {prefix}{player} {when}"
        ),
        TurnCount::CardsDrawn if *who == PlayerSelector::You && aggregate == Aggregate::Sum => {
            format!("the number of cards you drew {when}")
        }
        TurnCount::PermanentsSacrificed if this_turn_sum && *who == PlayerSelector::You => {
            "the number of permanents you have sacrificed this turn".into()
        }
        TurnCount::LifeGained => by_player("life gained"),
        TurnCount::LifeLost => by_player("life lost"),
        TurnCount::DamageTaken => format!("damage dealt {when} to {prefix}{player}"),
        TurnCount::CombatDamageTaken => format!("combat damage dealt {when} to {prefix}{player}"),
        TurnCount::NoncombatDamageTaken => {
            format!("noncombat damage dealt {when} to {prefix}{player}")
        }
        TurnCount::LoyaltyActivations => by_player("loyalty abilities activated"),
        TurnCount::EquipActivations => by_player("equip abilities activated"),
        TurnCount::PlaysOutsideHand => {
            by_player("lands played and spells cast from anywhere other than a hand")
        }
        TurnCount::TokensCreated => by_player("the number of tokens created"),
        TurnCount::DilemmasFaced => by_player("the number of dilemmas faced"),
        TurnCount::PermanentsReturnedToHand => {
            by_player("the number of permanents returned to hand from the battlefield")
        }
        TurnCount::CardsDiscarded => by_player("the number of cards discarded"),
        TurnCount::CardsLeftGraveyard => by_player("the number of cards that left the graveyard"),
        TurnCount::CardsPutIntoExile => by_player("the number of cards put into exile"),
        TurnCount::PlusOneCountersPutOnCreatures => {
            by_player("the number of +1/+1 counters put on creatures")
        }
        TurnCount::CountersPutOnCreatures => by_player("the number of counters put on creatures"),
        TurnCount::CardsDrawn => by_player("the number of cards drawn"),
        TurnCount::PermanentsSacrificed => by_player("the number of permanents sacrificed"),
    }
}

fn player_value_description(
    triggering: TriggerText,
    who: &PlayerSelector,
    quantity: PlayerQuantity,
) -> String {
    let player = player_description(triggering, who);
    let possessive = || match who {
        PlayerSelector::You => "your".into(),
        _ if player.ends_with('s') => format!("{player}'"),
        _ => format!("{player}'s"),
    };
    match quantity {
        PlayerQuantity::LifeTotal => format!("{} life total", possessive()),
        PlayerQuantity::StartingLife => format!("{} starting life total", possessive()),
        PlayerQuantity::Speed => format!("{} speed", possessive()),
        PlayerQuantity::CardsInHand => format!("the number of cards in {} hand", possessive()),
        PlayerQuantity::CardsInLibrary => {
            format!("the number of cards in {} library", possessive())
        }
        PlayerQuantity::CardsInGraveyard => {
            format!("the number of cards in {} graveyard", possessive())
        }
        PlayerQuantity::ExtraTurnsBegun => {
            format!("the number of extra turns {player} has begun")
        }
        PlayerQuantity::TurnsTaken => format!("the number of turns {player} has taken"),
    }
}

/// Whether a modal effect only picks which color of one mana to add.
fn any_color_choice(options: &[Vec<Effect>]) -> bool {
    let choices: Option<Vec<Mana>> = options
        .iter()
        .map(|option| match option.as_slice() {
            [Effect::AddMana {
                mana,
                amount: EffectValue::Fixed(1),
                until_end_of_combat: false,
            }] => Some(mana.clone()),
            _ => None,
        })
        .collect();
    choices.is_some_and(|choices| mana_choices_description(&choices) == "any color")
}

pub(crate) fn mana_description(mana: &Mana) -> String {
    let mut text = mana_symbols(mana);
    describe_mana_classes(mana, &mut text);
    text
}

/// Describe the modes of one tap. A shared restriction or rider is stated once.
pub(crate) fn mana_choices_description(choices: &[Mana]) -> String {
    let Some(first) = choices.first() else {
        return "mana".into();
    };
    if choices.len() == 1 {
        if first.total() == 0 {
            return "no mana".into();
        }
        return mana_description(first);
    }
    let uniform = choices.iter().all(|mana| {
        mana.total() == first.total()
            && mana
                .classes()
                .iter()
                .map(|(class, _)| class)
                .eq(first.classes().iter().map(|(class, _)| class))
    });
    if !uniform {
        return choices
            .iter()
            .map(mana_description)
            .collect::<Vec<_>>()
            .join("/");
    }
    let mut text = if first.total() == 1 {
        let symbols: Vec<_> = choices.iter().map(mana_symbols).collect();
        if symbols.len() == 5
            && ["{W}", "{U}", "{B}", "{R}", "{G}"]
                .iter()
                .all(|pip| symbols.iter().any(|s| s == pip))
        {
            "any color".to_string()
        } else {
            symbols.join("/")
        }
    } else {
        format!("{} mana", first.total())
    };
    describe_mana_classes(first, &mut text);
    text
}

fn mana_symbols(mana: &Mana) -> String {
    let restricted = mana.restricted_colors();
    let unrestricted = mana.unrestricted_colors();
    ["W", "U", "B", "R", "G", "C"]
        .into_iter()
        .enumerate()
        .flat_map(|(i, s)| {
            std::iter::repeat_n(
                format!("{{{s}}}"),
                unrestricted[i] as usize + restricted[i] as usize,
            )
        })
        .collect()
}

fn describe_mana_classes(mana: &Mana, text: &mut String) {
    for (class, _) in mana.classes() {
        match class.expiry {
            crate::state::mana::ManaExpiry::Step => {}
            crate::state::mana::ManaExpiry::EndOfCombat => {
                text.push_str(" (expires at end of combat)");
            }
            crate::state::mana::ManaExpiry::EndOfTurn => {
                text.push_str(" (expires at end of turn)");
            }
        }
        if let Some(restriction) = &class.restriction {
            let spend = restriction.describe();
            // An exclusion already limits the mana: "(anything but spells from hand)".
            if matches!(restriction, crate::state::mana::ManaRestriction::Only(_)) {
                text.push_str(&format!(" ({spend} only)"));
            } else {
                text.push_str(&format!(" ({spend})"));
            }
        }
        if let Some(effect) = &class.effect {
            text.push_str(&format!(" (puts {})", spend_effect_description(effect)));
        }
    }
}

/// What a flash surcharge asks: "pay {2} more", "behold a dragon".
pub(crate) fn flash_surcharge_description(cost: &PaymentCost) -> String {
    match cost {
        PaymentCost::Mana(cost) => format!("pay {} more", cost_description(cost)),
        other => payment_description(other),
    }
}

pub(crate) fn payment_description(cost: &PaymentCost) -> String {
    match cost {
        PaymentCost::Mana(cost) => cost_description(cost),
        PaymentCost::Waterbend { generic, x: 0 } => format!("waterbend {generic}"),
        PaymentCost::Waterbend { .. } => {
            format!("waterbend {}", cost.waterbend_symbols().unwrap_or_default())
        }
        PaymentCost::Forage => "foraging".into(),
        PaymentCost::ExileFromGraveyard { predicate, count } => {
            format!(
                "{count} {} exiled from your graveyard",
                predicate_description(predicate, "card")
            )
        }
        PaymentCost::ExileFromGraveyardSymbols {
            predicate,
            color,
            min_symbols,
        } => format!(
            "any number of {} exiled from your graveyard with {min_symbols} or more {} mana symbols among their mana costs",
            predicate_description(predicate, "cards"),
            format!("{color:?}").to_lowercase()
        ),
        // Read after "pays" and "You may pay": the amount only.
        PaymentCost::Discard => "a discarded card".into(),
        PaymentCost::DiscardAtRandom => "a card discarded at random".into(),
        PaymentCost::DiscardHand => "your hand discarded".into(),
        PaymentCost::Reveal(predicate) => {
            format!("Reveal {}", predicate_description(predicate, "card"))
        }
        PaymentCost::ExileFromHand(predicate) => format!(
            "exiling {} from your hand",
            with_indefinite_article(&predicate_description(predicate, "card"))
        ),
        PaymentCost::Unattach(predicate) => format!(
            "unattaching {} from this permanent",
            with_indefinite_article(&predicate_description(predicate, "permanent"))
        ),
        PaymentCost::DiscardMatching(predicate) => {
            format!(
                "discarding {}",
                with_indefinite_article(&predicate_description(predicate, "card"))
            )
        }
        PaymentCost::Life(life) => format!("{life} life"),
        PaymentCost::LifeValue(value) => format!("life equal to {}", describe_value(value)),
        PaymentCost::All(parts) | PaymentCost::AnyOf(parts) => parts
            .iter()
            .map(payment_description)
            .collect::<Vec<_>>()
            .join(if matches!(cost, PaymentCost::AnyOf(_)) {
                " or "
            } else {
                ", "
            }),
        PaymentCost::Sacrifice(cost) => format!("{} sacrificed permanents", cost.count),
        PaymentCost::SacrificeX(cost) => format!(
            "X sacrificed {}",
            predicate_description(&cost.predicate, "permanents")
        ),
        PaymentCost::SacrificeManaValueX(cost) => format!(
            "{} with mana value X sacrificed",
            predicate_description(&cost.predicate, "permanent")
        ),
        PaymentCost::ExileFromGraveyardX { predicate } => format!(
            "X {} exiled from your graveyard",
            predicate_description(predicate, "cards")
        ),
        PaymentCost::DiscardX => "X discarded cards".into(),
        PaymentCost::ReturnToHand(cost) => format!("{} permanents returned to hand", cost.count),
        PaymentCost::RemoveCounters { kind, count, .. } => {
            format!(
                "{count} removed {} counters",
                kind.map(counter_description).unwrap_or("any kind of")
            )
        }
        PaymentCost::RemoveCountersX { kind } => {
            format!("X removed {} counters", counter_description(*kind))
        }
        PaymentCost::Exile { .. } => "an exiled card".into(),
        PaymentCost::Object { what, how } => {
            format!("{} {}", paid_object_verb(*how), paid_object_name(what))
        }
        PaymentCost::Behold {
            predicate,
            count,
            exile,
        } => behold_description(predicate, *count, *exile).to_lowercase(),
        PaymentCost::Blight(count) => format!("blight {count}"),
        PaymentCost::BlightX { max } => format!("blight X, where X can't be greater than {}", describe_value(max)),
        PaymentCost::BeholdChosenType { predicate, count } => format!("choose a creature type and {} of that type", behold_description(predicate, *count, false).to_lowercase()),
        PaymentCost::Choose(clause) => choose_description(clause).to_lowercase(),
        PaymentCost::TapX(cost) => format!(
            "X {}tapped {}",
            if cost.another { "other " } else { "" },
            predicate_description(&cost.predicate, "permanents")
        ),
        PaymentCost::Tap(cost, _) => format!(
            "{} {}tapped permanents",
            cost.count,
            if cost.another { "other " } else { "" }
        ),
        PaymentCost::TapPower { power, .. } => format!("tapped creatures with power {power}"),
        PaymentCost::AddCounters { kind, count } => {
            format!("{count} added {} counters", counter_description(*kind))
        }
        PaymentCost::Loyalty(cost) => format!("loyalty {cost}"),
        PaymentCost::GetCounters { kind, count } => {
            format!("getting {count} {} counters", counter_description(*kind))
        }
    }
}

/// "a creature", "another creature", "2 other creatures".
fn counted_description(count: usize, another: bool, predicate: &CardPredicate) -> String {
    match (count, another) {
        (1, false) => with_indefinite_article(&predicate_description(predicate, "permanent")),
        (1, true) => format!("another {}", predicate_description(predicate, "permanent")),
        (_, false) => format!("{count} {}", predicate_description(predicate, "permanents")),
        (_, true) => format!(
            "{count} other {}",
            predicate_description(predicate, "permanents")
        ),
    }
}

/// "a +1/+1 counter", "3 charge counters".
fn counters_description(count: u16, kind: Option<CounterKind>) -> String {
    let kind = kind
        .map(|kind| format!("{} ", counter_description(kind)))
        .unwrap_or_default();
    match count {
        1 => with_indefinite_article(&format!("{kind}counter")),
        _ => format!("{count} {kind}counters"),
    }
}

/// The one object a cost takes from a selector's candidates: "a creature you
/// control", never the "each" an effect over the same selector would read.
fn one_paid_object(triggering: TriggerText, what: &ObjectSelector) -> String {
    let text = selector_description(triggering, what);
    match text.strip_prefix("each ") {
        Some(rest) if rest.starts_with("other ") => format!("an{rest}"),
        Some(rest) => with_indefinite_article(rest),
        None => text,
    }
}

/// A cost as printed before an ability's colon or after "Ward—" (CR 118,
/// 602.1a): "{T}", "Pay 2 life", "Sacrifice another creature".
/// [`payment_description`] is the noun phrase read after "pays".
pub(crate) fn printed_cost_description(cost: &PaymentCost) -> String {
    let triggering = TriggerText::symbolic("permanent");
    let attached = |attached: bool| if attached { " attached to this" } else { "" };
    let other = |another: bool| if another { "other " } else { "" };
    let card = |predicate: &CardPredicate| {
        with_indefinite_article(&predicate_description(predicate, "card"))
    };
    match cost {
        PaymentCost::Mana(cost) => cost_description(cost),
        PaymentCost::Waterbend { .. } => {
            format!("Waterbend {}", cost.waterbend_symbols().unwrap_or_default())
        }
        PaymentCost::Life(life) => format!("Pay {life} life"),
        PaymentCost::GetCounters { kind, count } => {
            format!("Get {}", counters_description(*count, Some(*kind)))
        }
        PaymentCost::LifeValue(value) => {
            format!("Pay life equal to {}", describe_value(value))
        }
        PaymentCost::Discard => "Discard a card".into(),
        PaymentCost::DiscardMatching(predicate) => format!("Discard {}", card(predicate)),
        PaymentCost::DiscardAtRandom => "Discard a card at random".into(),
        PaymentCost::DiscardHand => "Discard your hand".into(),
        PaymentCost::Reveal(predicate) => format!("Reveal {} from your hand", card(predicate)),
        PaymentCost::ExileFromHand(predicate) => {
            format!("Exile {} from your hand", card(predicate))
        }
        PaymentCost::Unattach(predicate) => {
            format!("Unattach {} from this permanent", card(predicate))
        }
        PaymentCost::Forage => "Forage".into(),
        PaymentCost::All(parts) | PaymentCost::AnyOf(parts) => parts
            .iter()
            .map(printed_cost_description)
            .collect::<Vec<_>>()
            .join(if matches!(cost, PaymentCost::AnyOf(_)) {
                " or "
            } else {
                ", "
            }),
        PaymentCost::Sacrifice(cost) => format!(
            "Sacrifice {}{}",
            counted_description(cost.count, cost.another, &cost.predicate),
            attached(cost.attached_to_source)
        ),
        PaymentCost::SacrificeX(cost) => format!(
            "Sacrifice X {}{}{}",
            other(cost.another),
            predicate_description(&cost.predicate, "permanents"),
            attached(cost.attached_to_source)
        ),
        PaymentCost::SacrificeManaValueX(cost) => format!(
            "Sacrifice {}{} with mana value X{}",
            if cost.another { "another " } else { "a " },
            predicate_description(&cost.predicate, "permanent"),
            attached(cost.attached_to_source)
        ),
        PaymentCost::ReturnToHand(cost) => format!(
            "Return {}{} you control to {} hand",
            counted_description(cost.count, cost.another, &cost.predicate),
            attached(cost.attached_to_source),
            if cost.count == 1 {
                "its owner's"
            } else {
                "their owners'"
            }
        ),
        PaymentCost::RemoveCounters { from, kind, count } => format!(
            "Remove {} from {}",
            counters_description(*count, *kind),
            match from {
                // Several counters may come from several objects.
                ObjectSelector::Each { .. } if *count > 1 => {
                    format!("among {}", describe_selector(triggering, from, true))
                }
                _ => one_paid_object(triggering, from),
            }
        ),
        PaymentCost::RemoveCountersX { kind } => format!(
            "Remove any number of {} counters from this",
            counter_description(*kind)
        ),
        PaymentCost::AddCounters { kind, count } => {
            format!("Put {} on this", counters_description(*count, Some(*kind)))
        }
        PaymentCost::Exile { what } => {
            format!("Exile {}", one_paid_object(triggering, what))
        }
        PaymentCost::ExileFromGraveyard { predicate, count } => match count {
            1 => format!("Exile {} from your graveyard", card(predicate)),
            _ => format!(
                "Exile {count} {} from your graveyard",
                predicate_description(predicate, "cards")
            ),
        },
        PaymentCost::DiscardX => "Discard X cards".into(),
        PaymentCost::ExileFromGraveyardX { predicate } => format!(
            "Exile X {} from your graveyard",
            predicate_description(predicate, "cards")
        ),
        PaymentCost::ExileFromGraveyardSymbols {
            predicate,
            color,
            min_symbols,
        } => format!(
            "Exile any number of {} from your graveyard with {min_symbols} or more {} mana symbols among their mana costs",
            predicate_description(predicate, "cards"),
            color_word(*color)
        ),
        PaymentCost::Behold {
            predicate,
            count,
            exile,
        } => behold_description(predicate, *count, *exile),
        PaymentCost::Blight(count) => format!("Blight {count}"),
        PaymentCost::BlightX { max } => format!(
            "Blight X, where X can't be greater than {}",
            describe_value(max)
        ),
        PaymentCost::BeholdChosenType { predicate, count } => {
            let beheld = behold_description(predicate, *count, false);
            format!(
                "Choose a creature type and {} of that type",
                beheld.replacen("Behold", "behold", 1)
            )
        }
        PaymentCost::Choose(clause) => choose_description(clause),
        PaymentCost::TapX(cost) => format!(
            "Tap X {}untapped {} you control",
            other(cost.another),
            predicate_description(&cost.predicate, "permanents")
        ),
        PaymentCost::Tap(cost, _) => match cost.count {
            1 => format!(
                "Tap {} untapped {} you control",
                if cost.another { "another" } else { "an" },
                predicate_description(&cost.predicate, "permanent")
            ),
            count => format!(
                "Tap {count} {}untapped {} you control",
                other(cost.another),
                predicate_description(&cost.predicate, "permanents")
            ),
        },
        PaymentCost::TapPower { power, .. } => {
            format!("Tap creatures with total power {power} or greater")
        }
        PaymentCost::Loyalty(cost) => cost.to_string(),
        PaymentCost::Object { what, how } => match (what, how) {
            (ObjectSelector::This, How::Tapped) => "{T}".into(),
            (_, How::Returned) => {
                format!("Return {} to its owner's hand", paid_object_name(what))
            }
            _ => format!("{} {}", paid_object_verb(*how), paid_object_name(what)),
        },
    }
}

/// "Choose a creature you control or a warped creature card you own in exile".
pub(crate) fn choose_description(clause: &ObjectClause) -> String {
    let choices = clause
        .branches()
        .flat_map(|branch| {
            ObjectClause::BATCH_ZONES
                .into_iter()
                .filter(|&zone| branch.branch_admits_zone(zone))
                .map(move |zone| {
                    if zone == ZoneType::Battlefield {
                        let noun = predicate_description(&branch.predicate, "permanent");
                        return format!(
                            "{}{}",
                            with_indefinite_article(&noun),
                            whose_description(branch.whose, false)
                        );
                    }
                    let noun = predicate_description(&branch.predicate, "card");
                    let owner = if branch.whose.owned_by == Actor::You {
                        " you own"
                    } else {
                        ""
                    };
                    let zone = format!("{zone:?}").to_lowercase();
                    format!("{}{owner} in {zone}", with_indefinite_article(&noun))
                })
        })
        .collect::<Vec<_>>()
        .join(" or ");
    format!("Choose {choices}")
}

/// The imperative for paying with a named object ("Sacrifice this").
pub(crate) fn paid_object_verb(how: How) -> &'static str {
    match how {
        How::Tapped => "Tap",
        How::Sacrificed => "Sacrifice",
        How::Exiled => "Exile",
        How::Discarded => "Discard",
        How::Returned => "Return to hand",
        How::Beheld => "Behold",
        How::Chosen => "Choose",
        How::Blighted => "Blight",
        How::Exerted => "Exert",
        How::Unattached => "Unattach",
        How::LibraryBottom => "Put on the bottom of your library",
    }
}

/// The object a `PaymentCost::Object` names.
pub(crate) fn paid_object_name(what: &ObjectSelector) -> &'static str {
    match what {
        ObjectSelector::Grantor => "the granting permanent",
        _ => "this",
    }
}

pub(crate) fn cost_description(cost: &ManaCost) -> String {
    let mut text = "{X}".repeat(usize::from(cost.x));
    if cost.cost[6] > 0 {
        text.push_str(&format!("{{{}}}", cost.cost[6]));
    }
    for (i, symbol) in ["W", "U", "B", "R", "G", "C"].into_iter().enumerate() {
        for _ in 0..cost.cost[i] {
            text.push_str(&format!("{{{symbol}}}"));
        }
    }
    for [a, b] in &cost.hybrid {
        text.push_str(&format!("{{{}/{}}}", a.symbol(), b.symbol()));
    }
    for color in cost.monocolored_hybrid() {
        text.push_str(&format!("{{2/{}}}", color.symbol()));
    }
    append_phyrexian_symbols(&mut text, cost.phyrexian, cost.phyrexian_any);
    if text.is_empty() {
        text.push_str("{0}");
    }
    text
}

pub(crate) fn append_phyrexian_symbols(text: &mut String, counts: [u8; 5], any: u8) {
    for (color, count) in Color::COLORS.into_iter().zip(counts) {
        for _ in 0..count {
            text.push_str(&format!("{{{}/P}}", color.symbol()));
        }
    }
    for _ in 0..any {
        text.push_str("{P}");
    }
}

/// What spending a unit of mana adds, as the object of "puts": "a +1/+1
/// counter on a non-Human creature spell it casts".
pub(crate) fn spend_effect_description(effect: &SpendEffect) -> String {
    match effect {
        SpendEffect::CreatureEntersWithPlusOneCounter { without_subtype } => {
            format!("a +1/+1 counter on a non-{without_subtype} creature spell it casts")
        }
        SpendEffect::SpellGainsKeyword { spell, keyword } => format!(
            "{} until end of turn on {} it casts",
            keyword.printed(),
            predicate_description(spell, "spell").trim()
        ),
        SpendEffect::CopySpell { spell } => format!(
            "a copy of {} it casts on the stack",
            predicate_description(spell, "spell").trim()
        ),
    }
}

pub(crate) fn keywords_description(k: &Keywords) -> String {
    k.iter()
        .map(Keyword::printed)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Effect text outside a trigger, where the triggering object (if any) is a
/// permanent.
pub(crate) fn effects_description(effects: &[Effect]) -> String {
    effects_description_in(TriggerText::symbolic("permanent"), effects)
}

/// [`effects_description`] for instructions cut out of a program whose
/// targeting clause, declared outside them, chose `target`.
pub(crate) fn effects_description_for(target: Option<&TargetSpec>, effects: &[Effect]) -> String {
    let triggering = TriggerText {
        active_target: target,
        ..TriggerText::symbolic("permanent")
    };
    effects_description_in(triggering, effects)
}

/// Effect text whose `ObjectSelector::Triggering` reads "that [triggering]"
/// (see [`triggering_noun`]).
fn effects_description_in(triggering: TriggerText, effects: &[Effect]) -> String {
    let triggering = with_target_clauses(triggering, effects);
    let mut parts = Vec::new();
    let mut remaining = effects;
    while let Some((first, rest)) = remaining.split_first() {
        if let (
            Effect::If { .. },
            [Effect::PutCounters {
                amount,
                kind: CounterKind::Loyalty,
                ..
            }, tail @ ..],
        ) = (first, rest)
        {
            if remaining[..2] == Effect::empower_jace(amount.clone()) {
                parts.push(format!(
                    "Empower Jace {}",
                    value_description(triggering, amount)
                ));
                remaining = tail;
                continue;
            }
        }
        parts.extend(effect_description(triggering, first));
        remaining = rest;
    }
    if parts.is_empty() {
        "Do nothing".into()
    } else {
        parts.join(". ")
    }
}

/// A list that declares target clauses numbers them in order; nested lists
/// keep the enclosing numbering. A list that declares no target of its own
/// reads the enclosing one.
fn with_target_clauses<'a>(triggering: TriggerText<'a>, effects: &'a [Effect]) -> TriggerText<'a> {
    let mut clauses = effects.iter().filter_map(|effect| match effect {
        Effect::TargetClause { requirement, .. } => Some(requirement),
        _ => None,
    });
    let Some(first) = clauses.next() else {
        return TriggerText {
            active_target: effects
                .iter()
                .find_map(Effect::declared_target)
                .or(triggering.active_target),
            ..triggering
        };
    };
    let active_target = Some(&first.spec);
    let multi_player_clauses = std::iter::once(first)
        .chain(clauses)
        .take(64)
        .enumerate()
        .filter(|(_, requirement)| {
            requirement.spec.players.is_some() && (requirement.max > 1 || requirement.max_x)
        })
        .fold(0, |mask, (index, _)| mask | 1 << index);
    TriggerText {
        multi_player_clauses,
        active_target,
        ..triggering
    }
}

/// "Create {quantity} [tapped] {noun}[s][ tapped and attacking]": one
/// wording for every count form, so an entry condition (CR 111.2, 508.4)
/// is never dropped from a variable count or a single-token mode.
pub(crate) fn token_creation_description(
    quantity: &str,
    plural: bool,
    token: &str,
    tapped: bool,
    tapped_and_attacking: bool,
) -> String {
    format!(
        "Create {quantity} {}{}{}{}",
        if tapped { "tapped " } else { "" },
        default_content_pack().token_noun(token),
        if plural { "s" } else { "" },
        if tapped_and_attacking {
            " tapped and attacking"
        } else {
            ""
        },
    )
}

/// Exhaustive matching makes new effect vocabulary require a human description.
/// The internal target-clause cursor is not itself an effect a person chooses.
/// "You may cast ..." as one sentence group: how the cards are found, which
/// spells may be cast and on what terms, then what happens without a cast.
fn cast_window_description(triggering: TriggerText, window: &CastWindow) -> String {
    let spell = predicate_description(&window.predicate, "spell");
    let (found, cards) = match &window.from {
        CastFrom::Hand => (String::new(), format!("a {spell} from your hand")),
        CastFrom::Graveyard => (String::new(), format!("a {spell} from your graveyard")),
        CastFrom::Objects(what) => {
            (String::new(), selector_description(triggering, what))
        }
        // A triggering spell may be long gone; paradigm copies it anyway.
        CastFrom::CopiesOf(ObjectSelector::Triggering) => {
            ("Copy that spell. ".into(), "the copy".into())
        }
        CastFrom::CopiesOf(what) => (
            format!("Copy {} in exile. ", selector_description(triggering, what)),
            "a copy".into(),
        ),
        CastFrom::ExiledWithSource { owner } => (
            String::new(),
            format!(
                "a {spell} from among cards{} exiled with this",
                whose_description(Whose::owned_by(*owner), true)
            ),
        ),
        CastFrom::ExiledWithCounter { counter, owner } => (
            String::new(),
            format!(
                "a {spell} from among cards{} in exile with {} counters",
                whose_description(Whose::owned_by(*owner), true),
                counter.name()
            ),
        ),
        CastFrom::LibraryTop => ("Look at the top card of your library. ".into(), "it".into()),
        CastFrom::LookLibraryTop(count) => (
            format!("Look at the top {} cards of your library. ", value_description(triggering.targeting_only(), count)),
            format!("a {spell} from among them"),
        ),
        CastFrom::EachLibraryTop => ("Exile the top card of each library. ".into(), "a spell from among those cards".into()),
        CastFrom::UntilNonland => (
            "Exile cards from the top of your library until you exile a nonland card. ".into(),
            "that card".into(),
        ),
        CastFrom::Cascade => (
            "Cascade: exile cards from the top of your library until you exile a nonland card that costs less. ".into(),
            "it".into(),
        ),
    };
    let cards = if window.any_number {
        match &window.from {
            CastFrom::ExiledWithSource { owner } => format!(
                "any number of spells from among cards{} exiled with this",
                whose_description(Whose::owned_by(*owner), true)
            ),
            CastFrom::CopiesOf(_) => "any number of spells from among the copies".into(),
            _ => "any number of spells from among those cards".into(),
        }
    } else {
        cards
    };
    let bound = match &window.mana_value {
        Some(CastManaValue::Below(value)) => {
            format!(
                " with mana value less than {}",
                value_description(triggering, value)
            )
        }
        Some(CastManaValue::TotalAtMost(value)) => format!(
            " with total mana value {} or less",
            value_description(triggering, value)
        ),
        None => String::new(),
    };
    let free = match (&window.cost, window.any_number) {
        (PlayCost::WithoutPayingManaCost, false) => " without paying its mana cost".into(),
        (PlayCost::WithoutPayingManaCost, true) => " without paying their mana costs".into(),
        (PlayCost::Mana(cost) | PlayCost::Miracle(cost), false) => {
            format!(
                " by paying {} rather than its mana cost",
                cost_description(cost)
            )
        }
        _ => String::new(),
    };
    let mut text = format!("{found}You may cast {cards}{bound}{free}");
    if window.spending.is_some() {
        text += ", and mana of any type can be spent to cast that spell";
    }
    if window.play_lands {
        text += ". You may play a land card from among them instead";
    }
    if window.leave_stack == crate::state::permission::LeaveStack::ExileInsteadOfGraveyard {
        text += ". If an instant or sorcery spell cast this way would be put into your graveyard, exile it instead";
    }
    if !window.if_none_cast.is_empty() {
        text += &format!(
            ". If you don't, {}",
            effects_description_in(triggering, &window.if_none_cast)
        );
    }
    match window.from {
        CastFrom::UntilNonland => text += ". If you don't cast it this way, put it into your hand",
        CastFrom::Cascade => text += ". Put the exiled cards on the bottom in a random order",
        _ => {}
    }
    text
}

fn effect_description(triggering: TriggerText, effect: &Effect) -> Option<String> {
    use Effect::*;
    Some(match effect {
        SelectTargetRequirement { .. } => return None,
        ChooseDamageSource { effects } => format!(
            "Choose a source of damage. {}",
            effects_description_in(triggering, effects)
        ),
        CreateTokenCopy { of, count, exceptions, tapped, tapped_and_attacking } => copy_description(triggering, of, count, exceptions, *tapped, *tapped_and_attacking),
        BecomeCopy { what, of, exceptions, retain_ability, duration } => {
            let model = selector_description(triggering, of);
            let mut text = match what {
                ObjectSelector::This => format!("This permanent becomes a copy of {model}"),
                _ => format!("Make {} a copy of {model}", selector_description(triggering, what)),
            };
            text.push_str(&copy_exceptions_description(triggering, exceptions));
            if *retain_ability {
                text.push_str(if exceptions.is_empty() { ", except it has this ability" } else { " and it has this ability" });
            }
            if let Some(duration) = duration {
                text.push_str(duration_text(*duration));
            }
            text
        }
        PutCounters { on, kind, amount } => format!("Put {} {} counters on {}", value_description(triggering, amount), counter_description(*kind), selector_description(triggering, on)),
        AddSpellEntryCounters { spell, kind, amount } => format!("{} enters with {} additional {} counters on it", selector_subject(triggering, spell), value_description(triggering, amount), counter_description(*kind)),
        Connive { what } => format!("{} connives", selector_description(triggering, what)),
        ShareAbilities { among, keywords, protection, landwalk, duration } => {
            let mut shared = keywords.names().iter().map(|name| name.to_string()).collect::<Vec<_>>();
            if *protection {
                shared.push("protection".into());
            }
            if *landwalk {
                shared.push("landwalk".into());
            }
            format!("Each of {} gains {} if any of them has it{}", selector_description(triggering, among), shared.join(", "), duration_text(*duration))
        }
        Train => "Put a +1/+1 counter on this creature (training)".into(),
        PutCountersFrom { from, on } => format!("Put the counters of {} on {}", selector_description(triggering, from), selector_description(triggering, on)),
        AddAnotherCounter { what, kind } => format!("Put another {} on {}", kind.map_or_else(|| "counter of a chosen kind".into(), |kind| format!("{} counter", counter_description(kind))), selector_description(triggering, what)),
        MoveCounters { from, to, kind, count } => format!("Move {} {} from {} onto {}", value_description(triggering.targeting_only(), count), kind.map_or_else(|| "counters of a chosen kind".into(), |kind| format!("{} counters", counter_description(kind))), selector_description(triggering, from), selector_description(triggering, to)),
        Sacrifice { who, what, optional, exploit } => match who {
            PlayerSelector::You => format!("{}{}acrifice {}", if *exploit { "Exploit: " } else { "" }, if *optional { "You may s" } else { "S" }, selector_description(triggering, what)),
            _ => format!("{} sacrifices {} they control", player_description(triggering, who), selector_description(triggering, what)),
        },
        Move { what, to, tapped, transformed, attacking, attacking_player, under, with_counters, entry_modifications, linked, optional, library_end, unrevealed, face_down: _, attach_to } => {
            if let Some(end) = library_end { library_placement(&selector_description(triggering, what), *end) }
            else if *unrevealed && *to == ZoneType::Hand { format!("Put {} into its owner's hand without revealing it", selector_description(triggering, what)) }
            else {
                let mut text = move_description(triggering, what, *to, *tapped, *transformed, attacking.then_some(attacking_player.as_ref()), under.as_ref(), with_counters, *linked);
                if *optional { text.insert_str(0, "You may "); }
                match attach_to {
                    Some(AttachHost::Player(player)) => text.push_str(&format!(" attached to {}", player_description(triggering, player))),
                    Some(AttachHost::Permanent(host)) => text.push_str(&format!(" attached to {}", selector_description(triggering, host))),
                    None => {}
                }
                for modification in entry_modifications {
                    text.push_str(". As it enters, ");
                    text.push_str(&continuous_description_in(triggering, &ObjectSelector::Moved, modification, EffectDuration::Indefinite));
                }
                text
            }
        },
        Prepare { what } => format!("Prepare {}", selector_description(triggering, what)),
        Unprepare { what } => format!("Unprepare {}", selector_description(triggering, what)),
        SetClassLevel(level) => format!("Level {level}"),
        Suspect { what } => format!("Suspect {}", selector_description(triggering, what)),
        Harness { what } => format!("Harness {}", selector_description(triggering, what)),
        PhaseOut { what } => format!("Phase out {}", selector_description(triggering, what)),
        Tap { what } => format!("Tap {}", selector_description(triggering, what)),
        Unattach { what } => format!("Unattach {}", selector_description(triggering, what)),
        Untap { what } => format!("Untap {}", selector_description(triggering, what)),
        RemoveAllCounters { from, kind: None } => format!("Remove all counters from {}", selector_description(triggering, from)),
        RemoveAllCounters { from, kind: Some(kind) } => format!("Remove all {} counters from {}", counter_description(*kind), selector_description(triggering, from)),
        RemoveCounters { count, optional, chosen: None, from } => format!(
            "Remove {}{} counters from {}",
            if *optional { "up to " } else { "" },
            value_description(triggering.targeting_only(), count),
            selector_description(triggering, from)
        ),
        RemoveCounters { chosen: Some(kind), from, .. } => format!("Remove a {} counter from {}", counter_description(*kind), selector_description(triggering, from)),
        ApplyContinuous { affected, modification, duration } => continuous_description_in(triggering, affected, modification, *duration),
        OptionalPayment { cost, if_paid, if_declined } => {
            let cost = payment_description(cost);
            format!("You may pay {cost}. If paid: {}. Otherwise: {}", effects_description_in(triggering, if_paid), effects_description_in(triggering, if_declined))
        },
        ExchangeLifeTotals { with } => format!("Exchange life totals with {}",player_description(triggering, with)),
        SetLifeTotal { who, amount } => format!("The life total of {} becomes {}",player_description(triggering, who),value_description(triggering, amount)),
        RevealTopCrossLoseLife { players } => format!("{} each reveal the top card of their library, then each loses life equal to the mana value of the card the other revealed", player_description(triggering, players)),
        DrainLife { amount } => format!("Each opponent loses {0} life and you gain {0} life",value_description(triggering, amount)),
        MillCards { count, player } => {
            let cards = match count {
                EffectValue::Fixed(1) => "a card".into(),
                _ => format!("{} cards", value_description(triggering, count)),
            };
            if *player == PlayerSelector::You {
                format!("Mill {cards}")
            } else {
                format!("{} mills {cards}", player_description(triggering, player))
            }
        },
        MillUntil { player, predicate } => format!("{} reveals cards from the top of their library until they reveal {}, then puts those cards into their graveyard", player_description(triggering, player), predicate_description(predicate, "card")),
        SelectObjects { from: from @ (ObjectSelector::Zone(ZoneType::Hand) | ObjectSelector::ZoneOf { zone: ZoneType::Hand, .. }), predicate, max, random: true, effects, .. } if effects == &[Effect::DiscardCards { what: ObjectSelector::Selected }] && predicate.is_default() => {
            let cards = match max {
                EffectValue::Fixed(1) => "a card".to_string(),
                max => format!("{} cards", value_description(triggering, max)),
            };
            match from {
                ObjectSelector::ZoneOf { player, .. } if *player != PlayerSelector::You => {
                    format!("{} discards {cards} at random", player_description(triggering, player))
                }
                _ => format!("Discard {cards} at random"),
            }
        },
        SelectObjects { from, predicate, max, random: true, effects, if_declined, .. } => format!("Choose {} {} at random from {}: {}. If none: {}", value_description(triggering, max), predicate_description(predicate, "cards"), selector_description(triggering, from), effects_description_in(triggering, effects), effects_description_in(triggering, if_declined)),
        SelectObjects { from, predicate, max_mana_value, max_total_mana_value, exact_mana_value, slots, min, max, distinct_names, effects, if_declined, .. } => {
            let predicate_text = if slots.is_empty() { predicate_description(predicate, "cards") } else { slots.iter().map(|slot| predicate_description(slot, "card")).collect::<Vec<_>>().join(" and/or ") };
            let mv = max_mana_value.as_ref().map(|v| format!(" with mana value {} or less", value_description(triggering, v))).unwrap_or_default();
            let mv = format!("{mv}{}", exact_mana_value.as_ref().map(|v| format!(" with mana value equal to {}", value_description(triggering, v))).unwrap_or_default());
            let mv = format!("{mv}{}", max_total_mana_value.as_ref().map(|v| format!(" with total mana value {} or less", value_description(triggering, v))).unwrap_or_default());
            let names = if *distinct_names { " with different names" } else { "" };
            let wanted = format!("{}{names}{mv} from {}", predicate_text, selector_description(triggering, from));
            let count = value_description(triggering, max);
            // A search bounded by the library's own size is "any number".
            let any_number = matches!(from, ObjectSelector::Zone(ZoneType::Library))
                && matches!(max, EffectValue::Objects { of, .. } if **of == *from);
            let choice = if any_number { format!("any number of {wanted}") } else if *min == SELECT_EXACTLY_MAX { format!("as many {wanted} as {count}") } else { format!("{min}–{count} {wanted}") };
            format!("Choose {choice}: {}. If none chosen: {}", effects_description_in(triggering, effects), effects_description_in(triggering, if_declined))
        }
        TargetClause { requirement, effects } => bounded_return_description(triggering, requirement, effects).unwrap_or_else(|| {
            let count = if requirement.max_x {
                format!("{}–X", requirement.min)
            } else if let Some(bound) = &requirement.max_value {
                format!("{}–{}", requirement.min, value_description(triggering, bound))
            } else if requirement.max == TargetRequirement::ANY_NUMBER {
                if requirement.min == 0 {
                    "any number of".to_string()
                } else {
                    format!("at least {}", requirement.min)
                }
            } else {
                format!("{}–{}", requirement.min, requirement.max)
            };
            format!(
                "Choose {count} {}{}{}{}{}{}",
                target_description(&requirement.spec),
                requirement.together.map_or("", together_description),
                relation_description(requirement.relation),
                requirement
                    .max_mana_value
                    .as_ref()
                    .map(|max| format!(" with mana value at most {}", value_description(triggering, max)))
                    .unwrap_or_default(),
                requirement
                    .division
                    .as_ref()
                    .map(|total| format!(" dividing {}", value_description(triggering, total)))
                    .unwrap_or_default(),
                if effects.is_empty() {
                    String::new()
                } else {
                    let triggering = TriggerText {
                        active_target: Some(&requirement.spec),
                        ..triggering
                    };
                    format!(
                        " for this clause: {}",
                        effects_description_in(triggering, effects)
                    )
                }
            )
        }),
        ChooseValue { kind: crate::state::card::ValueChoiceKind::LifeToPay, effects } => format!("You may pay any amount of life. If you do, {}", effects_description_in(triggering, effects)),
        ChooseValue { kind, effects } => format!("{}. {}", value_choice_description(kind), effects_description_in(triggering, effects)),
        PayLifeBid { token } => format!("Starting with you, each player may pay any amount of life. Repeat until all players in a row pay 0. Each player creates a {token} token for each 1 life they paid"),
        OpponentChoosesRevealed { from, count, effects } => format!("Reveal {}. An opponent chooses {count} of them: {}", selector_description(triggering, from), effects_description_in(triggering, effects)),
        EachPlayerMay { effects } => format!("Each player may: {}", effects_description_in(triggering, effects)),
        DiscardHand { who: PlayerSelector::You } => "Discard your hand".into(),
        DiscardHand { who } => capitalized(format!("{} discards their hand", player_description(triggering, who))),
        Discard { who: PlayerSelector::You, count: EffectValue::Fixed(1) } => "Discard a card".into(),
        Discard { who: PlayerSelector::You, count } => format!("Discard {} cards", value_description(triggering.targeting_only(), count)),
        Discard { who, count: EffectValue::Fixed(1) } => format!("{} discards 1 card", capitalized(player_description(triggering, who))),
        Discard { who, count } => format!("{} discards {} cards", capitalized(player_description(triggering, who)), value_description(triggering.targeting_only(), count)),
        DiscardCards { what: ObjectSelector::Selected } => "Discard the chosen cards".into(),
        DiscardCards { what } => format!("Discard {}", selector_description(triggering, what)),
        Destroy { what, cant_regenerate } => format!("Destroy {}{}",selector_description(triggering, what), if *cant_regenerate { ". It can't be regenerated" } else { "" }),
        Airbend { what: what @ ObjectSelector::Each { clause, .. } } if clause.accepts_zone(ZoneType::Battlefield) => format!("Airbend {}. Their owners may cast them from exile for {{2}}", selector_description(triggering, what)),
        Airbend { what } => format!("Airbend {}. Its owner may cast it from exile for {{2}}",selector_description(triggering, what)),
        GrantPlay { what, until, terms, to_owner, keyword } => {
            let window = match until {
                PlayDuration::ThisTurn => "this turn",
                PlayDuration::ThroughYourNextTurn if *to_owner => "until the end of their next turn",
                PlayDuration::ThroughYourNextTurn => "until the end of your next turn",
                PlayDuration::UntilYourNextEndStep => "until your next end step",
                PlayDuration::WhileInZone => "for as long as they remain exiled",
                PlayDuration::WhileInExileAfterThisTurn => "on a later turn while they remain exiled",
                PlayDuration::WhileControllingSource => "for as long as you control this",
                PlayDuration::WhileSourceOnBattlefield => "for as long as this remains on the battlefield",
                PlayDuration::WhileSourceFunctions => "for as long as this ability functions",
                PlayDuration::UntilAnotherExiledWithSource => "until you exile another card with this",
            };
            let condition = terms.condition.as_ref().map(|c| format!(" if {}", condition_text_in(triggering, c))).unwrap_or_default();
            if terms.leave_stack == LeaveStack::Exile {
                let keyword = if *keyword == Some(PlayKeyword::Harmonize) { "harmonize" } else { "flashback" };
                format!("{} gains {keyword} at its mana cost {window}{condition}", selector_description(triggering, what))
            } else {
                let verb = if terms.play_lands { "play" } else { "cast" };
                let spending = match terms.spending {
                    Some(ManaSpending::AnyColor) => ", spending mana as though it were mana of any color",
                    Some(ManaSpending::AnyType) => ", spending mana as though it were mana of any type",
                    None => "",
                };
                let mut spending = match terms.cost {
                    PlayCost::WithoutPayingManaCost => format!(" without paying its mana cost{spending}"),
                    PlayCost::PayLifeManaValue => format!("{spending}. If you cast a spell this way, pay life equal to its mana value rather than pay its mana cost"),
                    _ => spending.into(),
                };
                if let Some(entry) = &terms.enters_with {
                    spending = format!(
                        "{spending}. A permanent cast this way enters with a {} counter on it",
                        counter_description(*entry)
                    );
                }
                if let Some(increase) = &terms.cost_increase {
                    spending = format!("{spending}. A spell cast this way costs {} more", cost_description(increase));
                }
                if terms.lands_enter_tapped {
                    spending = format!("{spending}. A land played this way enters tapped");
                }
                match (!terms.predicate.is_default()).then_some(&terms.predicate) {
                    None if *to_owner => format!("For each of {}, its owner may {verb} it {window}{condition}{spending}", selector_description(triggering, what)),
                    Some(spells) => format!(
                        "You may cast {} from among {} {window}{condition}{spending}",
                        predicate_description(spells, "spells"),
                        selector_description(triggering, what)
                    ),
                    None => format!("You may {verb} {} {window}{condition}{spending}", selector_description(triggering, what)),
                }
            }
        }
        Remember { what } => format!("Choose {}", selector_description(triggering, what)),
        RecordSourceChoice { what } => format!(
            "Record {} as the chosen creature",
            selector_description(triggering, what)
        ),
        MayLookAtWhileExiled { what, viewer, condition } => format!(
            "{} {} for as long as it remains exiled{}",
            match viewer {
                ExileViewer::You => "You may look at",
                ExileViewer::SourceController => "Each player who controls this permanent may look at",
            },
            selector_description(triggering, what),
            condition.as_ref().map(|condition| format!(" if {}", condition_text_in(triggering, condition))).unwrap_or_default()
        ),
        ExileLinked { chooser, zone, predicate, up_to, terms, player, .. } => format!("{} {} {} {} from {}; {}", match chooser { LinkedChooser::Controller => "You exile", LinkedChooser::Owner => "That player exiles" }, if *up_to { "up to one" } else { "a" }, predicate_description(predicate, "card"), match zone { ZoneType::Battlefield => "they control", ZoneType::Hand => "they reveal from hand", _ => "" }, player_description(triggering, player), match &terms.cost { PlayCost::WaterbendManaValue => "for as long as you control this, you may cast it during your turn by waterbending {X}, where X is its mana value", _ if terms.flash => "during your turn, you may cast it as though it had flash, spending mana of any type", _ => "while this permanent’s controller meets its condition, they may cast it spending mana of any type" }),
        CumulativeUpkeep { each } => format!("Sacrifice this unless you pay {} for each age counter on it", cost_description(each)),
        MayCast(window) => cast_window_description(triggering, window),
        May { effects } if effects.is_empty() => "Do nothing".into(),
        May { effects } => {
            let text = effects_description_in(triggering, effects);
            let non_imperative = matches!(effects.first(),
                Some(ApplyContinuous { .. } | ForPlayer { .. }))
                || matches!(effects.first(), Some(MillCards { player, .. }) if *player != PlayerSelector::You)
                || matches!(text.split_whitespace().next().map(str::to_ascii_lowercase).as_deref(),
                    Some("target" | "this" | "each" | "that" | "the" | "an" | "a" | "its" |
                        "it" | "if" | "when" | "whenever" | "for" | "until" | "as" | "do") | None);
            if non_imperative {
                format!("You may: {text}")
            } else if let Some(rest) = text.strip_prefix("You ") {
                format!("You may {rest}")
            } else {
                let mut chars = text.chars();
                let first = chars.next().unwrap_or_default().to_lowercase();
                format!("You may {first}{}", chars.as_str())
            }
        },
        ChooseOne { options } if any_color_choice(options) => "Add one mana of any color".into(),
        ChooseOne { options } => format!(
            "Choose one — {}",
            options
                .iter()
                .map(|option| {
                    if options.len() >= 3 && option.is_empty() {
                        "decline".into()
                    } else {
                        effects_description_in(triggering, option)
                    }
                })
                .collect::<Vec<_>>()
                .join("; or ")
        ),
        Endure { what, count, .. } => format!("{} endures {}", selector_description(triggering, what), value_description(triggering, count)),
        Amass { subtype, count: EffectValue::Fixed(count), .. } => format!("Amass {subtype}s {count}"),
        Amass { subtype, count, .. } => format!("Amass {subtype}s X, where X is {}", value_description(triggering.targeting_only(), count)),
        ExileMeldPair { partner } => format!("Exile this and {partner}"),
        MeldExiled { result, .. } => format!("Meld them into {result}"),
        Transform { what, may } => format!("{}ransform {}", if *may { "You may t" } else { "T" }, selector_description(triggering, what)),
        SetDayNight(DayNight::Day) => "It becomes day".into(),
        SetDayNight(DayNight::Night) => "It becomes night".into(),
        ControlPlayer { player, duration } => format!("You control {} during their next {}", player_description(triggering, player), match duration {
            crate::state::ability::PlayerControlDuration::NextCombat => "combat phase",
            crate::state::ability::PlayerControlDuration::NextTurn => "turn",
        }),
        TakeExtraTurn { during } if during.is_empty() => "Take an extra turn after this one".into(),
        TakeExtraTurn { during } => format!("Take an extra turn after this one. As that turn begins: {}", effects_description_in(triggering, during)),
        WinGame => "You win the game".into(),
        LoseGame => "You lose the game".into(),
        EndTheTurn => "End the turn".into(),
        AdditionalCombatPhase { followed_by_main: true, .. } => {
            "After this main phase, there is an additional combat phase followed by an additional main phase".into()
        }
        AdditionalCombatPhase { after_main: true, .. } => {
            "After this main phase, there is an additional combat phase".into()
        }
        AdditionalCombatPhase { attackers, .. } => match attackers {
            None => "After this phase, there is an additional combat phase".into(),
            Some(predicate) => format!(
                "After this phase, there is an additional combat phase. Only {} can attack during that combat phase",
                predicate_description(predicate, "creatures")
            ),
        },
        AdditionalStep { step } => format!(
            "There is an additional {} after this step",
            match step {
                crate::state::ability::AdditionalStep::Upkeep => "upkeep step",
                crate::state::ability::AdditionalStep::End => "end step",
            }
        ),
        MayExileTriggeringWithSource => "You may exile it".into(),
        ChooseExiledWithSource { predicate } => format!("Choose a {} exiled with this", predicate_description(predicate, "card")),
        HaveAbilitiesOf { .. } => "This has all activated and triggered abilities of the chosen card".into(),
        NameAndExileFromTargetPlayer { player, count, artifact_only } => {
            let kind = if *artifact_only { "an artifact card" } else { "a card" };
            let limit = count.map_or_else(|| "any number of".into(), |n| format!("up to {n}"));
            format!("Choose {kind} name. Search the graveyard, hand, and library of {} for {limit} cards with that name and exile them. Then that player shuffles", player_description(triggering, player))
        }
        ExileNamed { name, player, count } => {
            let limit = count.map_or_else(|| "any number of".into(), |n| format!("up to {n}"));
            format!("Exile {limit} cards named {name} from the graveyard, hand, and library of {}, then that player shuffles", player_description(triggering, player))
        }
        SearchAndExileNamed { player, named } => format!(
            "Search the graveyard, hand, and library of {} for cards with the same name as {}, exile them, then that player shuffles",
            player_description(triggering, player),
            selector_description(triggering, named),
        ),
        OptionalManaPaymentX { min, max: None, if_paid } if *min == 0 => format!("Choose X. You may pay {{X}}. If you do, {}", effects_description_in(triggering, if_paid)),
        OptionalManaPaymentX { min, max: Some(max), if_paid } if *min == 0 => format!("Choose X, at most {max}. You may pay {{X}}. If you do, {}", effects_description_in(triggering, if_paid)),
        OptionalManaPaymentX { min, max, if_paid } => format!(
            "Choose X, at least {min}{}. You may pay {{X}}. If you do, {}",
            max.map(|max| format!(" and at most {max}")).unwrap_or_default(),
            effects_description_in(triggering, if_paid)
        ),
        EachPlayerChooses { from, own, starting_with_you, chooser, per_chooser, by_you, min, max, max_total_power, effects } => format!(
            "{}{} chooses {}{} from among {}{}{}. Then: {}",
            if *by_you { "You choose for: " } else { "" },
            match (chooser, *starting_with_you) {
                (PlayerSelector::EachPlayer, true) => "Starting with you, each player".into(),
                (chooser, true) => format!("Starting with you, {}", player_description(triggering, chooser)),
                (chooser, false) => player_description(triggering, chooser),
            },
            match (min, max) {
                (_, None) => "any number".to_string(),
                (min, Some(max)) if min == max => value_description(triggering, min),
                (_, Some(max)) => format!("up to {}", value_description(triggering, max)),
            },
            if *per_chooser { " (\"you\" meaning the chooser)" } else { "" },
            selector_description(triggering, from),
            if *own { " they control" } else { "" },
            max_total_power.map_or_else(String::new, |power| format!(" with total power {power} or less")),
            effects_description_in(triggering, effects)
        ),
        GainControl { player, what, duration } => format!("{} gains control of {}{}", player_description(triggering, player), selector_description(triggering, what), match duration { EffectDuration::EndOfTurn => " until end of turn", _ => "" }),
        ExchangeControl { what } => format!("Exchange control of {}", selector_description(triggering, what)),
        CopyTriggeringObject => "Copy it. You may choose new targets for the copy".into(),
        CopySpell { what, exceptions, targets } => {
            let spell = selector_description(triggering, what);
            let mut text = match targets {
                CopyTargets::MayChooseNew | CopyTargets::Set(_) | CopyTargets::Keep => {
                    format!("Copy {spell}")
                }
                CopyTargets::Each(each) => format!(
                    "Copy {spell} for {} it could target",
                    selector_description(triggering, each),
                ),
            };
            text.push_str(&copy_exceptions_description(triggering, exceptions));
            match targets {
                CopyTargets::MayChooseNew => format!("{text}. You may choose new targets for the copy"),
                CopyTargets::Each(_) => format!("{text}. Each copy targets a different one of them"),
                CopyTargets::Set(set) => format!("{text}. The copy targets {}", selector_description(triggering, set)),
                CopyTargets::Keep => text,
            }
        }
        ChangeTarget { what, may_keep } => {
            let what = selector_description(triggering, what);
            if *may_keep {
                format!("You may choose new targets for {what}")
            } else {
                format!("Change the target of {what}")
            }
        },
        WhenYouDo { program, .. } => format!("When you do: {}", trigger_program_description_in(triggering, program)),
        CreateDelayedTrigger { event, frequency, expiry, remember, x, program, intervening_if } => format!(
            "{}{}{}{}{} ({}), {}",
            remember.as_ref().map_or_else(String::new, |what| format!("Remember {}. ", selector_description(triggering, what))),
            x.as_ref().map_or_else(String::new, |x| format!("X is {}. ", value_description(triggering, x))),
            if matches!(event, DelayedEvent::Dies | DelayedEvent::DiesUnderControl(_)) { "When " } else { "" },
            match event {
                DelayedEvent::Dies => "that creature dies".into(),
                DelayedEvent::DiesUnderControl(actor) => match actor {
                    Actor::You => "that creature dies under your control".into(),
                    Actor::Opponent => "that creature dies under an opponent's control".into(),
                    Actor::AnyPlayer => "that creature dies".into(),
                },
                DelayedEvent::Whenever(condition) => condition_description(condition, ""),
                DelayedEvent::OnYourNextTurn(condition) => {
                    format!("{} on your next turn", condition_description(condition, ""))
                }
            },
            match expiry {
                DelayedExpiry::ThisTurn => " this turn",
                DelayedExpiry::UntilYourNextTurn => " until your next turn",
                DelayedExpiry::Never => "",
            },
            match frequency { DelayedFrequency::Once => "once", DelayedFrequency::EachMatch => "each time" },
            match intervening_if {
                Some(condition) => format!("if {}: {}", condition_text_in(triggering, condition), trigger_program_description_in(triggering, program)),
                None => trigger_program_description_in(triggering, program),
            }
        ),
        ForPlayer { player, effects } => format!(
            "{} does this: {}",
            player_description(triggering, player),
            effects_description_in(triggering, effects)
        ),
        RestoreController(_) | BindColor { .. } => return None,
        ForEachColor { effects } => format!(
            "For each color, {}",
            effects_description_in(triggering, effects)
        ),
        ShuffleGraveyardIntoLibrary => "Shuffle your graveyard into your library".to_string(),
        Reveal { what } => format!("Reveal {}", selector_description(triggering, what)),
        RevealUntil {
            predicate,
            count,
            effects,
        } => format!(
            "Reveal cards from the top of your library until you reveal {}: {}",
            match count {
                EffectValue::Fixed(1) => with_indefinite_article(&predicate_description(predicate, "card")),
                count => format!("{} {}s", value_description(triggering, count), predicate_description(predicate, "card")),
            },
            effects_description_in(triggering, effects)
        ),
        ExileUntil { player, until, max_mana_value, effects, .. } => format!(
            "{} exiles cards from the top of their library until they exile {}: {}",
            player_description(triggering, player),
            match &**until {
                ExileStop::Card(predicate) => format!(
                    "a {} card{}",
                    predicate_description(predicate, "card"),
                    max_mana_value.as_deref().map_or_else(String::new, |value| format!(
                        " with mana value {} or less",
                        value_description(triggering, value)
                    ))
                ),
                ExileStop::TotalManaValue(total) => format!("cards with total mana value {total} or greater"),
            },
            effects_description_in(triggering, effects)
        ),
        Paradigm => "Paradigm (if this is the first spell with this name you resolved, you may cast a copy of it at the beginning of each of your first main phases)".into(),
        RevealHandDiscardChosen { player, predicate, optional } => format!("{} reveals their hand. You {} a {} from it; that player discards it", player_description(triggering, player), if *optional { "may choose" } else { "choose" }, predicate_description(predicate, "card")),
        OwnerPutsIntoLibrary { target, top: true, .. } => format!("The owner of {} puts it on their choice of the top or bottom of their library", triggering.chosen(target).unwrap_or_else(|| "that target".into())),
        OwnerPutsIntoLibrary { target, top: false, .. } => format!("The owner of {} puts it into their library second from the top or on the bottom", triggering.chosen(target).unwrap_or_else(|| "that target".into())),
        MayOnceEachTurn { effects } => format!(
            "You may: {}. Do this only once each turn",
            effects_description_in(triggering, effects)
        ),
        If { condition, then, .. } if **condition == Condition::Always => effects_description_in(triggering, then),
        If { condition, then, otherwise } if otherwise.is_empty() => format!("If {}: {}",condition_text_in(triggering, condition),effects_description_in(triggering, then)),
        If { condition, then, otherwise } => format!("If {}: {}. Otherwise: {}",condition_text_in(triggering, condition),effects_description_in(triggering, then),effects_description_in(triggering, otherwise)),
        RepeatWhile { effects, condition, optional } => format!("{}. If {}, {} this process", effects_description_in(triggering, effects), condition_text_in(triggering, condition), if *optional { "you may repeat" } else { "repeat" }),
        DealDamage { amount, what, by, excess_to_controller } => {
            let verb = by.as_ref().map_or_else(
                || "Deal".into(),
                |by| format!("{} deals", selector_subject(triggering, by)),
            );
            let recipient = selector_description(triggering, what);
            let excess = if *excess_to_controller { "; excess damage is dealt to that permanent's controller instead" } else { "" };
            match amount {
                EffectValue::TargetDivision => format!("{verb} divided damage to {recipient}{excess}"),
                EffectValue::Fixed(amount) => format!("{verb} {amount} damage to {recipient}{excess}"),
                EffectValue::X => format!("{verb} X damage to {recipient}{excess}"),
                amount => format!("{verb} X damage to {recipient}, where X is {}{excess}", value_description(triggering, amount)),
            }
        }
        Counter { what, exile_if } => format!("Counter {}{}", selector_description(triggering, what), countered_exile_description(exile_if.as_deref())),
        DrawCards { who: PlayerSelector::You, count } => format!("Draw {} cards", value_description(triggering.targeting_only(), count)),
        DrawCards { who, count } => format!("{} draws {} cards", player_description(triggering, who), value_description(triggering.targeting_only(), count)),
        LoseLife { player, amount } => format!("{} loses {} life",player_description(triggering, player),value_description(triggering, amount)),
        CreateEmblem { key } => {
            let pack = default_content_pack();
            let emblem = pack.emblem_id(key).and_then(|id| pack.definition(id)).expect("registered emblem");
            format!("Get an emblem with “{}”", emblem.printed.text_box)
        },
        CreateToken { token, attach_to: Some(host), .. } => {
            let host = match host {
                AttachHost::Player(player) => player_description(triggering, player),
                AttachHost::Permanent(host) => selector_description(triggering, host),
            };
            format!("{} attached to {host}", token_creation_description("a", false, token, false, false))
        }
        CreateToken { token, count: EffectValue::Fixed(1), tapped_and_attacking, tapped, base_pt: Some(size), attach_to: None } => {
            let (power, toughness) = &**size;
            let read = |value: &EffectValue, name: &str| match value {
                EffectValue::Fixed(n) => (n.to_string(), None),
                value => (name.to_string(), Some(format!("{name} is {}", value_description(triggering, value)))),
            };
            let (p, p_where) = read(power, "X");
            let (t, t_where) = if toughness == power { (p.clone(), None) } else { read(toughness, "Y") };
            let clauses: Vec<_> = p_where.into_iter().chain(t_where).collect();
            let created = token_creation_description(&format!("a {p}/{t}"), false, token, *tapped, *tapped_and_attacking);
            if clauses.is_empty() { created } else { format!("{created}, where {}", clauses.join(" and ")) }
        }
        CreateToken { base_pt: Some(_), .. } => unreachable!("a sized creation makes one token"),
        CreateToken { token, count: EffectValue::Fixed(count), tapped_and_attacking, tapped, base_pt: None, attach_to: None } => token_creation_description(&count.to_string(), *count != 1, token, *tapped, *tapped_and_attacking),
        CreateToken { token, count, tapped_and_attacking, tapped, base_pt: None, attach_to: None } => format!("{}, where X is {}",token_creation_description("X", true, token, *tapped, *tapped_and_attacking),value_description(triggering.targeting_only(), count)),
        GainLife { who: PlayerSelector::You, amount: EffectValue::Fixed(amount) } => format!("You gain {amount} life"),
        GainLife { who: PlayerSelector::You, amount } => format!("You gain life equal to {}", value_description(triggering, amount)),
        GainLife { who, amount } => format!("{} gains {} life", capitalized(player_description(triggering, who)), value_description(triggering, amount)),
        ChangeSpeed { player, delta, .. } if *delta >= 0 => format!("Increase {} speed by {delta}", possessive(&player_description(triggering, player))),
        ChangeSpeed { player, delta, .. } => format!("Decrease {} speed by {}", possessive(&player_description(triggering, player)), -(*delta as i32)),
        Fight { first, second } => format!("{} fights {}", selector_description(triggering, first), selector_description(triggering, second)),
        ShuffleIntoLibrary { player, what } => format!(
            "{} shuffles {} into their library",
            player_description(triggering, player),
            selector_description(triggering, what)
        ),
        ShuffleLibrary => "Shuffle your library".into(),
        ShuffleAndPlace { what, end } => {
            let what = selector_description(triggering, what);
            let place = library_placement(&what, *end).replacen("Put", "put", 1);
            format!("Shuffle your library except {what}, then {place}")
        }
        Repeat { count, effect } => format!("Repeat {} times: {}", value_description(triggering.targeting_only(), count), effects_description_in(triggering, std::slice::from_ref(effect))),
        OnNthResolutionThisTurn { n, effect } => format!("If this is resolution {n} of this ability this turn: {}",effects_description_in(triggering, std::slice::from_ref(effect))),
        Scry { count } => format!("Scry {count}"),
        ManifestDread => "Manifest dread".into(),
        SeparatePiles { look, public: true } => format!("Reveal the top {look} cards of your library. An opponent separates them into two piles. Put one pile into your hand and the other into your graveyard."),
        SeparatePiles { look, public: false } => format!("Separate the top {look} cards into face-up and face-down piles. An opponent chooses one for your hand. Put the other in your graveyard."),
        Proliferate => "Proliferate".into(),
        RememberChoice { on } => format!(
            "{} remembers the choice",
            selector_description(triggering, on)
        ),
        AddCounterOfEachKind { what } => format!("For each kind of counter on {}, give it another counter of that kind", selector_description(triggering, what)),
        FlipCoins { count: 1 } => "Flip a coin".into(),
        FlipCoins { count } => format!("Flip {count} coins"),
        RollDie { sides } => format!("Roll a d{sides}"),
        Surveil { count } => format!("Surveil {}", value_description(triggering.targeting_only(), count)),
        RevealLibraryTop => "Reveal the top card of your library".into(),
        PutTopCardsInHand { count } => format!("Put the top {count} cards of your library into your hand"),
        Learn => "Learn: you may reveal a Lesson you own from outside the game and put it into your hand, or discard a card to draw a card, or decline".into(),
        CounterUnlessPays { what, cost, x, exile_if, if_paid } => format!("Counter {} unless its controller pays {}{}{}{}",selector_description(triggering, what),payment_description(cost), x.as_ref().map_or_else(String::new, |x| format!(", where X is {}", value_description(triggering, x))), countered_exile_description(exile_if.as_deref()), if if_paid.is_empty() { String::new() } else { format!(". If they do, {}", effects_description(if_paid)) }),
        Earthbend { count, what } => { let count = value_description(triggering.targeting_only(), count); format!("Earthbend {count} {}: it becomes a 0/0 creature with haste that's still a land; put {count} +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped",selector_description(triggering, what)) },
        AddOneColorManaValue { amount, chosen_color, creature_purposes, restriction } => {
            let color = if *chosen_color { "the chosen color" } else { "any one color" };
            let mut description = format!("Add X mana of {color}, where X is {}", value_description(triggering, amount));
            if !creature_purposes.is_empty() {
                let uses: Vec<_> = creature_purposes.iter().map(|p| match p {
                    crate::state::mana::CreatureManaPurpose::Cast => "cast a creature spell",
                    crate::state::mana::CreatureManaPurpose::Activate => "activate an ability of a creature source",
                    crate::state::mana::CreatureManaPurpose::CastSpell => "cast a spell",
                    crate::state::mana::CreatureManaPurpose::ActivateSource => "activate an ability of a source",
                }).collect();
                description.push_str(&format!("; spend only to {} of the chosen type", uses.join(" or ")));
            }
            if let Some(restriction) = restriction {
                description.push_str(&format!("; spend only on {}", restriction.describe()));
            }
            description
        },
        AddManaCombination { amount, colors, restriction } => format!("Add X mana in any combination of {}, where X is {}{}", colors.iter().map(|color| format!("{{{}}}", color.symbol())).collect::<Vec<_>>().join(" and/or "), value_description(triggering, amount), restriction.as_ref().map_or_else(String::new, |r| format!(". Spend this mana only on {}", r.describe()))),
        AddManaPerColor { predicate } => format!("Add one mana of each color among {} you control", predicate_description(predicate, "permanents")),
        AddManaOfType { of: ManaTypeSource::ColorsAmong(predicate) } => format!("Add one mana of any color among {} you control", predicate_description(predicate, "permanents")),
        AddManaOfType { of: ManaTypeSource::ColorsOfExiledWithSource } => "Add one mana of any of the exiled cards' colors".to_string(),
        AddManaOfType { of: ManaTypeSource::CouldProduce(predicate) } => format!("Add one mana of any type that a {} you control could produce", predicate_description(predicate, "permanent")),
        AddMana { mana, amount: EffectValue::Fixed(1), until_end_of_combat } => format!("Add {}{}",mana_description(mana),if *until_end_of_combat { ". This mana lasts until end of combat" } else { "" }),
        AddMana { mana, amount, until_end_of_combat } => format!("Add {} for each of {}{}", mana_description(mana), value_description(triggering, amount), if *until_end_of_combat { ". This mana lasts until end of combat" } else { "" }),
        Attach { attachment, what, optional } => format!("{} {} to {}", if *optional { "You may attach" } else { "Attach" },if attachment.is_this() { "this".into() } else { selector_description(triggering, attachment) },selector_description(triggering, what)),
        DistributeCountersToTappedOpponentCreatures { kind, count } => format!("Distribute {count} {} counters among any number of tapped creatures your opponents control",counter_description(*kind)),
        ForEachTarget { effects } => format!("For each chosen target: {}",effects_description_in(triggering, effects)),
        Simultaneously { effects } => format!("At the same time: {}",effects_description_in(triggering, effects)),
    })
}

/// "Create a token that's a copy of this[, except …]" (CR 707.9).
fn copy_description(
    triggering: TriggerText,
    of: &ObjectSelector,
    count: &EffectValue,
    exceptions: &[CopyException<EffectValue>],
    tapped: bool,
    tapped_and_attacking: bool,
) -> String {
    let entry = if tapped_and_attacking {
        "tapped and attacking "
    } else if tapped {
        "tapped "
    } else {
        ""
    };
    let tokens = if *count == EffectValue::Fixed(1) {
        format!("a {entry}token that's a copy")
    } else {
        format!(
            "{} {entry}tokens that are copies",
            value_description(triggering.targeting_only(), count)
        )
    };
    let mut text = match of {
        ObjectSelector::Each { clause, .. } if clause.accepts_zone(ZoneType::Battlefield) => {
            format!(
                "For {}, create {tokens} of it",
                selector_description(triggering, of)
            )
        }
        _ => format!(
            "Create {tokens} of {}",
            selector_description(triggering, of)
        ),
    };
    text.push_str(&copy_exceptions_description(triggering, exceptions));
    text
}

/// ", except it … and it …" for a copy's exceptions (CR 707.9), or nothing.
fn copy_exceptions_description(
    triggering: TriggerText,
    exceptions: &[CopyException<EffectValue>],
) -> String {
    let mut text = String::new();
    for (index, exception) in exceptions.iter().enumerate() {
        // "It …", lowercased after "except".
        let phrase = continuous_description_in(
            triggering,
            &ObjectSelector::Triggering,
            &exception.modification(),
            EffectDuration::Indefinite,
        );
        text.push_str(if index == 0 { ", except " } else { " and " });
        text.push_str(&phrase[..1].to_lowercase());
        text.push_str(&phrase[1..]);
        if matches!(exception, CopyException::GrantStaticIfAbsent(_)) {
            text.push_str(" if the copied object has no such ability");
        }
    }
    text
}

/// A selector outside any trigger.
pub(crate) fn object_selector_description(selector: &ObjectSelector) -> String {
    selector_description(TriggerText::symbolic("permanent"), selector)
}

/// "Except it … and it …" for retained copy exceptions.
pub(crate) fn copy_exceptions_text(exceptions: &[CopyException]) -> String {
    let exceptions: Vec<CopyException<EffectValue>> = exceptions
        .iter()
        .map(|exception| exception.map(|amount| EffectValue::Fixed(*amount)))
        .collect();
    let text = copy_exceptions_description(TriggerText::symbolic("permanent"), &exceptions);
    capitalized(text.trim_start_matches(", ").to_owned())
}

/// "create 2 token copies of Cadet, except it …": a proposed copy creation
/// whose count and exceptions are already resolved. The copied name is the
/// copiable value a viewer sees on the original (CR 707.2); a nameless one
/// (a face-down permanent's, CR 708.2) reads as such.
pub(crate) fn token_copies_description(
    count: i32,
    copied_name: &str,
    exceptions: &[CopyException],
) -> String {
    let copies = if count == 1 { "copy" } else { "copies" };
    let name = if copied_name.is_empty() {
        "a nameless permanent"
    } else {
        copied_name
    };
    let exceptions: Vec<CopyException<EffectValue>> = exceptions
        .iter()
        .map(|exception| exception.map(|amount| EffectValue::Fixed(*amount)))
        .collect();
    format!(
        "create {count} token {copies} of {name}{}",
        copy_exceptions_description(TriggerText::symbolic("permanent"), &exceptions)
    )
}

/// One sentence for a continuous effect: whom, what, how long.
pub(super) fn continuous_description(
    affected: &ObjectSelector,
    modification: &Modification<EffectValue>,
    duration: EffectDuration,
) -> String {
    continuous_description_in(
        TriggerText::symbolic("permanent"),
        affected,
        modification,
        duration,
    )
}

fn duration_text(duration: EffectDuration) -> &'static str {
    match duration {
        EffectDuration::EndOfTurn => " until end of turn",
        EffectDuration::Indefinite => "",
        EffectDuration::WhileYouControlSource => " for as long as you control this",
        EffectDuration::UntilYourNextTurn => " until your next turn",
        EffectDuration::UntilEndOfYourNextTurn => " until the end of your next turn",
        EffectDuration::UntilSourceCastFromExile => " until the source card is cast from exile",
        EffectDuration::ControllersNextUntapStep => " during its controller's next untap step",
        EffectDuration::YourNextUntapStep => " during your next untap step",
        EffectDuration::WhileSourceOnBattlefield => {
            " for as long as this remains on the battlefield"
        }
        EffectDuration::WhileSourceTapped => " for as long as this remains tapped",
        EffectDuration::WhileAffectedHasCounter(_) => " for as long as it has such a counter",
        EffectDuration::EndOfCombat => " until end of combat",
        EffectDuration::WhileYouControlAffected => " until you lose control of it",
    }
}

fn spell_cost_description(
    subject: &str,
    modifier: &CostModification,
    one_shot: bool,
    until: &str,
) -> String {
    let (caster, possessive) = if subject == "You" {
        ("you", "your")
    } else {
        (subject, "their")
    };
    let noun = if one_shot { "spell" } else { "spells" };
    let (spells, origin) = match &modifier.subject {
        CostSubject::Spells { predicate, origin } => {
            (predicate_description(predicate, noun), *origin)
        }
        _ => (noun.to_owned(), CastOrigin::Any),
    };
    let origin = match origin {
        CastOrigin::Any => String::new(),
        CastOrigin::OutsideHand => format!(" from anywhere other than {possessive} hand"),
        CastOrigin::Graveyard => format!(" from {possessive} graveyard"),
    };
    let condition = modifier
        .condition
        .as_ref()
        .map(|condition| format!("if {}, ", condition_text("spell", condition)))
        .unwrap_or_default();
    let article = if one_shot { "the next " } else { "" };
    let spells = format!("{article}{spells} {caster} cast{origin}");
    let costs = if one_shot { "costs" } else { "cost" };
    let change = cost_change_description(&modifier.change, costs, "", "cast");
    format!("{condition}{spells} {change}{until}")
}

/// "costs {1} less[purpose]": the predicate of a cost modifier's sentence.
/// `verb` is how an alternative cost is used ("cast", "activated").
fn cost_change_description(change: &CostChange, costs: &str, purpose: &str, verb: &str) -> String {
    let price = |amount: &ManaAmount, direction: &str, floor: &str| match amount {
        ManaAmount::Generic(EffectValue::Fixed(n)) => {
            format!("{costs} {{{n}}} {direction}{purpose}{floor}")
        }
        ManaAmount::Generic(amount) => format!(
            "{costs} {{X}} {direction}{purpose}{floor}, where X is {}",
            describe_value(amount)
        ),
        ManaAmount::Mana(cost) => format!(
            "{costs} {} {direction}{purpose}{floor}",
            cost_description(cost)
        ),
    };
    match change {
        CostChange::Reduce {
            amount,
            minimum_mana,
        } => {
            let floor = if *minimum_mana == 0 {
                String::new()
            } else {
                format!(", to a minimum of {{{minimum_mana}}}")
            };
            price(amount, "less", &floor)
        }
        CostChange::Increase(amount) => price(amount, "more", ""),
        CostChange::Alternative(cost) => format!(
            "can be {verb} for {} instead of the mana cost",
            cost_description(cost)
        ),
        CostChange::Loyalty(change) => format!("{costs} {change:+} loyalty{purpose}"),
    }
}

/// A cost modifier an activated ability carries for its own activation.
fn ability_cost_modification_description(modifier: &CostModification) -> String {
    let change = cost_change_description(&modifier.change, "costs", " to activate", "activated");
    let condition = modifier
        .condition
        .as_ref()
        .map(|condition| format!(" if {}", condition_text("permanent", condition)))
        .unwrap_or_default();
    let target = match &modifier.target {
        None => String::new(),
        Some(CostTarget::This) => " if it targets this".into(),
        Some(CostTarget::Matching {
            predicate,
            whose,
            per,
        }) => {
            let noun = predicate_description(predicate, "permanent");
            let whose = whose_description(*whose, false);
            match per {
                Some(property) => format!(
                    " for each {} the {noun}{whose} it targets",
                    target_unit_description(*property)
                ),
                None => format!(" if it targets {}{whose}", with_indefinite_article(&noun)),
            }
        }
    };
    format!("This ability {change}{condition}{target}")
}

/// The unit a per-target price counts, with its preposition.
fn target_unit_description(property: ObjectProperty) -> String {
    match property {
        ObjectProperty::Counters(kind) => format!("{} counter on", counter_description(kind)),
        ObjectProperty::Colors => "color of".into(),
        other => format!("{other:?} of"),
    }
}

/// An activated ability as printed: "[cost]: [effects]. [riders]" (CR 602.1).
/// Both structs are destructured in full so a new field fails to compile until
/// it is described.
pub(crate) fn activated_ability_description(ability: &ActivatedAbilityDefinition) -> String {
    let ActivatedAbilityDefinition {
        costs,
        cost_modifications,
        zone,
        cycling,
        ninjutsu,
        equip,
        mana_cost,
        waterbend,
        x_min,
        cant_be_copied,
        restrictions,
        effects,
        modal,
    } = ability;
    let ActivationRestrictions {
        sorcery_timing,
        own_turn_only,
        before_attackers,
        condition,
        once_only,
        once_each_turn,
        exhaust,
        power_up,
    } = restrictions;

    let prefix: String = [
        (*exhaust, "Exhaust — "),
        (*power_up, "Power-up — "),
        (*equip, "Equip — "),
        (*cycling, "Cycling — "),
        (*ninjutsu, "Ninjutsu — "),
    ]
    .into_iter()
    .filter_map(|(applies, label)| applies.then_some(label))
    .collect();

    let mana = cost_description(mana_cost);
    let mana = if *waterbend {
        Some(format!("Waterbend {mana}"))
    } else {
        (mana != "{0}").then_some(mana)
    };
    let mut paid: Vec<String> = mana
        .into_iter()
        .chain(costs.iter().map(printed_cost_description))
        .collect();
    if paid.is_empty() {
        paid.push("{0}".into());
    }
    // A modal row is one bullet of its printed ability (CR 700.2a).
    let choice = if *modal { "Choose one — • " } else { "" };
    let mut text = format!(
        "{prefix}{}: {choice}{}",
        paid.join(", "),
        effects_description(effects)
    );

    let mut riders: Vec<String> = cost_modifications
        .iter()
        .map(ability_cost_modification_description)
        .collect();
    match x_min {
        0 => {}
        1 => riders.push("X can't be 0".into()),
        n => riders.push(format!("X must be at least {n}")),
    }
    if *cant_be_copied {
        riders.push("This ability can't be copied".into());
    }
    match zone {
        ActivationZone::Battlefield => {}
        ActivationZone::Hand => riders.push("Activate only from your hand".into()),
        ActivationZone::Graveyard => riders.push("Activate only from your graveyard".into()),
        ActivationZone::Exile => riders.push("Activate only if this card is exiled".into()),
    }
    if *sorcery_timing {
        riders.push("Activate only as a sorcery".into());
    }
    if *own_turn_only {
        riders.push("Activate only during your turn".into());
    }
    if *before_attackers {
        riders.push("Activate only before attackers are declared".into());
    }
    if let Some(condition) = condition {
        riders.push(format!(
            "Activate only if {}",
            condition_text("permanent", condition)
        ));
    }
    if *once_only {
        riders.push("Activate only once".into());
    }
    if *once_each_turn {
        riders.push("Activate only once each turn".into());
    }
    for rider in riders {
        text.push_str(". ");
        text.push_str(&rider);
    }
    text
}

fn continuous_description_in(
    triggering: TriggerText,
    affected: &ObjectSelector,
    modification: &Modification<EffectValue>,
    duration: EffectDuration,
) -> String {
    let subject = selector_subject(triggering, affected);
    modification_sentence(triggering, &subject, affected, modification, duration)
}

/// [`continuous_description_in`] for a subject already put in words: a static's
/// scope has no selector of its own.
fn modification_sentence(
    triggering: TriggerText,
    subject: &str,
    affected: &ObjectSelector,
    modification: &Modification<EffectValue>,
    duration: EffectDuration,
) -> String {
    let until = duration_text(duration);
    let amount = |value: &EffectValue| match value {
        EffectValue::Fixed(n) => format!("{n:+}"),
        other => format!("+({})", value_description(triggering, other)),
    };
    let base = |value: &EffectValue| match value {
        EffectValue::Fixed(n) => n.to_string(),
        other => value_description(triggering, other),
    };
    match modification {
        Modification::Copy(values) => format!(
            "{subject} becomes a copy of {}{until}",
            values.definition.name
        ),
        Modification::StateBasedActionDoesntApply(action) => {
            let permanents = match affected {
                ObjectSelector::This => "this permanent".to_owned(),
                ObjectSelector::Players(PlayerSelector::You) => "permanents you control".to_owned(),
                _ => format!("permanents {subject} controls"),
            };
            format!(
                "{} doesn't apply to {permanents}{until}",
                state_based_action_description(*action)
            )
        }
        Modification::SetName(name) => format!("{subject} is named {name}{until}"),
        Modification::SetCreatureTypes(types) => {
            format!("{subject} becomes {}{until}", types.join(" "))
        }
        Modification::RemoveTypes(types) => format!(
            "{subject} isn't {}{until}",
            types
                .iter()
                .map(|t| format!("a {}", card_type(*t)))
                .collect::<Vec<_>>()
                .join(" or ")
        ),
        Modification::AddTypes(types) => format!(
            "{subject} is also {}{until}",
            types
                .iter()
                .map(|t| card_type(*t))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        Modification::SetTypes { types, subtypes } => format!(
            "{subject} becomes {} — {}{until}",
            types
                .iter()
                .map(|t| card_type(*t))
                .collect::<Vec<_>>()
                .join(" "),
            subtypes.join(" ")
        ),
        Modification::SetColors(colors) => format!(
            "{subject} becomes {}{until}",
            colors
                .iter()
                .map(|c| format!("{c:?}").to_lowercase())
                .collect::<Vec<_>>()
                .join(" and ")
        ),
        Modification::SetChosenColor => format!("{subject} becomes the chosen color{until}"),
        Modification::AddChosenColor => {
            format!("{subject} becomes the chosen color in addition to its other colors{until}")
        }
        Modification::GrantEmbalm => format!("{subject} gains embalm{until}"),
        Modification::TriggersAdditionalTime => format!(
            "If a triggered ability of {subject} triggers, that ability triggers an additional time{until}"
        ),
        Modification::AddChosenCreatureType => {
            format!("{subject} becomes the chosen creature type{until}")
        }
        Modification::NoManaCost => format!("{subject} has no mana cost{until}"),
        Modification::AddColors(colors) => format!(
            "{subject} is also {}{until}",
            colors
                .iter()
                .map(|c| format!("{c:?}").to_lowercase())
                .collect::<Vec<_>>()
                .join(" and ")
        ),
        Modification::GrantActivated(ability) => {
            format!(
                "{subject} gains ‘{}’{until}",
                activated_ability_description(ability)
            )
        }
        Modification::GrantTriggered(ability) => format!(
            "{subject} gains ‘{}’{until}",
            triggered_ability_description(ability, "attached creature")
        ),
        Modification::GrantStatic(ability) if **ability == StaticAbility::CantBeCountered => {
            format!("{subject} can't be countered{until}")
        }
        Modification::GrantStatic(ability)
            if matches!(
                ability.as_ref(),
                StaticAbility::Restriction(StaticRestriction {
                    kind: Restriction::CantBlock,
                    scope: StaticScope::This,
                    unless: None,
                })
            ) =>
        {
            format!("{subject} can't block{until}")
        }
        Modification::GrantStatic(ability) => match ability.as_ref() {
            // `text_observation` strips "You: " from this form for player plates.
            StaticAbility::Protection(quality) => format!(
                "{subject}: protection from {}{until}",
                static_ability::protection_quality(*quality)
            ),
            ability => {
                let gains = if subject == "You" { "gain" } else { "gains" };
                format!(
                    "{subject} {gains} ‘{}’{until}",
                    static_ability_description(ability)
                )
            }
        },
        Modification::SwitchPt => format!("Switch {subject}'s power and toughness{until}"),
        Modification::AddSubtypes(subtypes) => format!(
            "{subject} becomes {} in addition to its other types{until}",
            subtypes.join(" ")
        ),
        Modification::LoseLandTypes => format!("{subject} loses all land types{until}"),
        Modification::BecomeCreature => {
            format!("{subject} becomes a creature in addition to its other types{until}")
        }
        Modification::Nonlegendary => format!("{subject} isn't legendary{until}"),
        Modification::Legendary => format!("{subject} is legendary{until}"),
        Modification::AddKeywords(keywords) => {
            format!("{subject} gains {}{until}", keywords_description(keywords))
        }
        Modification::LoseNonManaAbilities => {
            format!("{subject} loses all abilities except mana abilities{until}")
        }
        Modification::LoseAllAbilities => format!("{subject} loses all abilities{until}"),
        Modification::Firebending(n) => format!("{subject} gains firebending {n}{until}"),
        Modification::SetBasePt { power, toughness } => {
            let stats = match (power, toughness) {
                (Some(EffectValue::Fixed(p)), Some(EffectValue::Fixed(t))) => {
                    format!("base power and toughness {p}/{t}")
                }
                (Some(p), Some(t)) if base(p) == base(t) => {
                    format!("base power and toughness each equal to {}", base(p))
                }
                (Some(p), Some(t)) => format!(
                    "base power equal to {} and base toughness equal to {}",
                    base(p),
                    base(t)
                ),
                (Some(p), None) => format!("base power equal to {}", base(p)),
                (None, Some(t)) => format!("base toughness equal to {}", base(t)),
                (None, None) => "unchanged base power and toughness".to_owned(),
            };
            format!("{subject} has {stats}{until}")
        }
        Modification::ModifyPt { power, toughness } => {
            format!(
                "{subject} gets {}/{}{until}",
                amount(power),
                amount(toughness)
            )
        }
        Modification::Restriction(kind) => match kind {
            Restriction::CantActivateNonmanaAbilities => {
                format!("{subject}'s nonmana abilities can't be activated{until}")
            }
            Restriction::CantAttackOrBlock => format!("{subject} can't attack or block{until}"),
            Restriction::DoesntUntap if duration == EffectDuration::YourNextUntapStep => {
                format!("{subject} doesn't untap during your next untap step")
            }
            Restriction::DoesntUntap if duration == EffectDuration::ControllersNextUntapStep => {
                format!("{subject} doesn't untap during its controller's next untap step")
            }
            Restriction::DoesntUntap => {
                format!("{subject} doesn't untap during its controller's untap step{until}")
            }
            Restriction::CantBecomeUntapped => format!("{subject} can't become untapped{until}"),
            Restriction::CantBeBlocked => format!("{subject} can't be blocked{until}"),
            Restriction::CantBeBlockedByMoreThanOne => {
                format!("{subject} can't be blocked by more than one creature{until}")
            }
            Restriction::MinBlockers(count) => {
                format!("{subject} can't be blocked except by {count} or more creatures{until}")
            }
            Restriction::CantBeAttackedByMoreThanOne => {
                format!("{subject} can't be attacked by more than one creature each combat{until}")
            }
            Restriction::CantBeAttacked => format!("{subject} can't be attacked{until}"),
            Restriction::CantHaveCountersPutOnIt => {
                format!("{subject} can't have counters put on it{until}")
            }
            Restriction::CantBeSacrificed => format!("{subject} can't be sacrificed{until}"),
            Restriction::AttacksEachCombat => {
                format!("{subject} attacks each combat if able{until}")
            }
            Restriction::CantBlock => format!("{subject} can't block{until}"),
            Restriction::CantBeBeamedUp => format!("{subject} can't be beamed up{until}"),
            Restriction::CantPhaseIn => format!("Permanents can't phase in{until}"),
            Restriction::BlocksEachCombat => format!("{subject} blocks each combat if able{until}"),
            Restriction::CantAttackAlone => format!("{subject} can't attack alone{until}"),
            Restriction::CantAttack => format!("{subject} can't attack{until}"),
            Restriction::CantAttackYou => format!("{subject} can't attack you{until}"),
            Restriction::CantBlockYourCreatures => {
                format!("{subject} can't block creatures you control{until}")
            }
            Restriction::CantActivateAbilities => {
                format!("{subject}'s activated abilities can't be activated{until}")
            }
            Restriction::MustBeBlocked => format!("{subject} must be blocked if able{until}"),
            Restriction::MustBeBlockedByAllAble => format!(
                "All creatures able to block {}{until} do so",
                subject.to_lowercase()
            ),
        },
        Modification::Saddled => format!("{subject} becomes saddled{until}"),
        Modification::LoseKeywords(keywords) => {
            format!("{subject} loses {}{until}", keywords_description(keywords))
        }
        Modification::Replacement(replacement) => {
            continuous_replacement_description(triggering, affected, replacement, subject, until)
        }
        Modification::KeepUnspentMana(color) => format!(
            "{subject} don't lose unspent {} mana as steps and phases end{until}",
            format!("{color:?}").to_lowercase()
        ),
        Modification::LoyaltyAtInstantSpeed(predicate) => {
            let permanents = predicate_description(predicate, "permanents");
            match affected {
                ObjectSelector::Players(PlayerSelector::You) => format!("You may activate loyalty abilities of {permanents} you control any time you could cast an instant{until}"),
                ObjectSelector::This => format!("The affected player may activate loyalty abilities of {permanents} they control any time they could cast an instant{until}"),
                _ => format!("{subject} may activate loyalty abilities of {permanents} they control any time they could cast an instant{until}"),
            }
        }
        Modification::AdditionalLandPlay => format!("{subject} may play an additional land{until}"),
        Modification::SpellCost(modifier) => {
            spell_cost_description(subject, modifier, false, until)
        }
        Modification::NextSpellCost(modifier) => {
            spell_cost_description(subject, modifier, true, until)
        }
        Modification::NextSpellFree(predicate) => {
            let spells = predicate_description(predicate, "spell");
            format!(
                "the next {spells} {subject} cast can be cast without paying its mana cost{until}"
            )
        }
        Modification::NextSpellHasStorm(predicate) => {
            let spells = predicate_description(predicate, "spell");
            format!("the next {spells} {subject} cast has storm{until}")
        }
        Modification::CreatureRule(rule) => {
            format!("{subject} {}{until}", creature_rule_description(*rule, false))
        }
        Modification::BlockRestriction(restriction) => match restriction.as_ref() {
            BlockRestriction::CantBeBlockedBy(predicate) => {
                let blockers = predicate_description(predicate, "creatures");
                format!("{subject} can't be blocked by {blockers}{until}")
            }
            BlockRestriction::CantBlock(predicate) => {
                let attackers = predicate_description(predicate, "creatures");
                format!("{subject} can't block {attackers}{until}")
            }
        },
        Modification::NextCreatureCastFlash => {
            let this_turn = match duration {
                EffectDuration::EndOfTurn => " this turn",
                _ => until,
            };
            format!(
                "the next creature card {subject} play{this_turn} can be played as though it had flash"
            )
        }
        Modification::CantActivatePowerUp => {
            format!("{subject} can't activate power-up abilities{until}")
        }
        Modification::LifeTotalCantChange => {
            format!("{subject}: life total can't change{until}")
        }
        Modification::CantGainLife => format!("{subject} can't gain life{until}"),
        Modification::CantDraw => format!("{subject} can't draw cards{until}"),
        Modification::CastOnlyFromHand => {
            format!("{subject} can cast spells only from their hand{until}")
        }
        Modification::CastOnlyAsSorcery => {
            format!("{subject} can cast spells only any time they could cast a sorcery{until}")
        }
        Modification::CantCastOrActivateNonmana => {
            format!("{subject} can't cast spells or activate nonmana abilities{until}")
        }
        Modification::FirstCoinFlipWins => {
            format!("The first time {subject} flips a coin each turn, they win the flip{until}")
        }
        Modification::ReuseExhaustOnceEachTurn => format!(
            "During their turn, {subject} may reuse an exhaust ability if they have begun none this turn{until}"
        ),
        Modification::ExtraPowerUpActivation => format!(
            "{subject} may activate each power-up ability of their permanents one more time{until}"
        ),
        Modification::SeesOpponentsHands => {
            format!("{subject} sees their opponents' hands{until}")
        }
        Modification::PayLifeForMana(color) => format!(
            "{subject} may pay 2 life for each {} mana in a cost they pay{until}",
            format!("{color:?}").to_lowercase()
        ),
        Modification::SpendAnyManaToCast(spells) => format!(
            "{subject} may spend mana as though it were mana of any type to cast {}{until}",
            predicate_description(spells, "spells")
        ),
        Modification::DamageLifeFloor => format!(
            "damage that would reduce {subject}'s life total to less than 1 reduces it to 1 instead{until}"
        ),
        Modification::CantLoseAndOpponentsCantWin => {
            let possessive = match affected {
                ObjectSelector::Players(PlayerSelector::You) => "your",
                _ => "their",
            };
            format!("{subject} can't lose the game and {possessive} opponents can't win the game{until}")
        }
        Modification::CantCastMoreThan { spells, each_turn } => format!(
            "{subject} can't cast more than {each_turn} of {} each turn{until}",
            predicate_description(spells, "spells")
        ),
        Modification::CantCast(spells) => format!(
            "{subject} can't cast {}{until}",
            predicate_description(spells, "spells")
        ),
        Modification::Hexproof => {
            let has = if subject == "You" { "have" } else { "has" };
            format!("{subject} {has} hexproof{until}")
        }
        Modification::Control => {
            format!("You control {}{until}", subject.to_lowercase())
        }
        Modification::HasAbilitiesOfSource => {
            format!("{subject} has all activated and triggered abilities of the chosen card")
        }
        Modification::AllCreatureTypes => format!("{subject} has all creature types{until}"),
        Modification::MaxHandSize(change) => {
            let whose = match affected {
                ObjectSelector::Players(PlayerSelector::You) => "Your".to_string(),
                ObjectSelector::This => "The affected player's".to_string(),
                _ => format!("{subject}'s"),
            };
            match change {
                MaxHandSize::Set(size) => format!("{whose} maximum hand size is {size}{until}"),
                MaxHandSize::Adjust(delta) => {
                    let verb = if *delta < 0 { "reduced" } else { "increased" };
                    format!(
                        "{whose} maximum hand size is {verb} by {}{until}",
                        delta.unsigned_abs()
                    )
                }
                MaxHandSize::Unlimited => match affected {
                    ObjectSelector::Players(PlayerSelector::You) => format!("You have no maximum hand size{until}"),
                    ObjectSelector::This => format!("no maximum hand size{until}"),
                    _ => format!("{subject} has no maximum hand size{until}"),
                },
            }
        }
        Modification::DamageCantBePrevented(kind) => {
            let damage = match kind {
                DamageKind::Any => "Damage",
                DamageKind::Combat => "Combat damage",
                DamageKind::Noncombat => "Noncombat damage",
            };
            format!("{damage} can't be prevented{until}")
        }
        Modification::EachCreatureAttacksAndAvoidsController => format!(
            "Each creature attacks each combat if able and attacks a player other than {} if able{until}",
            if affected.is_you() { "you" } else { "the effect's controller" }
        ),
        Modification::NothingCanBeCountered => {
            format!("Spells and abilities can't be countered{until}")
        }
    }
}

fn continuous_replacement_description(
    triggering: TriggerText,
    affected: &ObjectSelector,
    replacement: &ReplacementEffect,
    subject: &str,
    until: &str,
) -> String {
    let (player, control) = if affected.is_you() {
        ("you", "you control")
    } else {
        ("that player", "they control")
    };
    // "Until end of turn, if ..." or, without a duration, "If ...".
    let during = |rule: String| {
        capitalized(match until.trim_start() {
            "" => rule,
            until => format!("{until}, {rule}"),
        })
    };
    match replacement {
        ReplacementEffect::Regenerate => format!("Regenerate {}", subject.to_lowercase()),
        ReplacementEffect::ModifyDamage { transform: DamageTransform::PreventNext { then }, .. } => {
            let mut text = format!(
                "The next time the chosen source would deal damage to {player}{until}, prevent that damage"
            );
            if !then.is_empty() {
                text += &format!(
                    ". When damage is prevented this way, {}",
                    effects_description_in(triggering, then)
                );
            }
            text
        }
        ReplacementEffect::ModifyDamage { transform: DamageTransform::PreventAll, source: DamageSource::This, .. } => format!(
            "Prevent all damage that would be dealt by {}{until}",
            subject.to_lowercase()
        ),
        ReplacementEffect::ModifyDamage { transform: DamageTransform::PreventAll, recipient: DamageRecipient::This, kind, .. } => {
            let combat = if *kind == DamageKind::Combat { "combat " } else { "" };
            format!("Prevent all {combat}damage that would be dealt to {}{until}", subject.to_lowercase())
        }
        ReplacementEffect::ModifyDamage {
            transform: DamageTransform::PreventAll,
            recipient: DamageRecipient::Matching { permanents: Some(permanents), .. },
            ..
        } => format!(
            "Prevent all damage that would be dealt to {} {control}{until}",
            predicate_description(permanents, "permanents")
        ),
        ReplacementEffect::ModifyDamage { transform: DamageTransform::Double, .. } => format!(
            "Damage that would be dealt to {player} or a permanent {control} would be doubled{until}"
        ),
        ReplacementEffect::ModifyDamage { transform: DamageTransform::Triple, .. } => format!(
            "Damage that would be dealt to {player} or a permanent {control} would be tripled{until}"
        ),
        ReplacementEffect::EntersWithCounters { kind, count, tapped_if, .. } => format!(
            "{subject} enters with additional {} counters: {}{}",
            kind.name(),
            value_description(triggering, count),
            tapped_if.as_deref().map_or_else(String::new, |condition| {
                format!(" and enters tapped if {}", condition_text_in(triggering, condition))
            })
        ),
        ReplacementEffect::Riot { .. } => format!(
            "{subject} enters with your choice of a +1/+1 counter or haste"
        ),
        ReplacementEffect::ExileOnResolve { counter } => format!(
            "As {} resolves, exile it with a {} counter on it instead of putting it into its owner's graveyard",
            subject.to_lowercase(),
            counter.name()
        ),
        ReplacementEffect::ExileInstead => format!(
            "If {} would leave the battlefield{until}, exile it instead",
            subject.to_lowercase()
        ),
        ReplacementEffect::GraveyardInstead { to: ReplacementZone::Exile, .. } => format!(
            "If {} would die{until}, exile it instead",
            subject.to_lowercase()
        ),
        ReplacementEffect::Skip {
            what: Skipped::CombatPhases,
            ..
        } => format!("{subject}: skip all combat phases of the next turn"),
        ReplacementEffect::Skip {
            what: Skipped::Turn,
            ..
        } => format!("{subject}: skip the next turn"),
        ReplacementEffect::ModifyCounters {
            controlled_by: Actor::You,
            effects_only: false,
            kind: None,
            predicate,
            multiplier: 1,
            additional,
            who: Actor::AnyPlayer,
        } => during(format!(
            "if one or more counters would be put on {} {control}, each gets that many plus {additional} of each of those kinds of counters instead",
            predicate_description(predicate, "permanents")
        )),
        ReplacementEffect::MultiplyTokens {
            multiplier,
            controlled_by,
        } => {
            let times = match multiplier {
                2 => "twice".to_string(),
                n => format!("{n} times"),
            };
            let whose = match affected {
                _ if !controlled_by.is_you() => "any player's".to_string(),
                ObjectSelector::Players(PlayerSelector::You) => "your".to_string(),
                _ => format!("{subject}'s"),
            };
            during(format!("if one or more tokens would be created under {whose} control, {times} that many of those tokens are created instead"))
        }
        _ => format!("{subject} has {}{until}", replacement.name()),
    }
}

/// A triggered ability as printed, naming `attached` where its subject is an
/// attachment's host.
pub(crate) fn triggered_ability_description(ability: &Ability, attached: &str) -> String {
    let Ability::Triggered {
        condition,
        intervening_if,
        program,
    } = ability;
    // The ability names its own triggering object.
    let triggering = TriggerText::symbolic(triggering_noun(condition));
    let intervening = intervening_if
        .as_ref()
        .map(|c| format!(", if {}", condition_text_in(triggering, c)))
        .unwrap_or_default();
    format!(
        "{}{intervening}, {}",
        condition_description(condition, attached),
        trigger_program_description_in(triggering, program)
    )
}

pub(crate) fn state_based_action_description(action: StateBasedAction) -> &'static str {
    match action {
        StateBasedAction::LegendRule => "The legend rule",
        StateBasedAction::ZeroLoyalty => "The zero-loyalty rule",
        StateBasedAction::ZeroLife => "The zero-life rule",
    }
}

/// "Choose a creature type": the entry or resolution choice a program asks for.
pub(crate) fn value_choice_description(kind: &ValueChoiceKind) -> String {
    match kind {
        ValueChoiceKind::Color => "Choose a color".into(),
        ValueChoiceKind::CreatureType => "Choose a creature type".into(),
        ValueChoiceKind::LorwynCreatureType => "Choose a Lorwyn creature type".into(),
        ValueChoiceKind::CardName { filter } => match filter {
            NameFilter::Any => "Choose a card name".into(),
            NameFilter::ArtifactOnly => "Choose an artifact card name".into(),
            NameFilter::Nonland => "Choose a nonland card name".into(),
            NameFilter::Land => "Choose a land card name".into(),
        },
        ValueChoiceKind::NoncreatureCardType => "Choose a noncreature card type".into(),
        ValueChoiceKind::BasicLandType => "Choose a basic land type".into(),
        ValueChoiceKind::Opponent => "Choose an opponent".into(),
        ValueChoiceKind::Number { min, max } => format!("Choose a number from {min} to {max}"),
        ValueChoiceKind::LifeToPay => "Choose an amount of life to pay".into(),
        ValueChoiceKind::Parity => "Choose odd or even".into(),
        ValueChoiceKind::Riot => "Choose a +1/+1 counter or haste".into(),
        ValueChoiceKind::AnchorWord(words) => match words.as_slice() {
            [] => "Choose an anchor word".into(),
            [only] => format!("Choose {only}"),
            [first, second] => format!("Choose {first} or {second}"),
            many => format!(
                "Choose {}, or {}",
                many[..many.len() - 1].join(", "),
                many[many.len() - 1]
            ),
        },
    }
}

pub(crate) fn toward_words(toward: Toward) -> &'static str {
    match toward {
        Toward::Printed => "printed",
        Toward::Waterbend => "waterbend",
        Toward::Crew => "crew",
        Toward::Saddle => "saddle",
        Toward::Alternative => "alternative",
        Toward::Convoke => "convoke",
        Toward::Improvise => "improvise",
        Toward::Delve => "delve",
        Toward::Bargain => "bargain",
        Toward::Forage => "forage",
        Toward::Station => "station",
        Toward::GraveyardExile => "graveyard exile",
        Toward::Teamwork => "teamwork",
        Toward::LinkedExile => "linked exile",
        Toward::Casualty => "casualty",
        Toward::Conspire => "conspire",
        Toward::Harmonize => "harmonize",
        Toward::BeamMeUp => "beam me up",
        Toward::Ninjutsu => "ninjutsu",
    }
}

pub(crate) fn play_keyword_words(keyword: PlayKeyword) -> &'static str {
    match keyword {
        PlayKeyword::Flashback => "flashback",
        PlayKeyword::Disturb => "disturb",
        PlayKeyword::Foretold => "foretold",
        PlayKeyword::Adventure => "adventure",
        PlayKeyword::Prepared => "prepared",
        PlayKeyword::Mayhem => "mayhem",
        PlayKeyword::Sneak => "sneak",
        PlayKeyword::Escape => "escape",
        PlayKeyword::Warp => "warp",
        PlayKeyword::Evoke => "evoke",
        PlayKeyword::Dash => "dash",
        PlayKeyword::Suspend => "suspend",
        PlayKeyword::Harmonize => "harmonize",
        PlayKeyword::BeamMeUp => "beam me up",
    }
}

/// A chapter number as printed (CR 715.2a).
fn roman(chapter: u8) -> &'static str {
    match chapter {
        1 => "I",
        2 => "II",
        3 => "III",
        4 => "IV",
        5 => "V",
        6 => "VI",
        _ => "?",
    }
}

#[cfg(test)]
pub(crate) mod value_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granted_activated_abilities_read_as_printed() {
        let grant = |ability| {
            continuous_description(
                &ObjectSelector::This,
                &Modification::GrantActivated(Box::new(ability)),
                EffectDuration::EndOfTurn,
            )
        };
        let embalm = grant(ActivatedAbilityDefinition::embalm(ManaCost::parse(
            "{2}{R}",
        )));
        assert!(
            embalm.starts_with("This gains ‘{2}{R}, Exile this: "),
            "{embalm}"
        );
        assert!(
            embalm.ends_with(
                ". Activate only from your graveyard. Activate only as a sorcery’ until end of turn"
            ),
            "{embalm}"
        );
        assert_eq!(
            grant(ActivatedAbilityDefinition::default()),
            "This gains ‘{0}: Do nothing’ until end of turn"
        );
    }

    #[test]
    fn activated_ability_costs_and_riders_are_all_stated() {
        let ability = ActivatedAbilityDefinition {
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::Loyalty(crate::state::card::LoyaltyCost::Fixed(-2)),
                PaymentCost::Life(2),
                PaymentCost::Sacrifice(crate::state::card::SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::default(),
                    another: true,
                    attached_to_source: false,
                }),
            ],
            cost_modifications: vec![CostModification::reduce(
                CostSubject::This,
                EffectValue::Fixed(1),
            )],
            mana_cost: ManaCost::parse("{3}"),
            waterbend: true,
            x_min: 1,
            cant_be_copied: true,
            restrictions: ActivationRestrictions {
                exhaust: true,
                once_each_turn: true,
                ..Default::default()
            },
            effects: vec![Effect::draw_cards(1.into())],
            ..Default::default()
        };
        assert_eq!(
            activated_ability_description(&ability),
            "Exhaust — Waterbend {3}, {T}, [−2], Pay 2 life, Sacrifice another permanent: \
             Draw 1 cards. This ability costs {1} less to activate. X can't be 0. \
             This ability can't be copied. Activate only once each turn"
        );
    }

    #[test]
    fn a_cost_paid_from_among_many_never_reads_as_each() {
        let printed = |name: &str| {
            use crate::state::walk::{Visitor, Walk};
            struct Costs(Vec<String>);
            impl Visitor for Costs {
                fn node(&mut self, node: &dyn std::any::Any) {
                    if let Some(
                        cost @ (PaymentCost::Exile { .. } | PaymentCost::RemoveCounters { .. }),
                    ) = node.downcast_ref()
                    {
                        self.0.push(printed_cost_description(cost));
                    }
                }
            }
            let mut costs = Costs(Vec::new());
            default_content_pack()
                .definitions()
                .find(|definition| definition.printed.name == name)
                .unwrap()
                .printed
                .walk(&mut costs);
            costs.0.join("; ")
        };
        assert_eq!(
            printed("Dollhouse of Horrors"),
            "Exile a creature card in your graveyard"
        );
        assert_eq!(
            printed("Hopeful Initiate"),
            "Remove 2 +1/+1 counters from among creatures you control"
        );
    }

    #[test]
    fn a_five_color_mana_choice_reads_as_any_color() {
        let describe = |effect| {
            activated_ability_description(&ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![effect],
                ..Default::default()
            })
        };
        assert_eq!(
            describe(Effect::any_color_mana()),
            "{T}: Add one mana of any color"
        );
        assert_eq!(
            describe(Effect::mana_choice(["W", "U"].map(Mana::parse))),
            "{T}: Choose one — Add {W}; or Add {U}"
        );
    }

    #[test]
    fn every_authored_activated_grant_is_readable() {
        use crate::state::walk::{Visitor, Walk};
        struct Grants(Vec<String>);
        impl Visitor for Grants {
            fn node(&mut self, node: &dyn std::any::Any) {
                if let Some(Modification::<EffectValue>::GrantActivated(ability)) =
                    node.downcast_ref()
                {
                    self.0.push(activated_ability_description(ability));
                }
                if let Some(CopyException::<EffectValue>::GrantActivated(ability)) =
                    node.downcast_ref()
                {
                    self.0.push(activated_ability_description(ability));
                }
            }
        }
        let mut grants = Grants(Vec::new());
        for definition in default_content_pack().definitions() {
            definition.printed.walk(&mut grants);
        }
        assert!(!grants.0.is_empty());
        for text in grants.0 {
            assert!(
                text.contains(':') && !text.contains(" { ") && !text.contains("Definition"),
                "{text}"
            );
        }
    }

    #[test]
    fn searching_up_to_the_whole_library_reads_as_any_number() {
        let face = &default_content_pack()
            .definitions()
            .find(|row| row.registry_name() == "Andromedan Automatons")
            .unwrap()
            .printed;
        let rule = face.abilities[0].trigger_rule();
        let text = trigger_description(Some(face), &face.name, rule, None, 0, 0);
        assert!(
            text.contains("any number of cards named Andromedan Automatons from your library"),
            "{text}"
        );
    }

    #[test]
    fn taking_a_card_from_any_graveyard_reads_as_taking_control() {
        let reanimate = |name: &str| {
            let face = &default_content_pack()
                .definitions()
                .find(|row| row.registry_name() == name)
                .unwrap()
                .printed;
            let rule = face.abilities[0].trigger_rule();
            trigger_description(Some(face), name, rule, None, 0, 0)
        };
        assert!(reanimate("Coalstoke Gearhulk")
            .contains("onto the battlefield under your control with a finality counter"));
    }

    #[test]
    fn amounts_inside_a_target_clause_name_its_target() {
        let power = ObjectSelector::Target(None).property(ObjectProperty::Power, Aggregate::Sum);
        let clause = Effect::TargetClause {
            requirement: Box::new(TargetRequirement::one(TargetSpec::creature())),
            effects: vec![Effect::DrawCards {
                who: PlayerSelector::You,
                count: power,
            }],
        };
        let description = effects_description(&[clause]);
        assert!(
            description.ends_with("Draw target creature's power cards"),
            "{description}"
        );
    }

    #[test]
    fn counter_unless_pays_names_what_it_counters() {
        let counter = |what| {
            effects_description(&[Effect::CounterUnlessPays {
                what,
                cost: Box::new(PaymentCost::Mana(ManaCost::parse("{1}"))),
                x: None,
                exile_if: None,
                if_paid: Vec::new(),
            }])
        };
        let targeted = counter(ObjectSelector::target(TargetSpec::spell()));
        assert!(
            targeted.starts_with("Counter target spell unless its controller pays"),
            "{targeted}"
        );
        let triggering = counter(ObjectSelector::Triggering);
        assert!(triggering.starts_with("Counter that"), "{triggering}");
    }

    #[test]
    fn ward_text_names_the_triggering_spell_or_ability() {
        let becomes_targeted = |spell, abilities_only| TriggerCondition::BecomesTargeted {
            subject: TriggerSubject::This,
            by: Actor::Opponent,
            spell,
            players: false,
            abilities_only,
            spells: false,
        };
        let ward = [Effect::CounterUnlessPays {
            what: ObjectSelector::Triggering,
            cost: Box::new(PaymentCost::Mana(ManaCost::parse("{2}"))),
            x: None,
            exile_if: None,
            if_paid: Vec::new(),
        }];
        let text = |condition: TriggerCondition| {
            effects_description_in(TriggerText::symbolic(triggering_noun(&condition)), &ward)
        };
        assert!(text(becomes_targeted(None, false))
            .starts_with("Counter that spell or ability unless its controller pays"),);
        assert!(text(becomes_targeted(None, true)).starts_with("Counter that ability unless"));
        assert!(
            text(becomes_targeted(Some(CardPredicate::default()), false))
                .starts_with("Counter that spell unless its controller pays")
        );
        let Ability::Triggered {
            condition, program, ..
        } = Ability::ward(PaymentCost::Mana(ManaCost::parse("{2}")));
        assert_eq!(program, ward.to_vec().into());
        assert!(text(condition).starts_with("Counter that spell or ability unless"));
    }

    #[test]
    fn exile_named_description_names_its_player() {
        let text = effects_description(&[Effect::ExileNamed {
            name: "Bolt".into(),
            player: PlayerSelector::EachOpponent,
            count: None,
        }]);
        assert!(text.contains("of each opponent"), "{text}");
    }

    #[test]
    fn loss_protection_description_addresses_the_affected_player() {
        let describe = |affected| {
            continuous_description(
                &affected,
                &Modification::CantLoseAndOpponentsCantWin,
                EffectDuration::EndOfTurn,
            )
        };
        let you = describe(ObjectSelector::you());
        assert_eq!(
            you,
            "You can't lose the game and your opponents can't win the game until end of turn"
        );
        assert_eq!(
            describe(ObjectSelector::Players(PlayerSelector::EachOpponent)),
            "Each opponent can't lose the game and their opponents can't win the game until end of turn"
        );
    }

    /// A bare land subtype reads "Islandwalk" so policy facts keep the subtype
    /// (CR 702.14a); other qualities keep their land noun.
    #[test]
    fn landwalk_names_a_bare_subtype_as_one_word() {
        assert_eq!(
            landwalk_description(&CardPredicate::subtype("Island")),
            "Islandwalk"
        );
        assert!(landwalk_description(
            &CardPredicate::subtype("Island").and_not(CardPredicate::token())
        )
        .ends_with("landwalk"));
    }

    #[test]
    fn predicate_description_keeps_idiomatic_and_compound_exclusions() {
        let valkyries_call = CardPredicate::creature()
            .and_not(CardPredicate::token())
            .and_not(CardPredicate::subtype("Angel"));
        assert_eq!(
            predicate_description(&valkyries_call, "permanent"),
            "nontoken non-Angel creature"
        );
        let nonbasic_land = CardPredicate::nonbasic_land();
        assert_eq!(
            predicate_description(&nonbasic_land, "permanent"),
            "nonbasic land"
        );
        let ground_creature =
            CardPredicate::creature().and_not(CardPredicate::keyword(Keyword::Flying));
        assert_eq!(
            predicate_description(&ground_creature, "permanent"),
            "creature without flying"
        );
        let unrelated = CardPredicate::excluding(CardPredicate {
            keyword: Some(Keyword::Flying),
            ..CardPredicate::creature()
        });
        assert_eq!(
            predicate_description(&unrelated, "permanent"),
            "not (flying creature) permanent"
        );
    }

    #[test]
    fn behold_description_leads_with_the_article() {
        for (subtype, wanted) in [("Dragon", "a Dragon"), ("Elf", "an Elf")] {
            assert_eq!(
                behold_description(&CardPredicate::subtype(subtype), 1, false),
                format!("Behold {wanted}")
            );
        }
    }

    #[test]
    fn predicate_description_names_the_mana_symbol() {
        let predicate = CardPredicate {
            has_mana_symbol: Some(Color::Blue),
            ..CardPredicate::noncreature()
        };
        assert_eq!(
            predicate_description(&predicate, "spell"),
            "noncreature spell with one or more blue mana symbols in its mana cost"
        );
    }

    /// Consign to Memory and Mind Twist read as printed, with X in the
    /// announced-value wording every X spell uses.
    #[test]
    fn teamwork_taps_and_kicked_mode_riders_read_as_printed() {
        let tapped = TriggerCondition::BecomesTapped {
            subject: TriggerSubject::This,
            toward: Some(Toward::Teamwork),
            per: managym_state::ability::Per::Object,
            first_this_turn: false,
        };
        assert!(condition_description(&tapped, "it").ends_with("to pay a teamwork cost"));
        let both = Modes {
            modes: vec![Vec::new(), Vec::new()],
            when_kicked: Some(WhenKicked::ChooseAll),
            ..Default::default()
        };
        assert!(modes_description(TriggerText::symbolic("spell"), &both)
            .contains("If this spell was cast using teamwork, choose all of them instead"));
    }

    #[test]
    fn stack_kind_targets_and_random_discard_read_as_printed() {
        let consign = Effect::Counter {
            what: ObjectSelector::target(TargetSpec {
                objects: crate::state::ability::ObjectClause::spell_matching(
                    CardPredicate::colorless(),
                ),
                ..TargetSpec::ability_matching(StackAbilityKind::Triggered)
            }),
            exile_if: None,
        };
        let mind_twist = Effect::discard_at_random(
            ObjectSelector::ZoneOf {
                player: PlayerSelector::target(TargetSpec::player()),
                zone: ZoneType::Hand,
            },
            EffectValue::X,
        );
        let demon = Effect::discard_at_random(ObjectSelector::Zone(ZoneType::Hand), 1);
        for (effect, text) in [
            (
                consign,
                "Counter target triggered ability or colorless spell",
            ),
            (
                mind_twist,
                "target player discards the announced value of X cards at random",
            ),
            (demon, "Discard a card at random"),
        ] {
            assert_eq!(effects_description(&[effect]), text);
        }
    }

    #[test]
    fn zone_of_and_library_top_of_read_possessively() {
        let zone = |player| ObjectSelector::ZoneOf {
            player,
            zone: ZoneType::Graveyard,
        };
        let top = ObjectSelector::LibraryTopOf {
            player: PlayerSelector::You,
            count: Box::new(EffectValue::Fixed(2)),
        };
        let text = |what| effects_description(&[Effect::exile(what)]);
        assert_eq!(
            text(zone(PlayerSelector::TargetClause(0))),
            "Exile target player's graveyard"
        );
        assert_eq!(
            text(zone(PlayerSelector::EachOpponent)),
            "Exile each opponent's graveyard"
        );
        assert!(text(top).contains("cards of your library"));
    }

    #[test]
    fn restricted_mana_says_only_for_a_positive_class_and_not_an_exclusion() {
        use crate::state::mana::{ManaRestriction, ManaRestriction::ExceptSpellsFromHand};
        let colorless = [0, 0, 0, 0, 0, 1];
        assert_eq!(
            mana_description(&Mana::restricted_to(ExceptSpellsFromHand, colorless)),
            "{C} (anything but spells from hand)"
        );
        assert!(mana_description(&Mana::restricted_to(
            ManaRestriction::spell(["Lesson"]),
            colorless
        ))
        .ends_with(" only)"));
    }

    /// Revenge of the Rats and Dread Summons create tapped tokens for a
    /// counted X; the entry condition survives every count form.
    #[test]
    fn token_creation_keeps_its_entry_condition_in_every_count_form() {
        let create = |count: EffectValue, tapped: bool, tapped_and_attacking: bool| {
            effects_description(&[Effect::CreateToken {
                token: "token.black_rat".into(),
                count,
                tapped_and_attacking,
                tapped,
                base_pt: None,
                attach_to: None,
            }])
        };
        let counted = || ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();
        assert_eq!(
            create(counted(), true, false),
            "Create X tapped Rat tokens, where X is the number of creature cards in your graveyard"
        );
        assert_eq!(
            create(counted(), false, true),
            "Create X Rat tokens tapped and attacking, where X is the number of creature cards in your graveyard"
        );
        assert_eq!(
            create(EffectValue::Fixed(1), true, false),
            "Create 1 tapped Rat token"
        );
        assert_eq!(
            create(EffectValue::Fixed(2), false, true),
            "Create 2 Rat tokens tapped and attacking"
        );
    }

    #[test]
    fn distinct_name_threshold_describes_the_required_permanents() {
        let condition = Condition::ControlsDistinctNamesAtLeast {
            count: 10,
            predicate: CardPredicate::subtype("Gate"),
        };
        assert_eq!(
            condition_text("permanent", &condition),
            "you control 10 or more Gate permanents with different names"
        );
    }

    #[test]
    fn comparisons_read_as_prose() {
        let lands =
            ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)).count();
        let life = EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal);
        let drawn = EffectValue::this_turn_count(PlayerSelector::You, TurnCount::CardsDrawn);
        let cases = [
            (Condition::at_least(lands, 4), "you control 4 or more lands"),
            (
                Condition::at_least(life, 40),
                "your life total is at least 40",
            ),
            (
                Condition::at_least(
                    ObjectSelector::This.property(
                        crate::state::ability::ObjectProperty::Counters(CounterKind::Quest),
                        crate::state::ability::Aggregate::Sum,
                    ),
                    4,
                ),
                "this has 4 or more quest counters",
            ),
            (
                Condition::compare(drawn, CompareOp::Gt, 1),
                "you drew 2 or more cards this turn",
            ),
        ];
        for (condition, text) in cases {
            assert_eq!(condition_text("permanent", &condition), text);
        }
    }

    #[test]
    fn this_turn_thresholds_keep_their_printed_wording() {
        let cases = [
            (
                PlayerSelector::You,
                TurnCount::LifeGained,
                3,
                "you gained 3 or more life this turn",
            ),
            (
                PlayerSelector::EachOpponent,
                TurnCount::LifeLost,
                2,
                "an opponent lost 2 or more life this turn",
            ),
            // Boarded Window.
            (
                PlayerSelector::You,
                TurnCount::DamageTaken,
                4,
                "you were dealt 4 or more damage this turn",
            ),
            (
                PlayerSelector::You,
                TurnCount::LoyaltyActivations,
                1,
                "you activated a loyalty ability this turn",
            ),
            (
                PlayerSelector::You,
                TurnCount::CardsDiscarded,
                1,
                "you discarded a card this turn",
            ),
            (
                PlayerSelector::You,
                TurnCount::CardsFromLibraryToGraveyard,
                2,
                "2 or more cards were put into your graveyard from your library this turn",
            ),
            (
                PlayerSelector::EachPlayer,
                TurnCount::CreaturesDied,
                1,
                "a creature died this turn",
            ),
            (
                PlayerSelector::You,
                TurnCount::CardsDrawn,
                2,
                "you drew 2 or more cards this turn",
            ),
            (
                PlayerSelector::You,
                TurnCount::PermanentsSacrificed,
                3,
                "you sacrificed 3 or more permanents this turn",
            ),
            // Sigardian Paladin.
            (
                PlayerSelector::You,
                TurnCount::PlusOneCountersPutOnCreatures,
                1,
                "you put one or more +1/+1 counters on a creature this turn",
            ),
            // Darklight Phoenix.
            (
                PlayerSelector::EachPlayer,
                TurnCount::CreaturesDied,
                2,
                "2 or more creatures died this turn",
            ),
            (
                PlayerSelector::TargetClause(0),
                TurnCount::CardsDrawn,
                2,
                "the number of cards drawn this turn by target player is at least 2",
            ),
        ];
        for (who, count, at_least, text) in cases {
            let condition = Condition::this_turn_at_least(who, count, at_least);
            assert_eq!(condition_text("permanent", &condition), text);
        }
        let gained_any = Condition::Compare {
            left: Box::new(EffectValue::this_turn_count(
                PlayerSelector::You,
                TurnCount::LifeGained,
            )),
            op: CompareOp::Gt,
            right: Box::new(EffectValue::Fixed(0)),
        };
        assert_eq!(
            condition_text("permanent", &gained_any),
            "you gained life this turn"
        );
        assert_eq!(
            value_description(
                TriggerText::symbolic("permanent"),
                &EffectValue::this_turn_count(PlayerSelector::You, TurnCount::PermanentsSacrificed),
            ),
            "the number of permanents you have sacrificed this turn"
        );
    }

    #[test]
    fn whole_hand_discards_read_as_sentences() {
        let text = |who| effects_description(&[Effect::DiscardHand { who }]);
        assert_eq!(text(PlayerSelector::You), "Discard your hand");
        assert_eq!(
            text(PlayerSelector::EachPlayer),
            "Each player discards their hand"
        );
    }

    #[test]
    fn trigger_descriptions_fill_one_template_per_event() {
        let cases = [
            (
                TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    attacker: None,
                },
                "Whenever this blocks",
            ),
            (
                TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    attacker: Some(CardPredicate::default()),
                },
                "Whenever this blocks a creature",
            ),
            (
                TriggerCondition::BecomesBlocked {
                    subject: TriggerSubject::This,
                    by: None,
                },
                "Whenever this becomes blocked",
            ),
            (
                TriggerCondition::BecomesBlocked {
                    subject: TriggerSubject::This,
                    by: Some(CardPredicate {
                        colors_any: vec![Color::White],
                        ..Default::default()
                    }),
                },
                "Whenever this becomes blocked by a white creature",
            ),
            (
                TriggerCondition::Casts {
                    owner: Default::default(),
                    targets: SpellTargetFilter::Any,
                    who: Actor::Opponent,
                    predicate: CardPredicate::creature(),
                    nth: Some(2),
                    cast_from: None,
                    cast_outside_hand: false,
                    not_owned_by_caster: false,
                },
                "Whenever an opponent casts their second creature spell each turn",
            ),
            (
                TriggerCondition::casts(Actor::You, CardPredicate::default()),
                "Whenever you cast a spell",
            ),
            (
                TriggerCondition::casts(Actor::You, CardPredicate::default())
                    .from_zone(ZoneType::Exile),
                "Whenever you cast a spell from exile",
            ),
            (
                TriggerCondition::Draws {
                    who: Actor::You,
                    nth: Some(2),
                },
                "Whenever you draw your second card each turn",
            ),
            (
                TriggerCondition::beginning_of(TurnStep::Draw, Actor::AnyPlayer),
                "At the beginning of each player's draw step",
            ),
            (
                TriggerCondition::Performs {
                    who: Actor::Opponent,
                    any_of: vec![KeywordAction::Search],
                },
                "Whenever an opponent searches their library",
            ),
            (
                TriggerCondition::Performs {
                    who: Actor::You,
                    any_of: KeywordAction::BENDING.to_vec(),
                },
                "Whenever you waterbend, earthbend, firebend, or airbend",
            ),
            (
                TriggerCondition::PutIntoGraveyard {
                    whose: Actor::Opponent,
                    predicate: CardPredicate::default(),
                    except_from: None,
                    per: managym_state::ability::Per::Object,
                },
                "Whenever a card is put into an opponent's graveyard from anywhere",
            ),
            (
                TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate::subtype("Ally")),
                    to: Some(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                "Whenever one or more Ally creatures you control deal combat damage to a player",
            ),
            (
                TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    to: Some(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                "Whenever one or more creatures you control deal combat damage to a player",
            ),
            (
                TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::any(CardPredicate::creature()),
                    to: Some(Actor::You),
                    per: Per::Object,
                },
                "Whenever a creature deals combat damage to you",
            ),
            (
                TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                "Whenever one or more creatures you control attack",
            ),
            (
                TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Object,
                    attackers: AttackSize::Alone,
                    attacked: Actor::AnyPlayer,
                    attacked_kind: Default::default(),
                    nth: None,
                },
                "Whenever a creature you control attacks alone",
            ),
            (
                TriggerCondition::Sacrificed {
                    subject: TriggerSubject::another_you_control(CardPredicate::default()),
                },
                "Whenever another permanent you control is sacrificed",
            ),
            (
                TriggerCondition::dies(TriggerSubject::matching(
                    Actor::Opponent,
                    CardPredicate::creature(),
                    false,
                )),
                "When a creature an opponent controls dies",
            ),
            (
                TriggerCondition::PutsCountersOn {
                    players: false,
                    first_this_turn: false,
                    who: Actor::Opponent,
                    kind: Some(CounterKind::PlusOnePlusOne),
                    subject: TriggerSubject::any(CardPredicate::creature()),
                    per: managym_state::ability::Per::Object,
                },
                "Whenever an opponent puts one or more +1/+1 counters on a creature",
            ),
            (
                TriggerCondition::PutsCountersOn {
                    players: false,
                    first_this_turn: false,
                    who: Actor::You,
                    kind: None,
                    subject: TriggerSubject::you_control(CardPredicate {
                        subtypes_any: vec!["Goblin".into(), "Orc".into()],
                        ..Default::default()
                    }),
                    per: managym_state::ability::Per::Object,
                },
                "Whenever you put one or more counters on a (Goblin or Orc) permanent you control",
            ),
            (
                TriggerCondition::Dies {
                    subject: TriggerSubject::another(CardPredicate::creature()),
                    per: Per::Batch,
                },
                "Whenever one or more other creatures die",
            ),
            (
                TriggerCondition::ActivatesAbility {
                    who: Actor::You,
                    source: CardPredicate::creature(),
                    exhaust_only: false,
                    nonmana_only: false,
                },
                "Whenever you activate an ability of a creature",
            ),
        ];
        for (condition, expected) in cases {
            assert_eq!(
                condition_description(&condition, "enchanted creature"),
                expected
            );
        }
    }

    #[test]
    fn damage_description_joins_mixed_recipients_and_names_an_alternate_source() {
        let what = ObjectSelector::Union(vec![
            ObjectSelector::Players(PlayerSelector::EachOpponent),
            ObjectSelector::each(ObjectClause::creature()),
        ]);
        assert_eq!(
            effects_description(&[Effect::DealDamage {
                amount: 2.into(),
                what,
                by: Some(ObjectSelector::Triggering),
                excess_to_controller: false,
            }]),
            "It deals 2 damage to each opponent and each creature"
        );
    }

    #[test]
    fn optional_mill_description_uses_singular_and_plural() {
        for (count, expected) in [(1, "You may mill a card"), (2, "You may mill 2 cards")] {
            assert_eq!(
                effects_description(&[Effect::May {
                    effects: vec![Effect::mill(count)]
                }]),
                expected
            );
        }
        assert_eq!(
            effects_description(&[Effect::MillCards {
                count: 1.into(),
                player: PlayerSelector::EachOpponent,
            }]),
            "each opponent mills a card"
        );
    }

    #[test]
    fn counter_and_mill_descriptions_name_the_bound_recipients() {
        assert_eq!(
            effects_description(&[Effect::put_counters(
                ObjectSelector::Players(PlayerSelector::TriggeringPlayer),
                CounterKind::Poison,
                2,
            )]),
            "Put 2 poison counters on that player"
        );
        assert_eq!(effects_description(&[Effect::mill(2)]), "Mill 2 cards");
        let text = effects_description_in(
            TriggerText::symbolic("creature"),
            &[Effect::MillCards {
                player: PlayerSelector::EachOpponent,
                count: ObjectSelector::Triggering.property(ObjectProperty::Power, Aggregate::Sum),
            }],
        );
        assert!(text.contains("each opponent mills"), "{text}");
        assert!(text.contains("that creature"), "{text}");
    }

    #[test]
    fn descriptions_keep_target_clauses_and_conditional_branches() {
        let description = effects_description(&[
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(
                    2,
                    TargetSpec::creature_you_control(),
                )),
                effects: vec![Effect::ForEachTarget {
                    effects: vec![Effect::untap(ObjectSelector::target(
                        TargetSpec::creature_you_control(),
                    ))],
                }],
            },
            Effect::OptionalPayment {
                cost: Box::new(PaymentCost::Mana(ManaCost::parse("1W"))),
                if_paid: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                if_declined: vec![Effect::deal_damage(1, ObjectSelector::you())],
            },
        ]);
        assert_eq!(description, "Choose 0–2 target creature you control for this clause: For each chosen target: Untap target creature you control. You may pay {1}{W}. If paid: Draw 2 cards. Otherwise: Deal 1 damage to you");
    }

    /// A counted or gained amount is not "damage dealt or life lost", and a
    /// zero-counter state trigger reads as the card does.
    #[test]
    fn folded_triggers_and_amounts_read_as_their_events() {
        let catalog = default_content_pack();
        for (name, expected) in [
            ("Heroic Feast", "Choose 0–that many target creature"),
            ("Earth Kingdom General", "You gain life equal to that many."),
            ("Dark Depths", "When this has no ice counters on it:"),
        ] {
            let face = &catalog
                .definition(catalog.definition_id(name).unwrap())
                .unwrap()
                .printed;
            let description = face
                .abilities
                .iter()
                .map(|ability| {
                    trigger_description(Some(face), "", ability.trigger_rule(), None, 0, 0)
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(description.contains(expected), "{name}: {description}");
        }
    }

    #[test]
    fn reanimation_descriptions_name_the_power_bound_on_the_target() {
        let catalog = default_content_pack();
        for (name, target) in [
            ("Fiendish Panda", "another target non-Bear creature card"),
            ("Alesha, Who Laughs at Fate", "target creature card"),
            ("Sandbender Scavengers", "target creature card"),
        ] {
            let face = &catalog
                .definition(catalog.definition_id(name).unwrap())
                .unwrap()
                .printed;
            let description = face
                .abilities
                .iter()
                .map(|ability| {
                    trigger_description(Some(face), "", ability.trigger_rule(), None, 0, 0)
                })
                .collect::<Vec<_>>()
                .join("\n");
            let expected = format!(
                "Put {target} in your graveyard with mana value at most this permanent's power onto the battlefield"
            );
            assert!(description.contains(&expected), "{name}: {description}");
            assert!(!description.contains("Choose 1–1 target"), "{description}");
        }
    }

    #[test]
    fn player_clauses_with_several_targets_read_each_target_player() {
        let catalog = default_content_pack();
        let activated = |name: &str| {
            let face = &catalog
                .definition(catalog.definition_id(name).unwrap())
                .unwrap()
                .printed;
            effects_description(&face.activated_abilities[0].effects)
        };
        assert_eq!(
            activated("Gleaming Splendor"),
            "Choose 2–2 target player for this clause: each target player draws 1 cards"
        );
        let face = &catalog
            .definition(catalog.definition_id("Cruel Calculations").unwrap())
            .unwrap()
            .printed;
        let one_player = effects_description(&face.spell_effects.selected(&[]));
        assert_eq!(
            one_player,
            "Choose 1–1 target player for this clause: Draw the number of cards put into the graveyard from the library of target player this turn cards"
        );
    }

    #[test]
    fn object_counts_describe_the_filter_and_resolution_result() {
        let creatures = ObjectSelector::each_you_control(CardPredicate::creature()).count();
        assert_eq!(
            describe_value(&creatures),
            "the number of creatures you control"
        );
        let count = ObjectSelector::Moved
            .matching(CardPredicate::creature())
            .count();
        assert_eq!(
            value_description(TriggerText::symbolic("permanent"), &count),
            "the number of creature cards moved this way"
        );
        assert_eq!(
            value_description(
                TriggerText::symbolic("permanent"),
                &ObjectSelector::Moved.count()
            ),
            "the number of objects moved this way"
        );
    }

    #[test]
    fn flicker_descriptions_keep_the_moved_object_pronoun() {
        assert_eq!(
            effects_description(&[
                Effect::exile(ObjectSelector::target(TargetSpec::creature_you_control())),
                Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    what: ObjectSelector::Moved,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: false,
                    attacking: false,
                    under: Some(EntersUnder::Owner),
                    with_counters: Vec::new(),
                    entry_modifications: Vec::new(),
                    linked: None,
                    optional: false,
                    library_end: None,
                    attacking_player: None,
                    attach_to: None,
                },
            ]),
            "Exile target creature you control. Put it onto the battlefield under its owner's control"
        );
    }

    /// A cast trigger names its own triggering object "that spell"; a
    /// permanent trigger it grants keeps "that permanent".
    #[test]
    fn each_trigger_names_its_own_triggering_object() {
        let grant = Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![Effect::return_to_hand(ObjectSelector::Triggering)].into(),
        };
        let object = crate::state::card::PrintedCharacteristics {
            name: "Probe".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: CardPredicate::default(),
                    nth: None,
                    targets: SpellTargetFilter::Any,
                    cast_from: None,
                    cast_outside_hand: false,
                    not_owned_by_caster: false,
                },
                intervening_if: None,
                program: vec![
                    Effect::exile(ObjectSelector::Triggering),
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::target(TargetSpec::creature_you_control()),
                        modification: Modification::GrantTriggered(Box::new(grant)),
                        duration: EffectDuration::EndOfTurn,
                    },
                ]
                .into(),
            }],
            ..Default::default()
        };
        let text = trigger_description(
            Some(&object),
            "",
            object.abilities[0].trigger_rule(),
            None,
            0,
            0,
        );
        assert!(text.contains("Exile that spell"), "{text}");
        assert!(
            text.contains("Return that permanent to its owner's hand"),
            "{text}"
        );
        assert!(!text.contains("that spell to its owner's hand"), "{text}");
    }

    #[test]
    fn dynamic_target_bound_reads_as_the_value() {
        let text = effects_description(&[Effect::TargetClause {
            requirement: Box::new(TargetRequirement {
                min: 0,
                max: 5,
                max_value: Some(Box::new(EffectValue::Fixed(2))),
                ..TargetRequirement::one(TargetSpec::creature())
            }),
            effects: vec![Effect::untap(ObjectSelector::Targets)],
        }]);
        assert!(
            text.starts_with("Choose 0–2 target creature for this clause:"),
            "{text}"
        );
    }

    #[test]
    fn unbounded_target_clauses_say_any_number_of_targets() {
        let catalog = default_content_pack();
        let face = &catalog
            .definition(catalog.definition_id("Chandra, Flameshaper").unwrap())
            .unwrap()
            .printed;
        let chandra = effects_description(&face.activated_abilities[2].effects);
        assert!(
            chandra.starts_with(
                "Choose any number of target (creature or planeswalker) permanent dividing 8 for this clause:"
            ),
            "{chandra}"
        );
        assert!(!chandra.contains("2147483647"), "{chandra}");

        let at_least_one = effects_description(&[Effect::TargetClause {
            requirement: Box::new(TargetRequirement {
                min: 1,
                max: TargetRequirement::ANY_NUMBER,
                ..TargetRequirement::one(TargetSpec::creature())
            }),
            effects: vec![Effect::untap(ObjectSelector::Targets)],
        }]);
        assert!(
            at_least_one.starts_with("Choose at least 1 target creature for this clause:"),
            "{at_least_one}"
        );
    }
}

fn creature_rule_description(rule: crate::state::card::CreatureRule, singular: bool) -> String {
    use crate::state::card::CreatureRule;
    let verb = |one, many| if singular { one } else { many };
    match rule {
        CreatureRule::AttacksDespiteDefender => format!(
            "can attack as though {} didn't have defender",
            verb("it", "they")
        ),
        CreatureRule::AssignDamageWithToughnessWhenGreater => format!(
            "{} combat damage equal to toughness rather than power when toughness is greater",
            verb("assigns", "assign")
        ),
        CreatureRule::AssignDamageWithAbsolutePower => format!(
            "{} combat damage equal to the absolute value of negative power",
            verb("assigns", "assign")
        ),
        CreatureRule::StationWithToughnessWhenGreater => format!(
            "{} with toughness when it is greater",
            verb("stations", "station")
        ),
        CreatureRule::CrewSaddleWithToughness => format!(
            "{} Mounts and {} Vehicles using toughness rather than power",
            verb("saddles", "saddle"),
            verb("crews", "crew")
        ),
        CreatureRule::CrewSaddlePowerBonus(bonus) => format!(
            "{} Mounts and {} Vehicles as though power were {bonus} greater",
            verb("saddles", "saddle"),
            verb("crews", "crew")
        ),
    }
}

/// "Behold a Kithkin and exile it", "Behold 3 Elementals".
pub(crate) fn behold_description(predicate: &CardPredicate, count: u8, exile: bool) -> String {
    let what = if count == 1 {
        // The article leads the whole phrase: "a Dragon", never "Dragon a card".
        let named = predicate_description(predicate, "");
        match named.trim() {
            "" => "a card".into(),
            named => with_indefinite_article(named),
        }
    } else {
        format!("{count} {}", predicate_description(predicate, "cards"))
    };
    let exile = if exile { " and exile it" } else { "" };
    format!("Behold {what}{exile}")
}
