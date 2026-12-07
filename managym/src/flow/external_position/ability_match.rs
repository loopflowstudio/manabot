//! Match a printed referee ability to its catalog slot by event or activation cost.

use super::{valid_modes, Announced, StackKind};
use crate::{
    agent::ability_description::cost_description,
    state::{
        ability::{
            Ability, ContextRead, Per, TargetRequirement, TriggerCondition, TriggerEvent,
            TriggerRule, TurnStep,
        },
        card::{ActivatedAbilityDefinition, PrintedCharacteristics},
        mana::ManaCost,
        payment::Toward,
        zone::ZoneType,
    },
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AbilityRef {
    pub kind: StackKind,
    pub printed: bool,
    pub trigger_mode: Option<String>,
    pub cost: Option<ActivationCost>,
    pub target_group_count: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ActivationCost {
    mana: String,
    tap: bool,
    crew: Option<i32>,
}

impl ActivationCost {
    pub fn from_definition(ability: &ActivatedAbilityDefinition) -> Self {
        Self {
            mana: cost_description(&ability.mana_cost),
            tap: ability.taps_source(),
            crew: Self::crew(ability),
        }
    }

    fn crew(ability: &ActivatedAbilityDefinition) -> Option<i32> {
        ability
            .tap_power()
            .and_then(|(power, toward)| (toward == Toward::Crew).then_some(power))
    }

    pub(super) fn matches(&self, ability: &ActivatedAbilityDefinition) -> bool {
        self.tap == ability.taps_source()
            && self.crew == Self::crew(ability)
            && mana_matches(&self.mana, &ability.mana_cost)
    }
}

pub(super) fn mana_matches(forge: &str, native: &ManaCost) -> bool {
    mana_symbols(forge) == mana_symbols(&cost_description(native))
}

fn mana_symbols(cost: &str) -> Vec<String> {
    // Match symbol multisets. Forge and Managym print generic, X and hybrid
    // pips in different orders. Unknown symbols remain distinct.
    let cost = cost.split_ascii_whitespace().collect::<String>();
    let mut symbols = cost
        .split(['{', '}'])
        .filter(|symbol| !matches!(*symbol, "" | "0"))
        .map(|symbol| {
            let mut parts: Vec<_> = symbol.split('/').collect();
            parts.sort_unstable();
            parts.join("/")
        })
        .collect::<Vec<_>>();
    symbols.sort_unstable();
    symbols
}

fn trigger_mode(condition: &TriggerCondition) -> Option<&'static str> {
    use TriggerCondition as C;
    Some(match condition {
        C::OnceEachTurn { condition }
        | C::WasCast { condition }
        | C::WasCreated { condition }
        | C::WhileSourceAttacking { condition }
        | C::Prepared { condition }
        | C::ActiveIf { condition, .. }
        | C::FromZone { condition, .. } => return trigger_mode(condition),
        C::EntersTheBattlefield { .. } => "enters",
        C::Dies { .. } => "dies",
        C::LeavesTheBattlefield { .. } => "leaves",
        C::Attacks { per, .. } => match per {
            Per::Object => "Attacks",
            Per::Batch => "AttackersDeclared",
        },
        C::Blocks { .. } => "Blocks",
        C::Casts { .. } | C::YouCastThis | C::SpellTargetsOnlyThis { .. } => "SpellCast",
        C::Draws { .. } => "Drawn",
        C::GainsLife { .. } => "LifeGained",
        C::LosesLife { .. } => "LifeLost",
        C::PutsCountersOn { .. } => "CounterAddedOnce",
        C::SourceDealsDamage
        | C::SourceDealsCombatDamage
        | C::DealsCombatDamage { .. }
        | C::DealsDamage { .. }
        | C::IsDealtDamage { .. } => "DamageDone",
        C::Discards { .. } => "Discarded",
        C::Sacrificed { .. } => "Sacrificed",
        C::PlaysLand { .. } => "LandPlayed",
        C::BeginningOf { step, .. } => match step {
            TurnStep::Upkeep => "Upkeep",
            TurnStep::Draw => "Draw",
            TurnStep::FirstMain => "Main1",
            TurnStep::Combat => "BeginCombat",
            TurnStep::SecondMain => "Main2",
            TurnStep::End => "End of Turn",
            TurnStep::EndOfCombat => "EndCombat",
        },
        _ => return None,
    })
}

pub(super) fn projected_trigger_mode(rule: TriggerRule<'_>) -> Option<&'static str> {
    let TriggerEvent::Condition(condition) = rule.event else {
        return None;
    };
    let mode = trigger_mode(condition)?;
    if mode == "SpellCast" && rule == Ability::prowess().trigger_rule() {
        return Some("Prowess");
    }
    Some(mode)
}

fn event_matches(condition: &TriggerCondition, mode: &str) -> bool {
    if let TriggerCondition::AnyOf(events) = condition {
        return events.iter().any(|event| event_matches(event, mode));
    }
    trigger_mode(condition) == Some(mode)
}

pub(super) enum ResolvedAbility<'a> {
    Activated(usize, &'a ActivatedAbilityDefinition),
    Triggered(usize),
}

impl AbilityRef {
    fn activations<'a>(
        &'a self,
        face: &'a PrintedCharacteristics,
    ) -> impl Iterator<Item = (usize, &'a ActivatedAbilityDefinition)> + 'a {
        face.activated_abilities
            .iter()
            .enumerate()
            .filter(|(_, ability)| {
                self.printed
                    && self.kind == StackKind::Ability
                    && !ability.is_mana_ability()
                    && self.cost.as_ref().is_some_and(|cost| cost.matches(ability))
            })
    }

    pub fn activation_offer(&self, face: &PrintedCharacteristics, zone: ZoneType) -> Option<usize> {
        let mut candidates = self.activations(face).filter(|(_, ability)| {
            ability.zone.zone() == zone
                && ability.target_requirements().len() == self.target_group_count
        });
        let (index, _) = candidates.next()?;
        candidates.next().is_none().then_some(index)
    }

    fn trigger_slot(
        &self,
        face: &PrintedCharacteristics,
        matches: impl Fn(TriggerRule<'_>) -> bool,
    ) -> Option<usize> {
        if !self.printed || self.kind != StackKind::Trigger {
            return None;
        }
        let mode = self.trigger_mode.as_deref()?;
        let prowess = (mode == "Prowess").then(Ability::prowess);
        let mut candidates = face.abilities.iter().enumerate().filter(|(_, ability)| {
            let rule = ability.trigger_rule();
            let event_agrees = if let Some(prowess) = &prowess {
                rule == prowess.trigger_rule()
            } else {
                matches!(rule.event, TriggerEvent::Condition(condition) if event_matches(condition, mode))
            };
            event_agrees && matches(rule)
        });
        let (index, _) = candidates.next()?;
        candidates.next().is_none().then_some(index)
    }

    pub fn pending_trigger(
        &self,
        face: &PrintedCharacteristics,
        mode_count: Option<usize>,
        zone: ZoneType,
    ) -> Option<usize> {
        let index = self.trigger_slot(face, |rule| {
            rule.modes().map(|modes| modes.modes.len()) == mode_count
                && rule.target_requirements(None).len() == self.target_group_count
        })?;
        let rule = face.abilities[index].trigger_rule();
        if rule.modes().is_some_and(|modes| modes.unchosen)
            || !provenance_complete(
                |read| rule.reads(read),
                matches!(zone, ZoneType::Battlefield | ZoneType::Stack),
                false,
                false,
            )
        {
            return None;
        }
        Some(index)
    }

    pub fn resolve<'a>(
        &'a self,
        face: &'a PrintedCharacteristics,
        kind: StackKind,
        announced: &Announced,
        zone: Option<ZoneType>,
    ) -> Option<ResolvedAbility<'a>> {
        if !self.printed
            || self.kind != kind
            || self.target_group_count != announced.target_groups.len()
        {
            return None;
        }
        // Identify the candidate before checking provenance. Discarding an
        // unreconstructible candidate first could make a different slot unique.
        let candidate = match kind {
            StackKind::Ability => {
                let mut candidates = self.activations(face).filter(|(_, ability)| {
                    announced.modes.is_empty()
                        && clauses_match(&ability.target_requirements(), announced)
                });
                let (index, ability) = candidates.next()?;
                if candidates.next().is_some() {
                    return None;
                }
                ResolvedAbility::Activated(index, ability)
            }
            StackKind::Trigger => ResolvedAbility::Triggered(self.trigger_slot(face, |rule| {
                valid_modes(rule.modes(), announced)
                    && clauses_match(&rule.target_requirements(Some(&announced.modes)), announced)
            })?),
            StackKind::Spell => return None,
        };
        let reads = |read: ContextRead| match candidate {
            ResolvedAbility::Activated(_, ability) => read.in_effects(&ability.effects),
            ResolvedAbility::Triggered(index) => face.abilities[index]
                .trigger_rule()
                .reads_for_modes(read, Some(&announced.modes)),
        };
        let source_present = match candidate {
            ResolvedAbility::Activated(_, ability) => zone == Some(ability.zone.zone()),
            ResolvedAbility::Triggered(_) => {
                matches!(zone, Some(ZoneType::Battlefield | ZoneType::Stack))
            }
        };
        let (activates_with_x, retains_activation) = match candidate {
            ResolvedAbility::Activated(_, ability) => (
                ability.announces_x(),
                ability
                    .effects
                    .iter()
                    .any(crate::state::ability::Effect::retains_copy_ability),
            ),
            ResolvedAbility::Triggered(_) => (false, false),
        };
        (!retains_activation
            && provenance_complete(
                reads,
                source_present,
                announced.x.is_some(),
                activates_with_x,
            ))
        .then_some(candidate)
    }
}

fn provenance_complete(
    reads: impl Fn(ContextRead) -> bool,
    source_present: bool,
    has_x: bool,
    requires_x: bool,
) -> bool {
    ![
        ContextRead::PaidCost,
        ContextRead::SourceCastPayment,
        ContextRead::Remembered,
        ContextRead::TriggeringObject,
        ContextRead::TriggeringEventValue,
        ContextRead::TriggeringSpellManaSources,
        ContextRead::SourceAttachment,
        ContextRead::SourceRecordedState,
    ]
    .into_iter()
    .any(&reads)
        && (source_present
            || ![
                ContextRead::SourceObject,
                ContextRead::SourceLki,
                ContextRead::SourcePower,
            ]
            .into_iter()
            .any(&reads))
        && (has_x || !(requires_x || reads(ContextRead::AnnouncedX)))
}

fn clauses_match(clauses: &[TargetRequirement], announced: &Announced) -> bool {
    let x = i32::from(announced.x.unwrap_or_default());
    clauses.len() == announced.target_groups.len()
        && clauses
            .iter()
            .zip(&announced.target_groups)
            .all(|(clause, targets)| {
                clause.division.is_none()
                    && (clause.min_for(x, announced.kicked)..=clause.max_for(x, announced.kicked))
                        .contains(&targets.len())
            })
}
