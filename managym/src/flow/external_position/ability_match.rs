//! Match a printed referee ability to its catalog slot by event or activation cost.

use super::{valid_modes, Announced, StackKind};
use crate::{
    agent::ability_description::cost_description,
    state::{
        ability::{ContextRead, TargetRequirement, TriggerCondition, TriggerEvent, TurnStep},
        card::{ActivatedAbilityDefinition, PrintedCharacteristics},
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
}

impl ActivationCost {
    pub fn from_definition(ability: &ActivatedAbilityDefinition) -> Self {
        Self {
            mana: cost_description(&ability.mana_cost),
            tap: ability.taps_source(),
        }
    }

    pub(super) fn matches(&self, ability: &ActivatedAbilityDefinition) -> bool {
        self.tap == ability.taps_source()
            && mana_symbols(&self.mana) == mana_symbols(&cost_description(&ability.mana_cost))
    }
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

pub(super) fn trigger_mode(condition: &TriggerCondition) -> Option<&'static str> {
    use TriggerCondition as C;
    Some(match condition {
        C::OnceEachTurn { condition }
        | C::WasCast { condition }
        | C::WasCreated { condition }
        | C::WhileSourceAttacking { condition }
        | C::Prepared { condition }
        | C::FromZone { condition, .. } => return trigger_mode(condition),
        C::EntersTheBattlefield { .. } => "enters",
        C::Dies { .. } => "dies",
        C::LeavesTheBattlefield { .. } => "leaves",
        C::Attacks { .. } => "Attacks",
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
        let mut candidates = match kind {
            StackKind::Ability => self
                .activations(face)
                .filter(|(_, ability)| {
                    announced.modes.is_empty()
                        && clauses_match(&ability.target_requirements(), announced)
                })
                .map(|(index, ability)| ResolvedAbility::Activated(index, ability))
                .collect::<Vec<_>>(),
            StackKind::Trigger => {
                let mode = self.trigger_mode.as_deref()?;
                face.abilities
                    .iter()
                    .enumerate()
                    .filter(|(_, ability)| {
                        let rule = ability.trigger_rule();
                        let TriggerEvent::Condition(condition) = rule.event else {
                            return false;
                        };
                        event_matches(condition, mode)
                            && valid_modes(rule.modes(), announced)
                            && clauses_match(
                                &rule.target_requirements(Some(&announced.modes)),
                                announced,
                            )
                    })
                    .map(|(index, _)| ResolvedAbility::Triggered(index))
                    .collect()
            }
            StackKind::Spell => return None,
        };
        if candidates.len() != 1 {
            return None;
        }

        // Identify the candidate before checking provenance. Discarding an
        // unreconstructible candidate first could make a different slot unique.
        let candidate = candidates.pop()?;
        let reads = |read: ContextRead| match candidate {
            ResolvedAbility::Activated(_, ability) => read.in_effects(&ability.effects),
            ResolvedAbility::Triggered(index) => face.abilities[index]
                .trigger_rule()
                .reads_for_modes(read, Some(&announced.modes)),
        };
        let unsupported = [
            ContextRead::PaidCost,
            ContextRead::SourceCastPayment,
            ContextRead::Remembered,
            ContextRead::TriggeringObject,
            ContextRead::TriggeringEventValue,
            ContextRead::TriggeringSpellManaSources,
            ContextRead::SourceAttachment,
        ];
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
        let needs_x = activates_with_x || reads(ContextRead::AnnouncedX);
        (!unsupported.into_iter().any(reads)
            && !retains_activation
            && (source_present
                || ![
                    ContextRead::SourceObject,
                    ContextRead::SourceLki,
                    ContextRead::SourcePower,
                ]
                .into_iter()
                .any(reads))
            && (announced.x.is_some() || !needs_x))
            .then_some(candidate)
    }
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
