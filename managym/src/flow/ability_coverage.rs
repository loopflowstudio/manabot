//! Catalog attribution for the bounded conformance runner. No rules state owns
//! these counters, and search clones run with the sink disabled.

use std::collections::BTreeMap;

use serde::Serialize;

use super::{
    decision::{EffectFrame, FrameCompletion},
    game::Game,
};
use crate::{
    cards::content_pack::default_content_pack,
    state::{
        ability::GrantKey,
        card::{CardDefId, SpellProfile},
        game_object::{ObjectId, PermanentId, PublicId},
        stack_object::StackObject,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AbilityKind {
    Spell,
    Adventure,
    Omen,
    Prepared,
    Activated,
    Triggered,
    Mana,
    TriggeredMana,
    Replacement,
    Static,
    Keyword,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct AbilityKey(pub CardDefId, pub AbilityKind, pub usize);

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct AbilityCounts {
    pub stacked: u64,
    pub resolved: u64,
    pub applied: u64,
}

impl AbilityCounts {
    pub(crate) fn accumulate(&mut self, other: Self) {
        self.stacked += other.stacked;
        self.resolved += other.resolved;
        self.applied += other.applied;
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct AbilityCoverageSink {
    pub counts: BTreeMap<AbilityKey, AbilityCounts>,
    abilities: BTreeMap<PublicId, AbilityKey>,
    spells: BTreeMap<ObjectId, AbilityKey>,
    pub mana_bonus: Option<AbilityKey>,
    pub mana_activations: BTreeMap<(PermanentId, usize), AbilityKey>,
    pub mana_output: BTreeMap<ObjectId, AbilityKey>,
}

impl AbilityCoverageSink {
    pub(crate) fn mana(&mut self, key: AbilityKey) {
        let counts = self.counts.entry(key).or_default();
        counts.stacked += 1;
        counts.resolved += 1;
    }

    pub(crate) fn resolve(&mut self, frame: &EffectFrame) {
        let mut completion = &frame.completion;
        let key = loop {
            match completion {
                FrameCompletion::Ability(id) => break self.abilities.remove(id),
                FrameCompletion::Spell { object, .. } => break self.spells.remove(object),
                FrameCompletion::Frame(parent)
                | FrameCompletion::Selection(parent)
                | FrameCompletion::Pass(parent) => completion = &parent.completion,
                _ => break None,
            }
        };
        if let Some(key) = key {
            self.counts.entry(key).or_default().resolved += 1;
        }
    }
}

impl Game {
    pub(super) fn coverage_face(&self, object: ObjectId) -> Option<CardDefId> {
        let face = match self.state.object(object) {
            Ok(object_row) => {
                if object_row.is_face_down() {
                    return None;
                }
                self.copiable_object(object).definition_id
            }
            Err(_) => self.object_lki(object).map_or_else(
                || {
                    self.state
                        .objects
                        .retained_base(object)
                        .map(|(base, _)| base)
                },
                |lki| {
                    Some(
                        lki.copiable
                            .as_ref()
                            .and_then(|value| value.definition_id)
                            .unwrap_or(lki.definition_id),
                    )
                },
            )?,
        };
        default_content_pack().definition(face).map(|_| face)
    }

    pub(super) fn coverage_grant(&self, grant: GrantKey) -> Option<AbilityKey> {
        let index = grant.static_slot()?;
        let permanent = grant.grantor()?;
        let source = self
            .permanent_object(permanent)
            .or_else(|| self.departed_permanent_lki(permanent).map(|lki| lki.object))?;
        let face = self.coverage_face(source)?;
        Some(AbilityKey(face, AbilityKind::Static, index))
    }

    pub(super) fn coverage_activation(
        &self,
        source: ObjectId,
        index: usize,
        ability: &crate::state::card::ActivatedAbilityDefinition,
    ) -> Option<AbilityKey> {
        if let Some(grant) = ability.acquired {
            return self.coverage_grant(grant);
        }
        let face = self.coverage_face(source)?;
        let printed = default_content_pack().definition(face)?;
        // The viewed index is primary when it identifies the printed program.
        // Dynamic prices are irrelevant to the catalog program.
        let same_program = |entry: &crate::state::card::ActivatedAbilityDefinition| {
            entry.effects == ability.effects && entry.costs == ability.costs
        };
        let index = if printed
            .activated_abilities
            .get(index)
            .is_some_and(same_program)
        {
            index
        } else {
            printed.activated_abilities.iter().position(same_program)?
        };
        Some(AbilityKey(face, AbilityKind::Activated, index))
    }

    pub(super) fn coverage_stack(&mut self, stack: &StackObject) {
        if self.ability_coverage.is_none() {
            return;
        }
        let key = match stack {
            StackObject::Spell(spell) => {
                let kind = match spell.profile {
                    SpellProfile::Adventure => AbilityKind::Adventure,
                    SpellProfile::Omen => AbilityKind::Omen,
                    _ if spell.from_prepared => AbilityKind::Prepared,
                    _ => AbilityKind::Spell,
                };
                let definition = spell.source_definition_id;
                let key = AbilityKey(definition, kind, 0);
                let sink = self.ability_coverage.as_mut().unwrap();
                sink.spells.insert(spell.object, key);
                sink.counts.entry(key).or_default().stacked += 1;
                return;
            }
            StackObject::TriggeredAbility(ability) => match ability.acquired {
                Some(grant) => self.coverage_grant(grant),
                None if ability.inline_effects.is_none() => Some(AbilityKey(
                    ability.source_definition_id,
                    AbilityKind::Triggered,
                    ability.ability_index,
                )),
                None => None,
            },
            StackObject::ActivatedAbility(ability) => match ability.acquired {
                Some(grant) => ability
                    .granted_by
                    .and_then(|grant| {
                        let face = self.coverage_face(grant.grantor)?;
                        let printed = default_content_pack().definition(face)?;
                        let (index, _) = printed
                            .statics
                            .iter()
                            .enumerate()
                            .filter(|(_, ability)| {
                                matches!(ability, crate::state::card::StaticAbility::AttachedHas(_))
                            })
                            .nth(grant.index)?;
                        Some(AbilityKey(face, AbilityKind::Static, index))
                    })
                    .or_else(|| self.coverage_grant(grant)),
                None => {
                    let face = self
                        .coverage_face(ability.source_object)
                        .unwrap_or(ability.source_definition_id);
                    let printed = default_content_pack().definition(face);
                    printed.and_then(|printed| {
                        let index = ability.ability_index;
                        let matches = |index| {
                            printed.activated_abilities.get(index).is_some_and(
                                |entry: &crate::state::card::ActivatedAbilityDefinition| {
                                    entry.effects == ability.effects
                                },
                            )
                        };
                        let printed_index = if matches(index) {
                            Some(index)
                        } else {
                            (0..printed.activated_abilities.len()).find(|&index| matches(index))
                        }?;
                        Some(AbilityKey(face, AbilityKind::Activated, printed_index))
                    })
                }
            },
        };
        if let Some(key) = key {
            let sink = self.ability_coverage.as_mut().unwrap();
            sink.abilities.insert(stack.id(), key);
            sink.counts.entry(key).or_default().stacked += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::state::{
        ability::{Ability, Actor, Condition, Effect, TriggerCondition, TurnStep},
        game_object::{AbilitySource, PlayerId},
        player::PlayerConfig,
        stack_object::TriggeredAbilityOnStack,
        zone::ZoneType,
    };

    #[test]
    fn an_intervening_if_can_stack_without_resolving() {
        let decks = ["one", "two"]
            .into_iter()
            .map(|name| PlayerConfig::new(name, [("Forest".into(), 24)].into()))
            .collect::<Vec<_>>();
        let mut game = Game::new(decks, 24301, true);
        game.ability_coverage = Some(Box::default());
        let player = PlayerId(0);
        let source = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let face = game.state[source].definition_id;
        let key = AbilityKey(face, AbilityKind::Triggered, 0);
        for condition in [
            Condition::AnyGraveyardAtLeast { count: 1 },
            Condition::Always,
        ] {
            let mut printing = default_content_pack()
                .definition(face)
                .unwrap()
                .printed
                .as_ref()
                .clone();
            printing.abilities.push(Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(condition),
                effects: vec![Effect::gain_life(1)],
            });
            let id = game.state.id_gen_mut().next_id();
            game.push_to_stack(StackObject::TriggeredAbility(TriggeredAbilityOnStack {
                id,
                controller: player,
                source_identity: AbilitySource::exact(source),
                source_definition_id: face,
                source_face: Some(Arc::new(printing)),
                source_lki: None,
                program: true,
                triggering_amount: 0,
                remembered: Vec::new(),
                source_transforms: 0,
                ability_index: 0,
                targets: Vec::new(),
                target_req_indices: Vec::new(),
                target_divisions: Vec::new(),
                context: None,
                player: None,
                kicked: false,
                x: 0,
                spent: Default::default(),
                chosen_modes: Vec::new(),
                inline_effects: None,
                intervening_if: None,
                acquired: None,
            }));
            game.resolve_top_of_stack();
            let counts = game.ability_coverage.as_ref().unwrap().counts[&key];
            assert_eq!(counts.resolved, counts.stacked - 1);
        }
    }
}
