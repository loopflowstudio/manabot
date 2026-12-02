//! The source spans of the effective spell or ability. A requirement index
//! addresses the flattened selected text; the policy sees its original bullet.
use super::{program, AgentError, Program};
use crate::state::{ability::Effect, card::PrintedCharacteristics};

pub(super) struct Instructions<'a> {
    spans: Vec<&'a [Effect]>,
    whole: bool,
}

impl<'a> Instructions<'a> {
    pub fn whole(effects: &'a [Effect]) -> Self {
        Self {
            spans: vec![effects],
            whole: true,
        }
    }

    pub fn spell(face: &'a PrintedCharacteristics, chosen: &[usize]) -> Self {
        Self::new(&face.spell_effects, chosen)
    }

    pub fn new(effects: &'a [Effect], chosen: &[usize]) -> Self {
        if !effects
            .iter()
            .any(|e| matches!(e, Effect::Modal(_) | Effect::TriggerModes(_)))
        {
            return Self::whole(effects);
        }
        let mut spans = Vec::new();
        for effect in effects {
            match effect {
                Effect::Modal(rule) | Effect::TriggerModes(rule) => {
                    spans.extend(chosen.iter().map(|&mode| rule.modes[mode].as_slice()));
                }
                _ => spans.push(std::slice::from_ref(effect)),
            }
        }
        Self {
            spans,
            whole: false,
        }
    }

    pub fn binding(&self, requirement: usize) -> Result<(Program, usize), AgentError> {
        if self.whole {
            return Ok((program(&self.spans[0])?, requirement));
        }
        // Same explicit-clause precedence as effect_target_requirements.
        let mut remaining = requirement;
        let mut explicit = false;
        for span in &self.spans {
            let clauses = span
                .iter()
                .filter(|e| matches!(e, Effect::TargetClause { .. }))
                .count();
            if remaining < clauses {
                return Ok((program(span)?, remaining));
            }
            explicit |= clauses != 0;
            remaining -= clauses;
        }
        if !explicit && requirement == 0 {
            if let Some(span) = self
                .spans
                .iter()
                .find(|s| s.iter().any(|e| e.target_spec().is_some()))
            {
                return Ok((program(span)?, 0));
            }
        }
        Err(AgentError(
            "Scene target has no consuming instruction".into(),
        ))
    }
}
