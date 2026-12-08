//! The source spans of the effective spell or ability. A requirement index
//! addresses the flattened selected text; the policy sees its original bullet.
use super::{program, Program, SceneReadError, Span};
use crate::cards::tokens::TokenKind;
use crate::{
    flow::resolution::stacked_trigger_rule,
    state::{
        ability::{Effect, TriggerProgram},
        card::PrintedCharacteristics,
        game_object::Object,
        stack_object::StackObject,
    },
    Game,
};

/// A mode borrowing abilities binds the exiled printing by catalog reference.
pub(super) fn effect_program(effects: &[Effect]) -> Result<Program, SceneReadError> {
    if let [Effect::HaveAbilitiesOf { definition }] = effects {
        return Ok(vec![
            (
                TokenKind::Variant as u16,
                crate::cards::tokens::name_value("Effect::HaveAbilitiesOf"),
            ),
            definition
                .catalog_id()
                .map_or((TokenKind::Null as u16, 0), |id| {
                    (TokenKind::DefinitionRef as u16, id.0 as i32)
                }),
        ]);
    }
    program(&effects)
}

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

    pub fn stack(game: &'a Game, item: &'a StackObject, copy_face: Option<&'a Object>) -> Self {
        match item {
            StackObject::Spell(s) => Self::spell(
                copy_face.unwrap_or_else(|| &game.state[s.object]),
                &s.chosen_modes,
            ),
            StackObject::ActivatedAbility(a) => Self::whole(&a.effects),
            StackObject::TriggeredAbility(t) => {
                Self::trigger(stacked_trigger_rule(t).program, &t.chosen_modes)
            }
        }
    }

    pub fn trigger(program: &'a TriggerProgram, chosen: &[usize]) -> Self {
        match program {
            TriggerProgram::Effects(effects) => Self::whole(effects),
            TriggerProgram::Modes(rule) => Self {
                spans: chosen
                    .iter()
                    .map(|&mode| rule.modes[mode].as_slice())
                    .collect(),
                whole: false,
            },
        }
    }

    pub fn new(effects: &'a [Effect], chosen: &[usize]) -> Self {
        if !effects.iter().any(|e| matches!(e, Effect::Modal(_))) {
            return Self::whole(effects);
        }
        let mut spans = Vec::new();
        for effect in effects {
            match effect {
                Effect::Modal(rule) => {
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

    fn clause(&self, requirement: usize) -> Result<(usize, usize), SceneReadError> {
        if self.whole {
            return Ok((0, requirement));
        }
        // Same explicit-clause precedence as effect_target_requirements.
        let mut remaining = requirement;
        let mut explicit = false;
        for (index, span) in self.spans.iter().enumerate() {
            let clauses = span
                .iter()
                .filter(|e| matches!(e, Effect::TargetClause { .. }))
                .count();
            if remaining < clauses {
                return Ok((index, remaining));
            }
            explicit |= clauses != 0;
            remaining -= clauses;
        }
        if !explicit && requirement == 0 {
            if let Some(index) = self
                .spans
                .iter()
                .position(|s| s.iter().any(|e| e.target_spec().is_some()))
            {
                return Ok((index, 0));
            }
        }
        Err(SceneReadError::projection(
            "target has no consuming instruction",
        ))
    }

    pub fn prompt(&self, requirement: usize) -> Result<(Program, usize), SceneReadError> {
        let (index, operand) = self.clause(requirement)?;
        Ok((program(&self.spans[index])?, operand))
    }

    /// The node's first program owns the selected effects. A trigger with an
    /// intervening condition carries them alongside its condition.
    pub fn binding(
        &self,
        requirement: usize,
        body: &Program,
    ) -> Result<(Span, usize), SceneReadError> {
        let (index, operand) = self.clause(requirement)?;
        let effects: Vec<_> = self.spans.iter().flat_map(|span| span.iter()).collect();
        let selected = program(&effects)?;
        let base = if *body == selected {
            0
        } else {
            body.windows(selected.len())
                .rposition(|window| window == selected)
                .ok_or_else(|| SceneReadError::projection("target is outside its source program"))?
        };
        if self.whole {
            return Ok((
                Span {
                    text: 0,
                    start: base,
                    end: base + selected.len(),
                },
                operand,
            ));
        }
        // Each standalone effect list has one opening and one closing word.
        // The selected program flattens its bullets inside one pair of delimiters.
        let mut start = base + 1;
        for span in &self.spans[..index] {
            start += program(span)?.len() - 2;
        }
        let end = start + program(&self.spans[index])?.len() - 2;
        Ok((
            Span {
                text: 0,
                start,
                end,
            },
            operand,
        ))
    }
}

#[test]
fn effect_execution_borrowed_abilities_bind_the_exiled_printing() {
    use crate::cards::content_pack::default_content_pack;
    use crate::cards::tokens::name_value;
    use crate::state::card::CardDefId;
    let ogre = default_content_pack().definition_id("Gray Ogre").unwrap();
    for (definition, reference) in [
        (ogre, (TokenKind::DefinitionRef as u16, ogre.0 as i32)),
        (CardDefId::ANONYMOUS, (TokenKind::Null as u16, 0)),
    ] {
        assert_eq!(
            effect_program(&[Effect::HaveAbilitiesOf { definition }]).unwrap(),
            [
                (
                    TokenKind::Variant as u16,
                    name_value("Effect::HaveAbilitiesOf")
                ),
                reference
            ],
        );
    }
}
