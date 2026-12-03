//! Combatants, their defenders and the damage assigned so far this step.
use super::{offers::unsupported, ArrowRole, OfferRole, Projection, PromptKind};
use crate::{
    agent::action::{Action, AgentError},
    cards::tokens::TokenKind,
    flow::{game::CombatDamagePass, proposed_event::ProposedDamageTarget},
    state::game_object::Target,
};

impl Projection<'_> {
    pub(super) fn combat_relations(&mut self) {
        let game = self.game;
        let Some(combat) = &game.state.combat else {
            return;
        };
        for &(attacker, defender) in &combat.attack_targets {
            let Some(&source) = self.targets.get(&Target::Permanent(attacker)) else {
                continue;
            };
            if let Some(defender) = defender.and_then(|t| game.attack_target_subject(t)) {
                let target = self.target(defender);
                self.arrow(source, target, ArrowRole::Attacks);
            }
            if let Some(blockers) = combat.attacker_to_blockers.get(&attacker) {
                for &blocker in blockers {
                    if let Some(&row) = self.targets.get(&Target::Permanent(blocker)) {
                        self.arrow(row, source, ArrowRole::Blocks);
                    }
                }
            }
        }
    }

    pub(super) fn combat_damage(
        &mut self,
        pass: CombatDamagePass,
        assigned: &[i32],
        actions: &[Action],
    ) -> Result<(), AgentError> {
        let game = self.game;
        let split = game
            .visit_combat_damage(pass, assigned, |source, target, amount| {
                let source = self.cards[&source];
                let target = match target {
                    ProposedDamageTarget::Player(seat) => self.targets[&Target::Player(seat)],
                    ProposedDamageTarget::Object(object) => self.cards[&object],
                };
                self.arrow(source, target, ArrowRole::AssignedDamage).amount = Some(amount);
            })
            .ok_or_else(|| AgentError("combat damage assignments already complete".into()))?;
        self.scene.prompt_kind = PromptKind::AssignCombatDamage.word();
        self.scene.about = Some(self.card(split.attacker)?);
        let blocker = self.card(split.blocker)?;
        let number = |n| vec![(TokenKind::Integer as u16, n)];
        self.prompt_program = number(split.remaining);
        self.prompt_arrows.push((ArrowRole::Target, blocker));
        if split.last {
            // A discretionary split at the last blocker can only send the
            // balance to the trampler's actual defender.
            let defender = game
                .state
                .permanent_of(split.attacker)
                .and_then(|id| game.state.combat.as_ref()?.defender(id))
                .and_then(|defender| game.attack_target_subject(defender))
                .ok_or_else(|| AgentError("missing combat damage defender".into()))?;
            let target = self.target(defender);
            self.prompt_arrows.push((ArrowRole::RemainderTo, target));
        }
        self.offers(actions, |_, action| {
            let Action::ChooseMode { mode, .. } = action else {
                return Err(unsupported(action));
            };
            let amount = *mode as i32;
            Ok((
                vec![
                    OfferRole::AssignDamage.text(number(amount)),
                    OfferRole::Remaining.text(number(split.remaining - amount)),
                ],
                vec![blocker],
            ))
        })
    }
}
