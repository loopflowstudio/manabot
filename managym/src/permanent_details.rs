//! Academy reads effective battlefield abilities from the same layered objects
//! as combat. Public permanent ids join these details to either viewer's rows.
use crate::state::ability::TriggerProgram;
use std::{collections::BTreeMap, sync::LazyLock};

use crate::{
    agent::ability_description::cost_description,
    cards::content_pack::default_content_pack,
    experience::{
        AbilityGrantView, KeywordAbilityView, PermanentDetails, PermanentRestriction,
        RestrictionView,
    },
    flow::statics::RestrictionSource,
    state::{
        ability::{
            Ability, AbilityOrigin, Condition, Effect, EffectValue, PaymentCost, Per,
            TriggerCondition, TriggerSubject,
        },
        card::{Keywords, Restriction},
        game_object::PlayerId,
        mana::Color,
    },
    Game,
};

fn payment_cost_part(cost: &PaymentCost) -> String {
    match cost {
        PaymentCost::Mana(cost) => cost_description(cost),
        PaymentCost::Life(n) => format!("Pay {n} life"),
        PaymentCost::LifeValue(_) => "Pay life".into(),
        PaymentCost::GetCounters { kind, count } => {
            format!(
                "Get {count} {} counters",
                crate::agent::ability_description::counter_description(*kind)
            )
        }
        PaymentCost::Reveal(_) => "Reveal a card".into(),
        PaymentCost::Discard | PaymentCost::DiscardMatching(_) => "Discard a card".into(),
        PaymentCost::Waterbend { .. } => {
            format!("Waterbend {}", cost.waterbend_symbols().unwrap_or_default())
        }
        PaymentCost::Forage => "Forage".into(),
        PaymentCost::ExileFromGraveyard { count, .. } => {
            format!("Exile {count} cards from your graveyard")
        }
        PaymentCost::All(parts) | PaymentCost::AnyOf(parts) => parts
            .iter()
            .map(payment_cost_part)
            .collect::<Vec<_>>()
            .join(if matches!(cost, PaymentCost::AnyOf(_)) {
                " or "
            } else {
                ", "
            }),
        PaymentCost::Sacrifice(cost) => format!("Sacrifice {} permanents", cost.count),
        PaymentCost::ReturnToHand(cost) => format!("Return {} permanents to hand", cost.count),
        PaymentCost::RemoveCounters { count, kind, .. } => format!(
            "Remove {count} {} counters",
            kind.map(crate::agent::ability_description::counter_description)
                .unwrap_or("any kind of")
        ),
        PaymentCost::Exile { .. } => "Exile a card".into(),
        PaymentCost::Object { what, how } => format!(
            "{} {}",
            crate::agent::ability_description::paid_object_verb(*how),
            crate::agent::ability_description::paid_object_name(what)
        ),
        PaymentCost::Behold(predicate) => format!(
            "Behold {}",
            crate::agent::ability_description::predicate_description(predicate, "a card")
        ),
        PaymentCost::Tap(cost, _) => format!(
            "Tap {} untapped {}",
            cost.count,
            crate::agent::ability_description::predicate_description(&cost.predicate, "permanents")
        ),
        PaymentCost::TapPower { power, .. } => {
            format!("Tap creatures with total power {power}")
        }
        PaymentCost::AddCounters { kind, count } => format!(
            "Put {count} {} counters on this",
            crate::agent::ability_description::counter_description(*kind)
        ),
        PaymentCost::Loyalty(cost) => cost.to_string(),
    }
}

/// A keyword trigger's public name. ActiveIf is evaluated for its controller;
/// intervening "if" and other trigger shapes are distinct rules.
fn keyword_label(ability: &Ability, active: impl FnOnce(&Condition) -> bool) -> Option<String> {
    static PROWESS: LazyLock<Ability> = LazyLock::new(Ability::prowess);
    if ability == &*PROWESS {
        return Some("Prowess".into());
    }
    let Ability::Triggered {
        condition,
        intervening_if: None,
        program: TriggerProgram::Effects(effects),
    } = ability
    else {
        return None;
    };
    let condition = match condition {
        TriggerCondition::ActiveIf {
            active_if,
            condition,
        } => {
            if !active(active_if) {
                return None;
            }
            condition.as_ref()
        }
        other => other,
    };
    match effects.as_slice() {
        [Effect::AddMana {
            mana,
            amount,
            until_end_of_combat: true,
        }] if condition == &TriggerCondition::attacks(TriggerSubject::This, Per::Object) => {
            let red = mana.mana[Color::Red as usize];
            if red == 0 || mana.classes.is_some() || mana.total() != u16::from(red) {
                return None;
            }
            match amount {
                EffectValue::Fixed(1) => Some(format!("Firebending {red}")),
                EffectValue::Fixed(_) => None,
                _ => Some("Firebending X".into()),
            }
        }
        [Effect::CounterUnlessPays {
            x: None,
            cost,
            exile_if: None,
        }] if matches!(
            condition,
            TriggerCondition::BecomesTargeted {
                subject: TriggerSubject::This,
                by: crate::state::ability::Actor::Opponent,
                spell: None,
                players: false,
                abilities_only: false,
            }
        ) =>
        {
            Some(match cost {
                PaymentCost::Mana(cost) => format!("Ward {}", cost_description(cost)),
                other => format!("Ward—{}", payment_cost_part(other)),
            })
        }
        _ => None,
    }
}

impl Game {
    pub fn permanent_details(&self, viewer: PlayerId) -> BTreeMap<u32, PermanentDetails> {
        let sides = [viewer, PlayerId(1 - viewer.0)];
        let ids = sides
            .into_iter()
            .flat_map(|side| self.iter_battlefield_including_phased_out(side));
        let grant = |origin| match origin {
            AbilityOrigin::Permanent(id) => AbilityGrantView {
                source: Some(self.characteristics(id).name.clone()),
                ..Default::default()
            },
            AbilityOrigin::Object(id) => AbilityGrantView {
                source: Some({
                    let name = &self.state[id].name;
                    if name.is_empty() {
                        self.unnamed_label(id).to_owned()
                    } else {
                        name.clone()
                    }
                }),
                ..Default::default()
            },
            AbilityOrigin::Effect(timestamp) => AbilityGrantView {
                effect_timestamp: Some(timestamp.0),
                ..Default::default()
            },
            AbilityOrigin::Counter => AbilityGrantView {
                counter: true,
                ..Default::default()
            },
            AbilityOrigin::Own => AbilityGrantView::default(),
        };
        self.characteristics_many(ids)
            .map(|(id, view)| {
                let permanent = self.state.permanents[id].as_ref().unwrap();
                let controller = permanent.controller;
                let keyword_abilities = view
                    .triggered_abilities
                    .iter()
                    .filter_map(|trigger| {
                        let label = keyword_label(&trigger.ability, |condition| {
                            self.check_static_condition(condition, controller)
                        })?;
                        let origin = grant(trigger.origin);
                        Some(KeywordAbilityView {
                            label,
                            granted: trigger.origin != AbilityOrigin::Own,
                            effect_timestamp: origin.effect_timestamp,
                            source: origin.source,
                        })
                    })
                    .collect();
                let mut block_prohibitions = self.unconditional_block_prohibitions(id);
                let restrictions = [
                    (
                        PermanentRestriction::CantBeBlocked,
                        Restriction::CantBeBlocked,
                        self.cant_be_blocked_unconditionally(id, &view, controller),
                    ),
                    (
                        PermanentRestriction::CantBlock,
                        Restriction::CantBlock,
                        !block_prohibitions.is_empty(),
                    ),
                    (
                        PermanentRestriction::CantAttackOrBlock,
                        Restriction::CantAttackOrBlock,
                        self.cant_attack_or_block(id, &view, controller),
                    ),
                    (
                        PermanentRestriction::DoesntUntap,
                        Restriction::DoesntUntap,
                        self.doesnt_untap(id),
                    ),
                    (
                        PermanentRestriction::CantBecomeUntapped,
                        Restriction::CantBecomeUntapped,
                        self.cant_become_untapped(id),
                    ),
                    (
                        PermanentRestriction::MustAttack,
                        Restriction::AttacksEachCombat,
                        self.must_attack(id),
                    ),
                    (
                        PermanentRestriction::CantAttack,
                        Restriction::CantAttack,
                        self.has_restriction(id, Restriction::CantAttack),
                    ),
                    (
                        PermanentRestriction::CantAttackAlone,
                        Restriction::CantAttackAlone,
                        self.has_restriction(id, Restriction::CantAttackAlone),
                    ),
                ]
                .into_iter()
                .filter(|(_, _, active)| *active)
                .flat_map(|(kind, rule, _)| {
                    let sources = if rule == Restriction::CantBlock {
                        std::mem::take(&mut block_prohibitions)
                    } else {
                        self.external_restriction_sources(id, rule)
                    };
                    let own = sources.is_empty().then_some(id).into_iter();
                    own.chain(sources).map(move |source| RestrictionView {
                        kind,
                        source: (source != id).then(|| self.characteristics(source).name.clone()),
                        amount: None,
                    })
                })
                .chain(
                    self.min_blocker_sources(id)
                        .into_iter()
                        .map(|(source, count)| {
                            let source = match source {
                                RestrictionSource::Static(source) => (source != id)
                                    .then(|| self.characteristics(source).name.clone()),
                                RestrictionSource::Effect(definition) => definition
                                    .and_then(|id| default_content_pack().definition(id))
                                    .map(|definition| definition.name.clone()),
                            };
                            RestrictionView {
                                kind: PermanentRestriction::MinBlockers,
                                source,
                                amount: Some(u32::from(count)),
                            }
                        }),
                )
                .collect();
                (
                    permanent.id.0,
                    PermanentDetails {
                        attacks_despite_defender: self
                            .attacks_despite_defender(id, &view, controller),
                        keyword_abilities,
                        keyword_grants: (view.keywords != Keywords::default()).then(|| {
                            view.keyword_grants
                                .iter()
                                .map(|(keyword, source)| {
                                    (keyword.name().to_owned(), grant(*source))
                                })
                                .collect()
                        }),
                        restrictions,
                    },
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permanent_details_recognize_keyword_declarations_on_every_face_and_token() {
        for face in default_content_pack().definitions() {
            let labels: Vec<_> = face
                .abilities
                .iter()
                .filter_map(|ability| keyword_label(ability, |_| true))
                .collect();
            // Keyword lines can be comma-separated and followed by reminder
            // text. A spell naming a token or granting an ability isn't a declaration.
            let text = face.text_box.to_lowercase();
            let declarations: Vec<_> = text
                .lines()
                .flat_map(|line| line.split(" (").next().unwrap().split(", "))
                .map(|clause| clause.strip_prefix("this creature has ").unwrap_or(clause))
                .collect();
            for keyword in ["prowess", "firebending", "ward"] {
                let printed = declarations.iter().any(|clause| match keyword {
                    "prowess" => *clause == keyword,
                    "firebending" => clause
                        .strip_prefix("firebending ")
                        .and_then(|rest| rest.split_whitespace().next())
                        .is_some_and(|amount| amount == "x" || amount.parse::<u8>().is_ok()),
                    _ => clause.starts_with("ward {") || clause.starts_with("ward—"),
                });
                assert_eq!(
                    labels
                        .iter()
                        .any(|label| label.to_lowercase().starts_with(keyword)),
                    printed,
                    "{}: {keyword} in {}",
                    face.key,
                    face.text_box
                );
            }
        }
    }
}
