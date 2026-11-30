//! Compile small, typed estimates from the public card programs once per pack.

use std::sync::OnceLock;

use crate::{
    cards::content_pack::default_content_pack,
    state::{
        ability::{
            Ability, Condition, Effect, EffectValue, ObjectSelector, TargetSpec, TriggerCondition,
            TriggerSubject,
        },
        card::{
            ActivationZone, CardDefId, CardType, InsetSpell, PrintedCharacteristics, StaticAbility,
        },
        effect::Modification,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Polarity {
    Beneficial,
    Harmful,
}

#[derive(Default)]
pub(super) struct Effects {
    signs: u8,
    pub(super) target: Option<&'static TargetSpec>,
    pub(super) damage: i32,
    pub(super) kicker_damage: i32,
    pub(super) lesson_damage: i32,
    pub(super) pump: (i32, i32),
    pub(super) self_pump: bool,
    pub(super) counter: bool,
    pub(super) fetch: bool,
    pub(super) cards: f32,
    pub(super) tokens: f32,
    pub(super) life: bool,
}

impl Effects {
    pub(super) fn polarity(&self) -> Option<Polarity> {
        match self.signs {
            1 => Some(Polarity::Beneficial),
            2 => Some(Polarity::Harmful),
            _ => None,
        }
    }

    fn mark(&mut self, target: &ObjectSelector, sign: u8) {
        if target.target_spec().is_some() || matches!(target, ObjectSelector::ClauseTarget(_)) {
            self.signs |= sign;
        }
    }

    fn visit(&mut self, effects: &'static [Effect], kicked: bool, weight: f32) {
        for effect in effects {
            self.target = self.target.or_else(|| effect.target_spec());
            match effect {
                Effect::If {
                    condition: Condition::Kicked,
                    then,
                    otherwise,
                } => {
                    if kicked {
                        self.visit(then, true, weight);
                    } else {
                        let prior = self.damage;
                        self.visit(otherwise, false, weight);
                        self.kicker_damage -= self.damage - prior;
                        self.visit(then, true, weight);
                    }
                }
                Effect::If {
                    then, otherwise, ..
                }
                | Effect::OptionalPayment {
                    if_paid: then,
                    if_declined: otherwise,
                    ..
                } => {
                    self.visit(then, kicked, 0.5 * weight);
                    self.visit(otherwise, kicked, 0.5 * weight);
                }
                Effect::TargetClause { effects, .. } | Effect::ForPlayer { effects, .. } => {
                    self.visit(effects, kicked, weight);
                }
                Effect::Repeat { count, effect } => {
                    self.visit(
                        std::slice::from_ref(effect.as_ref()),
                        kicked,
                        weight * estimate(count),
                    );
                }
                Effect::SelectCards {
                    from,
                    predicate,
                    effects,
                    if_declined,
                    ..
                } => {
                    self.fetch |= *from == ObjectSelector::Zone(ZoneType::Library)
                        && predicate.card_type == Some(CardType::Land)
                        && predicate.supertype.as_deref() == Some("basic");
                    self.visit(effects, kicked, weight);
                    self.visit(if_declined, kicked, 0.25 * weight);
                }
                Effect::DealDamage { amount, what, .. } => {
                    self.mark(what, 2);
                    match amount {
                        EffectValue::Fixed(amount) if kicked => self.kicker_damage += amount,
                        EffectValue::Fixed(amount) => self.damage += amount,
                        EffectValue::GraveyardMatching { base, predicate }
                            if predicate.subtype.as_deref() == Some("Lesson")
                                && *predicate
                                    == (CardPredicate {
                                        subtype: predicate.subtype.clone(),
                                        ..Default::default()
                                    }) =>
                        {
                            self.damage += base;
                            self.lesson_damage += 1;
                        }
                        _ => (),
                    }
                }
                Effect::CounterSpell { what, .. } | Effect::CounterAbility { what } => {
                    self.mark(what, 2);
                    self.counter = true;
                }
                Effect::CounterUnlessPays { .. } => {
                    self.signs |= 2;
                    self.counter = true;
                }
                Effect::Destroy { what } | Effect::Airbend { what } => self.mark(what, 2),
                Effect::Move {
                    what,
                    to: ZoneType::Exile | ZoneType::Graveyard | ZoneType::Hand | ZoneType::Library,
                    ..
                } => self.mark(what, 2),
                Effect::Untap { what } => self.mark(what, 1),
                Effect::ApplyContinuous {
                    affected,
                    modification,
                    ..
                } => match modification {
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(p),
                        toughness: EffectValue::Fixed(t),
                    } => {
                        if *p >= 0 && *t >= 0 {
                            self.mark(affected, 1);
                            self.self_pump |= *p > 0
                                && matches!(
                                    affected,
                                    ObjectSelector::This | ObjectSelector::ExactSource
                                );
                        } else if *p <= 0 && *t <= 0 {
                            self.mark(affected, 2);
                        }
                        self.pump.0 += p;
                        self.pump.1 += t;
                    }
                    Modification::AddKeywords(_) => self.mark(affected, 1),
                    Modification::LoseAllAbilities | Modification::SetBasePt { .. } => {
                        self.mark(affected, 2)
                    }
                    _ => (),
                },
                Effect::DrawCards { count } => self.cards += weight * estimate(count),
                Effect::CreateToken { count, .. } => self.tokens += weight * estimate(count),
                Effect::GainLife { .. } => self.life = true,
                _ => (),
            }
        }
    }
}

fn estimate(amount: &EffectValue) -> f32 {
    match amount {
        EffectValue::Fixed(n) => (*n).clamp(0, 6) as f32,
        _ => 1.0,
    }
}

#[derive(Default)]
pub(super) struct Profile {
    pub(super) instant: bool,
    pub(super) color_bits: u8,
    pub(super) spell: Effects,
    pub(super) mana_source: bool,
    pub(super) abilities: Vec<Effects>,
    /// Value of repeatable and entry abilities, in creature-size units.
    pub(super) board_bonus: f32,
    pub(super) entry_bonus: f32,
    pub(super) modes: Vec<Effects>,
}

impl Profile {
    fn from_printed(p: &'static PrintedCharacteristics) -> Self {
        let mut profile = Self {
            instant: p.types.types.contains(&CardType::Instant),
            color_bits: p.color_bits(),
            mana_source: !p.mana_abilities.is_empty(),
            ..Self::default()
        };
        profile.spell.visit(&p.spell_effects, false, 1.0);
        profile.spell.target = p
            .targeting
            .first()
            .map(|req| &req.spec)
            .or(profile.spell.target);
        profile.modes = p
            .spell_effects
            .iter()
            .find_map(|effect| match effect {
                Effect::Modal { modes } => Some(
                    modes
                        .iter()
                        .map(|effects| {
                            let mut mode = Effects::default();
                            mode.visit(effects, false, 1.0);
                            mode
                        })
                        .collect(),
                ),
                _ => None,
            })
            .unwrap_or_default();
        for ability in &p.abilities {
            let Ability::Triggered {
                condition, effects, ..
            } = ability;
            let mut trigger = Effects::default();
            trigger.visit(effects, false, 1.0);
            let impact = 0.25
                + 0.65 * trigger.cards
                + 0.55 * trigger.tokens
                + if trigger.polarity() == Some(Polarity::Harmful) {
                    0.55
                } else {
                    0.0
                };
            if matches!(
                condition,
                TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This
                }
            ) {
                profile.entry_bonus += impact;
            } else {
                profile.board_bonus += impact;
            }
        }
        for ability in &p.activated_abilities {
            let mut effects = Effects::default();
            if ability.zone == ActivationZone::Battlefield {
                effects.visit(&ability.effects, false, 1.0);
                if !effects.fetch {
                    profile.board_bonus += 0.25;
                }
            }
            profile.abilities.push(effects);
        }
        profile.board_bonus += 0.4
            * p.statics
                .iter()
                .filter(|ability| matches!(ability, StaticAbility::Continuous(_)))
                .count() as f32;
        profile
    }

    pub(super) fn ability(&self, index: Option<usize>) -> impl Iterator<Item = &Effects> {
        self.abilities
            .iter()
            .enumerate()
            .filter_map(move |(i, effects)| index.is_none_or(|index| i == index).then_some(effects))
    }
}

struct CardProfiles {
    front: Profile,
    inset: Option<(u8, Profile)>,
    back: Option<i32>,
}

fn profiles() -> &'static [CardProfiles] {
    static PROFILES: OnceLock<Vec<CardProfiles>> = OnceLock::new();
    PROFILES.get_or_init(|| {
        let pack = default_content_pack();
        pack.definitions()
            .map(|definition| {
                let printed = &definition.printed;
                let inset = printed.inset.as_ref().and_then(|inset| {
                    let code = match inset {
                        InsetSpell::Adventure(_) => 1,
                        InsetSpell::Omen(_) => 2,
                        InsetSpell::Prepared(_) => return None,
                    };
                    Some((code, Profile::from_printed(inset.characteristics())))
                });
                CardProfiles {
                    front: Profile::from_printed(printed),
                    inset,
                    back: definition
                        .back_face
                        .as_deref()
                        .and_then(|name| pack.definition_id(name))
                        .map(|CardDefId(id)| id as i32),
                }
            })
            .collect()
    })
}

pub(super) fn profile(key: i32, spell_profile: u8) -> Option<&'static Profile> {
    let row = profiles().get(usize::try_from(key).ok()?)?;
    match spell_profile {
        0 => Some(&row.front),
        3 => profile(row.back?, 0),
        code => row
            .inset
            .as_ref()
            .filter(|(id, _)| code == *id)
            .map(|(_, p)| p),
    }
}
