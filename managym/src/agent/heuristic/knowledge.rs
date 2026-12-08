//! Compile small, typed estimates from the public card programs once per pack.

use crate::state::ability::Modes;
use crate::state::ability::TriggerProgram;
use std::sync::OnceLock;

use crate::{
    agent::observation::spell_profile_code,
    cards::content_pack::default_content_pack,
    state::{
        ability::{
            effect_target_requirements, Ability, Actor, ArithmeticOp, BoundController, CastFrom,
            Condition, Effect, EffectValue, KeywordAction, ObjectClause, ObjectSelector,
            PaymentCost, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition,
            TriggerSubject, Whose,
        },
        card::{
            ActivatedAbilityDefinition, ActivationZone, CardDefId, CardType, Keyword, Keywords,
            PrintedCharacteristics, Restriction, StaticAbility, StaticScope,
        },
        effect::{EffectDuration, Modification},
        mana::{Color, Mana},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Polarity {
    Beneficial,
    Harmful,
    Mixed,
    #[default]
    Unknown,
}

impl Polarity {
    fn include(&mut self, other: Self) {
        *self = match (*self, other) {
            (Self::Unknown, p) | (p, Self::Unknown) => p,
            (a, b) if a == b => a,
            _ => Self::Mixed,
        };
    }
}

#[derive(Clone, Copy)]
pub(super) enum Removal {
    Destroy,
    Exile,
    Bounce,
    Airbend,
    Disable,
    Freeze,
    CantBlock,
    Control,
    Tap,
}

#[derive(Clone, Copy)]
pub(super) struct Sweep {
    pub(super) clause: &'static ObjectClause,
    pub(super) controller: Option<BoundController>,
    pub(super) max_mana_value: Option<&'static EffectValue>,
}

#[derive(Default, PartialEq, Eq)]
pub(super) struct Damage {
    pub(super) fixed: i32,
    pub(super) lessons: i32,
    pub(super) x: i32,
    pub(super) creatures: i32,
    pub(super) lands: i32,
}

impl Damage {
    fn add(&mut self, amount: &EffectValue, repeat: i32) {
        match amount {
            EffectValue::Fixed(n) => self.fixed += n * repeat,
            EffectValue::X | EffectValue::TargetDivision => self.x += repeat,
            EffectValue::Arithmetic {
                op: ArithmeticOp::Add,
                left,
                right,
            } => {
                self.add(left, repeat);
                self.add(right, repeat);
            }
            EffectValue::Objects { of, in_zone: None } => {
                if let ObjectSelector::Each {
                    clause,
                    controller: None,
                    ..
                } = of.as_ref()
                {
                    if let Some(predicate) =
                        clause.sole_battlefield_predicate(Whose::controlled_by(Actor::You))
                    {
                        match predicate.card_type {
                            Some(CardType::Creature) => self.creatures += repeat,
                            Some(CardType::Land) => self.lands += repeat,
                            _ => {}
                        }
                        return;
                    }
                    if clause
                        .sole_zone_owner_predicate(ZoneType::Graveyard)
                        .is_some_and(|(owner, predicate)| {
                            owner == Actor::You && predicate.subtype.as_deref() == Some("Lesson")
                        })
                    {
                        self.lessons += repeat;
                        return;
                    }
                }
                self.fixed += repeat;
            }
            _ => self.fixed += repeat,
        }
    }

    pub(super) fn amount(&self, lessons: i32, creatures: i32, lands: i32, x: i32) -> i32 {
        self.fixed
            + self.lessons * lessons
            + self.creatures * creatures
            + self.lands * lands
            + self.x * x
    }

    pub(super) fn present(&self) -> bool {
        *self != Self::default()
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Boost {
    pub(super) power: i32,
    pub(super) toughness: i32,
    pub(super) keywords: Keywords,
}

impl Boost {
    fn add(&mut self, power: i32, toughness: i32) {
        self.power += power;
        self.toughness += toughness;
    }

    pub(super) fn present(self) -> bool {
        self != Self::default()
    }
}

#[derive(Default)]
pub(super) struct Effects {
    pub(super) polarity: Polarity,
    targeting: Vec<TargetRequirement>,
    pub(super) clauses: Vec<Effects>,
    pub(super) damage: Damage,
    pub(super) burn: Damage,
    pub(super) pump: Boost,
    pub(super) lasting: bool,
    pub(super) self_pump: bool,
    pub(super) untap: bool,
    pub(super) removal: Option<Removal>,
    pub(super) removes_attached: bool,
    pub(super) sweep: Option<Sweep>,
    pub(super) fight: bool,
    pub(super) bite: bool,
    pub(super) bite_sources: usize,
    pub(super) counter: bool,
    /// "Unless its controller pays [cost]": the printed price, with any {X}
    /// read at the announced value by [`Effects::counter_tax`].
    counter_tax: Option<&'static PaymentCost>,
    /// The tax's {X} when the instruction reads it at resolution.
    pub(super) counter_tax_x: Option<&'static EffectValue>,
    pub(super) attach: bool,
    pub(super) fetch: bool,
    pub(super) animates_source: bool,
    pub(super) filters_draws: bool,
    casts_top_free: bool,
    pub(super) cards: f32,
    pub(super) tokens: f32,
    pub(super) tokens_per_x: f32,
    pub(super) recurs_to_battlefield: bool,
    pub(super) life: f32,
    pub(super) mana: u8,
    pub(super) modes: Vec<Effects>,
}

impl Effects {
    /// The mana a soft counter asks for when X was announced as `x` (CR
    /// 107.3a), or `None` for a hard counter or a nonmana price. Syncopate
    /// with X = 0 asks for nothing, which its target's controller always pays.
    pub(super) fn counter_tax(&self, x: i32) -> Option<i32> {
        let x = u8::try_from(x.max(0)).unwrap_or(u8::MAX);
        let cost = self.counter_tax?.with_x(x).mana()?;
        Some(i32::from(cost.mana_value))
    }

    fn compile(effects: &'static [Effect], kicked: bool) -> Self {
        let mut result = Self::default();
        for effect in effects {
            if let Effect::TargetClause {
                requirement,
                effects,
            } = effect
            {
                let mut clause = Self {
                    targeting: vec![requirement.clone()],
                    ..Self::default()
                };
                clause.visit(effects, kicked, 1.0, 1);
                result.clauses.push(clause);
            } else {
                result.visit(std::slice::from_ref(effect), kicked, 1.0, 1);
            }
        }
        if result.clauses.is_empty() {
            result.targeting = effect_target_requirements(effects).into_owned();
        }
        result
    }

    /// Only effects that can be priced before damage without assuming payment,
    /// a mode, hidden cards, or a specific resolution decision.
    fn combat(effects: &[Effect]) -> Self {
        let mut result = Self::default();
        for effect in effects {
            match effect {
                Effect::Train => result.pump.add(1, 1),
                Effect::PutCounters {
                    on: ObjectSelector::This,
                    kind: CounterKind::PlusOnePlusOne,
                    amount: EffectValue::Fixed(n),
                } => result.pump.add(*n, *n),
                Effect::ApplyContinuous {
                    affected: ObjectSelector::This,
                    modification,
                    ..
                } => match modification {
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(p),
                        toughness: EffectValue::Fixed(t),
                    } => result.pump.add(*p, *t),
                    Modification::AddKeywords(keywords) => {
                        result.pump.keywords = result.pump.keywords.union(*keywords);
                    }
                    _ => {}
                },
                Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(n),
                    ..
                }
                | Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(n),
                } => result.burn.fixed += n,
                Effect::DrainLife {
                    amount: EffectValue::Fixed(n),
                } => {
                    result.burn.fixed += n;
                    result.life += *n as f32;
                }
                Effect::GainLife {
                    amount: EffectValue::Fixed(n),
                } => result.life += *n as f32,
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(n),
                } => result.life -= *n as f32,
                Effect::CreateToken {
                    count: EffectValue::Fixed(n),
                    ..
                } => result.tokens += *n as f32,
                Effect::Tap {
                    what: ObjectSelector::Target(spec),
                } if *spec == TargetSpec::creature_opponent_controls()
                    || *spec == TargetSpec::creature() =>
                {
                    result.removal = Some(Removal::Tap);
                }
                _ => {}
            }
        }
        result
    }

    fn add_modes(&mut self, rule: &'static Modes, kicked: bool) {
        let Modes { modes, .. } = rule;
        for mode in modes {
            let mode = Self::compile(mode, kicked);
            for part in mode.parts() {
                self.mana |= part.mana;
            }
            self.modes.push(mode);
        }
    }

    pub(super) fn parts(&self) -> impl Iterator<Item = &Self> {
        // Effects outside explicit clauses are shared by the whole program.
        std::iter::once(self).chain(&self.clauses)
    }

    pub(super) fn has_harm(&self) -> bool {
        self.parts()
            .any(|effects| effects.polarity == Polarity::Harmful)
    }

    pub(super) fn is_combat_trick(&self) -> bool {
        self.modes.iter().all(Self::is_combat_trick)
            && (self.modes.first().is_some()
                || self
                    .parts()
                    .any(|e| e.polarity != Polarity::Harmful && e.pump.present()))
            && !self.has_harm()
    }

    pub(super) fn is_removal(&self) -> bool {
        self.modes.iter().all(Self::is_removal)
            && (self.modes.first().is_some()
                || self.parts().any(|e| {
                    e.sweep.is_none()
                        && (e.burn.present()
                            || e.polarity == Polarity::Harmful
                                && (e.damage.present()
                                    || e.removal.is_some()
                                    || e.pump.power < 0
                                    || e.pump.toughness < 0
                                    || e.fight
                                    || e.bite
                                    || e.bite_sources > 0))
                }))
    }

    fn set_targeting(&mut self, requirements: &[TargetRequirement]) {
        if self.clauses.is_empty() {
            self.targeting = requirements.to_vec();
        } else {
            for (clause, requirement) in self.clauses.iter_mut().zip(requirements) {
                clause.targeting[0] = requirement.clone();
            }
        }
    }

    pub(super) fn target(&self, clause: usize) -> Option<&TargetSpec> {
        self.targeting.get(clause).map(|target| &target.spec)
    }

    fn mark(&mut self, target: &'static ObjectSelector, polarity: Polarity) {
        if target.target_spec().is_some() || matches!(target, ObjectSelector::ClauseTarget(_)) {
            self.polarity.include(polarity);
        }
        if let ObjectSelector::Each {
            clause,
            controller,
            max_mana_value,
            ..
        } = target
        {
            if clause.accepts_zone(ZoneType::Battlefield) {
                self.sweep = Some(Sweep {
                    clause,
                    controller: *controller,
                    max_mana_value: max_mana_value.as_deref(),
                });
            }
        }
    }

    fn remove(&mut self, target: &'static ObjectSelector, removal: Removal) {
        self.mark(target, Polarity::Harmful);
        self.removes_attached |= *target == ObjectSelector::Attached;
        self.removal = Some(removal);
    }

    fn boost(&mut self, target: &'static ObjectSelector, power: i32, toughness: i32) {
        self.mark(
            target,
            if power < 0 || toughness < 0 {
                Polarity::Harmful
            } else {
                Polarity::Beneficial
            },
        );
        self.self_pump |= matches!(target, ObjectSelector::This);
        self.pump.add(power, toughness);
    }

    fn visit(&mut self, effects: &'static [Effect], kicked: bool, weight: f32, repeat: i32) {
        for effect in effects {
            match effect {
                Effect::If {
                    condition: Condition::Kicked,
                    then,
                    otherwise,
                } => {
                    self.visit(
                        if kicked { then } else { otherwise },
                        kicked,
                        weight,
                        repeat,
                    );
                }
                Effect::If {
                    then, otherwise, ..
                }
                | Effect::OptionalPayment {
                    if_paid: then,
                    if_declined: otherwise,
                    ..
                } => {
                    self.visit(then, kicked, 0.5 * weight, repeat);
                    self.visit(otherwise, kicked, 0.5 * weight, repeat);
                }
                Effect::ForPlayer { effects, .. }
                | Effect::ForEachTarget { effects }
                | Effect::RepeatWhile { effects, .. }
                | Effect::Simultaneously { effects }
                | Effect::MayOnceEachTurn { effects } => {
                    self.visit(effects, kicked, weight, repeat);
                }
                Effect::Repeat { count, effect } => {
                    self.visit(
                        std::slice::from_ref(effect.as_ref()),
                        kicked,
                        weight,
                        repeat * estimate(count) as i32,
                    );
                }
                Effect::Modal(rule) => {
                    self.add_modes(rule, kicked);
                }
                Effect::SelectCards {
                    from,
                    predicate,
                    max,
                    effects,
                    if_declined,
                    ..
                } => {
                    // "Look at the top N cards. Put up to `max` of them into
                    // your hand (or onto the battlefield) and the rest on the
                    // bottom" selects cards; moving the rest removes nothing.
                    if let (ObjectSelector::LibraryTop(_), Some(to)) =
                        (from, selected_destination(effects))
                    {
                        let count = match max {
                            EffectValue::Fixed(n) => *n as f32,
                            _ => 1.0,
                        };
                        if to == ZoneType::Battlefield {
                            self.tokens += weight * count;
                        } else {
                            self.cards += weight * count * 0.85;
                        }
                        continue;
                    }
                    self.fetch |= *from == ObjectSelector::Zone(ZoneType::Library)
                        && predicate.card_type == Some(CardType::Land);
                    self.visit(effects, kicked, weight, repeat);
                    self.visit(if_declined, kicked, 0.25 * weight, repeat);
                }
                Effect::DealDamage { amount, what, by } => {
                    self.mark(what, Polarity::Harmful);
                    let power_bite = by.is_some() && matches!(amount, EffectValue::Property { .. });
                    if power_bite
                        && matches!(by, Some(ObjectSelector::ClauseTarget(0)))
                        && matches!(what, ObjectSelector::ClauseTarget(1))
                    {
                        self.bite_sources = 1;
                    } else if power_bite {
                        self.bite = true;
                    } else {
                        self.damage.add(amount, repeat);
                    }
                }
                Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount,
                    ..
                }
                | Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount,
                }
                | Effect::DrainLife { amount } => {
                    self.burn.add(amount, repeat);
                }
                Effect::LoseLife {
                    player: PlayerSelector::Target(_) | PlayerSelector::TargetClause(_),
                    amount,
                }
                | Effect::DealDamageToPlayer {
                    player: PlayerSelector::Target(_) | PlayerSelector::TargetClause(_),
                    amount,
                    ..
                } => {
                    self.polarity.include(Polarity::Harmful);
                    self.damage.add(amount, repeat);
                }
                Effect::Fight { second, .. } => {
                    self.mark(second, Polarity::Harmful);
                    self.fight = true;
                }
                Effect::Counter { what, .. } => {
                    self.mark(what, Polarity::Harmful);
                    self.counter = true;
                }
                Effect::CounterUnlessPays { cost, x, .. } => {
                    self.polarity.include(Polarity::Harmful);
                    self.counter = true;
                    self.counter_tax = Some(cost);
                    self.counter_tax_x = x.as_deref();
                }
                Effect::Destroy { what } => self.remove(what, Removal::Destroy),
                Effect::Airbend { what } => self.remove(what, Removal::Airbend),
                Effect::OwnerPutsIntoLibrary { .. } | Effect::ExileLinked { .. } => {
                    self.polarity.include(Polarity::Harmful);
                    self.removal = Some(Removal::Exile);
                }
                Effect::Tap { what } => self.remove(what, Removal::Tap),
                Effect::Move {
                    what,
                    to: ZoneType::Exile | ZoneType::Library,
                    ..
                } => {
                    self.remove(what, Removal::Exile);
                }
                Effect::Move {
                    what,
                    to: ZoneType::Graveyard,
                    ..
                } => self.remove(what, Removal::Destroy),
                Effect::Move { what, to, .. }
                    if matches!(to, ZoneType::Hand | ZoneType::Battlefield)
                        && what
                            .target_spec()
                            .is_some_and(|spec| spec.accepts_zone(ZoneType::Graveyard)) =>
                {
                    self.mark(what, Polarity::Beneficial);
                    self.recurs_to_battlefield |= *to == ZoneType::Battlefield;
                }
                Effect::Move {
                    what,
                    to: ZoneType::Hand,
                    ..
                } if what.target_spec().is_some()
                    || matches!(what, ObjectSelector::ClauseTarget(_)) =>
                {
                    self.remove(what, Removal::Bounce);
                }
                Effect::GainControl { what, duration, .. } => {
                    self.remove(what, Removal::Control);
                    self.lasting |= *duration != EffectDuration::EndOfTurn;
                }
                Effect::Prepare { what } => self.mark(what, Polarity::Beneficial),
                Effect::Unprepare { what } => self.mark(what, Polarity::Harmful),
                Effect::Unattach { what } => self.mark(what, Polarity::Harmful),
                Effect::Harness { what } => self.mark(what, Polarity::Beneficial),
                Effect::Connive { what } => self.mark(what, Polarity::Beneficial),
                Effect::Untap { what } => {
                    self.mark(what, Polarity::Beneficial);
                    self.untap = true;
                }
                Effect::PutCounters {
                    on,
                    kind: CounterKind::PlusOnePlusOne,
                    amount,
                }
                | Effect::MoveCounters {
                    to: on,
                    kind: CounterKind::PlusOnePlusOne,
                    count: amount,
                    ..
                } => {
                    let count = estimate(amount) as i32 * repeat;
                    self.boost(on, count, count);
                    self.lasting = true;
                }
                Effect::PutCounters {
                    on,
                    kind: CounterKind::Stun,
                    ..
                } => {
                    self.remove(on, Removal::Freeze);
                }
                Effect::Earthbend { count, what } => {
                    let count = estimate(count) as i32 * repeat;
                    self.boost(what, count, count);
                    self.pump.keywords.insert(Keyword::Haste);
                    self.lasting = true;
                }
                Effect::ApplyContinuous {
                    affected,
                    modification,
                    duration,
                } => {
                    match modification {
                        Modification::ModifyPt {
                            power: EffectValue::Fixed(p),
                            toughness: EffectValue::Fixed(t),
                        } => {
                            self.boost(affected, p * repeat, t * repeat);
                        }
                        Modification::AddKeywords(keywords) => {
                            self.mark(affected, Polarity::Beneficial);
                            self.self_pump |= matches!(affected, ObjectSelector::This);
                            self.pump.keywords = self.pump.keywords.union(*keywords);
                        }
                        Modification::LoseAllAbilities
                        | Modification::LoseNonManaAbilities
                        | Modification::SetBasePt { .. }
                        | Modification::Restriction(
                            Restriction::CantActivateAbilities
                            | Restriction::CantActivateNonmanaAbilities,
                        ) => self.remove(affected, Removal::Disable),
                        Modification::Restriction(Restriction::CantBlock) => {
                            self.remove(affected, Removal::CantBlock)
                        }
                        Modification::Restriction(
                            Restriction::DoesntUntap | Restriction::CantBecomeUntapped,
                        ) => self.remove(affected, Removal::Freeze),
                        Modification::Restriction(Restriction::CantBeBlocked) => {
                            self.mark(affected, Polarity::Beneficial)
                        }
                        Modification::BecomeCreature => {
                            self.animates_source |= matches!(affected, ObjectSelector::This);
                        }
                        _ => (),
                    }
                    self.lasting |= *duration != EffectDuration::EndOfTurn;
                }
                Effect::Attach { what, .. } => {
                    self.mark(what, Polarity::Beneficial);
                    self.attach = true;
                }
                Effect::DrawCards { who, count } => {
                    let targeted = matches!(
                        who,
                        PlayerSelector::Target(_) | PlayerSelector::TargetClause(_)
                    );
                    if targeted {
                        self.polarity.include(Polarity::Beneficial);
                    }
                    if targeted || *who == PlayerSelector::You {
                        self.cards += weight * repeat as f32 * estimate(count);
                    }
                }
                Effect::PutTopCardsInHand { count } => self.cards += weight * *count as f32,
                Effect::MayCast(window) => match window.from {
                    CastFrom::UntilNonland => self.cards += 1.35 * weight,
                    CastFrom::LibraryTop if window.free => self.casts_top_free = true,
                    _ => {}
                },
                Effect::CreateToken {
                    count: EffectValue::X,
                    ..
                } => {
                    self.tokens_per_x += weight * repeat as f32;
                }
                Effect::CreateToken { count, .. } => {
                    self.tokens += weight * repeat as f32 * estimate(count)
                }
                Effect::ManifestDread => self.tokens += weight,
                // An Army grows by N counters: about one 2/2 per two.
                Effect::Amass { count, .. } => {
                    self.tokens += weight * repeat as f32 * estimate(count) / 2.0
                }
                Effect::Scry { count } | Effect::Surveil { count } => {
                    self.filters_draws = true;
                    self.cards += 0.22 * weight * *count as f32
                }
                Effect::GainLife { amount } => {
                    self.life += weight * repeat as f32 * estimate(amount)
                }
                Effect::AddMana { mana, .. } => self.mana |= mana_bits(mana),
                Effect::AddOneColorManaValue { .. } | Effect::AddManaPerColor { .. } => {
                    self.mana |= 0b01_1111
                }
                Effect::AddManaCombination { colors, .. } => {
                    for color in colors {
                        self.mana |= color.bit();
                    }
                }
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

fn mana_bits(mana: &Mana) -> u8 {
    Color::MANA_TYPES.iter().fold(0, |bits, color| {
        if mana.mana[*color as usize] != 0 {
            bits | color.bit()
        } else {
            bits
        }
    })
}

pub(super) struct Activation {
    pub(super) printed: &'static ActivatedAbilityDefinition,
    pub(super) effects: Effects,
}

pub(super) struct Profile {
    pub(super) printed: &'static PrintedCharacteristics,
    pub(super) color_bits: u8,
    pub(super) spell: Effects,
    pub(super) kicked: Option<Effects>,
    pub(super) mana_colors: u8,
    abilities: Vec<Activation>,
    triggers: Vec<Effects>,
    combat_triggers: Vec<(usize, Effects)>,
    pub(super) attachment: Boost,
    pub(super) board_bonus: f32,
    pub(super) entry_bonus: f32,
    pub(super) entry_interacts: bool,
    pub(super) rewards_filtering: bool,
    pub(super) attached_restrictions: Vec<Restriction>,
}

impl Profile {
    fn from_printed(p: &'static PrintedCharacteristics) -> Self {
        let mut profile = Self {
            printed: p,
            color_bits: p.color_bits(),
            mana_colors: p
                .mana_abilities
                .iter()
                .fold(0, |bits, ability| bits | mana_bits(&ability.mana)),
            spell: Effects::compile(&p.spell_effects, false),
            kicked: p
                .optional_cost()
                .map(|_| Effects::compile(&p.spell_effects, true)),
            abilities: Vec::with_capacity(p.activated_abilities.len()),
            triggers: Vec::with_capacity(p.abilities.len()),
            combat_triggers: Vec::new(),
            board_bonus: 0.0,
            entry_bonus: 0.0,
            entry_interacts: false,
            attachment: Boost::default(),
            rewards_filtering: false,
            attached_restrictions: Vec::new(),
        };
        for (index, ability) in p.abilities.iter().enumerate() {
            let Ability::Triggered {
                condition,
                program,
                intervening_if,
            } = ability;
            let trigger = match program {
                TriggerProgram::Effects(effects) => Effects::compile(effects, false),
                TriggerProgram::Modes(modes) => {
                    let mut trigger = Effects::default();
                    trigger.add_modes(modes, false);
                    trigger
                }
            };
            profile.rewards_filtering |= trigger.parts().any(|e| e.casts_top_free)
                && matches!(
                    condition,
                    TriggerCondition::Performs { who: Actor::You, any_of } if
                        any_of.iter().any(|action| matches!(action, KeywordAction::Scry | KeywordAction::Surveil))
                );
            if matches!(
                condition,
                TriggerCondition::Attacks {
                    subject: TriggerSubject::This,
                    ..
                } | TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    ..
                } | TriggerCondition::BecomesBlocked {
                    subject: TriggerSubject::This,
                    ..
                }
            ) {
                let projected = match program {
                    TriggerProgram::Effects(effects) if intervening_if.is_none() => {
                        Effects::combat(effects)
                    }
                    _ => Effects::default(),
                };
                profile.combat_triggers.push((index, projected));
            }
            let impact = 0.25
                + trigger
                    .parts()
                    .map(|e| 0.75 * e.cards + 0.85 * e.tokens)
                    .sum::<f32>()
                + if trigger.has_harm() { 0.7 } else { 0.0 };
            if matches!(
                condition,
                TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    ..
                }
            ) {
                profile.entry_bonus += impact;
                profile.entry_interacts |= trigger.has_harm()
                    || trigger
                        .parts()
                        .any(|e| e.removal.is_some() || e.pump.present() && !e.self_pump);
            } else {
                profile.board_bonus += impact;
            }
            profile.triggers.push(trigger);
        }
        for ability in &p.activated_abilities {
            let effects = Effects::compile(&ability.effects, false);
            if ability.zone == ActivationZone::Battlefield {
                if !effects.parts().any(|e| e.fetch || e.mana != 0) {
                    profile.board_bonus += 0.25;
                }
                if ability.taps_source() && ability.mana_cost.mana_value == 0 {
                    for part in effects.parts() {
                        profile.mana_colors |= part.mana;
                    }
                }
            }
            profile.abilities.push(Activation {
                printed: ability,
                effects,
            });
        }
        let aura = p.subtypes.iter().any(|subtype| subtype == "Aura");
        let mut attached_removal = None;
        for ability in &p.statics {
            let StaticAbility::Continuous(effect) = ability else {
                if let StaticAbility::Restriction(rule) = ability {
                    if rule.scope == StaticScope::Attached {
                        if rule.unless.is_none() {
                            profile.attached_restrictions.push(rule.kind);
                        }
                        attached_removal = match rule.kind {
                            Restriction::CantAttackOrBlock
                            | Restriction::CantActivateNonmanaAbilities => Some(Removal::Disable),
                            Restriction::DoesntUntap | Restriction::CantBecomeUntapped => {
                                Some(Removal::Freeze)
                            }
                            _ => attached_removal,
                        };
                    }
                }
                if let StaticAbility::KeywordGrant(grant) = ability {
                    if grant.scope == StaticScope::Attached {
                        profile.attachment.keywords =
                            profile.attachment.keywords.union(grant.keywords);
                    }
                }
                if matches!(ability, StaticAbility::AttachedHas(_)) {
                    profile.board_bonus += 0.35;
                }
                continue;
            };
            if effect.scope == StaticScope::Attached {
                for modification in &effect.modifications {
                    match modification {
                        Modification::ModifyPt {
                            power: EffectValue::Fixed(p),
                            toughness: EffectValue::Fixed(t),
                        } => {
                            profile.attachment.add(*p, *t);
                        }
                        Modification::AddKeywords(keywords) => {
                            profile.attachment.keywords =
                                profile.attachment.keywords.union(*keywords);
                        }
                        Modification::SetBasePt { .. } | Modification::LoseAllAbilities => {
                            attached_removal = Some(Removal::Disable);
                        }
                        _ => (),
                    }
                }
            } else if effect.modifications.iter().any(|modification| {
                !matches!(modification, Modification::StateBasedActionDoesntApply(_))
            }) {
                profile.board_bonus += if matches!(
                    &effect.scope,
                    StaticScope::Matching { whose, .. } if whose.controlled_by == Actor::You
                ) {
                    0.75
                } else {
                    0.4
                };
            }
        }
        for spell in std::iter::once(&mut profile.spell).chain(profile.kicked.iter_mut()) {
            if !p.targeting.is_empty() {
                spell.set_targeting(&p.targeting);
                for mode in &mut spell.modes {
                    mode.set_targeting(&p.targeting);
                }
            }
            if spell.bite_sources > 0 {
                spell.bite_sources = p.targeting.first().map_or(1, |req| req.max);
            }
            if aura
                && (profile.attachment.power < 0
                    || profile.attachment.toughness < 0
                    || attached_removal.is_some())
            {
                spell.polarity = Polarity::Harmful;
                spell.removal = attached_removal;
                spell.pump = profile.attachment;
                spell.lasting = true;
            } else if aura && profile.attachment.present() {
                spell.polarity.include(Polarity::Beneficial);
            }
        }
        profile
    }

    pub(super) fn spell(&self, kicked: bool) -> &Effects {
        if kicked {
            self.kicked.as_ref().unwrap_or(&self.spell)
        } else {
            &self.spell
        }
    }

    pub(super) fn ability(&self, index: Option<usize>) -> Option<&Activation> {
        self.abilities.get(index?)
    }

    pub(super) fn trigger(&self, index: Option<usize>) -> Option<&Effects> {
        self.triggers.get(index?)
    }

    pub(super) fn combat_triggers(
        &self,
    ) -> impl Iterator<Item = (&'static TriggerCondition, &Effects)> {
        self.combat_triggers.iter().map(|(index, effects)| {
            let Ability::Triggered { condition, .. } = &self.printed.abilities[*index];
            (condition, effects)
        })
    }

    pub(super) fn attacks_trigger(&self) -> bool {
        self.combat_triggers()
            .any(|(condition, _)| matches!(condition, TriggerCondition::Attacks { .. }))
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
                    let code = spell_profile_code(inset.casting_profile()?);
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

/// Where a selection from the library's top puts the chosen cards, when it
/// takes them into the hand or onto the battlefield.
fn selected_destination(effects: &[Effect]) -> Option<ZoneType> {
    effects.iter().find_map(|effect| match effect {
        Effect::Move {
            what: ObjectSelector::Selected,
            to: to @ (ZoneType::Hand | ZoneType::Battlefield),
            ..
        } => Some(*to),
        _ => None,
    })
}
