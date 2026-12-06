use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use super::{
    atomic_write_json,
    bounded::{case_clock, run_case, Actions, Case, PermanentCounters},
    FailureReceipt, Start,
};
use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind},
    cards::content_pack::{default_content_pack, DefinitionKind},
    flow::{
        ability_coverage::{
            has_spell_program, keyword_trigger_slots, AbilityCounts, AbilityKind, CoverageKey,
        },
        decision::Decision,
        game::{ActivationSource, Game, PendingChoice},
        payment::{CostComponent, Operation},
        state_edit::{CardDestination, GameStateEdit},
        statics::Asker,
        turn::StepKind,
    },
    state::{
        ability::{
            Ability, Actor, Aggregate, AttackSize, CompareOp, Condition, DamageKind,
            DamageRecipientFilter, DayNight, Effect, EffectValue, HistoryTurn, KeywordAction,
            ObjectProperty, ObjectSelector, PaymentCost, PlayerQuantity, PlayerSelector,
            SpellTargetFilter, TriggerCondition, TriggerProgram, TriggerSubject, TurnCount,
            TurnStep,
        },
        card::{
            AbilityRating, ActivationZone, CardDefId, CardType, EntryChoiceKind, InsetSpell,
            Keyword, LoyaltyCost, PrintedCharacteristics, ReplacementEffect, SpellProfile,
            StaticAbility, StaticScope,
        },
        effect::Modification,
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId, Target},
        mana::Color,
        payment::Toward,
        permanent::CounterKind,
        permission::PlayScope,
        player::PlayerConfig,
        predicate::{CardPredicate, SourceRelation},
        zone::ZoneType,
    },
};

#[derive(Clone, Copy)]
pub enum CoverageScope<'a> {
    Sets(&'a str),
    Cards(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Face {
    Front,
    Back,
    Meld,
}

struct Definition {
    id: CardDefId,
    key: &'static str,
    face: Face,
    name: &'static str,
    front: CardDefId,
}

fn inventory(scope: CoverageScope<'_>) -> Result<Vec<Definition>, String> {
    let pack = default_content_pack();
    let mut definitions = Vec::new();
    let (all, input, label, example) = match scope {
        CoverageScope::Sets(input) => (
            input == "all",
            input,
            "set",
            "lowercase set codes such as jou",
        ),
        CoverageScope::Cards(input) => (
            false,
            input,
            "card",
            "catalog keys such as lea.lightning_bolt",
        ),
    };
    let unknown = |name: &str| format!("unknown {label} {name:?} (expected {example})");
    let requested: BTreeSet<_> = input.split(',').map(str::trim).collect();
    let selected = match scope {
        CoverageScope::Cards(_) => requested.clone(),
        // A set is every card printed in it, reprints included.
        CoverageScope::Sets(_) if !all => {
            let mut printed = BTreeSet::new();
            for set in &requested {
                printed.extend(pack.cards_printed_in(set).ok_or_else(|| unknown(set))?);
            }
            printed
        }
        CoverageScope::Sets(_) => BTreeSet::new(),
    };
    for (id, row) in pack.rows() {
        let face = match row.kind {
            DefinitionKind::Card => Face::Front,
            DefinitionKind::BackFace => Face::Back,
            DefinitionKind::MeldResult => Face::Meld,
            _ => continue,
        };
        if row.fixture {
            continue;
        }
        let front = pack.card_of_face(id);
        let printing = pack.definition(front).unwrap();
        let key = printing.key;
        if all || (!key.is_empty() && selected.contains(key)) {
            definitions.push(Definition {
                id,
                key: if key.is_empty() {
                    printing.registry_name()
                } else {
                    key
                },
                face,
                front,
                name: row.definition.registry_name(),
            });
        }
    }
    if let CoverageScope::Cards(_) = scope {
        let found: BTreeSet<_> = definitions.iter().map(|row| row.key).collect();
        if let Some(missing) = requested.difference(&found).next() {
            return Err(unknown(missing));
        }
    }
    Ok(definitions)
}

const BASIC_LANDS: [&str; 5] = ["Plains", "Island", "Swamp", "Mountain", "Forest"];
const LIFEGAIN_SPELL: &str = "Aang's Journey";
const DISCARD_SPELL: &str = "Abandon Attachments";
const FRIENDLY_TARGET_SPELL: &str = "Giant Growth";
const BURN_SPELL: &str = "Lightning Bolt";
const SUPPORT_SPELLS: [&str; 3] = ["Three Tree Mascot", LIFEGAIN_SPELL, DISCARD_SPELL];
const OPPONENT_INTERACTION: [&str; 3] = [FRIENDLY_TARGET_SPELL, "Unsummon", BURN_SPELL];
const GATE_LAND: &str = "Azorius Guildgate";
const STAGED_LOYALTY: i32 = 12;
const SACRIFICE_OUTLET: &str = "Vampiric Rites";
const FOOD_TOKEN: &str = "token.food";
const BLOOD_TOKEN: &str = "token.blood";
const SUPPORT_TOKENS: [&str; 4] = [FOOD_TOKEN, "token.clue", BLOOD_TOKEN, "token.treasure"];
const SACRIFICE_CREATURE: &str = "token.bear_2_2_g";

fn seat(
    edits: &mut Vec<GameStateEdit>,
    player: usize,
    label: &str,
    hand: &[&str],
    battlefield: &[&str],
    graveyard: &[&str],
) -> PlayerConfig {
    let mut cards = BASIC_LANDS
        .map(|land| (land.to_owned(), 12))
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let mut nonbasics = 0;
    for &name in hand.iter().chain(battlefield).chain(graveyard) {
        if !BASIC_LANDS.contains(&name) {
            *cards
                .get_mut(BASIC_LANDS[nonbasics % BASIC_LANDS.len()])
                .unwrap() -= 1;
            *cards.entry(name.into()).or_default() += 1;
            nonbasics += 1;
        }
    }
    edits.extend(hand.iter().map(|&name| GameStateEdit::MoveCard {
        player,
        name: name.into(),
        zone: None,
        to: CardDestination::Hand,
    }));
    edits.extend(
        battlefield
            .iter()
            .map(|&name| GameStateEdit::MoveToBattlefield {
                player,
                name: name.into(),
                zone: None,
                controller: None,
                ready: true,
                tapped: false,
                attached_to: None,
            }),
    );
    edits.extend(graveyard.iter().map(|&name| GameStateEdit::MoveCard {
        player,
        name: name.into(),
        zone: None,
        to: CardDestination::Graveyard,
    }));
    PlayerConfig::new(label, cards).submit_to_world()
}

fn start_for(id: CardDefId, followup: Option<(ZoneType, &Exercise<'_>)>) -> Start {
    let pack = default_content_pack();
    let printed = pack.definition(id).unwrap();
    let target = printed.registry_name();
    // A fixture copy would share the tested printing's counters. Keep the
    // tested spell distinct, especially when it is also an opponent spell.
    let is_support = |name| name != target || BASIC_LANDS.contains(&name);
    let support = |cards: &[&'static str]| {
        cards
            .iter()
            .copied()
            .filter(|&name| is_support(name))
            .collect::<Vec<_>>()
    };
    let mut edits = Vec::new();
    let mut battlefield = BASIC_LANDS.repeat(4);
    battlefield.extend(support(&["Three Tree Mascot", "Chameleon Colossus"]));
    let origin = followup.map_or(ZoneType::Hand, |(zone, _)| zone);
    let mut hand = Vec::new();
    let mut graveyard = Vec::new();
    match origin {
        ZoneType::Hand => hand.push(target),
        ZoneType::Battlefield => battlefield.push(target),
        ZoneType::Graveyard => graveyard.push(target),
        _ => unreachable!("coverage start origin"),
    }
    hand.extend(support(&SUPPORT_SPELLS));
    let mut opponent_hand = support(
        &[
            OPPONENT_INTERACTION.as_slice(),
            &["Savannah Lions", "Typhoid Rats"],
        ]
        .concat(),
    );
    let mut post_counters = Vec::new();
    let mut props = Vec::new();
    let mut planeswalkers: [Option<(Prop, i32)>; 2] = [None, None];
    if let Some((_, wanted)) = followup {
        for need in wanted.values().flat_map(|needs| *needs) {
            if matches!(need, Need::MeldPartner(_)) {
                continue; // Fold with meld issuer needs below, in their original order.
            }
            for prop in need.props() {
                if let Need::Planeswalker { use_walker, .. } = *need {
                    let seat = usize::from(prop.who.is_opponent());
                    let count = match use_walker {
                        WalkerUse::Activate(removed) | WalkerUse::Grant(removed) => {
                            STAGED_LOYALTY.max(removed)
                        }
                        WalkerUse::Target => STAGED_LOYALTY,
                        WalkerUse::Die => 3,
                    };
                    let walker = &mut planeswalkers[seat];
                    *walker = Some((prop, walker.as_ref().map_or(count, |(_, n)| count.max(*n))));
                } else {
                    props.push(prop);
                }
            }
        }
    }
    graveyard.extend(support(&[
        "Savannah Lions",
        "Hill Giant",
        "Three Tree Mascot",
        "Divination",
        "Unsummon",
    ]));
    for (player, walker) in planeswalkers.into_iter().enumerate() {
        if let Some((prop, count)) = walker {
            if target != prop.name {
                post_counters.push(PermanentCounters {
                    player,
                    name: prop.name.into(),
                    counter: CounterKind::Loyalty,
                    count,
                });
            }
            props.push(prop);
        }
    }
    let mut tapped_blockers = false;
    let mut sacrifice_outlet = false;
    if let Some((origin @ (ZoneType::Battlefield | ZoneType::Graveyard), wanted)) = followup {
        let starts_on_board = origin == ZoneType::Battlefield;
        let mut fodder = false;
        let mut creature_deaths = 0;
        let mut tokens = BTreeMap::new();
        let mut life = 20;
        let mut counters = BTreeMap::new();
        let mut first_lore = None;
        let mut loyalty_to_spend = 0;
        let mut fold = |need: &Need| match *need {
            Need::CounterAtLeast(kind, count) if starts_on_board => {
                counters
                    .entry(kind)
                    .and_modify(|n: &mut i32| *n = (*n).max(count))
                    .or_insert(count);
            }
            Need::InitialCounter(kind, count) if starts_on_board => {
                counters.entry(kind).or_insert(count);
            }
            Need::SpendLoyalty(count) if starts_on_board => loyalty_to_spend += count,
            Need::BeforeChapter(chapter) if starts_on_board => {
                let count = i32::from(chapter) - 1;
                first_lore = Some(first_lore.map_or(count, |n: i32| n.min(count)));
            }
            Need::StartingLife(count) => life = life.max(count),
            Need::MeldPartner(_) if starts_on_board => props.extend(need.props()),
            Need::Fodder if starts_on_board => fodder = true,
            Need::CreatureDeaths(count) => creature_deaths = creature_deaths.max(count),
            Need::GainLife { .. } => {
                tokens.entry(FOOD_TOKEN).or_insert(1);
            }
            Need::SacrificeTokens { token, count } => {
                tokens
                    .entry(token)
                    .and_modify(|n: &mut usize| *n = (*n).max(count))
                    .or_insert(count);
            }
            Need::TappedBlockers if starts_on_board => tapped_blockers = true,
            _ => {}
        };
        wanted.values().flat_map(|needs| *needs).for_each(&mut fold);
        for (index, ability) in printed.abilities.iter().enumerate() {
            if starts_on_board
                && meld_result(ability.trigger_rule().program.all_effects())
                    .is_some_and(|result| wanted.keys().any(|key| key.0 == result))
            {
                let issuer = CoverageKey(id, AbilityKind::Triggered, index);
                if let Some(issuer_needs) = wanted.get(&issuer) {
                    issuer_needs.iter().for_each(&mut fold);
                } else {
                    needs(id, issuer).iter().for_each(&mut fold);
                }
            }
        }
        if let Some(lore) = first_lore {
            counters.insert(CounterKind::Lore, lore);
        }
        if loyalty_to_spend > 0 {
            // The shared game should afford every wanted activation, in any
            // order, without losing the walker at zero loyalty.
            let loyalty = STAGED_LOYALTY.max(loyalty_to_spend + 1);
            counters
                .entry(CounterKind::Loyalty)
                .and_modify(|count| *count = (*count).max(loyalty))
                .or_insert(loyalty);
        }
        post_counters.extend(
            counters
                .into_iter()
                .map(|(counter, count)| PermanentCounters {
                    player: 0,
                    name: target.into(),
                    counter,
                    count,
                }),
        );
        if life > 20 {
            edits.push(GameStateEdit::SetLife { player: 0, life });
        }
        sacrifice_outlet = fodder || creature_deaths > 0;
        if fodder {
            for token in SUPPORT_TOKENS {
                tokens.entry(token).or_insert(1);
            }
        }
        edits.extend(
            SUPPORT_TOKENS
                .into_iter()
                .flat_map(|token| {
                    std::iter::repeat_n(token, tokens.get(token).copied().unwrap_or(0))
                })
                .chain((0..creature_deaths).map(|_| SACRIFICE_CREATURE))
                .map(|key| GameStateEdit::CreateToken {
                    key: key.into(),
                    controller: 0,
                    ready: true,
                    tapped: false,
                }),
        );
    }
    let opponent_lands = BASIC_LANDS.repeat(if matches!(followup, Some((ZoneType::Hand, _))) {
        2
    } else {
        1
    });
    let mut opponent_board = support(
        &[
            opponent_lands.as_slice(),
            &[
                GATE_LAND,
                "Gray Ogre",
                "Savannah Lions",
                "Wind Drake",
                "Wall of Stone",
                "Waterbending Scroll",
                "Honor of the Pure",
            ],
        ]
        .concat(),
    );
    for prop in props {
        if !is_support(prop.name) {
            continue;
        }
        let placements = [
            (&mut hand, &mut battlefield),
            (&mut opponent_hand, &mut opponent_board),
        ];
        for (seat, (hand, board)) in placements.into_iter().enumerate() {
            if prop.who.includes(PlayerId(0), PlayerId(seat)) {
                let cards = match prop.zone {
                    ZoneType::Hand => hand,
                    ZoneType::Battlefield => board,
                    _ => unreachable!("coverage prop zone"),
                };
                if !cards.contains(&prop.name) {
                    cards.push(prop.name);
                }
            }
        }
    }
    if sacrifice_outlet {
        battlefield.extend(support(&[SACRIFICE_OUTLET]));
    }
    let player = seat(
        &mut edits,
        0,
        "card under test",
        &hand,
        &battlefield,
        &graveyard,
    );
    let opponent = seat(
        &mut edits,
        1,
        "opponent",
        &opponent_hand,
        &opponent_board,
        &support(&["Savannah Lions", "Divination", "Unsummon"]),
    );
    if tapped_blockers {
        for edit in &mut edits {
            if let GameStateEdit::MoveToBattlefield {
                player: 1,
                name,
                tapped,
                ..
            } = edit
            {
                *tapped = pack
                    .definition_id(name)
                    .and_then(|id| pack.definition(id))
                    .is_some_and(|row| row.types.is_creature());
            }
        }
    }
    edits.extend(["token.bear_2_2_g", "token.zombie_2_2_b"].map(|key| {
        GameStateEdit::CreateToken {
            key: key.into(),
            controller: 1,
            ready: true,
            tapped: tapped_blockers,
        }
    }));
    Start {
        decks: vec![player, opponent],
        edits,
        post_counters,
        mana_floats: followup.is_some_and(|(_, wanted)| {
            wanted
                .values()
                .any(|needs| needs.contains(&Need::FloatMana))
        }),
    }
}

fn combat_trigger(condition: &TriggerCondition) -> bool {
    matches!(
        condition,
        TriggerCondition::Attacks { .. }
            | TriggerCondition::Trains { .. }
            | TriggerCondition::BecomesBlocked { .. }
            | TriggerCondition::BecomesTapped {
                subject: TriggerSubject::This,
            }
            | TriggerCondition::SourceDealsDamage
            | TriggerCondition::SourceDealsCombatDamage
            | TriggerCondition::DealsCombatDamage { .. }
            | TriggerCondition::DealsDamage { .. }
            | TriggerCondition::WhileSourceAttacking { .. }
    )
}

fn visit_trigger(
    condition: &TriggerCondition,
    from: Option<ZoneType>,
    visit: &mut impl FnMut(&TriggerCondition, Option<ZoneType>),
) {
    visit(condition, from);
    match condition {
        TriggerCondition::FromZone { zone, condition } => {
            visit_trigger(condition, Some(*zone), visit);
        }
        TriggerCondition::AnyOf(conditions) => {
            for condition in conditions {
                visit_trigger(condition, from, visit);
            }
        }
        _ => {
            if let Some(inner) = condition.inner() {
                visit_trigger(inner, from, visit);
            }
        }
    }
}

fn visit_condition(condition: &Condition, visit: &mut impl FnMut(&Condition)) {
    visit(condition);
    if let Condition::AllOf(conditions) | Condition::AnyOf(conditions) = condition {
        for condition in conditions {
            visit_condition(condition, visit);
        }
    }
}

fn printed_triggers(key: CoverageKey) -> Cow<'static, [Ability]> {
    let CoverageKey(face, kind, index) = key;
    let printed = default_content_pack().definition(face).unwrap();
    match kind {
        AbilityKind::Triggered => Cow::Borrowed(std::slice::from_ref(&printed.abilities[index])),
        AbilityKind::Static => {
            let mut abilities = printed.statics[index].keyword_triggers();
            if let StaticAbility::Continuous(continuous) = &printed.statics[index] {
                for modification in &continuous.modifications {
                    match modification {
                        Modification::GrantTriggered(ability) => {
                            abilities.push((**ability).clone())
                        }
                        Modification::GrantStatic(ability) => {
                            abilities.extend(ability.keyword_triggers());
                        }
                        _ => {}
                    }
                }
            }
            Cow::Owned(abilities)
        }
        _ => Cow::Borrowed(&[]),
    }
}

fn fodder_event(condition: &TriggerCondition) -> bool {
    matches!(
        condition,
        TriggerCondition::Dies { .. }
            | TriggerCondition::LeavesTheBattlefield { .. }
            | TriggerCondition::Sacrificed { .. }
            | TriggerCondition::Discards { .. }
            | TriggerCondition::LosesLife { who: Actor::You }
            | TriggerCondition::PutIntoGraveyard { .. }
    )
}

fn defending_event(condition: &TriggerCondition) -> bool {
    matches!(
        condition,
        TriggerCondition::Blocks { .. } | TriggerCondition::IsDealtDamage { .. }
    )
}

fn targeted_by(condition: &TriggerCondition, actor: Actor) -> bool {
    match condition {
        TriggerCondition::BecomesTargeted { by, .. } => *by == actor || by.is_any(),
        TriggerCondition::SpellTargetsOnlyThis { .. } => true,
        _ => false,
    }
}

fn discard_this(condition: &TriggerCondition) -> bool {
    matches!(
        condition,
        TriggerCondition::Discards {
            card: TriggerSubject::This,
            ..
        }
    )
}

fn meld_result<'a>(mut effects: impl Iterator<Item = &'a Effect>) -> Option<CardDefId> {
    effects.find_map(|effect| match effect {
        Effect::MeldExiled { result, .. } => default_content_pack().definition_id(result),
        Effect::OptionalPayment { if_paid, .. } => meld_result(if_paid.iter()),
        _ => None,
    })
}

fn transforming_chapter(front: &PrintedCharacteristics) -> Option<u8> {
    front
        .abilities
        .iter()
        .filter_map(|ability| {
            let Ability::Triggered {
                condition: TriggerCondition::Chapter { chapter },
                program: TriggerProgram::Effects(effects),
                ..
            } = ability
            else {
                return None;
            };
            let transforms = effects.contains(&Effect::TransformSource)
                || effects.windows(2).any(|pair| {
                    matches!(
                        pair,
                        [
                            Effect::Move {
                                what: ObjectSelector::This,
                                to: ZoneType::Exile,
                                ..
                            },
                            Effect::Move {
                                what: ObjectSelector::Moved,
                                to: ZoneType::Battlefield,
                                transformed: true,
                                ..
                            }
                        ]
                    )
                });
            transforms.then_some(*chapter)
        })
        .min()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CastProp {
    DiscardSource,
    LifeBeforeEntry,
    TargetSource,
    DamagePlaneswalker,
}

impl CastProp {
    fn name(self) -> &'static str {
        match self {
            Self::DiscardSource => DISCARD_SPELL,
            Self::LifeBeforeEntry => LIFEGAIN_SPELL,
            Self::TargetSource => FRIENDLY_TARGET_SPELL,
            Self::DamagePlaneswalker => BURN_SPELL,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CastAim {
    Source,
    FriendlyCreature,
    Opponent,
}

impl CastAim {
    fn for_trigger(trigger: &TriggerCondition) -> Option<Self> {
        let TriggerCondition::Casts {
            who: Actor::You,
            predicate,
            nth: None,
            targets:
                SpellTargetFilter::Matches {
                    player, permanent, ..
                },
        } = trigger
        else {
            return None;
        };
        if *predicate != CardPredicate::default() {
            return None;
        }
        // One target satisfies both quantifiers. Where the trigger allows
        // either a player or a permanent, the player needs no board setup.
        if *player == Some(Actor::Opponent) {
            return Some(Self::Opponent);
        }
        match permanent {
            Some(TriggerSubject::This) => Some(Self::Source),
            Some(TriggerSubject::Matching {
                whose,
                predicate,
                another: false,
            }) if whose.controlled_by.is_you()
                && whose.owned_by.is_any()
                && **predicate == CardPredicate::creature() =>
            {
                Some(Self::FriendlyCreature)
            }
            _ => None,
        }
    }

    fn spell(self) -> &'static str {
        match self {
            Self::Source | Self::FriendlyCreature => FRIENDLY_TARGET_SPELL,
            Self::Opponent => BURN_SPELL,
        }
    }

    fn matches(self, game: &Game, source: PermanentId, target: Target) -> bool {
        match (self, target) {
            (Self::Source, Target::Permanent(permanent)) => permanent == source,
            (Self::FriendlyCreature, Target::Permanent(permanent)) => {
                game.state.permanents[permanent]
                    .as_ref()
                    .is_some_and(|row| row.controller == PlayerId(0))
                    && game.characteristics(permanent).is_creature()
            }
            (Self::Opponent, Target::Player(player)) => player != PlayerId(0),
            _ => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LibraryEvent {
    Draw(Option<u32>),
    Scry,
    Surveil,
    Search,
}

impl LibraryEvent {
    fn for_keyword(action: &KeywordAction) -> Option<Self> {
        match action {
            KeywordAction::Scry => Some(Self::Scry),
            KeywordAction::Surveil => Some(Self::Surveil),
            KeywordAction::Search => Some(Self::Search),
            _ => None,
        }
    }

    fn spell(self) -> &'static str {
        match self {
            Self::Draw(_) => "Quick Study",
            Self::Scry => "Opt",
            Self::Surveil => "Consider",
            Self::Search => LIFEGAIN_SPELL,
        }
    }

    fn ready(self, game: &Game, caster: PlayerId) -> bool {
        if let Self::Draw(Some(nth)) = self {
            let drawn = game.state.turn.history[caster.0].cards_drawn;
            // Quick Study draws two. Wait if this turn's milestone either
            // needs another draw first or has already passed.
            (1..=2).contains(&nth.saturating_sub(drawn))
        } else {
            true
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CastWindow {
    SourceAttacking,
    OpponentsTurn,
}

impl CastWindow {
    fn for_trigger(trigger: &TriggerCondition) -> Option<Self> {
        let (window, event) = match trigger {
            TriggerCondition::WhileSourceAttacking { condition } => {
                (Self::SourceAttacking, condition)
            }
            TriggerCondition::ActiveIf {
                active_if: Condition::Not(turn),
                condition,
            } if **turn == Condition::YourTurn => (Self::OpponentsTurn, condition),
            _ => return None,
        };
        // The prop is one unrestricted cast, with no matching target or
        // earlier cast required.
        matches!(event.as_ref(), TriggerCondition::Casts {
            who: Actor::You, predicate, nth: None, targets,
        } if *predicate == CardPredicate::default() && targets.is_any())
        .then_some(window)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkerUse {
    Activate(i32),
    Grant(i32),
    Target,
    Die,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BurnTiming {
    WithSource,
    BeforeEntry(u32),
    BeforeEndStep(u32),
    NoncombatDamage,
}

impl BurnTiming {
    fn for_history(event: &TriggerCondition, condition: &Condition) -> Option<Self> {
        let Condition::Compare {
            left,
            op: CompareOp::Ge,
            right,
        } = condition
        else {
            return None;
        };
        let EffectValue::TurnHistory {
            who: PlayerSelector::EachOpponent,
            count: TurnCount::LifeLost,
            turn: HistoryTurn::ThisTurn,
            aggregate: Aggregate::Sum,
        } = **left
        else {
            return None;
        };
        // One Bolt can supply at most three life loss.
        let EffectValue::Fixed(minimum @ 1..=3) = **right else {
            return None;
        };
        let minimum = minimum as u32;
        match event {
            TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
            } => Some(Self::BeforeEntry(minimum)),
            TriggerCondition::BeginningOf {
                step: TurnStep::End,
                whose: Actor::You | Actor::AnyPlayer,
            } => Some(Self::BeforeEndStep(minimum)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LifeGainTiming {
    WithSource,
    BeforeEndStep(u32),
}

impl LifeGainTiming {
    fn for_history(event: &TriggerCondition, condition: &Condition) -> Option<Self> {
        if !matches!(
            event,
            TriggerCondition::BeginningOf {
                step: TurnStep::End,
                whose: Actor::You | Actor::AnyPlayer,
            }
        ) {
            return None;
        }
        match condition {
            Condition::Compare {
                left,
                op: CompareOp::Ge,
                right,
            } if matches!(
                **left,
                EffectValue::TurnHistory {
                    who: PlayerSelector::You,
                    count: TurnCount::LifeGained,
                    turn: HistoryTurn::ThisTurn,
                    aggregate: Aggregate::Sum,
                }
            ) =>
            {
                // One Food gains three life.
                match **right {
                    EffectValue::Fixed(minimum @ 1..=3) => {
                        Some(Self::BeforeEndStep(minimum as u32))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn ready(self, game: &Game) -> bool {
        match self {
            Self::WithSource => true,
            Self::BeforeEndStep(minimum) => {
                game.state.turn.history[0].life_gained < minimum
                    && game.state.turn.active_player == PlayerId(0)
                    && game.state.turn.current_step_kind() < StepKind::End
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PriorCasts {
    Zero,
    TwoByOnePlayer,
}

impl PriorCasts {
    fn for_upkeep_transform(ability: &Ability) -> Option<Self> {
        let Ability::Triggered {
            condition:
                TriggerCondition::BeginningOf {
                    step: TurnStep::Upkeep,
                    whose: Actor::AnyPlayer,
                },
            intervening_if: Some(Condition::Compare { left, op, right }),
            ..
        } = ability
        else {
            return None;
        };
        let EffectValue::TurnHistory {
            who: PlayerSelector::EachPlayer,
            count: TurnCount::SpellsCast,
            turn: HistoryTurn::LastTurn,
            aggregate,
        } = **left
        else {
            return None;
        };
        if !ability
            .trigger_rule()
            .program
            .all_effects()
            .any(|effect| *effect == Effect::TransformSource)
        {
            return None;
        }
        match (aggregate, op, right.as_ref()) {
            (Aggregate::Sum, CompareOp::Eq, EffectValue::Fixed(0)) => Some(Self::Zero),
            (Aggregate::Max, CompareOp::Ge, EffectValue::Fixed(2)) => Some(Self::TwoByOnePlayer),
            _ => None,
        }
    }
}

#[derive(PartialEq, Eq)]
enum Need {
    StartInHand,
    StartInGraveyard,
    EnterAtNight,
    UpkeepTransform {
        face: CardDefId,
        casts: PriorCasts,
    },
    CastInset,
    ReachWith(CoverageKey),
    NonChangelingTarget,
    Cast(CastProp),
    TargetedCast(CastAim),
    CharacteristicCast(&'static str),
    BurnOpponent(BurnTiming),
    GainLife {
        face: CardDefId,
        timing: LifeGainTiming,
    },
    LibraryEvent {
        who: Actor,
        event: LibraryEvent,
    },
    TimedCast(CastWindow),
    CastFromExile,
    StagePermanent(&'static str),
    ExileGraveyard,
    Raid,
    Combat,
    AttackWithHost,
    SacrificeHost,
    AnimateVehicle,
    SaddleSource,
    CrewWithSource {
        attack: bool,
    },
    Train,
    Defend,
    OpposingTarget,
    OpposingCast,
    ExposeSource,
    SacrificeSource,
    Fodder,
    CreatureDeaths(u32),
    SacrificeTokens {
        token: &'static str,
        count: usize,
    },
    TappedBlockers,
    PermanentEntry {
        predicate: Box<CardPredicate>,
        prop: Option<&'static str>,
    },
    Planeswalker {
        who: Actor,
        use_walker: WalkerUse,
    },
    Exploit,
    AdvanceTurn,
    SpendLoyalty(i32),
    CounterAtLeast(CounterKind, i32),
    InitialCounter(CounterKind, i32),
    BeforeChapter(u8),
    StartingLife(i32),
    MeldPartner(&'static str),
    FloatMana,
    CastChosenColor(Actor),
}

struct Prop {
    who: Actor,
    zone: ZoneType,
    name: &'static str,
}

impl Need {
    fn props(&self) -> impl Iterator<Item = Prop> {
        let hand = |who, name| Prop {
            who,
            zone: ZoneType::Hand,
            name,
        };
        let board = |who, name| Prop {
            who,
            zone: ZoneType::Battlefield,
            name,
        };
        let single = match *self {
            Self::Cast(prop) => Some(hand(Actor::You, prop.name())),
            Self::TargetedCast(aim) => Some(hand(Actor::You, aim.spell())),
            Self::CharacteristicCast(name) => Some(hand(Actor::You, name)),
            Self::BurnOpponent(_) => Some(hand(Actor::You, BURN_SPELL)),
            Self::LibraryEvent { who, event } => Some(hand(who, event.spell())),
            Self::TimedCast(_) => Some(hand(Actor::You, "Opt")),
            Self::CastFromExile => Some(hand(Actor::You, "Giant Killer")),
            Self::CastChosenColor(who) => Some(hand(who, FRIENDLY_TARGET_SPELL)),
            Self::PermanentEntry { prop, .. } => prop.map(|name| hand(Actor::You, name)),
            Self::CrewWithSource { .. } => Some(board(Actor::You, "Tundra Tank")),
            Self::ExileGraveyard => Some(board(Actor::You, "Lantern of the Lost")),
            Self::StagePermanent(name) | Self::MeldPartner(name) => Some(board(Actor::You, name)),
            Self::SacrificeHost => Some(board(Actor::You, SACRIFICE_OUTLET)),
            Self::EnterAtNight => Some(board(Actor::You, "Weary Prisoner")),
            Self::NonChangelingTarget => Some(board(Actor::You, "Savannah Lions")),
            Self::Planeswalker { who, .. } => Some(board(
                if who.is_opponent() {
                    Actor::Opponent
                } else {
                    Actor::You
                },
                "Vivien Reid",
            )),
            _ => None,
        };
        let upkeep_spells: &[_] = match self {
            Self::UpkeepTransform {
                casts: PriorCasts::TwoByOnePlayer,
                ..
            } => &["Opt", "Consider"],
            _ => &[],
        };
        single.into_iter().chain(
            upkeep_spells
                .iter()
                .map(move |&name| hand(Actor::You, name)),
        )
    }
}

type Exercise<'a> = BTreeMap<CoverageKey, &'a [Need]>;

fn prepares_this(effect: &Effect) -> bool {
    match effect {
        Effect::Prepare { what } => *what == ObjectSelector::This,
        Effect::If {
            then, otherwise, ..
        } => then.iter().chain(otherwise).any(prepares_this),
        _ => false,
    }
}

fn static_grants_mana(ability: &StaticAbility) -> bool {
    match ability {
        StaticAbility::AttachedHas(ability) => ability.is_mana_ability(),
        StaticAbility::GrantsAnyColorManaAbility(_) | StaticAbility::SetsLandType(_) => true,
        StaticAbility::Continuous(effect) => {
            effect.modifications.iter().any(|change| match change {
                Modification::GrantActivated(ability) => ability.is_mana_ability(),
                Modification::GrantStatic(ability) => static_grants_mana(ability),
                _ => false,
            })
        }
        _ => false,
    }
}

fn threshold_need(condition: &Condition, printed: &PrintedCharacteristics) -> Option<Need> {
    match condition {
        Condition::DealtNoncombatDamage {
            who: Actor::Opponent,
            turn: HistoryTurn::ThisTurn,
        } => return Some(Need::BurnOpponent(BurnTiming::NoncombatDamage)),
        Condition::PerformedThisTurn { who, any_of } => {
            return any_of
                .iter()
                .find_map(LibraryEvent::for_keyword)
                .map(|event| Need::LibraryEvent { who: *who, event });
        }
        _ => {}
    }
    let Condition::Compare { left, op, right } = condition else {
        return None;
    };
    let EffectValue::Fixed(minimum) = **right else {
        return None;
    };
    let minimum = match op {
        CompareOp::Ge | CompareOp::Eq => minimum,
        CompareOp::Gt => minimum.saturating_add(1),
        _ => return None,
    };
    match left.as_ref() {
        EffectValue::TurnHistory {
            who: PlayerSelector::You | PlayerSelector::EachPlayer,
            count: TurnCount::CreaturesDied,
            turn: HistoryTurn::ThisTurn,
            ..
        } if minimum > 0 && *op != CompareOp::Eq => Some(Need::CreatureDeaths(minimum as u32)),
        EffectValue::TurnHistory {
            who: PlayerSelector::You,
            count: TurnCount::LoyaltyActivations,
            turn: HistoryTurn::ThisTurn,
            ..
        } if minimum == 1 => Some(Need::Planeswalker {
            who: Actor::You,
            use_walker: WalkerUse::Activate(0),
        }),
        EffectValue::Objects { of, in_zone: None }
            if minimum == 1
                && *op != CompareOp::Eq
                && matches!(of.as_ref(),
                ObjectSelector::ZoneMatching {
                    except: None, zone: ZoneType::Exile, owner: Actor::You, predicate,
                } if *predicate == CardPredicate::default()) =>
        {
            Some(Need::ExileGraveyard)
        }
        EffectValue::Player {
            who: PlayerSelector::You,
            quantity: PlayerQuantity::LifeTotal,
        } => {
            // The first upkeep can follow an opposing combat.
            let life = if minimum > 20 && *op != CompareOp::Eq {
                minimum.saturating_add(10)
            } else {
                minimum
            };
            Some(Need::StartingLife(life))
        }
        EffectValue::Property {
            of,
            property: ObjectProperty::Counters(kind),
            ..
        } if **of == ObjectSelector::This => Some(Need::CounterAtLeast(*kind, minimum)),
        EffectValue::Property {
            of,
            property: ObjectProperty::Counters(CounterKind::Loyalty),
            aggregate: Aggregate::Sum,
        } if printed.types.is_planeswalker()
            && of.as_each_you_control().is_some_and(|predicate| {
                printed
                    .subtypes
                    .iter()
                    .any(|subtype| *predicate == CardPredicate::subtype(subtype))
            }) =>
        {
            Some(Need::CounterAtLeast(CounterKind::Loyalty, minimum))
        }
        _ => None,
    }
}

fn characteristic_prop(
    front: CardDefId,
    predicate: &CardPredicate,
    fits_route: impl Fn(&PrintedCharacteristics) -> bool,
) -> Option<&'static str> {
    if predicate.reads_source() {
        return None;
    }
    let candidates: &[_] = match predicate.subtype.as_deref() {
        Some("Gate") => &[GATE_LAND],
        Some("Shrine") => &["Northern Air Temple", "Crescent Island Temple"],
        Some("Elf") if predicate.supertype.is_some() => &["Lathril, Blade of the Elves"],
        _ if predicate.keyword == Some(Keyword::Flying) => &["Wind Drake"],
        _ if predicate.card_type == Some(CardType::Enchantment) => &["Honor of the Pure"],
        _ if predicate.min_power.is_some() || predicate.min_mana_value.is_some() => {
            &["Hill Giant", "Magnigoth Sentry", "Craw Wurm"]
        }
        _ if predicate.card_type == Some(CardType::Creature) && !predicate.none_of.is_empty() => {
            &["Hill Giant", "Magnigoth Sentry", "Wind Drake"]
        }
        _ => return None,
    };
    let pack = default_content_pack();
    candidates.iter().copied().find(|name| {
        let id = pack
            .definition_id(name)
            .expect("coverage characteristic prop");
        let printed = pack.definition(id).unwrap();
        id != front
            && fits_route(printed)
            && predicate.matches_printed_spell(printed, ObjectKind::Card, None)
    })
}

fn crew_with_source(front: CardDefId, attack: Option<&CardPredicate>) -> Option<Need> {
    let need = Need::CrewWithSource {
        attack: attack.is_some(),
    };
    let vehicle = need.props().next()?.name;
    let pack = default_content_pack();
    let id = pack.definition_id(vehicle).expect("coverage Vehicle prop");
    let printed = pack.definition(id).unwrap();
    (id != front
        && attack.is_none_or(|predicate| {
            predicate.matches_printed_spell(printed, ObjectKind::Card, None)
        }))
    .then_some(need)
}

fn sacrifices_this(effect: &Effect) -> bool {
    match effect {
        Effect::Sacrifice {
            who: PlayerSelector::You,
            what: ObjectSelector::This,
            ..
        } => true,
        Effect::If {
            then, otherwise, ..
        } => then.iter().chain(otherwise).any(sacrifices_this),
        _ => false,
    }
}

fn host_attack_sacrifices_source(printed: &PrintedCharacteristics) -> bool {
    printed.abilities.iter().any(|ability| {
        let Ability::Triggered {
            condition, program, ..
        } = ability;
        matches!(
            condition.leaf(),
            TriggerCondition::Attacks {
                subject: TriggerSubject::Attached,
                ..
            }
        ) && program.all_effects().any(sacrifices_this)
    })
}

fn needs(front: CardDefId, key: CoverageKey) -> Vec<Need> {
    let pack = default_content_pack();
    let CoverageKey(face, kind, index) = key;
    let printed = pack.definition(face).unwrap();
    let mut needs = Vec::new();
    if face != front
        && pack
            .back_face_row(front)
            .is_some_and(|(back, _)| face == back)
    {
        let card = pack.definition(front).unwrap();
        if let Some(chapter) = transforming_chapter(card) {
            needs.push(Need::BeforeChapter(chapter));
        }
        let trigger = card
            .abilities
            .iter()
            .enumerate()
            .filter_map(|(index, ability)| {
                ability
                    .trigger_rule()
                    .program
                    .all_effects()
                    .any(|effect| *effect == Effect::TransformSource)
                    .then_some((AbilityKind::Triggered, index))
            });
        let activation =
            card.activated_abilities
                .iter()
                .enumerate()
                .filter_map(|(index, ability)| {
                    ability
                        .effects
                        .contains(&Effect::TransformSource)
                        .then_some((AbilityKind::Activated, index))
                });
        for (kind, index) in trigger.chain(activation) {
            let route = CoverageKey(front, kind, index);
            let setup = self::needs(front, route);
            if setup.iter().any(|need| {
                matches!(
                    need,
                    Need::GainLife {
                        timing: LifeGainTiming::BeforeEndStep(_),
                        ..
                    } | Need::SacrificeTokens { .. }
                        | Need::UpkeepTransform { .. }
                )
            }) {
                needs.push(Need::ReachWith(route));
                needs.extend(setup);
                break;
            }
        }
    }
    let planeswalker = CardPredicate::card_type(CardType::Planeswalker);
    if face == front && printed.types.is_planeswalker() {
        needs.push(Need::CounterAtLeast(
            CounterKind::Loyalty,
            STAGED_LOYALTY.max(printed.loyalty.unwrap_or_default()),
        ));
        needs.push(Need::AdvanceTurn);
    }
    let spell = match kind {
        AbilityKind::Spell => Some(printed.printed.as_ref()),
        AbilityKind::Adventure | AbilityKind::Omen | AbilityKind::Prepared => {
            let inset = printed.inset.as_ref().unwrap();
            if kind != AbilityKind::Prepared {
                needs.push(Need::CastInset);
            } else if printed
                .replacement_effects
                .contains(&ReplacementEffect::EntersPrepared)
            {
                needs.push(Need::StartInHand);
            } else {
                for (kind, index) in
                    printed
                        .activated_abilities
                        .iter()
                        .enumerate()
                        .filter(|(_, ability)| ability.effects.iter().any(prepares_this))
                        .map(|(index, _)| (AbilityKind::Activated, index))
                        .chain(printed.abilities.iter().enumerate().filter_map(
                            |(index, ability)| {
                                ability
                                    .trigger_rule()
                                    .program
                                    .all_effects()
                                    .any(prepares_this)
                                    .then_some((AbilityKind::Triggered, index))
                            },
                        ))
                {
                    let preparation = CoverageKey(face, kind, index);
                    needs.push(Need::ReachWith(preparation));
                    needs.extend(self::needs(front, preparation));
                }
            }
            Some(inset.characteristics().as_ref())
        }
        _ => None,
    };
    if spell.is_some_and(|spell| {
        spell.target_requirements().iter().any(|target| {
            let spec = &target.spec;
            target.min > 0
                && spec.targets_zone(ZoneType::Battlefield)
                && (spec.whose.controlled_by.is_you() || spec.whose.owned_by.is_you())
                && spec.predicate.card_type == Some(CardType::Creature)
                && spec.predicate.none_of.iter().any(|p| p.subtype.is_some())
        })
    }) {
        needs.push(Need::NonChangelingTarget);
    }
    let floats = match kind {
        AbilityKind::Mana | AbilityKind::TriggeredMana => true,
        AbilityKind::Activated => printed.activated_abilities[index].is_mana_ability(),
        AbilityKind::Static => static_grants_mana(&printed.statics[index]),
        _ => false,
    };
    if floats {
        needs.push(Need::FloatMana);
        if face == front
            && printed
                .replacement_effects
                .iter()
                .any(|effect| matches!(effect, ReplacementEffect::AsEntersChoose { .. }))
        {
            needs.push(Need::StartInHand);
        }
    }
    if face == front && kind == AbilityKind::Static {
        match &printed.statics[index] {
            StaticAbility::SetsLandType(set) => {
                visit_condition(&set.condition, &mut |condition| {
                    needs.extend(threshold_need(condition, printed));
                });
            }
            StaticAbility::Continuous(effect)
                if matches!(&effect.scope, StaticScope::YouControl(p) | StaticScope::OtherYouControl(p)
                    if *p == planeswalker) =>
            {
                for change in &effect.modifications {
                    if let Modification::GrantActivated(ability) = change {
                        if let Some(cost) = ability.loyalty_cost() {
                            needs.push(Need::Planeswalker {
                                who: Actor::You,
                                use_walker: WalkerUse::Grant(-cost.counter_change(1)),
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if face == front && kind == AbilityKind::Activated {
        let ability = &printed.activated_abilities[index];
        if let Some(cost) = ability.loyalty_cost() {
            let spent = -cost.counter_change(i32::from(ability.x_min.max(1)));
            needs.push(Need::SpendLoyalty(spent.max(0)));
            needs.push(Need::AdvanceTurn);
        }
        if let Some(condition) = &ability.restrictions.condition {
            visit_condition(condition, &mut |condition| {
                needs.extend(threshold_need(condition, printed));
            });
        }
        for cost in &ability.costs {
            match cost {
                PaymentCost::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: Some(kind),
                    count,
                } => needs.push(Need::CounterAtLeast(*kind, i32::from(*count))),
                PaymentCost::Sacrifice(cost) if cost.predicate.token => {
                    for (subtype, token) in [("Food", FOOD_TOKEN), ("Blood", BLOOD_TOKEN)] {
                        if cost.predicate
                            == (CardPredicate {
                                subtype: Some(subtype.into()),
                                token: true,
                                ..Default::default()
                            })
                        {
                            needs.push(Need::SacrificeTokens {
                                token,
                                count: cost.count,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut enters = false;
    let mut life_gained = false;
    for ability in printed_triggers(key).iter() {
        if let Some(casts) = PriorCasts::for_upkeep_transform(ability) {
            needs.push(Need::UpkeepTransform { face, casts });
        }
        let Ability::Triggered {
            condition,
            intervening_if,
            ..
        } = ability;
        for target in ability.trigger_rule().target_requirements(None).iter() {
            let spec = &target.spec;
            if target.min > 0
                && spec.targets_zone(ZoneType::Battlefield)
                && spec.predicate == planeswalker
            {
                needs.push(Need::Planeswalker {
                    who: if spec.whose.controlled_by.is_you() || spec.whose.owned_by.is_you() {
                        Actor::You
                    } else {
                        Actor::Opponent
                    },
                    use_walker: WalkerUse::Target,
                });
            }
        }
        visit_trigger(condition, None, &mut |event, from| {
            let mut require = |required, need| {
                if required {
                    needs.push(need);
                }
            };
            let discards = discard_this(event);
            let defends = defending_event(event);
            let opposing_target = targeted_by(event, Actor::Opponent);
            let is_aura = printed.has_subtype("Aura");
            let host_dies = is_aura
                && matches!(
                    event,
                    TriggerCondition::Dies {
                        subject: TriggerSubject::Attached,
                        ..
                    }
                );
            let host_attacks = is_aura
                && match event {
                    TriggerCondition::Attacks {
                        subject: TriggerSubject::Attached,
                        ..
                    } => true,
                    TriggerCondition::Sacrificed {
                        subject: TriggerSubject::This,
                    } => host_attack_sacrifices_source(printed),
                    _ => false,
                };
            let walker_dies = matches!(event, TriggerCondition::Dies {
                subject: TriggerSubject::Matching { whose, predicate, .. },
                ..
            } if whose.controlled_by.is_you() && **predicate == planeswalker);
            let self_entry = matches!(
                event,
                TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                }
            );
            enters |= self_entry;
            require(
                defends
                    || discards
                    || self_entry
                    || match event {
                        TriggerCondition::Casts { who, .. } => who.is_opponent(),
                        TriggerCondition::BecomesTargeted { by, .. } => !by.is_you(),
                        TriggerCondition::Exploits {
                            subject: TriggerSubject::This,
                            ..
                        } => true,
                        TriggerCondition::SpellTargetsOnlyThis { .. }
                        | TriggerCondition::YouCastThis
                        | TriggerCondition::YouCycleThis => true,
                        _ => false,
                    },
                Need::StartInHand,
            );
            require(
                matches!(event, TriggerCondition::InGraveyard { .. }),
                Need::StartInGraveyard,
            );
            require(discards, Need::Cast(CastProp::DiscardSource));
            require(defends, Need::Defend);
            require(combat_trigger(event), Need::Combat);
            require(host_attacks, Need::AttackWithHost);
            require(host_dies, Need::SacrificeHost);
            require(
                matches!(
                    event,
                    TriggerCondition::Trains { .. }
                        | TriggerCondition::Attacks {
                            attackers: AttackSize::WithGreaterPower,
                            ..
                        }
                ),
                Need::Train,
            );
            require(
                targeted_by(event, Actor::You),
                Need::Cast(CastProp::TargetSource),
            );
            require(opposing_target, Need::OpposingTarget);
            require(
                matches!(event, TriggerCondition::Casts { who, .. } if !who.is_you()),
                Need::OpposingCast,
            );
            require(
                !walker_dies
                    && !host_dies
                    && matches!(
                        event,
                        TriggerCondition::Dies { .. }
                            | TriggerCondition::LeavesTheBattlefield { .. }
                            | TriggerCondition::IsDealtDamage { .. }
                    ),
                Need::ExposeSource,
            );
            require(
                !host_attacks
                    && matches!(
                        event,
                        TriggerCondition::Dies {
                            subject: TriggerSubject::This,
                            ..
                        } | TriggerCondition::Sacrificed {
                            subject: TriggerSubject::This
                        } | TriggerCondition::LeavesTheBattlefield {
                            subject: TriggerSubject::This
                        }
                    ),
                Need::SacrificeSource,
            );
            require(
                !walker_dies && !host_dies && !host_attacks && fodder_event(event),
                Need::Fodder,
            );
            require(
                matches!(
                    event,
                    TriggerCondition::DealsCombatDamage { to: Some(_), .. }
                ),
                Need::TappedBlockers,
            );
            needs.extend(CastWindow::for_trigger(event).map(Need::TimedCast));
            needs.extend(CastAim::for_trigger(event).map(Need::TargetedCast));
            match event {
                TriggerCondition::Casts {
                    who,
                    predicate,
                    nth: None,
                    targets,
                } if from == Some(ZoneType::Exile)
                    && !who.is_opponent()
                    && *predicate == CardPredicate::default()
                    && targets.is_any() =>
                {
                    needs.push(Need::CastFromExile);
                }
                TriggerCondition::LeavesGraveyard {
                    whose: Actor::You,
                    predicate,
                    ..
                } if *predicate == CardPredicate::default() => {
                    needs.push(Need::ExileGraveyard);
                }
                TriggerCondition::LosesLife { who } if !who.is_you() => {
                    needs.push(Need::BurnOpponent(BurnTiming::WithSource));
                }
                TriggerCondition::GainsLife {
                    who,
                    nth: None | Some(1),
                } if !who.is_opponent() => {
                    needs.push(Need::GainLife {
                        face,
                        timing: LifeGainTiming::WithSource,
                    });
                }
                TriggerCondition::DealsDamage {
                    kind: DamageKind::Noncombat,
                    source:
                        TriggerSubject::Matching {
                            whose, predicate, ..
                        },
                    to: DamageRecipientFilter::Player(Actor::Opponent),
                } if !whose.controlled_by.is_opponent()
                    && !whose.owned_by.is_opponent()
                    && **predicate == CardPredicate::default() =>
                {
                    needs.push(Need::BurnOpponent(BurnTiming::WithSource));
                }
                TriggerCondition::Draws { who, nth } => needs.push(Need::LibraryEvent {
                    who: *who,
                    event: LibraryEvent::Draw(*nth),
                }),
                TriggerCondition::Performs { who, any_of } => {
                    // Any one action in the trigger is enough.
                    if let Some(event) = any_of.iter().find_map(LibraryEvent::for_keyword) {
                        needs.push(Need::LibraryEvent { who: *who, event });
                    }
                }
                TriggerCondition::ActivatesLoyaltyAbility {
                    who,
                    min_counters_removed,
                } => needs.push(Need::Planeswalker {
                    who: *who,
                    use_walker: WalkerUse::Activate(*min_counters_removed as i32),
                }),
                TriggerCondition::Dies { .. } if walker_dies => {
                    needs.push(Need::Planeswalker {
                        who: Actor::You,
                        use_walker: WalkerUse::Die,
                    });
                    needs.push(Need::Cast(CastProp::DamagePlaneswalker));
                }
                TriggerCondition::Exploits {
                    subject: TriggerSubject::This,
                    ..
                } => {
                    needs.push(Need::Exploit);
                }
                TriggerCondition::Crews {
                    subject: TriggerSubject::This,
                } => needs.extend(crew_with_source(front, None)),
                TriggerCondition::Attacks {
                    subject: TriggerSubject::CrewedByThis { predicate },
                    ..
                } => needs.extend(crew_with_source(front, Some(predicate))),
                TriggerCondition::Attacks {
                    subject: TriggerSubject::This,
                    ..
                }
                | TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                    ..
                } if !printed.types.is_creature()
                    && printed
                        .activated_abilities
                        .iter()
                        .any(|ability| matches!(ability.tap_power(), Some((_, Toward::Crew)))) =>
                {
                    needs.push(Need::AnimateVehicle);
                }
                TriggerCondition::ActiveIf { active_if, .. } => {
                    visit_condition(active_if, &mut |condition| {
                        if *condition == Condition::SourceSaddled {
                            needs.push(Need::SaddleSource);
                        }
                    });
                }
                TriggerCondition::BeginningOf { .. } => needs.push(Need::AdvanceTurn),
                TriggerCondition::Casts { who, predicate, .. }
                    if face == front
                        && predicate.source_relation == Some(SourceRelation::ChosenColor)
                        && printed.replacement_effects.iter().any(|effect| {
                            matches!(
                                effect,
                                ReplacementEffect::AsEntersChoose {
                                    kind: EntryChoiceKind::Color,
                                    ..
                                }
                            )
                        }) =>
                {
                    needs.push(Need::StartInHand);
                    needs.push(Need::CastChosenColor(*who));
                }
                TriggerCondition::Casts {
                    who: Actor::You,
                    predicate,
                    nth: None,
                    targets,
                } if from.is_none() && targets.is_any() => {
                    needs.extend(
                        characteristic_prop(front, predicate, |card| card.types.is_castable())
                            .map(Need::CharacteristicCast),
                    );
                }
                TriggerCondition::Chapter { chapter } if face == front => {
                    needs.push(Need::BeforeChapter(*chapter));
                }
                TriggerCondition::NthCounter { kind, nth } if face == front => {
                    needs.push(Need::InitialCounter(*kind, i32::from(*nth) - 1));
                }
                TriggerCondition::LastCounterRemoved { kind, .. } if face == front => {
                    needs.push(Need::InitialCounter(*kind, 1));
                }
                TriggerCondition::EntersTheBattlefield {
                    subject:
                        TriggerSubject::Matching {
                            whose, predicate, ..
                        },
                } if !whose.controlled_by.is_opponent() && !whose.owned_by.is_opponent() => {
                    match from {
                        Some(ZoneType::Exile) if **predicate == CardPredicate::default() => {
                            // An Adventure creature enters from the stack.
                            // Y'shtola returns an exiled creature directly.
                            needs.push(Need::StagePermanent("Y'shtola Rhul"));
                            needs.push(Need::AdvanceTurn);
                        }
                        None => needs.push(Need::PermanentEntry {
                            predicate: predicate.clone(),
                            prop: characteristic_prop(front, predicate, |card| {
                                card.types.is_permanent()
                            }),
                        }),
                        _ => {}
                    }
                }
                _ => {}
            }
        });
        let trigger_event = condition.leaf();
        let state_condition = match trigger_event {
            TriggerCondition::State(condition) => Some((condition, false)),
            _ => None,
        };
        for (condition, is_intervening) in intervening_if
            .iter()
            .map(|condition| (condition, true))
            .chain(state_condition)
        {
            visit_condition(condition, &mut |condition| {
                if is_intervening {
                    if *condition == Condition::AttackedThisTurn {
                        needs.push(Need::Raid);
                    }
                    life_gained |= matches!(condition,
                    Condition::Compare { left, op: CompareOp::Ge | CompareOp::Gt, .. }
                    if matches!(left.as_ref(), EffectValue::TurnHistory {
                        who: PlayerSelector::You, count: TurnCount::LifeGained, ..
                    }));
                    if let Some(timing) = BurnTiming::for_history(trigger_event, condition) {
                        needs.push(Need::BurnOpponent(timing));
                    }
                    if let Some(timing) = LifeGainTiming::for_history(trigger_event, condition) {
                        needs.push(Need::GainLife { face, timing });
                    }
                }
                if face != front {
                    return;
                }
                match condition {
                    Condition::OwnsMeldPair { partner } => {
                        if let Some(name) = pack
                            .definition_id(partner)
                            .and_then(|partner| pack.definition(partner))
                            .map(|row| row.registry_name())
                        {
                            needs.push(Need::MeldPartner(name));
                        }
                    }
                    _ => needs.extend(threshold_need(condition, printed)),
                }
            });
        }
    }
    if enters && life_gained {
        needs.push(Need::Cast(CastProp::LifeBeforeEntry));
    }
    if enters && face != front && printed.keywords.has(Keyword::Nightbound) {
        needs.push(Need::EnterAtNight);
    }
    needs
}

fn followup_origin(front: CardDefId, key: CoverageKey, needs: &[Need]) -> ZoneType {
    let CoverageKey(face, kind, index) = key;
    let pack = default_content_pack();
    let card = pack.definition(front).unwrap();
    let casts_from_graveyard = || {
        card.statics
            .iter()
            .any(|ability| ability.play_scope() == Some(PlayScope::ThisCard(ZoneType::Graveyard)))
    };
    let can_stage_permanent = card.types.is_permanent() && !card.has_subtype("Aura");
    if needs.contains(&Need::EnterAtNight) {
        return ZoneType::Hand;
    }
    if face != front {
        if card.modal_back {
            return ZoneType::Hand;
        }
        if pack.back_face_row(front).is_some_and(|(id, _)| id == face)
            && (card.casts_back_face() || card.types.is_instant_or_sorcery())
            && casts_from_graveyard()
        {
            return ZoneType::Graveyard;
        }
        return if can_stage_permanent {
            ZoneType::Battlefield
        } else {
            ZoneType::Hand
        };
    }
    match kind {
        AbilityKind::Activated => {
            let zone = card.activated_abilities[index].zone.zone();
            if zone != ZoneType::Battlefield {
                return zone;
            }
        }
        AbilityKind::Spell => {
            if casts_from_graveyard() {
                return ZoneType::Graveyard;
            }
            return ZoneType::Hand;
        }
        _ => {}
    }
    if needs.contains(&Need::StartInGraveyard) {
        return ZoneType::Graveyard;
    }
    if !can_stage_permanent || needs.contains(&Need::StartInHand) {
        ZoneType::Hand
    } else {
        ZoneType::Battlefield
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Followup {
    From(ZoneType),
    Inset,
}

impl Followup {
    fn for_ability(front: CardDefId, key: CoverageKey, needs: &[Need]) -> Self {
        if needs.contains(&Need::CastInset) {
            Self::Inset
        } else {
            Self::From(followup_origin(front, key, needs))
        }
    }

    fn origin(self) -> ZoneType {
        match self {
            Self::From(zone) => zone,
            Self::Inset => ZoneType::Hand,
        }
    }
}

enum Attempt {
    First,
    Shared(Followup, u64),
    Solo(CoverageKey),
}

fn sacrifices_target(game: &Game, object: ObjectId) -> bool {
    fn matches_sacrifice(
        game: &Game,
        object: ObjectId,
        source: ObjectId,
        cost: &PaymentCost,
    ) -> bool {
        match cost {
            PaymentCost::Sacrifice(cost) => {
                game.object_matches_predicate(object, &cost.predicate, Asker::Source(source))
            }
            PaymentCost::All(costs) => costs
                .iter()
                .any(|cost| matches_sacrifice(game, object, source, cost)),
            _ => false,
        }
    }
    match &game.pending_choice {
        Some(PendingChoice::ActivatedTarget(activation)) => {
            let source = match activation.source {
                ActivationSource::Permanent(id) => game.permanent_object(id),
                ActivationSource::Card(id) => Some(game.state.object_of(id)),
            };
            source.is_some_and(|source| {
                (source == object && activation.ability.sacrifices_source())
                    || activation
                        .ability
                        .costs
                        .iter()
                        .any(|cost| matches_sacrifice(game, object, source, cost))
            })
        }
        Some(PendingChoice::ChooseTargets { targeting, .. }) => targeting
            .cast
            .spell(&game.state[targeting.object])
            .payment_costs()
            .any(|cost| matches_sacrifice(game, object, targeting.object, cost)),
        _ => false,
    }
}

fn choose(
    game: &Game,
    space: &ActionSpace,
    rng: &mut ChaCha8Rng,
    card: CardDefId,
    wanted: &Exercise<'_>,
    followup: Option<ZoneType>,
) -> Option<usize> {
    let pack = default_content_pack();
    let coverage = game.ability_coverage.as_ref().expect("coverage game");
    let unresolved = |key: &CoverageKey| {
        coverage
            .counts
            .get(key)
            .is_none_or(|count| count.resolved == 0)
    };
    let active = || wanted.keys().copied().filter(unresolved);
    if followup.is_some() && active().next().is_none() {
        return None;
    }
    let keyed_needs = || {
        wanted
            .iter()
            .filter(|(key, _)| unresolved(key))
            .flat_map(|(key, needs)| needs.iter().map(move |need| (key, need)))
    };
    let active_needs = || keyed_needs().map(|(_, need)| need);
    let needs = |need| active_needs().any(|active| *active == need);
    let matches_prop = |need: &Need, who, zone, object: ObjectId| {
        need.props().any(|prop| {
            prop.zone == zone
                && prop.who.includes(PlayerId(0), who)
                && game.state[object].name == prop.name
        })
    };
    let wants = |key| wanted.contains_key(&key) && unresolved(&key);
    let reaches_with = |key| followup.is_some() && needs(Need::ReachWith(key));
    let is_card = |object: ObjectId| {
        let row = &game.state[object];
        row.owner == PlayerId(0)
            && (pack.card_of_face(row.definition_id) == card || row.retained_base().0 == card)
    };
    let player = space.player == Some(PlayerId(0));
    let priority = space.kind == ActionSpaceKind::Priority;
    // Passing lets the wanted program finish before another activation
    // buries it or removes its target.
    let waiting_for_stack = priority
        && (player || followup.is_some())
        && game.state.stack_objects.iter().any(|stack| {
            coverage
                .stacked_key(stack)
                .is_some_and(|key| wants(key) || reaches_with(key))
        });
    let combat_decision = matches!(
        space.kind,
        ActionSpaceKind::DeclareAttacker | ActionSpaceKind::DeclareBlocker
    );
    let raid = followup.is_some()
        && (priority || combat_decision)
        && !game.state.turn.history[0].attacked
        && needs(Need::Raid);
    let needs_life_before_entry = followup == Some(ZoneType::Hand)
        && priority
        && player
        && game.state.turn.history[0].life_gained == 0
        && needs(Need::Cast(CastProp::LifeBeforeEntry));
    let wants_discard =
        followup == Some(ZoneType::Hand) && player && needs(Need::Cast(CastProp::DiscardSource));
    let wants_friendly_target =
        followup.is_some() && player && needs(Need::Cast(CastProp::TargetSource));
    let attack_with_host = followup.is_some() && needs(Need::AttackWithHost);
    let host_outlet =
        followup.and_then(|_| active_needs().find(|need| **need == Need::SacrificeHost));
    let exercise_host = attack_with_host || host_outlet.is_some();
    let combat = combat_decision && (attack_with_host || needs(Need::Combat));
    let defending = followup.is_some() && combat_decision && needs(Need::Defend);
    let training = combat && needs(Need::Train);
    let choose_target = space.kind == ActionSpaceKind::ChooseTarget;
    let paying_crew = if player && followup.is_some() {
        game.paying().and_then(
            |(_, payment, component)| match (&payment.operation, component) {
                (
                    Operation::Activation {
                        source: ActivationSource::Permanent(vehicle),
                        ..
                    },
                    CostComponent::TapPower {
                        toward: Toward::Crew,
                        ..
                    },
                ) => Some(*vehicle),
                _ => None,
            },
        )
    } else {
        None
    };
    let own_board = if (priority && (player || followup.is_some()))
        || combat
        || defending
        || (choose_target && followup.is_some())
        || paying_crew.is_some()
    {
        game.battlefield_permanents(PlayerId(0))
    } else {
        Vec::new()
    };
    let on_board = own_board.iter().find_map(|&permanent| {
        game.permanent_object(permanent)
            .filter(|&object| is_card(object))
            .map(|object| (permanent, object))
    });
    let source_for = |key: &CoverageKey| {
        on_board.filter(|&(_, object)| game.state[object].definition_id == key.0)
    };
    let graveyard_source = if followup == Some(ZoneType::Graveyard) {
        game.state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .iter()
            .copied()
            .find(|&object| is_card(object))
    } else {
        None
    };
    let in_graveyard = |key: &CoverageKey| {
        graveyard_source.is_some_and(|object| game.state[object].definition_id == key.0)
    };
    let wants_food = followup.is_some()
        && player
        && priority
        && active_needs().any(|need| {
            matches!(*need, Need::GainLife { face, timing }
                if on_board.is_some_and(|(_, object)| game.state[object].definition_id == face)
                    && timing.ready(game))
        });
    let aiming_cast = if choose_target && player && followup.is_some() {
        match &game.pending_choice {
            Some(PendingChoice::ChooseTargets { targeting, .. })
                if targeting.player == PlayerId(0)
                    && targeting.cast.profile == SpellProfile::Front =>
            {
                Some(targeting.object)
            }
            _ => None,
        }
    } else {
        None
    };
    let wants_exiler = |object| {
        keyed_needs().any(|(key, need)| {
            *need == Need::ExileGraveyard
                && source_for(key).is_some()
                && matches_prop(need, PlayerId(0), ZoneType::Battlefield, object)
        })
    };
    let life_lost = game.state.turn.history[1].life_lost;
    let waiting_for_burn = followup == Some(ZoneType::Hand)
        && priority
        && player
        && active_needs().any(|need| {
            matches!(need, Need::BurnOpponent(BurnTiming::BeforeEntry(min)) if life_lost < *min)
        });
    let burn_opponent = |object| {
        followup.is_some()
            && player
            && (priority || choose_target)
            && keyed_needs().any(|(key, need)| {
                let Need::BurnOpponent(timing) = *need else {
                    return false;
                };
                if !matches_prop(need, PlayerId(0), ZoneType::Hand, object) {
                    return false;
                }
                let source_ready = source_for(key).is_some();
                match timing {
                    BurnTiming::WithSource => source_ready,
                    BurnTiming::BeforeEntry(min) => on_board.is_none() && life_lost < min,
                    BurnTiming::BeforeEndStep(min) => {
                        source_ready
                            && life_lost < min
                            && game.state.turn.active_player == PlayerId(0)
                            && game.state.turn.current_step_kind() < StepKind::End
                    }
                    BurnTiming::NoncombatDamage => {
                        (source_ready || in_graveyard(key))
                            && game.state.turn.history[1].noncombat_damage_taken == 0
                    }
                }
            })
    };
    let aiming_burn = choose_target
        && matches!(&game.pending_choice, Some(PendingChoice::ChooseTargets { targeting, .. })
            if burn_opponent(targeting.object));
    let entry_source = if priority
        && player
        && followup.is_some()
        && active_needs().any(|need| matches!(need, Need::PermanentEntry { .. }))
    {
        if followup == Some(ZoneType::Graveyard) {
            graveyard_source
        } else {
            on_board.map(|(_, object)| object)
        }
    } else {
        None
    };
    let enters_for_source = |object: ObjectId, via_spell: bool| {
        entry_source.is_some_and(|source| {
            active_needs().any(|need| {
                matches!(need, Need::PermanentEntry { predicate, .. }
                    if (!via_spell || matches_prop(need, PlayerId(0), ZoneType::Hand, object))
                        && game.object_matches_predicate(object, predicate, Asker::Source(source)))
            })
        })
    };
    let host = on_board.and_then(|(permanent, _)| {
        game.state.permanents[permanent]
            .as_ref()?
            .attached_to?
            .object()
            .and_then(|object| game.state.permanent_of(object))
    });
    let targeting_host = player
        && choose_target
        && exercise_host
        && matches!(&game.pending_choice, Some(PendingChoice::ChooseTargets { targeting, .. })
            if is_card(targeting.object)
                && targeting.cast.spell(&game.state[targeting.object]).has_subtype("Aura"));
    let can_sacrifice_host = host_outlet.is_some()
        && host.is_some_and(|host| {
            game.state.permanents[host]
                .as_ref()
                .is_some_and(|row| row.controller == PlayerId(0))
        });
    let sacrifice_outlet = |permanent| {
        host_outlet.is_some_and(|need| {
            game.permanent_object(permanent).is_some_and(|object| {
                matches_prop(need, PlayerId(0), ZoneType::Battlefield, object)
            })
        })
    };
    let host_to_pay = host.filter(|_| {
        host_outlet.is_some()
            && player
            && game.paying().is_some_and(|(_, payment, component)| {
                matches!((&payment.operation, component), (Operation::Activation {
            source: ActivationSource::Permanent(outlet), ..
        }, CostComponent::Sacrifice(..)) if sacrifice_outlet(*outlet))
            })
    });
    let combat_source = host.or(on_board.map(|(permanent, _)| permanent));
    let animate_vehicle = followup.is_some()
        && needs(Need::AnimateVehicle)
        && on_board.is_some_and(|(source, _)| !game.characteristics(source).is_creature());
    let saddle_source = followup.is_some()
        && needs(Need::SaddleSource)
        && on_board.is_some_and(|(source, _)| {
            !game
                .effects_on(source)
                .any(|effect| effect.modification == Modification::Saddled)
        });
    let crew_with_source = if followup.is_some() && on_board.is_some() {
        active_needs().find_map(|need| match *need {
            Need::CrewWithSource { attack } => Some((need, attack)),
            _ => None,
        })
    } else {
        None
    };
    let crew_partner = crew_with_source.and_then(|(need, _)| {
        own_board.iter().find_map(|&permanent| {
            game.permanent_object(permanent)
                .filter(|&object| matches_prop(need, PlayerId(0), ZoneType::Battlefield, object))
                .map(|object| (permanent, object))
        })
    });
    let crewed_by_source = match (on_board, crew_partner) {
        (Some((_, source)), Some((_, vehicle))) => game.state.turn.crewed_by(source, vehicle),
        _ => false,
    };
    let attacking_source = if crew_with_source.is_some_and(|(_, attack)| attack) {
        crew_partner
            .filter(|_| crewed_by_source)
            .map(|(vehicle, _)| vehicle)
    } else {
        combat_source.filter(|_| !saddle_source)
    };
    let large_board = priority
        && player
        && own_board
            .iter()
            .filter(|&&permanent| {
                game.permanent_object(permanent)
                    .is_some_and(|object| game.state[object].types.is_land())
            })
            .count()
            >= 10;
    let waiting_for_night = priority
        && player
        && game.state.turn.day_night == Some(DayNight::Day)
        && on_board.is_some_and(|(_, object)| {
            pack.back_face_row(card).is_some_and(|(back, face)| {
                game.state[object].definition_id != back
                    && face.keywords.iter().any(|key| key == Keyword::Nightbound)
                    && active().any(|key| key.0 == back)
            })
        });
    let night_entry = followup == Some(ZoneType::Hand) && needs(Need::EnterAtNight);
    let wait_to_enter_at_night = night_entry
        && (!player
            || game.state.turn.active_player != PlayerId(0)
            || game.state.turn.day_night != Some(DayNight::Night));
    let upkeep_transform = if priority && followup.is_some() {
        on_board.and_then(|(_, source)| {
            active_needs().find(|need| {
                matches!(need, Need::UpkeepTransform { face, .. }
                    if game.state[source].definition_id == *face)
            })
        })
    } else {
        None
    };
    let cast_for_upkeep = upkeep_transform.filter(|need| {
        player
            && game.state.stack_objects.is_empty()
            && game
                .state
                .turn
                .casts_for(PlayerId(0), HistoryTurn::ThisTurn)
                .len()
                < need.props().count()
    });
    let reserve_upkeep_spell = |object| {
        followup.is_some()
            && active_needs().any(|need| {
                matches!(need, Need::UpkeepTransform { .. })
                    && matches_prop(need, PlayerId(0), ZoneType::Hand, object)
            })
    };
    let wants_main_face = active().any(|CoverageKey(face, kind, index)| match kind {
        AbilityKind::Adventure | AbilityKind::Omen => false,
        AbilityKind::Activated => {
            pack.definition(face).unwrap().activated_abilities[index].zone
                == ActivationZone::Battlefield
        }
        _ => true,
    });
    let wants_bonus_mana = active().any(|key| key.1 == AbilityKind::TriggeredMana);
    let wants_back = followup.is_some()
        && pack
            .back_face_row(card)
            .is_some_and(|(back, _)| active().any(|key| key.0 == back));
    let wants_fodder = followup == Some(ZoneType::Battlefield)
        && priority
        && player
        && keyed_needs().any(|(key, need)| *need == Need::Fodder && source_for(key).is_some());
    let wants_creature_deaths = player && {
        let deaths = game.state.turn.history[0].creatures_died;
        keyed_needs().any(|(key, need)| {
            matches!(need, Need::CreatureDeaths(count) if deaths < *count)
                && (followup == Some(ZoneType::Battlefield) || in_graveyard(key))
        })
    };
    let wants_inset = followup.is_some() && needs(Need::CastInset);
    // A tapped source or summoning-sick creature may need another untap.
    // Keep the targeted props, but save steps on unrelated spells and combat.
    let wants_mana = followup.is_some() && needs(Need::FloatMana);
    // Giant Growth is green and available to the opponent, or staged in hand
    // when the ability can trigger from the card owner's cast.
    let wants_chosen_color =
        followup.is_some() && active_needs().any(|need| matches!(need, Need::CastChosenColor(_)));
    let choose_entry_color = player
        && wants_chosen_color
        && game
            .state
            .suspended_decision
            .as_ref()
            .is_some_and(|suspended| {
                matches!(&suspended.decision, Decision::ChooseEntryValue { question, .. }
                if question.kind == EntryChoiceKind::Color && question.object.is_some_and(is_card))
            });
    let casts_chosen_color = |object| {
        wants_chosen_color
            && space.player.is_some_and(|caster| {
                active_needs().any(|need| {
                    matches!(need, Need::CastChosenColor(_))
                        && matches_prop(need, caster, ZoneType::Hand, object)
                })
            })
    };
    let wants_opposing_target = followup.is_some() && !player && needs(Need::OpposingTarget);
    let wants_opposing_cast = followup.is_some() && !player && needs(Need::OpposingCast);
    let granted_mana = |key: CoverageKey| {
        key.1 == AbilityKind::Static && wants(key) && wanted[&key].contains(&Need::FloatMana)
    };
    let wants_opposing_mana = !player && followup.is_some() && active().any(granted_mana);
    let loyalty_to_remove = if priority && followup.is_some() {
        space.player.and_then(|actor| {
            active_needs()
                .filter_map(|need| match *need {
                    Need::Planeswalker {
                        who,
                        use_walker: WalkerUse::Activate(min),
                    } if who.includes(PlayerId(0), actor) => Some(min),
                    _ => None,
                })
                .max()
        })
    } else {
        None
    };
    let damage_planeswalker =
        player && followup.is_some() && needs(Need::Cast(CastProp::DamagePlaneswalker));
    let walker_to_damage = |controller, object| {
        damage_planeswalker
            && active_needs().any(|need| {
                matches!(
                    need,
                    Need::Planeswalker {
                        use_walker: WalkerUse::Die,
                        ..
                    }
                ) && matches_prop(need, controller, ZoneType::Battlefield, object)
            })
    };
    let spending_loyalty = player
        && followup == Some(ZoneType::Battlefield)
        && matches!(&game.pending_choice, Some(PendingChoice::ActivationX { ability, permanent, .. })
            if ability.loyalty_cost() == Some(LoyaltyCost::MinusX)
                    && game.permanent_object(*permanent).is_some_and(is_card));
    let exploiting = player
        && followup.is_some()
        && needs(Need::Exploit)
        && game
            .state
            .suspended_decision
            .as_ref()
            .is_some_and(|suspended| {
                matches!(&suspended.decision, Decision::ChooseObject { effect, .. }
                if matches!(effect.as_ref(), Effect::Sacrifice { exploit: true, .. }))
            });
    let advance_turn = followup == Some(ZoneType::Battlefield)
        && active_needs().any(|need| match need {
            Need::BeforeChapter(_) => {
                on_board.is_some_and(|(_, object)| game.state[object].definition_id == card)
            }
            Need::AdvanceTurn
            | Need::Planeswalker {
                use_walker: WalkerUse::Activate(_),
                ..
            } => true,
            _ => false,
        });
    let protect_source =
        followup.is_some() && !player && !wants_opposing_target && !needs(Need::ExposeSource);
    let paying_sacrifice = matches!(&game.pending_choice, Some(PendingChoice::Pay { payment, .. })
        if matches!(payment.owed.first(), Some(CostComponent::Sacrifice(..))));
    let sacrifice_source = followup == Some(ZoneType::Battlefield)
        && player
        && paying_sacrifice
        && needs(Need::SacrificeSource);
    let preferred_spell = [
        (CastProp::DiscardSource, wants_discard),
        (CastProp::LifeBeforeEntry, needs_life_before_entry),
        (CastProp::DamagePlaneswalker, damage_planeswalker),
        (
            CastProp::TargetSource,
            wants_friendly_target && on_board.is_some(),
        ),
    ];
    let staged_cast_rank = |caster, object: ObjectId, profile| {
        followup?;
        keyed_needs()
            .filter_map(|(key, need)| {
                if !matches_prop(need, caster, ZoneType::Hand, object) {
                    return None;
                }
                let source = || source_for(key);
                let ready = match *need {
                    Need::TargetedCast(_) | Need::CharacteristicCast(_)
                        if profile == SpellProfile::Front =>
                    {
                        source().is_some()
                    }
                    Need::LibraryEvent { event, .. } => {
                        (source().is_some() || in_graveyard(key)) && event.ready(game, caster)
                    }
                    Need::TimedCast(window) => {
                        source().is_some_and(|(permanent, _)| match window {
                            CastWindow::SourceAttacking => game.state.permanents[permanent]
                                .as_ref()
                                .is_some_and(|source| source.attacking),
                            CastWindow::OpponentsTurn => game.state.turn.active_player != caster,
                        })
                    }
                    Need::CastFromExile => {
                        source().is_some()
                            && matches!(
                                (profile, game.state.zones.zone_of(object)),
                                (SpellProfile::Adventure, Some(ZoneType::Hand))
                                    | (SpellProfile::Front, Some(ZoneType::Exile))
                            )
                    }
                    _ => return None,
                };
                Some(if ready { 5 } else { -1 })
            })
            .max()
    };
    let score = |action: &Action| {
        if (waiting_for_stack
            || waiting_for_night
            || wait_to_enter_at_night
            || upkeep_transform.is_some())
            && matches!(action, Action::PassPriority { .. })
        {
            return 9;
        }
        if cast_for_upkeep.is_some_and(|need| {
            matches!(*action, Action::CastSpell { object, .. }
                if matches_prop(need, PlayerId(0), ZoneType::Hand, object))
        }) {
            return 10;
        }
        if player
            && matches!(*action, Action::CastSpell { object, .. } if is_card(object))
            && (wants_discard
                || needs_life_before_entry
                || waiting_for_burn
                || (raid
                    && on_board.is_none()
                    && game.state.turn.current_step_kind() == StepKind::Main))
        {
            return -2;
        }
        if player
            && wants_back
            && matches!(*action,
                Action::CastSpell { object, profile: SpellProfile::BackFace, .. }
                | Action::PlayLand { object, profile: SpellProfile::BackFace, .. } if is_card(object)
            )
        {
            return 8;
        }
        let inset = matches!(
            action,
            Action::CastSpell {
                profile: SpellProfile::Adventure | SpellProfile::Omen,
                ..
            }
        );
        if player && (!inset || !wants_main_face) && game.coverage_offer_matches(action, wants) {
            return 8;
        }
        if let Action::ActivateAbility {
            permanent,
            ability_index,
            ..
        } = *action
        {
            if player && followup.is_some() && game.state.stack_objects.is_empty() {
                if can_sacrifice_host && sacrifice_outlet(permanent) {
                    return 7;
                }
                if wants_food
                    && game.permanent_object(permanent).is_some_and(|object| {
                        pack.definition(game.state[object].definition_id)
                            .is_some_and(|row| row.key == FOOD_TOKEN)
                    })
                {
                    return 7;
                }
                if game.permanent_object(permanent).is_some_and(wants_exiler) {
                    return 7;
                }
                let own_cost = if on_board.is_some_and(|(source, _)| source == permanent) {
                    if animate_vehicle {
                        Some(Toward::Crew)
                    } else if saddle_source {
                        Some(Toward::Saddle)
                    } else {
                        None
                    }
                } else if crew_partner.is_some_and(|(vehicle, _)| vehicle == permanent)
                    && !crewed_by_source
                    && on_board.is_some_and(|(source, _)| {
                        game.state.permanents[source]
                            .as_ref()
                            .is_some_and(|row| !row.tapped)
                            && game.characteristics(source).is_creature()
                    })
                {
                    Some(Toward::Crew)
                } else {
                    None
                };
                if let Some(toward) = own_cost {
                    if game.characteristics(permanent).activated_abilities[ability_index]
                        .tap_power()
                        .is_some_and(|(_, cost)| cost == toward)
                    {
                        return 7;
                    }
                }
            }
        }
        if player
            && matches!(action, Action::ActivateAbility { .. })
            && game.coverage_offer_matches(action, reaches_with)
        {
            return 7;
        }
        if wants_opposing_mana
            && matches!(action, Action::ActivateAbility { .. })
            && game.coverage_offer_matches(action, granted_mana)
        {
            return 8;
        }
        if let Action::CastSpell {
            player,
            object,
            profile,
            ..
        } = *action
        {
            if let Some(rank) = staged_cast_rank(player, object, profile) {
                return rank;
            }
        }
        match *action {
            Action::ChooseTarget { target, .. }
                if aiming_cast.is_some_and(|object| {
                    keyed_needs().any(|(key, need)| {
                        matches!(*need, Need::TargetedCast(aim)
                        if matches_prop(need, PlayerId(0), ZoneType::Hand, object)
                        && source_for(key).is_some_and(|(permanent, _)| {
                            aim.matches(game, permanent, target)
                        }))
                    })
                }) =>
            {
                7
            }
            Action::ChooseMode { mode, .. } if spending_loyalty => {
                // Choose the smallest positive X to exercise the effect
                // without spending loyalty reserved for another ability.
                if mode == 0 {
                    i32::MIN
                } else {
                    -(mode as i32)
                }
            }
            Action::ChooseMode { mode, .. }
                if choose_entry_color && Color::COLORS.get(mode) == Some(&Color::Green) =>
            {
                5
            }
            Action::CastSpell { object, .. } if casts_chosen_color(object) => {
                if on_board.is_some() {
                    5
                } else {
                    -1
                }
            }
            Action::TapForMana { permanent, .. } if player && wants_bonus_mana => {
                let view = game.characteristics(permanent);
                i32::from(view.types.is_land() && view.types.is_creature()) * 3
            }
            Action::PlayLand { object, .. }
            | Action::CastSpell { object, .. }
            | Action::Foretell { object, .. }
            | Action::TurnFaceUp { object, .. }
                if player && is_card(object) =>
            {
                if wants_inset && !inset {
                    -2
                } else if inset {
                    4
                } else {
                    6
                }
            }
            Action::CastSpell { object, .. } if burn_opponent(object) => 6,
            Action::CastSpell { object, .. }
                if player
                    && preferred_spell.iter().any(|(prop, wanted)| {
                        *wanted
                            && matches_prop(&Need::Cast(*prop), PlayerId(0), ZoneType::Hand, object)
                    }) =>
            {
                5
            }
            Action::CastSpell {
                object,
                profile: SpellProfile::Front,
                ..
            } if enters_for_source(object, true) => 5,
            Action::CastSpell { object, .. }
                if player && SUPPORT_SPELLS.contains(&game.state[object].name.as_str()) =>
            {
                if !wants_mana
                    && !advance_turn
                    && !exercise_host
                    && (on_board.is_some() || followup == Some(ZoneType::Graveyard))
                {
                    3
                } else {
                    -1
                }
            }
            Action::CastSpell { object, .. }
                if !player
                    && wants_opposing_target
                    && OPPONENT_INTERACTION.contains(&game.state[object].name.as_str()) =>
            {
                match (combat_source, game.state[object].name.as_str()) {
                    (Some(target), FRIENDLY_TARGET_SPELL)
                        if game.characteristics(target).types.is_creature() =>
                    {
                        5
                    }
                    (Some(_), _) => 4,
                    (None, _) => -1,
                }
            }
            Action::CastSpell { .. }
                if !player
                    && (followup == Some(ZoneType::Battlefield) || wants_mana || exercise_host)
                    && protect_source
                    && !wants_opposing_cast =>
            {
                -1
            }
            Action::CastSpell { .. } if wants_opposing_cast && on_board.is_none() => -1,
            Action::CastSpell { .. } if !player => 3,
            Action::ActivateAbility {
                permanent,
                ability_index,
                ..
            } if let Some(min) = loyalty_to_remove => {
                match game.characteristics(permanent).activated_abilities[ability_index]
                    .loyalty_cost()
                {
                    Some(LoyaltyCost::Fixed(cost)) if min == 0 && cost >= 0 => 5,
                    Some(LoyaltyCost::Fixed(cost)) if -i32::from(cost) >= min => 4,
                    _ => 0,
                }
            }
            Action::ActivateAbility { permanent, .. } if wants_fodder || wants_creature_deaths => {
                let Some(object) = game.permanent_object(permanent) else {
                    return 0;
                };
                let row = &game.state[object];
                if (row.name == SACRIFICE_OUTLET && !animate_vehicle)
                    || (wants_fodder
                        && pack
                            .definition(row.definition_id)
                            .is_some_and(|row| SUPPORT_TOKENS.contains(&row.key)))
                {
                    4
                } else {
                    0
                }
            }
            Action::ActivateAbility { permanent, .. }
                if priority
                    && !player
                    && game
                        .permanent_object(permanent)
                        .is_some_and(|object| game.state[object].name == "Waterbending Scroll") =>
            {
                -1
            }
            Action::PlayLand { object, .. } if enters_for_source(object, false) => 4,
            Action::PlayLand { object, .. }
                if large_board && BASIC_LANDS.contains(&game.state[object].name.as_str()) =>
            {
                -1
            }
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            } if aiming_burn => 6,
            Action::ChooseTarget {
                player,
                target: Target::Permanent(permanent),
            } => {
                let Some(object) = game.permanent_object(permanent) else {
                    return 0;
                };
                let controller = game.state.permanents[permanent]
                    .as_ref()
                    .unwrap()
                    .controller;
                if walker_to_damage(controller, object) {
                    5
                } else if targeting_host
                    && controller == player
                    && game.characteristics(permanent).is_creature()
                {
                    4 + i32::from(attack_with_host && game.characteristics(permanent).power > 2)
                } else if controller == player && sacrifices_target(game, object) {
                    -2
                } else if player == PlayerId(0)
                    && wants_friendly_target
                    && combat_source == Some(permanent)
                {
                    3
                } else if player != PlayerId(0)
                    && (is_card(object) || (wants_opposing_target && host == Some(permanent)))
                {
                    if protect_source {
                        -1
                    } else {
                        3
                    }
                } else {
                    0
                }
            }
            Action::SelectCard { object, .. }
                if crew_partner.is_some_and(|(vehicle, _)| paying_crew == Some(vehicle))
                    && on_board.is_some_and(|(_, source)| object == source) =>
            {
                6
            }
            Action::SelectCard { object, .. }
                if space.kind == ActionSpaceKind::Discard
                    && ((night_entry && is_card(object)) || reserve_upkeep_spell(object)) =>
            {
                -2
            }
            Action::SelectCard { object, .. }
                if wants_discard && space.kind == ActionSpaceKind::Discard && is_card(object) =>
            {
                5
            }
            Action::SelectCard { object, .. }
                if wants_creature_deaths
                    && paying_sacrifice
                    && pack
                        .definition(game.state[object].definition_id)
                        .is_some_and(|row| row.key == SACRIFICE_CREATURE) =>
            {
                6
            }
            Action::SelectCard { object, .. } if sacrifice_source && is_card(object) => 5,
            Action::SelectCard { object, .. }
                if host_to_pay
                    .is_some_and(|host| game.state.permanent_of(object) == Some(host)) =>
            {
                6
            }
            Action::SelectCard { object, .. } if exploiting && !is_card(object) => 3,
            Action::Decline { .. } if exploiting => -1,
            Action::PayCost { .. } => 2,
            Action::DeclareAttacker {
                attack: Some(_), ..
            } if night_entry => -1,
            Action::DeclareAttacker {
                attack: Some(_), ..
            } if !player && defending => 3,
            Action::DeclareAttacker {
                attack: Some(_), ..
            } if player && raid => 3,
            Action::DeclareBlocker {
                blocker,
                attacker: Some(_),
                ..
            } if player && defending && combat_source == Some(blocker) => 3,
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } if player && combat => {
                if let Some(tested) = attacking_source {
                    if tested == permanent
                        || (training
                            && game.characteristics(permanent).power
                                > game.characteristics(tested).power)
                    {
                        return 3;
                    }
                }
                if attack_with_host {
                    -1
                } else {
                    0
                }
            }
            Action::DeclareBlocker {
                attacker: Some(attacker),
                ..
            } if !player && (raid || (combat && attacking_source == Some(attacker))) => -1,
            Action::DeclareAttacker {
                attack: Some(_), ..
            }
            | Action::DeclareBlocker {
                attacker: Some(_), ..
            } if attack_with_host => -1,
            Action::DeclareAttacker {
                attack: Some(_), ..
            }
            | Action::DeclareBlocker {
                attacker: Some(_), ..
            } if (followup == Some(ZoneType::Battlefield) || wants_mana)
                && !combat
                && !defending =>
            {
                -1
            }
            Action::PassPriority { player }
                if followup == Some(ZoneType::Battlefield)
                    || exercise_host
                    || !game.mana_float_mode(player).is_off() =>
            {
                1
            }
            _ => 0,
        }
    };
    // Reservoir sampling keeps tie-breaking seeded without allocating per decision.
    let (mut best, mut selected, mut tied) = (i32::MIN, 0, 0);
    for (index, action) in space.actions.iter().enumerate() {
        let rank = score(action);
        if rank > best {
            (best, selected, tied) = (rank, index, 1);
        } else if rank == best {
            tied += 1;
            if rng.gen_range(0..tied) == 0 {
                selected = index;
            }
        }
    }
    Some(selected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Resolved,
    StackedNeverResolved,
    NeverReached,
    Applied,
    NeverApplied,
    Listed,
}

#[derive(Serialize)]
struct AbilityRow {
    kind: AbilityKind,
    printed_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    counts: Option<AbilityCounts>,
    status: Status,
}

#[derive(Serialize)]
struct CardRow<'a> {
    definition: &'a str,
    face: Face,
    name: &'a str,
    abilities: Vec<AbilityRow>,
}

fn definition_counts(
    counts: &BTreeMap<CoverageKey, AbilityCounts>,
    id: CardDefId,
) -> impl Iterator<Item = (&CoverageKey, &AbilityCounts)> {
    counts.range(
        CoverageKey(id, AbilityKind::Spell, 0)..=CoverageKey(id, AbilityKind::Keyword, usize::MAX),
    )
}

fn printed_abilities(id: CardDefId) -> impl Iterator<Item = (CoverageKey, AbilityRating)> {
    let card = default_content_pack().definition(id).unwrap();
    let inset = match &card.inset {
        Some(InsetSpell::Adventure(_)) => Some(AbilityKind::Adventure),
        Some(InsetSpell::Omen(_)) => Some(AbilityKind::Omen),
        Some(InsetSpell::Prepared(_)) => Some(AbilityKind::Prepared),
        _ => None,
    };
    std::iter::once((AbilityKind::Spell, usize::from(has_spell_program(card))))
        .chain(inset.map(|kind| (kind, 1)))
        .chain([
            (AbilityKind::Activated, card.activated_abilities.len()),
            (
                AbilityKind::Triggered,
                card.abilities.len() - keyword_trigger_slots(card).count(),
            ),
            (AbilityKind::Mana, card.mana_abilities.len()),
            (
                AbilityKind::TriggeredMana,
                card.triggered_mana_abilities.len(),
            ),
            (AbilityKind::Replacement, card.replacement_effects.len()),
            (AbilityKind::Static, card.statics.len()),
            (AbilityKind::Keyword, card.keywords.iter().count()),
        ])
        .flat_map(move |(kind, slots)| {
            (0..slots).map(move |index| {
                let rating = match kind {
                    AbilityKind::Keyword => AbilityRating::Listed,
                    AbilityKind::Replacement => AbilityRating::Application,
                    AbilityKind::Static => card.statics[index].coverage_rating(),
                    _ => AbilityRating::Resolution,
                };
                (CoverageKey(id, kind, index), rating)
            })
        })
}

fn card_row<'a>(
    definition: &'a Definition,
    counts: &BTreeMap<CoverageKey, AbilityCounts>,
) -> Result<CardRow<'a>, String> {
    let abilities: Vec<_> = printed_abilities(definition.id)
        .map(|(key, rating)| {
            let count = counts.get(&key).copied().unwrap_or_default();
            let status = match rating {
                AbilityRating::Listed => Status::Listed,
                AbilityRating::Application if count.applied > 0 => Status::Applied,
                AbilityRating::Application => Status::NeverApplied,
                AbilityRating::Resolution if count.resolved > 0 => Status::Resolved,
                AbilityRating::Resolution if count.stacked > 0 => Status::StackedNeverResolved,
                AbilityRating::Resolution => Status::NeverReached,
            };
            AbilityRow {
                kind: key.1,
                printed_index: key.2,
                counts: (status != Status::Listed).then_some(count),
                status,
            }
        })
        .collect();
    if let Some((CoverageKey(_, kind, index), _)) =
        definition_counts(counts, definition.id).find(|(CoverageKey(_, kind, index), _)| {
            !abilities
                .iter()
                .any(|row| row.kind == *kind && row.printed_index == *index && row.counts.is_some())
        })
    {
        return Err(format!(
            "coverage count has no rated printed row: ({}, {:?}, {kind:?}, {index})",
            definition.key, definition.face
        ));
    }
    Ok(CardRow {
        definition: definition.key,
        face: definition.face,
        name: definition.name,
        abilities,
    })
}

#[derive(Default, Serialize)]
struct Misses<'a> {
    count: usize,
    sample_cards: Vec<&'a str>,
}

fn rank_misses<'a>(cards: &[CardRow<'a>], status: Status) -> Vec<(AbilityKind, Misses<'a>)> {
    let mut misses: BTreeMap<_, Misses<'_>> = BTreeMap::new();
    for card in cards {
        for ability in card
            .abilities
            .iter()
            .filter(|ability| ability.status == status)
        {
            let entry = misses.entry(ability.kind).or_default();
            entry.count += 1;
            if entry.sample_cards.len() < 5 && !entry.sample_cards.contains(&card.name) {
                entry.sample_cards.push(card.name);
            }
        }
    }
    let mut ranked = misses.into_iter().collect::<Vec<_>>();
    ranked.sort_by_key(|(kind, misses)| (std::cmp::Reverse(misses.count), *kind));
    ranked
}

#[derive(Serialize)]
struct Failure<'a> {
    error: &'a str,
    receipt: &'a Path,
}

#[derive(Serialize)]
struct Report<'a> {
    schema_version: u32,
    content_digest: String,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    cases: usize,
    commands: usize,
    elapsed_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    stopped_at: Option<&'a str>,
    not_run: Vec<&'a str>,
    totals: BTreeMap<AbilityKind, BTreeMap<Status, usize>>,
    cards: Vec<CardRow<'a>>,
    never_reached_by_kind: Vec<(AbilityKind, Misses<'a>)>,
    stacked_never_resolved_by_kind: Vec<(AbilityKind, Misses<'a>)>,
    failures: Vec<Failure<'a>>,
}

#[derive(Debug)]
pub struct CoverageSummary {
    pub cases: usize,
    pub commands: usize,
    pub definitions: usize,
    pub abilities: usize,
    pub resolved: usize,
    pub stacked_never_resolved: usize,
    pub never_reached: usize,
    pub applied: usize,
    pub never_applied: usize,
    pub failures: usize,
}

impl std::fmt::Display for CoverageSummary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "coverage: {} definitions, {} abilities (resolved {}/{} rated, {} stacked_never_resolved, {} never_reached; {} applied, {} never_applied), {} failures",
            self.definitions,
            self.abilities,
            self.resolved,
            self.resolved + self.stacked_never_resolved + self.never_reached,
            self.stacked_never_resolved,
            self.never_reached,
            self.applied,
            self.never_applied,
            self.failures,
        )
    }
}

struct Sweep<'a> {
    definitions: Vec<Definition>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &'a Path,
    failure_directory: &'a Path,
    began: Instant,
    counts: BTreeMap<CoverageKey, AbilityCounts>,
    failures: BTreeMap<String, (usize, PathBuf)>,
    completed: BTreeSet<CardDefId>,
    commands: usize,
}

impl Sweep<'_> {
    fn retain_failure(&mut self, receipt: FailureReceipt, label: &str) -> Result<(), String> {
        let length = receipt.action_tape.len();
        if self
            .failures
            .get(&receipt.error)
            .is_none_or(|(previous, _)| length < *previous)
        {
            let path = receipt.persist(self.failure_directory, label)?;
            if let Some((_, previous)) = self.failures.insert(receipt.error, (length, path)) {
                std::fs::remove_file(&previous)
                    .map_err(|error| format!("{}: {error}", previous.display()))?;
            }
        }
        Ok(())
    }

    fn write_report(
        &self,
        stopped: Option<(&str, &FailureReceipt)>,
    ) -> Result<CoverageSummary, String> {
        let timeout_receipt = stopped
            .map(|(key, receipt)| receipt.persist(self.failure_directory, key))
            .transpose();
        let stopped_at = stopped.map(|(key, _)| key);
        let not_run = stopped_at.map_or_else(Vec::new, |key| {
            self.definitions
                .iter()
                .filter(|definition| definition.face == Face::Front)
                .skip_while(|definition| definition.key != key)
                .skip(1)
                .map(|definition| definition.key)
                .collect()
        });
        let cards = self
            .definitions
            .iter()
            .filter(|definition| {
                stopped.is_none()
                    || self.completed.contains(&definition.front)
                    || (definition.face == Face::Meld
                        && definition_counts(&self.counts, definition.id)
                            .next()
                            .is_some())
            })
            .map(|definition| card_row(definition, &self.counts))
            .collect::<Result<Vec<_>, _>>()?;
        let mut totals: BTreeMap<_, BTreeMap<_, usize>> = BTreeMap::new();
        for ability in cards.iter().flat_map(|card| &card.abilities) {
            *totals
                .entry(ability.kind)
                .or_default()
                .entry(ability.status)
                .or_default() += 1;
        }
        let status = |key| totals.values().filter_map(|row| row.get(&key)).sum();
        let mut summary = CoverageSummary {
            cases: self.completed.len(),
            commands: self.commands,
            definitions: cards.len(),
            abilities: totals.values().flat_map(|row| row.values()).sum(),
            resolved: status(Status::Resolved),
            stacked_never_resolved: status(Status::StackedNeverResolved),
            never_reached: status(Status::NeverReached),
            applied: status(Status::Applied),
            never_applied: status(Status::NeverApplied),
            failures: self.failures.len(),
        };
        let mut failures = self
            .failures
            .iter()
            .map(|(error, (_, receipt))| Failure { error, receipt })
            .collect::<Vec<_>>();
        if let (Some((_, receipt)), Ok(Some(path))) = (stopped, &timeout_receipt) {
            failures.push(Failure {
                error: &receipt.error,
                receipt: path,
            });
            summary.failures += 1;
        }
        let report = Report {
            schema_version: 2,
            content_digest: default_content_pack().content_digest(),
            seed: self.seed,
            max_commands: self.max_commands,
            case_timeout_ms: self.case_timeout_ms,
            cases: summary.cases,
            commands: summary.commands,
            elapsed_ms: self.began.elapsed().as_millis(),
            stopped_at,
            not_run,
            totals,
            never_reached_by_kind: rank_misses(&cards, Status::NeverReached),
            stacked_never_resolved_by_kind: rank_misses(&cards, Status::StackedNeverResolved),
            cards,
            failures,
        };
        atomic_write_json(self.report_path, &report)?;
        if let Some((_, receipt)) = stopped {
            let path = timeout_receipt?.expect("a timeout writes a receipt");
            println!("{summary}");
            return Err(format!(
                "{}; replay {}; partial report {}",
                receipt.error,
                path.display(),
                self.report_path.display()
            ));
        }
        Ok(summary)
    }
}

fn card_seed_key(key: &str) -> u64 {
    // FNV-1a with fixed constants so scope, process and platform cannot change a case.
    key.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn solo_salt(CoverageKey(face, kind, index): CoverageKey) -> u64 {
    // CardDefId depends on catalog registration order. The face's registered
    // name identifies it without tying the rolls to unrelated catalog edits.
    let name = default_content_pack()
        .definition(face)
        .unwrap()
        .registry_name();
    card_seed_key(&format!("coverage-solo:{name}:{kind:?}:{index}"))
}

pub fn coverage(
    scope: CoverageScope<'_>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &Path,
    failure_directory: &Path,
) -> Result<CoverageSummary, String> {
    coverage_with(
        scope,
        seed,
        max_commands,
        case_timeout_ms,
        report_path,
        failure_directory,
        case_clock,
        || {},
    )
}

fn coverage_with(
    scope: CoverageScope<'_>,
    seed: u64,
    max_commands: usize,
    case_timeout_ms: u64,
    report_path: &Path,
    failure_directory: &Path,
    clock: impl Fn() -> std::time::Duration + Sync,
    mut after_step: impl FnMut(),
) -> Result<CoverageSummary, String> {
    if !(1..=2_000).contains(&max_commands) || case_timeout_ms == 0 {
        return Err(
            "coverage requires max_commands in 1..=2000 and a positive case timeout".into(),
        );
    }
    let mut sweep = Sweep {
        definitions: inventory(scope)?,
        seed,
        max_commands,
        case_timeout_ms,
        report_path,
        failure_directory,
        began: Instant::now(),
        counts: BTreeMap::new(),
        failures: BTreeMap::new(),
        completed: BTreeSet::new(),
        commands: 0,
    };
    let pack = default_content_pack();
    for index in 0..sweep.definitions.len() {
        let definition = &sweep.definitions[index];
        if definition.face != Face::Front {
            continue;
        }
        let (id, key) = (definition.id, definition.key);
        let back = pack.back_face_row(id).map(|(face, _)| face);
        let meld = pack
            .definition(id)
            .unwrap()
            .abilities
            .iter()
            .filter_map(|ability| meld_result(ability.trigger_rule().program.all_effects()));
        let requirements: BTreeMap<_, _> = std::iter::once(id)
            .chain(back)
            .chain(meld)
            .flat_map(printed_abilities)
            .filter(|(key, rating)| {
                *rating == AbilityRating::Resolution
                    && sweep
                        .counts
                        .get(key)
                        .is_none_or(|count| count.resolved == 0)
            })
            .map(|(key, _)| (key, needs(id, key)))
            .collect();
        let mut wanted: Exercise<'_> = requirements
            .iter()
            .map(|(&key, needs)| (key, needs.as_slice()))
            .collect();
        let attempts = [
            Attempt::First,
            Attempt::Shared(Followup::From(ZoneType::Battlefield), 0xc8d2_487a_5b56_cb29),
            Attempt::Shared(Followup::From(ZoneType::Graveyard), 0x8332_59ff_6187_c9f1),
            Attempt::Shared(Followup::From(ZoneType::Hand), 0xd1a9_96aa_45ab_201d),
            Attempt::Shared(Followup::Inset, 0x3f51_7eab_bae6_f80f),
        ]
        .into_iter()
        .chain(requirements.keys().copied().map(Attempt::Solo));
        let seed_key = card_seed_key(key);
        for attempt in attempts {
            if !matches!(attempt, Attempt::First) && (max_commands < 2 || wanted.is_empty()) {
                break;
            }
            let followup_targets;
            let (origin, salt, targets) = match attempt {
                Attempt::First => (None, 0, &wanted),
                Attempt::Shared(followup, salt) => {
                    followup_targets = wanted
                        .iter()
                        .filter(|&(&key, needs)| Followup::for_ability(id, key, needs) == followup)
                        .map(|(&key, &needs)| (key, needs))
                        .collect::<Exercise<'_>>();
                    if followup_targets.is_empty() {
                        continue;
                    }
                    (Some(followup.origin()), salt, &followup_targets)
                }
                Attempt::Solo(ability) => {
                    // Earlier attempts may have resolved this ability along
                    // the way. Only stage and steer for the one still wanted.
                    let Some(&needs) = wanted.get(&ability) else {
                        continue;
                    };
                    followup_targets = Exercise::from([(ability, needs)]);
                    let origin = Followup::for_ability(id, ability, needs).origin();
                    (Some(origin), solo_salt(ability), &followup_targets)
                }
            };
            // The same walker can activate only once per turn. Two
            // round trips through priority can take more than half the cap.
            let needs_extra_turns = origin == Some(ZoneType::Battlefield)
                && (targets
                    .values()
                    .flat_map(|needs| *needs)
                    .filter(|need| matches!(need, Need::SpendLoyalty(_)))
                    .nth(2)
                    .is_some()
                    // A Saga returns transformed during a later main phase.
                    // Its new creature may need an untap before it can tap or attack.
                    || targets.iter().any(|(key, needs)| {
                        key.0 != id
                            && needs.iter().any(|need| matches!(need, Need::BeforeChapter(_)))
                    }));
            let case = Case::new(
                start_for(id, origin.map(|zone| (zone, targets))),
                seed,
                seed_key ^ salt,
                if matches!(attempt, Attempt::Shared(..)) && !needs_extra_turns {
                    max_commands / 2
                } else {
                    max_commands
                },
                case_timeout_ms,
                false,
            );
            let outcome = run_case(
                case,
                Actions::Choose(&mut |game, space, rng| {
                    choose(game, space, rng, id, targets, origin)
                }),
                &clock,
                |receipt, _| {
                    sweep
                        .write_report(Some((key, receipt)))
                        .map(|_| String::new())
                },
                |_| after_step(),
            );
            sweep.commands += outcome.commands;
            for (ability, count) in outcome.counts {
                // A fixture card can act in other cards' games. Its own row must
                // read the same in every scope. Meld results have no game of their own.
                if pack.card_of_face(ability.0) == id
                    || pack
                        .row(ability.0)
                        .is_some_and(|row| row.kind == DefinitionKind::MeldResult)
                {
                    sweep.counts.entry(ability).or_default().accumulate(count);
                    if count.resolved > 0 {
                        wanted.remove(&ability);
                    }
                }
            }
            if let Some(receipt) = outcome.failure {
                sweep.retain_failure(receipt, key)?;
                break;
            }
        }
        sweep.completed.insert(id);
    }
    sweep.write_report(None)
}

#[cfg(test)]
mod tests {
    use super::super::bounded::{replay_failure_with, Execution, DEFAULT_CASE_TIMEOUT_MS};
    use super::*;
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::Duration,
    };

    #[test]
    fn first_game_start_keeps_its_serialized_fixture() {
        let pack = default_content_pack();
        for (card, before) in [
            ("Lightning Bolt", 0x9597_0c4a_cd1a_e55a),
            ("Three Tree Mascot", 0xadef_c1a1_5ba9_3f8d),
            ("Plains", 0x9250_b9de_ac38_679b),
        ] {
            let id = pack.definition_id(card).unwrap();
            let json = serde_json::to_string(&start_for(id, None)).unwrap();
            assert_eq!(card_seed_key(&json), before, "{card}");
        }
    }

    #[test]
    fn followup_stages_shared_props_once_per_seat() {
        let front = default_content_pack()
            .definition_id("Drake Hatcher")
            .unwrap();
        let needs = [
            Need::LibraryEvent {
                who: Actor::AnyPlayer,
                event: LibraryEvent::Scry,
            },
            Need::TimedCast(CastWindow::OpponentsTurn),
        ];
        let wanted = Exercise::from([(
            CoverageKey(front, AbilityKind::Triggered, 0),
            needs.as_slice(),
        )]);
        let start = start_for(front, Some((ZoneType::Battlefield, &wanted)));
        let seats: Vec<_> = start
            .edits
            .iter()
            .filter_map(|edit| match edit {
                GameStateEdit::MoveCard {
                    player,
                    name,
                    to: CardDestination::Hand,
                    ..
                } if name == "Opt" => Some(*player),
                _ => None,
            })
            .collect();
        assert_eq!(seats, [0, 1]);
    }

    #[test]
    fn followup_starts_resolve_the_programs_that_require_their_origin() {
        use AbilityKind::{Activated, Spell, Static, Triggered};
        use ZoneType::{Battlefield, Graveyard, Hand};

        let pack = default_content_pack();
        for (card, is_back, kind, index, origin) in [
            ("Vivien Reid", false, Activated, 2, Battlefield),
            ("Felidar Sovereign", false, Triggered, 0, Battlefield),
            ("Faithbound Judge", true, Triggered, 0, Graveyard),
            ("Esper Origins", true, Triggered, 0, Graveyard),
            ("Darklight Phoenix", false, Triggered, 0, Graveyard),
            ("Grim Repriser", false, Activated, 0, Graveyard),
            ("Proctor of Potential", false, Activated, 0, Graveyard),
            ("Falkenrath Forebear", false, Activated, 0, Graveyard),
            ("Counterspell", false, Spell, 0, Hand),
            ("Mossborn Hydra", false, Triggered, 0, Battlefield),
            ("Drake Hatcher", false, Triggered, 1, Battlefield),
            ("Gran-Gran", false, Triggered, 0, Battlefield),
            ("Midnight Reaper", false, Triggered, 0, Battlefield),
            ("Homunculus Horde", false, Triggered, 0, Battlefield),
            ("Bloodthirsty Conqueror", false, Triggered, 0, Battlefield),
            ("Niv-Mizzet, Visionary", false, Triggered, 0, Battlefield),
            ("Master of Barbs", false, Triggered, 0, Battlefield),
            ("Bloodtithe Collector", false, Triggered, 0, Hand),
            ("Stromkirk Bloodthief", false, Triggered, 0, Battlefield),
            ("Mischievous Mystic", false, Triggered, 0, Battlefield),
            (
                "The Unagi of Kyoshi Island",
                false,
                Triggered,
                0,
                Battlefield,
            ),
            (
                "Proft, Consulting Detective",
                false,
                Triggered,
                0,
                Battlefield,
            ),
            ("Wan Shi Tong, Librarian", false, Triggered, 1, Battlefield),
            ("Koma, World-Eater", false, Static, 1, Hand),
            ("Gorehorn Raider", false, Triggered, 0, Hand),
            ("Edgar's Awakening", false, Triggered, 0, Hand),
            ("Stormchaser Drake", false, Triggered, 0, Battlefield),
            ("Courier Bat", false, Triggered, 0, Hand),
            ("Unflinching Hortimancer", false, Triggered, 0, Battlefield),
            ("Panicked Bystander", false, Triggered, 1, Battlefield),
            ("Panicked Bystander", true, Activated, 0, Battlefield),
            ("Panicked Bystander", true, Triggered, 0, Battlefield),
            ("Restless Bloodseeker", false, Activated, 0, Battlefield),
            ("Restless Bloodseeker", true, Triggered, 0, Battlefield),
            ("Freya Crescent", false, Activated, 0, Battlefield),
            ("Capital City", false, Activated, 0, Battlefield),
            ("Gideon's Memorial", false, Activated, 0, Battlefield),
            ("Heraldic Banner", false, Activated, 0, Hand),
            ("Crossroads Village", false, Activated, 0, Hand),
            ("Quirion Elves", false, Activated, 1, Hand),
            ("Paradise Plume", false, Triggered, 0, Hand),
            ("Honest Work", false, Static, 1, Hand),
            ("Imprisoned in the Moon", false, Static, 0, Hand),
            ("Zhao, the Moon Slayer", false, Static, 1, Battlefield),
        ] {
            let id = pack.definition_id(card).unwrap();
            let face = if is_back {
                pack.back_face_row(id).unwrap().0
            } else {
                id
            };
            let key = CoverageKey(face, kind, index);
            let needs = needs(id, key);
            assert_eq!(followup_origin(id, key, &needs), origin, "{card}");
            let wanted = Exercise::from([(key, needs.as_slice())]);
            let start = start_for(id, Some((origin, &wanted)));
            let outcome = run_case(
                Case::new(
                    start,
                    24301,
                    card_seed_key(card),
                    64,
                    DEFAULT_CASE_TIMEOUT_MS,
                    false,
                ),
                Actions::Choose(&mut |game, space, rng| {
                    choose(game, space, rng, id, &wanted, Some(origin))
                }),
                case_clock,
                |_, _| Err("unexpected timeout".into()),
                |_| {},
            );
            assert!(outcome.failure.is_none(), "{card}: {:?}", outcome.failure);
            assert!(
                outcome
                    .counts
                    .get(&key)
                    .is_some_and(|count| count.resolved > 0),
                "{card}: {:?}",
                outcome.counts.get(&key),
            );
        }
    }

    #[test]
    fn saga_stages_before_the_transform_or_the_earliest_wanted_chapter() {
        let pack = default_content_pack();
        let front = pack.definition_id("The Legend of Kuruk").unwrap();
        let back = pack.back_face_row(front).unwrap().0;
        let chapter_one = CoverageKey(front, AbilityKind::Triggered, 0);
        let spirit = CoverageKey(back, AbilityKind::Triggered, 0);
        let chapter_needs = needs(front, chapter_one);
        let spirit_needs = needs(front, spirit);
        for (wanted, lore, expected) in [
            (
                Exercise::from([(spirit, spirit_needs.as_slice())]),
                2,
                spirit,
            ),
            (
                Exercise::from([
                    (chapter_one, chapter_needs.as_slice()),
                    (spirit, spirit_needs.as_slice()),
                ]),
                0,
                chapter_one,
            ),
        ] {
            let origin = ZoneType::Battlefield;
            let start = start_for(front, Some((origin, &wanted)));
            assert!(start
                .post_counters
                .iter()
                .any(|counters| counters.counter == CounterKind::Lore && counters.count == lore));
            let outcome = run_case(
                Case::new(
                    start,
                    24301,
                    card_seed_key("tla.the_legend_of_kuruk") ^ 0xc8d2_487a_5b56_cb29,
                    64,
                    DEFAULT_CASE_TIMEOUT_MS,
                    false,
                ),
                Actions::Choose(&mut |game, space, rng| {
                    choose(game, space, rng, front, &wanted, Some(origin))
                }),
                case_clock,
                |_, _| Err("unexpected timeout".into()),
                |_| {},
            );
            assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
            assert!(
                outcome
                    .counts
                    .get(&expected)
                    .is_some_and(|c| c.resolved > 0),
                "{lore} {expected:?}: {:?}",
                outcome.counts.get(&expected)
            );
        }
    }

    #[test]
    fn saga_back_face_can_activate_after_its_next_untap() {
        let root = std::env::temp_dir().join(format!("coverage-saga-{}", std::process::id()));
        let summary = coverage(
            CoverageScope::Cards("tla.the_legend_of_kyoshi"),
            24301,
            128,
            DEFAULT_CASE_TIMEOUT_MS,
            &root.join("coverage.json"),
            &root,
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(summary.failures, 0, "{summary}");
        assert_eq!(
            summary.never_reached + summary.stacked_never_resolved,
            0,
            "{summary}"
        );
    }

    #[test]
    fn solo_retries_reach_both_late_saga_chapters() {
        // The shared game can run out of commands before the later chapters.
        // Each solo game starts one lore counter below its own chapter.
        let root = std::env::temp_dir().join(format!("coverage-solo-{}", std::process::id()));
        let summary = coverage(
            CoverageScope::Cards("hob.down_down_to_goblin_town"),
            24301,
            128,
            DEFAULT_CASE_TIMEOUT_MS,
            &root.join("coverage.json"),
            &root,
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(summary.failures, 0, "{summary}");
        assert_eq!(summary.resolved, 4, "{summary}");
    }

    #[test]
    fn werewolf_followups_reach_night_entry_and_upkeep_transforms() {
        let cards = [
            ("vow.infestation_expert", 0, ZoneType::Hand),
            ("dka.afflicted_deserter", 1, ZoneType::Battlefield),
            ("dka.huntmaster_of_the_fells", 1, ZoneType::Battlefield),
            ("isd.instigator_gang", 0, ZoneType::Battlefield),
            ("isd.village_ironsmith", 0, ZoneType::Battlefield),
        ];
        let pack = default_content_pack();
        for (card, index, origin) in cards {
            let front = inventory(CoverageScope::Cards(card)).unwrap()[0].front;
            let back = pack.back_face_row(front).unwrap().0;
            let key = CoverageKey(back, AbilityKind::Triggered, index);
            let setup = needs(front, key);
            assert_eq!(followup_origin(front, key, &setup), origin);
            let wanted = Exercise::from([(key, setup.as_slice())]);
            let outcome = run_case(
                Case::new(
                    start_for(front, Some((origin, &wanted))),
                    24301,
                    card_seed_key(card) ^ solo_salt(key),
                    128,
                    DEFAULT_CASE_TIMEOUT_MS,
                    false,
                ),
                Actions::Choose(&mut |game, space, rng| {
                    choose(game, space, rng, front, &wanted, Some(origin))
                }),
                case_clock,
                |_, _| Err("unexpected timeout".into()),
                |_| {},
            );
            assert!(outcome.failure.is_none(), "{card}: {:?}", outcome.failure);
            assert!(
                outcome.counts.get(&key).is_some_and(|c| c.resolved > 0),
                "{card}: {:?}",
                outcome.counts
            );
        }
    }

    #[test]
    fn coverage_followups_reach_staged_programs() {
        let cards = [
            ("hob.thranduil_the_elvenking", AbilityKind::Triggered, 0),
            ("ori.elemental_bond", AbilityKind::Triggered, 0),
            ("m21.garruks_uprising", AbilityKind::Triggered, 1),
            ("vow.steelclad_spirit", AbilityKind::Triggered, 0),
            ("vow.ascendant_packleader", AbilityKind::Triggered, 0),
            ("vow.dawnhart_geist", AbilityKind::Triggered, 0),
            ("vow.hallowed_haunting", AbilityKind::Triggered, 0),
            ("eld.wildborn_preserver", AbilityKind::Triggered, 0),
            ("fra.danitha_sword_of_hope", AbilityKind::Triggered, 0),
            ("fra.danitha_spear_of_agony", AbilityKind::Triggered, 0),
            ("m20.gnarlback_rhino", AbilityKind::Triggered, 0),
            ("j25.frontline_heroism", AbilityKind::Triggered, 1),
            ("tla.avatar_destiny", AbilityKind::Triggered, 0),
            ("m12.angelic_destiny", AbilityKind::Triggered, 0),
            ("ths.ordeal_of_nylea", AbilityKind::Triggered, 1),
            ("vow.dorothea_vengeful_victim", AbilityKind::Static, 0),
            ("tla.fire_lord_zuko", AbilityKind::Triggered, 1),
            ("tla.fire_lord_zuko", AbilityKind::Triggered, 2),
            ("fin.fang_fearless_lcie", AbilityKind::Triggered, 0),
            ("vow.dreadlight_monstrosity", AbilityKind::Activated, 0),
            ("m20.brineborn_cutthroat", AbilityKind::Triggered, 0),
            ("tla.fire_lord_azula", AbilityKind::Triggered, 1),
            ("dft.alacrian_jaguar", AbilityKind::Triggered, 0),
            ("fin.balthier_and_fran", AbilityKind::Triggered, 0),
            ("kld.veteran_motorist", AbilityKind::Triggered, 1),
            ("tla.fire_nation_warship", AbilityKind::Triggered, 0),
            ("tla.tundra_tank", AbilityKind::Triggered, 0),
            ("fdn.chandra_flameshaper", AbilityKind::Activated, 1),
            ("fra.ajani_resolute", AbilityKind::Activated, 1),
            ("fra.ajani_resolute", AbilityKind::Activated, 2),
            ("fra.chandra_chill_of_compliance", AbilityKind::Activated, 2),
            ("fra.chandra_chill_of_compliance", AbilityKind::Activated, 3),
            ("fra.jace_reality_sculptor", AbilityKind::Activated, 2),
            ("fra.the_theorist_jace_beleren", AbilityKind::Activated, 0),
            ("fra.kiora_of_salt_and_sand", AbilityKind::Triggered, 0),
            ("fra.kiora_of_salt_and_sand", AbilityKind::Static, 0),
            ("fra.gideon_the_oathless", AbilityKind::Triggered, 1),
            ("fra.avatar_of_burgeoning_echoes", AbilityKind::Static, 0),
            ("mh2.carth_the_lion", AbilityKind::Triggered, 1),
            ("vow.graf_reaver", AbilityKind::Triggered, 1),
            ("rna.gate_colossus", AbilityKind::Triggered, 0),
            ("hob.silvan_reveler", AbilityKind::Triggered, 1),
            ("tla.crescent_island_temple", AbilityKind::Triggered, 1),
            ("tla.kyoshi_island_plaza", AbilityKind::Triggered, 1),
            ("tla.momo_friendly_flier", AbilityKind::Triggered, 0),
            ("tla.northern_air_temple", AbilityKind::Triggered, 1),
            ("tla.southern_air_temple", AbilityKind::Triggered, 1),
            ("tla.the_spirit_oasis", AbilityKind::Triggered, 1),
        ];
        let root = std::env::temp_dir().join(format!("coverage-followups-{}", std::process::id()));
        let report = root.join("coverage.json");
        let keys = cards
            .iter()
            .map(|&(definition, _, _)| definition)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
            .join(",");
        coverage(
            CoverageScope::Cards(&keys),
            24301,
            128,
            DEFAULT_CASE_TIMEOUT_MS,
            &report,
            &root,
        )
        .unwrap();
        let report: serde_json::Value = super::super::load_json(&report).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(report["failures"], serde_json::json!([]));
        let missing: Vec<_> = cards
            .into_iter()
            .filter(|&(definition, kind, index)| {
                let kind = serde_json::to_value(kind).unwrap();
                !report["cards"].as_array().unwrap().iter().any(|row| {
                    row["definition"] == definition
                        && row["abilities"].as_array().unwrap().iter().any(|ability| {
                            ability["kind"] == kind
                                && ability["printed_index"] == index
                                && ability["status"] == "resolved"
                        })
                })
            })
            .map(|(definition, _, index)| (definition, index))
            .collect();
        assert!(missing.is_empty(), "{missing:?}");
    }

    #[test]
    fn coverage_resolves_inset_spells_and_their_preparation() {
        let cards = [
            ("tdm.dirgur_island_dragon", AbilityKind::Omen),
            ("tdm.purging_stormbrood", AbilityKind::Omen),
            ("tdm.runescale_stormbrood", AbilityKind::Omen),
            ("tdm.scavenger_regent", AbilityKind::Omen),
            ("hob.laketown_mariners", AbilityKind::Adventure),
            ("fra.bloodline_recollector", AbilityKind::Prepared),
            ("sos.harmonized_trio", AbilityKind::Prepared),
            ("sos.skycoach_conductor", AbilityKind::Prepared),
            ("sos.tam_observant_sequencer", AbilityKind::Prepared),
        ];
        let root = std::env::temp_dir().join(format!("coverage-insets-{}", std::process::id()));
        let report = root.join("coverage.json");
        let keys = cards.map(|(definition, _)| definition).join(",");
        coverage(
            CoverageScope::Cards(&keys),
            24301,
            128,
            DEFAULT_CASE_TIMEOUT_MS,
            &report,
            &root,
        )
        .unwrap();
        let report: serde_json::Value = super::super::load_json(&report).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(report["failures"], serde_json::json!([]));
        for (definition, kind) in cards {
            let row = report["cards"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["definition"] == definition)
                .unwrap();
            let kind = serde_json::to_value(kind).unwrap();
            let ability = row["abilities"]
                .as_array()
                .unwrap()
                .iter()
                .find(|ability| ability["kind"] == kind)
                .unwrap();
            assert_eq!(ability["status"], "resolved", "{definition}");
        }
    }

    #[test]
    fn coverage_prefers_a_printed_mana_offer_and_counts_the_same_slot() {
        let id = default_content_pack().definition_id("Sol Ring").unwrap();
        let key = CoverageKey(id, AbilityKind::Mana, 0);
        let needs = needs(id, key);
        let wanted = Exercise::from([(key, needs.as_slice())]);
        let mut saw_mana_choice = false;
        let outcome = run_case(
            Case::new(
                start_for(id, None),
                24301,
                0,
                48,
                DEFAULT_CASE_TIMEOUT_MS,
                false,
            ),
            Actions::Choose(&mut |game, space, rng| {
                let index = choose(game, space, rng, id, &wanted, None)?;
                let is_wanted =
                    |action: &Action| game.coverage_offer_matches(action, |offer| offer == key);
                if !saw_mana_choice && space.actions.iter().any(is_wanted) {
                    assert!(space.actions.iter().any(|action| !is_wanted(action)));
                    assert!(matches!(space.actions[index], Action::TapForMana { .. }));
                    assert!(is_wanted(&space.actions[index]));
                    saw_mana_choice = true;
                }
                Some(index)
            }),
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            |_| {},
        );
        assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
        assert!(saw_mana_choice);
        let count = outcome.counts[&key];
        assert!(count.stacked > 0);
        assert_eq!(count.stacked, count.resolved);
    }

    #[test]
    fn coverage_lets_a_wanted_activation_resolve_before_activating_again() {
        let id = default_content_pack()
            .definition_id("Chimeric Staff")
            .unwrap();
        let key = CoverageKey(id, AbilityKind::Activated, 0);
        let needs = needs(id, key);
        let wanted = Exercise::from([(key, needs.as_slice())]);
        let outcome = run_case(
            Case::new(
                start_for(id, None),
                24301,
                card_seed_key("usg.chimeric_staff"),
                128,
                DEFAULT_CASE_TIMEOUT_MS,
                false,
            ),
            Actions::Choose(&mut |game, space, rng| choose(game, space, rng, id, &wanted, None)),
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            |_| {},
        );
        assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
        assert!(
            outcome.counts[&key].resolved > 0,
            "{:?}",
            outcome.counts[&key]
        );
    }

    #[test]
    fn coverage_receipts_replay_even_with_different_choices() {
        let id = default_content_pack()
            .definition_id("Lightning Bolt")
            .unwrap();
        let key = CoverageKey(id, AbilityKind::Spell, 0);
        let needs = needs(id, key);
        let wanted = Exercise::from([(key, needs.as_slice())]);
        let case = Case::new(
            start_for(id, None),
            24301,
            0,
            1,
            DEFAULT_CASE_TIMEOUT_MS,
            false,
        );
        let fault = |_: &mut Execution| panic!("coverage replay control");
        let fail = |_: &FailureReceipt, _: Duration| Err("unexpected timeout".into());
        let recorded = run_case(
            case.clone(),
            Actions::Choose(&mut |game, space, rng| choose(game, space, rng, id, &wanted, None)),
            case_clock,
            fail,
            fault,
        )
        .failure
        .unwrap();
        let other = run_case(
            case,
            Actions::Choose(&mut |_, space, _| {
                space
                    .actions
                    .iter()
                    .position(|action| matches!(action, Action::PassPriority { .. }))
            }),
            case_clock,
            fail,
            fault,
        )
        .failure
        .unwrap();
        assert_ne!(recorded.action_tape, other.action_tape);
        assert!(
            replay_failure_with(Path::new("coverage.json"), &recorded, case_clock, fault)
                .unwrap()
                .contains("panic: coverage replay control")
        );
    }

    #[test]
    fn unused_granting_static_is_never_reached() {
        let inventory = inventory(CoverageScope::Cards("roe.splinter_twin")).unwrap();
        let row = card_row(&inventory[0], &BTreeMap::new()).unwrap();
        assert!(row.abilities.iter().any(|ability| {
            ability.kind == AbilityKind::Static && ability.status == Status::NeverReached
        }));
    }

    #[test]
    fn coverage_rejects_a_count_without_a_printed_ability() {
        let inventory = inventory(CoverageScope::Cards("jou.banishing_light")).unwrap();
        let definition = &inventory[0];
        let counts = BTreeMap::from([(
            CoverageKey(definition.id, AbilityKind::Triggered, 100),
            AbilityCounts::default(),
        )]);
        let error = card_row(definition, &counts).err().unwrap();
        assert!(
            error.contains("(jou.banishing_light, Front, Triggered, 100)"),
            "{error}"
        );
    }

    #[test]
    fn coverage_watchdog_child() {
        let Some(root) = std::env::var_os("MANAGYM_COVERAGE_WATCHDOG_DIR").map(PathBuf::from)
        else {
            return;
        };
        let mut steps = 0;
        let cpu_ms = AtomicU64::new(0);
        coverage_with(
            CoverageScope::Cards(
                "jou.banishing_light,jou.dictate_of_kruphix,jou.temple_of_epiphany",
            ),
            24301,
            1,
            1_000,
            &root.join("coverage.json"),
            &root.join("failures"),
            || Duration::from_millis(cpu_ms.load(Ordering::Relaxed)),
            || {
                steps += 1;
                if steps == 2 {
                    cpu_ms.store(1_500, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_secs(4));
                    panic!("watchdog did not terminate coverage");
                }
            },
        )
        .unwrap();
        panic!("watchdog did not terminate coverage");
    }

    #[test]
    fn coverage_watchdog_writes_completed_cases_and_the_stopped_card() {
        use serde_json::Value;
        use std::{fs, process::Command};

        let root = std::env::temp_dir().join(format!("coverage-timeout-{}", std::process::id()));
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "conformance::coverage::tests::coverage_watchdog_child",
                "--nocapture",
            ])
            .env("MANAGYM_COVERAGE_WATCHDOG_DIR", &root)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("timeout: step exceeded 1000 ms"));
        assert!(
            String::from_utf8_lossy(&output.stdout).contains(
                "coverage: 1 definitions, 1 abilities (resolved 0/1 rated, 0 stacked_never_resolved, 1 never_reached; 0 applied, 0 never_applied), 1 failures"
            ),
            "{output:?}"
        );
        let report: Value = super::super::load_json(&root.join("coverage.json")).unwrap();
        assert_eq!(report["cases"], 1);
        assert_eq!(report["commands"], 1);
        assert_eq!(report["cards"][0]["definition"], "jou.banishing_light");
        assert_eq!(report["cards"].as_array().unwrap().len(), 1);
        assert_eq!(report["stopped_at"], "jou.dictate_of_kruphix");
        assert_eq!(
            report["not_run"],
            serde_json::json!(["jou.temple_of_epiphany"])
        );
        let path = Path::new(report["failures"][0]["receipt"].as_str().unwrap());
        assert!(path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("jou.dictate_of_kruphix-game-"));
        let receipt: FailureReceipt = super::super::load_json(path).unwrap();
        assert_eq!(receipt.action_tape.len(), 1);
        assert_eq!(
            receipt.error,
            report["failures"][0]["error"].as_str().unwrap()
        );
        assert!(receipt.last_matching_checkpoint.is_some());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn full_catalog_inventory_distinguishes_keyless_meld_results() {
        let rows = inventory(CoverageScope::Sets("all")).unwrap();
        let identities = rows
            .iter()
            .map(|row| (row.key, row.face))
            .collect::<BTreeSet<_>>();
        assert_eq!(identities.len(), rows.len());
        for row in rows.iter().filter(|row| row.face == Face::Meld) {
            assert!(!row.key.is_empty());
        }
        assert!(inventory(CoverageScope::Cards("lea.lightning_bolt,")).is_err());
    }

    #[test]
    fn a_set_selects_its_reprints() {
        let keys = |scope| {
            inventory(scope)
                .unwrap()
                .into_iter()
                .map(|row| row.key)
                .collect::<BTreeSet<_>>()
        };
        let fdn = keys(CoverageScope::Sets("fdn"));
        assert!(fdn.contains("m13.krenko_mob_boss"));
        assert!(fdn.iter().any(|key| key.starts_with("fdn.")));
        let standard = keys(CoverageScope::Sets("fdn,vow"));
        assert!(standard.is_superset(&fdn));
        assert_eq!(keys(CoverageScope::Sets("fdn, vow")), standard);
        assert!(inventory(CoverageScope::Sets("zzz")).is_err());
        assert!(inventory(CoverageScope::Sets("fdn,")).is_err());
    }
}
