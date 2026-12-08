//! Sparse player and permanent facts read from the live game.
use super::{
    answer, fact, number, program, variant, AnswerLabel, Program, Projection, SceneReadError,
    TextTerm,
};
use crate::{
    cards::tokens::{name_value, public_activation, TokenKind},
    flow::{
        cast_permission::PlayRoute,
        history_reads::{HistoryReads, PlayerHistoryFact},
        statics::Characteristics,
        turn::{Bending, PlayerTurnHistory},
    },
    state::{
        ability::{AbilitySet, HistoryTurn, TurnCount},
        card::{CardDefId, CardType},
        game_object::{ObjectId, PermanentId, PlayerId, PublicId, Target},
        permanent::{ActivationLimits, PermanentHistoryFlag},
    },
    Game,
};
use std::{
    cell::OnceCell,
    collections::{BTreeSet, HashMap},
};

fn flag(programs: &mut Vec<Program>, enabled: bool, term: TextTerm) {
    if enabled {
        programs.push(vec![term.word()]);
    }
}

pub(super) fn player_programs(
    game: &Game,
    seat: PlayerId,
    reads: HistoryReads,
    programs: &mut Vec<Program>,
) -> Result<(), SceneReadError> {
    let turn = &game.state.turn;
    let player = &game.state.players[seat.0];
    for counter in player.counters.iter() {
        programs.push(program(&counter)?);
    }
    flag(programs, player.enduring_story, TextTerm::EnduringStory);
    flag(
        programs,
        turn.last_turn_player() == Some(seat),
        TextTerm::WasActiveLastTurn,
    );
    for which_turn in [HistoryTurn::ThisTurn, HistoryTurn::LastTurn] {
        if !reads.reads_player_history(which_turn) {
            continue;
        }
        if let Some(histories) = turn.histories(which_turn) {
            player_history(
                programs,
                reads,
                which_turn,
                histories[seat.0],
                if reads.reads_player(PlayerHistoryFact::SpellsCast, which_turn) {
                    turn.count(seat, which_turn, TurnCount::SpellsCast)
                } else {
                    0
                },
            );
        }
    }
    if reads.reads(HistoryReads::COMBAT_HITS) {
        let mut hits = BTreeSet::new();
        for hit in turn
            .combat_hit_sources
            .iter()
            .filter(|hit| hit.player == seat)
        {
            let facts = &hit.source.battlefield;
            let mut text = fact(TextTerm::CombatDamageSource, program(&facts.is_legendary)?);
            text.extend(program(&(
                &facts.types.types,
                &facts.colors,
                &hit.source.creature_types,
            ))?);
            hits.insert(text);
        }
        programs.extend(hits);
    }
    let extra_turns = turn
        .extra_turns
        .iter()
        .rev()
        .filter(|extra| extra.player == seat);
    scheduled_programs(
        programs,
        TextTerm::ExtraTurn,
        extra_turns.map(|extra| (!extra.during.is_empty()).then_some(&extra.during)),
    )?;
    if seat == game.active_player() {
        scheduled_programs(
            programs,
            TextTerm::AdditionalCombat,
            turn.additional_combats
                .iter()
                .rev()
                .map(|combat| combat.attackers.as_ref().map(|_| combat)),
        )?;
        if turn.additional_end_steps > 0 {
            programs.push(fact(
                TextTerm::AdditionalEndSteps,
                number(turn.additional_end_steps as i32),
            ));
        }
    }
    Ok(())
}

fn scheduled_programs<T: serde::Serialize>(
    programs: &mut Vec<Program>,
    term: TextTerm,
    schedule: impl Iterator<Item = Option<T>>,
) -> Result<(), SceneReadError> {
    let mut groups: Vec<(Program, i32)> = Vec::new();
    for scheduled in schedule {
        let text = scheduled
            .map(|tail| program(&tail))
            .transpose()?
            .unwrap_or_default();
        if let Some((previous, count)) = groups.last_mut() {
            if *previous == text {
                *count += 1;
                continue;
            }
        }
        groups.push((text, 1));
    }
    for (text, count) in groups {
        let mut entry = fact(term, number(count));
        entry.extend(text);
        programs.push(entry);
    }
    Ok(())
}

fn player_history(
    programs: &mut Vec<Program>,
    reads: HistoryReads,
    turn: HistoryTurn,
    history: PlayerTurnHistory,
    spells_cast: u32,
) {
    use PlayerHistoryFact::*;
    let PlayerTurnHistory {
        attacked,
        permanents_sacrificed,
        land_entered,
        cards_drawn,
        bent,
        life_lost,
        life_gains,
        mana_spent_casting,
        life_gained,
        creatures_died,
        permanents_left,
        nonland_permanents_left,
        warped_this_turn,
        loyalty_abilities_activated,
        exhaust_abilities_activated,
        cards_discarded,
        cards_from_library_to_graveyard,
        scried,
        surveilled,
        searched_library,
        noncombat_damage_taken,
        proliferated,
        plus_one_counters_put_on_creatures,
        combat_damage_taken,
        equip_abilities_activated,
        max_attack_batch_power,
        combat_phases,
        end_steps,
        flipped_coin,
    } = history;
    let mut emit = |word, count: Option<u32>| {
        let mut text = vec![word];
        if turn == HistoryTurn::LastTurn {
            text.push(variant("HistoryTurn::LastTurn"));
        }
        if let Some(count) = count {
            text.extend(number(count as i32));
        }
        programs.push(text);
    };
    for (fact, kind, spelling, count) in [
        (
            PermanentsSacrificed,
            TokenKind::Variant,
            "TurnCount::PermanentsSacrificed",
            permanents_sacrificed,
        ),
        (
            CardsDrawn,
            TokenKind::Variant,
            "TurnCount::CardsDrawn",
            cards_drawn,
        ),
        (
            LifeLost,
            TokenKind::Variant,
            "TurnCount::LifeLost",
            life_lost,
        ),
        (LifeGains, TokenKind::Field, "life_gains", life_gains),
        (
            ManaSpentCasting,
            TokenKind::Field,
            "mana_spent_casting",
            mana_spent_casting,
        ),
        (
            LifeGained,
            TokenKind::Variant,
            "TurnCount::LifeGained",
            life_gained,
        ),
        (
            CreaturesDied,
            TokenKind::Variant,
            "TurnCount::CreaturesDied",
            creatures_died,
        ),
        (
            PermanentsLeft,
            TokenKind::Field,
            "permanents_left",
            permanents_left,
        ),
        (
            NonlandPermanentsLeft,
            TokenKind::Field,
            "nonland_permanents_left",
            nonland_permanents_left,
        ),
        (
            LoyaltyActivations,
            TokenKind::Variant,
            "TurnCount::LoyaltyActivations",
            loyalty_abilities_activated,
        ),
        (
            ExhaustActivations,
            TokenKind::Field,
            "exhaust_abilities_activated",
            exhaust_abilities_activated,
        ),
        (
            CardsDiscarded,
            TokenKind::Variant,
            "TurnCount::CardsDiscarded",
            cards_discarded,
        ),
        (
            CardsFromLibraryToGraveyard,
            TokenKind::Variant,
            "TurnCount::CardsFromLibraryToGraveyard",
            cards_from_library_to_graveyard,
        ),
        (
            NoncombatDamageTaken,
            TokenKind::Variant,
            "TurnCount::NoncombatDamageTaken",
            noncombat_damage_taken,
        ),
        (
            PlusOneCountersPutOnCreatures,
            TokenKind::Variant,
            "TurnCount::PlusOneCountersPutOnCreatures",
            plus_one_counters_put_on_creatures,
        ),
        (
            CombatDamageTaken,
            TokenKind::Variant,
            "TurnCount::CombatDamageTaken",
            combat_damage_taken,
        ),
        (
            EquipActivations,
            TokenKind::Variant,
            "TurnCount::EquipActivations",
            equip_abilities_activated,
        ),
        (
            MaxAttackBatchPower,
            TokenKind::Field,
            "max_attack_batch_power",
            max_attack_batch_power,
        ),
        (
            CombatPhases,
            TokenKind::Field,
            "combat_phases",
            combat_phases,
        ),
        (EndSteps, TokenKind::Field, "end_steps", end_steps),
        (
            SpellsCast,
            TokenKind::Variant,
            "TurnCount::SpellsCast",
            spells_cast,
        ),
    ] {
        if count > 0 && reads.reads_player(fact, turn) {
            emit((kind as u16, name_value(spelling)), Some(count));
        }
    }
    for (fact, kind, spelling, enabled) in [
        (Attacked, TokenKind::Field, "attacked", attacked),
        (LandEntered, TokenKind::Field, "land_entered", land_entered),
        (
            Warped,
            TokenKind::Field,
            "warped_this_turn",
            warped_this_turn,
        ),
        (Scried, TokenKind::Variant, "KeywordAction::Scry", scried),
        (
            Surveilled,
            TokenKind::Variant,
            "KeywordAction::Surveil",
            surveilled,
        ),
        (
            SearchedLibrary,
            TokenKind::Variant,
            "KeywordAction::Search",
            searched_library,
        ),
        (
            Proliferated,
            TokenKind::Variant,
            "KeywordAction::Proliferate",
            proliferated,
        ),
        (FlippedCoin, TokenKind::Field, "flipped_coin", flipped_coin),
    ] {
        if enabled && reads.reads_player(fact, turn) {
            emit((kind as u16, name_value(spelling)), None);
        }
    }
    if bent != 0 && reads.reads_player(Bent, turn) {
        for (kind, word) in [
            (Bending::Water, variant("Bending::Water")),
            (Bending::Earth, variant("Bending::Earth")),
            (Bending::Fire, variant("Bending::Fire")),
            (Bending::Air, variant("Bending::Air")),
        ] {
            if bent & kind as u8 != 0 {
                emit(word, None);
            }
        }
    }
}

pub(super) fn spent_graveyard_types(game: &Game) -> HashMap<PublicId, Vec<(PlayerId, CardType)>> {
    let mut spent_types: HashMap<_, Vec<_>> = HashMap::new();
    for &(spender, route) in &game.state.cast_permissions.spent_types {
        if let PlayRoute::Static {
            permanent_id,
            kind: Some(kind),
            ..
        } = route
        {
            let kinds = spent_types.entry(permanent_id).or_default();
            if !kinds.contains(&(spender, kind)) {
                kinds.push((spender, kind));
            }
        }
    }
    spent_types
}

pub(super) fn permanent_programs(
    game: &Game,
    id: PermanentId,
    view: &Characteristics,
    reads: HistoryReads,
    spent_types: &[(PlayerId, CardType)],
    activation_limits: &[OnceCell<ActivationLimits>; 2],
    programs: &mut Vec<Program>,
) -> Result<(), SceneReadError> {
    let turn = &game.state.turn;
    let permanent = game.state.permanents[id].as_ref().unwrap();
    if permanent.transforms > 0 {
        programs.push(fact(
            TextTerm::Transforms,
            number(permanent.transforms as i32),
        ));
    }
    flag(
        programs,
        game.state
            .combat
            .as_ref()
            .is_some_and(|combat| combat.first_strikers.contains(&id)),
        TextTerm::FirstStrikeParticipant,
    );
    flag(
        programs,
        permanent.loyalty_activated_this_turn,
        TextTerm::LoyaltyActivatedThisTurn,
    );
    let damage_history = permanent.damage_history;
    if damage_history != Default::default() {
        for history in damage_history.differences(Default::default()) {
            if reads.reads_permanent(history) || view.source_history_reads.reads_permanent(history)
            {
                let term = match history {
                    PermanentHistoryFlag::TakenThisTurn => TextTerm::DealtDamageThisTurn,
                    PermanentHistoryFlag::DealtCombat => TextTerm::DealtCombatDamage,
                    PermanentHistoryFlag::DealtThisTurn => TextTerm::HasDealtDamageThisTurn,
                    PermanentHistoryFlag::TappedThisTurn => TextTerm::TappedThisTurn,
                };
                programs.push(vec![term.word()]);
            }
        }
    }
    flag(
        programs,
        reads.reads(HistoryReads::ATTACKS) && turn.attack_count(permanent.object) > 0,
        TextTerm::AttackedThisTurn,
    );
    for &(spender, kind) in spent_types {
        let mut text = fact(TextTerm::SpentGraveyardType, program(&kind)?);
        if spender != permanent.controller {
            text.extend(program(&false)?);
        }
        programs.push(text);
    }
    if !permanent.spent_abilities.is_empty()
        || !permanent.activated_this_turn.is_empty()
        || permanent.loyalty_activated_this_turn
        || view
            .activated_abilities
            .iter()
            .any(|ability| ability.restrictions.power_up)
    {
        let limits = *activation_limits[permanent.controller.0]
            .get_or_init(|| game.activation_limits(permanent.controller));
        for (index, ability) in view.activated_abilities.iter().enumerate() {
            if permanent.activation_used(index, ability, limits) {
                let spent = permanent
                    .spent_abilities
                    .iter()
                    .filter(|&&used| used == index)
                    .count();
                let used_this_turn = permanent
                    .activated_this_turn
                    .iter()
                    .filter(|&&used| used == index)
                    .count();
                let count = spent.max(used_this_turn);
                ability_use(
                    programs,
                    TextTerm::UsedAbility,
                    count as i32,
                    &public_activation(ability),
                )?;
            }
        }
    }
    for (term, counts) in [
        (
            TextTerm::AbilityResolved,
            &turn.ability_resolutions_this_turn,
        ),
        (TextTerm::AbilityTriggered, &turn.ability_triggers_this_turn),
    ] {
        if counts.is_empty() {
            continue;
        }
        let start = crate::state::ability::AbilityKey::printed(permanent.object, CardDefId(0), 0);
        for (key, &count) in counts
            .range(start..)
            .take_while(|(key, _)| key.source == permanent.object)
        {
            let ability = match key.set {
                AbilitySet::Printed(face) if !game.state[permanent.object].is_face_down() => game
                    .source_face(permanent.object, face)
                    .and_then(|printed| printed.abilities.get(key.index)),
                AbilitySet::Printed(_) => None,
                AbilitySet::Acquired(grant) => view
                    .triggered_abilities
                    .iter()
                    .find(|trigger| {
                        trigger.acquired == Some(grant) && trigger.ability_index == key.index
                    })
                    .map(|trigger| &trigger.ability),
            };
            if let Some(ability) = ability {
                ability_use(programs, term, count as i32, ability)?;
            }
        }
    }
    Ok(())
}

fn ability_use(
    programs: &mut Vec<Program>,
    term: TextTerm,
    count: i32,
    ability: &impl serde::Serialize,
) -> Result<(), SceneReadError> {
    let mut text = fact(term, number(count));
    text.extend(program(ability)?);
    programs.push(text);
    Ok(())
}

impl Projection<'_> {
    pub(super) fn combat_history_edges(&mut self, reads: HistoryReads) {
        let game = self.game;
        let turn = &game.state.turn;
        let mut hits = BTreeSet::new();
        if reads.reads(HistoryReads::COMBAT_HITS) {
            for hit in &turn.combat_hit_sources {
                if let Some(&node) = self.cards.get(&hit.source.object) {
                    hits.insert((node, hit.player));
                }
            }
        }
        for (node, seat) in hits {
            self.edge(
                node,
                self.targets[&Target::Player(seat)],
                answer(AnswerLabel::DealtCombatDamageTo),
            );
        }
    }

    pub(super) fn permanent_history_edges(
        &mut self,
        source: usize,
        objects: impl Iterator<Item = ObjectId>,
        label: AnswerLabel,
    ) {
        let mut targets: Vec<_> = objects
            .filter_map(|object| {
                let id = self.game.state.permanent_of(object)?;
                let permanent = self.game.state.permanents[id].as_ref()?;
                let &node = self.cards.get(&object)?;
                Some((permanent.id, node))
            })
            .collect();
        targets.sort_unstable();
        for (_, target) in targets {
            self.edge(source, target, answer(label));
        }
    }
}
