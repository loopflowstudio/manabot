//! Cold-board filters for rules checked at every instruction or turn boundary.
//! The catalog face can rule a mechanic out even when another write has
//! invalidated its layered view. Positive matches still go through the layers.

use super::{Game, LayerBoard, LibraryTopAccess};
use crate::{
    cards::content_pack::default_content_pack,
    flow::{
        event::EventKind,
        triggers::{indexed_condition_kinds, EventKinds},
    },
    state::{
        ability::Ability,
        card::{
            Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, StaticAbility,
            StaticScope,
        },
        effect::Modification,
        game_object::{Object, PlayerId},
        zone::ZoneType,
    },
};
use std::sync::LazyLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::flow) enum BoardFeature {
    Storied = 1,
    DayNight = 2,
    Skip = 4,
    Visibility = 8,
    Control = 16,
    AttackTax = 32,
    SuppressEnters = 64,
    Restriction = 128,
    GlobalColors = 256,
    MayNotUntap = 512,
    SpellKeywordGrant = 1024,
}

impl BoardFeature {
    fn on_board(self, board: &LayerBoard) -> bool {
        match self {
            Self::Storied => board.storied != [false; 2],
            Self::DayNight => !board.day_night_bound.is_empty(),
            Self::Skip => board.arithmetic.skip_replacements,
            Self::Control => !board.control_changes.is_empty(),
            Self::MayNotUntap => board.static_kinds.may_not_untap,
            Self::SpellKeywordGrant => board.static_kinds.spell_keyword_grant,
            Self::AttackTax => board.static_kinds.attack_tax,
            Self::SuppressEnters => board.static_kinds.entry_trigger_suppression,
            Self::Restriction => board.restriction_bits != 0,
            Self::GlobalColors => board.global_added_colors != 0,
            Self::Visibility => {
                board
                    .play_rules
                    .iter()
                    .any(|p| p.library_top != LibraryTopAccess::Hidden)
                    || board
                        .player_modifications
                        .iter()
                        .flatten()
                        .any(|rule| rule.modification == Modification::SeesOpponentsHands)
            }
        }
    }
}

fn keyword_features(keywords: Keywords) -> u16 {
    let mut bits = 0;
    if keywords.has(Keyword::Storied) {
        bits |= BoardFeature::Storied as u16;
    }
    if keywords.has(Keyword::Daybound) || keywords.has(Keyword::Nightbound) {
        bits |= BoardFeature::DayNight as u16;
    }
    bits
}

fn replacement_features(effect: &ReplacementEffect) -> u16 {
    match effect {
        ReplacementEffect::Skip { .. } => BoardFeature::Skip as u16,
        ReplacementEffect::ActiveIf { effect, .. } => replacement_features(effect),
        _ => 0,
    }
}

#[derive(Clone, Copy, Default)]
pub(in crate::flow) struct BoardFeatures {
    mechanics: u16,
    triggers: EventKinds,
}

impl BoardFeatures {
    fn include(&mut self, other: Self) {
        self.mechanics |= other.mechanics;
        self.triggers = self.triggers | other.triggers;
    }

    fn include_modification<N>(&mut self, modification: &Modification<N>) {
        match modification {
            Modification::Control => self.mechanics |= BoardFeature::Control as u16,
            Modification::SeesOpponentsHands => self.mechanics |= BoardFeature::Visibility as u16,
            Modification::AddKeywords(keys) => self.mechanics |= keyword_features(*keys),
            Modification::Replacement(effect) => self.mechanics |= replacement_features(effect),
            Modification::Copy(_) | Modification::HasAbilitiesOfSource => {
                self.mechanics = u16::MAX;
                self.triggers = EventKinds::ALL;
            }
            Modification::GrantStatic(ability) => {
                self.include_static(ability);
                for trigger in ability.keyword_triggers() {
                    self.include_trigger(&trigger);
                }
            }
            Modification::GrantTriggered(ability) => self.include_trigger(ability),
            Modification::Restriction(_) => self.mechanics |= BoardFeature::Restriction as u16,
            Modification::Firebending(_) => {
                self.triggers = self.triggers | EventKinds::of(EventKind::AttackersDeclared)
            }
            _ => {}
        }
    }

    fn include_trigger(&mut self, ability: &Ability) {
        let Ability::Triggered { condition, .. } = ability;
        self.triggers = self.triggers | indexed_condition_kinds(condition);
    }

    fn include_static(&mut self, ability: &StaticAbility) {
        match ability {
            StaticAbility::LookAtLibraryTop | StaticAbility::RevealLibraryTop => {
                self.mechanics |= BoardFeature::Visibility as u16
            }
            StaticAbility::KeywordGrant(grant) => {
                if matches!(grant.scope, StaticScope::SpellsYouControl(_)) {
                    self.mechanics |= BoardFeature::SpellKeywordGrant as u16;
                }
                self.mechanics |= keyword_features(grant.keywords)
            }
            StaticAbility::PlayerHas { modification, .. } => {
                self.include_modification(modification)
            }
            StaticAbility::TriggeredGrant(grant) => self.include_trigger(&grant.ability),
            StaticAbility::MayNotUntap => self.mechanics |= BoardFeature::MayNotUntap as u16,
            StaticAbility::AttackTax { .. } => self.mechanics |= BoardFeature::AttackTax as u16,
            StaticAbility::SuppressEntersTriggers(_) => {
                self.mechanics |= BoardFeature::SuppressEnters as u16
            }
            StaticAbility::Restriction(_) => self.mechanics |= BoardFeature::Restriction as u16,
            StaticAbility::Continuous(effect) => {
                for modification in &effect.modifications {
                    if matches!(effect.scope, StaticScope::AllObjects)
                        && matches!(
                            modification,
                            Modification::AddColors(_) | Modification::AddChosenColor
                        )
                    {
                        self.mechanics |= BoardFeature::GlobalColors as u16;
                    }
                    self.include_modification(modification);
                }
            }
            _ => {}
        }
    }
}

fn printed_features(face: &PrintedCharacteristics) -> BoardFeatures {
    let mut features = BoardFeatures {
        mechanics: keyword_features(face.keywords),
        triggers: EventKinds::NONE,
    };
    for ability in &face.abilities {
        features.include_trigger(ability);
    }
    for ability in &face.statics {
        features.include_static(ability);
    }
    for effect in &face.replacement_effects {
        features.mechanics |= replacement_features(effect);
    }
    features
}

// An object can keep its catalog ID when copy exceptions or a scenario edit
// changes its printed face. Only the identical printing can use the cached features.
static PRINTINGS: LazyLock<Vec<(&'static PrintedCharacteristics, BoardFeatures)>> =
    LazyLock::new(|| {
        default_content_pack()
            .definitions()
            .map(|d| (&*d.printed, printed_features(&d.printed)))
            .collect()
    });

impl Game {
    #[inline]
    pub(in crate::flow) fn may_have_board_feature(&self, feature: BoardFeature) -> bool {
        #[cfg(debug_assertions)]
        self.validate_derived();
        let mask = feature as u16;
        let cached = self.state.board_features.get();
        if cached.is_some_and(|features| features.mechanics & mask == 0) {
            debug_assert!(!self.with_layer_board(|board| feature.on_board(board)));
            return false;
        }
        {
            let derived = self.derived.borrow();
            if derived.revisions == self.state.revisions() {
                if let Some(board) = &derived.board {
                    return feature.on_board(board);
                }
            }
        }
        let possible = self.board_features().mechanics & mask != 0;
        debug_assert!(
            possible || !self.with_layer_board(|board| feature.on_board(board)),
            "cold board feature filter missed a layered rule"
        );
        possible
    }

    pub(in crate::flow) fn possible_trigger_kinds(&self) -> EventKinds {
        self.board_features().triggers
    }

    #[inline]
    fn board_features(&self) -> &BoardFeatures {
        self.state
            .board_features
            .get_or_init(|| self.scan_board_features())
    }

    fn scan_board_features(&self) -> BoardFeatures {
        let printings = &*PRINTINGS;
        let features = |object: &Object| match printings.get(object.definition_id.0 as usize) {
            Some(&(face, bits)) if std::ptr::eq(face, &**object) => bits,
            _ => printed_features(object),
        };
        let mut board = BoardFeatures::default();
        for permanent in self.state.permanents.iter().flatten() {
            board.include(features(&self.state[permanent.object]));
            if permanent.control_differs_from_entry {
                board.mechanics |= BoardFeature::Control as u16;
            }
        }
        for player in [PlayerId(0), PlayerId(1)] {
            for &object in self
                .state
                .zones
                .zone_objects(ZoneType::Command, player)
                .iter()
            {
                board.include(features(&self.state[object]));
            }
        }
        for effect in self.state.effects.iter() {
            board.include_modification(&effect.modification);
        }
        board.triggers = board.triggers | self.graveyard_event_kinds(|_, _| true);
        board
    }
}
