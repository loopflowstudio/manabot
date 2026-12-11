//! Cold-board filters for rules checked at every instruction or turn boundary.
//! The catalog face can rule a mechanic out even when another write has
//! invalidated its layered view. Positive matches still go through the layers.

use super::{Game, LayerBoard, LibraryTopAccess};
use crate::{
    cards::content_pack::default_content_pack,
    state::{
        card::{Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, StaticAbility},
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
}

impl BoardFeature {
    fn on_board(self, board: &LayerBoard) -> bool {
        match self {
            Self::Storied => board.storied != [false; 2],
            Self::DayNight => !board.day_night_bound.is_empty(),
            Self::Skip => board.arithmetic.skip_replacements,
            Self::Control => !board.control_changes.is_empty(),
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

fn keyword_features(keywords: Keywords) -> u8 {
    let mut bits = 0;
    if keywords.has(Keyword::Storied) {
        bits |= BoardFeature::Storied as u8;
    }
    if keywords.has(Keyword::Daybound) || keywords.has(Keyword::Nightbound) {
        bits |= BoardFeature::DayNight as u8;
    }
    bits
}

fn replacement_features(effect: &ReplacementEffect) -> u8 {
    match effect {
        ReplacementEffect::Skip { .. } => BoardFeature::Skip as u8,
        ReplacementEffect::ActiveIf { effect, .. } => replacement_features(effect),
        _ => 0,
    }
}

fn modification_features<N>(modification: &Modification<N>) -> u8 {
    match modification {
        Modification::Control => BoardFeature::Control as u8,
        Modification::SeesOpponentsHands => BoardFeature::Visibility as u8,
        Modification::AddKeywords(keys) => keyword_features(*keys),
        Modification::Replacement(effect) => replacement_features(effect),
        // A new source of rules text can introduce any of the features.
        Modification::Copy(_)
        | Modification::GrantStatic(_)
        | Modification::HasAbilitiesOfSource => u8::MAX,
        _ => 0,
    }
}

fn printed_features(face: &PrintedCharacteristics) -> u8 {
    let mut bits = keyword_features(face.keywords);
    for ability in &face.statics {
        match ability {
            StaticAbility::LookAtLibraryTop | StaticAbility::RevealLibraryTop => {
                bits |= BoardFeature::Visibility as u8
            }
            StaticAbility::KeywordGrant(grant) => bits |= keyword_features(grant.keywords),
            StaticAbility::PlayerHas { modification, .. } => {
                bits |= modification_features(modification)
            }
            StaticAbility::Continuous(effect) => {
                for modification in &effect.modifications {
                    bits |= modification_features(modification);
                }
            }
            _ => {}
        }
    }
    for effect in &face.replacement_effects {
        bits |= replacement_features(effect);
    }
    bits
}

// An object can keep its catalog ID when copy exceptions or a scenario edit
// changes its printed face. Only the identical printing can use the cached byte.
static PRINTINGS: LazyLock<Vec<(&'static PrintedCharacteristics, u8)>> = LazyLock::new(|| {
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
        let mask = feature as u8;
        let cached = self.state.board_features.get();
        if cached.is_some_and(|bits| bits & mask == 0) {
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
        let bits = cached.unwrap_or_else(|| {
            let bits = self.scan_board_features();
            self.state.board_features.set(Some(bits));
            bits
        });
        let possible = bits & feature as u8 != 0;
        debug_assert!(
            possible || !self.with_layer_board(|board| feature.on_board(board)),
            "cold board feature filter missed a layered rule"
        );
        possible
    }

    fn scan_board_features(&self) -> u8 {
        let printings = &*PRINTINGS;
        let features = |object: &Object| match printings.get(object.definition_id.0 as usize) {
            Some(&(face, bits)) if std::ptr::eq(face, &**object) => bits,
            _ => printed_features(object),
        };
        let mut bits = 0;
        for permanent in self.state.permanents.iter().flatten() {
            bits |= features(&self.state[permanent.object]);
            if permanent.control_differs_from_entry {
                bits |= BoardFeature::Control as u8;
            }
        }
        for player in [PlayerId(0), PlayerId(1)] {
            for &object in self
                .state
                .zones
                .zone_objects(ZoneType::Command, player)
                .iter()
            {
                bits |= features(&self.state[object]);
            }
        }
        for effect in self.state.effects.iter() {
            bits |= modification_features(&effect.modification);
        }
        bits
    }
}
