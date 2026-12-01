//! The one rules world this engine implements.
//!
//! The world carries no version label: its cards are identified by their
//! digest ([`world_identity`]), and `WORLDS.md` keeps the history of the
//! numbered worlds earlier revisions recorded. The world's cards are
//! every definition in `managym-cards`, whatever its set; a card is *supported*
//! when its set file defines it as a non-token card. Tokens and rules fixtures
//! are not deck entries. Known rules bugs do not revoke playability.
//! [`set_cards`] narrows the pool to chosen
//! sets for deck generation or validation.
//!
//! This is an eligibility check only. Deck construction policy (counts,
//! formats, sideboards) belongs to the deck-admission caller.
//!
//! Older worlds run from the git revision that recorded them; this engine
//! carries no rules compatibility shims for earlier worlds.

use std::collections::{BTreeSet, HashSet};

#[cfg(feature = "python")]
use crate::cards::ContentError;
use crate::cards::{
    content_pack::{card_sets, default_content_pack},
    world_pool, Eligibility, PoolDefinition,
};

/// The public name of the world pool ([`world_pool`]) and of a deck submitted
/// to the world for admission (`PlayerConfig::submitted`); frozen evidence
/// and the Python API (`WORLD_SETUP`, `content_pool("world")`) read it.
pub const WORLD_POOL: &str = "world";

/// What decks and recordings bind: the digest of the world's cards, which
/// changes whenever any card definition changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldIdentity {
    pub card_digest: String,
}

/// The installed world's identity: the catalog's digest.
pub fn world_identity() -> WorldIdentity {
    WorldIdentity {
        card_digest: default_content_pack().content_digest(),
    }
}

/// Whether this world supports `name` for deck entry. Unknown names are
/// unsupported rather than errors.
pub fn supports_card(name: &str) -> bool {
    unsupported_cards([name]).is_empty()
}

/// The distinct card names in `names` this world does not support, sorted.
/// A deck is supported exactly when this is empty; the pool row of an
/// unsupported definition gives the reason.
pub fn unsupported_cards<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let supported = world_pool()
        .definitions
        .iter()
        .filter(|row| row.eligibility == Eligibility::Eligible)
        .map(|row| row.registry_name.as_str())
        .collect::<BTreeSet<_>>();
    names
        .into_iter()
        .filter(|name| !supported.contains(name))
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// This world's descriptor rows for cards printed in `sets`, including
/// reprints, sorted by name. Unknown set codes contribute no cards.
pub fn set_cards(sets: &[&str]) -> Vec<PoolDefinition> {
    let cards_printed_in = card_sets().cards_printed_in;
    definitions_in_sets(sets.iter().filter_map(|set| cards_printed_in(set)))
        .cloned()
        .collect()
}

/// Eligible names for a format's printing index. Every set code must be recognized
/// so a typo cannot silently narrow a card list.
#[cfg(feature = "python")]
pub(crate) fn format_card_names(
    sets: &[String],
    include_basics: bool,
    lookup: impl Fn(&str) -> Option<&'static BTreeSet<&'static str>>,
    missing: impl Fn(&str) -> String,
) -> Result<Vec<String>, ContentError> {
    if sets.is_empty() {
        return Err(ContentError(
            "sets must contain at least one set code".into(),
        ));
    }
    let sets = sets
        .iter()
        .map(|set| lookup(set).ok_or_else(|| ContentError(missing(set))))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(definitions_in_sets(sets.into_iter())
        .filter(|row| row.eligibility == Eligibility::Eligible)
        .filter(|row| include_basics || !crate::format::basics()[row.card_def_id.0 as usize])
        .map(|row| row.registry_name.clone())
        .collect())
}

fn definitions_in_sets(
    sets: impl Iterator<Item = &'static BTreeSet<&'static str>>,
) -> impl Iterator<Item = &'static PoolDefinition> {
    let keys = sets.flatten().copied().collect::<HashSet<_>>();
    world_pool()
        .definitions
        .iter()
        .filter(move |row| row.key.as_deref().is_some_and(|key| keys.contains(key)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defined_cards_are_supported_and_decks_report_the_rest() {
        assert!(supports_card("Avatar Enthusiasts"));
        assert!(supports_card("Forest"));
        assert!(supports_card("Lightning Bolt"));
        assert!(supports_card("Water Tribe Rallier"));
        assert!(supports_card("Counterspell"));
        assert!(!supports_card("Crossroads of Destiny"));
        assert!(!supports_card("Not A Card"));
        let deck = [
            "Forest",
            "Avatar Enthusiasts",
            "Water Tribe Rallier",
            "Forest",
        ];
        assert!(unsupported_cards(deck).is_empty());
    }

    #[test]
    fn world_identity_names_the_card_digest() {
        let identity = world_identity();
        assert_eq!(
            identity.card_digest,
            default_content_pack().content_digest()
        );
        assert_eq!(identity.card_digest, world_pool().content_digest);
    }

    #[test]
    fn set_filter_includes_reprints() {
        let names = |sets: &[&str]| {
            set_cards(sets)
                .into_iter()
                .map(|row| row.registry_name)
                .collect::<Vec<_>>()
        };
        let tla = names(&["tla"]);
        assert!(tla.contains(&"Avatar Enthusiasts".to_owned()));
        assert!(tla.contains(&"Forest".to_owned()));
        assert!(tla.contains(&"Lightning Strike".to_owned()));
        assert!(!tla.contains(&"Pop Quiz".to_owned()));
        let with_basics = names(&["tla", "lea"]);
        assert_eq!(
            with_basics.iter().filter(|name| *name == "Forest").count(),
            1
        );
        assert!(with_basics.contains(&"Avatar Enthusiasts".to_owned()));
        assert!(names(&["zzz"]).is_empty());
    }
}
