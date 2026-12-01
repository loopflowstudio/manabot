//! The world pool: one descriptor row per catalog definition, with its support.
//!
//! The pool ([`world_pool`], named [`crate::world::WORLD_POOL`]) describes the
//! catalog ([`default_content_pack`]), so it shares the catalog's `CardDefId`s
//! and digest; deck import and admission read only it. A defined card is
//! eligible regardless of known rules bugs;
//! tokens, back faces and rules fixtures are never deck entries. Setup
//! construction policy belongs to the admission caller, not this catalog.

use std::sync::OnceLock;

use super::{
    content_pack::{default_content_pack, ContentPack, DefinitionKind},
    ContentError,
};
use crate::state::card::CardDefId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eligibility {
    Eligible,
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct PoolDefinition {
    pub card_def_id: CardDefId,
    /// Definition key when assigned.
    pub key: Option<String>,
    /// Scryfall card-object id of the definition's printing.
    pub scryfall_id: Option<String>,
    pub registry_name: String,
    pub kind: DefinitionKind,
    pub fixture: bool,
    pub eligibility: Eligibility,
    pub reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ContentPool {
    pub content_digest: String,
    /// Sorted by registry name.
    pub definitions: Vec<PoolDefinition>,
}

pub(crate) fn describe_pack(content: &ContentPack) -> ContentPool {
    let mut definitions = content
        .definition_entries()
        .map(|(card_def_id, definition)| {
            let kind = content.definition_kind(card_def_id).expect("catalog row");
            let fixture = content.is_fixture(card_def_id);
            let reason = match kind {
                DefinitionKind::Emblem => Some("An emblem in the command zone"),
                DefinitionKind::Token => Some("A token, created by its card; not a deck entry"),
                DefinitionKind::BackFace => {
                    Some("The back face of a double-faced card; not a deck entry")
                }
                DefinitionKind::MeldResult => Some("A meld result formed on the battlefield"),
                DefinitionKind::Card if fixture => Some("A rules fixture, not a printed card"),
                DefinitionKind::Card => None,
            };
            PoolDefinition {
                card_def_id,
                key: (!definition.key.is_empty()).then(|| definition.key.to_owned()),
                scryfall_id: definition.scryfall_id.map(str::to_owned),
                registry_name: definition.registry_name().into(),
                kind,
                fixture,
                eligibility: if reason.is_none() {
                    Eligibility::Eligible
                } else {
                    Eligibility::Unsupported
                },
                reason: reason.map(str::to_owned),
            }
        })
        .collect::<Vec<_>>();
    definitions.sort_by(|a, b| a.registry_name.cmp(&b.registry_name));
    ContentPool {
        content_digest: content.content_digest(),
        definitions,
    }
}

/// Every catalog card and whether the world supports it for deck entry.
pub fn world_pool() -> &'static ContentPool {
    static POOL: OnceLock<ContentPool> = OnceLock::new();
    POOL.get_or_init(|| describe_pack(default_content_pack()))
}

/// The pool by its public name; only [`crate::world::WORLD_POOL`] exists.
pub fn content_pool(name: &str) -> Result<&'static ContentPool, ContentError> {
    if name == crate::world::WORLD_POOL {
        Ok(world_pool())
    } else {
        Err(ContentError(format!("unknown content pool {name:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cards::deck_admission::admit_in_world,
        flow::state_edit::validate_edit_card_in,
        state::{
            card::{CardDefinition, MeldResultDefinition, PrintedCharacteristics},
            deck::Deck,
        },
    };

    fn row<'a>(pool: &'a ContentPool, name: &str) -> &'a PoolDefinition {
        pool.definitions
            .iter()
            .find(|d| d.registry_name == name)
            .unwrap()
    }

    #[test]
    fn descriptor_joins_catalog_ids_and_rejects_unknown_pool() {
        let pool = content_pool(crate::world::WORLD_POOL).unwrap();
        let content = default_content_pack();
        assert_eq!(pool.content_digest, content.content_digest());
        assert_eq!(pool.definitions.len(), content.len());
        let avatar = row(pool, "Avatar Enthusiasts");
        assert_eq!(avatar.eligibility, Eligibility::Eligible);
        assert_eq!(
            Some(avatar.card_def_id),
            content.definition_id("Avatar Enthusiasts")
        );
        // Every defined card is in the world pool, whatever its set.
        assert_eq!(row(pool, "Pop Quiz").eligibility, Eligibility::Eligible);
        assert_eq!(row(pool, "Counterspell").eligibility, Eligibility::Eligible);
        let cat_gator = row(pool, "Cat-Gator");
        assert_eq!(cat_gator.eligibility, Eligibility::Eligible);
        assert!(cat_gator.reason.is_none());
        assert_eq!(row(pool, "Ally").eligibility, Eligibility::Unsupported);
        let fixture = row(pool, "Crossroads of Destiny");
        assert_eq!(fixture.eligibility, Eligibility::Unsupported);
        assert!(fixture.key.is_none());
        assert!(content_pool("missing-pool").is_err());
        assert!(content_pool("tla-baseline-v1").is_err());
    }

    #[test]
    fn keyed_meld_result_cannot_enter_a_deck_or_be_edited_onto_the_battlefield() {
        const NAME: &str = "Keyed Meld Result";
        let mut pack = default_content_pack().clone();
        pack.register_meld_result(MeldResultDefinition {
            key: "fin.keyed_meld_result",
            scryfall_id: "keyed-meld-printing",
            printed: PrintedCharacteristics {
                name: NAME.into(),
                ..Default::default()
            },
        });
        let pool = describe_pack(&pack);
        let result = row(&pool, NAME);
        assert_eq!(result.key.as_deref(), Some("fin.keyed_meld_result"));
        assert_eq!(result.kind, DefinitionKind::MeldResult);
        assert_eq!(result.eligibility, Eligibility::Unsupported);
        assert_eq!(
            result.reason.as_deref(),
            Some("A meld result formed on the battlefield")
        );
        let deck = Deck::new([(NAME.into(), 1)].into(), Default::default());
        let issues = admit_in_world(&pool, &deck);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, "unsupported");
        assert!(validate_edit_card_in(&pack, NAME, None)
            .unwrap_err()
            .0
            .ends_with("is not a front-face card"));
    }

    #[test]
    fn keyed_fixture_keeps_its_flag_on_both_faces() {
        let mut pack = default_content_pack().clone();
        pack.register_fixture(CardDefinition {
            key: "fin.keyed_fixture",
            scryfall_id: "keyed-fixture-printing",
            printed: PrintedCharacteristics {
                name: "Keyed Fixture".into(),
                ..Default::default()
            },
            back_face: Some(Box::new(PrintedCharacteristics {
                name: "Keyed Fixture Back".into(),
                ..Default::default()
            })),
        });
        let pool = describe_pack(&pack);
        let front = row(&pool, "Keyed Fixture");
        let back = row(&pool, "Keyed Fixture Back");
        assert_eq!(front.key.as_deref(), Some("fin.keyed_fixture"));
        assert_eq!(front.scryfall_id.as_deref(), Some("keyed-fixture-printing"));
        assert_eq!(front.kind, DefinitionKind::Card);
        assert_eq!(back.kind, DefinitionKind::BackFace);
        assert!(front.fixture && back.fixture);
        assert_eq!(front.eligibility, Eligibility::Unsupported);
        assert_eq!(back.eligibility, Eligibility::Unsupported);
        assert_eq!(
            front.reason.as_deref(),
            Some("A rules fixture, not a printed card")
        );
        assert_eq!(
            back.reason.as_deref(),
            Some("The back face of a double-faced card; not a deck entry")
        );
    }
}
