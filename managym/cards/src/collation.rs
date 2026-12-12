//! Per-set Play Booster tables, parsed from `collation/<set>.json` and joined
//! to definition keys through the printing records, the one `oracle_id -> key`
//! authority. Authoring a card admits it here without touching the JSON.

use std::{collections::HashMap, sync::OnceLock};

use managym_state::collation::{Booster, CollationCard, SetCollation, Sheet, Variant};
use serde::Deserialize;

use crate::printings::keys_by_oracle_id;

const SOURCES: &[(&str, &str)] = &[
    ("dft", include_str!("collation/dft.json")),
    ("ecl", include_str!("collation/ecl.json")),
    ("eoe", include_str!("collation/eoe.json")),
    ("fdn", include_str!("collation/fdn.json")),
    ("fin", include_str!("collation/fin.json")),
    ("fra", include_str!("collation/fra.json")),
    ("hob", include_str!("collation/hob.json")),
    ("msh", include_str!("collation/msh.json")),
    ("sos", include_str!("collation/sos.json")),
    ("spm", include_str!("collation/spm.json")),
    ("tdm", include_str!("collation/tdm.json")),
    ("tla", include_str!("collation/tla.json")),
    ("tmt", include_str!("collation/tmt.json")),
    ("vow", include_str!("collation/vow.json")),
];

#[derive(Deserialize)]
struct File {
    cards: Vec<FileCard>,
    boosters: FileBoosters,
}

#[derive(Deserialize)]
struct FileCard {
    oracle_id: String,
    name: String,
    colors: String,
}

#[derive(Deserialize)]
struct FileBoosters {
    paper: FileBooster,
    arena: FileArena,
}

/// `"paper"` when Arena packs are laid out like paper packs.
#[derive(Deserialize)]
#[serde(untagged)]
enum FileArena {
    SameAsPaper(#[allow(dead_code)] String),
    Booster(FileBooster),
}

#[derive(Deserialize)]
struct FileBooster {
    variants: Vec<FileVariant>,
    sheets: HashMap<String, FileSheet>,
}

#[derive(Deserialize)]
struct FileVariant {
    weight: u64,
    draws: Vec<(String, u32)>,
}

#[derive(Deserialize)]
struct FileSheet {
    balance_colors: bool,
    fixed: bool,
    allow_duplicates: bool,
    cards: Vec<(usize, u64)>,
}

/// Every checked-in collation, sorted by set code.
pub fn collations() -> &'static [SetCollation] {
    static COLLATIONS: OnceLock<Vec<SetCollation>> = OnceLock::new();
    COLLATIONS.get_or_init(|| {
        let keys = keys_by_oracle_id();
        SOURCES
            .iter()
            .map(|&(set, text)| parse(set, text, &keys))
            .collect()
    })
}

fn parse(set: &'static str, text: &str, keys: &HashMap<&str, &'static str>) -> SetCollation {
    let file: File =
        serde_json::from_str(text).unwrap_or_else(|error| panic!("{set} collation: {error}"));
    let cards = file
        .cards
        .into_iter()
        .map(|card| CollationCard {
            key: keys.get(card.oracle_id.as_str()).copied(),
            name: card.name,
            colors: card.colors.chars().fold(0, |mask, color| {
                mask | 1 << "WUBRG".find(color).expect("color letter")
            }),
        })
        .collect();
    let paper = booster(file.boosters.paper);
    let arena = match file.boosters.arena {
        FileArena::SameAsPaper(_) => paper.clone(),
        FileArena::Booster(file) => booster(file),
    };
    SetCollation {
        set,
        cards,
        paper,
        arena,
    }
}

fn booster(file: FileBooster) -> Booster {
    let mut names: Vec<_> = file.sheets.keys().cloned().collect();
    names.sort();
    let index = |name: &String| names.iter().position(|n| n == name).expect("sheet name");
    let variants = file
        .variants
        .iter()
        .map(|variant| Variant {
            weight: variant.weight,
            draws: variant
                .draws
                .iter()
                .map(|(name, count)| (index(name), *count))
                .collect(),
        })
        .collect();
    let sheets = names
        .iter()
        .map(|name| {
            let sheet = &file.sheets[name];
            Sheet {
                balance_colors: sheet.balance_colors,
                fixed: sheet.fixed,
                allow_duplicates: sheet.allow_duplicates,
                cards: sheet.cards.clone(),
            }
        })
        .collect();
    Booster { variants, sheets }
}
