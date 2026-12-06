//! One set's Play Booster table: which cards its packs hold and how a pack is
//! drawn. Printing metadata lives outside card definitions, so this table
//! never enters `ContentPack::content_digest()` or `CardDefId` ordering.

/// A card a booster can hold. `key` is `None` until the card is authored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollationCard {
    pub key: Option<&'static str>,
    pub name: String,
    /// Color bits in WUBRG order (white = 1).
    pub colors: u8,
}

/// A weighted pool packs draw from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sheet {
    /// Balance monocolor draws around any multicolor draws to fill missing colors.
    /// On balanced common sheets the counts by color arity preserve card rates.
    pub balance_colors: bool,
    /// Every card on the sheet, weights being copies.
    pub fixed: bool,
    pub allow_duplicates: bool,
    /// `(card index, weight)`; indexes into [`SetCollation::cards`].
    pub cards: Vec<(usize, u64)>,
}

/// One pack layout: `(sheet index, draws)` pairs. Repeated sheets draw independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub weight: u64,
    pub draws: Vec<(usize, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Booster {
    pub variants: Vec<Variant>,
    pub sheets: Vec<Sheet>,
}

/// The paper and Arena boosters of one set over a shared card list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetCollation {
    pub set: &'static str,
    pub cards: Vec<CollationCard>,
    pub paper: Booster,
    pub arena: Booster,
}

impl SetCollation {
    pub fn booster(&self, arena: bool) -> &Booster {
        if arena {
            &self.arena
        } else {
            &self.paper
        }
    }

    /// Card names no definition provides yet.
    pub fn unadmitted(&self) -> impl Iterator<Item = &str> {
        self.cards
            .iter()
            .filter(|card| card.key.is_none())
            .map(|card| card.name.as_str())
    }

    /// Keys of admitted cards.
    pub fn keys(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.cards.iter().filter_map(|card| card.key)
    }
}

impl Booster {
    /// Cards per pack, from the first layout (every layout has the same size).
    pub fn pack_size(&self) -> usize {
        self.variants[0]
            .draws
            .iter()
            .map(|&(_, n)| n as usize)
            .sum()
    }
}
