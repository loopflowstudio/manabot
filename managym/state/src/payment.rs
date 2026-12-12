// payment.rs
// What one cast or activation actually paid (CR 601.2h). `PaymentReceipt` is
// the record a spell on the stack, the permanent it becomes and the frames
// that resolve it share; `ManaOrigin` names the object that produced a unit
// of mana, from the pool (`mana::ManaPool`) through to the receipt;
// `Contribution` names an object that paid a cost with something other than
// mana.

use std::sync::Arc;

use crate::{
    card::{CardDefId, Keywords},
    game_object::{exact, ObjectId},
    mana::{Color, SpendEffect},
};

/// The object whose ability produced a unit of mana: the appearance that was
/// on the battlefield (or was the resolving source) as the mana was made, and
/// what it was defined as then. The appearance may since have left; read what
/// it was from last known information, never from a later appearance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub struct ManaOrigin {
    #[serde(serialize_with = "exact")]
    pub object: ObjectId,
    pub definition: CardDefId,
}

/// One unit of mana as it was spent.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub struct SpentMana {
    /// W/U/B/R/G/C, as `Mana.mana` indexes it.
    pub color: u8,
    /// `None` only for mana no object produced.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<ManaOrigin>,
    /// The unit's spend rider, when it applied to this payment (CR 106.6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<SpendEffect>,
}

/// What was done to an object to pay with it.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
pub enum How {
    Tapped,
    Sacrificed,
    Exiled,
    Discarded,
    Returned,
    Beheld,
    /// A creature that took `-1/-1` counters to pay a blight cost (CR 701.68a);
    /// one contribution per counter.
    Blighted,
    /// A permanent exerted to pay an ability cost (CR 701.43a).
    Exerted,
    /// An object a cost only has its payer choose.
    Chosen,
    /// A card put on the bottom of its owner's library as a cost (CR 118.1).
    LibraryBottom,
    /// An Equipment unattached from the source to pay a cost (CR 701.3d).
    Unattached,
}

/// The part of the cost an object paid.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
pub enum Toward {
    /// The spell's or ability's own stated cost.
    Printed,
    /// {1} of a waterbend cost.
    Waterbend,
    /// A crew cost (CR 702.122a).
    Crew,
    /// A saddle cost (CR 702.171a).
    Saddle,
    /// A cost paid rather than the mana cost (CR 118.9).
    Alternative,
    /// {1} or one mana of the tapped creature's color (CR 702.51a).
    Convoke,
    /// {1} for the tapped artifact (CR 702.126a).
    Improvise,
    /// {1} for the card exiled from a graveyard (CR 702.66a).
    Delve,
    /// The permanent sacrificed to bargain (CR 702.166a).
    Bargain,
    /// The Food sacrificed or the cards exiled to forage (CR 701.61a).
    Forage,
    /// The creature tapped to station (CR 702.184a).
    Station,
    /// A card reserved for a printed cost that exiles cards from a graveyard.
    GraveyardExile,
    /// The creature tapped to teamwork (CR 702.194a).
    Teamwork,
    /// A card exiled to pay the cost of a spell whose permanent is linked to it
    /// (CR 607.2a): "behold a Kithkin and exile it".
    LinkedExile,
    /// The creature sacrificed to casualty (CR 702.153a).
    Casualty,
    /// A creature tapped to conspire (CR 702.78a).
    Conspire,
    /// The creature tapped to harmonize (CR 702.180a-b).
    Harmonize,
    /// The creature returned to beam up a spell (CR 702.196a), which a
    /// creature that can't be beamed up can't pay (CR 702.196b).
    BeamMeUp,
    /// The unblocked attacker returned to hand to activate ninjutsu (CR 702.49a).
    Ninjutsu,
}

impl Toward {
    /// A tap chosen as one of a counted set and made as the payment
    /// completes.
    pub fn is_counted_tap(self) -> bool {
        matches!(
            self,
            Self::Printed | Self::Station | Self::Conspire | Self::Harmonize
        )
    }
}

/// An object that paid part of a cost instead of, or beside, mana. `object`
/// is the exact appearance that paid: the permanent tapped or sacrificed, the
/// card in hand that was discarded or exiled. It may since have left; read
/// what it was from last known information, never from a later appearance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub struct Contribution {
    #[serde(serialize_with = "exact")]
    pub object: ObjectId,
    pub how: How,
    pub toward: Toward,
    /// How many units of mana the receipt held when the object was chosen:
    /// its place among the mana in the order paid.
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub after_mana: u16,
}

/// One thing that paid toward a cost, as `PaymentReceipt::in_order` yields
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaidWith<'a> {
    Mana(&'a SpentMana),
    Object(&'a Contribution),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
struct Paid {
    mana: Vec<SpentMana>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    contributions: Vec<Contribution>,
    #[serde(skip_serializing_if = "crate::is_zero")]
    life: u32,
    /// The play permission whose keyword cost paid for the cast (mayhem).
    #[serde(skip_serializing_if = "Option::is_none")]
    cast_with: Option<crate::permission::PlayKeyword>,
    /// The creature type chosen while paying (CR 601.2b).
    #[serde(skip_serializing_if = "Option::is_none")]
    creature_type: Option<String>,
    /// The defender of the attacker returned to pay ninjutsu (CR 702.49a).
    #[serde(skip_serializing_if = "Option::is_none")]
    attack_target: Option<crate::game_object::AttackTarget>,
}

static NOTHING: Paid = Paid {
    mana: Vec::new(),
    contributions: Vec::new(),
    life: 0,
    cast_with: None,
    creature_type: None,
    attack_target: None,
};

/// What one payment spent: one entry per unit of mana in spend order, the
/// objects that paid otherwise in the order they were chosen, each placed
/// among the mana by `Contribution::after_mana`, and the life paid. A cast spell
/// keeps it for "mana spent to cast", converge and spend riders; it never
/// reads the printed cost. Contributions are a separate list, so mana spent
/// never counts a tapped or sacrificed object.
///
/// Its holders share one record: a clone is a reference, and an empty receipt
/// allocates nothing. Only the payment in progress appends to it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PaymentReceipt(Option<Arc<Paid>>);

impl PaymentReceipt {
    /// Nothing was spent.
    pub const NONE: Self = Self(None);

    /// A shared empty receipt for borrowers.
    pub fn none() -> &'static Self {
        static NONE: PaymentReceipt = PaymentReceipt::NONE;
        &NONE
    }

    fn paid(&self) -> &Paid {
        self.0.as_deref().unwrap_or(&NOTHING)
    }

    /// Visit every `ObjectId` referenced by this receipt. Exhaustive
    /// destructuring ensures any new id-bearing field on `Paid`, `SpentMana`,
    /// `ManaOrigin` or `Contribution` is accounted for.
    pub fn visit_referenced_objects(&self, mut visit: impl FnMut(ObjectId)) {
        let Some(paid) = self.0.as_deref() else {
            return;
        };
        let Paid {
            mana,
            contributions,
            life: _,
            cast_with: _,
            creature_type: _,
            attack_target: _,
        } = paid;
        for SpentMana {
            color: _,
            source,
            effect: _,
        } in mana
        {
            if let Some(ManaOrigin {
                object,
                definition: _,
            }) = source
            {
                visit(*object);
            }
        }
        for Contribution {
            object,
            how: _,
            toward: _,
            after_mana: _,
        } in contributions
        {
            visit(*object);
        }
    }

    /// Nothing was paid: no mana, no contributing object and no life.
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// The units spent, in spend order.
    pub fn mana(&self) -> &[SpentMana] {
        &self.paid().mana
    }

    /// CR 707.10: a spell copy carries the original's contributing objects
    /// and whether its mayhem cost was paid, but was never cast, so it keeps
    /// neither the original's mana nor its web-slinging payment.
    pub fn without_mana(&self) -> Self {
        let mut receipt = Self::default();
        for paid in self.contributions().iter().filter(|paid| {
            !matches!(
                paid.toward,
                Toward::Alternative | Toward::BeamMeUp | Toward::LinkedExile
            )
        }) {
            receipt.contribute(paid.object, paid.how, paid.toward);
        }
        receipt.pay_life(self.life());
        if let Some(keyword) = self.paid().cast_with {
            receipt.cast_with(keyword);
        }
        if let Some(name) = self.creature_type() {
            receipt.choose_creature_type(name);
        }
        receipt
    }

    /// Record the defender the returned attacker was attacking (CR 702.49a).
    pub fn attack_target_returned(&mut self, target: Option<crate::game_object::AttackTarget>) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).attack_target = target;
    }

    /// The defender of the attacker returned to pay ninjutsu, if any.
    pub fn returned_attack_target(&self) -> Option<crate::game_object::AttackTarget> {
        self.paid().attack_target
    }

    /// Record the creature type chosen as a cost was paid.
    pub fn choose_creature_type(&mut self, name: &str) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).creature_type =
            Some(name.to_owned());
    }

    /// The creature type chosen while paying, if any.
    pub fn creature_type(&self) -> Option<&str> {
        self.paid().creature_type.as_deref()
    }

    /// Record that the cast was paid with `keyword`'s cost (CR 118.9).
    pub fn cast_with(&mut self, keyword: crate::permission::PlayKeyword) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).cast_with = Some(keyword);
    }

    /// The keyword whose cost paid for the cast, if any.
    pub fn cast_keyword(&self) -> Option<crate::permission::PlayKeyword> {
        self.paid().cast_with
    }

    /// Whether the spell was cast paying `keyword`'s cost.
    pub fn was_cast_with(&self, keyword: crate::permission::PlayKeyword) -> bool {
        self.paid().cast_with == Some(keyword)
    }

    /// Remove a payment marker that a spell copy does not inherit.
    pub fn clear_cast_keyword(&mut self, keyword: crate::permission::PlayKeyword) {
        if self.was_cast_with(keyword) {
            if let Some(paid) = &mut self.0 {
                Arc::make_mut(paid).cast_with = None;
            }
        }
    }

    /// Append the units one spending choice committed.
    pub fn record_mana(&mut self, units: impl IntoIterator<Item = SpentMana>) {
        let mut units = units.into_iter().peekable();
        if units.peek().is_some() {
            Arc::make_mut(self.0.get_or_insert_with(Default::default))
                .mana
                .extend(units);
        }
    }

    /// The objects that paid other than with mana, in the order chosen.
    pub fn contributions(&self) -> &[Contribution] {
        &self.paid().contributions
    }

    /// The objects that paid `toward` by being `how`, in the order chosen.
    pub fn contributed(&self, how: How, toward: Toward) -> impl Iterator<Item = ObjectId> + '_ {
        self.contributions()
            .iter()
            .filter(move |paid| paid.how == how && paid.toward == toward)
            .map(|paid| paid.object)
    }

    /// Whether any object paid toward `toward`.
    pub fn paid_toward(&self, toward: Toward) -> bool {
        self.contributions()
            .iter()
            .any(|paid| paid.toward == toward)
    }

    /// The objects that paid by being `how`, toward any part of the cost, in
    /// the order chosen (`How::Sacrificed`: what this payment sacrifices as it
    /// completes).
    pub fn paid_as(&self, how: How) -> impl Iterator<Item = ObjectId> + '_ {
        self.contributions()
            .iter()
            .filter(move |paid| paid.how == how)
            .map(|paid| paid.object)
    }

    /// What the spell's or ability's own text means by "the sacrificed
    /// creature": its costs' objects, never the casualty creature, which
    /// belongs to the casualty ability alone (CR 702.153a).
    pub fn referred_as(&self, how: How) -> impl Iterator<Item = ObjectId> + '_ {
        self.contributions()
            .iter()
            .filter(move |paid| paid.how == how && paid.toward != Toward::Casualty)
            .map(|paid| paid.object)
    }

    /// Record the object one payment choice committed, after the mana
    /// already on the receipt.
    pub fn contribute(&mut self, object: ObjectId, how: How, toward: Toward) {
        let paid = Arc::make_mut(self.0.get_or_insert_with(Default::default));
        let after_mana = paid.mana.len() as u16;
        paid.contributions.push(Contribution {
            object,
            how,
            toward,
            after_mana,
        });
    }

    /// Each unit of mana and each contributing object, in the order paid.
    pub fn in_order(&self) -> impl Iterator<Item = PaidWith<'_>> + '_ {
        let paid = self.paid();
        let mut objects = paid.contributions.iter().peekable();
        let mut mana = paid.mana.iter();
        let mut spent = 0u16;
        std::iter::from_fn(move || {
            if let Some(object) = objects.next_if(|object| object.after_mana <= spent) {
                return Some(PaidWith::Object(object));
            }
            match mana.next() {
                Some(unit) => {
                    spent += 1;
                    Some(PaidWith::Mana(unit))
                }
                None => objects.next().map(PaidWith::Object),
            }
        })
    }

    /// The life paid as part of the cost (CR 119.4).
    pub fn life(&self) -> u32 {
        self.paid().life
    }

    /// Record `life` paid as part of the cost.
    pub fn pay_life(&mut self, life: u32) {
        if life > 0 {
            Arc::make_mut(self.0.get_or_insert_with(Default::default)).life += life;
        }
    }

    /// "The amount of mana spent to cast" it.
    pub fn total(&self) -> u16 {
        self.mana().len() as u16
    }

    /// Amounts by W/U/B/R/G/C.
    pub fn amounts(&self) -> [u8; 6] {
        let mut amounts = [0u8; 6];
        for unit in self.mana() {
            amounts[unit.color as usize] += 1;
        }
        amounts
    }

    /// Converge (an ability word, CR 207.2c): the number of colors of mana
    /// spent; colorless is not a color (CR 105.1).
    pub fn colors(&self) -> u8 {
        self.amounts()[..Color::Colorless as usize]
            .iter()
            .filter(|amount| **amount > 0)
            .count() as u8
    }

    /// +1/+1 counters the spell's permanent enters with: one for each unit
    /// whose `CreatureEntersWithPlusOneCounter` rider applied.
    pub fn entry_counters(&self) -> u8 {
        self.mana()
            .iter()
            .filter(|unit| {
                matches!(
                    unit.effect,
                    Some(SpendEffect::CreatureEntersWithPlusOneCounter { .. })
                )
            })
            .count() as u8
    }

    /// Keywords the spell gained from the mana spent on it, which the
    /// permanent it becomes keeps until end of turn (`SpellGainsKeyword`).
    pub fn keywords_gained(&self) -> Keywords {
        let mut gained = Keywords::of(&[]);
        for unit in self.mana() {
            if let Some(SpendEffect::SpellGainsKeyword { keyword, .. }) = unit.effect {
                gained.insert(keyword);
            }
        }
        gained
    }

    /// The origin of each unit whose `CopySpell` rider applied: one copy
    /// trigger apiece, controlled by the caster, from that object.
    pub fn copy_triggers(&self) -> impl Iterator<Item = Option<ManaOrigin>> + '_ {
        self.mana()
            .iter()
            .filter(|unit| matches!(unit.effect, Some(SpendEffect::CopySpell { .. })))
            .map(|unit| unit.source)
    }

    /// The objects whose mana paid, in first-spent order, each once.
    pub fn mana_sources(&self) -> Vec<ManaOrigin> {
        let mut sources = Vec::new();
        for origin in self.mana().iter().filter_map(|unit| unit.source) {
            if !sources.contains(&origin) {
                sources.push(origin);
            }
        }
        sources
    }
}

impl serde::Serialize for PaymentReceipt {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.paid().serialize(serializer)
    }
}

impl crate::walk::Walk for PaymentReceipt {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
        self.paid().walk(v);
    }
}
