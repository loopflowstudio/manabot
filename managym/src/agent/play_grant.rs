//! The public cost and terms of an exact card's play permission, shared by policy inputs.
use super::observation::CastPermissionData;
use crate::{
    flow::cast_permission::PlayGrant,
    state::{
        card::PrintedCharacteristics,
        game_object::PlayerId,
        mana::{ManaCost, ManaSpending},
        permission::{LeaveStack, PlayCost, PlayDuration, PlayKeyword},
    },
    Game,
};

impl CastPermissionData {
    pub(crate) fn from_grant(
        game: &Game,
        grant: &PlayGrant,
        caster: PlayerId,
        face: &PrintedCharacteristics,
    ) -> Self {
        Self {
            player_id: game.state.players[caster.0].id.0 as i32,
            cost: grant.cast_cost(face),
            this_turn: grant.until == PlayDuration::ThisTurn,
            through_next_turn: grant.until == PlayDuration::ThroughYourNextTurn,
            own_turn_only: grant.terms.own_turn_only,
            after_turn: grant.after_turn(),
            source_permanent_id: grant.source.and_then(|source| {
                game.lookup_current_permanent(source)
                    .ok()
                    .and_then(|id| game.permanent_event_ref(id))
                    .map(|object| object.entity.0 as i32)
            }),
            flash: grant.terms.flash,
            any_mana: grant.terms.spending == Some(ManaSpending::AnyType),
            waterbend: grant.terms.cost == PlayCost::WaterbendManaValue,
            foretold: grant.is_keyword(PlayKeyword::Foretold),
            follows_source_controller: grant.follows_source_controller(),
            flashback: grant.terms.leave_stack == LeaveStack::Exile
                && !grant.is_keyword(PlayKeyword::Harmonize),
            harmonize: grant.is_keyword(PlayKeyword::Harmonize),
            on_adventure: grant.is_keyword(PlayKeyword::Adventure),
            prepared: grant.is_keyword(PlayKeyword::Prepared),
            face_down: !grant.is_keyword(PlayKeyword::Foretold)
                && game.is_face_down_in_exile(grant.object),
            play_lands: grant.terms.play_lands,
            pay_life: grant.terms.cost == PlayCost::PayLifeManaValue,
            put_lore_counter_on_source: grant.terms.condition
                == Some(
                    crate::state::ability::Condition::PutCounterOnSourceThisTurn {
                        kind: Some(crate::state::permanent::CounterKind::Lore),
                    },
                )
                && grant.source.is_some_and(|source| {
                    game.state.turn.put_counter_on(
                        caster,
                        source,
                        Some(crate::state::permanent::CounterKind::Lore),
                    )
                }),
            until_your_next_end_step: grant.until == PlayDuration::UntilYourNextEndStep,
            one_of: grant.group.is_some(),
            condition: grant.terms.condition.as_ref().map(|condition| {
                crate::agent::ability_description::condition_text("permanent", condition)
            }),
            cost_increase: grant.terms.cost_increase.clone(),
            lands_enter_tapped: grant.terms.lands_enter_tapped,
            warped: grant.terms.warped,
        }
    }
}

/// One play grant's terms as learning tokens. The TLA terms are a fixed
/// tuple; later terms follow it only when set, in a stable order (adventure,
/// source-controller, flashback), and the named [`PlayGrantExtension`]
/// closes the sequence, so a grant without later terms keeps the tokens it
/// had when those terms did not exist.
pub(crate) struct PlayGrantTerms<'a> {
    terms: PlayGrantBase<'a>,
    on_adventure: bool,
    follows_source_controller: bool,
    flashback: bool,
    extension: Option<PlayGrantExtension<'a>>,
}

type PlayGrantBase<'a> = (
    bool,
    &'a Option<ManaCost>,
    bool,
    bool,
    bool,
    Option<u32>,
    bool,
    bool,
    bool,
    bool,
    bool,
);

/// Grant terms added after the positional tuple, each omitted when unset.
#[derive(Default, PartialEq, serde::Serialize)]
pub(crate) struct PlayGrantExtension<'a> {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) prepared: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) face_down: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) condition: Option<&'a str>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) play_lands: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) pay_life: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) put_lore_counter_on_source: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) until_your_next_end_step: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) one_of: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cost_increase: Option<&'a ManaCost>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) lands_enter_tapped: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) warped: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) harmonize: bool,
}

impl<'a> PlayGrantTerms<'a> {
    pub(crate) fn of(grant: &'a CastPermissionData, viewer: i32) -> Self {
        let CastPermissionData {
            player_id,
            cost,
            this_turn,
            through_next_turn,
            own_turn_only,
            after_turn,
            follows_source_controller,
            flashback,
            source_permanent_id,
            flash,
            any_mana,
            waterbend,
            foretold,
            on_adventure,
            prepared,
            face_down,
            play_lands,
            pay_life,
            put_lore_counter_on_source,
            until_your_next_end_step,
            one_of,
            condition,
            cost_increase,
            lands_enter_tapped,
            warped,
            harmonize,
        } = grant;
        let extension = PlayGrantExtension {
            prepared: *prepared,
            face_down: *face_down,
            condition: condition.as_deref(),
            play_lands: *play_lands,
            pay_life: *pay_life,
            put_lore_counter_on_source: *put_lore_counter_on_source,
            until_your_next_end_step: *until_your_next_end_step,
            one_of: *one_of,
            cost_increase: cost_increase.as_ref(),
            lands_enter_tapped: *lands_enter_tapped,
            warped: *warped,
            harmonize: *harmonize,
        };
        Self {
            terms: (
                *player_id == viewer,
                cost,
                *this_turn,
                *through_next_turn,
                *own_turn_only,
                *after_turn,
                source_permanent_id.is_some(),
                *flash,
                *any_mana,
                *waterbend,
                *foretold,
            ),
            on_adventure: *on_adventure,
            follows_source_controller: *follows_source_controller,
            flashback: *flashback,
            extension: (extension != PlayGrantExtension::default()).then_some(extension),
        }
    }

    /// How many later terms follow the TLA tuple.
    fn tail(&self) -> usize {
        if self.extension.is_some() {
            4
        } else if self.flashback {
            3
        } else if self.follows_source_controller {
            2
        } else {
            usize::from(self.on_adventure)
        }
    }

    /// Whether the grant carries terms the card columns do not.
    pub(crate) fn has_tail(&self) -> bool {
        self.tail() > 0
    }
}

impl serde::Serialize for PlayGrantTerms<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let tail = self.tail();
        if tail == 0 {
            return self.terms.serialize(serializer);
        }
        let mut tuple = serializer.serialize_tuple(tail + 1)?;
        tuple.serialize_element(&self.terms)?;
        for flag in [
            self.on_adventure,
            self.follows_source_controller,
            self.flashback,
        ]
        .into_iter()
        .take(tail.min(3))
        {
            tuple.serialize_element(&flag)?;
        }
        if let Some(extension) = &self.extension {
            tuple.serialize_element(extension)?;
        }
        tuple.end()
    }
}
