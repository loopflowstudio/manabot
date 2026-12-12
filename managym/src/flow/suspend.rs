//! Suspend (CR 702.62): a card in exile with suspend and a time counter, and
//! the two abilities that function while it is there.

use crate::{
    flow::game::Game,
    state::{
        ability::{
            Actor, CastFrom, CastWindow, Effect, InlineTrigger, ObjectSelector, TriggerCarrier,
            TriggerCondition, TriggerRuleBody, TriggerSubject, TurnStep,
        },
        card::{Keyword, Keywords},
        effect::{Affected, EffectDuration, Modification},
        game_object::{AbilitySource, ObjectId, PlayerId},
        permanent::CounterKind,
        permission::PlayKeyword,
        zone::ZoneType,
    },
};

impl Game {
    /// Whether `object` has suspend: the keyword, the printed static, or one
    /// gained in exile.
    fn has_suspend(&self, object: ObjectId) -> bool {
        self.state[object].keywords.has(Keyword::Suspend)
            || self.state[object].suspend().is_some()
            || self.state.effects.on(object).any(|record| {
                matches!(&record.modification, Modification::AddKeywords(keywords)
                    if keywords.has(Keyword::Suspend))
            })
    }

    fn time_counters(&self, object: ObjectId) -> i32 {
        self.state
            .object_counters
            .get(&object)
            .map_or(0, |counters| counters.get(CounterKind::Time))
    }

    /// "At the beginning of your upkeep, if this card is suspended, remove a
    /// time counter from it" (CR 702.62a), once for each suspended card the
    /// active player owns.
    pub(crate) fn queue_suspend_upkeep(&mut self) {
        if self.state.object_counters.is_empty() {
            return;
        }
        let active = self.active_player();
        let suspended: Vec<ObjectId> = self
            .state
            .object_counters
            .keys()
            .copied()
            .filter(|&object| {
                self.state.zones.zone_of(object) == Some(ZoneType::Exile)
                    && self.state[object].owner == active
                    && self.time_counters(object) > 0
                    && self.has_suspend(object)
            })
            .collect();
        for object in suspended {
            self.enqueue_suspend_trigger(
                object,
                active,
                TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                Effect::remove_counter(ObjectSelector::This, CounterKind::Time),
            );
        }
    }

    /// Remove up to `amount` `kind` counters from a card in exile and return
    /// how many were removed. Removing a suspended card's last time counter
    /// triggers its cast (CR 702.62a).
    pub(super) fn remove_exiled_counters(
        &mut self,
        object: ObjectId,
        kind: CounterKind,
        amount: i32,
    ) -> i32 {
        if self.state.zones.zone_of(object) != Some(ZoneType::Exile) {
            return 0;
        }
        let Some(counters) = self.state.object_counters.get(&object) else {
            return 0;
        };
        let removed = counters.get(kind).min(amount.max(0));
        if removed == 0 {
            return 0;
        }
        let mut counters = counters.clone();
        counters.change(kind, -removed);
        let last = counters.get(kind) == 0;
        if counters.is_empty() {
            self.state.object_counters.remove(&object);
        } else {
            self.state.object_counters.insert(object, counters);
        }
        if last && kind == CounterKind::Time && self.has_suspend(object) {
            let mut window = CastWindow::new(CastFrom::Objects(ObjectSelector::This)).free();
            window.play_lands = true;
            window.keyword = Some(PlayKeyword::Suspend);
            let owner = self.state[object].owner;
            self.enqueue_suspend_trigger(
                object,
                owner,
                TriggerCondition::LastCounterRemoved {
                    subject: TriggerSubject::This,
                    kind: CounterKind::Time,
                },
                Effect::MayCast(Box::new(window)),
            );
        }
        removed
    }

    fn enqueue_suspend_trigger(
        &mut self,
        object: ObjectId,
        owner: PlayerId,
        condition: TriggerCondition,
        effect: Effect,
    ) {
        let source = AbilitySource::new(object, self.state.live(object));
        self.enqueue_inline_trigger(
            source,
            owner,
            InlineTrigger {
                event: TriggerCarrier::Condition(condition),
                body: TriggerRuleBody::new(vec![effect]),
            },
            None,
        );
    }

    /// "It gains haste until you lose control of the spell or the permanent
    /// it becomes" (CR 702.62a); dash grants haste for as long as the permanent exists (CR 702.109a).
    pub(super) fn grant_cast_haste(
        &mut self,
        object: ObjectId,
        controller: PlayerId,
        duration: EffectDuration,
    ) {
        self.apply_continuous(
            None,
            controller,
            [Affected::Object(object)],
            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
            duration,
        );
    }
}
