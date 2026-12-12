//! Viewer-safe effect execution, derived from the native frame and event owners.
//!
//! One exhaustive walk over the suspended caller chain writes the policy
//! occurrence: learning tokens carrying rules payloads and scalar progress, with
//! object identities replaced by slots in an explicit visible-reference table
//! that relation rows join to the same objects legal actions use. The same
//! walk renders the complete text and plain-language summaries, but only when
//! a decision context or capture asks for them: every policy observation runs
//! it without strings. Neither raw game serialization nor storage IDs enter
//! the policy or text view.

use crate::state::permission::PlayCost;
use crate::state::stack_object::TargetAnswers;
use serde::Serialize;

use crate::{
    agent::{
        ability_description::{
            counter_description, effects_description, mana_description, token_copies_description,
        },
        action::AgentError,
        continuation::{kind, ContinuationFrame, VisibleReference},
    },
    cards::{
        content_pack::{default_content_pack, spell_face},
        tokens::TokenWriter,
    },
    flow::{
        decision::{
            pile_members, Decision, DecisionBranch, EffectFrame, FrameCompletion, ResolutionRef,
            RetainedDeparture, SpendCompletion,
        },
        event::GameEvent,
        game::{ActivationSource, CastChoices, DivisionParent, Game, HarmonizeTap, PendingChoice},
        payment::{CostComponent, Operation, Payment},
        proposed_event::{
            EntryFace, EventBatch, EventBinding, ProposedDamageTarget, ProposedEvent, TokenSource,
            ZoneEntry,
        },
        selection_sampling::VisibleObjects,
    },
    state::{
        ability::{ContextRead, Effect, EffectValue},
        card::CardDefId,
        effect::CopyException,
        game_object::{AttachmentTarget, CopiableValues, ObjectId, PermanentLki, PlayerId, Target},
        mana::Mana,
        payment::{Contribution, How, PaymentReceipt, SpentMana, Toward},
        stack_object::{CopiableSpell, Departed, SpellLki, StackObject},
    },
};

mod execution_note;
use execution_note::{
    counted_counters, keyword_and_counter_facts, lki_characteristics_description, ExecutionNote,
};

const KEPT_ON_TOP: &str = "kept on top";
const CHOSEN_INSTRUCTION: &str = "chosen instruction";

const CHOSEN_MODES: &str = "chosen modes";

/// Printed indices in the selected spell program. A single mode already has
/// a catalog join in the frame header.
#[cfg(test)]
pub(crate) fn chosen_spell_modes(frame: &ContinuationFrame) -> impl Iterator<Item = usize> + '_ {
    use crate::cards::tokens::{name_value, TokenKind};
    let label = (TokenKind::Text as u16, name_value(CHOSEN_MODES));
    let tokens = &frame.effect_execution;
    let list = (TokenKind::Structure as u16, name_value("["));
    tokens
        .windows(2)
        .position(|prefix| prefix == [label, list])
        .into_iter()
        .flat_map(|start| &tokens[start + 2..])
        .take_while(|(kind, _)| *kind == TokenKind::Integer as u16)
        .filter_map(|&(_, value)| usize::try_from(value).ok())
}

/// Names emitted by the retained-execution projection, including its return points.
/// Keep this vocabulary beside the writer: fresh catalog policies reject unknown tokens.
pub(crate) const EXECUTION_TEXT: &[&str] = &[
    "X",
    "connive",
    "power as it left the graveyard",
    "toughness as it left the graveyard",
    "conniving creature",
    "ability",
    "activation source",
    "accepted instructions",
    "amassed",
    "can proliferate",
    "cards drawn this way",
    "chosen resolution value",
    "chosen to proliferate",
    "counters removed this way",
    "countered this way",
    "destruction cause",
    "entering Aura",
    "legal attachment",
    "life bid passes",
    "life bid totals",
    "pending destruction",
    "player counter placement",
    "players accepting",
    "revealed cards",
    "chosen revealed cards",
    "revealed choices remaining",
    "chosen by earlier players",
    "players still to choose",
    "after selection",
    "applied replacements",
    "attach to",
    "batch",
    "bind moved",
    "bind moved attacking",
    "bind moved attacking player",
    "bind result",
    "caller frame",
    "captured activation",
    "cascade exiled",
    "spell mana value limit",
    "cast choices",
    "cycling",
    "quota type",
    "cast from exile",
    "cast from hand",
    "cast from graveyard",
    "exile instants and sorceries",
    "cast from library",
    "cast predicate",
    "cast owner",
    "cards to exile remaining",
    "choice",
    "copy entry counters",
    CHOSEN_INSTRUCTION,
    "chosen object",
    "commit completion event",
    "contribution",
    "controller",
    "copy definition",
    "copy overrides faces",
    "copy exceptions",
    "spell being copied",
    "stack object being copied",
    "ordered copy recipients",
    "remaining copy recipients",
    "copy front face",
    "counter on decline",
    "counter placement",
    "counter recipient",
    "counters remaining",
    "creatures chosen to tap",
    "permanent chosen for counter removal",
    "create tokens",
    "created",
    "current characteristics",
    "damage",
    "damage source",
    "damage target",
    "damaged",
    "damaged player",
    "discard from hand",
    "draw",
    "mill",
    "discards remaining",
    "effect execution",
    "end batch",
    "end the turn",
    "attacked defender",
    "entering card",
    "entering definition",
    "enters attached to",
    "enters blocking",
    "enters back face up",
    "enters face down",
    "enters tapped",
    "enters transformed",
    "entry X",
    "entry controller",
    "entry cast from",
    "creature type choice",
    "chosen creature type",
    "entry counters",
    "riot choices remaining",
    "entry modifications",
    "entry choice",
    "chosen on entry",
    "event",
    "event ordinal",
    "excess damage",
    "DamageEvent::Amount",
    "excluded",
    "execution holder",
    "exiled with",
    "finish ability",
    "finish spell",
    "finish state-based actions",
    "grant index",
    "grantor",
    "harmonize tap",
    "face-up pile",
    "first pile",
    "second pile",
    "revealed library cards",
    "face-down pile size",
    "if declined",
    "discard cost",
    "if none selected",
    "if paid",
    "inherited definition",
    "inspected",
    "instructions",
    "iteration instructions",
    KEPT_ON_TOP,
    "last known attacking",
    "last known characteristics",
    "last known creature",
    "last known in combat",
    "last known land",
    "last known tapped",
    "last known entered this turn",
    "last known attachment",
    "last known definition",
    "last known spell",
    "last known spell profile",
    "last known spell X",
    "last known kicker",
    "legend group",
    "legends kept",
    "library end",
    "library order",
    "life change",
    "life lost this way",
    "life paid",
    "linked exile",
    "linked return",
    "linked source",
    "meld component",
    "mana spent",
    "spending option",
    "cost sacrifice",
    "maximum total mana value",
    "remaining total mana value",
    "one card per slot, slots",
    "maximum total power",
    "may copy",
    CHOSEN_MODES,
    "mode",
    "moved",
    "moving object",
    "named search",
    "inherited target",
    "new target",
    "normal combat damage",
    "once each turn ability",
    "once each turn source",
    "optional",
    "ordered prefix",
    "paid activation",
    "paid announcement",
    "resume discard payment",
    "discard cause",
    "discard controller",
    "resolving controller",
    "discard source",
    "shuffle library after move",
    "countered by",
    "paid by",
    "paid source",
    "turn face up",
    "paid spell",
    "pay casting costs",
    "payer",
    "placed on bottom",
    "placement",
    "pre-event object",
    "combat damage source",
    "another damage step",
    "first-strike participant",
    "minimum assignment",
    "last blocker",
    "assigned combat damage",
    "remaining",
    "remaining instructions",
    "remaining iteration subjects",
    "remaining payment",
    "remaining target",
    "replacement",
    "replacement option",
    "replacement source",
    "retarget",
    "retargeted stack object",
    "return",
    "returns remaining",
    "sacrificed object",
    "sacrifices remaining",
    "sacrificing player",
    "exploiter",
    "saved decision",
    "selected",
    "selected for discard",
    "selected for graveyard",
    "selected so far",
    "selection",
    "selection domain",
    "selection limits",
    "snapshot",
    "source after cost",
    "source transforms",
    "spell",
    "target",
    "target clauses",
    "target divisions",
    "target eligibility",
    "this way",
    "token definition",
    "triggering player",
    "turn action",
    "zone move",
    "resume payment after its costs",
    "delve",
    "choose the next conniver",
    "still to connive",
    "cast with",
];

/// The text products of a walk: every fact in `name: value` form for the LLM
/// view, and the plain-language pending summaries Academy shows.
#[derive(Default)]
struct Text {
    notes: Vec<String>,
    summary: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct EncodedCharacteristics {
    source: PermanentLki,
    tokens: Box<[(u16, i32)]>,
}

fn characteristic_values(lki: &PermanentLki) -> impl Serialize + '_ {
    let PermanentLki {
        copiable: _,
        transforms,
        inherited_from,
        granted_abilities,
        keywords,
        permanent: _,
        creature_types,
        battlefield,
        attached_to: _,
        attachments: _,
        meld_partner: _, // Physical components have their own viewer references on arrival.
        abilities_lost,
        dealt_damage_this_turn,
        power,
        toughness,
        counters,
        object: _,
        owner,
        controller,
        definition_id: _,
        presentation_id: _,
    } = lki;
    let counter_values: Vec<_> = counters.iter().collect();
    (
        (
            transforms,
            inherited_from,
            granted_abilities,
            keywords,
            creature_types,
        ),
        (
            // A tuple, not the struct: field names would be
            // unregistered execution tokens.
            (
                &battlefield.types,
                &battlefield.subtypes,
                &battlefield.supertypes,
                &battlefield.colors,
                &battlefield.name,
                battlefield.mana_value,
                battlefield.is_legendary,
                battlefield.token,
                battlefield.attacking,
                battlefield.in_combat,
                battlefield.tapped,
            ),
            abilities_lost,
            dealt_damage_this_turn,
            power,
            toughness,
            counter_values,
            // Every departed permanent left the battlefield; kept so this
            // frozen program projection's tokens do not move.
            crate::state::zone::ZoneType::Battlefield,
            owner,
            controller,
        ),
    )
}

struct Projection<'a> {
    visible: &'a VisibleObjects<'a>,
    tokens: TokenWriter<'static>,
    /// Whether any retained fact has been written. Nothing retained means no
    /// execution occurrence at all: no marker, holder or relation row.
    started: bool,
    references: Vec<VisibleReference>,
    text: Option<Text>,
    objects_read: Vec<ObjectId>,
}

impl<'a> Projection<'a> {
    fn new(visible: &'a VisibleObjects<'a>, text: bool) -> Self {
        Self {
            visible,
            tokens: TokenWriter::new(default_content_pack()),
            started: false,
            references: Vec::new(),
            text: text.then(Text::default),
            objects_read: Vec::new(),
        }
    }

    fn note(&mut self, line: impl FnOnce() -> String) {
        if let Some(text) = &mut self.text {
            text.notes.push(line());
        }
    }

    fn summary(&mut self, line: impl FnOnce() -> String) {
        if let Some(text) = &mut self.text {
            text.summary.push(line());
        }
    }

    /// One retained fact: its name token, then the rules value itself. Serde
    /// values delimit themselves, so no tuple wrapper is needed. The first
    /// fact opens the occurrence with a marker that separates it from the
    /// frame's captured program, which shares the fact id.
    fn field<T: Serialize + ExecutionNote>(&mut self, name: &'static str, value: &T) {
        self.field_tokens(name, value);
        self.note(|| format!("{name}: {}", value.note()));
    }

    /// [`Self::field`] for words the value cannot own: an anonymous tuple, or
    /// text naming a visible reference.
    fn field_with_note<T: Serialize>(
        &mut self,
        name: &'static str,
        value: &T,
        note: impl FnOnce() -> String,
    ) {
        self.field_tokens(name, value);
        self.note(|| format!("{name}: {}", note()));
    }

    fn field_tokens<T: Serialize>(&mut self, name: &'static str, value: &T) {
        self.field_name(name);
        self.tokens
            .append_rules(value)
            .expect("projected rules tokens");
    }

    fn field_name(&mut self, name: &'static str) {
        debug_assert!(
            EXECUTION_TEXT.contains(&name),
            "unregistered execution field: {name}"
        );
        if !self.started {
            self.started = true;
            self.field("effect execution", &true);
        }
        self.tokens.append_static_text(name);
    }

    fn reference_slot(&mut self, reference: VisibleReference) -> usize {
        self.references
            .iter()
            .position(|existing| *existing == reference)
            .map(|index| index + 1)
            .unwrap_or_else(|| {
                self.references.push(reference);
                self.references.len()
            })
    }

    fn reference(&mut self, name: &'static str, reference: VisibleReference) {
        let slot = self.reference_slot(reference);
        self.field(name, &slot);
        self.note(|| format!("{name}: E{slot}"));
    }

    fn label(reference: VisibleReference) -> String {
        if let Some(player) = reference.player {
            return format!("Seat {}", player + 1);
        }
        reference
            .definition
            .and_then(|id| {
                default_content_pack()
                    .definition(crate::state::card::CardDefId(id))
                    .map(|definition| definition.name.clone())
            })
            .unwrap_or_else(|| "an unrevealed object".into())
    }

    fn object(&mut self, name: &'static str, object: ObjectId) {
        self.reference(name, self.visible.reference(object));
        self.retained_object(object);
    }

    fn once_each_turn(&mut self, key: Option<crate::state::ability::AbilityKey>) {
        if let Some(key) = key {
            self.object("once each turn source", key.source);
            self.field("once each turn ability", &key.slot.index());
        }
    }

    fn retained_object(&mut self, object: ObjectId) {
        if let Some(lki) = self.visible.game.object_lki(object) {
            self.lki(lki, None);
        }
    }

    fn retained_target(&mut self, target: Target, departed: Option<&Departed>) {
        match target {
            Target::Permanent(id) => {
                if let Some(lki) = self.visible.game.departed_permanent_lki(id) {
                    self.lki(lki, None);
                }
            }
            // A live spell's stack row already carries these facts.
            Target::StackSpell(object) => {
                if let Some(spell) = self
                    .visible
                    .game
                    .state
                    .spell_lki
                    .get(&object)
                    .filter(|_| self.first_object_read(object))
                {
                    self.spell_lki(spell);
                    if let Some(copy) = departed
                        .and_then(Departed::spell)
                        .filter(|copy| copy.spell.object == object)
                    {
                        self.copiable_spell(copy);
                    }
                }
            }
            // A countered or resolved ability keeps its announced targets.
            Target::StackAbility(_) => {
                if let Some(Departed::Ability(ability)) = departed.filter(|copy| {
                    matches!(copy, Departed::Ability(ability) if ability.as_target() == target)
                }) {
                    self.division(ability.targets(), ability.target_divisions());
                    for target in ability.targets() {
                        self.target("target", *target);
                    }
                }
            }
            _ => {}
        }
    }

    /// Each frame writes at most one occurrence for this object.
    fn first_object_read(&mut self, object: ObjectId) -> bool {
        if self.objects_read.contains(&object) {
            return false;
        }
        self.objects_read.push(object);
        true
    }

    /// A departed spell as it last existed on the stack (CR 608.2h): what a
    /// trigger reading "that spell" will see after it is countered.
    fn spell_lki(&mut self, spell: &SpellLki) {
        let definition = VisibleReference::definition(Some(spell.definition_id));
        self.reference("pre-event object", definition);
        self.field("last known definition", &spell.definition_id);
        self.field_with_note(
            "last known spell",
            &(spell.mana_value, &spell.colors, spell.spent.total()),
            || {
                format!(
                    "mana value {}, {} color(s), {} mana spent",
                    spell.mana_value,
                    spell.colors.len(),
                    spell.spent.total()
                )
            },
        );
        if spell.x != 0 {
            self.field("last known spell X", &spell.x);
        }
        if !spell.profile.is_front() {
            self.field("last known spell profile", &spell.profile);
        }
        let game = self.visible.game;
        self.summary(|| {
            let name = if spell.profile.is_front() {
                Self::label(definition)
            } else {
                game.recorded_spell_printing(spell.object, spell.profile)
                    .name
                    .clone()
            };
            format!(
                "Last known spell {}: mana value {}, {} color(s), {} mana spent.",
                name,
                spell.mana_value,
                spell.colors.len(),
                spell.spent.total()
            )
        });
    }

    fn copiable_spell(&mut self, copy: &CopiableSpell) {
        let spell = &copy.spell;
        self.field("X", &spell.x);
        self.field("last known kicker", &spell.kicked);
        self.spell_modes(&spell.chosen_modes);
        self.division(&spell.answers.chosen, &spell.answers.divisions);
        self.field("target clauses", &spell.answers.clauses);
        for target in &spell.answers.chosen {
            self.target("target", *target);
        }
    }

    /// An attachment names its object, or the enchanted player's seat.
    fn attachment(&mut self, name: &'static str, attachment: AttachmentTarget) {
        self.attachment_reference(name, attachment);
        if let AttachmentTarget::Permanent(object) = attachment {
            self.retained_object(object);
        }
    }

    /// An attachment's reference without retaining its object.
    fn attachment_reference(&mut self, name: &'static str, attachment: AttachmentTarget) {
        let reference = match attachment {
            AttachmentTarget::Permanent(object) => self.visible.reference(object),
            AttachmentTarget::Player(seat) => VisibleReference::player(seat as usize),
        };
        self.reference(name, reference);
    }

    fn object_id(&mut self, name: &'static str, object_id: ObjectId) {
        self.reference(name, self.visible.object_reference(object_id));
    }

    fn target(&mut self, name: &'static str, target: Target) {
        self.reference(name, self.visible.target(target).reference);
    }

    fn objects(&mut self, name: &'static str, objects: &[ObjectId]) {
        if objects.is_empty() {
            return;
        }
        let visible = self.visible;
        self.summary(|| {
            format!(
                "{name}: {}.",
                objects
                    .iter()
                    .map(|object| Self::label(visible.reference(*object)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        });
        self.field(name, &objects.len());
        for object in objects {
            self.object(name, *object);
        }
    }

    fn object_ids(&mut self, name: &'static str, object_ids: &[ObjectId]) {
        if object_ids.is_empty() {
            return;
        }
        let visible = self.visible;
        self.summary(|| {
            format!(
                "{name}: {}.",
                object_ids
                    .iter()
                    .map(|object_id| Self::label(visible.object_reference(*object_id)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        });
        self.object_id_fields(name, object_ids);
    }

    fn object_id_fields(&mut self, name: &'static str, object_ids: &[ObjectId]) {
        if object_ids.is_empty() {
            return;
        }
        self.field(name, &object_ids.len());
        for object_id in object_ids {
            self.object_id(name, *object_id);
        }
    }

    fn effects(&mut self, name: &'static str, effects: &[Effect]) {
        if !effects.is_empty() {
            if let Some(text) = &mut self.text {
                let description = format!("{name}: {}", effects_description(effects));
                text.summary.push(description.clone());
                text.notes.push(description);
            }
            self.field(name, &effects);
        }
    }

    fn decision_instructions(&mut self, decision: &Decision) {
        for (branch, effects) in decision.instructions() {
            let label = match branch {
                DecisionBranch::Chosen => CHOSEN_INSTRUCTION,
                DecisionBranch::Selected => "after selection",
                DecisionBranch::NoneSelected => "if none selected",
                DecisionBranch::Paid => "if paid",
                DecisionBranch::Declined => "if declined",
                DecisionBranch::Accepted => "accepted instructions",
                DecisionBranch::Mode(index) => {
                    self.field("mode", &index);
                    "instructions"
                }
            };
            self.effects(label, effects);
        }
    }

    fn finish(mut self, frame: &mut ContinuationFrame) {
        if !self.started {
            // A text-only line retains no fact for the policy.
            if let Some(text) = self.text.filter(|text| !text.summary.is_empty()) {
                frame.effect_execution_summary = text.summary;
            }
            return;
        }
        // Fact programs are routed to the controller's player row. Explicitly
        // join that holder even for focus-free choices with no source/targets,
        // so continuation-to-action context can read the retained program.
        self.reference(
            "execution holder",
            VisibleReference::player(frame.controller),
        );
        let tokens = self.tokens.into_rules_tokens();
        debug_assert!(
            frame.effect_execution.is_empty() || frame.effect_execution == tokens,
            "the text pass must reproduce the policy occurrence"
        );
        frame.effect_execution = tokens;
        frame.effect_execution_references = self.references;
        if let Some(text) = self.text {
            frame.effect_execution_summary = text.summary;
            frame.effect_execution_description = Some(text.notes.join("; "));
        }
    }

    fn completion(&mut self, completion: &FrameCompletion) -> Result<(), AgentError> {
        // Caller frames themselves appear once in the borrowed root-first walk.
        // A standalone root frame returning to priority retains nothing.
        match completion {
            FrameCompletion::Priority => {}
            FrameCompletion::TurnFaceUp(object) => self.object_id("turn face up", *object),
            FrameCompletion::Continue | FrameCompletion::PlayLand { .. } => {
                self.field("return", &"turn action")
            }
            FrameCompletion::EndTurn => {
                self.summary(|| {
                    "The turn is ending. Cleanup follows the state-based actions.".into()
                });
                self.field("return", &"end the turn");
            }
            FrameCompletion::StateBased { next } => {
                self.summary(|| "Finish the pending state-based actions before priority.".into());
                self.field("return", &"finish state-based actions");
                self.completion(next)?;
            }
            FrameCompletion::Connive { remaining, .. } => {
                self.objects("still to connive", remaining);
            }
            FrameCompletion::Frame(_)
            | FrameCompletion::Selection(_)
            | FrameCompletion::Pass(_)
            | FrameCompletion::ResolutionPayment(_) => self.field("return", &"caller frame"),
            FrameCompletion::Decision(_) => self.field("return", &"saved decision"),
            FrameCompletion::ManaOutput(output) => {
                self.summary(|| "Produce the mana after the remaining costs.".into());
                self.field("return", &"paid activation");
                self.field("payer", &output.player);
                if let Some(source) = output.source {
                    self.object_id("activation source", source);
                }
                if let Some(chosen) = &output.chosen {
                    self.field("entry choice", chosen.as_ref());
                }
                self.effects("captured activation", std::slice::from_ref(&output.output));
                self.effects("remaining instructions", &output.suffix);
            }
            FrameCompletion::Event { event, .. } => {
                self.summary(|| {
                    format!(
                        "Complete the {} after these choices.",
                        completion_event_words(event)
                    )
                });
                self.field("return", &"commit completion event");
                // These are precisely the operation events retained by
                // complete_with_event, not arbitrary serialized game events.
                match event {
                    GameEvent::Scried { player }
                    | GameEvent::Proliferated { player }
                    | GameEvent::Surveilled { player }
                    | GameEvent::Connived { player }
                    | GameEvent::LibrarySearched { player } => {
                        self.field_with_note("event", event, || {
                            format!("{} by {}", completion_event_words(event), player.note())
                        });
                    }
                    _ => unreachable!("only operation completion events are retained"),
                }
            }
            FrameCompletion::Ability(id) => {
                self.field("return", &"finish ability");
                self.target("ability", Target::StackAbility(*id));
            }
            FrameCompletion::Spell {
                object: object_id,
                attach_to,
            } => {
                self.field("return", &"finish spell");
                self.object_id("spell", *object_id);
                if let Some(attachment) = attach_to {
                    self.attachment("attach to", *attachment);
                }
            }
            FrameCompletion::DiscardDuringResolution(_) => {
                self.field("return", &"resume discard payment")
            }
            FrameCompletion::CostStep { payment, delve } => {
                self.field("return", &"resume payment after its costs");
                if let Some(object) = delve {
                    self.object_id("delve", *object);
                }
                self.announced_receipt(payment)?;
                self.payment(payment)?;
            }
            FrameCompletion::Paid { player, payment } => {
                self.paid_summary();
                // Unfinished: the source's own printed cost is paid last.
                if !payment.receipt.is_empty() {
                    self.announced_receipt(payment)?;
                }
                self.field("return", &"paid announcement");
                self.field("payer", player);
                self.payment(payment)?;
            }
            FrameCompletion::Activated {
                ability,
                source_after_cost,
                cycling,
                exhaust,
            } => {
                self.paid_summary();
                self.field("return", &"paid activation");
                if *cycling {
                    self.field("cycling", cycling);
                }
                if *exhaust {
                    self.field("exhaust", exhaust);
                }
                self.object("activation source", ability.source_object());
                self.field("controller", &ability.controller);
                self.field("ability", &ability.ability_index);
                self.field("X", &ability.x);
                self.field("source transforms", &ability.source_transforms);
                self.field("inherited definition", &ability.inherited_from);
                self.effects("captured activation", &ability.effects);
                for target in &ability.answers.chosen {
                    self.target("target", *target);
                }
                if let Some(grant) = ability.acquired.and_then(|grant| grant.attachment) {
                    self.object("grantor", grant.grantor);
                    self.field("grant index", &grant.index);
                }
                if let Some(object_id) = source_after_cost {
                    self.object_id("source after cost", *object_id);
                }
            }
        }
        Ok(())
    }

    fn spell_modes(&mut self, chosen: &[usize]) {
        if chosen.len() > 1 {
            self.field(CHOSEN_MODES, &chosen);
        } else {
            self.field("mode", &chosen.first());
        }
    }

    fn division(&mut self, targets: &[Target], divisions: &[i32]) {
        if !divisions.iter().any(|&amount| amount > 0) {
            return;
        }
        self.field("target divisions", &divisions);
        let visible = self.visible;
        self.summary(|| division_description(visible, targets, divisions));
    }

    fn payment(&mut self, payment: &Payment) -> Result<(), AgentError> {
        match &payment.operation {
            Operation::Spell { object, cast, .. } => {
                let spell = self.visible.game.announced_spell(*object)?;
                self.object_id("paid spell", *object);
                // Storage keys identify the chosen permission only within the game.
                // The payment already gives its cost. Project a quota source as a
                // viewer-safe object reference, including when it left to pay a cost.
                // The creature tapped for harmonize is a reference for the same reason.
                let harmonize = match cast.harmonize {
                    HarmonizeTap::Creature(creature) => {
                        self.object("harmonize tap", creature);
                        HarmonizeTap::Unchosen
                    }
                    unpaid => unpaid,
                };
                self.field(
                    "cast choices",
                    &CastChoices {
                        route: None,
                        harmonize,
                        x: spell.x,
                        ..*cast
                    },
                );
                if let Some(crate::flow::cast_permission::PlayRoute::Static {
                    source,
                    kind: Some(kind),
                    ..
                }) = cast.route
                {
                    self.object("grantor", source);
                    self.field("quota type", &kind);
                }
                self.spell_modes(&spell.chosen_modes);
                self.field("target clauses", &spell.answers.clauses);
                self.division(&spell.answers.chosen, &spell.answers.divisions);
                for target in &spell.answers.chosen {
                    self.target("target", *target);
                }
            }
            Operation::Activation {
                source,
                ability_index,
                answers,
                x,
                ..
            } => {
                let TargetAnswers {
                    chosen: targets,
                    divisions: target_divisions,
                    ..
                } = answers;
                match source {
                    ActivationSource::Permanent(id) => {
                        self.target("paid source", Target::Permanent(*id))
                    }
                    ActivationSource::Card(card) => {
                        self.object_id("paid source", self.visible.game.state.object_of(*card))
                    }
                }
                self.field("ability", ability_index);
                self.field("X", x);
                self.division(targets, target_divisions);
                for target in targets {
                    self.target("target", *target);
                }
            }
        }
        Ok(())
    }

    /// What a payment took, less what the frame of `source` already says.
    /// Its mana is the amounts actually spent to cast (CR 601.2h) and the
    /// entry counters its spend effects add, the two mana facts a rule reads;
    /// which object produced each unit is in the text only and adds no policy
    /// tokens. Life paid is an amount. Each object that paid otherwise is a
    /// reference, with what was done to it and the part of the cost it paid
    /// (`shown_contributions`). Departed payers carry their snapshots when the
    /// program reads the objects that paid.
    fn receipt(
        &mut self,
        spent: &PaymentReceipt,
        source: Option<ObjectId>,
        reads_paid: impl FnOnce() -> bool,
    ) {
        if !spent.mana().is_empty() {
            self.mana_spent(spent);
        }
        if spent.life() > 0 {
            self.field("life paid", &spent.life());
            self.summary(|| format!("Life paid: {}.", spent.life()));
        }
        if let Some(keyword) = spent.cast_keyword() {
            self.field("cast with", &keyword);
            self.summary(|| format!("Cast with {}.", keyword.note()));
        }
        let mut shown = shown_contributions(spent, source).peekable();
        if shown.peek().is_none() {
            return;
        }
        let reads_paid = reads_paid();
        for paid in shown {
            let visible = self.visible;
            self.field_with_note("contribution", &(paid.how, paid.toward), || {
                contribution_phrase(visible, paid)
            });
            self.reference("paid by", self.visible.reference(paid.object));
            if reads_paid {
                self.retained_object(paid.object);
            }
        }
        let visible = self.visible;
        self.summary(|| {
            let paid: Vec<_> = shown_contributions(spent, source)
                .map(|paid| contribution_phrase(visible, paid))
                .collect();
            format!("Paid with: {}.", paid.join("; "))
        });
    }

    fn announced_receipt(&mut self, payment: &Payment) -> Result<(), AgentError> {
        let game = self.visible.game;
        let spell = match &payment.operation {
            Operation::Spell { object, .. } => Some(game.announced_spell(*object)?),
            Operation::Activation { .. } => None,
        };
        self.receipt(&payment.receipt, None, || match &payment.operation {
            Operation::Spell { object, cast, .. } => {
                let spell = spell.expect("checked announced spell");
                spell_face(&game.state[*object], cast.profile).is_some_and(|face| {
                    ContextRead::PaidCost
                        .in_effects(face.spell_effects.in_modes(&spell.chosen_modes))
                })
            }
            Operation::Activation { ability, .. } => {
                ContextRead::PaidCost.in_effects(&ability.effects)
            }
        });
        Ok(())
    }

    fn mana_spent(&mut self, spent: &PaymentReceipt) {
        let facts = ManaSpent::of(spent);
        self.field("mana spent", &facts);
        self.summary(|| {
            let mana = mana_description(&Mana {
                mana: facts.amounts,
                ..Default::default()
            });
            let sources = spent
                .mana_sources()
                .iter()
                .filter_map(|origin| default_content_pack().definition(origin.definition))
                .map(|definition| definition.printed.name.as_str())
                .collect::<Vec<_>>();
            let mut text = format!("Mana spent to cast: {mana}");
            if !sources.is_empty() {
                text.push_str(&format!(" (from {})", sources.join(", ")));
            }
            if facts.entry_counters > 0 {
                text.push_str(&format!(
                    "; it enters with {} additional +1/+1 counter(s)",
                    facts.entry_counters
                ));
            }
            for keyword in &facts.gains {
                text.push_str(&format!(
                    "; it gains {} until end of turn",
                    keyword.printed()
                ));
            }
            if facts.copies > 0 {
                text.push_str(&format!("; that mana copies it {} time(s)", facts.copies));
            }
            text + "."
        });
    }

    fn paid_summary(&mut self) {
        self.summary(|| {
            "Paid costs stay committed; finish the announcement after these choices.".into()
        });
    }

    fn lki(&mut self, lki: &PermanentLki, departure: Option<&RetainedDeparture>) {
        if !self.first_object_read(lki.object) {
            return;
        }
        let reference = self.visible.reference(lki.object);
        self.reference("pre-event object", reference);
        // While the exact object still has this view, its ordinary object row
        // and catalog already carry the snapshot. After departure or a changed
        // view, retain the non-identity facts explicitly.
        if self
            .visible
            .game
            .snapshot_current_permanent(lki.object)
            .as_ref()
            == Some(lki)
        {
            self.field("snapshot", &"current characteristics");
            return;
        }
        self.summary(|| {
            let combat = if lki.battlefield.attacking {
                ", attacking"
            } else if lki.battlefield.in_combat {
                ", blocking"
            } else {
                ""
            };
            let mut facts = keyword_and_counter_facts(&lki.keywords, &lki.counters).join(", ");
            if !facts.is_empty() {
                facts.insert_str(0, "; ");
            }
            format!(
                "Last known {}{combat}: power {}, toughness {}{facts}.",
                Self::label(reference),
                lki.power,
                lki.toughness,
            )
        });
        if lki.was_land() {
            self.field("last known land", &true);
        }
        if lki.was_creature() {
            self.field("last known creature", &true);
        }
        if lki.battlefield.attacking {
            self.field("last known attacking", &true);
        }
        if lki.battlefield.in_combat {
            self.field("last known in combat", &true);
        }
        if lki.battlefield.tapped {
            self.field("last known tapped", &true);
        }
        if lki
            .battlefield
            .entered_this_turn(self.visible.game.state.turn.turn_number)
        {
            self.field("last known entered this turn", &true);
        }
        if let Some(attached) = lki.attached_to {
            self.attachment_reference("last known attachment", attached);
        }
        self.field("last known definition", &lki.definition_id);
        if let Some(values) = &lki.copiable {
            self.copiable_values(values, &[], reference.definition.map(CardDefId));
            self.note(|| format!("Last copiable form: {}.", values.definition.name));
        }
        const FIELD: &str = "last known characteristics";
        if let Some(departure) = departure {
            let encode = || {
                crate::cards::tokens::rules_tokens(
                    &characteristic_values(lki),
                    default_content_pack(),
                )
                .expect("last known characteristic tokens")
                .into_boxed_slice()
            };
            let cached = departure.characteristics.get_or_init(|| {
                Box::new(EncodedCharacteristics {
                    source: lki.clone(),
                    tokens: encode(),
                })
            });
            if cached.source == *lki {
                debug_assert_eq!(cached.tokens, encode());
                self.field_name(FIELD);
                self.tokens.append_rules_tokens(&cached.tokens);
                self.note(|| format!("{FIELD}: {}", lki_characteristics_description(lki)));
                return;
            }
        }
        self.field_with_note(FIELD, &characteristic_values(lki), || {
            lki_characteristics_description(lki)
        });
    }

    fn copiable_values(
        &mut self,
        values: &CopiableValues,
        extra_exceptions: &[CopyException],
        shown_referenced: Option<CardDefId>,
    ) {
        let catalog_row = default_content_pack().catalog_copiable_row(values);
        if let Some(id) = catalog_row
            .or(values.definition_id)
            .filter(|id| Some(*id) != shown_referenced)
        {
            self.reference("copy definition", VisibleReference::definition(Some(id)));
        }
        if catalog_row.is_none() {
            self.tokens
                .append_definition(&values.definition)
                .expect("copiable definition tokens");
        }
        if let Some(faces) = values.faces.as_ref().filter(|faces| faces.back_up) {
            let (front, _) = &faces.front;
            self.reference(
                "copy front face",
                VisibleReference::definition(Some(*front)),
            );
        }
        if values.copy_overrides_faces {
            self.field("copy overrides faces", &true);
        }
        // The full definition already includes the inherited exceptions.
        let inherited = catalog_row
            .and(values.copy.as_ref())
            .map_or(&[][..], |copy| copy.exceptions.as_slice());
        let exceptions: Vec<_> = inherited.iter().chain(extra_exceptions).collect();
        if !exceptions.is_empty() {
            self.field("copy exceptions", &exceptions);
        }
    }

    fn entry(&mut self, entry: &ZoneEntry) {
        // ZoneEntry's default terms have no effect. Encode only present terms,
        // preserving the same defaults instead of repeating six zero values
        // for every member of a simultaneous token group.
        if let Some(choice) = &entry.chosen {
            self.field("chosen on entry", choice);
        }
        if let Some(cause) = entry.discard {
            use crate::flow::proposed_event::DiscardCause;
            let (kind, controller) = cause.cause_and_player();
            if let DiscardCause::Effect {
                source: Some(source),
                ..
            } = cause
            {
                self.object("discard source", source);
            }
            self.field("discard cause", &kind);
            if let Some(player) = controller {
                self.field("discard controller", &player);
            }
        }
        if let Some(reveal) = entry.shuffle_library {
            self.field("shuffle library after move", &reveal);
        }
        if let Some(end) = entry.library_end {
            self.field("library end", &end);
        }
        if let Some(zone) = entry.cast_from {
            self.field("entry cast from", &zone);
        }
        if entry.tapped {
            self.field("enters tapped", &true);
        }
        if let Some(attacker) = entry.blocked_attacker {
            self.object("enters blocking", attacker);
        }
        if !entry.counters.is_empty() {
            let counters: Vec<_> = entry.counters.iter().collect();
            self.field("entry counters", &counters);
        }
        if let Some(entry) = &entry.entry_modifications {
            self.field("entry modifications", &entry.modifications);
        }
        if let Some(spell) = entry.spell.as_ref().filter(|spell| spell.x != 0) {
            self.field("entry X", &spell.x);
        }
        if let Some(controller) = entry.controller {
            self.field("entry controller", &controller);
        }
        if entry.is_face_down() {
            self.field("enters face down", &true);
        }
        match entry.face {
            EntryFace::Transformed => self.field("enters transformed", &true),
            EntryFace::ModalBack => self.field("enters back face up", &true),
            EntryFace::Front | EntryFace::FaceDown | EntryFace::Melded { .. } => {}
        }
        if let Some(attachment) = entry.attached_to {
            self.attachment("enters attached to", attachment);
        }
        if let Some(subject) = entry
            .attack_target
            .and_then(|t| self.visible.game.attack_target_subject(t))
        {
            self.target("attacked defender", subject);
        }
    }

    fn batch(&mut self, batch: &EventBatch) {
        self.field_with_note("batch", &(batch.cursor, batch.events.len()), || {
            format!(
                "{} proposed events; {} replacements completed",
                batch.events.len(),
                batch.cursor,
            )
        });
        for pending in &batch.events {
            self.field("event ordinal", &pending.ordinal);
            match &pending.event {
                ProposedEvent::Damage {
                    source,
                    target,
                    amount,
                    combat,
                } => {
                    self.field_tokens("damage", &(amount, combat));
                    if let Some(source) = source {
                        self.object("damage source", *source);
                    }
                    match target {
                        ProposedDamageTarget::Player(player) => {
                            self.field("damaged player", player)
                        }
                        ProposedDamageTarget::Object(object) => {
                            self.object("damage target", *object)
                        }
                    }
                    self.note(|| {
                        format!(
                            "Proposed {}damage: {amount}",
                            if *combat { "combat " } else { "" }
                        )
                    });
                }
                ProposedEvent::PlayerCounterChange {
                    player,
                    kind,
                    delta,
                    ..
                } => {
                    self.field_with_note(
                        "player counter placement",
                        &(player, kind, delta),
                        || {
                            let counters = counted_counters(*kind, i64::from(*delta));
                            format!("{} receives {counters}", player.note())
                        },
                    );
                }
                ProposedEvent::LifeChange { player, delta, .. } => {
                    self.field_with_note("life change", &(player, delta), || {
                        format!("{} {delta:+}", player.note())
                    });
                }
                ProposedEvent::Draw { player, draw_step } => {
                    self.field_with_note("draw", &(player, draw_step), || {
                        let step = if *draw_step {
                            " in their draw step"
                        } else {
                            ""
                        };
                        format!("{} draws a card{step}", player.note())
                    });
                    self.summary(|| format!("Pending: player {} draws a card.", player.0));
                }
                ProposedEvent::Mill { player, count } => {
                    self.field_with_note("mill", &(player, count), || {
                        format!("{} mills {count}", player.note())
                    });
                    self.summary(|| {
                        let noun = if *count == 1 { "card" } else { "cards" };
                        format!("Pending: player {} mills {count} {noun}.", player.0)
                    });
                }
                ProposedEvent::Connive {
                    conniver,
                    controller,
                } => {
                    self.object("conniving creature", *conniver);
                    self.field("connive", &controller);
                    let visible = self.visible;
                    self.summary(|| {
                        format!(
                            "Pending: {} connives.",
                            Self::label(visible.reference(*conniver))
                        )
                    });
                }
                ProposedEvent::CounterChange {
                    provenance,
                    target,
                    kind,
                    delta,
                    by,
                } => {
                    self.object("counter recipient", *target);
                    self.field_with_note(
                        "counter placement",
                        &(kind, delta, by, provenance),
                        || {
                            format!(
                                "{}; placed by {}; cause: {}; modified by a replacement: {}{}",
                                counted_counters(*kind, i64::from(*delta)),
                                by.note(),
                                provenance.cause.note(),
                                provenance.replaced,
                                if provenance.training {
                                    "; training"
                                } else {
                                    ""
                                },
                            )
                        },
                    );
                    let visible = self.visible;
                    self.summary(|| format!("Pending: put {} on {}. No counters in this group are committed until replacement choices finish.", counted_counters(*kind, i64::from(*delta)), Self::label(visible.reference(*target))));
                }
                ProposedEvent::ZoneMove {
                    object_id,
                    from,
                    to,
                    entry,
                } => {
                    if from.is_some() {
                        self.object("moving object", *object_id);
                    } else {
                        self.reference(
                            "entering definition",
                            VisibleReference {
                                definition: self
                                    .visible
                                    .game
                                    .state
                                    .entry_object(*object_id)
                                    .definition_id
                                    .catalog_id()
                                    .map(|id| id.0),
                                ..Default::default()
                            },
                        );
                    }
                    self.field_with_note("zone move", &(from, to), || {
                        let from = from.map_or_else(|| "nowhere".into(), |zone| zone.note());
                        format!("{from} to {}", to.note())
                    });
                    self.entry(entry);
                }
                ProposedEvent::CreateTokens {
                    definition,
                    controller,
                    count,
                    added,
                    entry,
                } => {
                    self.field_with_note("create tokens", &(controller, count), || {
                        format!("{count} for {}", controller.note())
                    });
                    self.entry(entry);
                    let attacking = self.visible.game.tokens_enter_attacking(
                        &batch.binding,
                        *controller,
                        entry,
                    );
                    match definition.as_ref() {
                        TokenSource::Registered { key, .. } => {
                            let content = default_content_pack();
                            self.reference(
                                "token definition",
                                VisibleReference {
                                    definition: content.token_id(key).map(|id| id.0),
                                    ..Default::default()
                                },
                            );
                            self.summary(|| {
                                format!(
                                    "Pending: {}.",
                                    pending_tokens_description(
                                        *count,
                                        &content.token_noun(key),
                                        entry,
                                        attacking,
                                    )
                                )
                            });
                        }
                        TokenSource::Copy { values, exceptions } => {
                            self.copiable_values(values, exceptions, None);
                            self.summary(|| {
                                format!(
                                    "Pending: {}.",
                                    token_copies_description(
                                        *count,
                                        &values.definition.name,
                                        exceptions,
                                    )
                                )
                            });
                            self.note(|| {
                                token_copies_description(
                                    *count,
                                    &values.definition.name,
                                    exceptions,
                                )
                            });
                        }
                    }
                    // Tokens a replacement adds to this creation (CR 614.1a).
                    for (extra, extra_count) in added
                        .as_deref()
                        .into_iter()
                        .flatten()
                        .filter(|(_, n)| *n > 0)
                    {
                        let TokenSource::Registered { key, .. } = extra else {
                            continue;
                        };
                        let content = default_content_pack();
                        self.reference(
                            "added token definition",
                            VisibleReference {
                                definition: content.token_id(key).map(|id| id.0),
                                ..Default::default()
                            },
                        );
                        self.field("added tokens", extra_count);
                        self.summary(|| {
                            format!(
                                "Also creating: {}.",
                                pending_tokens_description(
                                    *extra_count,
                                    &content.token_noun(key),
                                    entry,
                                    attacking,
                                )
                            )
                        });
                    }
                }
                ProposedEvent::Destroy {
                    target,
                    cause,
                    cant_regenerate,
                } => {
                    self.object("pending destruction", *target);
                    self.field("destruction cause", cause);
                    if *cant_regenerate {
                        self.field("can't be regenerated", cant_regenerate);
                    }
                    let visible = self.visible;
                    self.summary(|| {
                        format!(
                            "Pending: {} would be destroyed.",
                            Self::label(visible.reference(*target))
                        )
                    });
                }
                ProposedEvent::Sacrifice { .. } => unreachable!("normalized batch"),
            }
            if let Some((object_id, controller)) = pending.sacrifice {
                self.object_id("sacrificed object", object_id);
                self.field("sacrificing player", &controller);
            }
            // One ordered rules record per identity, reusing visible source
            // slots. Empty means no replacement has applied; it needs no tokens.
            if !pending.applied.is_empty() {
                let applied: Vec<_> = pending
                    .applied
                    .iter()
                    .map(|identity| {
                        let source = self.reference_slot(self.visible.reference(identity.source));
                        (source, identity.definition_index, identity.static_ability)
                    })
                    .collect();
                self.field_with_note("applied replacements", &applied, || {
                    let sources: Vec<_> = applied
                        .iter()
                        .map(|(slot, ..)| format!("E{slot}"))
                        .collect();
                    format!("from {}", sources.join(", "))
                });
            }
            if pending.riot_owed > 0 {
                self.field("riot choices remaining", &pending.riot_owed);
            }
            for &(kind, count) in pending.copy_counters.iter().flat_map(|c| c.iter()) {
                self.field_with_note("copy entry counters", &(kind, count), || {
                    counted_counters(kind, count as i64)
                });
            }
        }
        match &batch.binding {
            EventBinding::Countered { by, .. } => {
                self.field(
                    "bind result",
                    &EventBinding::Countered {
                        by: None,
                        exiled: Vec::new(),
                    },
                );
                if let Some(source) = by {
                    self.object("countered by", *source);
                }
            }
            EventBinding::Moved {
                linked,
                shuffle,
                library_end,
                reveal,
                attacking,
            } => {
                self.field_with_note("bind moved", &(shuffle, library_end, reveal), || {
                    format!(
                        "shuffle: {shuffle}; library end: {}; reveal: {reveal}",
                        library_end.note()
                    )
                });
                match attacking {
                    None => {}
                    Some(crate::flow::proposed_event::AttackingDestination::AnyDefender) => {
                        self.field("bind moved attacking", &true);
                    }
                    Some(crate::flow::proposed_event::AttackingDestination::Player(player)) => {
                        self.field("bind moved attacking", &true);
                        self.field("bind moved attacking player", player);
                    }
                }
                if let Some((linked_source, linked_exile)) = linked {
                    self.object("linked source", linked_source.creator);
                    self.field(
                        "linked return",
                        &(*linked_exile == crate::state::ability::LinkedExile::UntilSourceLeaves),
                    );
                    self.field(
                        "linked champion",
                        &(*linked_exile == crate::state::ability::LinkedExile::Champion),
                    );
                }
            }
            EventBinding::ExileLinked {
                actor,
                grantee,
                source,
                until,
                terms,
            } => {
                let rules = EventBinding::ExileLinked {
                    actor: *actor,
                    grantee: *grantee,
                    source: None,
                    until: *until,
                    terms: terms.clone(),
                };
                self.field("bind result", &rules);
                if let Some(source) = source {
                    self.object("linked source", *source);
                }
            }
            EventBinding::Exploit { exploiter } => {
                self.object("exploiter", *exploiter);
            }
            EventBinding::Draw {
                owed,
                start,
                applied,
            } => {
                let rules = EventBinding::Draw {
                    owed: owed.clone(),
                    start: *start,
                    applied: Vec::new(),
                };
                self.field("bind result", &rules);
                if !applied.is_empty() {
                    let applied: Vec<_> = applied
                        .iter()
                        .map(|(player, identity)| {
                            let source =
                                self.reference_slot(self.visible.reference(identity.source));
                            (
                                *player,
                                source,
                                identity.definition_index,
                                identity.static_ability,
                            )
                        })
                        .collect();
                    self.field_with_note("applied replacements", &applied, || {
                        let sources: Vec<_> = applied
                            .iter()
                            .map(|(player, slot, ..)| format!("E{slot} for {}", player.note()))
                            .collect();
                        format!("from {}", sources.join(", "))
                    });
                }
            }
            // These variants contain only rules values and player identities.
            binding => self.field("bind result", binding),
        }
        self.field("end batch", &true);
    }
}

/// A receipt's rule-read mana facts, under the names their tokens have: the
/// amounts by color and what the units' spend riders did. Which object
/// produced each unit is text only and adds no policy tokens.
#[derive(Debug, Serialize)]
pub(crate) struct ManaSpent {
    pub(crate) amounts: [u8; 6],
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub(crate) entry_counters: u8,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) gains: Vec<crate::state::card::Keyword>,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub(crate) copies: u8,
}

impl ManaSpent {
    pub(crate) fn of(spent: &PaymentReceipt) -> Self {
        Self {
            amounts: spent.amounts(),
            entry_counters: spent.entry_counters(),
            gains: spent.keywords_gained().iter().collect(),
            copies: spent.copy_triggers().count() as u8,
        }
    }
}

/// What one object did toward a cost, as `viewer` may name it: "tapped Gray
/// Ogre to crew". A departed object is named by what it last was. A chosen
/// sacrifice, return to hand, or graveyard exile is carried out as the payment
/// completes (CR 601.2h). The phrase reports the reservation while the object
/// is still in its original zone.
pub(crate) fn contribution_phrase(visible: &VisibleObjects<'_>, paid: &Contribution) -> String {
    let how = match paid.how {
        How::Tapped => "tapped",
        How::Sacrificed => "sacrificed",
        How::Exiled => "exiled",
        How::Discarded => "discarded",
        How::Returned => "returned",
        How::Beheld => "beheld",
        How::Chosen => "chosen",
        How::Blighted => "blighted",
        How::Exerted => "exerted",
        How::Unattached => "unattached",
        How::LibraryBottom => "put on the bottom of the library",
    };
    let toward = match paid.toward {
        Toward::Printed => "",
        Toward::Waterbend => " to waterbend",
        Toward::Crew => " to crew",
        Toward::Saddle => " to saddle",
        Toward::Alternative => " instead of paying mana",
        Toward::Convoke => " to convoke",
        Toward::Improvise => " to improvise",
        Toward::Teamwork => " to teamwork",
        Toward::Delve => " to delve",
        Toward::Bargain => " to bargain",
        Toward::Casualty => " for casualty",
        Toward::Forage => " to forage",
        Toward::GraveyardExile => " from your graveyard",
        Toward::Station => " to station",
        Toward::LinkedExile => " to be exiled with this",
        Toward::Conspire => " to conspire",
        Toward::BeamMeUp => " to be beamed up",
        Toward::Ninjutsu => " to ninjutsu",
        Toward::Harmonize => " to harmonize",
    };
    let game = visible.game;
    let object = Projection::label(visible.reference(paid.object));
    let pending = game.state.live(paid.object).is_some();
    if matches!(paid.how, How::Sacrificed | How::Returned) && pending {
        let how = if paid.how == How::Returned {
            "returned to its owner's hand"
        } else {
            how
        };
        format!("{object}, {how}{toward} when the payment completes")
    } else if paid.how == How::Exiled
        && pending
        && game.state.zones.zone_of(paid.object) == Some(crate::state::zone::ZoneType::Graveyard)
    {
        format!("{object}, chosen for exile{toward}")
    } else {
        format!("{how} {object}{toward}")
    }
}

/// One unit of mana spent toward a cost, as `viewer` may name its source:
/// "{G} from Forest". A unit no object produced has no source to name.
pub(crate) fn spent_mana_phrase(visible: &VisibleObjects<'_>, unit: &SpentMana) -> String {
    let mut amounts = [0; 6];
    amounts[unit.color as usize] = 1;
    let mana = mana_description(&Mana {
        mana: amounts,
        ..Default::default()
    });
    match unit.source {
        Some(origin) => format!(
            "{mana} from {}",
            Projection::label(visible.reference(origin.object))
        ),
        None => mana,
    }
}

/// The contributions a frame of `source` shows. The receipt keeps everything
/// paid; the frame omits its own source paying its own printed cost (its
/// {T}, "sacrifice this", "discard this"), which the frame's ability already
/// states. Every other object is shown, and so is the source when it paid
/// under a keyword.
fn shown_contributions(
    spent: &PaymentReceipt,
    source: Option<ObjectId>,
) -> impl Iterator<Item = &Contribution> {
    spent
        .contributions()
        .iter()
        .filter(move |paid| !(paid.toward == Toward::Printed && Some(paid.object) == source))
}

/// Whether the frame of `source`, an object defined by `definition`, shows
/// anything of `spent`, what was paid for it or for the spell that became
/// it. It does when the payment says something the frame does not: another
/// object contributed (`shown_contributions`), life was paid, a spend effect
/// applied (Animal Attendant's counter), or the definition counts the mana
/// spent (Toph, converge). Mana that no rule reads, and the source's own
/// printed cost, stay on the receipt and out of the observation.
pub(crate) fn receipt_matters(
    spent: &PaymentReceipt,
    definition: Option<CardDefId>,
    source: Option<ObjectId>,
) -> bool {
    if spent.is_empty() {
        return false;
    }
    if spent.mana().iter().any(|unit| unit.effect.is_some())
        || shown_contributions(spent, source).next().is_some()
        || spent.life() > 0
        || spent.cast_keyword().is_some()
    {
        return true;
    }
    definition
        .and_then(crate::cards::content_pack::spent_mana_read)
        .is_some()
}

/// Project the outstanding cost and committed payment onto its announcement frame.
fn project_pending_payment(out: &mut Projection<'_>, payment: &Payment) -> Result<(), AgentError> {
    match &payment.operation {
        Operation::Spell { object, .. } => {
            let spell = out.visible.game.announced_spell(*object)?;
            out.division(&spell.answers.chosen, &spell.answers.divisions);
        }
        Operation::Activation { answers, .. } => out.division(&answers.chosen, &answers.divisions),
    }
    let required = payment.owed.first();
    match required {
        Some(CostComponent::RemoveCounters { remaining, .. }) => {
            out.field("counters remaining", remaining);
            out.summary(|| match remaining {
                1 => "1 counter left to remove.".into(),
                n => format!("{n} counters left to remove."),
            });
        }
        Some(CostComponent::TapPower { selected, .. }) => {
            out.object_ids("creatures chosen to tap", selected);
        }
        _ => {}
    }
    match payment.reserved_remaining() {
        Some((How::Sacrificed, count)) => {
            out.field("sacrifices remaining", &count);
            out.summary(|| format!("{count} still to sacrifice."));
        }
        Some((How::Returned, count)) => {
            out.field("returns remaining", &count);
            out.summary(|| format!("{count} still to return to hand."));
        }
        _ => {}
    }
    // Chosen graveyard cards are reserved until the payment completes.
    let exiles = match required {
        Some(CostComponent::ExileFromGraveyard { remaining, .. }) => Some(*remaining),
        Some(CostComponent::Forage { exiled, .. }) if *exiled > 0 => {
            Some(crate::flow::payment::FORAGE_CARDS - exiled)
        }
        _ => None,
    };
    if let Some(remaining) = exiles {
        out.field("cards to exile remaining", &remaining);
        out.summary(|| match remaining {
            1 => "1 more graveyard card to choose; chosen cards are exiled together.".into(),
            n => format!("{n} more graveyard cards to choose; chosen cards are exiled together."),
        });
    }
    if let Some(cost @ CostComponent::DiscardMatching(predicate)) = required {
        out.field("discard cost", cost);
        out.summary(|| {
            format!(
                "Discard a {} to pay.",
                super::ability_description::predicate_description(predicate, "card")
            )
        });
    }
    out.announced_receipt(payment)?;
    Ok(())
}

impl Game {
    /// The headers already encode which parts of the game this viewer can see
    /// and their order. Each frame carries the last-known facts it reads.
    pub(crate) fn project_effect_execution(
        &self,
        viewer: PlayerId,
        frames: &mut [ContinuationFrame],
        text: bool,
    ) -> Result<(), AgentError> {
        let mut stack = self.state.stack_objects.iter().rev();
        let mut triggers = self.viewer_pending_triggers(viewer);
        let mut parts = self.resolution_continuation().into_iter();
        let visible = self.visible_objects(viewer);
        for frame in frames {
            let mut out = Projection::new(&visible, text);
            if frame.trigger_damage > 0 {
                out.field("DamageEvent::Amount", &frame.trigger_damage);
            }
            match frame.kind {
                kind::SPELL..=kind::TRIGGERED_ABILITY => {
                    let object = stack.next().expect("stack frame has an object");
                    project_stack_object(&mut out, object);
                }
                kind::ANNOUNCEMENT => self.project_announcement(&mut out)?,
                kind::RESOLUTION | kind::OBLIGATION => {
                    match parts.next().expect("suspended frame has retained work") {
                        ResolutionRef::Frame(effect) => {
                            debug_assert_eq!(frame.kind, kind::RESOLUTION);
                            project_frame(&mut out, effect, parts.as_slice())?;
                        }
                        ResolutionRef::Decision(decision) => {
                            debug_assert_eq!(frame.kind, kind::OBLIGATION);
                            project_decision(&mut out, decision)?;
                        }
                    }
                }
                kind::WAITING_TRIGGER | kind::PLACING_TRIGGER => {
                    let trigger = triggers
                        .next()
                        .expect("trigger frame has a pending trigger");
                    project_pending_trigger(&mut out, trigger);
                }
                _ => continue,
            }
            out.finish(frame);
        }
        Ok(())
    }

    /// The pending work the chooser's decision context reads out: each damage
    /// amount a trigger fired on, then each retained effect's plain-language
    /// summary, both in stack, caller, announcement, suspension and trigger
    /// placement order.
    pub(crate) fn pending_lines(&self, viewer: PlayerId) -> Result<Vec<String>, AgentError> {
        let visible = self.visible_objects(viewer);
        let mut amounts = Vec::new();
        let mut summaries = Vec::new();
        let mut triggered = |definition: Option<u32>, amount: i32| {
            if amount > 0 {
                let name = definition
                    .and_then(|id| default_content_pack().definition(CardDefId(id)))
                    .map_or("This ability", |card| card.name.as_str());
                amounts.push(format!("{name} triggered on an event amount of {amount}."));
            }
        };
        let mut retain = |out: Projection<'_>| {
            summaries.extend(out.text.into_iter().flat_map(|text| text.summary));
        };
        for object in self.state.stack_objects.iter().rev() {
            if let StackObject::TriggeredAbility(ability) = object {
                let definition = object
                    .source_definition_id()
                    .and_then(|id| id.catalog_id())
                    .map(|id| id.0)
                    .or_else(|| visible.reference(ability.source_ref()?).definition);
                triggered(definition, ability.triggering_amount);
            }
            let mut out = Projection::new(&visible, true);
            project_stack_object(&mut out, object);
            retain(out);
        }
        // A miracle reveal's instruction says it all; its own frame would
        // word it as a payment.
        let miracle = self.pending_miracle_cost();
        let parts = self.resolution_continuation();
        let announced_at = self
            .state
            .cast_caller
            .as_ref()
            .map_or(0, |caller| caller.continuation().len());
        for index in 0..=parts.len() {
            if index == announced_at {
                let mut out = Projection::new(&visible, true);
                self.project_announcement(&mut out)?;
                retain(out);
            }
            let Some(&part) = parts.get(index) else {
                continue;
            };
            let mut out = Projection::new(&visible, true);
            match part {
                ResolutionRef::Frame(effect) => {
                    triggered(
                        self.effect_source_reference(effect, viewer).definition,
                        effect.triggering_amount,
                    );
                    project_frame(&mut out, effect, &parts[index + 1..])?;
                }
                ResolutionRef::Decision(decision) if miracle.is_none() => {
                    project_decision(&mut out, decision)?
                }
                ResolutionRef::Decision(_) => {}
            }
            retain(out);
        }
        for trigger in self.viewer_pending_triggers(viewer) {
            triggered(
                self.pending_trigger_definition(trigger)
                    .catalog_id()
                    .map(|id| id.0),
                trigger.triggering_amount,
            );
            let mut out = Projection::new(&visible, true);
            project_pending_trigger(&mut out, trigger);
            retain(out);
        }
        amounts.append(&mut summaries);
        Ok(amounts)
    }

    fn project_announcement(&self, out: &mut Projection<'_>) -> Result<(), AgentError> {
        match &self.pending_choice {
            Some(PendingChoice::ChooseTargets { targeting, .. })
                if targeting.chosen_modes.len() > 1 =>
            {
                out.spell_modes(&targeting.chosen_modes);
            }
            Some(PendingChoice::DivideAmount { parent, .. }) => {
                if let DivisionParent::Spell(targeting) = parent.as_ref() {
                    if targeting.chosen_modes.len() > 1 {
                        out.spell_modes(&targeting.chosen_modes);
                    }
                }
                out.division(parent.chosen(), parent.divisions());
            }
            Some(PendingChoice::Pay { payment, .. }) => {
                project_pending_payment(out, payment)?;
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn stack_source_power(&self, object: &StackObject) -> Option<i32> {
        self.stack_object_reads(object, ContextRead::SourcePower)
            .then(|| self.permanent_power_or_lki(object.source_object()?))
            .flatten()
    }

    pub(crate) fn stack_paid_amount(&self, object: &StackObject) -> Option<(EffectValue, i32)> {
        let StackObject::ActivatedAbility(ability) = object else {
            return None;
        };
        let amount = ability.effects.iter().find_map(Effect::paid_cost_amount)?;
        let value = self.paid_cost_value(&amount, ability.controller, &ability.paid);
        Some((amount, value))
    }

    pub(super) fn stack_object_reads(&self, object: &StackObject, read: ContextRead) -> bool {
        match object {
            StackObject::ActivatedAbility(ability) => read.in_effects(&ability.effects),
            StackObject::TriggeredAbility(ability) => {
                crate::flow::resolution::stacked_trigger_rule(ability).reads(read)
            }
            StackObject::Spell(spell) => read.in_effects(
                self.state[spell.object]
                    .spell_effects
                    .in_modes(&spell.chosen_modes),
            ),
        }
    }
}

pub(crate) fn division_description(
    visible: &VisibleObjects<'_>,
    targets: &[Target],
    divisions: &[i32],
) -> String {
    targets
        .iter()
        .zip(divisions)
        .filter(|(_, amount)| **amount > 0)
        .map(|(target, amount)| {
            let reference = visible.target(*target).reference;
            let name = Projection::label(reference);
            match reference.object {
                Some(id) => format!("{amount} assigned to {name} (object {id})"),
                None => format!("{amount} assigned to {name}"),
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Project the payment and any departed object the spell or ability reads.
/// Both text and policy read these same public facts.
fn project_stack_object(out: &mut Projection<'_>, object: &StackObject) {
    let game = out.visible.game;
    out.division(object.targets(), object.target_divisions());
    // "The number of soul counters on this artifact" after it was sacrificed
    // to pay the cost: the source's last known information (CR 608.2h).
    if game.stack_object_reads(object, ContextRead::SourceLki) {
        if let Some(source) = object.source_object() {
            out.retained_object(source);
        }
    }
    if let StackObject::TriggeredAbility(ability) = object {
        if let Some(target) = ability
            .context
            .filter(|_| game.stack_object_reads(object, ContextRead::TriggeringObject))
        {
            out.retained_target(target, ability.departed.as_deref());
        }
    }
    if let StackObject::Spell(spell) = object {
        if let Some(extra) = spell
            .extra_entry_counters
            .as_deref()
            .filter(|counters| !counters.is_empty())
        {
            let counters: Vec<_> = extra.iter().collect();
            out.field("entry counters", &counters);
            out.summary(|| format!("Additional entry counters: {}.", counters.note()));
        }
    }
    if let Some(spent) = super::continuation::stack_receipt(object) {
        out.receipt(spent, object.source_object(), || {
            game.stack_object_reads(object, ContextRead::PaidCost)
        });
    }
}

/// Project a pending trigger's departed triggering object, as its
/// stacked ability will (`project_stack_object`).
fn project_pending_trigger(
    out: &mut Projection<'_>,
    trigger: &crate::flow::trigger::PendingTrigger,
) {
    let game = out.visible.game;
    if let Some(target) = trigger.context.filter(|_| {
        game.pending_trigger_rule(trigger)
            .is_some_and(|rule| rule.reads(ContextRead::TriggeringObject))
    }) {
        out.retained_target(target, trigger.departed.as_deref());
    }
}

/// Decisions following this frame resume with its receipt up to the next frame.
fn frame_reads_paid_cost(frame: &EffectFrame, following: &[ResolutionRef<'_>]) -> bool {
    let read = ContextRead::PaidCost;
    if read.in_effects(&frame.queue)
        || frame
            .iteration
            .as_ref()
            .is_some_and(|iteration| read.in_effects(&iteration.effects))
    {
        return true;
    }
    for part in following {
        let ResolutionRef::Decision(decision) = part else {
            break;
        };
        if decision
            .instructions()
            .any(|(_, effects)| read.in_effects(effects))
        {
            return true;
        }
    }
    false
}

/// Project a suspended effect frame's retained work. `text` additionally
/// renders its description and summaries; the policy occurrence is identical
/// either way.
fn project_frame(
    out: &mut Projection<'_>,
    effect: &EffectFrame,
    following: &[ResolutionRef<'_>],
) -> Result<(), AgentError> {
    let game = out.visible.game;
    if let Some(controller) = effect.resolving_controller {
        out.field("resolving controller", &controller);
    }
    // Source/trigger quantities can read departed characteristics after another
    // instruction has suspended. Their definition join alone cannot carry LKI.
    if let Some(source) = effect.source_ref() {
        out.retained_object(source);
    }
    if let Some(target) = effect.context {
        out.retained_target(
            target,
            game.frame_departed(effect).map(std::sync::Arc::as_ref),
        );
    }
    if let Some(attached) = effect.attached {
        out.retained_object(attached);
    }
    for target in &effect.targets {
        out.retained_target(target.target, None);
    }
    if !effect.queue.is_empty() {
        out.field("remaining instructions", &effect.queue);
        out.summary(|| format!("After this choice: {}", effect.queue.note()));
    }
    out.objects("selected", &effect.selected);
    out.objects("moved", &effect.moved);
    for departure in effect.moved_from.iter() {
        if let Some(lki) = out.visible.game.object_lki(departure.object) {
            out.lki(lki, Some(departure));
        }
    }
    for departed in effect.departed_pt.iter() {
        out.field("power as it left the graveyard", &departed.power);
        out.field("toughness as it left the graveyard", &departed.toughness);
    }
    out.objects("this way", &effect.this_way);
    out.objects("damaged", &effect.damaged);
    out.objects("created", &effect.created);
    if let Some(army) = effect.amassed {
        out.objects("amassed", &[army]);
    }
    if let Some(source) = &effect.selected_from {
        out.field("selection domain", source);
    }
    if effect.triggering_amount != 0 {
        out.field("DamageEvent::Amount", &effect.triggering_amount);
    }
    if effect.excess_damage != 0 {
        out.field("excess damage", &effect.excess_damage);
    }
    if let Some(choice) = &effect.chosen_value {
        out.field("chosen resolution value", choice.as_ref());
    }
    if effect.accepting.iter().any(|&accepted| accepted) {
        out.field("players accepting", &effect.accepting);
    }
    if effect.damaged_players.iter().any(|&damaged| damaged) {
        out.field("damaged player", &effect.damaged_players);
    }
    if effect.cards_drawn != 0 {
        out.field("cards drawn this way", &effect.cards_drawn);
    }
    if effect.life_lost != 0 {
        out.field("life lost this way", &effect.life_lost);
    }
    if effect.counters_removed != 0 {
        out.field("counters removed this way", &effect.counters_removed);
    }
    if effect.counters_moved != 0 {
        out.field("counters moved this way", &effect.counters_moved);
    }
    if effect.countered != 0 {
        out.field("countered this way", &effect.countered);
    }
    let source_definition = effect
        .source()
        .and_then(|object| game.observed_source_definition(object));
    if receipt_matters(&effect.spent, source_definition, effect.source()) {
        out.receipt(&effect.spent, effect.source(), || {
            frame_reads_paid_cost(effect, following)
        });
    }
    if let Some(player) = effect.triggering_player {
        out.field("triggering player", &player);
    }
    if let Some(key) = effect.ability_key {
        out.field("ability", &key.slot.index());
    }
    if let Some(object) = effect.chosen {
        out.object("chosen object", object);
    }
    if let Some(object) = effect.grantor {
        out.object("grantor", object);
    }
    if let Some(iteration) = &effect.iteration {
        out.field("remaining iteration subjects", &iteration.remaining.len());
        for target in &iteration.remaining {
            out.retained_target(target.target, None);
            out.target("remaining target", target.target);
            out.field_with_note(
                "target eligibility",
                &(target.requirement, target.legal),
                || {
                    let legal = if target.legal { "legal" } else { "illegal" };
                    format!("clause {} {legal}", target.requirement + 1)
                },
            );
        }
        out.effects("iteration instructions", &iteration.effects);
    }
    out.completion(&effect.completion)?;
    if let Some(batch) = &effect.batch {
        out.batch(batch);
    }
    Ok(())
}

/// Project a suspended decision's retained progress; see [`project_frame`].
fn project_decision(out: &mut Projection<'_>, decision: &Decision) -> Result<(), AgentError> {
    let visible = out.visible;
    let game = visible.game;
    match decision {
        Decision::ManaSpend {
            player,
            cost,
            spent,
            completion,
        } => {
            out.field("mana spent", &ManaSpent::of(spent));
            out.summary(|| {
                format!(
                    "Mana already spent in this payment: {}.",
                    mana_description(&crate::state::mana::Mana {
                        mana: spent.amounts(),
                        ..Default::default()
                    })
                )
            });
            for (mode, choice) in game.mana_spend_choices(*player, cost).iter().enumerate() {
                out.field("mode", &mode);
                out.field("spending option", &choice.unit);
            }
            match completion.as_ref() {
                SpendCompletion::Announced(payment) => {
                    out.payment(payment)?;
                    for permanent in payment
                        .receipt
                        .paid_as(How::Sacrificed)
                        .filter_map(|object| game.state.permanent_of(object))
                    {
                        out.target(
                            "cost sacrifice",
                            crate::state::game_object::Target::Permanent(permanent),
                        );
                    }
                }
                SpendCompletion::Resolution(payment) => {
                    out.decision_instructions(decision);
                    out.receipt(&payment.receipt, None, || false);
                    out.once_each_turn(payment.spends);
                }

                SpendCompletion::Foretell(card) | SpendCompletion::Suspend(card) => {
                    out.object_id("cast from hand", game.state.object_of(*card))
                }
                SpendCompletion::Upfront(_) => {}
            }
        }
        Decision::SelectObjects {
            pool,
            selected,
            min,
            max,
            walk,
            max_total_mana_value,
            slots,
            ..
        } => {
            if let Some(limit) = max_total_mana_value {
                out.field("maximum total mana value", limit);
                out.field(
                    "remaining total mana value",
                    &game.remaining_selection_mana_value(*limit, selected),
                );
            }
            if let Some(slots) = slots {
                out.field("one card per slot, slots", &slots.as_ref());
            }
            if decision.library_look().is_some() {
                out.object_ids("inspected", pool);
            }
            if let Some(walk) = walk {
                out.objects("chosen by earlier players", &walk.chosen);
                out.field("players still to choose", &walk.waiting);
                if walk.discard_in_place {
                    out.field("bind result", &EventBinding::ThisWay);
                }
                if let Some(limit) = walk.max_total_power {
                    out.field("maximum total power", &limit);
                }
            }
            out.objects("selected so far", selected);
            out.field_with_note("selection limits", &(min, max), || {
                format!("at least {min}, at most {max}")
            });
            out.summary(|| {
                format!(
                    "Selected {} of {min}–{max} permitted cards.",
                    selected.len()
                )
            });
            out.decision_instructions(decision);
        }
        Decision::ChooseConniver {
            candidates, others, ..
        } => {
            out.objects("choose the next conniver", candidates);
            out.objects("still to connive", others);
        }
        Decision::OrderMeldedCards { cards, .. } => {
            for (mode, card) in cards.iter().enumerate() {
                let definition = game.state.cards[*card].definition;
                out.reference(
                    "meld component",
                    VisibleReference::definition(Some(definition)),
                );
                out.note(|| {
                    format!(
                        "Order option {} places {} first.",
                        mode + 1,
                        default_content_pack()
                            .definition(definition)
                            .expect("physical card definition")
                            .name
                    )
                });
            }
        }
        Decision::AssignCombatDamage {
            attacker,
            blocker,
            pass,
            minimum,
            remaining,
            last,
            assigned,
            ..
        } => {
            out.object("combat damage source", *attacker);
            out.object("target", *blocker);
            out.field(
                "another damage step",
                &matches!(pass, crate::flow::game::CombatDamagePass::FirstStrike),
            );
            if let Some(combat) = &game.state.combat {
                for &id in &combat.first_strikers {
                    if let Some(object) = game.permanent_object(id) {
                        out.object("first-strike participant", object);
                    }
                }
            }
            out.field("minimum assignment", minimum);
            out.field("remaining", remaining);
            out.field("last blocker", last);
            out.field("assigned combat damage", assigned);
        }
        Decision::OrderEntryChoices { questions, .. } => {
            for q in questions {
                out.object_id("entering card", q.entrant());
            }
        }
        Decision::NameCard {
            after: crate::flow::decision::AfterNaming::Entry { question },
            ..
        } => {
            if let Some(object) = question.object {
                out.object_id("entering card", object);
            }
        }
        Decision::ChooseEntryValue {
            question,
            scope,
            bid,
            ..
        } => {
            if let Some(object) = question.object {
                out.object_id("entering card", object);
            }
            out.field_with_note(
                "entry choice",
                &(&question.kind, scope.start, scope.end),
                || {
                    let kind = question.kind.note();
                    format!("{kind} (options {} to {})", scope.start + 1, scope.end)
                },
            );
            if let Some(bid) = bid {
                out.field("life bid totals", &bid.totals);
                out.field("life bid passes", &bid.passes);
            }
        }
        Decision::OrderReplacement { candidates, .. } => {
            for (index, candidate) in candidates.iter().enumerate() {
                out.field("replacement option", &index);
                out.object("replacement source", candidate.source());
                out.field_tokens("replacement", &candidate.effect);
                out.note(|| candidate.description());
            }
        }
        Decision::Scry {
            looked,
            remaining,
            top,
            bottom,
            ..
        } => {
            out.object_ids("inspected", looked);
            out.object_ids("remaining", remaining);
            out.object_ids(KEPT_ON_TOP, top);
            out.object_ids("placed on bottom", bottom);
        }
        Decision::ManifestDread { looked, .. } => out.object_ids("inspected", looked),
        Decision::Surveil {
            looked, graveyard, ..
        } => {
            out.object_ids("inspected", looked);
            out.object_ids("selected for graveyard", graveyard);
        }
        Decision::OrderLibrary {
            object_ids,
            next,
            end,
            ..
        } => {
            out.object_ids("library order", object_ids);
            out.field("ordered prefix", next);
            out.field("library end", end);
        }
        Decision::OrderSpellCopies {
            spell,
            exceptions,
            recipients,
            next,
            ..
        } => {
            out.target("spell being copied", *spell);
            if !exceptions.is_empty() {
                out.field("copy exceptions", exceptions);
            }
            // The acting view renders the committed prefix with the live
            // offer aliases. Keep the existing policy field and reference order.
            out.object_id_fields("ordered copy recipients", &recipients[..*next]);
            out.object_ids("remaining copy recipients", &recipients[*next..]);
        }
        Decision::Payment(progress) | Decision::Behold(progress) => {
            // Only the front component can retain selections made so far.
            // Keep those objects in the visible reference table.
            let mut owed = std::borrow::Cow::Borrowed(progress.owed.as_slice());
            for (index, component) in progress.owed.iter().enumerate() {
                match component {
                    CostComponent::TapPower {
                        power,
                        toward,
                        selected,
                    } if index == 0 && !selected.is_empty() => {
                        out.object_ids("creatures chosen to tap", selected);
                        owed.to_mut()[index] = CostComponent::TapPower {
                            power: *power,
                            toward: *toward,
                            selected: Vec::new(),
                        };
                    }
                    CostComponent::RemoveCounters {
                        from,
                        kind,
                        remaining,
                        choosing_from,
                        eligible,
                    } if choosing_from.is_some() || !eligible.is_empty() => {
                        if index == 0 {
                            if let Some(object) = choosing_from {
                                out.object_id("permanent chosen for counter removal", *object);
                            }
                        }
                        owed.to_mut()[index] = CostComponent::RemoveCounters {
                            from: from.clone(),
                            kind: *kind,
                            remaining: *remaining,
                            choosing_from: None,
                            eligible: Vec::new(),
                        };
                    }
                    _ => {}
                }
            }
            out.field("remaining payment", &owed);
            out.receipt(&progress.receipt, None, || false);
            out.decision_instructions(decision);
            out.once_each_turn(progress.spends);
            if let Some(target) = progress.counters_on_decline {
                out.target("counter on decline", target);
            }
        }
        Decision::ChoosePaymentX { .. } | Decision::ChooseOption { .. } => {
            out.decision_instructions(decision);
        }
        Decision::ChooseObject {
            clause,
            excluded,
            optional,
            ..
        } => {
            out.field_with_note("choice", &(clause, optional), || {
                let optional = if *optional { " (optional)" } else { "" };
                format!("{}{optional}", clause.note())
            });
            out.decision_instructions(decision);
            for id in excluded {
                out.target("excluded", Target::Permanent(*id));
            }
        }
        Decision::DistributeCounters {
            kind, remaining, ..
        } => out.field_with_note("counters remaining", &(kind, remaining), || {
            counted_counters(*kind, *remaining as i64)
        }),
        Decision::SearchNamed {
            owner,
            name,
            remaining,
            any_number,
            ..
        } => {
            let known = name
                .as_deref()
                .and_then(|name| default_content_pack().catalog_name(name));
            let name = name.as_deref().unwrap_or("undefined name");
            out.field_tokens("named search", &(owner, known, remaining));
            out.note(|| match remaining {
                Some(limit) => {
                    format!("named search: {name} (seat {}, up to {limit})", owner.0 + 1)
                }
                None if *any_number => {
                    format!("named search: {name} (seat {}, any number)", owner.0 + 1)
                }
                None => format!("named search: {name} (seat {}, all matches)", owner.0 + 1),
            });
        }
        Decision::PartitionPiles {
            player,
            looked,
            next,
            face_up,
            public,
        } => {
            if *public {
                out.object_ids("revealed library cards", &looked[*next..]);
                out.object_ids("first pile", face_up);
                out.object_ids(
                    "second pile",
                    &pile_members(&looked[..*next], face_up, 1).collect::<Vec<_>>(),
                );
            } else if game.shares_information(visible.viewer, *player) {
                out.object_ids("inspected", looked);
                out.object_ids("face-up pile", face_up);
                out.field("ordered prefix", next);
            }
        }
        Decision::ChoosePile {
            looked,
            face_up,
            public,
            ..
        } => {
            if *public {
                out.object_ids("first pile", face_up);
                out.object_ids(
                    "second pile",
                    &pile_members(looked, face_up, 1).collect::<Vec<_>>(),
                );
            } else {
                out.object_ids("face-up pile", face_up);
                out.field("face-down pile size", &(looked.len() - face_up.len()));
            }
        }
        Decision::OpponentSplitsRevealed {
            owner,
            revealed,
            chosen,
            remaining,
            ..
        } => {
            out.object_ids("revealed cards", revealed);
            out.object_ids("chosen revealed cards", chosen);
            out.field_with_note("revealed choices remaining", &(owner, remaining), || {
                format!("{remaining} by {}", owner.note())
            });
            out.decision_instructions(decision);
        }
        Decision::DiscardFromRevealedHand {
            owner,
            predicate,
            optional,
            ..
        } => {
            out.field_with_note("discard from hand", &(owner, predicate), || {
                format!("{} from {}'s hand", predicate.note(), owner.note())
            });
            out.field("optional", optional);
        }
        Decision::Discard {
            remaining,
            selected,
            ..
        } => {
            out.field("discards remaining", remaining);
            out.object_ids("selected for discard", selected);
        }
        Decision::AttachOnEntry {
            aura, candidates, ..
        } => {
            out.object_id("entering Aura", *aura);
            for &target in candidates {
                out.target("legal attachment", target);
            }
        }
        Decision::EachPlayerMay { accepting, .. } => {
            out.field("players accepting", accepting);
            out.decision_instructions(decision);
        }
        Decision::Proliferate {
            candidates, chosen, ..
        } => {
            for &target in candidates {
                out.target("can proliferate", target);
            }
            for &target in chosen {
                out.target("chosen to proliferate", target);
            }
        }
        Decision::LegendRule { groups, keep, .. } => {
            for group in groups {
                out.object_ids("legend group", group);
            }
            out.object_ids("legends kept", keep);
        }
        Decision::EnterAttacking { object, .. } => out.object_id("entering card", *object),
        Decision::EnterAsCopy {
            object_id,
            candidates,
            ..
        } => {
            out.object_id("entering card", *object_id);
            for target in candidates {
                out.target("may copy", *target);
            }
        }
        Decision::Retarget {
            object,
            chosen,
            may_keep,
            ..
        } => {
            match object {
                crate::flow::retarget::Retargeted::Stack(target) => {
                    out.target("retargeted stack object", *target)
                }
                crate::flow::retarget::Retargeted::Copy(copy) => {
                    out.target("stack object being copied", copy.original())
                }
            }
            out.field_with_note("retarget", &(chosen.len(), may_keep), || {
                let keep = if *may_keep { "may" } else { "may not" };
                format!("{} chosen; {keep} keep the old target", chosen.len())
            });
            for target in chosen {
                out.target("new target", *target);
            }
            if !chosen.is_empty() {
                out.summary(|| {
                    let labels: Vec<_> = chosen
                        .iter()
                        .map(|target| Projection::label(visible.target(*target).reference))
                        .collect();
                    format!("New targets chosen so far: {}.", labels.join(", "))
                });
            }
            if let Some(target) = game.inherited_target(object, chosen.len()) {
                out.target("inherited target", target);
            }
        }
        Decision::ExileLinked {
            owner,
            zone,
            predicate,
            up_to,
            until,
            terms,
            grantee,
            source,
            ..
        } => {
            out.field_with_note(
                "linked exile",
                &(owner, zone, predicate, up_to, until, terms, grantee),
                || {
                    let limit = if *up_to { "up to " } else { "" };
                    format!(
                        "{limit}{} from {}'s {}; {} may play them {} ({})",
                        predicate.note(),
                        owner.note(),
                        zone.note(),
                        grantee.note(),
                        until.note(),
                        terms.note()
                    )
                },
            );
            if let Some(source) = source {
                out.object("linked source", *source);
            }
        }
        Decision::CastDuringResolution { offer, spends, .. } => {
            use crate::{
                flow::decision::{Leftover, OfferedCards},
                state::zone::ZoneType,
            };
            out.field(
                "pay casting costs",
                &(offer.cost != PlayCost::WithoutPayingManaCost),
            );
            match &offer.cards {
                OfferedCards::Zone(ZoneType::Graveyard) => {
                    out.field("cast from graveyard", &offer.predicate)
                }
                OfferedCards::Zone(_) => out.field("cast from hand", &offer.predicate),
                OfferedCards::Objects(objects) => {
                    for (object, zone) in game.live_cast_objects(objects) {
                        let field = if zone == ZoneType::Exile {
                            "cast from exile"
                        } else {
                            "cast from graveyard"
                        };
                        out.object_id(field, object);
                    }
                }
                OfferedCards::Library(objects) => {
                    for object in objects {
                        out.object_id("cast from library", *object);
                    }
                }
                OfferedCards::ExiledWith { source, owner } => {
                    out.object("exiled with", source.creator);
                    out.field("cast predicate", &offer.predicate);
                    if !owner.is_any() {
                        out.field("cast owner", owner);
                    }
                }
            }
            if offer.leave_stack == crate::state::permission::LeaveStack::ExileInsteadOfGraveyard {
                out.field("exile instants and sorceries", &true);
            }
            for limit in [offer.below, offer.budget].into_iter().flatten() {
                out.field("spell mana value limit", &limit);
            }
            out.decision_instructions(decision);
            if let Leftover::Bottom(exiled) = &offer.leftover {
                for exiled in exiled {
                    out.object_id("cascade exiled", *exiled);
                }
            }
            out.once_each_turn(*spends);
        }
        Decision::ManaUpfront { activation, .. } => {
            out.receipt(&activation.chosen, None, || false);
        }
        // Output and caller chains already have relation frames. Naming has name candidates.
        Decision::ManaChoice { .. } | Decision::Learn { .. } | Decision::NameCard { .. } => {}
    }
    Ok(())
}

/// "create 2 tapped Rat tokens attacking with a +1/+1 counter on each": the
/// resolved count and the entry terms replacements settled (CR 111.2, 508.4,
/// 614.1c), so the sentence matches what will enter.
fn pending_tokens_description(
    count: i32,
    noun: &str,
    entry: &ZoneEntry,
    attacking: bool,
) -> String {
    let plural = count != 1;
    let mut text = format!(
        "create {count} {}{noun}{}",
        if entry.tapped { "tapped " } else { "" },
        if plural { "s" } else { "" },
    );
    if attacking {
        text.push_str(" attacking");
    }
    let counters: Vec<String> = entry
        .counters
        .iter()
        .map(|(kind, amount)| {
            let name = counter_description(kind);
            if amount == 1 {
                let article = if name.starts_with(['a', 'e', 'i', 'o', 'u']) {
                    "an"
                } else {
                    "a"
                };
                format!("{article} {name} counter")
            } else {
                format!("{amount} {name} counters")
            }
        })
        .collect();
    if !counters.is_empty() {
        let each = if plural { "each" } else { "it" };
        text.push_str(&format!(" with {} on {each}", counters.join(" and ")));
    }
    text
}

/// The operation events a suspended instruction completes with.
fn completion_event_words(event: &GameEvent) -> &'static str {
    match event {
        GameEvent::Scried { .. } => "scry",
        GameEvent::Proliferated { .. } => "proliferate",
        GameEvent::Surveilled { .. } => "surveil",
        GameEvent::Connived { .. } => "connive",
        GameEvent::LibrarySearched { .. } => "library search",
        _ => unreachable!("only operation completion events are retained"),
    }
}

#[cfg(test)]
mod tests {
    use crate::state::ability::DamageKind;
    use crate::state::ability::DamageRecipientFilter;
    use crate::state::ability::Per;
    use crate::state::ability::TriggerSubject;
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        agent::{
            ability_description::triggered_ability_description,
            record_vocabulary::missing_program_tokens,
        },
        cards::{
            content_pack::DefinitionKind,
            tokens::{name_value, TokenKind},
        },
        flow::{decision::SuspendedResolution, zones::TransformCause},
        state::{
            ability::{Ability, Aggregate, ObjectProperty, ObjectSelector},
            effect::EffectDuration,
            game_object::PublicId,
            permanent::CounterKind,
            player::PlayerConfig,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    fn mountain_game(seed: u64) -> Game {
        mountain_game_with(seed, &[])
    }

    fn mountain_game_with(seed: u64, cards: &[&str]) -> Game {
        let mut deck = BTreeMap::from([("Mountain".to_string(), 40 - 4 * cards.len())]);
        deck.extend(cards.iter().map(|&name| (name.to_string(), 4)));
        Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck),
            ],
            seed,
            false,
        )
    }

    fn entry_notes(game: &Game, face: EntryFace) -> Vec<String> {
        let visible = game.visible_objects(PlayerId(0));
        let mut out = Projection::new(&visible, true);
        out.entry(&ZoneEntry {
            face,
            ..Default::default()
        });
        out.text.expect("text projection").notes
    }

    fn token_copy_batch(
        game: &Game,
        source: &crate::state::game_object::Object,
        exceptions: Vec<CopyException>,
    ) -> EventBatch {
        game.event_batch(
            EventBinding::None,
            [ProposedEvent::CreateTokens {
                definition: Box::new(TokenSource::Copy {
                    values: default_content_pack().copiable_values(source),
                    exceptions,
                }),
                controller: source.owner,
                count: 1,
                added: None,
                entry: ZoneEntry::default(),
            }],
        )
    }

    fn projected_frame(game: &Game, write: impl FnOnce(&mut Projection<'_>)) -> ContinuationFrame {
        let visible = game.visible_objects(PlayerId(0));
        let mut out = Projection::new(&visible, false);
        write(&mut out);
        let mut frame = ContinuationFrame::default();
        out.finish(&mut frame);
        frame
    }

    fn label(name: &str) -> (u16, i32) {
        (TokenKind::Text as u16, name_value(name))
    }

    #[test]
    fn choose_object_note_is_card_text() {
        let game = mountain_game(11);
        let visible = game.visible_objects(PlayerId(0));
        let mut out = Projection::new(&visible, true);
        project_decision(
            &mut out,
            &Decision::ChooseObject {
                player: PlayerId(0),
                clause: crate::state::ability::ObjectClause::creature_you_control(),
                excluded: Vec::new(),
                optional: true,
                effect: Box::new(Effect::GainLife {
                    who: crate::state::ability::PlayerSelector::You,
                    amount: EffectValue::Fixed(1),
                }),
            },
        )
        .unwrap();
        let notes = out.text.unwrap().notes;
        assert!(
            notes.contains(&"choice: Choose a creature you control (optional)".to_owned()),
            "{notes:?}"
        );
    }

    /// Different costs must not read alike: the note keeps every payload.
    #[test]
    fn cost_notes_keep_predicates_and_counter_kinds() {
        let remove = |kind| CostComponent::RemoveCounters {
            from: ObjectSelector::This,
            kind: Some(kind),
            remaining: 2,
            choosing_from: None,
            eligible: Vec::new(),
        };
        let notes = [
            CostComponent::Discard,
            CostComponent::DiscardMatching(Box::new(CardPredicate {
                subtype: Some("Mountain".into()),
                ..Default::default()
            })),
            remove(CounterKind::Charge),
            remove(CounterKind::PlusOnePlusOne),
        ]
        .map(|cost| cost.note());
        assert_ne!(notes[0], notes[1]);
        assert!(notes[1].contains("Mountain"), "{}", notes[1]);
        assert!(
            notes[2].starts_with("remove 2 charge counters"),
            "{}",
            notes[2]
        );
        assert!(
            notes[3].starts_with("remove 2 +1/+1 counters"),
            "{}",
            notes[3]
        );
    }

    #[test]
    fn departed_permanent_with_granted_trigger_reads_as_text() {
        use crate::state::ability::{AbilityOrigin, EffectiveTrigger};

        let mut game = mountain_game(12);
        let id = game
            .scenario_force_battlefield(PlayerId(0), "Mountain", false)
            .unwrap();
        let object = game.permanent_object(id).unwrap();
        game.move_object(object, ZoneType::Graveyard);
        let mut lki = game.object_lki(object).unwrap().clone();
        let ability = default_content_pack()
            .definitions()
            .find_map(|card| card.printed.abilities.first().cloned())
            .expect("a card with a triggered ability");
        let expected = triggered_ability_description(&ability, "permanent");
        lki.granted_abilities = Box::new([EffectiveTrigger {
            origin: AbilityOrigin::Own,
            inherited_from: None,
            acquired: None,
            slot: 3,
            ability,
            program: false,
        }]);

        let note = lki_characteristics_description(&lki);
        assert!(note.contains(&expected), "{note}");
        for internal in ["EffectiveTrigger", "origin", "slot", "::"] {
            assert!(!note.contains(internal), "{internal} in {note}");
        }
    }

    #[test]
    fn cycling_completion_has_catalog_tokens() {
        use crate::state::stack_object::ActivatedAbilityOnStack;

        let game = mountain_game(7);
        let player = PlayerId(0);
        let source_object = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let frame = projected_frame(&game, |out| {
            out.completion(&FrameCompletion::Activated {
                ability: ActivatedAbilityOnStack {
                    effects: Vec::new(),
                    copiable_ability: None,
                    program: false,
                    cant_be_copied: false,
                    source_transforms: 0,
                    inherited_from: None,
                    id: PublicId(0),
                    controller: player,
                    source_definition_id: game.state[source_object].definition_id,
                    source_object,
                    ability_index: 0,
                    answers: Default::default(),
                    attached: None,
                    x: 0,
                    loyalty_change: None,
                    linked_set: None,
                    acquired: None,
                    paid: PaymentReceipt::default(),
                },
                source_after_cost: None,
                cycling: true,
                exhaust: false,
            })
            .unwrap();
        });
        assert!(frame.effect_execution.contains(&label("cycling")));
    }

    #[test]
    fn resolution_payment_projects_selected_objects_as_joins() {
        use crate::flow::payment::PaymentProgress;

        let mut game = mountain_game(7);
        let player = PlayerId(0);
        let object = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let object = game.move_object(object, ZoneType::Battlefield);
        let cases = [
            (
                "creatures chosen to tap",
                CostComponent::TapPower {
                    power: 4,
                    toward: Toward::Crew,
                    selected: vec![object],
                },
                CostComponent::TapPower {
                    power: 4,
                    toward: Toward::Crew,
                    selected: Vec::new(),
                },
            ),
            (
                "permanent chosen for counter removal",
                CostComponent::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: None,
                    remaining: 2,
                    choosing_from: Some(object),
                    eligible: vec![object],
                },
                CostComponent::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: None,
                    remaining: 2,
                    choosing_from: None,
                    eligible: Vec::new(),
                },
            ),
        ];
        for (reference, selected, public) in cases {
            let decision = Decision::Payment(PaymentProgress::new(
                player,
                vec![selected],
                Vec::new(),
                Vec::new(),
            ));
            let frame = projected_frame(&game, |out| project_decision(out, &decision).unwrap());
            let tokens = &frame.effect_execution;
            let index = tokens
                .iter()
                .position(|&token| token == label("remaining payment"))
                .unwrap();
            let expected =
                crate::cards::tokens::rules_tokens(&[public], default_content_pack()).unwrap();
            assert_eq!(&tokens[index + 1..][..expected.len()], expected.as_slice());
            let index = tokens
                .iter()
                .rposition(|&token| token == label(reference))
                .unwrap();
            let slot = tokens[index + 1].1 as usize;
            let visible = game.visible_objects(player).object_reference(object);
            assert!(visible.object.is_some());
            assert_eq!(frame.effect_execution_references[slot - 1], visible);
        }
    }

    #[test]
    fn resolution_counter_removal_hides_eligible_objects_before_object_selection() {
        use crate::flow::payment::PaymentProgress;

        let game = mountain_game(7);
        let player = PlayerId(0);
        let object = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let project = |eligible| {
            let decision = Decision::Payment(PaymentProgress::new(
                player,
                vec![CostComponent::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: None,
                    remaining: 2,
                    choosing_from: None,
                    eligible,
                }],
                Vec::new(),
                Vec::new(),
            ));
            projected_frame(&game, |out| project_decision(out, &decision).unwrap()).effect_execution
        };
        assert_eq!(project(vec![object]), project(Vec::new()));
    }

    fn referenced_definition(frame: &ContinuationFrame, name: &str) -> Option<u32> {
        let tokens = &frame.effect_execution;
        let offset = tokens.iter().position(|&token| token == label(name))?;
        let slot = tokens[offset + 1].1 as usize;
        frame.effect_execution_references[slot - 1].definition
    }

    fn assert_pending_exceptions(frame: &ContinuationFrame, expected: &[CopyException]) {
        let tokens = &frame.effect_execution;
        let start = tokens
            .iter()
            .position(|&t| t == label("copy exceptions"))
            .unwrap()
            + 1;
        let end = tokens
            .iter()
            .position(|&t| t == label("bind result"))
            .unwrap();
        assert_eq!(
            tokens[start..end],
            crate::cards::tokens::rules_tokens(&expected, default_content_pack()).unwrap()
        );
    }

    fn departing_copy_frame(game: &mut Game, object: ObjectId) -> ContinuationFrame {
        game.move_object(object, ZoneType::Graveyard);
        let lki = game.object_lki(object).expect("departed permanent");
        assert!(lki.copiable.is_some());
        projected_frame(game, |out| out.lki(lki, None))
    }

    #[test]
    fn double_faced_copy_rows_only_name_an_exposed_back_face() {
        let pack = default_content_pack();
        let player = PlayerId(0);
        let cards = [
            "Mirrorhall Mimic",
            "Glasspool Mimic",
            "Delver of Secrets",
            "Stitched Assistant",
            "Cecil, Dark Knight",
        ];
        let [mirrorhall, glasspool, delver, assistant, cecil] = cards;
        let mut game = mountain_game_with(554, &cards);
        game.keep_opening_hands();
        let assistant = game
            .scenario_force_battlefield(player, assistant, true)
            .unwrap();
        let zombie = game.create_token("token.zombie", player).unwrap();
        let front = game
            .scenario_force_battlefield(player, cecil, true)
            .unwrap();
        let back = game
            .scenario_force_battlefield(player, cecil, true)
            .unwrap();
        game.transform_permanent(back, TransformCause::Instruction);
        let [assistant, zombie, front, back] =
            [assistant, zombie, front, back].map(|id| game.permanent_object(id).unwrap());
        let top = game.state.zones.top(ZoneType::Library, player).unwrap();
        let manifest = game.manifest(top, player);

        let cecil = &game.state[front];
        let token = crate::state::game_object::Object::token_with_copiable_values(
            PublicId(0),
            player,
            &pack.copiable_values(cecil),
            &[],
        );
        for control in [cecil, &token] {
            assert_eq!(
                pack.object_row(control).back_face.as_deref(),
                Some("Cecil, Redeemed Paladin")
            );
        }

        for (target, catalog) in [
            (assistant, Some(game.state[assistant].definition_id)),
            (zombie, Some(game.state[zombie].definition_id)),
            (manifest, None),
            (front, None),
            (back, Some(game.state[back].definition_id)),
        ] {
            for (host, duration) in [
                (mirrorhall, None),
                (glasspool, None),
                (delver, Some(EffectDuration::EndOfTurn)),
            ] {
                let mut game = game.clone();
                let permanent = game.scenario_force_battlefield(player, host, true).unwrap();
                let object = game.permanent_object(permanent).unwrap();
                let mut frame = EffectFrame::new(
                    player,
                    vec![Effect::BecomeCopy {
                        what: ObjectSelector::This,
                        of: ObjectSelector::Selected,
                        exceptions: vec![],
                        retain_ability: false,
                        duration,
                    }],
                );
                frame.bind_source(Some(object), Some(object));
                frame.selected.push(target);
                game.run_frame(frame);

                let case = format!("{host} copying {:?}", game.state[target].name);
                let values = if duration.is_some() {
                    game.state.effects.copy_on(object).unwrap().0
                } else {
                    &pack.copiable_values(&game.state[object])
                };
                assert!(values.copy_overrides_faces, "{case}");
                assert_eq!(values.definition.back_face, None, "{case}");
                assert_eq!(pack.catalog_copiable_row(values), catalog, "{case}");

                let batch = token_copy_batch(&game, &game.copiable_object(object), vec![]);
                let pending = projected_frame(&game, |out| out.batch(&batch));
                let departed = departing_copy_frame(&mut game, object);
                for frame in [pending, departed] {
                    let tokens = &frame.effect_execution;
                    assert!(tokens.contains(&label("copy overrides faces")), "{case}");
                    assert_eq!(missing_program_tokens(tokens), Default::default(), "{case}");
                }
            }
        }
    }

    #[test]
    fn last_known_characteristics_match_a_fresh_projection_in_both_forks() {
        let mut game = mountain_game(554);
        let owner = PlayerId(0);
        let source = default_content_pack()
            .instantiate("Gray Ogre", owner, PublicId(0))
            .unwrap();
        let batch = token_copy_batch(
            &game,
            &source,
            vec![CopyException::SetBasePt {
                power: Some(7),
                toughness: None,
            }],
        );
        let token = game.complete_immediate_batch(batch)[0]
            .arrivals()
            .next()
            .unwrap();
        game.move_object(token, ZoneType::Exile);
        let departure = RetainedDeparture::new(token);
        let check = |game: &Game, viewer| {
            let visible = game.visible_objects(viewer);
            let project = |cache| {
                let mut out = Projection::new(&visible, true);
                out.lki(game.object_lki(token).unwrap(), cache);
                let mut frame = ContinuationFrame::default();
                out.finish(&mut frame);
                frame
            };
            let fresh = project(None);
            assert_eq!(project(Some(&departure)), fresh);
            fresh.effect_execution
        };
        let before = check(&game, owner);
        let mut fork = game.clone();
        let mut lki = fork.object_lki(token).unwrap().clone();
        lki.counters.change(CounterKind::PlusOnePlusOne, 3);
        fork.record_object_lki(lki);
        for viewer in [owner, PlayerId(1)] {
            assert_ne!(check(&fork, viewer), before);
            assert_eq!(check(&game, viewer), before);
        }
    }

    #[test]
    fn last_known_token_copy_reuses_the_departed_reference_and_keeps_exceptions() {
        let pack = default_content_pack();
        let viewer = PlayerId(0);
        let mut game = mountain_game(554);
        let source = pack.instantiate("Gray Ogre", viewer, PublicId(0)).unwrap();
        for excepted in [false, true] {
            let exceptions = if excepted {
                vec![CopyException::SetBasePt {
                    power: Some(4),
                    toughness: Some(5),
                }]
            } else {
                Vec::new()
            };
            let batch = token_copy_batch(&game, &source, exceptions);
            let results = game.complete_immediate_batch(batch);
            let token = results[0].arrivals().next().unwrap();
            let frame = departing_copy_frame(&mut game, token);
            let tokens = &frame.effect_execution;
            assert_eq!(
                frame.effect_execution_references[0].definition,
                Some(source.definition_id.0)
            );
            assert!(!tokens.contains(&label("copy definition")));
            assert!(!tokens.contains(&(TokenKind::Structure as u16, name_value("CardDefinition"))));
            assert_eq!(tokens.contains(&label("copy exceptions")), excepted);
            assert_eq!(
                tokens.contains(&(
                    TokenKind::Variant as u16,
                    name_value("Modification::SetBasePt")
                )),
                excepted
            );
            assert_eq!(
                tokens
                    .iter()
                    .filter(
                        |&&token| token == (TokenKind::Structure as u16, name_value("CardDefId"))
                    )
                    .count(),
                1,
                "only the existing last known definition field carries a raw id"
            );
        }
    }

    #[test]
    fn last_known_copiable_forms_without_catalog_faces_keep_the_full_definition() {
        let pack = default_content_pack();
        let viewer = PlayerId(0);
        let mut game = mountain_game(554);
        let face_down = game.state.zones.top(ZoneType::Library, viewer).unwrap();
        let face_down = game.manifest(face_down, viewer);
        let full_definition = (TokenKind::Structure as u16, name_value("CardDefinition"));
        let frame = departing_copy_frame(&mut game, face_down);
        assert!(frame.effect_execution.contains(&full_definition));
        assert!(frame.effect_execution_references[0].definition.is_none());

        let mut cecil = pack
            .instantiate("Cecil, Dark Knight", viewer, PublicId(0))
            .unwrap();
        let front = pack.transforming_faces(&cecil).unwrap();
        for faces in [front.clone(), front.turned_over()] {
            cecil.show_transforming_face(faces);
            let permanent = game
                .scenario_force_battlefield(viewer, "Mountain", true)
                .unwrap();
            let object = game.permanent_object(permanent).unwrap();
            game.state[object].become_copy_of(&cecil, &[]);
            let frame = departing_copy_frame(&mut game, object);
            assert!(
                frame.effect_execution.contains(&full_definition),
                "{} is single-faced",
                cecil.name
            );
        }
    }

    #[test]
    fn fallback_copy_encodes_only_exceptions_still_to_apply() {
        use crate::state::ability::{TriggerCondition, TriggerSubject};

        let pack = default_content_pack();
        let viewer = PlayerId(0);
        let mut game = mountain_game(554);
        let cecil = pack
            .instantiate("Cecil, Dark Knight", viewer, PublicId(0))
            .unwrap();
        let inherited = CopyException::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![Effect::gain_life(2)].into(),
        }));
        let permanent = game
            .scenario_force_battlefield(viewer, "Mountain", true)
            .unwrap();
        let object = game.permanent_object(permanent).unwrap();
        game.state[object].become_copy_of(&cecil, &[inherited]);

        let extra = CopyException::Nonlegendary;
        let batch = token_copy_batch(&game, &game.state[object], vec![extra.clone()]);
        let pending = projected_frame(&game, |out| out.batch(&batch));
        let departed = departing_copy_frame(&mut game, object);

        for frame in [&departed, &pending] {
            let tokens = &frame.effect_execution;
            assert!(tokens.contains(&(TokenKind::Structure as u16, name_value("CardDefinition"))));
            assert_eq!(
                tokens
                    .iter()
                    .filter(|&&token| {
                        token == (TokenKind::Variant as u16, name_value("Effect::GainLife"))
                    })
                    .count(),
                1,
                "the full definition includes the granted ability once"
            );
        }
        assert!(!departed
            .effect_execution
            .contains(&label("copy exceptions")));
        assert_pending_exceptions(&pending, &[extra]);
    }

    #[test]
    fn pending_token_copy_of_a_melded_permanent_references_the_catalog() {
        let pack = default_content_pack();
        let viewer = PlayerId(0);
        let game = mountain_game(554);
        let result = pack.definition_id("Ragnarok, Divine Deliverance").unwrap();
        assert_eq!(pack.row(result).unwrap().kind, DefinitionKind::MeldResult);
        let mut fang = pack
            .instantiate("Fang, Fearless l'Cie", viewer, PublicId(0))
            .unwrap();
        fang.show_melded(result, pack.definition(result).unwrap().printed.clone());
        let batch = token_copy_batch(&game, &fang, Vec::new());
        let frame = projected_frame(&game, |out| out.batch(&batch));
        let tokens = &frame.effect_execution;
        assert_eq!(
            referenced_definition(&frame, "copy definition"),
            Some(result.0)
        );
        assert!(!tokens.contains(&(TokenKind::Structure as u16, name_value("CardDefinition"))));
    }

    #[test]
    fn pending_token_copy_keeps_catalog_faces_and_applies_new_exceptions_after_inherited_ones() {
        let pack = default_content_pack();
        let viewer = PlayerId(0);
        let game = mountain_game(554);
        let ran = pack
            .instantiate("Ran and Shaw", viewer, PublicId(0))
            .unwrap();
        let mut cecil = pack
            .instantiate("Cecil, Dark Knight", viewer, PublicId(0))
            .unwrap();
        let cecil_front = cecil.definition_id;
        let inherited = CopyException::SetBasePt {
            power: Some(7),
            toughness: None,
        };
        let back = pack.transforming_faces(&cecil).unwrap().turned_over();
        cecil.apply_copy_exceptions(std::slice::from_ref(&inherited));
        cecil.show_transforming_face(back);
        let extra = CopyException::Nonlegendary;
        for (source, front, expected) in [
            (&ran, None, vec![extra.clone()]),
            (&cecil, Some(cecil_front), vec![inherited, extra.clone()]),
        ] {
            let batch = token_copy_batch(&game, source, vec![extra.clone()]);
            let frame = projected_frame(&game, |out| out.batch(&batch));
            let tokens = &frame.effect_execution;
            assert_eq!(
                referenced_definition(&frame, "copy definition"),
                Some(source.definition_id.0)
            );
            assert_eq!(
                referenced_definition(&frame, "copy front face"),
                front.map(|id| id.0)
            );
            for name in ["CardDefinition", "CardDefId", "CopyEffect"] {
                assert!(!tokens.contains(&(TokenKind::Structure as u16, name_value(name))));
            }
            assert_pending_exceptions(&frame, &expected);
        }
    }

    #[test]
    fn last_known_cast_caller_and_announcement_each_describe_departed_objects() {
        use crate::state::mana::ManaCost;

        let viewer = PlayerId(0);
        let mut game = mountain_game_with(554, &["Lightning Bolt"]);
        game.keep_opening_hands();
        let departed = std::array::from_fn::<_, 2, _>(|_| {
            let id = game
                .scenario_force_battlefield(viewer, "Mountain", true)
                .unwrap();
            let object = game.permanent_object(id).unwrap();
            game.move_object(object, ZoneType::Graveyard);
            object
        });
        game.scenario_force_card_in_hand(viewer, "Lightning Bolt")
            .unwrap();
        let spell = *game
            .state
            .zones
            .zone_objects(ZoneType::Hand, viewer)
            .last()
            .unwrap();
        game.state[spell].spell_effects = vec![Effect::gain_life(
            ObjectSelector::Paid(How::Tapped).property(ObjectProperty::ManaValue, Aggregate::Sum),
        )]
        .into();
        game.scenario_refresh_priority().unwrap();
        *game.state.cast_caller_mut() = Some(Box::new(SuspendedResolution {
            frame: EffectFrame {
                moved_from: departed.into_iter().map(RetainedDeparture::new).collect(),
                ..EffectFrame::new(viewer, Vec::new())
            },
            decision: Decision::Surveil {
                player: viewer,
                looked: Vec::new(),
                graveyard: Vec::new(),
            },
        }));

        let (object, cast) = game
            .announce_spell_on_stack(viewer, spell, CastChoices::default())
            .unwrap();
        let mut receipt = PaymentReceipt::default();
        receipt.contribute(departed[1], How::Tapped, Toward::Waterbend);
        game.pending_choice = Some(PendingChoice::Pay {
            player: viewer,
            payment: Box::new(Payment {
                stage: Default::default(),
                operation: Operation::Spell {
                    object,
                    cast,
                    next_spell_costs: Vec::new(),
                },
                owed: vec![CostComponent::Mana {
                    cost: ManaCost::parse("{1}"),
                    help: Default::default(),
                }],
                receipt,
            }),
        });

        let mut frames = game.continuation_frames(viewer);
        let caller = frames
            .iter()
            .position(|frame| frame.kind == kind::RESOLUTION)
            .unwrap();
        let announcement = frames
            .iter()
            .position(|frame| frame.kind == kind::ANNOUNCEMENT)
            .unwrap();
        assert!(caller < announcement);
        let definition = default_content_pack().definition_id("Mountain").unwrap().0;
        for (index, count) in [(caller, 2), (announcement, 1)] {
            let frame = &frames[index];
            assert_eq!(
                frame
                    .effect_execution
                    .iter()
                    .filter(|&&token| token == label("last known characteristics"))
                    .count(),
                count,
            );
            assert_eq!(
                referenced_definition(frame, "pre-event object"),
                Some(definition)
            );
        }

        game.project_effect_execution(viewer, &mut frames, true)
            .unwrap();
        for (index, count) in [(caller, 2), (announcement, 1)] {
            let frame = &frames[index];
            assert!(frame
                .effect_execution_description
                .as_deref()
                .unwrap()
                .contains("last known characteristics:"));
            assert_eq!(
                frame
                    .effect_execution_summary
                    .iter()
                    .filter(|line| line.starts_with("Last known Mountain:"))
                    .count(),
                count,
            );
        }
    }

    #[test]
    fn last_known_damage_trigger_projects_its_amount_and_departed_source_together() {
        use crate::state::{
            ability::{Aggregate, ObjectProperty, TriggerCondition},
            card::PrintedCharacteristics,
            game_object::AbilitySource,
            stack_object::{StackObject, TriggeredAbilityOnStack},
        };
        use std::sync::Arc;

        let viewer = PlayerId(0);
        let mut game = mountain_game(554);
        game.keep_opening_hands();
        let permanent = game
            .scenario_force_battlefield(viewer, "Mountain", true)
            .unwrap();
        let object = game.state.permanents[permanent].as_ref().unwrap().object;
        let definition = game.state[object].definition_id;
        game.move_object(object, ZoneType::Graveyard);
        let id = game.state.id_gen_mut().next_id();
        game.state
            .stack_objects_mut()
            .push(StackObject::TriggeredAbility(TriggeredAbilityOnStack {
                follows_departure: false,
                inherited_from: None,
                id,
                controller: viewer,
                source_identity: Some(AbilitySource::exact(object)),
                source_lki: None,
                source_face: Some(Arc::new(PrintedCharacteristics {
                    abilities: vec![Ability::Triggered {
                        condition: TriggerCondition::DealsDamage {
                            kind: DamageKind::Any,
                            source: TriggerSubject::This,
                            to: DamageRecipientFilter::Any,
                            per: Per::Batch,
                            min_amount: None,
                        },
                        intervening_if: None,
                        program: vec![Effect::draw_cards(
                            ObjectSelector::This
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        )]
                        .into(),
                    }],
                    ..Default::default()
                })),
                source_definition_id: Some(definition),
                ability_index: 0,
                program: false,
                triggering_amount: 3,
                remembered: Vec::new(),
                source_transforms: 0,
                answers: Default::default(),
                context: None,
                departed: None,
                player: None,
                kicked: false,
                x: 0,
                spent: PaymentReceipt::default(),
                chosen_modes: Vec::new(),
                inline: None,
                acquired: None,
            }));

        let mut frames = game.continuation_frames(viewer);
        let [frame] = frames.as_slice() else {
            panic!("one stacked damage trigger");
        };
        assert!(frame
            .effect_execution
            .windows(2)
            .any(|part| part == [label("DamageEvent::Amount"), (TokenKind::Integer as u16, 3),]));
        assert!(frame
            .effect_execution
            .contains(&label("last known characteristics")));
        game.project_effect_execution(viewer, &mut frames, true)
            .unwrap();
        assert!(frames[0].effect_execution_summary[0].starts_with("Last known Mountain:"));
    }

    #[test]
    fn suspended_chosen_instruction_keeps_the_departed_payers_snapshot() {
        let viewer = PlayerId(0);
        let mut game = mountain_game_with(554, &["Gray Ogre", "Hill Giant"]);
        game.keep_opening_hands();
        let payer = game
            .scenario_force_battlefield(viewer, "Gray Ogre", true)
            .unwrap();
        let payer = game.permanent_object(payer).unwrap();
        let definition = game.state[payer].definition_id.0;
        game.move_object(payer, ZoneType::Graveyard);
        let recipient = game
            .scenario_force_battlefield(viewer, "Hill Giant", true)
            .unwrap();

        let kind = CounterKind::PlusOnePlusOne;
        let mut effect = EffectFrame::new(
            viewer,
            vec![Effect::PutCounters {
                on: ObjectSelector::chosen(CardPredicate::creature()),
                kind,
                amount: ObjectSelector::Paid(How::Sacrificed)
                    .property(ObjectProperty::Toughness, Aggregate::Sum),
            }],
        );
        effect
            .spent
            .contribute(payer, How::Sacrificed, Toward::Printed);
        game.run_frame(effect);
        let suspended = game.state.suspended_decision.as_ref().unwrap();
        assert!(suspended.frame.queue.is_empty());
        assert!(matches!(suspended.decision, Decision::ChooseObject { .. }));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());

        let frames = game.continuation_frames(viewer);
        let [frame, obligation] = frames.as_slice() else {
            panic!("one resolution frame and its choice");
        };
        assert_eq!(frame.kind, kind::RESOLUTION);
        assert_eq!(referenced_definition(frame, "paid by"), Some(definition));
        assert_eq!(
            referenced_definition(frame, "pre-event object"),
            Some(definition)
        );
        assert!(frame
            .effect_execution
            .contains(&label("last known characteristics")));
        assert!(obligation
            .effect_execution
            .contains(&label(CHOSEN_INSTRUCTION)));

        let context = game.decision_context(viewer).unwrap();
        assert!(context.pending.iter().any(|line| {
            line.starts_with("Last known Gray Ogre:") && line.contains("toughness 2")
        }));

        game.execute_decision_action(&crate::agent::action::Action::SelectCard {
            player: viewer,
            object: game.permanent_object(recipient).unwrap(),
        })
        .unwrap();
        assert_eq!(game.characteristics(recipient).toughness, 5);
    }

    #[test]
    fn resolution_payment_branch_reads_the_resolvers_receipt() {
        use crate::{flow::payment::PaymentProgress, state::mana::ManaCost};

        let viewer = PlayerId(0);
        let mut game = mountain_game_with(554, &["Gray Ogre", "Hill Giant"]);
        game.keep_opening_hands();
        let [original, resolving] = ["Gray Ogre", "Hill Giant"].map(|name| {
            let permanent = game.scenario_force_battlefield(viewer, name, true).unwrap();
            let object = game.permanent_object(permanent).unwrap();
            game.move_object(object, ZoneType::Graveyard);
            object
        });
        let cost = ManaCost::parse("{1}");
        let mut payment = PaymentProgress::new(
            viewer,
            vec![CostComponent::Mana {
                cost: cost.clone(),
                help: Default::default(),
            }],
            vec![Effect::gain_life(
                ObjectSelector::Paid(How::Tapped)
                    .property(ObjectProperty::Toughness, Aggregate::Sum),
            )],
            Vec::new(),
        );
        payment
            .receipt
            .contribute(resolving, How::Tapped, Toward::Waterbend);
        let mut frame = EffectFrame::new(viewer, Vec::new());
        frame
            .spent
            .contribute(original, How::Tapped, Toward::Printed);
        game.state.players[viewer.0].mana_pool = Mana::parse("WR").into();

        for decision in [
            Decision::Payment(payment.clone()),
            Decision::ManaSpend {
                player: viewer,
                cost,
                spent: PaymentReceipt::default(),
                completion: Box::new(SpendCompletion::Resolution(payment)),
            },
        ] {
            game.continue_resolution(frame.clone(), Some(decision));
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let frames = game.continuation_frames(viewer);
            let [frame, obligation] = frames.as_slice() else {
                panic!("one resolution frame and its payment");
            };
            let pack = default_content_pack();
            assert_eq!(
                referenced_definition(frame, "pre-event object"),
                Some(pack.definition_id("Gray Ogre").unwrap().0)
            );
            assert_eq!(
                referenced_definition(obligation, "paid by"),
                Some(pack.definition_id("Hill Giant").unwrap().0)
            );
            assert!(obligation.effect_execution.contains(&label("if paid")));
            assert!(!obligation
                .effect_execution
                .contains(&label("last known characteristics")));
        }

        game.execute_decision_action(&crate::agent::action::Action::ChooseMode {
            player: viewer,
            mode: 0,
        })
        .unwrap();
        assert_eq!(game.state.players[viewer.0].life, 22);
    }

    #[test]
    fn suspended_exile_named_retains_only_catalog_names_in_tokens() {
        let viewer = PlayerId(0);
        for (name, token) in [
            ("Mountain", (TokenKind::Text as u16, name_value("Mountain"))),
            ("Aboshan, Cephalid Emperor", (TokenKind::Null as u16, 0)),
        ] {
            let mut game = mountain_game(0);
            game.keep_opening_hands();
            let effects = vec![
                Effect::Scry { count: 1 },
                Effect::ExileNamed {
                    name: name.into(),
                    player: crate::state::ability::PlayerSelector::EachOpponent,
                    count: Some(1),
                },
            ];
            game.run_frame(EffectFrame {
                program: effects.clone(),
                ..EffectFrame::new(viewer, effects)
            });
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let mut frames = game.continuation_frames(viewer);
            game.project_effect_execution(viewer, &mut frames, true)
                .unwrap();
            let frame = frames
                .iter()
                .find(|frame| frame.kind == 5)
                .expect("suspended scry");
            let payload = [
                (TokenKind::Variant as u16, name_value("Effect::ExileNamed")),
                (TokenKind::Field as u16, name_value("name")),
                token,
            ];
            for tokens in [&frame.program, &frame.effect_execution] {
                assert!(tokens.windows(payload.len()).any(|part| part == payload));
            }
            assert!(frame.program_description.as_deref().unwrap().contains(name));
            assert!(frame
                .effect_execution_summary
                .iter()
                .any(|line| line.contains(name)));
        }
    }

    #[test]
    fn entry_attachment_uses_a_visible_reference() {
        let viewer = PlayerId(0);
        let mut game = mountain_game(3034);
        let permanent = game
            .scenario_force_battlefield(viewer, "Mountain", true)
            .unwrap();
        let object = game.state.permanents[permanent].as_ref().unwrap().object;
        for (attachment, reference) in [
            (
                AttachmentTarget::Permanent(object),
                game.visible_reference(object, viewer),
            ),
            (
                AttachmentTarget::of_player(PlayerId(1)),
                VisibleReference::player(1),
            ),
        ] {
            let frame = projected_frame(&game, |out| {
                out.entry(&ZoneEntry {
                    attached_to: Some(attachment),
                    ..Default::default()
                })
            });
            let label = (TokenKind::Text as u16, name_value("enters attached to"));
            assert!(frame
                .effect_execution
                .windows(2)
                .any(|pair| pair == [label, (TokenKind::Integer as u16, 1)]));
            assert_eq!(frame.effect_execution_references[0], reference);
        }
    }

    /// A modal back face entering is not a transformation (CR 712.9,
    /// 712.10), and each entry form records only its own historical key:
    /// `manifested`, `transformed`, `modal_back` or the `meld` pair.
    #[test]
    fn an_entry_face_reads_and_records_only_its_own_form() {
        let game = mountain_game(712_11);
        let modal = entry_notes(&game, EntryFace::ModalBack);
        assert!(modal.iter().any(|note| note == "enters back face up: true"));
        assert!(!modal
            .iter()
            .any(|note| note.starts_with("enters transformed")));
        assert_eq!(
            entry_notes(&game, EntryFace::Transformed),
            ["effect execution: true", "enters transformed: true"]
        );
        assert!(entry_notes(&game, EntryFace::Front).is_empty());

        // Each form records only its historical key, where the old fields
        // sat: between `face_down` and the end of this default entry.
        let bytes = |face| {
            serde_json::to_string(&ZoneEntry {
                face,
                ..Default::default()
            })
            .unwrap()
        };
        let library = game
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0));
        let partner = game.state.card_of(library[0]).unwrap();
        let partner_index = serde_json::to_string(&partner).unwrap();
        let front = bytes(EntryFace::Front);
        let with = |keys: &str| front.replace(r#""transformed":false"#, keys);
        assert!(front.ends_with(r#""face_down":false,"transformed":false}"#));
        assert_eq!(bytes(EntryFace::Transformed), with(r#""transformed":true"#));
        assert_eq!(
            bytes(EntryFace::ModalBack),
            with(r#""transformed":false,"modal_back":true"#)
        );
        assert_eq!(
            bytes(EntryFace::FaceDown),
            with(r#""manifested":true,"transformed":false"#)
        );
        assert_eq!(
            bytes(EntryFace::Melded {
                partner,
                result: CardDefId(7),
            }),
            with(&format!(
                r#""transformed":false,"meld":[{partner_index},7]"#
            ))
        );
    }
}
