//! Fact and shared-effect encoders hash names in three namespaces: rules
//! tokens, card names and combat restrictions. [`record_names`] lists each
//! name and the program token whose embedding it shares, if any (for example,
//! granted `flying` and printed `Keyword::flying`).
//!
//! [`runtime_tokens`] registers symbols supplied by runtime projections,
//! including those aliases. Together with printed [`catalog_tokens`] they
//! form the policy's program vocabulary.

use std::{
    collections::{BTreeSet, HashSet},
    sync::LazyLock,
};

use crate::{
    agent::{
        ability_description::{condition_text, predicate_description},
        effect_execution::EXECUTION_TEXT,
        observation::MODIFICATION_NAMES,
        observation_encoder::{PLAY_GRANT, PLAY_GRANT_SOURCE, POOLED_MANA, SPENT_TYPE, WARD},
    },
    cards::{
        content_pack::default_content_pack,
        tokens::{catalog_tokens, name_value, quality_token, TokenKind},
    },
    state::{
        card::{Keyword, SourceQuality},
        mana::Color,
        permanent::CounterKind,
        subtype::subtypes,
    },
};

/// Which id column family a name belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecordNamespace {
    Token,
    Name,
    Restriction,
}

impl RecordNamespace {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Token => "token",
            Self::Name => "name",
            Self::Restriction => "restriction",
        }
    }
}

/// One encodable name: `value` is the hash an encoder writes; `token` is the
/// `(kind, value)` learning token card text uses for the same concept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordName {
    pub namespace: RecordNamespace,
    pub name: String,
    pub value: i32,
    pub token: Option<(u16, i32)>,
}

/// A named program token emitted by a runtime projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeToken {
    pub kind: TokenKind,
    pub name: String,
    pub value: i32,
}

#[derive(Default)]
struct Vocabulary {
    records: Vec<RecordName>,
    runtime: Vec<RuntimeToken>,
    content_names: BTreeSet<String>,
}

impl Vocabulary {
    fn record(&mut self, namespace: RecordNamespace, name: &str, token: Option<(TokenKind, &str)>) {
        let token = token.map(|(kind, name)| {
            let token = runtime_token(kind, name);
            let key = (kind as u16, token.value);
            self.runtime.push(token);
            key
        });
        self.records.push(RecordName {
            namespace,
            name: name.to_owned(),
            value: name_value(name),
            token,
        });
    }

    // A copied or renamed permanent can emit its name both as a fact id
    // and as text in a last-known characteristics program.
    fn content_name(&mut self, name: &str) {
        if self.content_names.insert(name.to_owned()) {
            self.record(RecordNamespace::Name, name, None);
            self.runtime.push(runtime_token(TokenKind::Text, name));
        }
    }

    fn variant(&mut self, name: &str) {
        self.record(
            RecordNamespace::Token,
            name,
            Some((TokenKind::Variant, name)),
        );
    }
}

fn runtime_token(kind: TokenKind, name: &str) -> RuntimeToken {
    RuntimeToken {
        kind,
        name: name.to_owned(),
        value: name_value(name),
    }
}

/// Hashed names in fact and shared-effect rows, sorted by namespace and name.
pub fn record_names() -> Vec<RecordName> {
    VOCABULARY.records.clone()
}

/// Runtime program symbols, including record aliases, sorted by kind and name.
pub fn runtime_tokens() -> Vec<RuntimeToken> {
    VOCABULARY.runtime.clone()
}

/// Pack card and set names that also had synthetic record keys before 0.3.0.
pub(crate) fn content_names() -> &'static BTreeSet<String> {
    &VOCABULARY.content_names
}

static VOCABULARY: LazyLock<Vocabulary> = LazyLock::new(|| {
    use RecordNamespace::Token;
    let mut out = Vocabulary::default();
    for keyword in Keyword::ALL {
        // Effects name a keyword bare; card text serializes the enum variant.
        let printed = format!("Keyword::{}", keyword.name());
        out.record(Token, keyword.name(), Some((TokenKind::Variant, &printed)));
    }
    for kind in CounterKind::ALL {
        out.variant(&format!("CounterKind::{}", kind.name()));
    }
    for color in [
        Color::White,
        Color::Blue,
        Color::Black,
        Color::Red,
        Color::Green,
        Color::Colorless,
        Color::Generic,
    ] {
        out.variant(&format!("Color::{color:?}"));
    }
    for name in MODIFICATION_NAMES {
        out.variant(&format!("Modification::{name}"));
    }
    for subtype in subtypes() {
        out.record(Token, subtype, Some((TokenKind::Text, subtype)));
    }
    out.record(Token, "CopyEffect", None);
    out.record(Token, POOLED_MANA, None);
    out.variant("StaticAbility::HexproofFrom");
    out.variant("StaticAbility::Protection");
    out.variant("ChosenOpponent::Viewer");
    out.variant("ChosenOpponent::OtherPlayer");
    for quality in SourceQuality::ALL {
        let leaf = quality.token_leaf();
        let (kind, name) = quality_token(&leaf);
        out.record(Token, name, Some((kind, name)));
    }
    out.record(Token, WARD, None);
    out.record(Token, PLAY_GRANT, None);
    out.record(Token, PLAY_GRANT_SOURCE, None);
    out.record(Token, SPENT_TYPE, None);
    let pack = default_content_pack();
    for candidate in pack.name_candidates().iter() {
        out.content_name(&candidate.name);
    }
    for (_, definition) in pack.definition_entries() {
        out.content_name(&definition.name);
        let json = serde_json::to_value(definition).expect("serializable definition");
        register_definition_rules(&json, &mut out);
    }
    register_runtime_tokens(&mut out.runtime);
    out.records
        .sort_by(|a, b| (a.namespace, &a.name).cmp(&(b.namespace, &b.name)));
    out.records.dedup();
    out.runtime
        .sort_by(|a, b| (a.kind as u16, &a.name).cmp(&(b.kind as u16, &b.name)));
    out.runtime.dedup();
    out
});

/// Printed and runtime program pairs admitted by a catalog policy.
pub(crate) static PROGRAM_VOCABULARY: LazyLock<HashSet<(u16, i32)>> = LazyLock::new(|| {
    let catalog = catalog_tokens(default_content_pack()).expect("default token catalog");
    catalog
        .token_kind
        .into_iter()
        .zip(catalog.token_value)
        .chain(
            VOCABULARY
                .runtime
                .iter()
                .map(|token| (token.kind as u16, token.value)),
        )
        .collect()
});

/// Distinct missing pairs in diagnostic order. Numeric literals carry their own value.
#[doc(hidden)]
pub fn missing_program_tokens(tokens: &[(u16, i32)]) -> BTreeSet<(u16, i32)> {
    let vocabulary = &*PROGRAM_VOCABULARY;
    tokens
        .iter()
        .copied()
        .filter(|token| !TokenKind::of(token.0).is_numeric() && !vocabulary.contains(token))
        .collect()
}

// Listed witnesses both document the reachable payloads and feed the serializer.
// The two matches check coverage of the type and fidelity of each example.
macro_rules! witnesses {
    ($out:ident, $ty:ident {
        $($pattern:pat => $value:expr,)*
        $(; omit $($omitted:pat),+ $(,)?)?
    }) => {{
        use $ty::*;
        let _exhaustive = |value: &$ty| match value {
            $($pattern => (),)*
            $($($omitted => (),)+)?
        };
        $(
            let value: $ty = $value;
            assert!(matches!(&value, $pattern), "invalid {} witness for {}",
                stringify!($ty), stringify!($pattern));
            register_rules($out, &value);
        )*
    }};
}

macro_rules! unit_witnesses {
    ($out:ident, $ty:ident { $($variant:ident),+ $(,)? }) => {
        witnesses!($out, $ty { $($variant => $variant,)+ })
    };
}

fn register_runtime_tokens(out: &mut Vec<RuntimeToken>) {
    use crate::{
        agent::{effect_execution::ManaSpent, play_grant::PlayGrantExtension},
        flow::{
            cast_permission::PlayRoute,
            event::GameEvent,
            game::{CastChoices, HybridAnnouncement},
            payment::{CostComponent, Help},
            proposed_event::{CounterProvenance, EventBinding, EventCause},
            turn::Bending,
        },
        state::{
            ability::{
                Ability, AbilityOrigin, Actor, Condition, DamageKind, DamageRecipientFilter,
                DayNight, EffectValue, EffectiveTrigger, KeywordAction, LibraryEnd, LinkedGrant,
                ObjectSelector, PaymentCost, Scope, TriggerCondition, TriggerSubject,
            },
            binding::ZoneSelection,
            card::{
                ActivatedAbilityDefinition, CardDefId, CardType, DamageRecipient, DamageSource,
                DamageTransform, EntryChoiceKind, EntryCopyScope, EntryScope, EntryUnless,
                GraveyardMover, Keywords, LoyaltyCost, Redirect, ReplacementEffect, Restriction,
                SacrificeCost, SpellProfile, StateBasedAction, StaticAbility, TapCost,
            },
            effect::{CopyEffect, CopyException, Modification},
            game_object::PlayerId,
            mana::{
                Mana, ManaClass, ManaCost, ManaExpiry, ManaRestriction, SpendEffect, SpendPredicate,
            },
            payment::{How, Toward},
            permanent::EntryChoice,
            predicate::CardPredicate,
            subtype::CreatureTypes,
            zone::ZoneType,
        },
    };

    out.extend(
        EXECUTION_TEXT
            .iter()
            .map(|name| runtime_token(TokenKind::Text, name)),
    );

    let player = PlayerId(0);
    let creature = CardPredicate::creature;
    let predicate = || Box::new(creature());
    let this = ObjectSelector::This;
    let counter = CounterKind::PlusOnePlusOne;
    let toward = Toward::Printed;
    let tap = || TapCost {
        predicate: creature(),
        count: 1,
    };
    let sacrifice = || SacrificeCost {
        count: 2,
        predicate: creature(),
        another: true,
    };
    let activated = || Box::new(ActivatedAbilityDefinition::default());
    let triggered = || Box::new(Ability::enters(Vec::new()));
    let static_ability = || Box::new(StaticAbility::PlayersCantGainLife);
    let help = Help {
        waterbend: 1,
        convoke: true,
        improvise: true,
        delve: None,
    };
    let hybrid = HybridAnnouncement {
        count: 1,
        mana: [1, 0, 0, 0, 0, 0, 0],
    };
    let mana_class = ManaClass {
        expiry: ManaExpiry::EndOfTurn,
        restriction: Some(ManaRestriction::ExceptNonartifactSpells),
        effect: Some(SpendEffect::CopySpell {
            spell: creature().into(),
        }),
    };

    witnesses!(out, EntryChoice {
        Color(_) => Color(crate::state::mana::Color::Blue),
        CreatureType(_) => CreatureType("Wizard".into()),
        CardName(_) => CardName("Mountain".into()),
        Opponent(_) => Opponent(player),
        Number(_) => Number(1),
    });
    witnesses!(out, EntryChoiceKind {
        Color => Color,
        CreatureType => CreatureType,
        CardName => CardName,
        Opponent => Opponent,
        Number { .. } => Number { min: 0, max: 13 },
        LifeToPay => LifeToPay,
    });
    unit_witnesses!(
        out,
        CardType {
            Creature,
            Instant,
            Sorcery,
            Planeswalker,
            Land,
            Enchantment,
            Artifact,
            Kindred,
            Battle,
        }
    );
    unit_witnesses!(
        out,
        StateBasedAction {
            ZeroLoyalty,
            LegendRule
        }
    );
    unit_witnesses!(
        out,
        SpellProfile {
            Front,
            Adventure,
            Omen,
            BackFace,
            Cleaved
        }
    );
    unit_witnesses!(
        out,
        ZoneType {
            Library,
            Hand,
            Battlefield,
            Graveyard,
            Stack,
            Exile,
            Command
        }
    );
    unit_witnesses!(
        out,
        How {
            Tapped,
            Sacrificed,
            Exiled,
            Discarded,
            Returned,
            Beheld
        }
    );
    unit_witnesses!(
        out,
        Toward {
            Printed,
            Waterbend,
            Crew,
            Alternative,
            Convoke,
            Improvise,
            Delve,
            Bargain,
            Forage,
            Saddle,
            Station,
            GraveyardExile,
        }
    );
    unit_witnesses!(
        out,
        Bending {
            Water,
            Earth,
            Fire,
            Air
        }
    );
    unit_witnesses!(
        out,
        EventCause {
            Effect,
            Cost,
            TurnAction
        }
    );
    unit_witnesses!(
        out,
        ManaExpiry {
            Step,
            EndOfCombat,
            EndOfTurn
        }
    );
    unit_witnesses!(out, DayNight { Day, Night });
    unit_witnesses!(
        out,
        DamageKind {
            Any,
            Combat,
            Noncombat
        }
    );
    unit_witnesses!(
        out,
        KeywordAction {
            Search,
            Scry,
            Surveil,
            Waterbend,
            Earthbend,
            Firebend,
            Airbend,
            Discard,
            Proliferate,
        }
    );
    unit_witnesses!(
        out,
        Restriction {
            CantActivateNonmanaAbilities,
            CantAttackOrBlock,
            DoesntUntap,
            CantBeBlocked,
            CantBeBlockedByMoreThanOne,
            CantBeAttackedByMoreThanOne,
            AttacksEachCombat,
            CantBlock,
            BlocksEachCombat,
            CantAttackAlone,
        }
    );

    witnesses!(out, LibraryEnd {
        Top => Top,
        Bottom => Bottom,
        FromTop(_) => FromTop(2),
        BottomRandom => BottomRandom,
    });
    witnesses!(out, SpendPredicate {
        CastSubtype(_) => CastSubtype("Lesson".into()),
        ActivateSubtype(_) => ActivateSubtype("Wizard".into()),
        CastCreatureSubtype(_) => CastCreatureSubtype("Wizard".into()),
        CastSpell(_) => CastSpell(creature()),
        ActivateCreatureSubtype(_) => ActivateCreatureSubtype("Wizard".into()),
    });
    witnesses!(out, ManaRestriction {
        Only(_) => ManaRestriction::only(["Lesson"], []),
        ExceptNonartifactSpells => ExceptNonartifactSpells,
        ExceptSpellsFromHand => ExceptSpellsFromHand,
    });
    witnesses!(out, SpendEffect {
        CreatureEntersWithPlusOneCounter { .. } => CreatureEntersWithPlusOneCounter {
            without_subtype: "Human".into(),
        },
        SpellGainsKeyword { .. } => SpellGainsKeyword {
            spell: creature().into(), keyword: Keyword::Haste,
        },
        CopySpell { .. } => CopySpell { spell: creature().into() },
    });
    witnesses!(out, DamageRecipientFilter {
        Player(_) => Player(Actor::You),
        This => This,
        Any => Any,
        Permanent(_) => Permanent(Box::new(TriggerSubject::This)),
        EnchantedPlayer => EnchantedPlayer,
    });
    witnesses!(out, DamageTransform {
        Double => Double,
        Add(_) => Add(Box::new(EffectValue::Fixed(1))),
        Prevent(_) => Prevent(1),
        PreventAll => PreventAll,
        PreventAndRemoveCounters { .. } => PreventAndRemoveCounters { kind: counter, then: vec![] },
    });
    witnesses!(out, LinkedGrant {
        WaterbendManaValue => WaterbendManaValue,
        FlashAnyMana => FlashAnyMana,
        AnyMana { .. } => AnyMana { condition: Box::new(Condition::YourTurn) },
    });
    witnesses!(out, CreatureTypes {
        Listed(_) => Listed(vec!["Wizard".into()]),
        All => All,
    });
    witnesses!(out, LoyaltyCost {
        Fixed(_) => Fixed(1),
        MinusX => MinusX,
    });

    witnesses!(out, GameEvent {
        Scried { .. } => Scried { player },
        Proliferated { .. } => Proliferated { player },
        Surveilled { .. } => Surveilled { player },
        LibrarySearched { .. } => LibrarySearched { player },
        // The serialized frame completion only carries these four operations.
        ; omit PermanentSacrificed { .. }, CardRevealed { .. }, CardMoved { .. }, DamageDealt { .. },
            LifeChanged { .. }, SpellCast { .. }, SpellResolved { .. }, SpellCountered { .. },
            AbilityCountered { .. }, AbilityTriggered { .. }, LoyaltyAbilityActivated { .. },
            CardDrawn { .. }, PermanentTapped { .. }, PermanentUntapped { .. }, DayNightChanged { .. },
            PermanentTargeted { .. }, AttackersDeclared { .. }, CombatAttackersDeclared { .. },
            BlocksAssigned { .. }, BlockersDeclared { .. }, CombatDamageDealt { .. },
            CountersPut { .. }, LastCounterRemoved { .. }, Bent { .. }, CombatDamageToPlayers { .. },
            CardsLeftGraveyard { .. }, SourceDealtDamage { .. }, PermanentDealtDamage { .. },
            ExiledCardPlayed { .. }, LandPlayed { .. }, CombatDamageTotals { .. },
            PermanentsDied { .. }, Crews { .. }, PermanentTransformed { .. }, TurnStarted { .. },
            StepStarted { .. }, CardsDiscarded { .. }, CardCycled { .. },
    });
    witnesses!(out, EventBinding {
        None => None,
        ThisWay => ThisWay,
        Surveil => Surveil,
        Countered { .. } => Countered { by: Option::None },
        Destroyed => Destroyed,
        OwnSacrifices => OwnSacrifices,
        LifeLost => LifeLost,
        Damage { .. } => Damage { result: Some(1) },
        Deaths => Deaths,
        Combat => Combat,
        Shuffle { .. } => Shuffle { player },
        Bending { .. } => Bending { player, kind: crate::flow::turn::Bending::Earth },
        Created { .. } => Created { attacking: true },
        ExileLinked { .. } => ExileLinked {
            actor: player,
            grantee: PlayerId(1),
            source: Option::None,
            grant: LinkedGrant::FlashAnyMana,
        },
        Milled => Milled,
        // Projection writes these bindings as labels and visible joins.
        ; omit Moved { .. }, Exploit { .. },
    });
    witnesses!(out, CostComponent {
        TapPower { .. } => TapPower { power: 4, toward, selected: vec![] },
        Tap(..) => Tap(tap(), toward),
        Discard => Discard,
        AnyOf(_) => AnyOf(vec![vec![Life(1)]]),
        Exile { .. } => Exile { what: this.clone() },
        Behold(_) => Behold(creature()),
        Reveal(_) => Reveal(predicate()),
        DiscardMatching(_) => DiscardMatching(predicate()),
        Sacrifice(..) => Sacrifice(sacrifice(), toward),
        Forage { .. } => Forage { exiled: 1 },
        ExileFromGraveyard { .. } => ExileFromGraveyard { predicate: creature(), remaining: 1 },
        Mana { .. } => Mana { cost: ManaCost::parse("{1}"), help },
        RemoveCounters { .. } => RemoveCounters {
            from: this.clone(),
            kind: Some(counter),
            remaining: 1,
            choosing_from: None,
        },
        Life(_) => Life(1),
        AddCounters(..) => AddCounters(counter, 1),
        Source(_) => Source(How::Tapped),
        // Announced payment renders its own projection and joins.
        ; omit ExileFromHand, TapPays { .. }, RemoveSourceCounters(..), Loyalty(_),
            ExileGrantor(_), TapGrantor(_),
    });
    witnesses!(out, PaymentCost {
        Mana(_) => Mana(ManaCost::parse("{1}")),
        Waterbend { .. } => Waterbend { generic: 1, x: 1 },
        Life(_) => Life(1),
        Discard => Discard,
        DiscardMatching(_) => DiscardMatching(predicate()),
        Reveal(_) => Reveal(creature()),
        Forage => Forage,
        All(_) => All(vec![Life(1)]),
        AnyOf(_) => AnyOf(vec![Life(1)]),
        Sacrifice(_) => Sacrifice(sacrifice()),
        RemoveCounters { .. } => RemoveCounters { from: this.clone(), kind: counter, count: 1 },
        Exile { .. } => Exile { what: this.clone() },
        Behold(_) => Behold(creature()),
        Object { .. } => Object { what: this, how: How::Tapped },
        Tap(..) => Tap(tap(), toward),
        TapPower { .. } => TapPower { power: 4, toward },
        AddCounters { .. } => AddCounters { kind: counter, count: 1 },
        Loyalty(_) => Loyalty(LoyaltyCost::MinusX),
        ExileFromGraveyard { .. } => ExileFromGraveyard { predicate: creature(), count: 1 },
    });
    witnesses!(out, CopyException {
        AddSubtypes(_) => AddSubtypes(vec!["Wizard".into()]),
        SetCreatureTypes(_) => SetCreatureTypes(vec!["Wizard".into()]),
        AddTypes(_) => AddTypes(vec![CardType::Creature]),
        SetColors(_) => SetColors(Default::default()),
        BecomeCreature => BecomeCreature,
        GrantActivated(_) => GrantActivated(activated()),
        GrantTriggered(_) => GrantTriggered(triggered()),
        GrantStatic(_) => GrantStatic(static_ability()),
        GrantStaticIfAbsent(_) => GrantStaticIfAbsent(static_ability()),
        Nonlegendary => Nonlegendary,
        AddKeywords(_) => AddKeywords(Keywords::of(&[Keyword::Haste])),
        SetBasePt { .. } => SetBasePt { power: Some(1), toughness: Some(1) },
    });
    witnesses!(out, Modification {
        SetName(_) => SetName("Mountain".into()),
        AddTypes(_) => AddTypes(vec![CardType::Creature]),
        SetTypes { .. } => SetTypes { types: vec![CardType::Creature], subtypes: vec!["Wizard".into()] },
        SetColors(_) => SetColors(Default::default()),
        AddColors(_) => AddColors(Default::default()),
        GrantActivated(_) => GrantActivated(activated()),
        GrantTriggered(_) => GrantTriggered(triggered()),
        GrantStatic(_) => GrantStatic(static_ability()),
        LoyaltyAtInstantSpeed(_) => LoyaltyAtInstantSpeed(predicate()),
        // Other modifications are projected as fact rows or their own fields.
        ; omit Copy(_), StateBasedActionDoesntApply(_), SetCreatureTypes(_), SwitchPt, AddSubtypes(_),
            BecomeCreature, Nonlegendary, AddKeywords(_), LoseAllAbilities, LoseNonManaAbilities,
            Firebending(_), SetBasePt { .. }, ModifyPt { .. }, CantBeBlocked, CantBlock, DoesntUntap,
            Saddled, CantActivateAbilities, MustBeBlockedByAllAble, MustBeBlocked, LoseKeywords(_),
            ExileIfWouldDie, PreventCombatDamage, ExileIfWouldLeave, KeepUnspentMana(_),
            NoMaximumHandSize, ModifyMaxHandSize(_), DamageCantBePrevented, AdditionalLandPlay,
            NextCreatureCastFlash, CantBeCountered, SkipsCombatPhasesNextTurn, LifeTotalCantChange,
            ProtectionFromEverything, Hexproof, PhasedOut, Control, ModeChosen { .. },
            HasAbilitiesOfSource, AllCreatureTypes, MultiplyTokens(_),
    });
    witnesses!(out, ReplacementEffect {
        AsEntersChoose { .. } => AsEntersChoose {
            kind: EntryChoiceKind::Color, look_at_opponent_hand: true,
        },
        AdventureExile => AdventureExile,
        ExileIfWouldDie { .. } => ExileIfWouldDie { controlled_by: Actor::You, predicate: creature() },
        GraveyardInstead { .. } => GraveyardInstead { what: GraveyardMover::This, to: Redirect::Exile },
        DiscardedInstead { .. } => DiscardedInstead { by: Actor::You, to: ZoneType::Exile },
        EntersPrepared => EntersPrepared,
        DrawInstead { .. } => DrawInstead { who: Actor::You, effects: vec![] },
        PreventCombatDamage => PreventCombatDamage,
        ModifyLifeGain { .. } => ModifyLifeGain { who: Actor::You, additional: 1 },
        ModifyDamage { .. } => ModifyDamage {
            source: DamageSource::any(Actor::You),
            recipient: DamageRecipient::any(Actor::You),
            combat: Some(true),
            transform: DamageTransform::Prevent(1),
        },
        EntersTapped => EntersTapped,
        EntersTappedUnless(_) => EntersTappedUnless(EntryUnless::Condition(Condition::YourTurn)),
        EntersWithCounters { .. } => EntersWithCounters {
            on: EntryScope::This, kind: counter, count: EffectValue::Fixed(1), condition: Some(Condition::YourTurn),
        },
        UnspentManaBecomesRed => UnspentManaBecomesRed,
        ModifyCounters { .. } => ModifyCounters {
            effects_only: true, kind: Some(counter), predicate: creature(), multiplier: 2, additional: 1,
        },
        MultiplyTokens { .. } => MultiplyTokens { multiplier: 2 },
        ReplaceTokenCreation { .. } => ReplaceTokenCreation { predicate: creature(), token: "token.spirit".into() },
        EntersAsCopy { .. } => EntersAsCopy {
            on: EntryCopyScope::This { scope: Scope::TargetPlayerControls, predicate: creature() },
            exceptions: vec![CopyException::Nonlegendary],
            additional_counters: Some((counter, EffectValue::Fixed(1))),
        },
    });

    register_rules(
        out,
        &CastChoices {
            exile_instead_of_graveyard: true,
            profile: SpellProfile::Omen,
            // Projection clears the route; this retains the original route keys.
            route: Some(PlayRoute::Hand),
            flashback: true,
            from_prepared: true,
            flash_surcharge: true,
            kicked: true,
            x: 1,
            additional_cost: Some(0),
            hybrid: Some(hybrid),
            free: true,
            resolving: true,
        },
    );
    register_rules(
        out,
        &CounterProvenance {
            cause: EventCause::Effect,
            replaced: true,
            training: true,
        },
    );
    register_rules(
        out,
        &ZoneSelection {
            owner: player,
            zone: ZoneType::Library,
            predicate: creature(),
        },
    );
    register_rules(
        out,
        &ManaSpent {
            amounts: [1, 0, 0, 0, 0, 0],
            entry_counters: 1,
            gains: vec![Keyword::Haste],
            copies: 1,
        },
    );
    register_rules(
        out,
        &PlayGrantExtension {
            prepared: true,
            face_down: true,
            condition: Some(&condition_text("permanent", &Condition::YourTurn)),
            play_lands: true,
        },
    );
    register_rules(
        out,
        &EffectiveTrigger {
            origin: AbilityOrigin::Own,
            acquired: None,
            ability_index: 0,
            ability: *triggered(),
            program: true,
        },
    );
    register_rules(
        out,
        &Mana {
            mana: [0, 1, 0, 0, 0, 0],
            classes: Some(Box::new(vec![(mana_class, [1, 0, 0, 0, 0, 0])])),
        },
    );
    register_rules(
        out,
        &CopyEffect {
            of: CardDefId::ANONYMOUS,
            exceptions: vec![CopyException::Nonlegendary],
        },
    );
    register_rules(out, &ObjectSelector::NextSpellYouCast);
    register_rules(out, &TriggerCondition::YouCycleThis);
    register_rules(
        out,
        &TriggerCondition::TappedForMana {
            subject: TriggerSubject::This,
        },
    );
    register_rules(
        out,
        &TriggerCondition::BecomesBlocked {
            subject: TriggerSubject::This,
            by: Some(creature()),
        },
    );
    register_rules(
        out,
        &TriggerCondition::LastCounterRemoved {
            subject: TriggerSubject::This,
            kind: counter,
        },
    );
    register_retained_tokens(out);
}

/// Preserve published keys that no longer follow from the live serializer.
fn register_retained_tokens(out: &mut Vec<RuntimeToken>) {
    let mut add = |kind, name: &str| out.push(runtime_token(kind, name));
    add(TokenKind::Variant, "EventBinding::SacrificedBy");
    for name in ["index", "mode"] {
        add(TokenKind::Field, name);
    }
    add(TokenKind::Structure, "/Modification::ModeChosen");
    // Older catalogs included closing keys even for unit variants.
    for (owner, variants) in [
        ("SpellProfile", &["Omen", "BackFace", "Cleaved"][..]),
        ("LibraryEnd", &["Top", "Bottom", "BottomRandom"][..]),
        ("ZoneType", &["Stack", "Command"][..]),
        ("DamageTransform", &["PreventAll"][..]),
        (
            "ReplacementEffect",
            &["PreventCombatDamage", "AdventureExile"][..],
        ),
        ("EventCause", &["Effect", "Cost", "TurnAction"][..]),
        (
            "EventBinding",
            &[
                "None",
                "ThisWay",
                "Surveil",
                "Destroyed",
                "OwnSacrifices",
                "LifeLost",
                "Deaths",
                "Combat",
                "SacrificedBy",
                "Milled",
            ][..],
        ),
        ("Bending", &["Water", "Earth", "Fire", "Air"][..]),
        (
            "How",
            &[
                "Tapped",
                "Sacrificed",
                "Exiled",
                "Discarded",
                "Returned",
                "Beheld",
            ][..],
        ),
        (
            "Toward",
            &[
                "Printed",
                "Waterbend",
                "Crew",
                "Alternative",
                "Convoke",
                "Improvise",
                "Delve",
                "Bargain",
                "Forage",
                "Saddle",
                "Station",
                "GraveyardExile",
            ][..],
        ),
        ("ManaExpiry", &["Step", "EndOfCombat", "EndOfTurn"][..]),
    ] {
        for variant in variants {
            add(TokenKind::Structure, &format!("/{owner}::{variant}"));
        }
    }

    // The cards crate covers Effect with its exhaustive observability witnesses.
    for field in ["definition", "name"] {
        add(TokenKind::Field, field);
    }
    for variant in [
        "RestoreController",
        "SelectTargetRequirement",
        "HaveAbilitiesOf",
        "ExileNamed",
        "GrantPlay",
    ] {
        add(TokenKind::Variant, &format!("Effect::{variant}"));
        add(TokenKind::Structure, &format!("/Effect::{variant}"));
    }
}

fn register_rules<T: serde::Serialize>(out: &mut Vec<RuntimeToken>, value: &T) {
    out.extend(
        crate::cards::tokens::rules_token_names(value, default_content_pack())
            .unwrap_or_else(|error| panic!("{}: {error}", std::any::type_name::<T>()))
            .into_iter()
            .map(|(kind, name)| runtime_token(kind, &name)),
    );
}

/// Rules at any depth can set a name, condition a play grant or restrict
/// attackers in an additional combat phase.
fn register_definition_rules(definition: &serde_json::Value, out: &mut Vocabulary) {
    use serde_json::Value;

    let mut stack = vec![definition];
    while let Some(value) = stack.pop() {
        match value {
            Value::Object(map) => {
                if let Some(name) = map
                    .get("named")
                    .or_else(|| map.get("SetName"))
                    .and_then(Value::as_str)
                {
                    out.content_name(name);
                }
                if let Some(condition) = map
                    .get("GrantPlay")
                    .and_then(|grant| grant.get("condition"))
                    .or_else(|| {
                        map.get("ExileLinked")?
                            .get("grant")?
                            .get("AnyMana")?
                            .get("condition")
                    })
                {
                    let condition =
                        serde_json::from_value(condition.clone()).expect("serialized condition");
                    out.runtime.push(runtime_token(
                        TokenKind::Text,
                        &condition_text("permanent", &condition),
                    ));
                }
                if let Some(attackers) = map
                    .get("AdditionalCombatPhase")
                    .and_then(|phase| phase.get("attackers"))
                {
                    let predicate = serde_json::from_value(attackers.clone())
                        .expect("serialized attacker predicate");
                    out.record(
                        RecordNamespace::Restriction,
                        &predicate_description(&predicate, "creatures"),
                        None,
                    );
                }
                stack.extend(map.values());
            }
            Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn play_grant_conditions_are_found_at_any_depth() {
        use crate::state::{
            ability::{Condition, Effect, ObjectSelector, PlayWindow},
            predicate::CardPredicate,
        };
        let wizard = Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate::default()).count(),
            1,
        );
        let nested = Effect::If {
            condition: Condition::YourTurn,
            then: vec![Effect::GrantPlay {
                what: crate::state::ability::ObjectSelector::Moved,
                until: PlayWindow::WhileExiled,
                play_lands: true,
                flashback: false,
                spending: None,
                condition: Some(wizard.clone()),
                spells: None,
            }],
            otherwise: Effect::exile_top_to_play(1, PlayWindow::ThisTurn),
        };
        let json = serde_json::json!({ "abilities": [{ "effects": [nested] }] });
        let mut out = Vocabulary::default();
        register_definition_rules(&json, &mut out);
        assert_eq!(
            out.runtime,
            [runtime_token(
                TokenKind::Text,
                &condition_text("permanent", &wizard)
            )]
        );
    }

    #[test]
    fn seeded_tla_game_encodes_hybrid_payments() {
        use crate::{
            agent::{
                action::Action, observation::Observation,
                observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
            },
            state::player::{GameSetup, ManaFloats, PlayerConfig},
            Game,
        };

        let deck = [
            ("Island".to_owned(), 12),
            ("Mountain".to_owned(), 12),
            ("Abandon Attachments".to_owned(), 8),
        ]
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
        let mut setup = GameSetup::from(vec![
            PlayerConfig::new("first", deck.clone()),
            PlayerConfig::new("second", deck),
        ]);
        setup.mana_floats = [ManaFloats::All; 2];
        let mut game = Game::new(setup, 609, true);
        let hybrid = (
            TokenKind::Structure as u16,
            name_value("HybridAnnouncement"),
        );
        let mut saw_hybrid_payment = false;
        for _ in 0..2_000 {
            if game.is_game_over() {
                break;
            }
            let obs = Observation::new(&game, []);
            InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            saw_hybrid_payment |= obs
                .continuation
                .iter()
                .any(|frame| frame.effect_execution.contains(&hybrid));
            let actions = &game.action_space().unwrap().actions;
            let slot = if let Some(land) = actions
                .iter()
                .position(|action| matches!(action, Action::PlayLand { .. }))
            {
                land
            } else if let Some(cast) = actions
                .iter()
                .position(|action| matches!(action, Action::CastSpell { .. }))
            {
                // Float extra mana while the spell is legal so generic mana
                // can be spent from either color after the hybrid choice.
                if game.pooled_mana(game.agent_player()).total() < 6 {
                    actions
                        .iter()
                        .position(|action| matches!(action, Action::TapForMana { .. }))
                        .unwrap_or(cast)
                } else {
                    cast
                }
            } else {
                actions
                    .iter()
                    .position(|action| matches!(action, Action::PayCost { .. }))
                    .unwrap_or(0)
            };
            game.step(slot).unwrap();
        }
        assert!(game.is_game_over(), "the seeded game must finish");
        assert!(
            saw_hybrid_payment,
            "v11 must encode a paid hybrid announcement"
        );
    }

    #[test]
    fn record_names_are_unambiguous_within_a_namespace() {
        let names = record_names();
        let memory_names = crate::agent::decision_memory::decision_memory_names();
        let mut values = std::collections::BTreeMap::new();
        for name in &names {
            if let Some(previous) = values.insert((name.namespace, name.value), &name.name) {
                panic!("{previous:?} and {:?} share a hash", name.name);
            }
        }
        for (name, value) in &memory_names {
            if let Some(previous) = values.insert((RecordNamespace::Token, *value), name) {
                panic!("{previous:?} and {name:?} share a hash");
            }
        }
        assert!(names
            .iter()
            .any(|name| name.namespace == RecordNamespace::Restriction));
        assert!(names
            .iter()
            .any(|name| name.namespace == RecordNamespace::Name && name.name == "Humble Merchant"));
    }
}
