//! A static ability (CR 604) as card text, for abilities an effect grants.
//! Every match is exhaustive and every struct destructured in full, so a new
//! variant or field fails to compile until it is described.
use super::*;
use crate::state::card::{
    AdditionalTriggerEvent, AdditionalTriggers, AlternativeCost, InheritedAbilitySource,
    ManaPaymentAssist, SetCharacteristics, StaticContinuous, StaticKeywordGrant, StaticLandType,
    StaticTriggeredGrant, StaticTypeGrant,
};
use crate::state::cost_modification::ActivatedKind;
use crate::state::permission::{PlayFace, PlayLimit, PlayScope, PlayTerms, StaticPlay};

/// "Islandwalk" for a bare land subtype, else "<predicate> landwalk" (CR 702.14a).
pub(crate) fn landwalk_description(predicate: &CardPredicate) -> String {
    if let Some(subtype) = &predicate.subtype {
        if *predicate == CardPredicate::subtype(subtype) {
            return format!("{subtype}walk");
        }
    }
    format!("{}walk", predicate_description(predicate, "land"))
}

pub(crate) fn static_ability_description(ability: &StaticAbility) -> String {
    match ability {
        StaticAbility::ActivateAbilitiesAsThoughHaste(predicate) => format!(
            "You may activate {{T}} abilities of {} you control as though they had haste",
            predicate_description(predicate, "permanents")
        ),
        StaticAbility::HasChosenCreatureType => {
            "This is the chosen creature type in addition to its other types".into()
        }
        StaticAbility::HasChosenBasicLandType => "This is the chosen basic land type".into(),
        StaticAbility::BeginOnBattlefield => {
            "If this card is in your opening hand, you may begin the game with it on the battlefield"
                .into()
        }
        StaticAbility::BeginOnBattlefieldWith {
            not_starting_player,
            counter,
            exile_from_hand,
        } => {
            let mut text = String::from("If this card is in your opening hand");
            if *not_starting_player {
                text.push_str(" and you're not the starting player");
            }
            text.push_str(", you may begin the game with it on the battlefield");
            if let Some(kind) = counter {
                text.push_str(&format!(
                    " with a {} counter on it",
                    counter_description(*kind)
                ));
            }
            if *exile_from_hand {
                text.push_str(". If you do, exile a card from your hand");
            }
            text
        }
        StaticAbility::AnyNumberInDeck => {
            "A deck can have any number of cards with this card's name".into()
        }
        StaticAbility::HexproofFrom(quality) => {
            format!("Hexproof from {}", quality.wire_name())
        }
        StaticAbility::AbilitiesCantTarget(quality) => {
            format!(
                "Can't be the target of abilities from {} sources your opponents control",
                quality.wire_name()
            )
        }
        StaticAbility::Protection(quality) => {
            format!("Protection from {}", protection_quality(*quality))
        }
        StaticAbility::Landwalk(predicate) => landwalk_description(predicate),
        StaticAbility::PlayerHas {
            who,
            modification,
            condition,
        } => {
            let player = match who {
                Actor::You => PlayerSelector::You,
                Actor::Opponent => PlayerSelector::EachOpponent,
                Actor::AnyPlayer => PlayerSelector::EachPlayer,
            };
            let sentence = continuous_description(
                &ObjectSelector::Players(player),
                &modification.map_amount(|n| (*n).into()),
                EffectDuration::Indefinite,
            );
            while_condition(condition.as_ref(), sentence)
        }
        StaticAbility::SpellsCantBeCountered(predicate) => format!(
            "{} you control can't be countered",
            capitalized(predicate_description(predicate, "spells"))
        ),
        StaticAbility::Continuous(StaticContinuous {
            scope,
            condition,
            // Only orders the layers (CR 604.3); it has no words of its own.
            characteristic_defining: _,
            modifications,
        }) => {
            let (subject, affected) = scope_subject(scope);
            let subject = capitalized(subject);
            let sentences = modifications
                .iter()
                .map(|modification| {
                    modification_sentence(
                        TriggerText::symbolic("permanent"),
                        &subject,
                        &affected,
                        modification,
                        EffectDuration::Indefinite,
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            while_condition(condition.as_ref(), sentences)
        }
        StaticAbility::PlayPermission(play) => play_permission_description(play),
        StaticAbility::CastSpellsAsThoughFlash {
            predicate,
            owned,
            condition,
        } => while_condition(
            condition.as_ref(),
            format!(
                "You may cast {}{} as though they had flash",
                if *owned { "cards you own: " } else { "" },
                predicate_description(predicate, "spells")
            ),
        ),
        StaticAbility::GrantsAnyColorManaAbility(predicate) => format!(
            "Each {} you control has ‘{{T}}: Add one mana of any color’",
            predicate_description(predicate, "permanent")
        ),
        StaticAbility::HasActivatedAbilitiesOf { source, predicate } => {
            let cards = predicate_description(predicate, "cards");
            let source = match source {
                InheritedAbilitySource::ExiledWithSource => "exiled with it",
                InheritedAbilitySource::Graveyard(Actor::You) => "in your graveyard",
                InheritedAbilitySource::Graveyard(Actor::Opponent) => {
                    "in your opponents' graveyards"
                }
                InheritedAbilitySource::Graveyard(Actor::AnyPlayer) => "in all graveyards",
            };
            format!("This has all activated abilities of all {cards} {source}")
        }
        StaticAbility::BlockRestriction(restriction) => modification_sentence(
            TriggerText::symbolic("permanent"),
            "This",
            &ObjectSelector::This,
            &Modification::BlockRestriction(Box::new(restriction.clone())),
            EffectDuration::Indefinite,
        ),
        StaticAbility::CostModification(modifier) => static_cost_description(modifier),
        StaticAbility::CantBeCountered => "This spell can't be countered".into(),
        StaticAbility::CantBeCopied => "This spell can't be copied".into(),
        StaticAbility::FlashIf(condition) => format!(
            "If {}, you may cast this spell as though it had flash",
            condition_text("spell", condition)
        ),
        StaticAbility::CastOnlyIf(condition) => format!(
            "You can't cast this spell unless {}",
            condition_text("spell", condition)
        ),
        StaticAbility::Foretell(cost) => format!("Foretell {}", cost_description(cost)),
        StaticAbility::Morph(cost) => format!("Morph {}", cost_description(cost)),
        StaticAbility::Suspend { time, cost } => {
            format!("Suspend {time}—{}", cost_description(cost))
        }
        StaticAbility::Ward(cost) => ward_description(cost),
        StaticAbility::Vanishing(0) => "Vanishing".into(),
        StaticAbility::Vanishing(counters) => format!("Vanishing {counters}"),
        StaticAbility::LookAtLibraryTop => {
            "You may look at the top card of your library any time".into()
        }
        StaticAbility::RevealLibraryTop => "Play with the top card of your library revealed".into(),
        StaticAbility::AttachedHas(ability) => format!(
            "The permanent this is attached to has ‘{}’",
            activated_ability_description(ability)
        ),
        StaticAbility::AttachedSetsCharacteristics(SetCharacteristics {
            named,
            creature_types,
            power,
            toughness,
        }) => {
            let types = creature_types.join(" ");
            let named = if named.is_empty() {
                String::new()
            } else {
                format!(" named {named}")
            };
            format!(
                "The permanent this is attached to is a {power}/{toughness} {types} creature{named}"
            )
        }
        StaticAbility::KeywordGrant(StaticKeywordGrant {
            scope,
            condition,
            keywords,
        }) => while_condition(
            condition.as_ref(),
            format!(
                "{} has {}",
                capitalized(scope_subject(scope).0),
                keywords_description(keywords)
            ),
        ),
        StaticAbility::Restriction(StaticRestriction {
            scope,
            kind,
            unless,
        }) => {
            let (subject, affected) = scope_subject(scope);
            let sentence = modification_sentence(
                TriggerText::symbolic("permanent"),
                &capitalized(subject),
                &affected,
                &Modification::Restriction(*kind),
                EffectDuration::Indefinite,
            );
            match unless {
                // "unless not" is the card's "as long as".
                Some(Condition::Not(condition)) => format!(
                    "{sentence} as long as {}",
                    condition_text("permanent", condition)
                ),
                Some(condition) => format!(
                    "{sentence} unless {}",
                    condition_text("permanent", condition)
                ),
                None => sentence,
            }
        }
        StaticAbility::TypeGrant(StaticTypeGrant {
            scope,
            types,
            subtypes,
            condition,
        }) => {
            let added = types
                .iter()
                .map(|t| card_type(*t))
                .chain(subtypes.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(" ");
            while_condition(
                condition.as_ref(),
                format!(
                    "{} is also {}",
                    capitalized(scope_subject(scope).0),
                    with_indefinite_article(&added)
                ),
            )
        }
        StaticAbility::CreatureRule {
            scope,
            rule,
            condition,
        } => while_condition(
            condition.as_ref(),
            format!(
                "{} {}",
                capitalized(scope_subject(scope).0),
                creature_rule_description(*rule, true)
            ),
        ),
        StaticAbility::AttackTax { cost, condition } => while_condition(
            condition.as_ref(),
            format!(
                "Creatures can't attack you unless their controller pays {} for each of those creatures",
                cost_description(cost)
            ),
        ),
        StaticAbility::SuppressEntersTriggers(predicate) => format!(
            "{} entering don't cause abilities to trigger",
            capitalized(predicate_description(predicate, "permanents"))
        ),
        StaticAbility::KeepMarkedDamage => {
            "Damage isn't removed from this during cleanup steps".into()
        }
        StaticAbility::SetsLandType(StaticLandType {
            predicate,
            subtype,
            condition,
        }) => {
            let effect = format!(
                "each {} is a {subtype} and loses all other land types and abilities",
                predicate_description(predicate, "land")
            );
            match condition {
                Some(condition) => format!(
                    "As long as {}, {effect}",
                    condition_text("permanent", condition)
                ),
                None => capitalized(effect),
            }
        }
        StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
            scope,
            condition,
            on,
            include_own_emblems,
        }) => {
            let (subject, _) = scope_subject(scope);
            let emblems = if *include_own_emblems {
                " or of an emblem you own"
            } else {
                ""
            };
            let ability = format!("a triggered ability of {subject}{emblems}");
            let trigger = match on {
                None => format!("{ability} triggers"),
                Some(AdditionalTriggerEvent::CreatureDies) => {
                    format!("a creature dying causes {ability} to trigger")
                }
                Some(AdditionalTriggerEvent::CreatureAttacks) => {
                    format!("a creature attacking causes {ability} to trigger")
                }
                Some(AdditionalTriggerEvent::GainsLife) => {
                    format!("you gaining life causes {ability} to trigger")
                }
                Some(AdditionalTriggerEvent::Enters(entering)) => format!(
                    "{} entering causes {ability} to trigger",
                    scope_subject(entering).0
                ),
            };
            while_condition(
                condition.as_ref(),
                format!("If {trigger}, that ability triggers an additional time"),
            )
        }
        StaticAbility::TriggeredGrant(StaticTriggeredGrant { scope, ability }) => format!(
            "{} has ‘{}’",
            capitalized(scope_subject(scope).0),
            triggered_ability_description(ability, "attached permanent")
        ),
        StaticAbility::MayNotUntap => {
            "You may choose not to untap this during your untap step".into()
        }
        StaticAbility::UntapsDuringOtherUntapSteps => {
            "Untap this during each other player's untap step".into()
        }
        StaticAbility::SpellsHaveCasualty { predicate, power } => format!(
            "{} you cast have casualty {power}",
            capitalized(predicate_description(predicate, "spells"))
        ),
        StaticAbility::SpellsHaveAssist { predicate, assist } => {
            let assist = match assist {
                ManaPaymentAssist::Convoke => "convoke",
                ManaPaymentAssist::Improvise => "improvise",
                ManaPaymentAssist::Delve => "delve",
            };
            format!(
                "{} you cast have {assist}",
                capitalized(predicate_description(predicate, "spells"))
            )
        }
        StaticAbility::CardsInHandHaveMiracle { predicate, cost } => format!(
            "Each {} in your hand has miracle {}",
            predicate_description(predicate, "card"),
            cost_description(cost)
        ),
        StaticAbility::SpellsHaveAlternative {
            who,
            predicate,
            cost,
        } => format!(
            "{} {} {} {}",
            capitalized(predicate_description(predicate, "spells")),
            actor_noun(*who),
            agree(*who, "cast", "casts"),
            match cost.as_ref() {
                AlternativeCost::Pay { cost, condition } => {
                    let condition = condition.as_ref().map_or_else(String::new, |condition| {
                        format!(" if {}", condition_text("spell", condition))
                    });
                    format!(
                        "have an alternative cost: {}{condition}",
                        printed_cost_description(cost)
                    )
                }
                AlternativeCost::Evoke(cost) => format!("have evoke {}", cost_description(cost)),
                AlternativeCost::Dash(cost) => format!("have dash {}", cost_description(cost)),
                AlternativeCost::Sneak(cost) => format!("have sneak {}", cost_description(cost)),
                AlternativeCost::WebSlinging(cost) => {
                    format!("have web-slinging {}", cost_description(cost))
                }
                AlternativeCost::Cleave(cost) => format!("have cleave {}", cost_description(cost)),
                AlternativeCost::Overload(cost) => {
                    format!("have overload {}", cost_description(cost))
                }
            }
        ),
        StaticAbility::SpellsHaveConspire { predicate } => format!(
            "{} you cast have conspire",
            capitalized(predicate_description(predicate, "spells"))
        ),
    }
}

/// "Ward {2}", or "Ward—Sacrifice a land" for a nonmana cost.
pub(crate) fn ward_description(cost: &PaymentCost) -> String {
    match cost {
        PaymentCost::Mana(cost) => format!("Ward {}", cost_description(cost)),
        other => format!("Ward—{}", printed_cost_description(other)),
    }
}

/// Protection's quality as printed (CR 702.16k).
pub(super) fn protection_quality(quality: SourceQuality) -> &'static str {
    match quality {
        SourceQuality::Opponents => "each opponent",
        quality => quality.wire_name(),
    }
}

fn while_condition(condition: Option<&Condition>, mut sentence: String) -> String {
    let Some(condition) = condition else {
        return sentence;
    };
    // Only words that are capitals for opening the sentence; a subtype stays.
    let opener = sentence.split(' ').next().unwrap_or_default();
    if ["Creatures", "Each", "If", "The", "This", "You"].contains(&opener) {
        sentence.replace_range(..1, &opener[..1].to_lowercase());
    }
    format!(
        "As long as {}, {sentence}",
        condition_text("permanent", condition)
    )
}

/// A static's scope as the singular subject of a sentence ("each creature you
/// control"), with the selector the shared sentences read for agreement.
fn scope_subject(scope: &StaticScope) -> (String, ObjectSelector) {
    let each = |predicate: &CardPredicate, noun: &str| {
        format!("each {}", predicate_description(predicate, noun))
    };
    let subject = match scope {
        StaticScope::This => return ("this".into(), ObjectSelector::This),
        StaticScope::Attached => "the permanent this is attached to".into(),
        StaticScope::Matching {
            whose,
            predicate,
            another,
        } => {
            let other = if *another { "other " } else { "" };
            format!(
                "each {other}{}{}",
                predicate_description(predicate, "permanent"),
                whose_description(*whose, false)
            )
        }
        StaticScope::AttachedToThis(predicate) => {
            format!("{} attached to this", each(predicate, "permanent"))
        }
        StaticScope::SpellsYouControl(predicate) => {
            format!("{} you control", each(predicate, "spell"))
        }
        StaticScope::AttackingYou(predicate) => {
            format!("{} attacking you", each(predicate, "creature"))
        }
        StaticScope::AttackingOpponent(predicate) => format!(
            "{} attacking one of your opponents",
            each(predicate, "creature")
        ),
        StaticScope::AllObjects => {
            "each card that isn't on the battlefield, each spell, and each permanent".into()
        }
        StaticScope::AttackingEnchantedPlayer => "each creature attacking enchanted player".into(),
    };
    (subject, ObjectSelector::Affected)
}

fn static_cost_description(modifier: &CostModification) -> String {
    let CostModification {
        subject,
        who,
        target,
        condition,
        change,
    } = modifier;
    let activated = |kind: &Option<ActivatedKind>| match kind {
        None => "",
        Some(ActivatedKind::Equip) => "equip ",
        Some(ActivatedKind::PowerUp) => "power-up ",
        Some(ActivatedKind::Exhaust) => "exhaust ",
    };
    let actor = actor_noun(*who);
    let (subject, costs, verb) = match subject {
        CostSubject::This => ("this spell or ability".to_owned(), "costs", "used"),
        CostSubject::Spells { predicate, origin } => {
            let possessive = actor_possessive(*who);
            let origin = match origin {
                CastOrigin::Any => String::new(),
                CastOrigin::OutsideHand => format!(" from anywhere other than {possessive} hand"),
                CastOrigin::Graveyard => format!(" from {possessive} graveyard"),
            };
            let spells = predicate_description(predicate, "spells");
            let cast = agree(*who, "cast", "casts");
            (format!("{spells} {actor} {cast}{origin}"), "cost", "cast")
        }
        CostSubject::Activated {
            source,
            ability,
            other,
        } => {
            let other = if *other { "other " } else { "" };
            let source = predicate_description(source, "permanents");
            let activate = agree(*who, "activate", "activates");
            (
                format!(
                    "{}abilities of {other}{source} {actor} {activate}",
                    activated(ability)
                ),
                "cost",
                "activated",
            )
        }
        CostSubject::ThisActivated { ability } => (
            format!("this permanent's {}abilities", activated(ability)),
            "cost",
            "activated",
        ),
    };
    let target = match target {
        None => String::new(),
        Some(CostTarget::This) => " that target this".into(),
        Some(CostTarget::Matching {
            predicate,
            whose,
            per,
        }) => {
            let noun = predicate_description(predicate, "permanent");
            let whose = whose_description(*whose, false);
            match per {
                Some(property) => format!(
                    " for each {} the {noun}{whose} targeted",
                    target_unit_description(*property)
                ),
                None => format!(" that target {}{whose}", with_indefinite_article(&noun)),
            }
        }
    };
    let condition = condition
        .as_ref()
        .map(|condition| format!("If {}, ", condition_text("permanent", condition)))
        .unwrap_or_default();
    let change = cost_change_description(change, costs, "", verb);
    capitalized(format!("{condition}{subject}{target} {change}"))
}

fn play_permission_description(play: &StaticPlay) -> String {
    let StaticPlay {
        from,
        who,
        limit,
        keyword,
        terms,
    } = play;
    let PlayTerms {
        predicate,
        max_mana_value,
        play_lands,
        condition,
        face: _,
        own_turn_only: _,
        flash: _,
        cost: _,
        additional_costs: _,
        spending: _,
        leave_stack: _,
        enters_with: _,
        one_of: _,
        cost_increase: _,
        lands_enter_tapped: _,
        warped: _,
    } = terms;
    let verb = if *play_lands { "play" } else { "cast" };
    let noun = if *play_lands { "cards" } else { "spells" };
    let what = predicate_description(predicate, noun);
    let possessive = |actor: &Actor| match actor {
        Actor::You => "your",
        Actor::Opponent => "your opponents'",
        Actor::AnyPlayer => "any player's",
    };
    let from_zone = |zone: ZoneType, owner: &Actor| match zone {
        ZoneType::Graveyard | ZoneType::Hand | ZoneType::Library => {
            format!("from {} {}", possessive(owner), zone_word(zone))
        }
        zone => format!("from {}", zone_phrase(zone)),
    };
    let what = if matches!(from, PlayScope::ThisCard(_)) {
        "this card".to_owned()
    } else {
        what
    };
    let from = from
        .places()
        .iter()
        .map(|place| match place {
            PlayScope::ThisCard(zone) => from_zone(*zone, &Actor::You),
            PlayScope::Zone { zone, owner } => from_zone(*zone, owner),
            PlayScope::LibraryTop { owner } => {
                format!("from the top of {} library", possessive(owner))
            }
            PlayScope::ExiledWithSource { owner, this_turn } => {
                let when = if *this_turn { " this turn" } else { "" };
                let owned = match owner {
                    Actor::You => " that you own",
                    Actor::Opponent => " that your opponents own",
                    Actor::AnyPlayer => "",
                };
                format!("from among the cards exiled with this{when}{owned}")
            }
            PlayScope::ExiledWithCounter { counter, owner } => format!(
                "from among {} exiled cards with {} counters on them",
                possessive(owner),
                counter_description(*counter)
            ),
            PlayScope::OutsideGame => "from outside the game".to_owned(),
            PlayScope::AnyOf(_) => unreachable!("places are single"),
        })
        .collect::<Vec<_>>()
        .join(" or ");
    let mut text = format!("{} may {verb} {what} {from}", actor_noun(*who));
    push_mana_value_limit(&mut text, max_mana_value.as_ref());
    push_play_costs(&mut text, terms);
    match limit {
        PlayLimit::Unlimited => {}
        PlayLimit::OnceEachTurn => text.push_str(". Only once each turn"),
        PlayLimit::OncePerPermanentTypeEachTurn => {
            text.push_str(". Only once each turn for each permanent type");
        }
    }
    push_play_riders(&mut text, terms);
    let sentence = while_condition(condition.as_ref(), capitalized(text));
    match keyword {
        Some(keyword) => format!(
            "{}: {sentence}",
            capitalized(play_keyword_words(*keyword).into())
        ),
        None => sentence,
    }
}

fn push_mana_value_limit(text: &mut String, limit: Option<&EffectValue>) {
    if let Some(value) = limit {
        text.push_str(&format!(
            " with mana value {} or less",
            describe_value(value)
        ));
    }
}

/// How cards played under `terms` are cast and paid for.
fn push_play_costs(text: &mut String, terms: &PlayTerms) {
    let PlayTerms {
        face,
        flash,
        cost,
        additional_costs,
        spending,
        cost_increase,
        own_turn_only,
        ..
    } = terms;
    match face {
        PlayFace::Any => {}
        PlayFace::FrontOnly => text.push_str(" using only the front face"),
        PlayFace::TransformedBack => text.push_str(" transformed"),
    }
    if *flash {
        text.push_str(" as though it had flash");
    }
    match cost {
        PlayCost::Normal => {}
        PlayCost::OwnManaCost => {
            text.push_str(" for an alternative cost equal to its mana cost");
        }
        PlayCost::WithoutPayingManaCost => text.push_str(" without paying its mana cost"),
        PlayCost::Mana(cost) => text.push_str(&format!(" for {}", cost_description(cost))),
        PlayCost::Miracle(cost) => {
            text.push_str(&format!(" for its miracle cost {}", cost_description(cost)));
        }
        PlayCost::Sneak(None) => text.push_str(" for its sneak cost"),
        PlayCost::Sneak(Some(cost)) => {
            text.push_str(&format!(" for its sneak cost {}", cost_description(cost)));
        }
        PlayCost::WaterbendManaValue => text.push_str(" by waterbending its mana value"),
        PlayCost::Foretell => text.push_str(" for its foretell cost"),
        PlayCost::PayLifeManaValue => {
            text.push_str(" by paying life equal to its mana value rather than its mana cost");
        }
        PlayCost::GrantedBeamMeUp => {
            text.push_str(" for its beam me up cost, equal to its mana cost")
        }
        PlayCost::BeamMeUp(cost) => text.push_str(&format!(
            " for its beam me up cost {}",
            cost_description(cost)
        )),
    }
    for cost in additional_costs {
        text.push_str(&format!(
            ", with an additional cost: {}",
            printed_cost_description(cost)
        ));
    }
    match spending {
        None => {}
        Some(ManaSpending::AnyColor) => {
            text.push_str(", spending mana as though it were mana of any color");
        }
        Some(ManaSpending::AnyType) => {
            text.push_str(", spending mana as though it were mana of any type");
        }
    }
    if let Some(increase) = cost_increase {
        text.push_str(&format!(
            ". Each spell cast this way costs {} more",
            cost_description(increase)
        ));
    }
    if *own_turn_only {
        text.push_str(". Only during your turn");
    }
}

fn push_play_riders(text: &mut String, terms: &PlayTerms) {
    let PlayTerms {
        one_of,
        leave_stack,
        enters_with,
        lands_enter_tapped,
        warped,
        ..
    } = terms;
    if *one_of {
        text.push_str(". Only one of those cards");
    }
    match leave_stack {
        LeaveStack::Normal => {}
        LeaveStack::Exile => {
            text.push_str(". If it would leave the stack, exile it instead");
        }
        LeaveStack::ExileInsteadOfGraveyard => {
            text.push_str(". If it would be put into a graveyard from the stack, exile it instead");
        }
    }
    if let Some(counter) = enters_with {
        text.push_str(&format!(
            ". It enters with a {} counter on it",
            counter_description(*counter)
        ));
    }
    if *lands_enter_tapped {
        text.push_str(". Lands played this way enter tapped");
    }
    if *warped {
        text.push_str(". It is a warped card");
    }
}

/// The terms of a play permission without the cards it names or who holds it.
pub(crate) fn play_terms_description(terms: &PlayTerms) -> String {
    let verb = if terms.play_lands { "play" } else { "cast" };
    let noun = if terms.play_lands { "cards" } else { "spells" };
    let mut text = format!("{verb} {}", predicate_description(&terms.predicate, noun));
    push_mana_value_limit(&mut text, terms.max_mana_value.as_ref());
    push_play_costs(&mut text, terms);
    push_play_riders(&mut text, terms);
    while_condition(terms.condition.as_ref(), capitalized(text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::walk::{Visitor, Walk};
    use std::collections::BTreeSet;

    #[derive(Default)]
    struct Statics {
        all: Vec<StaticAbility>,
        granted: Vec<String>,
    }

    impl Statics {
        fn grant(&mut self, modification: Modification<EffectValue>) {
            self.granted.push(continuous_description(
                &ObjectSelector::This,
                &modification,
                EffectDuration::Indefinite,
            ));
        }
    }

    impl Visitor for Statics {
        fn node(&mut self, node: &dyn std::any::Any) {
            if let Some(ability) = node.downcast_ref::<StaticAbility>() {
                self.all.push(ability.clone());
            }
            if let Some(Modification::<EffectValue>::GrantStatic(ability)) = node.downcast_ref() {
                self.grant(Modification::GrantStatic(ability.clone()));
            }
            if let Some(Modification::<i32>::GrantStatic(ability)) = node.downcast_ref() {
                self.grant(Modification::GrantStatic(ability.clone()));
            }
            if let Some(
                CopyException::<EffectValue>::GrantStatic(ability)
                | CopyException::<EffectValue>::GrantStaticIfAbsent(ability),
            ) = node.downcast_ref()
            {
                self.grant(Modification::GrantStatic(ability.clone()));
            }
        }
    }

    fn catalog() -> Statics {
        let mut statics = Statics::default();
        for definition in default_content_pack().definitions() {
            definition.printed.walk(&mut statics);
        }
        statics
    }

    fn variant(ability: &StaticAbility) -> String {
        format!("{ability:?}")
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect()
    }

    /// Rust `Debug` syntax, or an enum name run together as one word.
    fn assert_readable(text: &str) {
        for marker in [" { ", "::", "Some(", "None", "(\"", "[]"] {
            assert!(!text.contains(marker), "{marker:?} in {text}");
        }
        for word in text.split(|c: char| !c.is_alphanumeric()) {
            let camel = word
                .chars()
                .zip(word.chars().skip(1))
                .any(|(a, b)| a.is_lowercase() && b.is_uppercase());
            assert!(!camel, "{word:?} in {text}");
        }
    }

    #[test]
    fn granted_statics_and_exemptions_read_as_sentences() {
        let grant = |ability| {
            continuous_description(
                &ObjectSelector::This,
                &Modification::GrantStatic(Box::new(ability)),
                EffectDuration::EndOfTurn,
            )
        };
        assert_eq!(
            grant(StaticAbility::Ward(PaymentCost::Life(2))),
            "This gains ‘Ward—Pay 2 life’ until end of turn"
        );
        assert_eq!(
            grant(StaticAbility::Vanishing(3)),
            "This gains ‘Vanishing 3’ until end of turn"
        );
        let exempt = Modification::StateBasedActionDoesntApply(StateBasedAction::LegendRule);
        let sentence =
            |affected| continuous_description(&affected, &exempt, EffectDuration::Indefinite);
        assert_eq!(
            sentence(ObjectSelector::This),
            "The legend rule doesn't apply to this permanent"
        );
        assert_eq!(
            sentence(ObjectSelector::you()),
            "The legend rule doesn't apply to permanents you control"
        );
    }

    #[test]
    fn granted_wording_reads_like_a_card() {
        let said = |name| {
            let mut own = Statics::default();
            default_content_pack()
                .definitions()
                .find(|definition| definition.printed.name == name)
                .unwrap()
                .printed
                .walk(&mut own);
            own.granted.join("\n")
        };
        for (card, words) in [
            (
                "Gutter Shortcut",
                "can't be blocked as long as it's attacking alone",
            ),
            ("Wall Crawl", "can't be blocked by defender creatures"),
            (
                "Ms. Marvel, Kamala Khan",
                "base power equal to the number of cards in your hand",
            ),
            (
                "Beorn's Hospitality",
                "base power and toughness each equal to the number of lands",
            ),
        ] {
            assert!(said(card).contains(words), "{}", said(card));
        }
    }

    #[test]
    fn every_authored_static_and_static_grant_is_readable() {
        let statics = catalog();
        assert!(!statics.granted.is_empty());
        for text in &statics.granted {
            assert_readable(text);
            assert!(!text.contains("static ability"), "{text}");
        }
        for ability in &statics.all {
            assert_readable(&static_ability_description(ability));
        }
        // Print the catalog's coverage when a variant loses its last card.
        let seen: BTreeSet<String> = statics.all.iter().map(variant).collect();
        let missing: Vec<_> = StaticAbility::VARIANT_NAMES
            .iter()
            .filter(|name| !seen.contains(**name))
            .collect();
        assert!(missing.is_empty(), "no authored sample for {missing:?}");
    }
}
