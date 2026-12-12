//! Shared card scenarios and assertions used across set test targets.

use crate::game::Scenario;
use managym::state::game_object::{ObjectId, PermanentId};
use managym_engine as managym;

/// A slow land checks only lands already on the battlefield, even when
/// Genesis Wave puts several slow lands onto the battlefield together.
pub fn slow_lands_ignore_simultaneous_entrants(lands: [&str; 2]) {
    use crate::{
        game::{five_color_unfunded_setup, force_lands},
        inspect::{permanent_of, tapped},
    };

    for existing in [1, 2] {
        let mut s = five_color_unfunded_setup(&["Genesis Wave", lands[0], lands[1]]);
        force_lands(&mut s, 0, "Mountain", existing);
        s.set_player_mana_pool(0, "2GGG");
        for card in resolve_genesis_wave_into(&mut s, &lands, 2) {
            let id = permanent_of(&s, card).expect("selected land entered");
            assert_eq!(tapped(&s, id), existing == 1);
        }
    }
}

/// Resolve Airbender Ascension's four-counter end-step trigger up to any entry choice.
pub fn blink_with_ascension(s: &mut Scenario, target: PermanentId) {
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind},
    };

    let ascension = s.force_permanent_on_battlefield(0, "Airbender Ascension");
    crate::game::set_counters(s, ascension, CounterKind::Quest, 4);
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.choose_target(Target::Permanent(target)));
    crate::play::resolve_top(s);
}

/// Meld Graf Rats and Midnight Scavengers through the combat trigger.
pub fn meld_chittering_host(s: &mut Scenario, owner: usize) -> (PermanentId, [ObjectId; 2]) {
    use crate::{inspect::card_of, play::settle};
    use managym::flow::turn::StepKind;

    let fronts = ["Graf Rats", "Midnight Scavengers"]
        .map(|name| s.force_permanent_on_battlefield(owner, name));
    let cards = fronts.map(|id| card_of(s, id));
    s.advance_to_active_step(owner, StepKind::BeginningOfCombat);
    settle(s);
    let hosts = s.battlefield_permanents_named(owner, "Chittering Host");
    assert_eq!(hosts.len(), 1);
    (hosts[0], cards)
}

/// Play an unblocked combat with just the printed creature on the battlefield.
pub fn printed_creature_combat(
    name: &str,
    power: i32,
    toughness: i32,
    keywords: &[managym::state::card::Keyword],
) {
    use crate::{
        game::five_color_setup,
        inspect::permanent_named,
        play::{attack_with, play_and_settle},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};
    let mut s = five_color_setup(&[name]);
    s.set_player_mana_pool(0, "20WWWWWWUUUUUUBBBBBBRRRRRRGGGGGG");
    play_and_settle(&mut s, name);
    let id = permanent_named(&s, name);
    let face = s.game().characteristics(id);
    assert_eq!(face.pt(), (power, toughness));
    let keywords = managym::state::card::Keywords::of(keywords);
    assert_eq!(face.keywords, keywords);
    if !keywords.has(Keyword::Haste) {
        s.advance_to_active_step(1, StepKind::Main);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, id);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    let damage = power
        * if keywords.has(Keyword::DoubleStrike) {
            2
        } else {
            1
        };
    s.assert_life(1, 20 - damage);
    s.assert_life(
        0,
        20 + if keywords.has(Keyword::Lifelink) {
            damage
        } else {
            0
        },
    );
    assert_eq!(
        crate::inspect::tapped(&s, id),
        !keywords.has(Keyword::Vigilance)
    );
}

/// Check the controller's unnamed tokens with creature types `types` (so
/// named "<types> Token", CR 111.4) in the resolved position, including any
/// active team bonus.
pub fn assert_creature_tokens(
    s: &Scenario,
    types: &str,
    count: usize,
    pt: (i32, i32),
    colors: &[managym::state::mana::Color],
    keywords: &[managym::state::card::Keyword],
) {
    use managym::state::{card::Keywords, game_object::ObjectKind, mana::Colors};
    let tokens = s.battlefield_permanents_named(0, &format!("{types} Token"));
    assert_eq!(tokens.len(), count);
    let subtypes: Vec<_> = types.split_whitespace().collect();
    for id in tokens {
        assert_eq!(
            s.game().state[crate::inspect::card_of(s, id)].kind(),
            ObjectKind::Token
        );
        let face = s.game().characteristics(id);
        assert_eq!(face.pt(), pt);
        assert_eq!(face.creature_types.listed(), subtypes);
        assert_eq!(face.colors, Colors::from_iter(colors.iter().copied()));
        assert_eq!(face.keywords, Keywords::of(keywords));
    }
}

pub fn check_counterspell(counter: &str, eligible: &str, ineligible: &str) {
    use crate::{
        game::{five_color_setup, move_to_hand},
        inspect::{now, zone_of},
        play::{cast, cast_card, castable, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&[counter, eligible, ineligible]);
    let counter = move_to_hand(&mut s, counter);
    cast(&mut s, ineligible);
    spend_colorless(&mut s);
    assert!(!castable(&mut s, counter));
    settle(&mut s);
    let spell = cast(&mut s, eligible);
    spend_colorless(&mut s);
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(now(&s, spell))));
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
}

pub fn check_targeted_removal(
    spell: &str,
    eligible: &str,
    ineligible: &str,
    destination: managym::state::zone::ZoneType,
) {
    use crate::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, settle},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[spell, eligible, ineligible]);
    let target = s.force_permanent_on_battlefield(1, eligible);
    let card = card_of(&s, target);
    let excluded = s.force_permanent_on_battlefield(1, ineligible);
    cast(&mut s, spell);
    assert!(!s.choose_target(Target::Permanent(excluded)));
    assert!(s.choose_target(Target::Permanent(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(destination));
}

/// Cast the Aura or pay the Equipment's equip cost, then remove the attachment.
pub fn check_attachment_grant(
    name: &str,
    equip_cost: Option<&str>,
    wearer_pt: (i32, i32),
    granted: &[managym::state::card::Keyword],
) {
    use crate::{
        game::{five_color_setup, move_card},
        inspect::{card_of, offered_targets, permanent_named},
        play::{activate, cast, settle},
    };
    use managym::state::{card::Keywords, game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let wearer = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    if let Some(cost) = equip_cost {
        let equipment = s.force_permanent_on_battlefield(0, name);
        s.set_player_mana_pool(0, cost);
        activate(&mut s, equipment, 0);
    } else {
        cast(&mut s, name);
    }
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(wearer)));
    let ally_obj = card_of(&s, ally);
    assert!(
        offered.contains(&Target::Permanent(ally))
            || s.game()
                .action_aliases()
                .iter()
                .any(|&(_, alias)| alias == ally_obj)
    );
    assert_eq!(
        offered.contains(&Target::Permanent(enemy)),
        equip_cost.is_none()
    );
    assert!(s.choose_target(Target::Permanent(wearer)));
    settle(&mut s);

    let face = s.game().characteristics(wearer);
    assert_eq!(face.pt(), wearer_pt);
    assert_eq!(face.keywords, Keywords::of(granted));
    for other in [ally, enemy] {
        let face = s.game().characteristics(other);
        assert_eq!(face.pt(), (2, 2));
        assert_eq!(face.keywords, Keywords::default());
    }

    let source = card_of(&s, permanent_named(&s, name));
    move_card(&mut s, source, ZoneType::Graveyard);
    let face = s.game().characteristics(wearer);
    assert_eq!(face.pt(), (2, 2));
    assert_eq!(face.keywords, Keywords::default());
}

pub fn assert_surveil_one(s: &mut Scenario) {
    use crate::inspect::{library_top, offered_cards, zone_of};
    use crate::play::{choose, pass_until, select_card, settle};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    pass_until(s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let top = library_top(s, 0);
    assert_eq!(offered_cards(s), [top]);
    let mut keep = s.clone();
    choose(&mut keep, |a| matches!(a, Action::Decline { .. }));
    settle(&mut keep);
    assert_eq!(library_top(&keep, 0), top);
    select_card(s, top);
    settle(s);
    assert_eq!(zone_of(s, top), Some(ZoneType::Graveyard));
}

pub fn assert_draw_then_discard(
    s: &mut Scenario,
    before: managym::state::game_object::ObjectId,
    drawn: managym::state::game_object::ObjectId,
) {
    use crate::inspect::{offered_cards, zone_of};
    use crate::play::{fork_selecting, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    pass_until(s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let choices = offered_cards(s);
    assert_eq!(choices.len(), 2);
    for (discard, keep) in [(before, drawn), (drawn, before)] {
        let discard = crate::inspect::now(s, discard);
        assert!(choices.contains(&discard));
        let mut fork = fork_selecting(s, discard);
        settle(&mut fork);
        assert_eq!(zone_of(&fork, discard), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&fork, keep), Some(ZoneType::Hand));
        fork.assert_zone_size(0, ZoneType::Hand, 1);
    }
}

/// Check the target's characteristics, the caster's gains and expiry at cleanup.
pub fn assert_targeted_pump(
    spell: &str,
    creature: &str,
    controller: usize,
    pt: (i32, i32),
    granted: &[managym::state::card::Keyword],
    life: i32,
    drawn: usize,
) {
    use crate::game::five_color_setup;
    use crate::inspect::{hand, keywords};
    use crate::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[spell, creature]);
    let subject = s.force_permanent_on_battlefield(controller, creature);
    let printed_pt = s.game().characteristics(subject).pt();
    let printed_keywords = keywords(&s, subject);
    let (life_before, hand_before) = (s.life(0), hand(&s, 0).len());
    cast(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(subject)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), pt, "{spell}");
    assert_eq!(
        keywords(&s, subject),
        printed_keywords.union(managym::state::card::Keywords::of(granted)),
        "{spell}"
    );
    assert_eq!(s.life(0), life_before + life, "{spell}");
    assert_eq!(hand(&s, 0).len(), hand_before + drawn, "{spell}");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.game().characteristics(subject).pt(),
        printed_pt,
        "{spell}"
    );
    assert_eq!(keywords(&s, subject), printed_keywords, "{spell}");
}

/// The ETB-targeting `name` enters from player 0's library, offers exactly
/// `offers` for its trigger's target, and is handed `choice`.
pub fn enter_choosing(
    s: &mut Scenario,
    name: &str,
    offers: &[managym::state::game_object::Target],
    choice: managym::state::game_object::Target,
) -> managym::state::game_object::ObjectId {
    use crate::{
        inspect::{now, offered_targets},
        play::{enter_until_target, settle},
    };
    let card = enter_until_target(s, name);
    let mut offered = offered_targets(s);
    offered.sort_by_key(|target| format!("{target:?}"));
    let mut wanted = offers.to_vec();
    wanted.sort_by_key(|target| format!("{target:?}"));
    assert_eq!(offered, wanted, "{name} offers");
    assert!(s.choose_target(choice));
    settle(s);
    now(s, card)
}

/// "When this creature enters, return target creature an opponent controls
/// to its owner's hand": only the opposing creature is offered.
pub fn bounces_an_opposing_creature(name: &str) {
    use crate::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, theirs);
    enter_choosing(
        &mut s,
        name,
        &[Target::Permanent(theirs)],
        Target::Permanent(theirs),
    );
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    assert_eq!(s.game().state[crate::inspect::now(&s, card)].owner.0, 1);
    assert!(s.game().state.permanents[ours].is_some());
}

/// "Whenever another creature you control enters, you gain 1 life": the
/// source's own entry and an opposing creature's entry gain nothing.
pub fn gains_life_when_another_creature_enters(name: &str) {
    use crate::{
        game::five_color_setup,
        inspect::library_card,
        play::{enter_and_settle, move_and_settle},
    };
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    enter_and_settle(&mut s, name);
    s.assert_life(0, 20);
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 21);
    let enemy = library_card(&s, 1, "Gray Ogre");
    move_and_settle(&mut s, enemy, managym::state::zone::ZoneType::Battlefield);
    s.assert_life(0, 21);
}

/// `name` is ready to attack alone, beside an idle Gray Ogre of each player;
/// the attack trigger resolves before blockers.
pub fn attack_and_resolve(
    name: &str,
) -> (
    Scenario,
    managym::state::game_object::PermanentId,
    managym::state::game_object::PermanentId,
    managym::state::game_object::PermanentId,
) {
    use crate::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, name);
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, source);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, source);
    settle(&mut s);
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    (s, source, ally, enemy)
}

/// "Whenever this creature attacks, [scope] creatures you control get +1/+1
/// until end of turn": the bonus reaches the controller's creatures named by
/// the scope, never the opponent's, and ends at cleanup.
pub fn attack_pumps_the_team(name: &str, printed: (i32, i32), includes_self: bool) {
    use managym::flow::turn::StepKind;
    let (mut s, source, ally, enemy) = attack_and_resolve(name);
    let bonus = i32::from(includes_self);
    assert_eq!(
        s.game().characteristics(source).pt(),
        (printed.0 + bonus, printed.1 + bonus)
    );
    assert_eq!(s.game().characteristics(ally).pt(), (3, 3));
    assert_eq!(s.game().characteristics(enemy).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(source).pt(), printed);
    assert_eq!(s.game().characteristics(ally).pt(), (2, 2));
}

/// Walk the active player's attack declaration, declaring only `attackers`
/// (or the one offered choice), and return each asked creature with the
/// attack values it was offered.
pub fn walk_attack_declaration(
    s: &mut Scenario,
    attackers: &[managym::state::game_object::PermanentId],
) -> Vec<(managym::state::game_object::PermanentId, Vec<bool>)> {
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut asked = Vec::new();
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let offered: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::DeclareAttacker {
                    permanent, attack, ..
                } => Some((*permanent, attack.is_some())),
                _ => None,
            })
            .collect();
        let permanent = offered[0].0;
        let wanted = attackers.contains(&permanent);
        let index = offered
            .iter()
            .position(|(_, attack)| *attack == wanted)
            .unwrap_or(0);
        asked.push((
            permanent,
            offered.iter().map(|(_, attack)| *attack).collect(),
        ));
        s.step_action(index);
    }
    asked
}

/// Walk the defending player's block declaration, declining every block,
/// and return each asked blocker with the attackers it was offered.
pub fn walk_block_declaration(
    s: &mut Scenario,
) -> Vec<(
    managym::state::game_object::PermanentId,
    Vec<managym::state::game_object::PermanentId>,
)> {
    use managym::agent::action::{Action, ActionSpaceKind};
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::DeclareBlocker
                || s.current_step() > managym::flow::turn::StepKind::DeclareBlockers
        },
        "blockers".into(),
    );
    let mut asked = Vec::new();
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        let actions = s.action_space().actions.clone();
        let mut blocker = None;
        let mut offered = Vec::new();
        let mut decline = 0;
        for (index, action) in actions.iter().enumerate() {
            if let Action::DeclareBlocker {
                blocker: who,
                attacker,
                ..
            } = action
            {
                blocker = Some(*who);
                match attacker {
                    Some(attacker) => offered.push(*attacker),
                    None => decline = index,
                }
            }
        }
        asked.push((blocker.unwrap(), offered));
        s.step_action(decline);
    }
    asked
}

/// Makes the permanent a planeswalker: the catalog defines none, so target
/// legality is checked on a constructed one.
pub fn make_planeswalker(s: &mut Scenario, id: managym::state::game_object::PermanentId) {
    use managym::state::card::{CardType, CardTypes};
    let object = s.game().state.permanents[id].as_ref().unwrap().object;
    s.game_mut().state[object].types = CardTypes::new([CardType::Planeswalker]);
}

/// A characteristic-setting Aura cast on Juggernaut (a colorless 5/3
/// artifact creature that attacks each combat) leaves exactly `name`, the
/// creature type `subtype`, `colors`, base 1/1 and no abilities; moving the
/// Aura away restores the printed values.
pub fn assert_sets_juggernaut_characteristics(
    aura: &str,
    name: &str,
    subtype: &str,
    colors: &[managym::state::mana::Color],
) {
    use crate::{
        game::{five_color_setup, move_card},
        inspect::permanent_named,
        play::{cast, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{card::CardType, game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&[aura, "Juggernaut"]);
    let juggernaut = s.force_permanent_on_battlefield(1, "Juggernaut");
    let printed = s.game().characteristics(juggernaut);
    assert!(printed.types.types.contains(&CardType::Artifact));
    cast(&mut s, aura);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(juggernaut)));
    settle(&mut s);
    let set = s.game().characteristics(juggernaut);
    assert_eq!(set.name, name, "{aura}");
    assert_eq!(
        set.types.types.iter().copied().collect::<Vec<_>>(),
        vec![CardType::Creature],
        "{aura}: no longer an artifact"
    );
    assert_eq!(set.subtypes, vec![subtype.to_string()], "{aura}");
    assert_eq!(set.colors, colors.iter().copied().collect(), "{aura}");
    assert_eq!(set.pt(), (1, 1), "{aura}");
    assert!(
        set.static_abilities.is_empty(),
        "{aura}: loses attacks each combat"
    );

    let attached = permanent_named(&s, aura);
    let card = crate::inspect::card_of(&s, attached);
    move_card(&mut s, card, ZoneType::Graveyard);
    let restored = s.game().characteristics(juggernaut);
    assert_eq!(restored.name, printed.name);
    assert_eq!(restored.types, printed.types);
    assert_eq!(restored.subtypes, printed.subtypes);
    assert_eq!(restored.colors, printed.colors);
    assert_eq!(restored.pt(), printed.pt());
    assert_eq!(restored.static_abilities, printed.static_abilities);
}

/// CR 613.4b–d. The Aura competes with other base setters by timestamp,
/// but application of modifiers, counters and switches is layer-ordered.
pub fn assert_aura_power_toughness_layers(aura: &str) {
    use crate::{
        game::{five_color_setup, set_counters, until_end_of_turn},
        play::{cast, settle},
    };
    use managym::state::{
        effect::Modification, game_object::Target, permanent::CounterKind, player::ManaPayment,
    };

    for pump_first in [true, false] {
        let mut s = five_color_setup(&[aura, "Serpentine Ambush", "Sure Strike", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let apply = |s: &mut crate::game::Scenario, spell| {
            cast(s, spell);
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(s);
        };
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        apply(&mut s, "Serpentine Ambush");
        assert_eq!(s.game().characteristics(ogre).pt(), (6, 6));
        if pump_first {
            apply(&mut s, "Sure Strike");
            until_end_of_turn(&mut s, ogre, Modification::SwitchPt);
        }
        apply(&mut s, aura);
        if !pump_first {
            assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
            apply(&mut s, "Sure Strike");
            until_end_of_turn(&mut s, ogre, Modification::SwitchPt);
        }
        assert_eq!(s.game().characteristics(ogre).pt(), (2, 5));
        apply(&mut s, "Serpentine Ambush");
        assert_eq!(s.game().characteristics(ogre).pt(), (6, 9));
    }
}

pub fn assert_vehicle_subtype_replaced(aura: &str, subtype: &str) {
    use crate::{
        game::{five_color_setup, until_end_of_turn},
        play::{cast, settle},
    };
    use managym::state::{effect::Modification, game_object::Target};

    let mut s = five_color_setup(&[aura, "Cultivator's Caravan"]);
    let vehicle = s.force_permanent_on_battlefield(1, "Cultivator's Caravan");
    until_end_of_turn(&mut s, vehicle, Modification::BecomeCreature);
    assert!(s.game().characteristics(vehicle).has_subtype("Vehicle"));
    cast(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(vehicle)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(vehicle).subtypes, [subtype]);
}

pub fn assert_optional_revealed_search(name: &str, eligible: &[&str], excluded: &[&str]) {
    use crate::game::{five_color_setup, put_onto_battlefield};
    use crate::inspect::{library, offered_cards, zone_of};
    use crate::play::{choose_mode, fork_selecting, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::event::GameEvent;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    let mut deck = vec![name];
    deck.extend_from_slice(eligible);
    deck.extend_from_slice(excluded);
    let mut s = five_color_setup(&deck);
    put_onto_battlefield(&mut s, 0, name);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let order = library(&s, 0);
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 0), order);
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let offered = offered_cards(&s);
    assert!(offered
        .iter()
        .all(|id| eligible.contains(&s.game().state[*id].name.as_str())));
    for name in eligible {
        let chosen = *offered
            .iter()
            .find(|id| s.game().state[**id].name == *name)
            .unwrap();
        let definition = s.game().state[chosen].definition_id;
        let event_cursor = s.game().state.events.len();
        let mut fork = fork_selecting(&s, chosen);
        settle(&mut fork);
        assert_eq!(zone_of(&fork, chosen), Some(ZoneType::Hand));
        assert!(fork.game().state.events.iter().skip(event_cursor).any(|event| matches!(
            event,
            GameEvent::CardRevealed { owner: PlayerId(0), definition: shown } if *shown == definition
        )));
        assert_eq!(
            fork.game().state.players[0].known_hand.get(&definition),
            Some(&1)
        );
    }

    // Finding nothing still shuffles, without asking for a choice.
    let mut deck = vec![name];
    deck.extend_from_slice(excluded);
    let mut s = five_color_setup(&deck);
    put_onto_battlefield(&mut s, 0, name);
    pass_until(&mut s, ActionSpaceKind::Modal);
    let mut order = library(&s, 0);
    choose_mode(&mut s, 0);
    assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    settle(&mut s);
    let mut shuffled = library(&s, 0);
    assert_ne!(shuffled, order);
    order.sort();
    shuffled.sort();
    assert_eq!(shuffled, order);
}

pub fn assert_required_library_search(name: &str, destination: managym::state::zone::ZoneType) {
    use crate::game::{five_color_setup, put_onto_battlefield};
    use crate::inspect::{has_action, library, library_card, offered_cards, zone_of};
    use crate::play::{fork_selecting, pass_until, settle};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::flow::event::GameEvent;
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    put_onto_battlefield(&mut s, 0, name);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), library(&s, 0).len());
    for name in ["Gray Ogre", "Forest"] {
        let chosen = library_card(&s, 0, name);
        let definition = s.game().state[chosen].definition_id;
        let event_cursor = s.game().state.events.len();
        let mut fork = fork_selecting(&s, chosen);
        settle(&mut fork);
        assert_eq!(zone_of(&fork, chosen), Some(destination));
        if destination == ZoneType::Hand {
            assert!(!fork.game().state.events.iter().skip(event_cursor).any(|event|
                matches!(event,GameEvent::CardRevealed {definition:shown,..} if *shown==definition)
            ));
            assert!(!fork.game().state.players[0]
                .known_hand
                .contains_key(&definition));
        }
    }
}

pub fn assert_revealed_discard(spell: &str, eligible: &[&str]) {
    use crate::{
        game::{five_color_setup, move_from_library},
        inspect::{offered_cards, zone_of},
        play::{cast, fork_selecting, pass_until, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[spell, "Gray Ogre", "Lightning Bolt", "Giant Growth"]);
    let hand = ["Gray Ogre", "Forest", "Lightning Bolt", "Giant Growth"]
        .map(|name| move_from_library(&mut s, 1, name, ZoneType::Hand));
    cast(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), eligible.len());
    for id in hand {
        let face = &s.game().state[id];
        assert_eq!(
            s.game().state.players[1]
                .known_hand
                .get(&face.definition_id),
            Some(&1)
        );
        assert_eq!(
            offered.contains(&id),
            eligible.contains(&face.name.as_str())
        );
    }
    for selected in offered {
        let mut branch = fork_selecting(&s, selected);
        settle(&mut branch);
        for id in hand {
            assert_eq!(
                zone_of(&branch, id),
                Some(if id == selected {
                    ZoneType::Graveyard
                } else {
                    ZoneType::Hand
                })
            );
        }
    }
}

/// `name` deals `damage` to target creature or planeswalker, and that
/// permanent is exiled if it would die this turn (CR 614.1a): from lethal
/// damage, from a planeswalker's zero loyalty, and from a later sacrifice. A
/// survivor's replacement ends in the cleanup step (CR 514.2).
pub fn assert_damage_exiles_creature_or_planeswalker(name: &str, damage: i32) {
    use crate::{
        game::{five_color_setup, move_card, set_counters},
        inspect::{card_of, permanent_of, zone_of},
        play::{cast, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind, zone::ZoneType},
    };
    let setup = || five_color_setup(&[name, "Gray Ogre", "Wall of Stone", "Blasphemous Edict"]);
    let strike = |s: &mut Scenario, victim| {
        s.set_player_mana_pool(0, "1R");
        cast(s, name);
        assert!(s.choose_target(Target::Permanent(victim)));
        settle(s);
    };

    // Lethal damage: state-based actions exile the Ogre.
    let mut s = setup();
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    strike(&mut s, ogre);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{name}: creature");

    // A planeswalker left with no loyalty is exiled.
    let mut s = setup();
    let walker = s.force_permanent_on_battlefield(1, "Wall of Stone");
    make_planeswalker(&mut s, walker);
    set_counters(&mut s, walker, CounterKind::Loyalty, damage);
    let card = card_of(&s, walker);
    strike(&mut s, walker);
    assert_eq!(
        zone_of(&s, card),
        Some(ZoneType::Exile),
        "{name}: planeswalker"
    );

    // A survivor sacrificed later this turn is exiled.
    let mut s = setup();
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    let card = card_of(&s, wall);
    strike(&mut s, wall);
    assert_eq!(crate::inspect::permanent(&s, wall).damage, damage);
    assert!(s.game().exiled_if_it_would_die(wall));
    s.set_player_mana_pool(0, "3BB");
    cast(&mut s, "Blasphemous Edict");
    settle(&mut s);
    assert_eq!(
        zone_of(&s, card),
        Some(ZoneType::Exile),
        "{name}: sacrifice"
    );

    // The replacement ends in the cleanup step.
    let mut s = setup();
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    let card = card_of(&s, wall);
    strike(&mut s, wall);
    s.advance_to_active_step(1, StepKind::Upkeep);
    let wall = permanent_of(&s, card).unwrap();
    assert!(!s.game().exiled_if_it_would_die(wall));
    let card = move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(
        zone_of(&s, card),
        Some(ZoneType::Graveyard),
        "{name}: expired"
    );
}

/// Both Clerics share a graveyard and a competing restricted spend. Only
/// their second legal target and their kicker price differ.
pub fn check_kicked_return(name: &str, mana: &str, second_target: &str, excluded: &str) {
    use crate::{
        game::{five_color_unfunded_setup, move_card, move_from_library},
        inspect::{offered_targets, permanent_of, top_spell, zone_of},
        play::{
            cast, cast_card, command, pass_until, resolve_top, settle, spend_colorless, spend_named,
        },
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        state::{
            game_object::{PlayerId, Target},
            mana::{Color, Mana, ManaRestriction},
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&[
        name,
        "Llanowar Elves",
        "Sol Ring",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let elves = move_from_library(&mut s, 0, "Llanowar Elves", ZoneType::Graveyard);
    let other = move_from_library(&mut s, 0, second_target, ZoneType::Graveyard);
    for excluded in ["Forest", "Lightning Bolt", excluded] {
        move_from_library(&mut s, 0, excluded, ZoneType::Graveyard);
    }
    move_from_library(&mut s, 1, "Llanowar Elves", ZoneType::Graveyard);
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    s.set_player_mana_pool(1, "R");
    s.set_player_mana_pool(0, mana);
    s.game_mut().state.players[0].mana_pool.add(
        &Mana::restricted_to(ManaRestriction::spell(["Cleric"]), [0, 0, 0, 0, 1, 0]),
        None,
    );

    let card = cast(&mut s, name);
    let kicker = s.snapshot();
    command(&mut s, |a| matches!(a, Action::Decline { .. }));
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 2);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());

    s.restore(&kicker);
    command(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_named(&mut s, |label| label.contains("{G}"));
    spend_colorless(&mut s);
    let spent = top_spell(&s).spent.clone();
    assert_eq!(spent.total(), Mana::parse(mana).total());
    assert_eq!(spent.amounts()[Color::Green as usize], 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let targets = offered_targets(&s);
    assert_eq!(targets.len(), 2);
    let source = permanent_of(&s, card).unwrap();
    let entry = s.game().state.permanents[source]
        .as_ref()
        .unwrap()
        .spell_entry
        .as_deref()
        .unwrap();
    assert!(entry.kicked);
    assert_eq!(entry.payment.as_ref(), Some(&spent));
    let chooser = Observation::for_player(s.game(), PlayerId(0));
    assert!(chooser.continuation.iter().any(|frame| frame.kicked));
    let targeting = s.snapshot();
    for (chosen, stays) in [(elves, other), (other, elves)] {
        s.restore(&targeting);
        let target = Target::GraveyardCard(chosen);
        assert!(targets.contains(&target));
        command(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: t, .. } if *t == target),
        );
        s.pass_priority();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(source)));
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, chosen), Some(ZoneType::Graveyard));
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            assert_eq!(obs.stack_objects.len(), 1);
            assert!(obs.stack_objects[0].kicked);
            assert!(obs.continuation[0].kicked);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, chosen), Some(ZoneType::Battlefield));
        assert_eq!(zone_of(&s, stays), Some(ZoneType::Graveyard));
    }

    // Blink the kicked incarnation while its original trigger waits.
    s.restore(&targeting);
    command(
        &mut s,
        |a| matches!(a, Action::ChooseTarget {target: Target::GraveyardCard(id), ..} if *id == elves),
    );
    let exile = move_card(&mut s, card, ZoneType::Exile);
    let returned = move_card(&mut s, exile, ZoneType::Battlefield);
    let id = permanent_of(&s, returned).unwrap();
    assert!(s.game().state.permanents[id]
        .as_ref()
        .unwrap()
        .spell_entry
        .is_none());
    assert!(s.game().state.pending_triggers.is_empty());
    settle(&mut s);
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, other), Some(ZoneType::Graveyard));
}

/// The objects in both graveyards after a mass return resolves, followed to
/// their current appearances.
pub struct GraveyardReturn {
    pub momo: ObjectId,
    pub sailor: ObjectId,
    pub drake: ObjectId,
    pub bolt: ObjectId,
    pub their_sailor: ObjectId,
}

/// Cast `spell` over two graveyards: the caster's Momo, Spectral Sailor
/// (mana value 1, flying), Wind Drake (mana value 3, flying) and Lightning
/// Bolt, and the opponent's Spectral Sailor. Momo triggers once for each
/// other flier entering under its controller's control together with it.
pub fn return_from_two_graveyards(spell: &str) -> (Scenario, GraveyardReturn) {
    use crate::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::now,
        play::{cast, settle, spend_colorless},
    };
    let mut s = five_color_setup(&[
        spell,
        "Momo, Friendly Flier",
        "Spectral Sailor",
        "Wind Drake",
        "Lightning Bolt",
    ]);
    let momo = plant_in_graveyard(&mut s, 0, "Momo, Friendly Flier");
    let sailor = plant_in_graveyard(&mut s, 0, "Spectral Sailor");
    let drake = plant_in_graveyard(&mut s, 0, "Wind Drake");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let their_sailor = plant_in_graveyard(&mut s, 1, "Spectral Sailor");
    cast(&mut s, spell);
    spend_colorless(&mut s);
    settle(&mut s);
    let moved = GraveyardReturn {
        momo: now(&s, momo),
        sailor: now(&s, sailor),
        drake: now(&s, drake),
        bolt: now(&s, bolt),
        their_sailor: now(&s, their_sailor),
    };
    (s, moved)
}

/// Check that each prepared source creates its own castable inset in exile.
pub fn cast_prepared_insets(cards: &[(&str, &str)]) {
    use crate::{
        game::{enter_battlefield, five_color_setup, plant_in_graveyard},
        play::{cast_card, castable, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    for &(source, spell) in cards {
        let mut s = five_color_setup(&[source, "Gray Ogre", "Jungle Hollow"]);
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Jungle Hollow");
        enter_battlefield(&mut s, source);
        settle(&mut s);
        let copy = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .iter()
            .find(|id| s.game().state[**id].name == spell)
            .copied()
            .expect(source);
        assert!(
            castable(&mut s, copy),
            "{source}: {spell} should be castable"
        );
        let life = s.life(0);
        let opponent_life = s.life(1);
        let hand = s.zone_size(0, ZoneType::Hand);
        let library = s.zone_size(0, ZoneType::Library);
        cast_card(&mut s, copy);
        settle(&mut s);
        match spell {
            "Seed Suture" | "Have a Bite" => s.assert_life(0, life + 1),
            "Vicious Verse" => s.assert_life(1, opponent_life - 1),
            "Vibrant Idea" => s.assert_zone_size(0, ZoneType::Hand, hand + 2),
            "Rejoinder" | "Raise Dead" => s.assert_zone_size(0, ZoneType::Hand, hand + 1),
            "Omit Variables" => s.assert_zone_size(0, ZoneType::Library, library - 3),
            "Bind to Life" => s.assert_zone_size(0, ZoneType::Library, library - 7),
            "Careful Study" => {
                s.assert_zone_size(0, ZoneType::Library, library - 2);
                s.assert_zone_size(0, ZoneType::Hand, hand);
            }
            "Rocket Volley" => assert!(s
                .battlefield_permanents_named(0, "Jungle Hollow")
                .is_empty()),
            "Aqueous Aria" | "Craft with Pride" | "Soul Tether" | "Peer Review"
            | "Awaken the Ages" => {
                let (token, count) = match spell {
                    "Aqueous Aria" => ("Elemental Token", 1),
                    "Craft with Pride" => ("Treasure Token", 1),
                    "Soul Tether" => ("Heartwood Token", 1),
                    "Peer Review" => ("Cadet", 1),
                    _ => ("Spirit Token", 2),
                };
                assert_eq!(
                    s.battlefield_permanents_named(0, token).len(),
                    count,
                    "{spell}"
                );
            }
            _ => {}
        }
        assert!(
            !s.game()
                .state
                .zones
                .zone_objects(ZoneType::Exile, PlayerId(0))
                .contains(copy),
            "{source} retained its spent copy"
        );
    }
}

/// Check raid in both viewers' observations and encoded rows.
pub fn assert_raid(s: &Scenario, attacker: Option<usize>) {
    use managym::{
        agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::player::ATTACKED, observation_rows::InputRows,
        },
        state::game_object::PlayerId,
    };
    for viewer in 0..2 {
        let obs = Observation::for_player(s.game(), PlayerId(viewer));
        let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
        assert_eq!(
            encoded.row("agent_player", 0)[ATTACKED],
            f32::from(attacker == Some(viewer))
        );
        assert_eq!(
            encoded.row("opponent_player", 0)[ATTACKED],
            f32::from(attacker == Some(1 - viewer))
        );
        assert_eq!(obs.agent.turn_history.attacked, attacker == Some(viewer));
        assert_eq!(
            obs.opponent.turn_history.attacked,
            attacker == Some(1 - viewer)
        );
    }
}

/// The source of each "can't block" restriction Academy shows on `id`
/// (`None` for the creature's own), as viewer 0 sees it.
pub fn cant_block_sources(s: &Scenario, id: PermanentId) -> Vec<Option<String>> {
    use managym::experience::PermanentRestriction;
    let key = s.game().state.permanents[id].as_ref().unwrap().id.0;
    s.game()
        .permanent_details(managym::state::game_object::PlayerId(0))[&key]
        .restrictions
        .iter()
        .filter(|view| view.kind == PermanentRestriction::CantBlock)
        .map(|view| view.source.clone())
        .collect()
}

/// Player 0 attacks with `attacker`; walk player 1's block declaration and
/// return each asked blocker with the attackers it was offered.
pub fn blocks_against(
    s: &mut Scenario,
    attacker: PermanentId,
) -> Vec<(PermanentId, Vec<PermanentId>)> {
    use managym::flow::turn::StepKind;
    crate::game::clear_summoning_sickness(s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::play::attack_with(s, attacker);
    walk_block_declaration(s)
}

/// Both printed names can be chosen. Only the main name has a card definition.
pub fn assert_nameable_inset(card: &str, inset: &str) {
    let names = managym::cards::content_pack::default_content_pack().name_candidates();
    let definition = |name: &str| {
        names
            .iter()
            .find(|row| row.name == name)
            .unwrap_or_else(|| panic!("missing name candidate {name}"))
            .definition
    };
    assert!(definition(card).is_some());
    assert!(definition(inset).is_none());
}

/// Flashback uses an alternative cost, accepts ordinary cost modifiers and
/// replaces any move off the stack, not just the move on resolution.
pub fn flashback_cast_and_departure(name: &str, price: &str, mana_value: u8) {
    use crate::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{now, top_spell, zone_of},
        play::{cast_card, castable, settle},
    };
    use managym::state::{
        game_object::Target, mana::Mana, permission::LeaveStack, player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        name,
        "Thalia, Guardian of Thraben",
        "Archmage of Runes",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let card = move_from_library(&mut s, 0, name, ZoneType::Graveyard);
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(0, price);
    s.set_player_mana_pool(1, "UU");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    assert!(!castable(&mut s, card), "the flashback cost is taxed");
    s.force_permanent_on_battlefield(0, "Archmage of Runes");
    cast_card(&mut s, card);
    let spell = top_spell(&s);
    assert_eq!(spell.cast_from, Some(ZoneType::Graveyard));
    assert_eq!(spell.leave_stack, LeaveStack::Exile);
    assert_eq!(spell.spent.amounts(), Mana::parse(price).mana);
    assert_eq!(
        s.game().state[spell.object].mana_value_with_x(spell.x),
        mana_value
    );

    let mut countered = s.clone();
    // Thalia taxes the opponent's Counterspell too.
    countered.set_player_mana_pool(1, "1UU");
    countered.pass_priority();
    cast_card(&mut countered, counter);
    assert!(countered.choose_target(Target::StackSpell(now(&countered, card))));
    settle(&mut countered);
    assert_eq!(zone_of(&countered, counter), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&countered, card), Some(ZoneType::Exile));

    let mut bounced = s.clone();
    crate::game::move_card(&mut bounced, card, ZoneType::Hand);
    assert_eq!(zone_of(&bounced, card), Some(ZoneType::Exile));

    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

/// A resolving Saga mills a fresh flashback card. The active player gets
/// priority first and can use it immediately, but only at the normal timing.
pub fn flashback_after_mill(instant: &str, sorcery: &str) {
    use crate::{
        game::{five_color_setup, move_from_library, pin_top},
        inspect::{can_cast, top_spell, zone_of},
        play::{cast, cast_card, castable, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Leaves from the Vine", instant, sorcery]);
    s.force_permanent_on_battlefield(0, "Forest");
    let top = pin_top(&mut s, &[instant, sorcery, "Island"]);
    cast(&mut s, "Leaves from the Vine");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Graveyard));
    assert!(can_cast(&s, top[0]));
    assert!(can_cast(&s, top[1]));
    let mut first_sorcery = s.clone();
    cast_card(&mut first_sorcery, top[1]);
    settle(&mut first_sorcery);
    assert_eq!(zone_of(&first_sorcery, top[1]), Some(ZoneType::Exile));
    cast_card(&mut s, top[0]);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Graveyard));
    assert!(!can_cast(&s, top[1]), "sorcery still needs an empty stack");
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));

    s.advance_to_active_step(1, StepKind::Main);
    let instant = move_from_library(&mut s, 0, instant, ZoneType::Graveyard);
    s.pass_priority();
    s.set_player_mana_pool(0, "12BBRGU");
    assert!(castable(&mut s, instant));
    assert!(
        !can_cast(&s, top[1]),
        "sorcery still needs your own main phase"
    );
}

/// A Food's subtype belongs to its artifact half. Either an artifact card
/// or a token can pay a Food sacrifice, but the token cannot pay twice.
pub fn food_subtype_and_sacrifice(s: &mut Scenario) {
    use crate::{
        game::{move_to_hand, until_end_of_turn},
        inspect::{can_activate, offered_targets, permanent_named, zone_of},
        play::{activate, cast_card, castable, pay_rest, select_card, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{effect::Modification, game_object::Target, zone::ZoneType},
    };

    let token = permanent_named(s, "Food Token");
    let cookie = s.force_permanent_on_battlefield(0, "Solemn Simulacrum");
    until_end_of_turn(s, cookie, Modification::AddSubtypes(vec!["Food".into()]));
    for food in [token, cookie] {
        let view = s.game().characteristics(food);
        assert!(view.types.is_artifact() && view.has_subtype("Food"));
        assert!(!view
            .creature_types
            .listed()
            .iter()
            .any(|name| name == "Food"));
    }
    let prey = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_to_hand(s, "Feed the Cycle");

    let mut ate = s.clone();
    // With only one black mana, the spell needs a Food. Eating the only
    // Food spends it before the player can try to forage with it.
    let cookie_card = crate::inspect::card_of(&ate, cookie);
    crate::game::move_card(&mut ate, cookie_card, ZoneType::Exile);
    ate.set_player_mana_pool(0, "3B");
    assert!(castable(&mut ate, spell));
    activate(&mut ate, token, 0);
    spend_colorless(&mut ate);
    assert!(!can_activate(&ate, token));
    assert!(!castable(&mut ate, spell));
    settle(&mut ate);
    ate.assert_life(0, 23);

    s.set_player_mana_pool(0, "1B");
    cast_card(s, spell);
    // Choose forage if the payment mode still needs to be specified.
    if s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { .. }))
    {
        crate::play::choose_mode(s, 0);
    }
    assert!(offered_targets(s).contains(&Target::Permanent(prey)));
    assert!(s.choose_target(Target::Permanent(prey)));
    let cookie_card = crate::inspect::card_of(s, cookie);
    select_card(s, cookie_card);
    pay_rest(s);
    settle(s);
    assert_eq!(zone_of(s, cookie_card), Some(ZoneType::Graveyard));
    assert!(crate::inspect::permanent_of(s, crate::inspect::card_of(s, token)).is_some());
}

/// Exercise a pair of landfall triggers, one of which targets a creature.
pub fn landfall_entry_and_trigger_order(sources: [&str; 2], target_seat: usize) {
    use crate::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{card_of, library_card},
        play::{activate, pass_until, play_land, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::CardType, effect::Modification, game_object::Target, stack_object::StackObject,
        },
    };
    let mut s = five_color_setup(&[sources[0], sources[1], "Evolving Wilds", "Gray Ogre"]);
    let objects = sources.map(|name| {
        let source = s.force_permanent_on_battlefield(0, name);
        card_of(&s, source)
    });
    let target = s.force_permanent_on_battlefield(target_seat, "Gray Ogre");
    let old_permanent = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        old_permanent,
        Modification::AddTypes(vec![CardType::Land]),
    );
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());

    let check_order = |s: &mut Scenario, order| {
        assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
        s.step_action(order);
        assert!(s.choose_target(Target::Permanent(target)));
        let [StackObject::TriggeredAbility(bottom), StackObject::TriggeredAbility(top)] =
            &s.game().state.stack_objects[..]
        else {
            panic!("both landfall triggers must be stacked");
        };
        let pair = [
            bottom.source_object().unwrap(),
            top.source_object().unwrap(),
        ];
        resolve_top(s);
        let [StackObject::TriggeredAbility(remaining)] = &s.game().state.stack_objects[..] else {
            panic!("only the landfall trigger put on first remains");
        };
        assert_eq!(remaining.source_object(), Some(pair[0]));
        pair
    };
    let check_both_orders = |s: &mut Scenario| {
        let alternate = check_order(&mut s.clone(), 1);
        let chosen = check_order(s, 0);
        assert!(chosen == objects || chosen == [objects[1], objects[0]]);
        assert_eq!(alternate, [chosen[1], chosen[0]]);
        settle(s);
    };
    let wilds = play_land(&mut s, "Evolving Wilds");
    check_both_orders(&mut s);
    activate(&mut s, wilds, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let forest = library_card(&s, 0, "Forest");
    select_card(&mut s, forest);
    check_both_orders(&mut s);
}

/// A "exile until this leaves" enchantment gives an exiled Aura back attached to
/// a host its owner chooses without targeting, or leaves it exiled (CR 303.4f-g).
pub fn assert_linked_exiled_aura_return(name: &str) {
    use crate::{
        game::{five_color_setup, move_card, until_end_of_turn},
        inspect::{card_of, offered_targets, permanent, permanent_of, zone_of},
        play::{cast, enter_until_target, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            game_object::{AttachmentTarget, PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&[name, "Pacifism", "Gray Ogre", "Hill Giant", "Disenchant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let aura = s.force_permanent_on_battlefield(1, "Pacifism");
    let card = card_of(&s, aura);
    s.game_mut().state.permanents[aura]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(card_of(&s, giant)));
    let light = enter_until_target(&mut s, name);
    assert!(s.choose_target(Target::Permanent(aura)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    let light = permanent_of(&s, light).unwrap();
    for legal_hosts in [false, true] {
        let mut branch = s.clone();
        if legal_hosts {
            until_end_of_turn(
                &mut branch,
                ogre,
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            );
        } else {
            for creature in [ogre, giant] {
                let card = card_of(&branch, creature);
                move_card(&mut branch, card, ZoneType::Exile);
            }
        }
        branch.set_player_mana_pool(0, "1W");
        cast(&mut branch, "Disenchant");
        assert!(branch.choose_target(Target::Permanent(light)));
        if legal_hosts {
            pass_until(&mut branch, ActionSpaceKind::ChooseTarget);
            assert_eq!(branch.action_space().player, Some(PlayerId(1)));
            let hosts = offered_targets(&branch);
            assert_eq!(hosts.len(), 2);
            assert!(hosts.contains(&Target::Permanent(giant)));
            assert!(!hosts.contains(&Target::Permanent(land)));
            assert!(branch.choose_target(Target::Permanent(ogre)));
            settle(&mut branch);
            let back = permanent_of(&branch, card).unwrap();
            assert_eq!(
                permanent(&branch, back).attached_object(),
                branch.game().permanent_object(ogre)
            );
        } else {
            settle(&mut branch);
            assert_eq!(zone_of(&branch, card), Some(ZoneType::Exile));
        }
    }
}

/// A linked-exile enchantment ("exile target ... until this leaves") binds its
/// target count and both appearances; `may_decline` marks the optional "you
/// may" form that still triggers with no target and offers Decline, and
/// `life_gain` is the life gained on resolution.
pub fn assert_linked_exile_departure(name: &str, may_decline: bool, life_gain: i32) {
    use crate::{
        game::{enter_battlefield, five_color_setup, move_card},
        inspect::{card_of, zone_of},
        play::{command, settle, stack_departures},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&[name, "Gray Ogre"]);
    let empty_board = s.snapshot();
    enter_battlefield(&mut s, name);
    stack_departures(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), usize::from(may_decline));
    settle(&mut s);
    s.assert_life(0, 20 + life_gain);
    s.restore(&empty_board);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let target = card_of(&s, ogre);
    let enchantment = enter_battlefield(&mut s, name);
    let source = card_of(&s, enchantment);
    if s.action_space().kind != ActionSpaceKind::ChooseTarget {
        s.pass_priority();
    }
    let choosing = s.snapshot();
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::Decline { .. })),
        may_decline
    );
    if may_decline {
        command(&mut s, |a| matches!(a, Action::Decline { .. }));
        settle(&mut s);
        s.assert_life(0, 20 + life_gain);
        assert_eq!(zone_of(&s, target), Some(ZoneType::Battlefield));
        s.restore(&choosing);
    }
    command(
        &mut s,
        |a| matches!(a, Action::ChooseTarget {target: Target::Permanent(id), ..} if *id == ogre),
    );
    let stacked = s.snapshot();
    move_card(&mut s, source, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Battlefield));
    s.restore(&stacked);
    move_card(&mut s, target, ZoneType::Hand);
    settle(&mut s);
    s.assert_life(0, 20);
    s.restore(&stacked);
    settle(&mut s);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Exile));
    let exiled = s.snapshot();
    move_card(&mut s, source, ZoneType::Hand);
    assert_eq!(zone_of(&s, target), Some(ZoneType::Battlefield));
    s.restore(&exiled);
    move_card(&mut s, target, ZoneType::Hand);
    let later = move_card(&mut s, target, ZoneType::Exile);
    move_card(&mut s, source, ZoneType::Hand);
    assert_eq!(s.game().state.zones.zone_of(later), Some(ZoneType::Exile));
}

/// CR 707.2, 707.5, 707.9. A creature-copy effect uses copiable values
/// and runs the copy's own entry abilities, not the donor's old decisions.
pub fn check_creature_token_copy(source: &str, haste: bool) {
    use crate::{
        game::{five_color_setup, set_counters, until_end_of_turn},
        inspect::{
            card_of, counters_of, hand, observed, permanent, permanent_of, tapped, top_spell,
        },
        play::{
            activate, cast, cast_clone_as, choose, choose_entry_value, choose_mode, resolve_top,
            settle,
        },
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            card::{CardType, Keyword},
            effect::Modification,
            game_object::{AttachmentTarget, ObjectKind, PlayerId, Target},
            mana::Color,
            permanent::CounterKind,
            player::ManaPayment,
            stack_object::StackObject,
        },
    };

    let setup = |cards: &[&str]| {
        let mut names = vec![source];
        names.extend_from_slice(cards);
        let mut s = five_color_setup(&names);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s
    };
    let resolve_copy = |s: &mut Scenario, donor| {
        if source == "Chandra, Flameshaper" {
            let chandra = s.force_permanent_on_battlefield(0, source);
            activate(s, chandra, 1);
        } else {
            s.set_player_mana_pool(0, "9UUR");
            cast(s, source);
            if source == "Sublime Epiphany" {
                choose_mode(s, 3);
                choose(s, |action| matches!(action, Action::Decline { .. }));
            } else if source == "Rite of Replication" {
                choose(s, |action| matches!(action, Action::Decline { .. }));
            }
        }
        assert!(s.choose_target(Target::Permanent(donor)));
        resolve_top(s);
    };
    let copy_of = |s: &Scenario, name, donor| {
        let ids = s.battlefield_permanents_named(0, name);
        let id = ids
            .into_iter()
            .find(|id| *id != donor)
            .expect("created copy");
        assert_eq!(s.game().state[card_of(s, id)].kind(), ObjectKind::Token);
        assert_eq!(
            s.game().characteristics(id).keywords.has(Keyword::Haste),
            haste
        );
        id
    };

    let mut s = setup(&[
        "Wildwood Scourge",
        "Anthem of Champions",
        "Pacifism",
        "Trusty Boomerang",
    ]);
    s.force_permanent_on_battlefield(0, "Anthem of Champions");
    s.set_player_mana_pool(0, "4G");
    let scourge = cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 4);
    assert_eq!(top_spell(&s).x, 4);
    settle(&mut s);
    let donor = permanent_of(&s, scourge).unwrap();
    assert_eq!(counters_of(&s, donor, CounterKind::PlusOnePlusOne), 4);
    let attachments = ["Pacifism", "Trusty Boomerang"].map(|name| {
        let id = s.force_permanent_on_battlefield(0, name);
        let donor = card_of(&s, donor);
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(donor));
        id
    });
    s.game_mut().state.permanents[donor]
        .as_mut()
        .unwrap()
        .tapped = true;
    set_counters(&mut s, donor, CounterKind::Charge, 3);
    until_end_of_turn(&mut s, donor, Modification::AddTypes(vec![CardType::Land]));
    until_end_of_turn(&mut s, donor, Modification::SetColors([Color::Blue].into()));
    until_end_of_turn(&mut s, donor, Modification::pump(5, 5));
    assert!(s.game().characteristics(donor).types.is_land());
    assert_eq!(s.game().characteristics(donor).pt(), (10, 10));

    resolve_copy(&mut s, donor);
    let copy = copy_of(&s, "Wildwood Scourge", donor);
    let values = s.game().characteristics(copy);
    assert!(!values.types.is_land());
    assert_eq!(values.colors, [Color::Green].into());
    assert_eq!(
        values.pt(),
        (1, 1),
        "only Anthem contributes to the copy's P/T"
    );
    assert_eq!(observed(&s, copy).mana_value(), 1, "permanent's X is zero");
    assert!(!tapped(&s, copy));
    for kind in [CounterKind::PlusOnePlusOne, CounterKind::Charge] {
        assert_eq!(counters_of(&s, copy, kind), 0);
    }
    for attachment in attachments {
        assert_eq!(
            permanent(&s, attachment).attached_to,
            Some(AttachmentTarget::Permanent(card_of(&s, donor)))
        );
    }

    let mut s = setup(&["Adaptive Automaton"]);
    let original = cast(&mut s, "Adaptive Automaton");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let donor = permanent_of(&s, original).unwrap();
    resolve_copy(&mut s, donor);
    assert_eq!(
        s.battlefield_permanents_named(0, "Adaptive Automaton"),
        [donor]
    );
    choose_entry_value(&mut s, "Goblin");
    let copy = copy_of(&s, "Adaptive Automaton", donor);
    assert!(s.game().characteristics(donor).has_subtype("Elf"));
    assert!(s.game().characteristics(copy).has_subtype("Goblin"));
    assert!(!s.game().characteristics(copy).has_subtype("Elf"));

    let mut s = setup(&["Clone", "Wall of Omens"]);
    let wall = s.force_permanent_on_battlefield(1, "Wall of Omens");
    let clone = cast_clone_as(&mut s, wall);
    let donor = permanent_of(&s, clone).unwrap();
    resolve_copy(&mut s, donor);
    let copy = copy_of(&s, "Wall of Omens", donor);
    assert_eq!(s.game().characteristics(copy).pt(), (0, 4));
    assert!(matches!(
        s.game().state.stack_objects.last(),
        Some(StackObject::TriggeredAbility(trigger)) if trigger.source_object() == Some(card_of(&s, copy))
    ));
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);

    let mut s = setup(&[]);
    let donor = s
        .game_mut()
        .create_token("token.cadet", PlayerId(0))
        .unwrap();
    let original = s.game().characteristics(donor);
    let original_values = (
        original.pt(),
        original.colors.clone(),
        original.subtypes.clone(),
    );
    set_counters(&mut s, donor, CounterKind::PlusOnePlusOne, 1);
    resolve_copy(&mut s, donor);
    let copy = copy_of(&s, "Cadet", donor);
    let values = s.game().characteristics(copy);
    assert_eq!(
        (values.pt(), values.colors.clone(), values.subtypes.clone()),
        original_values
    );
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[copy].is_none(), haste);
    assert!(s.game().state.permanents[donor].is_some());
}

pub fn offers_tap_for_mana(s: &mut Scenario, source: PermanentId) -> bool {
    use managym::agent::action::Action;
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::inspect::has_action(
        s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == source),
    )
}

/// One creature with its own lifelink and a second granted instance gains
/// life only once (CR 702.15f).
pub fn assert_one_lifelink_gain(s: &mut Scenario, attacker: PermanentId, damage: i32) {
    use crate::{game::clear_summoning_sickness, play::attack_with};
    use managym::flow::turn::StepKind;
    clear_summoning_sickness(s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let life = [s.life(0), s.life(1)];
    attack_with(s, attacker);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(0, life[0] + damage);
    s.assert_life(1, life[1] - damage);
}

/// Deal two lifelink damage, either with two unblocked Hawks or with one
/// trampling Soldier assigning one damage each to its blocker and the player.
pub fn lifelink_combat(listeners: &[&str], split_damage: bool) -> Scenario {
    use crate::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, choose_mode, pass_until, play_and_settle},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

    let combat_cards = [
        "Healer's Hawk",
        "Bishop's Soldier",
        "Savannah Lions",
        "Crash Through",
    ];
    let mut s = five_color_setup(&[listeners, &combat_cards].concat());
    for name in listeners {
        s.force_permanent_on_battlefield(0, name);
    }
    let attackers = if split_damage {
        s.force_permanent_on_battlefield(1, "Savannah Lions");
        let soldier = s.force_permanent_on_battlefield(0, "Bishop's Soldier");
        play_and_settle(&mut s, "Crash Through");
        vec![soldier]
    } else {
        vec![
            s.force_permanent_on_battlefield(0, "Healer's Hawk"),
            s.force_permanent_on_battlefield(0, "Healer's Hawk"),
        ]
    };
    for &id in &attackers {
        clear_summoning_sickness(&mut s, id);
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    if split_damage {
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 1);
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s
}

/// Resolve a Counterspell aimed at a known spell, leaving other stack objects pending.
pub fn counter_pending_spell(s: &mut Scenario, spell: ObjectId, caster: usize) {
    use crate::{
        game::force_new_card_in_hand,
        inspect::{now, top_spell, zone_of},
        play::{cast_card, resolve_top},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };
    let counter = force_new_card_in_hand(s, caster, "Counterspell");
    if s.action_space().player != Some(PlayerId(caster)) {
        s.pass_priority();
    }
    cast_card(s, counter);
    let target = Target::StackSpell(now(s, spell));
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(target));
    }
    assert_eq!(top_spell(s).answers.chosen, [target]);
    resolve_top(s);
    assert_eq!(zone_of(s, spell), Some(ZoneType::Graveyard));
}

pub fn resolve_genesis_wave_into(s: &mut Scenario, names: &[&str], x: usize) -> Vec<ObjectId> {
    use crate::{
        game::pin_top,
        play::{cast, choose_mode, pass_until, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};

    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let top = pin_top(s, names);
    cast(s, "Genesis Wave");
    choose_mode(s, x);
    pass_until(s, ActionSpaceKind::LookAndSelect);
    for &card in &top {
        select_card(s, card);
    }
    settle(s);
    top
}

/// Damage becomes lethal after the lord stops boosting the damaged creature.
pub fn lord_departure_makes_marked_damage_lethal(lord: &str, follower: &str) {
    use crate::{
        game::five_color_setup,
        inspect::{card_of, permanent, zone_of},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&[lord, follower, "Burst Lightning", "Unsummon"]);
    let lord = s.force_permanent_on_battlefield(0, lord);
    let follower = s.force_permanent_on_battlefield(0, follower);
    let card = card_of(&s, follower);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Burst Lightning");
    assert!(s.choose_target(Target::Permanent(follower)));
    settle(&mut s);
    assert_eq!(permanent(&s, follower).damage, 2);
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(lord)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}
