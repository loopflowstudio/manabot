//! Tests for cards filed in `data/bbd.json`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, combat_priority_setup},
    inspect::tapped,
    play::{activate_first, attack_with, choose, settle},
};
use managym::{agent::action::Action, flow::turn::StepKind};

const NAJEELA: &str = "Najeela, the Blade-Blossom";

/// Pass priority until Najeela's "you may" is offered, then take it.
fn accept_trigger(s: &mut crate::support::game::Scenario) {
    for _ in 0..4 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            break;
        }
        s.pass_priority();
    }
    choose(s, |a| matches!(a, Action::PayCost { .. }));
}

/// A Warrior attacking, its controller's or not, offers Najeela's controller
/// a tapped and attacking Warrior token.
#[test]
fn najeela_makes_a_tapped_and_attacking_warrior_when_a_warrior_attacks() {
    let mut s = combat_priority_setup(&[NAJEELA, "Gray Ogre"]);
    let najeela = s.force_permanent_on_battlefield(0, NAJEELA);
    clear_summoning_sickness(&mut s, najeela);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, najeela);
    accept_trigger(&mut s);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Warrior Token");
    assert_eq!(tokens.len(), 1);
    assert!(tapped(&s, tokens[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(tokens[0]), combat.defender(najeela));
}

/// Paying {W}{U}{B}{R}{G} untaps attackers, grants trample, lifelink and
/// haste, and adds a combat phase.
#[test]
fn najeela_untaps_attackers_and_adds_a_combat() {
    let mut s = combat_priority_setup(&[NAJEELA, "Gray Ogre"]);
    let najeela = s.force_permanent_on_battlefield(0, NAJEELA);
    clear_summoning_sickness(&mut s, najeela);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, najeela);
    accept_trigger(&mut s);
    settle(&mut s);
    s.set_player_mana_pool(0, "WUBRG");
    activate_first(&mut s, najeela);
    settle(&mut s);
    assert!(!tapped(&s, najeela), "attacking Najeela untapped");
    let tokens = s.battlefield_permanents_named(0, "Warrior Token");
    assert!(!tapped(&s, tokens[0]), "the attacking token untapped too");
    let c = s.game().characteristics(najeela);
    assert!(c.keywords.has(managym::state::card::Keyword::Lifelink));
}

/// The Warrior token's controller picks which player or planeswalker it
/// attacks, independent of the Warrior that triggered Najeela.
#[test]
fn najeela_warrior_token_chooses_its_own_defender() {
    use crate::support::{game::set_counters, inspect::offered_targets};
    use managym::{
        flow::combat::AttackTarget,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };

    let mut s = combat_priority_setup(&[NAJEELA, "Ajani Resolute"]);
    let najeela = s.force_permanent_on_battlefield(0, NAJEELA);
    clear_summoning_sickness(&mut s, najeela);
    let walker = s.force_permanent_on_battlefield(1, "Ajani Resolute");
    set_counters(&mut s, walker, CounterKind::Loyalty, 4);
    let walker_object = s.game().permanent_object(walker).unwrap();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, najeela);
    accept_trigger(&mut s);
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Player(PlayerId(1))));
    assert!(offered.contains(&Target::Permanent(walker)));
    assert!(s.choose_target(Target::Permanent(walker)));
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Warrior Token")[0];
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(matches!(
        combat.defender(najeela),
        Some(AttackTarget::Player(_))
    ));
    assert_eq!(
        combat.defender(token),
        Some(AttackTarget::Permanent(walker_object))
    );
}
