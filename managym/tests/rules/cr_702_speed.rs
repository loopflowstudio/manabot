use managym::{flow::turn::StepKind, state::game_object::PlayerId};

use crate::support::game::*;

fn speed(s: &Scenario, player: usize) -> u8 {
    s.game().state.players[player].speed
}

/// Attack with a Gray Ogre for 2 against an empty board, as seat 0, with
/// seat 0 at `start` speed; returns the scenario after combat damage.
fn unblocked_attack_at(start: u8, seed: u64) -> Scenario {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Forest", 60)]),
        seed,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    set_speed(&mut s, 0, start);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s
}

/// CR 702.179d — an opponent losing life on your turn raises your speed by 1.
#[test]
fn cr_702_179d_opponent_life_loss_raises_speed_once() {
    let s = unblocked_attack_at(1, 702179);
    assert_eq!(s.life(1), 18);
    assert_eq!(speed(&s, 0), 2);
    assert_eq!(speed(&s, 1), 0, "speed is per player");
}

/// CR 702.179b — a player with no speed has no speed trigger, so life loss
/// leaves them at no speed.
#[test]
fn cr_702_179d_no_speed_means_no_trigger() {
    let s = unblocked_attack_at(0, 702180);
    assert_eq!(s.life(1), 18);
    assert_eq!(speed(&s, 0), 0);
}

/// CR 702.179c — speed never exceeds 4; the trigger's intervening "if" fails
/// at max speed.
#[test]
fn cr_702_179c_speed_caps_at_four() {
    let s = unblocked_attack_at(4, 702181);
    assert_eq!(speed(&s, 0), 4);
}

/// CR 702.179c — setting speed above the cap clamps to 4.
#[test]
fn cr_702_179c_set_speed_clamps() {
    let mut s = Scenario::new(
        deck_of("Mountain", "Gray Ogre"),
        deck(&[("Forest", 60)]),
        702182,
    );
    s.game_mut().set_player_speed(PlayerId(0), 9);
    assert_eq!(speed(&s, 0), 4);
}
