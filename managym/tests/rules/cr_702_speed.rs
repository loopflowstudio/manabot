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

/// Cast Lightning Bolt from player 0's library at the opponent's face.
fn bolt_face(s: &mut Scenario) {
    use crate::support::play::{cast, settle, target_opponent};
    s.set_player_mana_pool(0, "R");
    cast(s, "Lightning Bolt");
    target_opponent(s);
    settle(s);
}

/// CR 704.5aa — controlling a permanent with "Start your engines!" sets a
/// speed of 1 at the next state-based check, including when control changes:
/// Act of Treason on the opponent's Gastal Thrillseeker.
#[test]
fn start_your_engines_sets_speed_as_sba_including_control_change() {
    use crate::support::play::{cast, settle};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Act of Treason", "Gastal Thrillseeker"]);
    let thrillseeker = s.force_permanent_on_battlefield(1, "Gastal Thrillseeker");
    assert_eq!(speed(&s, 0), 0);
    cast(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(thrillseeker)));
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[thrillseeker]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(0)
    );
    assert_eq!(speed(&s, 0), 1, "gaining control sets speed 0 -> 1");
}

/// CR 702.179b, 702.179d — speed stays after the permanent leaves, and the
/// inherent trigger raises it once per turn, only on its controller's turn.
#[test]
fn speed_persists_after_leaving_and_increases_once_per_own_turn() {
    use crate::support::play::{enter_and_settle, move_and_settle, settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Lightning Bolt", "Gastal Thrillseeker"]);
    let engine = enter_and_settle(&mut s, "Gastal Thrillseeker");
    // Start your engines! sets speed 1, then its entry damage raises it to 2.
    assert_eq!(speed(&s, 0), 2);
    move_and_settle(&mut s, engine, ZoneType::Graveyard);
    assert_eq!(speed(&s, 0), 2, "speed persists without the permanent");
    bolt_face(&mut s);
    assert_eq!(speed(&s, 0), 2, "once per turn");
    // The opponent's turn: they lose life, but it is not my turn.
    s.advance_to_active_step(1, StepKind::Main);
    settle(&mut s);
    let life = s.life(1);
    enter_and_settle(&mut s, "Gastal Thrillseeker");
    assert_eq!(s.life(1), life - 1, "the opponent really lost life");
    assert_eq!(speed(&s, 0), 2, "only my own turn raises my speed");
    s.advance_to_active_step(0, StepKind::Main);
    bolt_face(&mut s);
    assert_eq!(speed(&s, 0), 3, "a new turn of mine triggers again");
}

/// CR 702.179b — each player tracks their own speed; the opponent losing life
/// on my turn changes only mine.
#[test]
fn players_track_speed_independently() {
    let mut s = five_color_setup(&["Lightning Bolt"]);
    set_speed(&mut s, 0, 2);
    set_speed(&mut s, 1, 3);
    bolt_face(&mut s);
    assert_eq!((speed(&s, 0), speed(&s, 1)), (3, 3));
}

/// CR 702.179d — countering the inherent trigger leaves speed unchanged and
/// the turn's one trigger is spent (CR 603.4's once-per-turn clause).
#[test]
fn countering_the_speed_trigger_leaves_speed_and_spends_the_turn() {
    use crate::support::play::{cast, counter_stacked_ability, settle, target_opponent};
    let mut s = five_color_setup(&["Lightning Bolt", "Gray Ogre"]);
    set_speed(&mut s, 0, 1);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    // Resolve the Bolt only; stop with the speed trigger on the stack.
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    counter_stacked_ability(&mut s);
    settle(&mut s);
    assert_eq!(speed(&s, 0), 1);
    bolt_face(&mut s);
    assert_eq!(speed(&s, 0), 1, "the turn's trigger was already used");
}

/// CR 702.179d — at max speed the trigger does not exist, so nothing is
/// consumed: dropping to 3 the same turn lets a later life loss raise it back.
#[test]
fn max_speed_life_loss_does_not_spend_the_turns_trigger() {
    let mut s = five_color_setup(&["Lightning Bolt"]);
    set_speed(&mut s, 0, 4);
    bolt_face(&mut s);
    assert_eq!(speed(&s, 0), 4);
    set_speed(&mut s, 0, 3);
    bolt_face(&mut s);
    assert_eq!(speed(&s, 0), 4);
}
