//! Global Series: Jiang Yanggu & Mu Yanling behavior through ordinary combat.

#[test]
fn ancestor_dragon_gains_one_life_per_attacker_once_per_attack_declaration() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::settle,
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};

    for declared in [0, 1, 3] {
        let mut s = five_color_setup(&["Ancestor Dragon", "Gray Ogre"]);
        let dragon = s.force_permanent_on_battlefield(0, "Ancestor Dragon");
        assert!(keywords(&s, dragon).has(Keyword::Flying));
        for _ in 0..3 {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            clear_summoning_sickness(&mut s, ogre);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let before = s.game().state.players[0].life;
        for i in 0..3 {
            if i < declared {
                s.declare_attack();
            } else {
                s.decline_attack();
            }
        }
        settle(&mut s);
        assert_eq!(s.game().state.players[0].life - before, declared as i32);
    }
}
