use managym_test_support as support;
#[allow(unused_imports)]
use managym_test_support::cards::*;

#[path = "cards/dft.rs"]
mod dft;
#[path = "cards/dgm.rs"]
mod dgm;
#[path = "cards/dis.rs"]
mod dis;
#[path = "cards/dka.rs"]
mod dka;
#[path = "cards/dmc.rs"]
mod dmc;
#[path = "cards/dmu.rs"]
mod dmu;
#[path = "cards/dom.rs"]
mod dom;
#[path = "cards/drk.rs"]
mod drk;
#[path = "cards/dsk.rs"]
mod dsk;
#[path = "cards/dst.rs"]
mod dst;
#[path = "cards/dtk.rs"]
mod dtk;
#[path = "cards/ecl.rs"]
mod ecl;
#[path = "cards/eld.rs"]
mod eld;
#[path = "cards/emn.rs"]
mod emn;
#[path = "cards/eoe.rs"]
mod eoe;
#[path = "cards/eve.rs"]
mod eve;
#[path = "cards/frf.rs"]
mod frf;
#[path = "cards/fut.rs"]
mod fut;
#[path = "cards/gpt.rs"]
mod gpt;
#[path = "cards/grn.rs"]
mod grn;
#[path = "cards/gs1.rs"]
mod gs1;
#[path = "cards/gtc.rs"]
mod gtc;

fn resolve_genesis_wave_into(s: &mut support::game::Scenario, names: &[&str], x: usize) {
    use managym::{agent::action::ActionSpaceKind, state::player::ManaPayment};
    use support::{
        game::pin_top,
        play::{cast, choose_mode, pass_until, select_card, settle},
    };

    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let top = pin_top(s, names);
    cast(s, "Genesis Wave");
    choose_mode(s, x);
    pass_until(s, ActionSpaceKind::LookAndSelect);
    for card in top {
        select_card(s, card);
    }
    settle(s);
}
