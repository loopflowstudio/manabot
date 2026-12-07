#[path = "../../../src/aer.rs"]
mod aer;
#[path = "../../../src/afr.rs"]
mod afr;
#[path = "../../../src/akh.rs"]
mod akh;
#[path = "../../../src/ala.rs"]
mod ala;
#[path = "../../../src/all.rs"]
mod all;
#[path = "../../../src/apc.rs"]
mod apc;
#[path = "../../../src/arb.rs"]
mod arb;
#[path = "../../../src/atq.rs"]
mod atq;
#[path = "../../../src/avr.rs"]
mod avr;
#[path = "../../../src/bfz.rs"]
mod bfz;
#[path = "../../../src/blb.rs"]
mod blb;
#[path = "../../../src/bng.rs"]
mod bng;
#[path = "../../../src/bok.rs"]
mod bok;
#[path = "../../../src/bro.rs"]
mod bro;
#[path = "../../../src/c13.rs"]
mod c13;
#[path = "../../../src/c14.rs"]
mod c14;
#[path = "../../../src/c15.rs"]
mod c15;
#[path = "../../../src/c16.rs"]
mod c16;
#[path = "../../../src/c17.rs"]
mod c17;
#[path = "../../../src/c19.rs"]
mod c19;
#[path = "../../../src/chk.rs"]
mod chk;
#[path = "../../../src/clb.rs"]
mod clb;
#[path = "../../../src/cmd.rs"]
mod cmd;
#[path = "../../../src/cmr.rs"]
mod cmr;
#[path = "../../../src/con.rs"]
mod con;
#[path = "../../../src/csp.rs"]
mod csp;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        aer::cards(),
        afr::cards(),
        akh::cards(),
        ala::cards(),
        all::cards(),
        apc::cards(),
        arb::cards(),
        atq::cards(),
        avr::cards(),
        bfz::cards(),
        blb::cards(),
        bng::cards(),
        bok::cards(),
        bro::cards(),
        c13::cards(),
        c14::cards(),
        c15::cards(),
        c16::cards(),
        c17::cards(),
        c19::cards(),
        chk::cards(),
        clb::cards(),
        cmd::cards(),
        cmr::cards(),
        con::cards(),
        csp::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
