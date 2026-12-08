#[path = "../../../src/m10.rs"]
mod m10;
#[path = "../../../src/m11.rs"]
mod m11;
#[path = "../../../src/m12.rs"]
mod m12;
#[path = "../../../src/m13.rs"]
mod m13;
#[path = "../../../src/m14.rs"]
mod m14;
#[path = "../../../src/m15.rs"]
mod m15;
#[path = "../../../src/m19.rs"]
mod m19;
#[path = "../../../src/m20.rs"]
mod m20;
#[path = "../../../src/m21.rs"]
mod m21;
#[path = "../../../src/m3c.rs"]
mod m3c;
#[path = "../../../src/mbs.rs"]
mod mbs;
#[path = "../../../src/mh1.rs"]
mod mh1;
#[path = "../../../src/mh2.rs"]
mod mh2;
#[path = "../../../src/mh3.rs"]
mod mh3;
#[path = "../../../src/mid.rs"]
mod mid;
#[path = "../../../src/mir.rs"]
mod mir;
#[path = "../../../src/mkc.rs"]
mod mkc;
#[path = "../../../src/mkm.rs"]
mod mkm;
#[path = "../../../src/mmq.rs"]
mod mmq;
#[path = "../../../src/mom.rs"]
mod mom;
#[path = "../../../src/mor.rs"]
mod mor;
#[path = "../../../src/mrd.rs"]
mod mrd;
#[path = "../../../src/msh.rs"]
mod msh;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        m10::cards(),
        m11::cards(),
        m12::cards(),
        m13::cards(),
        m14::cards(),
        m15::cards(),
        m19::cards(),
        m20::cards(),
        m21::cards(),
        m3c::cards(),
        mbs::cards(),
        mh1::cards(),
        mh2::cards(),
        mh3::cards(),
        mid::cards(),
        mir::cards(),
        mkc::cards(),
        mkm::cards(),
        mmq::cards(),
        mom::cards(),
        mor::cards(),
        mrd::cards(),
        msh::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
