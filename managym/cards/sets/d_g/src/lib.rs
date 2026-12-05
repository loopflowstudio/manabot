#[path = "../../../src/dft.rs"]
mod dft;
#[path = "../../../src/dgm.rs"]
mod dgm;
#[path = "../../../src/dis.rs"]
mod dis;
#[path = "../../../src/dka.rs"]
mod dka;
#[path = "../../../src/dmc.rs"]
mod dmc;
#[path = "../../../src/dmu.rs"]
mod dmu;
#[path = "../../../src/dom.rs"]
mod dom;
#[path = "../../../src/drk.rs"]
mod drk;
#[path = "../../../src/dsk.rs"]
mod dsk;
#[path = "../../../src/dst.rs"]
mod dst;
#[path = "../../../src/dtk.rs"]
mod dtk;
#[path = "../../../src/ecl.rs"]
mod ecl;
#[path = "../../../src/eld.rs"]
mod eld;
#[path = "../../../src/emn.rs"]
mod emn;
#[path = "../../../src/eoe.rs"]
mod eoe;
#[path = "../../../src/eve.rs"]
mod eve;
#[path = "../../../src/frf.rs"]
mod frf;
#[path = "../../../src/fut.rs"]
mod fut;
#[path = "../../../src/gpt.rs"]
mod gpt;
#[path = "../../../src/grn.rs"]
mod grn;
#[path = "../../../src/gs1.rs"]
mod gs1;
#[path = "../../../src/gtc.rs"]
mod gtc;

pub use emn::chittering_host;
use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        dft::cards(),
        dgm::cards(),
        dis::cards(),
        dka::cards(),
        dmc::cards(),
        dmu::cards(),
        dom::cards(),
        drk::cards(),
        dsk::cards(),
        dst::cards(),
        dtk::cards(),
        ecl::cards(),
        eld::cards(),
        emn::cards(),
        eoe::cards(),
        eve::cards(),
        frf::cards(),
        fut::cards(),
        gpt::cards(),
        grn::cards(),
        gs1::cards(),
        gtc::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
