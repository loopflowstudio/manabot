#[path = "../../../src/hou.rs"]
mod hou;
#[path = "../../../src/ice.rs"]
mod ice;
#[path = "../../../src/iko.rs"]
mod iko;
#[path = "../../../src/inv.rs"]
mod inv;
#[path = "../../../src/isd.rs"]
mod isd;
#[path = "../../../src/j22.rs"]
mod j22;
#[path = "../../../src/j25.rs"]
mod j25;
#[path = "../../../src/jmp.rs"]
mod jmp;
#[path = "../../../src/jou.rs"]
mod jou;
#[path = "../../../src/khc.rs"]
mod khc;
#[path = "../../../src/khm.rs"]
mod khm;
#[path = "../../../src/kld.rs"]
mod kld;
#[path = "../../../src/ktk.rs"]
mod ktk;
#[path = "../../../src/lci.rs"]
mod lci;
#[path = "../../../src/lea.rs"]
mod lea;
#[path = "../../../src/lrw.rs"]
mod lrw;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        hou::cards(),
        ice::cards(),
        iko::cards(),
        inv::cards(),
        isd::cards(),
        j22::cards(),
        j25::cards(),
        jmp::cards(),
        jou::cards(),
        khc::cards(),
        khm::cards(),
        kld::cards(),
        ktk::cards(),
        lci::cards(),
        lea::cards(),
        lrw::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
