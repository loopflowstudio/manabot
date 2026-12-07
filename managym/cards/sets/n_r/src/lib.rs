#[path = "../../../src/ncc.rs"]
mod ncc;
#[path = "../../../src/nec.rs"]
mod nec;
#[path = "../../../src/neo.rs"]
mod neo;
#[path = "../../../src/ody.rs"]
mod ody;
#[path = "../../../src/ogw.rs"]
mod ogw;
#[path = "../../../src/one.rs"]
mod one;
#[path = "../../../src/ons.rs"]
mod ons;
#[path = "../../../src/ori.rs"]
mod ori;
#[path = "../../../src/p02.rs"]
mod p02;
#[path = "../../../src/pcy.rs"]
mod pcy;
#[path = "../../../src/pjou.rs"]
mod pjou;
#[path = "../../../src/pls.rs"]
mod pls;
#[path = "../../../src/pm15.rs"]
mod pm15;
#[path = "../../../src/por.rs"]
mod por;
#[path = "../../../src/prtr.rs"]
mod prtr;
#[path = "../../../src/psal.rs"]
mod psal;
#[path = "../../../src/psnc.rs"]
mod psnc;
#[path = "../../../src/ptk.rs"]
mod ptk;
#[path = "../../../src/rav.rs"]
mod rav;
#[path = "../../../src/rix.rs"]
mod rix;
#[path = "../../../src/rna.rs"]
mod rna;
#[path = "../../../src/roe.rs"]
mod roe;
#[path = "../../../src/rtr.rs"]
mod rtr;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        ncc::cards(),
        nec::cards(),
        neo::cards(),
        ody::cards(),
        ogw::cards(),
        one::cards(),
        ons::cards(),
        ori::cards(),
        p02::cards(),
        pcy::cards(),
        pjou::cards(),
        pls::cards(),
        pm15::cards(),
        por::cards(),
        prtr::cards(),
        psal::cards(),
        psnc::cards(),
        ptk::cards(),
        rav::cards(),
        rix::cards(),
        rna::cards(),
        roe::cards(),
        rtr::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
