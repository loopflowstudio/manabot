#[path = "../../../src/s99.rs"]
mod s99;
#[path = "../../../src/scg.rs"]
mod scg;
#[path = "../../../src/shm.rs"]
mod shm;
#[path = "../../../src/snc.rs"]
mod snc;
#[path = "../../../src/soi.rs"]
mod soi;
#[path = "../../../src/sok.rs"]
mod sok;
#[path = "../../../src/som.rs"]
mod som;
#[path = "../../../src/spm.rs"]
mod spm;
#[path = "../../../src/sth.rs"]
mod sth;
#[path = "../../../src/stx.rs"]
mod stx;
#[path = "../../../src/thb.rs"]
mod thb;
#[path = "../../../src/ths.rs"]
mod ths;
#[path = "../../../src/tmp.rs"]
mod tmp;
#[path = "../../../src/tmt.rs"]
mod tmt;
#[path = "../../../src/tsp.rs"]
mod tsp;
#[path = "../../../src/uds.rs"]
mod uds;
#[path = "../../../src/ulg.rs"]
mod ulg;
#[path = "../../../src/usg.rs"]
mod usg;
#[path = "../../../src/vis.rs"]
mod vis;
#[path = "../../../src/voc.rs"]
mod voc;
#[path = "../../../src/war.rs"]
mod war;
#[path = "../../../src/who.rs"]
mod who;
#[path = "../../../src/woe.rs"]
mod woe;
#[path = "../../../src/wth.rs"]
mod wth;
#[path = "../../../src/wwk.rs"]
mod wwk;
#[path = "../../../src/xln.rs"]
mod xln;
#[path = "../../../src/zen.rs"]
mod zen;
#[path = "../../../src/znr.rs"]
mod znr;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    [
        s99::cards(),
        scg::cards(),
        shm::cards(),
        snc::cards(),
        soi::cards(),
        sok::cards(),
        som::cards(),
        spm::cards(),
        sth::cards(),
        stx::cards(),
        thb::cards(),
        ths::cards(),
        tmp::cards(),
        tmt::cards(),
        tsp::cards(),
        uds::cards(),
        ulg::cards(),
        usg::cards(),
        vis::cards(),
        voc::cards(),
        war::cards(),
        who::cards(),
        woe::cards(),
        wth::cards(),
        wwk::cards(),
        xln::cards(),
        zen::cards(),
        znr::cards(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
