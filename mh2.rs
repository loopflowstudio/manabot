
#[test]
fn power_depot_restricts_mana_and_moves_its_counters_as_a_land() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, permanent_named},
        play::{cast, play_land, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = five_color_setup(&["Power Depot", "Stone Rain", "Ornithopter"]);
    let thopter = s.force_permanent_on_battlefield(0, "Ornithopter");
    play_land(&mut s, "Power Depot");
    settle(&mut s);
    let depot = permanent_named(&s, "Power Depot");
    assert_eq!(counters_of(&s, depot, CounterKind::PlusOnePlusOne), 1);
    let view = s.game().characteristics(depot);
    assert!(view.activated_abilities[1]
        .mana_choices()
        .unwrap()
        .iter()
        .all(|mana| {
            let (class, _) = mana.amounts_by_class().next().unwrap();
            class.unwrap().restriction.as_ref().unwrap().describe()
                == "artifact spells or abilities of artifacts"
        }));
    drop(view);
    // Counters moved by the dies trigger are those it last had (CR 603.10a).
    set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "RRR");
    cast(&mut s, "Stone Rain");
    assert!(s.choose_target(Target::Permanent(depot)));
    settle(&mut s);
    assert!(s.choose_target(Target::Permanent(thopter)));
    settle(&mut s);
    assert_eq!(counters_of(&s, thopter, CounterKind::PlusOnePlusOne), 3);
}

#[test]
fn power_depot_restricts_mana_and_moves_its_counters_as_a_land() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, permanent_named},
        play::{cast, play_land, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = five_color_setup(&["Power Depot", "Stone Rain", "Ornithopter"]);
    let thopter = s.force_permanent_on_battlefield(0, "Ornithopter");
    play_land(&mut s, "Power Depot");
    settle(&mut s);
    let depot = permanent_named(&s, "Power Depot");
    assert_eq!(counters_of(&s, depot, CounterKind::PlusOnePlusOne), 1);
    let view = s.game().characteristics(depot);
    assert!(view.activated_abilities[1]
        .mana_choices()
        .unwrap()
        .iter()
        .all(|mana| {
            let (class, _) = mana.amounts_by_class().next().unwrap();
            class.unwrap().restriction.as_ref().unwrap().describe()
                == "artifact spells or abilities of artifacts"
        }));
    drop(view);
    // Counters moved by the dies trigger are those it last had (CR 603.10a).
    set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "RRR");
    cast(&mut s, "Stone Rain");
    assert!(s.choose_target(Target::Permanent(depot)));
    settle(&mut s);
    assert!(s.choose_target(Target::Permanent(thopter)));
    settle(&mut s);
    assert_eq!(counters_of(&s, thopter, CounterKind::PlusOnePlusOne), 3);
}

#[test]
fn power_depot_restricts_mana_and_moves_its_counters_as_a_land() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, permanent_named},
        play::{cast, play_land, settle},
    };
    use managym::state::{permanent::CounterKind, target::Target};

    let mut s = five_color_setup(&["Power Depot", "Stone Rain", "Ornithopter"]);
    let thopter = s.force_permanent_on_battlefield(0, "Ornithopter");
    play_land(&mut s, "Power Depot");
    settle(&mut s);
    let depot = permanent_named(&s, "Power Depot");
    assert_eq!(counters_of(&s, depot, CounterKind::PlusOnePlusOne), 1);
    let view = s.game().characteristics(depot);
    assert!(view.activated_abilities[1]
        .mana_choices()
        .unwrap()
        .iter()
        .all(|mana| {
            let (class, _) = mana.amounts_by_class().next().unwrap();
            class.unwrap().restriction.as_ref().unwrap().describe()
                == "artifact spells or abilities of artifacts"
        }));
    drop(view);
    // Counters moved by the dies trigger are those it last had (CR 603.10a).
    set_counters(&mut s, depot, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "RRR");
    cast(&mut s, "Stone Rain");
    assert!(s.choose_target(Target::Permanent(depot)));
    settle(&mut s);
    assert!(s.choose_target(Target::Permanent(thopter)));
    settle(&mut s);
    assert_eq!(counters_of(&s, thopter, CounterKind::PlusOnePlusOne), 3);
}
