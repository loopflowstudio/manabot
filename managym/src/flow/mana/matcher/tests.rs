use super::*;
use crate::flow::mana::tests::{life_budget, source, tapping_ability};

#[test]
fn floating_progress_matches_colored_hybrid_and_generic_pips() {
    let owe = |cost, pool| unfunded(&ManaCost::parse(cost), &Mana::parse(pool));
    assert_eq!(owe("1R", "R"), ManaCost::parse("1"));
    assert_eq!(owe("1RC", "RR"), ManaCost::parse("C"));
    // U can pay either hybrid, R only one. Matching must find the
    // reassignment regardless of the order in which the symbols occur.
    for cost in ["1{U/R}{U/G}", "1{U/G}{U/R}"] {
        assert_eq!(owe(cost, "UR"), ManaCost::parse("1"));
    }
    assert_eq!(owe("1{W/U}{R/G}{B/C}", "RR"), ManaCost::parse("{W/U}{B/C}"));
    let mut pool = Mana::parse("R");
    pool.add(&Mana::of_class(
        ManaRestriction::only(["Lesson"], []).into(),
        [0, 1, 0, 0, 0, 0],
    ));
    let before = pool.clone();
    assert_eq!(
        unfunded(&ManaCost::parse("1R"), &pool),
        ManaCost::parse("1")
    );
    assert_eq!(pool, before);
}

fn cost(text: &str) -> Obligation {
    Obligation::mana(ManaCost::parse(text))
}

#[test]
fn counted_mana_rejects_colored_shortfalls_without_claiming_a_witness() {
    let mut ability = tapping_ability(vec![Mana::parse("U"), Mana::parse("R")]);
    ability.tap_source = false;
    ability.chosen = Some(ChosenObjects {
        how: How::Tapped,
        remaining: 2,
        candidates: (0..4).map(PermanentId).collect::<Vec<_>>().into(),
    });
    let mut sources = (0..4).map(|i| source(i, None, vec![])).collect::<Vec<_>>();
    // Both abilities draw from the same four creatures, even if their own
    // permanents are tapped. One of the four candidates starts tapped too.
    for i in 4..6 {
        sources.push(source(i, None, vec![ability.clone()]));
        sources[i].untapped = false;
    }
    sources[0].untapped = false;
    sources.push(source(6, Some("G"), vec![]));
    let payable = |sources: &[ManaSource], price, pool| {
        let costs = [cost(price)];
        let demand = Demand::new(life_budget(20), &costs, SourcePolicy::All, 0).unwrap();
        SupplyIndex::all(sources).payable(&Mana::parse(pool), &demand, [None; 3], None)
    };

    assert_eq!(payable(&sources, "UR", ""), Some(false));
    assert_eq!(payable(&sources, "UU", ""), Some(false));
    assert_eq!(payable(&sources, "B", ""), Some(false));
    assert_eq!(payable(&sources, "UR", "U"), None);
    assert_eq!(payable(&sources, "UR", "UR"), Some(true));

    sources[0].untapped = true;
    assert_eq!(payable(&sources, "UR", ""), None);
    assert_eq!(payable(&sources, "UU", ""), None);

    // A source not covered by the bound still requires exact search.
    ability.chosen = None;
    ability.source_departure = Some(How::Sacrificed);
    ability.outputs = vec![Mana::parse("B")].into();
    sources[4].abilities.push(ability);
    assert_eq!(payable(&sources, "B", ""), None);
}

/// On tiny independent boards, try every tap by identity, and actually add
/// its chosen output or reduce the cost it helps. Then enumerate the remaining
/// spends through Mana, without supply classes or the search's bounds.
fn exhaustive(
    sources: &[ManaSource],
    excluded: Option<PermanentId>,
    pool: &Mana,
    costs: &[Obligation],
) -> bool {
    fn spend(pool: &Mana, costs: &[Obligation]) -> bool {
        let cost = match costs.split_first() {
            None => return true,
            Some((Obligation::Pay { cost, .. }, tail)) if cost.mana_value == 0 => {
                return spend(pool, tail);
            }
            Some((Obligation::Pay { cost, .. }, _)) => cost,
            Some((Obligation::Output { choices, .. }, tail)) => {
                return choices.iter().any(|output| {
                    let mut pool = pool.clone();
                    pool.add(output);
                    spend(&pool, tail)
                });
            }
            _ => unreachable!(),
        };
        let mut rest = costs.to_vec();
        pool.spending_choices(cost).into_iter().any(|choice| {
            let mut pool = pool.clone();
            pool.spend(&choice.unit);
            rest[0] = Obligation::mana(choice.remaining);
            spend(&pool, &rest)
        })
    }

    let Some((source, others)) = sources.split_first() else {
        return spend(pool, costs);
    };
    if exhaustive(others, excluded, pool, costs) {
        return true;
    }
    if !source.untapped || excluded == Some(source.permanent) {
        return false;
    }
    let outputs = source
        .fixed
        .iter()
        .chain(source.abilities.iter().flat_map(|tap| tap.outputs.iter()));
    for output in outputs {
        let mut pool = pool.clone();
        pool.add(output);
        if exhaustive(others, excluded, &pool, costs) {
            return true;
        }
    }
    let mut remaining = costs.to_vec();
    for (i, obligation) in costs.iter().enumerate() {
        let Obligation::Pay { cost, taps } = obligation else {
            continue;
        };
        for color in Color::COLORS
            .into_iter()
            .filter(|color| {
                *taps == Taps::Convoke
                    && cost.cost[*color as usize] != 0
                    && source.convoke_colors.contains(*color as usize)
            })
            .chain(
                (cost.generic() > 0
                    && ((*taps == Taps::Keyword && source.keyword)
                        || (*taps == Taps::Any && source.waterbend)))
                    .then_some(Color::Generic),
            )
        {
            remaining[i] = Obligation::Pay {
                cost: cost.less_pip(color),
                taps: *taps,
            };
            if exhaustive(others, excluded, pool, &remaining) {
                return true;
            }
        }
        remaining[i] = obligation.clone();
    }
    false
}

#[test]
fn indexed_payment_matches_exhaustive_taps_and_spends() {
    let ally = ManaRestriction::only([], ["Ally"]);
    let blue = Mana::restricted_to(ally, [0, 1, 0, 0, 0, 0]);
    let mut restricted = source(0, None, vec![]);
    restricted.fixed = Some(blue.clone());
    restricted.keyword = true;
    let mut modal = source(
        1,
        None,
        vec![tapping_ability(vec![Mana::parse("U"), Mana::parse("R")])],
    );
    modal.convoke_colors = ManaTypeSet::of(Color::Green);
    modal.waterbend = true;
    let mut red = source(2, Some("R"), vec![]);
    red.waterbend = true;
    let colorless = source(3, Some("C"), vec![]);
    let all = [restricted, modal, red, colorless];
    let ally_blue = Obligation::mana(ManaCost {
        purpose: SpendingContext::ability(["Ally"]),
        ..ManaCost::parse("U")
    });
    let helped = vec![
        Obligation::Pay {
            cost: ManaCost::parse("G"),
            taps: Taps::Convoke,
        },
        Obligation::Pay {
            cost: ManaCost::parse("1"),
            taps: Taps::Keyword,
        },
        Obligation::Pay {
            cost: ManaCost::parse("1"),
            taps: Taps::Any,
        },
    ];
    let cases = [
        vec![cost(""), cost("UR")],
        vec![cost("UU")],
        vec![cost("CC")],
        vec![cost("{1}{U/R}{U/G}")],
        vec![ally_blue.clone(), cost("{1}{U/R}")],
        vec![cost("U"), ally_blue],
        helped,
    ];
    for mask in 0..(1 << all.len()) {
        let mut board: Vec<_> = all
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, source)| source.clone())
            .collect();
        for reverse in [false, true] {
            if reverse {
                board.reverse();
            }
            let index = SupplyIndex::all(&board);
            for pool in [Mana::default(), Mana::parse("U"), blue.clone()] {
                for costs in &cases {
                    let demand = Demand::new(life_budget(20), costs, SourcePolicy::All, 0).unwrap();
                    for excluded in [None, Some(PermanentId(1))] {
                        assert_eq!(
                            index.payable(&pool, &demand, [excluded, None, None], None),
                            Some(exhaustive(&board, excluded, &pool, costs)),
                            "board {mask:b}, reversed {reverse}, {pool:?}, {costs:?}, excluded {excluded:?}"
                        );
                    }
                    if let [Obligation::Pay {
                        cost,
                        taps: Taps::None,
                    }] = costs.as_slice()
                    {
                        let plan = index.plan(&board, &pool, &demand).unwrap();
                        assert_eq!(plan.is_some(), exhaustive(&board, None, &pool, costs));
                        if let Some(plan) = plan {
                            assert!(produce_from_plan(&board, &pool, &plan).can_pay(cost));
                        }
                    }
                }
            }
        }
    }
}

fn produce_from_plan(sources: &[ManaSource], pool: &Mana, plan: &[PaymentStep]) -> Mana {
    let mut used = FastHashSet::default();
    let mut pool = pool.clone();
    let mut steps = plan.iter();
    loop {
        let (id, activation) = match steps.next().unwrap() {
            PaymentStep::Fixed(id) => (*id, None),
            PaymentStep::Activate(id, activation) => (*id, Some(*activation)),
            PaymentStep::Spend => break,
            step => panic!("unexpected {step:?}"),
        };
        assert!(used.insert(id), "tap used twice");
        let source = sources
            .iter()
            .find(|source| source.permanent == id)
            .unwrap();
        assert!(source.untapped);
        let output = if let Some(activation) = activation {
            let (Some(PaymentStep::Spend), Some(PaymentStep::Output(mode))) =
                (steps.next(), steps.next())
            else {
                panic!("expected a paid zero-fee activation and output mode");
            };
            let ability = source
                .abilities
                .iter()
                .find(|ability| ability.kind == ManaActivationKind::Activated(activation))
                .unwrap();
            &ability.outputs[*mode]
        } else {
            source.fixed.as_ref().unwrap()
        };
        pool.add(output);
    }
    assert!(steps.next().is_none());
    pool
}

#[test]
fn indexed_plan_reroutes_a_floating_unit_and_expands_distinct_class_members() {
    let mut blue = source(0, Some("U"), vec![]);
    let red = Mana::parse("R");
    let cost = ManaCost::parse("{R/G}{U/R}");
    let owed = [Obligation::mana(cost.clone())];
    let demand = Demand::new(life_budget(20), &owed, SourcePolicy::All, 0).unwrap();
    let index = SupplyIndex::all(std::slice::from_ref(&blue));
    let plan = index
        .plan(std::slice::from_ref(&blue), &red, &demand)
        .unwrap()
        .unwrap();
    assert_eq!(
        plan,
        [PaymentStep::Fixed(blue.permanent), PaymentStep::Spend]
    );
    assert!(produce_from_plan(&[blue.clone()], &red, &plan).can_pay(&cost));

    blue.untapped = false;
    let modal = |id, activation| {
        let mut ability = tapping_ability(vec![Mana::parse("U"), Mana::parse("R")]);
        ability.kind = ManaActivationKind::Activated(activation);
        source(id, None, vec![ability])
    };
    // Equal supply classes need not have the same native ability index.
    let board = [blue, modal(1, 2), modal(2, 4)];
    let empty = Mana::default();
    let plan = SupplyIndex::all(&board)
        .plan(&board, &empty, &demand)
        .unwrap()
        .unwrap();
    assert!(matches!(
        &plan[..],
        [
            PaymentStep::Activate(PermanentId(1), 2),
            PaymentStep::Spend,
            PaymentStep::Output(_),
            PaymentStep::Activate(PermanentId(2), 4),
            PaymentStep::Spend,
            PaymentStep::Output(_),
            PaymentStep::Spend
        ]
    ));
    assert!(produce_from_plan(&board, &empty, &plan).can_pay(&cost));
}

#[test]
fn indexed_payment_does_not_split_a_bundle_or_dismiss_a_filter() {
    let bundle = source(0, Some("UR"), vec![]);
    let mut filter = tapping_ability(vec![Mana::parse("R")]);
    filter.cost = ManaCost::parse("U");
    let filter = source(1, None, vec![filter]);
    let island = source(2, Some("U"), vec![]);
    let index = SupplyIndex::all(&[bundle, filter, island]);
    let blue = [cost("U")];
    let both = [cost("UR")];
    assert_eq!(
        index.payable(
            &Mana::default(),
            &Demand::new(life_budget(20), &blue, SourcePolicy::All, 0).unwrap(),
            [None; 3],
            None,
        ),
        Some(true)
    );
    assert_eq!(
        index.payable(
            &Mana::default(),
            &Demand::new(life_budget(20), &both, SourcePolicy::All, 0).unwrap(),
            [None; 3],
            None,
        ),
        None
    );
}

#[test]
fn indexed_dominance_requires_the_same_tap_color_and_spending_permission() {
    let restricted = Mana::restricted_to(ManaRestriction::only([], ["Ally"]), [0, 1, 0, 0, 0, 0]);
    let filter = |output| {
        let mut tap = tapping_ability(vec![output]);
        tap.cost = ManaCost::parse("1");
        tap
    };
    let mut blue = source(0, Some("U"), vec![filter(restricted.clone())]);
    let costs = [cost("R")];
    let demand = Demand::new(life_budget(20), &costs, SourcePolicy::All, 0).unwrap();
    let spare = source(1, Some("U"), vec![]);
    let payable = |blue: &ManaSource, excluded| {
        SupplyIndex::all(&[blue.clone(), spare.clone()]).payable(
            &Mana::default(),
            &demand,
            [excluded, None, None],
            None,
        )
    };
    // The free blue may pay anything that the paid, restricted blue could.
    assert_eq!(payable(&blue, None), Some(false));
    blue.fixed = Some(restricted);
    // An equal restriction is sufficient too.
    assert_eq!(payable(&blue, None), Some(false));
    blue.abilities = vec![filter(Mana::parse("U"))];
    // The only unrestricted blue on this permanent costs mana. Spares on
    // other permanents can fund the fee, but cannot dominate this filter.
    assert_eq!(payable(&blue, None), None);
    assert_eq!(payable(&blue, Some(blue.permanent)), Some(false));
    blue.abilities[0].tap_source = false;
    assert_eq!(payable(&blue, Some(blue.permanent)), None);
}

#[test]
fn indexed_pinned_filter_matches_exhaustive_fee_then_caller_spends() {
    let restricted = Mana::restricted_to(ManaRestriction::only([], ["Ally"]), [0, 1, 0, 0, 0, 0]);
    let red = Mana::parse("R");
    let blue = Mana::parse("U");
    let mut filter = tapping_ability(vec![red.clone(), blue.clone()]);
    filter.cost = ManaCost {
        purpose: SpendingContext::ability(["Ally"]),
        ..ManaCost::parse("U")
    };
    // The pinned permanent's free blue can't fund its filter either.
    let mut pinned = source(0, Some("U"), vec![filter.clone()]);
    pinned.waterbend = true;
    let mut island = source(1, None, vec![]);
    island.fixed = Some(restricted.clone());
    let mountain = source(2, Some("R"), vec![]);
    let tap_only = source(3, None, vec![]);
    let mut helper = tap_only.clone();
    helper.waterbend = true;
    let helped = Obligation::Pay {
        cost: ManaCost::parse("1"),
        taps: Taps::Any,
    };
    for fuel in [vec![], vec![island.clone()], vec![island, mountain]] {
        for helper in [tap_only.clone(), helper.clone()] {
            let board = [vec![pinned.clone(), helper], fuel.clone()].concat();
            let index = SupplyIndex::all(&board);
            for pool in [&Mana::default(), &blue, &restricted] {
                for tail in [
                    vec![],
                    vec![cost("U")],
                    vec![cost("RR")],
                    vec![cost("R"), helped.clone()],
                ] {
                    let mut concrete = filter.obligations();
                    concrete.extend(tail.clone());
                    assert_eq!(
                        index.payable(
                            pool,
                            &Demand::new(life_budget(20), &concrete, SourcePolicy::All, 0).unwrap(),
                            [Some(pinned.permanent), None, None],
                            None,
                        ),
                        Some(exhaustive(&board[1..], None, pool, &concrete)),
                        "board {board:?}, pool {pool:?}, caller {tail:?}",
                    );
                }
            }
        }
    }
}

#[test]
fn indexed_counted_taps_split_a_supply_class_by_eligibility() {
    let index = SupplyIndex::all(&[
        source(0, Some("R"), vec![]),
        source(1, Some("R"), vec![]),
        source(2, None, vec![]),
    ]);
    let [dual_use, mana_only, tap_only] = [0, 1, 2].map(PermanentId);
    let costs = [cost("R")];
    let demand = Demand::new(life_budget(20), &costs, SourcePolicy::All, 0).unwrap();
    let payable = |selected, excluded, pool| {
        index.payable(
            &Mana::parse(pool),
            &demand,
            [excluded, None, None],
            Some(CountedTaps {
                candidates: &[dual_use, tap_only],
                count: 2,
                selected,
            }),
        )
    };
    assert_eq!(payable(None, None, ""), Some(true));
    assert_eq!(payable(Some(dual_use), None, ""), Some(true));
    assert_eq!(payable(Some(mana_only), None, ""), Some(false));
    assert_eq!(payable(None, Some(mana_only), ""), Some(false));
    assert_eq!(payable(None, Some(mana_only), "R"), Some(true));
    assert_eq!(payable(Some(dual_use), Some(dual_use), "R"), Some(false));
    assert_eq!(payable(None, Some(tap_only), "R"), Some(false));
}
