use super::*;
use crate::flow::mana::tests::{life_budget, source, tapping_ability};

fn cost(text: &str) -> Obligation {
    Obligation::mana(ManaCost::parse(text))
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
        let Some((Obligation::Pay { cost, .. }, tail)) = costs.split_first() else {
            assert!(costs.is_empty());
            return true;
        };
        if cost.mana_value == 0 {
            return spend(pool, tail);
        }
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
            unreachable!()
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
                    let demand = Demand::new(life_budget(20), costs).unwrap();
                    for excluded in [None, Some(PermanentId(1))] {
                        assert_eq!(
                            index.payable(&pool, &demand, [excluded, None], None),
                            Some(exhaustive(&board, excluded, &pool, costs)),
                            "board {mask:b}, reversed {reverse}, {pool:?}, {costs:?}, excluded {excluded:?}"
                        );
                    }
                }
            }
        }
    }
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
            &Demand::new(life_budget(20), &blue).unwrap(),
            [None; 2],
            None,
        ),
        Some(true)
    );
    assert_eq!(
        index.payable(
            &Mana::default(),
            &Demand::new(life_budget(20), &both).unwrap(),
            [None; 2],
            None,
        ),
        None
    );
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
    let demand = Demand::new(life_budget(20), &costs).unwrap();
    let payable = |selected, excluded, pool| {
        index.payable(
            &Mana::parse(pool),
            &demand,
            [excluded, None],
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
