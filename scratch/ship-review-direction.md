# Ship-review direction (2026-12-04)

Jack Heart, on the ship-review page: "ship it after the ship review changes"

Reading: apply the page's recommendations, then deliver with auto-merge.
- f1 Fix here: collapse Effect::LookAndSelect (11 cards) into SelectCards + Move(Unselected, BottomRandom|Bottom); delete the variant, its decision, the bottom(random_order) bridge and the sequential battlefield loop. Declare the pinned-pilot break with scripts/pinned_pilot.py record --reason. Keep reveal's hidden-information behavior.
- f5 Fix here: discover/cascade use LibraryEnd::BottomRandom instead of their own random-bottom helper; fold the near-duplicate per-owner grouping loops.
- f2 Fix here: heuristic counter_tax uses the announced X (PaymentCost::with_x) so Syncopate is not scored as a hard counter.
- f3, f4 Drop.
- Keep the combat_damage_taken v11 column.
