# MTG-228 — Earthbend return identity

Earthbend watches one battlefield appearance of a land. When it dies or is exiled, the delayed trigger can return the object created by that move (CR 400.7e, 603.6, 603.7c). A second move breaks the reference, even if the physical card comes back to the same graveyard.

The engine already implements this. `handle_leaves_battlefield` consumes the watcher when the land leaves. `departure_arrivals` uses `ZoneManager::successor` at resolution to find the immediate graveyard or exile appearance. CR 700.4 defines “dies” by the move from the battlefield to the graveyard. Losing the creature type before that move still lets the watcher fire.

## Regression coverage

Six active tests replace the ignored CR 608 audit. They share Badgermole Cub's cast and target choice in `managym/tests/support/play.rs`.

| Rule file | Cases |
| --- | --- |
| `cr_400_identity.rs` | Scavenging Ooze exiles the land in response. A graveyard round trip puts a different appearance in the same zone. Banisher Priest and earthbend can return the exiled land in either order. The first return determines its battlefield appearance and whether it enters tapped. |
| `cr_603_triggers.rs` | Honest Work removes abilities. Imprisoned in the Moon removes the creature type before Meteor Sword destroys the land. Both lands return tapped. Unsummon consumes the watcher, so replaying the Forest and moving it to the graveyard leaves it there. |

## Verification

After syncing with `main`, the debug rules suite passed all 364 tests, including the six earthbend regressions. The preceding focused run passed all six in 0.174s.

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --locked --profile ci --ignore-default-filter \
  -p managym --test rules_tests --test-threads 2 \
  -E 'test(cr_400_7e_earthbend) | test(cr_603_7c_earthbend)'
```

At `20f3130580`, following the physical card broke both second-move cases. Removing arrival lookup broke the Priest and Honest Work cases. At `2c3e94446e`, a creature-only death check broke the Meteor Sword case. Each mutation was reverted.

Before compression, `uv run --no-sync python scripts/verify_plan.py run --base e87f21eaa7` passed in 277.618s (363 rules, 2,560 card, 3 card-shell conformance, 40 vector and 235 Python tests). All 14 frozen semantic replay digests and the frozen-case inventory passed in separate runs. Engine Budget and broader semantic fuzz and coverage run in CI.

## Deferred finding

`Effect::Earthbend` returns the land under its owner's control. CR 701.66a specifies the earthbend controller, which matters for a borrowed land. Correcting the controller changes serialized delayed triggers and needs a separate conformance and Engine Budget review.
