I used the hosted tau-x2 raw u1000 for the brief's “width-64 tla_trophies checkpoint.” Its bytes match MTG-677's parity and timing receipts. I chose the current vector benchmark, the four-worker L4 incumbent and a single capped rental after both arms exist so the two checkpoint comparisons can share one host. The training measurements describe the two producing runs independently.

The published MTG-677 branch lacked its two measured inference commits, so the comparison base includes their source changes locally and takes MTG-681's scoped admission changes. The two timed arms use the same comparison build with explicit profiles so their clocks and backend implementation match. The pinned pre-change revision remains available to verify the padded reference's traces.

I used a two-update Gray Ogre recipe with a width-64 WDL critic, EMA and one-row Torch CPU chunks for a deterministic local state check. The frozen L4 command keeps the full TLA roster and CUDA recipe.
