---
requires: an updated experiment report and its run results
produces: a recorded conclusion, or the specific missing portion to run
action_style: conversational
---
Read `experiments/AGENTS.md` before starting.

Review with a person what the experiment showed and whether it is done.

Experiments produce knowledge for future work in the report and
[experiment ledger](../../experiments/ledger.tsv). They move the standing
recipe forward when verified wins become the applicable default.

1. Read `experiments/reports/<name>.md` from the top as a reader. It should
   answer its questions in plain words before tables. Check that the opening
   gives the effect and its uncertainty, with provenance in a closing appendix.
2. Check that every claim matches the numbers, exploratory numbers aren't
   presented as findings, a finding answers the question committed before its
   runs, and its recommendation synthesizes all evidence into a reasoned best
   guess rather than applying a pre-set switch bar or defaulting to the control
   because a low-power interval crosses 50%. A merged PR, a complete schedule
   or a tiny update doesn't show learning. Bring a concrete best-guess call
   (with uncertainty and priors stated plainly) for the person's final approval.
3. Record the person's decision in their own words. Bring each tested lever's
   ledger row up to date with the verdict, tested regime and report. When a
   finding changes the research program, update it in the same delivery.
   Include verified wins in the default. A measured win still outside the
   default is `deferred`. If a needed judgment is unavailable, record it in
   the report and stop.

When deciding whether to continue:

- **Advance** when the question is answered and the report is ready.
- **Iterate** only for a specific missing or fixable portion of the same
  question within already-approved spending; a different question is a new
  experiment.
