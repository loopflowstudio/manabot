---
requires: completed runs and their results
produces: updated `experiments/reports/<name>.md` and `experiments/ledger.tsv`
action_style: procedural
---
Read `experiments/AGENTS.md` before starting.

Write what the runs showed in `experiments/reports/<name>.md`, the experiment's
only report. Record what later experiments can reuse in the report and ledger.
Apply a verified win to the default for the measured workload. For a hardware
win, update the launch command or template people copy for that workload.

1. Section order: question, method, results, what they support,
   recommendation, caveats. List each run's commit, run ID and cost, and keep
   the dated change lines.
2. **Exploratory:** label the report "Exploratory" and state what was
   learned, the numbers and what changes next. Don't cite exploratory numbers
   as findings.
3. **Finding:** decide after reading the numbers, never from a pre-set
   threshold or frozen switch rule. Do not default back to the control just
   because a low-power interval crosses 0 or 50%—often the control is no more
   established than the trial. Weigh all available evidence together (point
   estimates, seed consistency, throughput, VRAM, stability, ceiling, code
   complexity, and theoretical priors) to make a concrete **best-guess
   recommendation** for human approval, stating the uncertainty and what would
   change the call. Reserve higher skepticism for changes that add real ongoing
   cost (slower runs, extra memory, or maintenance complexity), not for peer
   alternatives of comparable cost. Report whole-deal paired differences with
   uncertainty, using independent training seeds as the unit of replication.
   Keep missing games in the denominator as missing—never zero, never dropped.
   Name the strongest confound and keep refutations.
4. Separate learned skill from deck strength, rules changes and exposure, and
   policy-only compute from search-assisted compute.
5. Write for a reader, not as a process log. Answer each question in plain
   words before any table: the effect in points with its interval and what it
   means. Use one chart or small table per question, labelled in plain words
   ("Uniform hands, 16 shuffles"), not condition keys. Show cost in plain
   units (seconds per decision, games per hour) beside strength. Put run ledgers,
   admission checks, run state, hashes and receipts in a closing appendix,
   never the opening. Read the rendered report before finishing.

Update the [experiment ledger](../../experiments/ledger.tsv) with one row per
tested lever. Edit an existing row when its standing changes and point it to
the latest evidence. Name the tested regime in every rejected or inconclusive
effect. Use `deferred` for a measured win that is still outside the default.
The PR that lands a report replaces its rows' `PR #n` references with the
report path.

Put result files in the artifact store and the report and manifest in git.
Start no new run from here.
