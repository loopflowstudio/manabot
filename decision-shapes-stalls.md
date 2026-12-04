# Decision-shape study: current operator handoff

Prior full chronology, exact quotes and observations are preserved byte-for-byte
in `.lf/tmp/decision-shapes-stalls-history-20261115T164311Z.md`. This summary supersedes obsolete launch/watch instructions.
Read fresh status before acting. MTG-347 report PR523 remains open at demo; do
not ship/merge it. No clean six-seed learning comparison exists.

## Current training and supervision

USD55 total authorization includes retries/calibration/evaluation. No new rental
for optimization or this latest workaround. Three actual held L4s:
- mtg265-l4-held-9e942f7adbee /8po82zneuu9qse, SSH66.92.198.146:11171;
  USD16/23h ceiling, deadline2026-11-16 00:47UTC.
- mtg265-l4-48-held-70c012ddc0f3 /ae6c0q7c8g36of, SSH66.92.198.170:11724;
- mtg265-l4-48-held-78f12df97ddf /3qgl5830rgwkza, SSH66.92.198.170:11324.
  Both replacement48GB rentals:12h/USD9, deadlinesabout23:25UTC Nov15.
Supplies are manual-only,max0,two slots; do not rent or duplicate implicitly.
Old physical control pods opsg4qsv72e1o8/iz9foqpir9vv9v were provider-deleted.
Old unacquiredc3ff/83ce/ff6 create rows now SDK-confirmed refused, not capacity.

Study checkout: /Users/jack/src/manabot.mtg-265-decision-shapes.
Its unrelated dirty pyproject.toml/uv.lock belong to other work; preserve them.
Only controller: `.runs/continue-with-optimized-journals.py`, exec20264/PID40572
at last read. Log samebasename; durable state `.runs/logged-study-admission.json`.
It scopes SDK tick to the two study supplies (global tick previously failed on
an unrelated OnDemand.log_seconds=0), waits these five IDs, then cleans its three
leases. Do NOT restart obsolete restart/watch/retry waiters. A pending-admission
ID guard requires inspection before retrying uncertain source publication.

Active originals at sourcefd7a7ed36c, 900training entries,256streams,500updates:
- 3af42f16b09f combat26501, attempt0e952f969175 on9e942;
- 8716ca7210f6 combat26502, attemptf00b53e8fa45 on9e942;
- 9b87af18dcdb mana26502, attemptc7eee875460d on70c;
- 96195a279216 baseline26501, attemptab70409f219f on78f.
Latest launcher counts54/53/16/17; direct markers were advancing.
Baseline26502 run4218e16c4678 completed500 at sourceb3b47e82d3. Entire724MB
output saved under study `.runs/completed-baseline26502/training`.

Replacement30036323e3eb is RUNNING at3updates, attempt80a0685ee127 on70c:
source3b519a3e94edd5570d240e606d636fb9d358fd96, mana26501,500-update horizon,
coherent6h/USD4.5 window, optimized logging, calibration role. All four live
producer files parse as checkpoint/change journals with64streams. It excludes
Yue-containing main ORsideboard entries:879/900 remain. Generic recipe exclusion
helper yields the same digest for all arms:
fbf81ed70d53a5d9767baee52080fc66a4050811bb038e1f231326cfa04fd688.
The four originals keep their frozen900entry inputs; filtered calibration is
not a matched method-comparison candidate. No global card admission change.

## Proven new native stall and workaround authority

User direction: "Just when you hit a bug figure out a way to get the training
going. Individual cards like this being broken are fine. Just remove them.
Skip decks that have them or something like that if necessary". Latest request:
"lets $optimize the logging code in parallel to doing training w the logging".

Mana26501 run6f59481c7a58/sourcefd7 stopped at update2: vector0 executing native
step_isolated; other three producers ready. Exact-source/native individual
replay: stream24,seed37037,action196,turn25/precombat main,actor0, Add{G};
pre-action frame matched, call did not return within60s. Stream25 advanced.
Flags SOURCE_TAPS=1,COMBAT_PICK=0 are required. Outer context names Yue's
waterbend activation with{3}remaining after two tap choices; this does NOT prove
Yue is the producing source or rootcause, or establish production-default impact.
PR504's prior bounded-payment repair already is an ancestor of fd7.

Existing MTG350 was refined with the complete minimal derived receipt and
provenance, avoiding a duplicate bug Task. It remains unstarted/unassigned;
no owner claimed or Graph launched. Overlap: #524 payer, #538 Academy control,
#523 measurement. Case/evidence in study `.runs/mana26501-stall-20261115/`:
original journals, full training output, derived receipt, bounded stdout/stderr,
acting-viewer context/observation, exactLinuxcp313native extension. SHA:
5775aca44eee2291736cc503092914b3a3637f59a310c2914007b2c0c0bc491a.
Copied all before cancellation; killed only PythonPID12071 after exact cwd/exe/
module checks. Etude confirms6f cancelled; healthy sibling untouched.

Earlier five stalls and all snapshots remain in `.runs/stalled-20261115/`.
Bounded probe bca62f5daf0f reached39updates then deliberate40min exit124 caught
Torch backward with producers idle: NOT proof of a backward hang. See the
separate scratch/stall-diagnostic-evidence.md. Do not blame a card from that trace.

## Logging optimization complete; review remains

Taska82046 /PR540 open, clean/mergeable;28GitHub checks completed without failures.
CodeGraph a2c39f87 completed at e5fe5b6d25, then all9user-invoked optimize steps
ran sequentially. Rejected whole-JSON copy for false tuple-metadata deltas.
Kept typed reconstruction plus opaque metadata deepcopies, shared eval writer
and bounded delta journals. Final5paired samples:3.152ms[3.107-3.206] versus
4.462ms[4.445-4.520],29.37%less bounded CPU time; zeroerrors, same digest,
175484bytes,5file-syncs/1dir-sync. >=30%prediction did NOT reproduce. Retained
because improvement clears noise and behavior holds; never round it into a
training-speed claim. Disk latency/training fraction remain unmeasured.

Implementation320871239d, published HEAD7b8707e806; Task remains demo/review,
not merged/shipping/complete. Full report, frozen sources/samples/hashes and
working design are in logging checkout `/Users/jack/src/manabot.a82046-retain-opt-in/scratch/`:
measure.html, logging-optimization.md, iteration2-final-paired-results.json.
Step1 old snapshot/delta comparison showed175484vs857838bytes (79.5%less) on
its fixed unchanged-prefix probe, not a general frame-rich workload claim.

Study backport3b519a3e94 adds only Python journal changes and experiment filter;
native/backend unchanged. Preserves older opponent_policy="none" schema. Full
backport check105passed plus2fixture failures; fixed two cases passed, and22
focused checks pass under worker-pinned Pydantic2.12.5. Original token repair
b3b47e82d3 remains; vocabulary preventionMTG369 is separate authorized auto work.

## Nov15 baseline pause and Yue repair launch

Jack Heart: "ok probablt worth stopping all baselines yntil we onow what we successfulh traib on"; "launch an auto task stacked on this to fix the yue bug?". Cancel requested for sole active baseline96195a279216 at38updates. Verified native PID8635 ignored TERM; KILL sent after exact cwd/exe/module validation. Completed baseline4218e16c4678 remains retained. No baseline restart until setup viability is established and direction changes. Mana/combat runs left alone. Outputs being copied to study .runs/stopped-baseline26501-20261115 before releasing its sole-use lease78f.

MTG350 explicitly authorized, claimed and checked out stacked on MTG347 atddc337f764. Auto graph135080ee-dfad-4c8b-8f6c-8257c30a673b launched; kickoff running, automatic fallback to Codex after managed Claude accounts were unavailable. Handoff and source-bound minimal receipt/context copied into child scratch. Parent dirty work preserved; child told not to rent, launch training, alter active jobs or merge unrelated PRs.

Verified completion of baseline pause: Etude96195a279216 is cancelled at38updates. All9output files (61568878bytes) copied successfully to .runs/stopped-baseline26501-20261115/training in the study checkout. Verified native PID8635 absent. SDK terminate confirms lease78f12df97ddf/provider3qgl5830rgwkza deleted2026-11-15T18:55:07Z. Other two held study GPUs untouched. MTG350 graph135080ee kickoff live with PID47134 at the fresh liveness read.

## Subsequent area-status read Nov15

Filtered diagnostic30036323e3eb ended at169/500updates,44851games: native run.json is paused, "wall budget ended before the update target; learner state exported". Launcher says succeeded, which is process success rather than reaching the update target. Original mana9b87 at62updates and collection marker age0seconds. Combat runs retained103/103 at the SDK read. Baseline remains cancelled38; completedbaseline500 unchanged. No matched learning result.

MTG350 auto graphs are all stopped; latest56bc8a9f stopped after unresolved experimental prerequisite. Directed repair reserves announced source tap and unpaid life fee; diagnosis found empty Waterbend action space followed by trivial skipping making no progress. Local regressions and1188game parity pass, but original experimental trajectory continuation is unverified; no PR published. MTG369 done/merged534. MTG376 done/merged through548. Logging540 open/demo; MTG347report523 open/conflicting; autopayer524 open/mergeable. MTG365538 remains stopped/open; preview-onlyproposal MTG379 unstarted. No new launch or merge from this status read.

Jack Heart: "can you get yue repair landed". Landing MTG350 authorized. Parent resolves prerequisite permission: use entire unchanged failing source only as isolated diagnostic baseline, overlay applicable repair for exact game proof; do not ship unrelated experimental/source-preference code. Detach child via lf sync main so unrelated parent523 need not land. See child scratch/landing-direction.md.

Jack Heart: "can you run concept review > pursue flows on the 3 outstanding prs"; "you got the right 3" confirms523/524/540. Started sequential concept-review then pursue per existing checkout, independent orchestrators32224/32225/32226, logs .lf/tmp/concept-pursue/{523,524,540}.log. These publish only, no landing, rentals/training or baseline restarts. Parent523 dirty autopayer work must not be accidentally committed there;524 owns its existing branch. Yue350 landing remains separately authorized/live.

Jack Heart: "for 540, i feel like this diagnostic logging should be fundamentally a mangym option, right? and im still noy sure i onow what the difference hetween logs for stat collection vs log for devugging are though i wojld beliebe they exist". Steered running540 review and copied exact direction into its scratch/logging-ownership-direction.md. Proposed boundary: shared game capture belongs managym; caller markers and training phases belong external supervisor. Investigate before implementation; aggregate stats versus forensic evidence must be concretely explained.

Jack Heart: "i think the stats colelcted in game is probably more general"; "ok add thisninto the foncept review for 540 before another pursue round". Exact quotes and design implications copied to540 scratch/logging-ownership-direction.md, and active review/pursue steered to update review before implementation.

# Earlier mana-payment work retained as background

Jack Heart, 2026-11-15: "ok i think mostly in favor of abandoning 523 and/or just takinfnany useful parts and outting them into 265"; "that experiment was noy really what i wanted".

PR523 pursuit is stopped. MTG265 owns the learning question; earlier frequency counts, payment-shape measurements and the 32-update Elemental pool-spending pilot are background, not a substitute for the requested automatic-versus-manual-source training comparison. The pilot removed per-unit pool-spending prompts and did not expose manual source choice. Do not merge its results into the current study or claim they answer it.

Retain as reusable material: definitions and probes for counting payment decisions; matched complete-payment action-space measurements and overflow limitations; source-identity counterexamples (animated lands and haste can matter); the distinction between casts, ability costs and other mana payments; frozen pilot IDs/receipts for provenance only. Grouping over64 alternatives still lacks a tested agent representation. No design recommendation becomes approved by preservation.

The full prior report is retained in prior-mana-report.md; original scripts/history remain at PR523 and commits75f2b40439/8b8608ddb3. PR524 is separate source-preference work and must not depend on523 landing. Keep its branch, study source, experiment evidence and parent dirty work intact.

The actual running study/source already exists at /Users/jack/src/manabot.mtg-265-decision-shapes, source3b519a3e94edd5570d240e606d636fb9d358fd96; this handoff authorizes no competing implementation, new Graph, paid experiment or baseline restart. New MTG265 managed checkout contains this reading material only; do not start a second study from it. Consult fresh launcher state, not obsolete report progress prose.


Jack Heart: "why does 524 do so much academy work"; "i thought it was just a smarter autotalper". Confirmed stale stacked base against523 inflated Academy diff; against main only two Academy fixture paths. Retargeted PR524 base to main and recorded narrow-autopayer scope in its scratch/autopayer-scope-direction.md. No child implementation or landing started from this clarification.
