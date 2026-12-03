# Engine

## Objective

Give human play and training one faithful, reproducible rules world covering
Standard, selected cubes and every paper card available on Arena, while
preserving complete choices, viewer privacy and actual consumer workloads.

## Scope update — 2026-12-01

Jack Heart set the sequence as full post-rotation Standard with release
upkeep, then Elemental, Crucible and Gaelaria in order, then Arena parity
for paper cards. Ryan requested Innistrad: Crimson Vow as the next set
(relayed by Jack Heart). VOW is an off-Standard set handled by MTG-576 and
its closure Tasks. The [coverage roadmap](research/coverage-2026-12/roadmap.md)
records the proposed set sequence, authoring infrastructure and verification
gates. Training and the retained Learn chapter keep their own evidence.

## Accepted scope update — 2026-11-04

Jack Heart selected full post-rotation Standard, with faithful rules,
performance and composable code first, shared changes early and full FDN as the
first set closure. The [published roadmap](research/standard-2026-11/milestone.md)
records that accepted direction separately from its proposed sequence and APIs.
It supersedes the old content-expansion deferral below; it does not complete the
Learn chapter or authorize arbitrary card work or training. MTG-241 through
MTG-244 own the launched engine foundations; MTG-243 publication ends at
interactive review. Training methodology and actual campaigns remain separate.

## Retained chapter and measures

**Faithful Play and Training** (`35bbc647-c7e4-450b-9ef7-108628b39335`) was approved on 2026-09-24, with a review point of **2026-10-08**, not a promised success deadline. Exact original scope, baseline evidence and dispositions live in the [chapter record](../../chapters/20260924T233419Z-042de726/start.md). The outstanding measures remain evidence obligations, not instructions to restart opening work.

1. **Play the intended rules.** Establish the selected format and eligible Lesson-pool setup and implement the full Learn choice, including the outside-game Lesson path where available, optional discard/draw, and decline. Exercise it through the real human and agent paths with correct visibility and deterministic replay. Reproduce and fix further selected-matchup discrepancies; a deliberately reduced mechanic is not faithful to the agreed world.

2. **Meet real consumer budgets.** Jointly with Intelligence, freeze representative training/play consumers, machine/build profiles, throughput/latency/RSS measures and budgets before accepting performance. Measure current behavior; remove only demonstrated blockers and verify the same workloads and semantics afterward. Adequate existing performance may satisfy a budget without new optimization. Preserve negative results; do not restart deferred calibration or general provider work by inertia.

3. **Keep one exact authority.** Human Commands, bot actions, replay and search forks actually required by the chosen agent use consistent versioned rules and identities. On a prospectively declared complete-game cohort, executing the same recorded Commands from equivalent roots reproduces state witnesses and ordered consequences across consumers; independently acting humans and bots need not choose the same moves. Retain executable witnesses for stale/duplicate rejection, deterministic replay, viewer privacy and fork/root isolation where applicable. Include Lesson-pool state and visibility in the contract. Changed mechanics require renewed evidence for affected claims; frozen evidence stays intact and a defect does not automatically invalidate every run. No consumer rebuilds its own rules.

## Ownership and opening work

Rules owns faithful semantics for the accepted content, complete legal choices, canonical authority, privacy, deterministic replay and the runtime used by actual consumers. Game owns comfortable controls and human completion; Intelligence owns training and strength claims. Agreement between consumers is not by itself proof that a mechanic follows the intended rules.

The chapter opened with the full Learn/Lesson interaction: the intended format,
eligible outside-game Lesson pool, ownership and visibility, and retrieval,
optional discard/draw and decline through human and agent paths. Its retained
results and unfinished acceptance live in memory. Later content work follows
the accepted scope update and its own Tasks. World identity changes follow
`WORLDS.md`; corrections require fresh evidence for affected behavior.

Measure real training and play consumers before optimizing. Keeping the existing runtime is success when it meets declared limits. Preserve exact identities, complete uncapped choices, viewer safety, replay and fork isolation; no consumer reconstructs its own rules. ETU-55's prepared provider is shipped, while calibration remains deferred and must not be represented as complete. Calibration and independent Study certification remain separate from the launched Standard foundations.

## Evidence and limits

The GW Allies versus UR Lessons demo was the September chapter's content
boundary, not the current coverage ceiling. Team Sealed and portability do not
inherit authorization from Standard expansion. Preserve shipped code and frozen
evidence without inheriting every historical priority. The chapter baseline
covered 56 KRs with incomplete historical lineage; unknown evidence does not
mean a broken implementation.

Protocol details and numeric budgets must be justified and fixed before scored measurement. Human-play evidence records stopped attempts as well as completed games. Product work begins in scoped Tasks; accepting this chapter alone does not launch costly experiments. Historical Wave context remains in the Wave's memory (`lf memory list --wave coverage`), with the dated charter copy retained in the chapter archive.
