# Default learner milestones

Every self-play milestone retains a self-contained warm-Adam fork point after
Etude rotates the rolling save. Set the default on `SelfPlay.checkpoint_learner`
so recipes inherit it, including local training and the TLA trophy smoke.

## Acceptance

- The initial attempt and `config.json` explicitly record the default as true.
- Update zero, the checkpoint grid and the final update each write
  `out/policies/NNNNNNNN-learner.safetensors` beside the raw and optional EMA
  policies. Etude's checkpoint list and Academy still expose only policies.
- `checkpoint_learner=False` skips the learner export in both `self_play` and
  `fresh_iteration`. The setting leaves training and `learner_digest` unchanged.
- A run whose first attempt omitted the setting or recorded false resumes
  under the default. It retains its initial config, records true in the new
  attempt and writes learner files at subsequent milestones. A resume on the
  checkpoint grid also fills in a missing learner file at the starting
  update. Existing learner files include milestones written before the default
  changed by runs that opted in.
- A fork from a retained milestone inherits the parent's weights and Adam
  steps. Passing the learner inside a rolling save to `SelfPlay.pretrained`
  directs the caller to the milestone file.

## Decisions

Keep one self-contained fork file. A moments-only file would save about
125 MB per `w384l8` milestone but require three staged inputs for a fork.
Keep update zero on the same cadence, even though a fresh optimizer has no
moments yet. Keep learner files beside their policy siblings. The existing
catalog reader already distinguishes them by checkpoint kind.

Keep the disk opt-out. The local recipe adds about 14 MB per positive
milestone (7 MB at update 0), just under one 15.5 MB policy file. At `w384l8`, the initial file is about 125 MB and each positive
milestone about 250 MB. Estimated extra uploads from file size and checkpoint
cadence are 2.1 GB per MEDIUM run and 5.1 GB per LARGE run. Laptop QA measured
the local recipe's files.

Use the existing atomic milestone writer, digest exclusions and resume
admission. Keep the learner format, public API, trophy configuration and
frozen experiment recipes intact.

## Verification

The implementation pass ran the plan filter at base
`d4fd8dd8bef3f23027474e445420e72fd3b2967e` (309 tests in 49.229 s,
including Torch and MLX). The self-play loop and TLA trophy recipe suites
passed another 42 tests in 34.56 s. The public API matched its snapshot.

The unmodified local recipe wrote raw, EMA and learner files at updates 0,
2 and 4 and recorded the default in the first attempt and config. After the
update-2 rolling save rotated away, a one-update fork from the retained
milestone started with identical tensors and advanced Adam from step 149
to 203. Parent and fork took 30.69 s together.

After syncing with GitHub `main` at `79bbcdd83`, 136 tests passed across
warm forks, run records, numerical health, self-play, and the TLA trophy
recipe. The public API and Loopflow workflow checks passed.
