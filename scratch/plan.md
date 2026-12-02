# MTG-609: Arena-Rich Policy Observation Format

## User-visible outcome

Training, evaluation, and play gain a new named policy observation format (`observation_format="arena"`) built from scratch around what a player sees on Arena: visible entities (players, cards, permanents, pending stack/trigger/delayed items, continuous effects, and one prompt banner) inside **one shared self-attention layer**, connected by typed **arrows** (carrying targeting-clause program text) and flat **badges**, with **one shared program-token encoder** across printed cards, printed ability/mode/clause slices, runtime rules, and choice buttons.

- **Researchers and training runs** can train `"arena"` and `"v11"` side by side in a single Etude experiment and play `"arena"` checkpoints directly against `"v11"` checkpoints head-to-head on paired deals.
- **Policies trained on `"arena"`** see every pending item (including non-asking stack spells, prepared copies, inline triggers, and waiting delayed triggers) at Priority, distinguish swapped targets between modes on both the targets' rows and the spell's own row (the Sublime Epiphany / Bumi test), and share card/program-token representations across cards, abilities, effects, badges, arrows, and choice offers.
- **Existing `"v11"` checkpoints** continue loading, playing, and evaluating through an untouched, frozen `"v11"` path with zero behavioral change until `"v11"` (or `"arena"`) is deleted whole.

## Considered direction & fixed constraints

From Jack Heart's direction (2026-12-02, [scratch/brief.md](brief.md)):

- Rebuild the policy observation format from scratch around an **Arena-rich view** ("as rich as Arena shows you... clearly more than enough to train a superhuman agent... equally rich as tabletop plus language maybe"), keeping only what already works on `main`.
- Make **program tokens** and **shared card embeddings** the core mechanism so learning is shared across cards, stack/pending items, clauses, effects, badges, and choice offers.
- Keep the observation **simple**, deliberately trading off ~1% of rules/interpreter completeness (Rust call-stack bookkeeping) for learnability.
- Push toward **one shared attention layer rather than many separate streams** (especially for facts, effects, and pending work).
- **Format management**: treat this as a totally new observation format running **in parallel with `v11`** (rethinking numbered `v12`/`v13` naming), runnable together in one experiment, **forked at a high level** so either `"v11"` or `"arena"` can be deleted whole without untangling nested conditionals, while reusing proven shared primitives.
- **Must pass**: the Sublime Epiphany / Bumi **mode-to-target swap** test (swapped targets differ on the target's own row and are learnable) and **every pending item reaching the decision at Priority** (eliminating PR #701's confirmed dead end).

## Format management: named parallel formats, high-level fork

### Naming & configuration

Replace the monotonic integer-version assumption (`v11 -> v12 -> v13`) with **named observation formats**:

- `ObservationFormat = Literal["v11", "arena"]` on `ObservationConfig` (`manabot/infra/config.py`), defaulting to `"v11"` until `"arena"` proves itself in a head-to-head experiment.
- When `observation_format == "v11"`, `observation_format` is omitted from `model_dump()` (`exclude_if=lambda v: v == "v11"`) and `policy_input_version == 11` stays serialized exactly as today. Existing `"v11"` configs, `architecture_identity` hashes, `world_binding`s, replays, and frozen regimes remain **byte-identical**.
- When `observation_format == "arena"`, `ObservationConfig` serializes `"observation_format": "arena"` and omits `"policy_input_version"` from `model_dump()` (in Python, `policy_input_version: PolicyInputVersion | None = None` for `"arena"`). In `world_binding`, `"observation_format": "arena"` is recorded and `"policy_input_version"` is omitted — so any pre-arena reader calling `ObservationConfig.from_checkpoint` treats the missing key as `v1` and fails cleanly with `UnsupportedPolicyInput` instead of misreading an `"arena"` checkpoint as `"v11"`.
- Within any named format, columns remain append-only (`input_columns` + `input_readings` in checkpoints) and never require a new format name. A new format name is minted only for a structural redesign that runs in parallel and competes head-to-head.

### High-level fork boundaries (zero nested `if format == ...` in encoders or models)

Both formats share low-level, format-agnostic infrastructure and diverge at **one clean dispatch seam** per layer:

| Layer | Shared core (reused by both) | `"v11"` path (frozen, untouched) | `"arena"` path (parallel, cleanly deletable) |
| --- | --- | --- | --- |
| **Rules & tokens** (`managym`) | Game rules, `Observation` viewer state, `cards/tokens.rs` (`catalog_tokens`, `rules_tokens`), new `cards/printed_programs.rs`, `VectorEnv` stepping, `ObservationBatch` CSR container | `agent/observation_layout.rs`, `agent/observation_encoder.rs`, `agent/continuation.rs`, `agent/effect_execution.rs`, `policy_input/` | `managym/src/arena/` (`limits.rs`, `layout.rs`, `view.rs`, `encoder.rs`, `prepare.rs`, `admission.rs`, `archive.rs`) |
| **PyO3 / Batch dispatch** (`managym`) | `ObservationLayout`, `ObservationBatch`, `VectorEnv::encode_slots` | `FormatLayout::V11(...)` | `FormatLayout::Arena(...)` |
| **Python config & space** (`manabot`) | `ObservationConfig`, `ObservationSpace`, `ModelConfig`, `PolicyObservation` / `ObservationSelection`, checkpoint container I/O (`safetensors`, catalog rebinding) | `policy/prepare.py`, `policy/readings.py`, `env/observation.py` v11 constants | `manabot/arena/` (`space.py`, `readings.py`, `prepare.py`, `checkpoint.py`) |
| **Neural building blocks** (`manabot/backends/`) | `GameObjectAttention` / `ObjectAttention`, `LiveTokens` / `CompactAttention`, `packed_gru` / `PackedGRU`, `NameCandidateEncoder`, `DecisionMemory`, `AttentionReadout`, `PolicyInference`, RL/learner/rollout loops | `torch/policy.py` (`ActorCritic`), `torch/facts.py`, `torch/continuation.py`, `torch/shared_effects.py`, `mlx/policy.py` (`MLXActorCritic`) | `torch/arena_policy.py` (`ArenaActorCritic`), `mlx/arena_policy.py` (`MLXArenaActorCritic`) |

**Deletion test**:
- If `"arena"` loses: delete `managym/src/arena/`, `manabot/arena/`, `manabot/backends/{torch,mlx}/arena_policy.py`, and remove one match arm at each dispatch point (`ObservationLayout`, `ObservationBatch`, `load_checkpoint`, `build_policy`). Zero `"v11"` files were edited.
- If `"arena"` wins (retiring `"v11"` in a later minor release): delete the `"v11"` column cleanly (`agent/observation_{layout,encoder}.rs`, `policy_input/`, `policy/prepare.py` v11 path, `torch/{policy,facts,continuation,shared_effects}.py`, `mlx/policy.py` v11 path), then migrate Academy, LLM text, and `heuristic/choices.rs` onto `arena::view` and delete `ContinuationFrame` + `effect_execution.rs`.

### Running `"v11"` and `"arena"` head-to-head in one experiment

De-risked finding from `manabot/eval/vector.py:171-176` and `managym/src/python/vector_env_bindings.rs:62-78`: today `RecordedVectorEnv` registers a single `ObservationLayout` and `admit_active_match` calls `shared_space(candidate.space, opponent.space)`, which raises `ValueError` if two seats differ in layout/format.

- Add one native method on `VectorEnv`: `encode_slots(slots: list[int], layout: ObservationLayout, action_overflow: str) -> ObservationBatch`. It encodes the requested live slots in parallel (`py.allow_threads`) directly from the live `Env`s into an `ObservationBatch` for any `ObservationLayout` (`v11` or `arena`), without materializing `PyObservation`s.
- In `manabot/eval/vector.py`: when candidate and opponent have different `observation_format`s, `admit_active_match` skips `shared_space` and marks the match `mixed_format=True` (each seat retains its own `ObservationSpace`). In `step_round`, same-format matches stay on the zero-copy `step_isolated_into_buffers` fast path; mixed-format matches encode each `PolicyKey` group via `vector.encode_slots(...)`.
- In `manabot/sim/sim.py`: `_shared_observation_config` encodes per seat via `encode_policy_batch(player.agent.observation_space, [obs])` when seats differ in format.
- `GameRecord` replays store native Commands and seeds (format-independent), so replay verification works identically for `"arena"` vs `"arena"` and `"arena"` vs `"v11"` matches.
- **Hot-loop performance**: `VectorEnv` knows which format(s) it is encoding. On pure-`"v11"` vectors it never builds `ArenaPendingView` (0% cost to v11); on pure-`"arena"` vectors it skips building `ContinuationFrame` and `effect_execution` entirely (faster observation construction than v11).

## Source of truth

- **Rules & viewer visibility**: `managym::flow::game::Game` remains the single authority for game state, legal actions, and viewer-safe visibility (`Game::visible_object`, `Decision::library_inspection`, decklist disclosure).
- **Arena viewer projection**: `managym/src/arena/view.rs` (`ArenaView` / `ArenaPendingView`) projects `&Game` for a viewer via an **exhaustive Rust `match`** over every `Decision`, `PendingChoice`, and `ActionSpaceKind`. Single-env `Observation::new` populates `#[serde(skip)] pub(crate) arena_pending` so tests and `encode_observation_batch` can encode both `"v11"` and `"arena"` from the same `Observation`; hot `VectorEnv` encodes directly from `&Game`.
- **Printed program catalog**: `managym/src/cards/printed_programs.rs` (note: placed directly under `managym/src/cards/`, **not** `managym/src/cards/tokens/`, because `managym/pyproject.toml:47` excludes `**/cards/tokens/**` from wheels and `scripts/pinned_pilot.py:190` reads `src/cards/tokens.rs`) enumerates printed spell profiles (Front, Adventure, Omen, BackFace), activated abilities, triggered abilities, modes, and targeting clauses, deduplicated by canonical `(token_kind, token_value)` sequence and indexed by a `LazyLock` content hash map for O(1) lookup.

## The `"arena"` representation

### 1. Entities: ONE unified sequence entering ONE shared attention layer

Every visible thing on the Arena screen is a token in one sequence `entities [B, N, D]`, packed to live tokens via `LiveTokens` (CUDA fused jagged FlashAttention) and `CompactAttention` (MLX compact SDPA):

| Segment | Stride (`ArenaLimits`) | What each row represents | Key fields (no per-set column bloat) |
| --- | --- | --- | --- |
| **`players`** | `2` (fixed: me, opponent) | Player HUD + turn history + public mana pool | `life` (/20), `is_active`, `seat`, `turn` (/20), `phase` (cat 5), `step` (cat 12), `zone_counts[7]` (/60), `mana[6]` (/10), `restricted_mana_total[6]` (/10), `combat_mana` (/10), `graveyard_lessons` (/10), turn counters (`life_lost`, `spells_cast`, `mana_spent_casting`, `life_gains`, `life_gained`, `creatures_died`, `permanents_left`, `nonland_permanents_left`, `permanents_sacrificed`, `cards_drawn`, `attacked`, `land_entered`, `warped_this_turn`, `loyalty_abilities_activated`, `bent_{water,earth,fire,air}`), `extra_turns`, `additional_combats`, `hand_only`, `no_maximum_hand_size`, `keeps_red_mana`, `hexproof`, `decklists_open`. Receives the 3 shared-card-embedding knowledge streams (`known_hand`, `known_library`, `decklists`). |
| **`cards`** | `120` (both seats, `is_mine`) | Visible non-battlefield, non-stack cards (hand, gy, exile, inspected/revealed library, command, sideboard) | `is_mine`, `zone` (cat 7), `definition` (shared card Id), `power`/`toughness`/`mana_value` (/10), `printed_loyalty`, `card_types[7]`, `legendary`, `token`, `evergreen_keywords[14]`, `has_ward`/`ward_cost`, `has_kicker`/`kicker_cost`, `has_x`/`x`, `put_into_graveyard_this_turn`, `library_position` (rank), `permission` summary (can play, `is_mine`, `has_cost`, `mana_value`, 10 permission flags: `this_turn`, `through_next_turn`, `own_turn_only`, `not_yet`, `flash`, `any_mana`, `waterbend`, `foretold`, `prepared`, `on_adventure`). |
| **`permanents`** | `512` (both seats, `is_mine`) | Battlefield permanents with effective layered characteristics | `is_mine`, `definition` (shared card Id), effective `power`/`toughness`/`damage`/`mana_value`/`plus_one_counters` (/10), `printed_loyalty`, `tapped`, `summoning_sick`, `attacking`, `blocked`, `card_types[6]`, `legendary`, `token`, `evergreen_keywords[14]`, `has_ward`/`ward_cost`, `animated`, `face_down`, `abilities_lost`, `cant_be_blocked_this_turn`, `exile_if_dies_this_turn`, `entered_this_turn`, `attacked_this_turn`, `dealt_damage_this_turn`, `first_strike_participant`, `combat_damage_to_{me,opponent}`, `control_differs_from_entry`, `loyalty_activated_this_turn`, `timestamp` (rank). No permanent-link columns (`attached_to`/`blocking`/`attacked_permanent` move to `arrows`). |
| **`pending`** | `64` (both seats, `is_mine`) | Every unfinished item: stack items (top-first), in-flight cast/activation announcements, resolving item(s), waiting triggers (`OrderTriggers`), active delayed triggers, scheduled extra turns/combats/control, opening hand state | `is_mine`, `status` (cat 7: `on_stack`, `announcing`, `resolving`, `waiting_trigger`, `delayed_trigger`, `scheduled`, `opening`), `item_kind` (cat 6: `spell`, `activated`, `triggered`, `delayed`, `schedule`, `opening`), `stack_position` (rank, 1=top), `definition` (spell or source card Id), **`text_ref`** (exact rules program it will execute), `is_asking`, `is_copy`, `kicked`, `has_x`/`x`, `source_power`, `paid_amount`, `mana_spent`, `triggering_amount`, `ability_resolutions`, `source_transforms`, spell characteristics (`effective_mana_value`, `power`, `toughness`, `card_types[6]`, `legendary`, `evergreen_keywords[14]`, `flashback`, `cast_from_graveyard`, `combat_damage_to_{me,opponent}`), delayed trigger fields (`delayed_event` cat 8, `delayed_frequency` cat 2, `this_turn`, `until_next_turn`), `opening_state` (cat 5). |
| **`effects`** | `64` (controller `is_mine`) | Active continuous effects ("+2/+2 until EOT", "All Allies have vigilance", "Can't block") | `is_mine`, `definition` (source card Id), **`text_ref`** (Modification + payload tokens in the shared `ProgramEncoder`), `duration` (cat 4), `timestamp` (rank), `has_power`/`power`, `has_toughness`/`toughness`, `has_amount`/`amount`. Replaces v11's entire `SharedEffectEncoder` + separate GRU! |
| **`prompt`** | `1` (fixed, ALWAYS present) | The current decision banner | `decision_kind` (cat ~36, exhaustive over `Decision` + `PendingChoice` + `ActionSpaceKind`), **`text_ref`** (exact active targeting clause, current instruction, or remaining resolution text), `has_cost`, `cost_mana[7]` (W/U/B/R/G/C/Generic, /10), `hybrid_colors[6]` (hybrid pip color counts / 10), `restricted`, `waterbend`, `can_decline`, `remaining_count` (/10), `division_remaining` (/10), `event_amount` (/10). |

*Typical live-token count on TLA*: ~30 live tokens (2 players + ~12 cards + ~12 permanents + ~2 pending + ~1 effect + 1 prompt) vs v11's ~27 — virtually identical attention FLOPs under `live_tokens=True` while collapsing `ContinuationEncoder`, `SharedEffectEncoder`, `FactEncoder` GRU, `_join_permanent_links`, and `_join_stack_sources` into the ONE shared attention stack.

### 2. Unified relational joins: `arrows` (CSR edge table, default cap 512)

Every relationship between two game things (or from an item to a departed card definition) is one uniform row in `arrows`:

```text
arrows [M]:
  from_obj                 entity ref (1-based index into unified entities table)
  to_obj                   entity ref (0 if target/source departed)
  to_definition            CardDefId + 1 (used when to_obj == 0)
  role                     category (17):
                             Battlefield: attached_to, blocking, attacking, exile_linked
                             Pending:     source, targets, sacrifice, event_subject,
                                          remembers, inherited_from, resumes
                             Effects:     affects (duplicate memberships retained)
                             Prompt:      about, selected, kept_on_top, put_on_bottom,
                                          paid_with, still_to_do
  amount                   number (/10): divided damage share, library order position, etc.
  legal_at_resolution_start category (0 unknown, 1 legal, 2 illegal)
  text_ref                 signed int: targeting clause program text (e.g. Mode 1 bounce vs Mode 2 copy)
```

### 3. Flat per-object modifiers: `badges` (CSR table, default cap 512 — NO GRU)

Once continuation programs move to `pending.text_ref` / `prompt.text_ref` and continuous effects move to `effects`, all remaining per-object modifiers (every non-continuation `FactKind` from v11) are tiny flat rows:

```text
badges [F]:
  object        entity ref
  badge_kind    category (14):
                  counter, added_subtype, set_creature_type, chosen_subtype,
                  chosen_color, effective_color, keyword, set_name, chosen_name,
                  used_ability, ability_resolutions, copy_of, copy_exception,
                  transforms, ward_price, pooled_mana, protection_quality
  token_id      signed i32 hash into shared token_embedding (or 0)
  name_id       naming_catalog row + 1 (for set_name / chosen_name, or 0)
  text_ref      signed int into shared texts (for used_ability slice, ward_price,
                  pooled_mana rider, protection_quality, copy_exception, or 0)
  value         number (/10)
  timestamp     rank (1-based; 0 absent)
```

- Set-specific v11 columns (`is_ally`, `is_lesson`, `added_avatar`, `granted_firebending`, 18 Lesson/Shrine/Ally mana columns) are removed from fixed entity rows and represented uniformly via printed card tokens + `badges` (sharing the exact same `token_embedding`!).
- `used_ability` and `ability_resolutions` join the **printed ability's `text_ref`** rather than an unjoined ability ordinal.

### 4. One shared program-token encoder: `texts` (catalog definitions + catalog slices + `inline_texts`)

Every rules program in the entire system goes through **ONE `ProgramEncoder`** (`token_embedding` + continuous `integer_proj` + **one** `packed_gru`):

- **Catalog definitions (`catalog_definitions`)**: printed card & token definitions (`catalog_tokens`). Cached across steps during inference; only referenced definitions encoded during training.
- **Catalog slices (`catalog_slices`)**: printed spell profiles, activated abilities, triggered abilities, modes, and targeting clauses (`printed_programs.rs`), deduplicated by exact token sequence. Cached across steps during inference; only referenced slices encoded during training.
- **Per-observation `inline_texts`** (default cap 2,048 tokens): compact CSR `(token_kind: u16, token_value: i32)` + `text_offsets` for ONLY the runtime programs not found in `catalog_slices` (composed multi-mode triggers like Bumi, dynamic delayed triggers, prepared-spell copies, granted/modified abilities, remaining mid-resolution instructions, `Decision::Modal` and `OrderReplacement` button texts, continuous-effect modifications, ward prices, pooled-mana riders, protection qualities).
- **Unified `text_ref` convention**: `text_ref > 0` selects `catalog_slices[text_ref]`; `text_ref < 0` selects `inline_texts[-text_ref]`; `text_ref == 0` is zero.
- **Continuous integers in program tokens**: Every `TokenKind::Integer` token embeds as `token_embedding[INTEGER_KIND_ROW] + integer_proj(signed_log(value))` instead of discrete per-integer vocabulary rows. This eliminates OOV integer crashes on runtime amounts and gives smooth numeric generalization across card text ("deal 3 damage" vs "deal 4 damage").
- **Zero per-slice checkpoint rebinding**: `ProgramEncoder` has no learned per-definition or per-slice lookup table (only `token_embedding`, keyed by `(token_kind, token_value)`, and `NameCandidateEncoder`, keyed by card name). Adding new cards works automatically via existing `token_renames.rs` and `writer_catalog` binding.

### 5. Legal choices: `actions` (+ `action_focus`, `name_candidates`)

```text
actions [K]:
  action_type       category (17)
  declared, pays_directly, has_x, x (/10), has_route_cost, route_mana_value (/10),
  quota_type (cat 9), play_route (cat 10), division (/10)
  text_ref          ONE uniform program reference per offer:
                      CastSpell profile, ActivateAbility, ChooseMode,
                      mid-resolution Decision::Modal, OrderReplacement button
  focus[2]          entity refs into unified entities table
                      (ChooseTrigger focuses its waiting_trigger in pending;
                       Bolt Bend retarget focuses each stack activation in pending directly)
  name_candidates[4] unchanged from main
```

`action.continuation` and `action_frames` disappear completely.

### 6. Model architecture (`ArenaActorCritic` / `MLXArenaActorCritic`)

1. **Shared `ProgramEncoder`**: runs ONE `packed_gru` over referenced `catalog_definitions`, referenced `catalog_slices`, and batch `inline_texts` (caching both catalog tables during `PolicyInference`). Builds normalized `public_definitions` (`definitions + name_candidates.public_definitions`) and `lookup_text(ref)`.
2. **Entity projections**: 6 typed projections (`player`, `card`, `permanent`, `pending`, `effect`, `prompt`), each LayerNorm'd (`stream_norm` is always on in `"arena"`), summed with `public_definitions[def]`, `lookup_text(text_ref)`, `knowledge_streams` (on `players`), and a learned 6-way `segment_embedding`. Concatenated into `entities [B, N, D]` with ownership sign (`+1` mine, `-1` opponent, `0` neutral for `prompt` and neutral entities).
3. **`BadgeEncoder` (~15 lines, no GRU)**: `badge_out(silu(kind_emb + token_emb[token_id] + name_emb[name_id] + lookup_text(text_ref) + val_proj(value, timestamp)))`, `index_add` into `entities[object]` with masked LayerNorm.
4. **Nonlinear bidirectional `ArrowEncoder` (~25 lines)**:
   - `edge = edge_proj(cat([role_emb[role], lookup_text(text_ref), num_proj(amount, legal_flags)]))`
   - `target_vec = where(to_obj > 0, entities[to_obj], public_definitions[to_def])`
   - `msg_to   = to_mlp(cat([entities[from_obj], edge]))`   (2-layer MLP with SiLU)
   - `msg_from = from_mlp(cat([target_vec, edge]))`         (2-layer MLP with SiLU)
   - `entities = entities + masked_norm(index_add(to_obj, msg_to)) + masked_norm(index_add(from_obj, msg_from))`
   - *Why a 2-layer MLP (not linear)?* A purely linear `from_proj([target, edge])` is additively separable: `(W_t Dragon + W_e bounce) + (W_t Elf + W_e copy) == (W_t Elf + W_e bounce) + (W_t Dragon + W_e copy)`, blinding the spell's own row to which target got which mode before attention! A 2-layer MLP makes `msg_from` and `msg_to` non-separable, so swapping targets between Mode 1 and Mode 2 changes **both target rows AND the spell's own row** immediately before attention.
   - *Initialization*: orthogonal init (not zero-init, since `"arena"` never warm-starts `"v11"` weights) + masked LayerNorm so arrow distinctions have nonzero signal and gradient on step 0.
5. **ONE shared Transformer (`GameObjectAttention`, L layers)**: reuses the exact proven pre-norm attention block with `LiveTokens` (CUDA jagged FlashAttention), `CompactAttention` (MLX), `attention_qk_norm`, `attention_exclusive`, optional `DecisionMemory` gates, and `final_norm`.
6. **Heads**:
   - Action embedding: `action_proj(features) + lookup_text(action.text_ref) + name_candidates(action) + post_entities[prompt_slot]`, combined with `focus[2]` via `focus_film` + `action_layer` + `policy_film` + `policy_head`, masked to `-1e8`.
   - Value head: identical `value_from_objects` (`masked_mean`, `value_token`, or `attention_readout`; `categorical_wdl` or `scalar`).

## What is deliberately left out (~1% rules completeness traded for learnability)

| Omitted engine-internal detail | Where `"v11"` carries it | Why omitted in `"arena"` | Safety net |
| --- | --- | --- | --- |
| **Rust call-stack / completion bookkeeping** (`FrameCompletion::{Priority, Continue, StateBased, EndTurn, Event}`, `caller frame`, `execution holder`, `saved decision`, 185 `EXECUTION_TEXT` labels) | `effect_execution.rs` serialized as `facts` rows | Pure interpreter control flow invisible on Arena. Active `pending` tiles + `prompt` + `resumes` arrows (up to 3 nested scopes) carry all playable state. | Exhaustive Rust `match` over `Decision`, `PendingChoice`, and `ActionSpaceKind` in `arena/view.rs`; new variants fail to compile until projected. |
| **Already-applied replacements & unstarted batch events** in `EventBatch` | `effect_execution.rs` (`applied replacements`, `batch`, `end batch`) | During `OrderReplacement`, Arena shows the current proposed event (`prompt.event_amount` + `about` arrows) and each remaining option (`action.text_ref`). | Append one `already_applied` arrow role if a card ever makes prior-batch history strategic. |
| **Obscure departed-object LKI flags** (`last known in combat`, `last known tapped`, full `ObjectLki`/`SpellLki` dump) | `effect_execution.rs` (`current characteristics`) | Arena shows departed ability sources as card art + snapshotted numbers (`source_power`, `paid_amount`, `mana_spent`, `source_transforms`, `to_definition`). | Append scalar column to `pending` if a future card requires one. |
| **Itemized post-payment `PaymentReceipt` per-pip provenance** | `effect_execution.rs` (`contribution`, `spent`) | `pending.mana_spent`, `pending.paid_amount`, and active `paid_with` arrows cover all current cards (`receipt_matters`, Lumen-Class Frigate, Ayli, firebending). | Covered by `paid_amount` + `mana_spent` + `paid_with`. |
| **Unconditional dump of `EffectFrame` intermediate registers** (`unselected`, `this_way`, `moved`, `excess_damage`, `life_lost`) when unread | `effect_execution.rs` dumps every nonempty field | Projected only when relevant to the active prompt (`selected`/`still_to_do`/`about` arrows, `prompt.event_amount`). | Exhaustive `EffectFrame` destructuring test in `arena/view.rs` requires every field to be either projected or explicitly waived with a reason. |
| **Hardcoded set-specific entity columns** (18 Lesson/Shrine/Ally mana columns, `added_avatar`, `granted_firebending`, `is_ally`, `is_lesson`) | `observation_layout.rs` | Set-independent representation; subtypes, non-evergreen keywords, and restricted-mana classes remain 100% visible through printed card tokens + `badges`. | Unit tests verify TLA (Ally/Lesson/Firebending/Waterbend/Avatar) and FDN/Elemental cards remain distinguishable. |

## Compatibility path for `"v11"` checkpoints

- `"v11"` stays **completely untouched and frozen** in its own modules (`observation_layout.rs`, `observation_encoder.rs`, `policy_input/`, `policy/prepare.py`, `torch/policy.py`, `mlx/policy.py`).
- Every existing `"v11"` checkpoint, pinned pilot (`tests/model/test_pinned_pilot.py`), `.pt` / `.safetensors` container, `ObservationBatch` format-1 archive, replay, and frozen regime loads and computes **bitwise identically** to `main`.
- Warm-starting across formats (`"v11"` checkpoint → `"arena"` training run or vice versa) is **explicitly refused** at checkpoint admission with a clear error naming `observation_format`.
- `"v11"` forms one self-contained, deletable compatibility graph scheduled for removal in a later minor release (e.g. `0.4.0`) only after `"arena"` wins head-to-head training experiments.

## Affected surfaces and consumers

- **`managym` (Rust + PyO3)**: `cards/printed_programs.rs`, new `arena/` module tree, `ObservationLayout` / `ObservationBatch` format dispatch (`FormatLayout::{V11, Arena}`), `VectorEnv::encode_slots`, `ObservationLimits` / `ArenaLimits`, `managym/__init__.pyi` (additive only; patch-clean).
- **`manabot` config & interfaces**: `ObservationConfig.observation_format` (additive, omitted when `"v11"`), `ObservationSpace`, `model/world.py`, `model/interface.py`, `model/architecture.py` (separate `layout_version` / `"arena"` identity), `model/catalog.py` (`CheckpointSummary.observation_format`), `policy/checkpoint.py` (`GRUS` includes `"program_encoder.gru"`).
- **Backends**: `manabot/backends/torch/arena_policy.py` + `torch/checkpoint.py` dispatch; `manabot/backends/mlx/arena_policy.py` + `mlx/checkpoint.py` dispatch.
- **Evaluation, simulation & Academy**: `manabot/eval/vector.py` (mixed-format pairings via `encode_slots`), `manabot/sim/sim.py` (per-seat encoding when formats differ), `manabot/sim/policy_provider.py` (passes `observation_format` from `CheckpointSummary` so Academy can inspect and play `"arena"` checkpoints cleanly), `manabot/training/corpus.py` & `manabot/eval/training_corpus.py` (nullable `policy_input_version` + `observation_format` column).
- **Training health & ML reports**: register `"arena"` module owners (`program_encoder`, `entity_embeddings`, `badges`, `arrows`, `attention`, `action_head`, `value_head`, `name_candidates`, `decision_memory`) in `manabot/training/panels.py` so default Etude ML reports place overall health signals in the overview and group per-module norm/grad charts after the core panels (`tests/training/test_report_helpers.py`).
- **Packaging**: `managym/src/cards/printed_programs.rs` and `managym/src/arena/**/*.rs` stay inside `managym/src/` outside the `**/cards/tokens/**` wheel exclusion, verified by `tests/infra/test_release.py`.

## Absent and error states

- **Capacity overflow** (`cards`, `permanents`, `pending`, `effects`, `arrows`, `badges`, `inline_tokens`, `actions`): raises native `ObservationEncodeError::Capacity` (same strict error policy as v11; `action_overflow="first-legal"` applies to `actions` only).
- **Invalid references / dangling joins**: native `arena/admission.rs` and `arena/archive.rs` reject out-of-range `from_obj`, `to_obj`, `object`, `focus`, `text_ref`, or `definition` indices with `ValueError` before any device transfer.
- **Unknown or cross-format checkpoint**: `ObservationConfig.from_checkpoint` refuses unknown formats with `UnsupportedPolicyInput`; warm-starting `"v11"` weights into `"arena"` (or vice versa) raises `ValueError` naming `observation_format`; pre-arena readers reject `"arena"` checkpoints cleanly.
- **Unsupported feature combinations on `"arena"`**: enabling `BeliefRows` (`belief_count_buckets > 0`) or `recent_events=True` with `observation_format="arena"` raises `ValueError` at config admission (excluded from initial scope).
- **Empty optional tables** (0 pending items, 0 effects, 0 arrows, 0 badges, 0 inline texts): valid; `prompt` is always present (1 row), so entity count is always ≥ 3 (2 players + 1 prompt) and masked norms/scatters contribute exact zero without NaNs.

## Operational boundary

- **Live attention sequence**: ~30 live tokens/decision median on TLA (vs ~27 on v11); `live_tokens=True` preserves fused CUDA jagged FlashAttention (`max_seqlen = min(slots, q.shape[0])` bounded from host metadata, never a CUDA scalar) and MLX compact SDPA.
- **Throughput target**: `"arena"` whole-update time on CUDA (L4, `w160l8` and `w384l8`, bf16 + `bucketed_shapes` + `live_tokens`) and MLX (Apple Silicon, bf16 + `live_tokens`) within **≤ 1.05× of `"v11"`** (expected **faster** than v11 because 3 GRUs collapse to 1, `effect_execution.rs` is skipped, and `ContinuationEncoder` is gone).
- **CI job budget**: all ordinary Ubuntu PR jobs stay under the 8-minute budget (`docs/development.md`); fast unit/learnability tests stay under a few seconds each.

## Security and privacy

- Viewer safety is unchanged: `managym/src/arena/view.rs` uses the engine's existing viewer-safe visibility checks (`Game::visible_object`, `Decision::library_inspection`, decklist disclosure, face-down exile rules); opponent private announcements and unrevealed hidden zones never enter `ArenaView`.
- No auth, credentials, secrets, telemetry, outbound data, or deployment paths change; `lf security-review` is not needed.

## Exclusions

- **Academy UI, LLM text (`text_observation.py`), and `heuristic/choices.rs` migration**: deliberately left on `Observation`'s existing fields during the parallel experiment so either format can be deleted with zero collateral churn. Migrating them onto `ArenaPendingView` is a clean follow-up once `"arena"` wins.
- **`BeliefRows` and `recent_events`**: excluded from `"arena"`'s initial scope (`DecisionMemory` IS supported).
- **Pairwise attention bias inside SDPA**: explicitly passed over in favor of pre-attention nonlinear `ArrowEncoder` to preserve CUDA fused jagged FlashAttention (1.91× speedup at `w384l8`).
- **Full scientific training campaign**: Pass 4 prepares `experiments/arena_observation.py` and runs short speed/health controls (under USD 25 cap); launching a full frontier campaign requires separate approval.

## What goes (and what is salvaged from `jack/mtg-609-v11-joins-archive`)

- **Discarded completely from the archived PR #701 branch** (`origin/jack/mtg-609-v11-joins-archive`, PR #701 closed): `explicit_joins`, `program_role` 0–5, `asks` 0–2, `reads_own_program` (relations & actions), `relations.stack`, `relations.resolution_*`, `facts.reference_stack`, `retained_programs` shadow table, 7 `ContinuationFrame` join fields, `ClauseTarget.stack_object_id`, `continuation/stack.rs` cross-record validation, `slices.rs` multi-table reconciliation, `parent_projection` MLP, and `decision_frames`.
- **Salvaged from the archived branch**:
  1. Printed catalog slice enumeration (`printed_programs.rs`, relocated to `managym/src/cards/printed_programs.rs`).
  2. Archive header per-table column counts (`observation_batch/archive.rs`).
  3. Card/rules counterexample regression positions (Bumi, prepared Soul Tether + Codie copy, Omen, Bolt Bend over two Wildheart Invokers, Earth Rumble).
- **Removed inside `"arena"` (relative to `"v11"`)**: `ContinuationEncoder`, `frame_context`, `shared_context`, `SharedEffectEncoder` (and its GRU), `FactEncoder`'s GRU and hashed buckets, `_join_permanent_links`, `_join_stack_sources`, `action.continuation` / `action_frames`, `effect_execution.rs` 185-string token dump, and set-specific fixed columns.
- **Retained on `main` (untouched until `"v11"` retirement)**: entire `"v11"` path, pinned pilots, Academy, LLM text, `heuristic/choices.rs`.

## Done-when tests & acceptance check

Done when every check below passes headlessly:

1. **Mode-to-target swap (Sublime Epiphany / Bumi test)**:
   - *Representation*: on paired positions identical except Mode 1 and Mode 2's targets `A` and `B` are swapped (tested with both identical creatures and distinct creatures), `A`'s own row and `B`'s own row strictly differ before and after attention; with distinct creatures, the stack spell `S`'s own row also strictly differs before attention.
   - *Learnability*: supervised probes on both Torch and MLX reach >95% accuracy on swapped mode-to-target decisions — both for actions focused on the target (`A`/`B`, e.g., save/protect the bounced vs copied target) and for actions focused on the spell (`S`, e.g., counter vs pass).
2. **Every pending item reaches the decision at Priority**:
   - At Priority (`is_asking == 0` on all pending items), mutating ONLY (a) a delayed trigger's runtime program, (b) a prepared-spell copy's program, (c) an inline trigger's program, or (d) a stack spell's targeting arrow changes policy logits, value estimate, and produces nonzero gradients in `program_encoder`, `pending`, and `arrows` (on both Torch and MLX).
3. **Counterexample & fixture distinguishability**:
   - All 6 paired cases in `tests/fixtures/effect-execution-v8.json` (Scry kept-on-top, Scry vs Surveil completion, replacement event amount, departed source power, iteration remaining targets) AND all MTG-609 counterexamples (Bumi multi-mode, prepared Soul Tether + Codie copy, Omen/Adventure/back-face, Bolt Bend over two Wildheart Invoker activations, Earth Rumble / mid-resolution Modal / OrderReplacement) produce strictly distinct `"arena"` encodings and pass viewer-safety checks.
4. **Exhaustive engine guard**:
   - `arena/view.rs` compiles only with exhaustive matches over `Decision`, `PendingChoice`, and `ActionSpaceKind`, plus an exhaustive destructuring audit test over `EffectFrame`.
5. **Torch ↔ MLX parity & execution layouts**:
   - Across ≥200 live TLA decisions, Torch and MLX `"arena"` policies agree in float32 (`max |Δp| < 1e-5`, `max |Δv| < 1e-5`) and bf16 (within parity tolerance), across padded and `bucketed_shapes` + `live_tokens`, sharing identical `.safetensors` checkpoints.
6. **Parallel formats & head-to-head evaluation**:
   - `manabot.eval.vector.play_pairings` and `manabot.sim.sim.simulate_models` play an `"arena"` checkpoint directly against a `"v11"` checkpoint on paired TLA deals and pass native Command replay verification.
   - All existing `"v11"` tests and `tests/model/test_pinned_pilot.py` pass with zero regressions.
7. **Speed parity & contract hygiene**:
   - Matched `"arena"` vs `"v11"` update timings recorded on both CUDA (L4, bf16, `bucketed_shapes` + `live_tokens`) and MLX (Apple Silicon, bf16, `live_tokens`), broken down by preparation, forward/backward, and whole update.
   - `uv run python scripts/public_api.py check`, `tests/test_package_boundaries.py`, `tests/infra/test_release.py`, and `tests/training/test_report_helpers.py` all pass.

**Acceptance command**:

```bash
cargo test --manifest-path managym/Cargo.toml arena && \
uv run --extra dev --extra mlx pytest \
  tests/arena/test_arena_representation.py \
  tests/arena/test_arena_learnability.py \
  tests/arena/test_arena_parity.py \
  tests/arena/test_arena_vs_v11_eval.py \
  tests/model/test_pinned_pilot.py \
  tests/test_public_api_contract.py \
  tests/test_package_boundaries.py \
  tests/training/test_report_helpers.py -q && \
uv run python scripts/public_api.py check
```

Expected result: all tests pass with 0 failures, `public_api.py check` reports clean patch compatibility, mode-to-target swap probes exceed 95% accuracy on Torch and MLX, Priority pending-item gradients are nonzero, Torch↔MLX `max |Δp| < 1e-5` (f32), and `"arena"` vs `"v11"` paired evaluation completes with 100% Command replay verification.

## Open choices made for review

All choices below were made decisively in kickoff and are flagged for Astra's concept review, Fable's integration, and Jack's sign-off:

1. **Named formats (`observation_format: Literal["v11", "arena"]`) with `policy_input_version` omitted for `"arena"`**: *Passed over* numbering it `policy_input_version = 12` (contradicts rethinking versioned format management and makes format deletion look like a version gap).
2. **Continuous effects (`effects`) as tokens inside the ONE shared attention layer (with `affects` arrows), while flat unary `badges` stay attached to their owner token**: *Passed over* (a) keeping a separate `SharedEffectEncoder` + GRU (keeps a second stream and second GRU), and (b) making every unary badge/color/counter its own attention token (triples live attention tokens `O(L^2)` on busy boards).
3. **Nonlinear 2-layer MLP in bidirectional `ArrowEncoder` (with orthogonal init + masked LayerNorm)**: *Passed over* (a) a single linear projection (additively separable — blinds the spell's own row to target↔mode swaps before attention), and (b) pairwise attention bias inside SDPA (breaks CUDA fused jagged FlashAttention's 1.91× speedup).
4. **Continuous integer tokens in `ProgramEncoder`** (`token_embedding[INTEGER_MARKER] + integer_proj(signed_log(n))`): *Passed over* discrete per-integer vocabulary rows (fails on OOV runtime numbers and blocks generalization across numeric amounts).
5. **Keep Academy, LLM text, and `heuristic/choices.rs` untouched during the parallel experiment**: *Passed over* migrating them in Pass 1 (creates unnecessary churn if `"arena"` is later discarded; cleanly done in one follow-up task if `"arena"` wins).
6. **Always emit 1 `prompt` row per decision** (acting as the uniform decision banner / query token even at Priority): *Passed over* 0–1 optional prompt row (adds branching in action scoring and loses a clean post-attention decision summary at Priority).
7. **On-demand `VectorEnv::encode_slots` for mixed-format head-to-head evaluation**: *Passed over* forcing `VectorEnv` to register dual layouts on every slot (adds complexity to the single-format training fast path).
8. **Exclude `BeliefRows` and `recent_events` from `"arena"`'s initial scope**: *Passed over* wiring both in Pass 2 (neither is used in frontier TLA recipes; `DecisionMemory` IS wired).

## Passes

### Pass 1: Native Arena view, shared printed-program catalog, and format-fork foundation *(riskiest pass — proves representation completeness & counterexamples)*

- **Goal**: Prove that `ArenaView` + compact Arena tables cover every `Decision`, `PendingChoice`, and MTG-609 counterexample cleanly without `effect_execution.rs`, with zero impact on `"v11"`.
- **Work**:
  - Add `ObservationFormat = Literal["v11", "arena"]` to `ObservationConfig` (`manabot/infra/config.py`) and `FormatLayout::{V11, Arena}` dispatch in `managym` (`ObservationLayout`, `ObservationBatch`, `archive.rs` with per-table column widths).
  - Add `managym/src/cards/printed_programs.rs` (salvaged from archive, outside `cards/tokens/`) with content-hash deduplication.
  - Build `managym/src/arena/` (`limits.rs`, `layout.rs`, `view.rs`, `encoder.rs`, `archive.rs`) with exhaustive `Decision`/`PendingChoice`/`ActionSpaceKind` matching and `EffectFrame` destructuring audit.
  - Wire format-aware encoding into `VectorEnv` (pure-v11 skips `ArenaPendingView`, pure-arena skips `ContinuationFrame`/`effect_execution`).
- **Verifies**: Rust tests prove distinguishability on all 6 `effect-execution-v8` pairs + Bumi, Sublime Epiphany swap, Bolt Bend over two Invokers, prepared Soul Tether + Codie copy, Omen/Adventure/back-face, Earth Rumble/OrderReplacement; 100-game random TLA fuzz has 0 panics/overflows; v11 tests untouched.

### Pass 2: Native host preparation, Torch `ArenaActorCritic`, and done-when learnability probes

- **Goal**: Prove the one-attention-stream + shared `ProgramEncoder` + `BadgeEncoder` + nonlinear `ArrowEncoder` model learns the mode-to-target swap and propagates every non-asking pending item at Priority.
- **Work**:
  - Build `managym/src/arena/{admission.rs, prepare.rs}` (native CSR indexing, catalog+inline unified `packed_gru` schedule, `LiveTokens` coordinates, `bucketed_shapes` trimming).
  - Build `manabot/arena/` (`space.py`, `readings.py`, `prepare.py`, `checkpoint.py`) and `manabot/backends/torch/arena_policy.py` (`ArenaActorCritic`, reusing `GameObjectAttention`, `LiveTokens`, `NameCandidateEncoder`, `DecisionMemory`, `PolicyInference`).
  - Wire format dispatch into `manabot/backends/torch/checkpoint.py`, `manabot/policy/checkpoint.py`, `manabot/model/{world,interface,architecture,catalog}.py`, and register module owners in `manabot/training/panels.py`.
- **Verifies**: Mode-to-target swap representation + >95% supervised learnability (both target-focused and spell-focused); Priority pending-item logit/value/gradient non-vanishing test; checkpoint save/reload/card-addition rebinding; `bucketed_shapes` + `live_tokens` parity vs padded; v11 pinned pilot bitwise intact.

### Pass 3: MLX `MLXArenaActorCritic`, mixed-format head-to-head evaluation, and Academy serving

- **Goal**: Full Torch↔MLX parity and direct `"arena"` vs `"v11"` paired evaluation in one experiment.
- **Work**:
  - Build `manabot/backends/mlx/arena_policy.py` + `mlx/checkpoint.py` dispatch mirroring Torch parameter names and numerics (f32/bf16, padded/`live_tokens`).
  - Add `VectorEnv::encode_slots` and mixed-format support in `manabot/eval/vector.py`, `manabot/sim/sim.py`, `manabot/sim/policy_provider.py`, and `manabot/training/corpus.py` / `manabot/eval/training_corpus.py`.
- **Verifies**: Torch↔MLX parity over ≥200 live TLA decisions (`max |Δp| < 1e-5` f32, bf16 within tolerance); `"arena"` vs `"v11"` paired evaluation passes Command replay verification; Torch & MLX self-play smoke updates pass; Academy inspects and serves an `"arena"` checkpoint.

### Pass 4: CUDA + MLX speed controls, experiment definition, and CI/packaging verification

- **Goal**: Verify throughput parity on real GPU + Apple Silicon hardware, prepare the head-to-head Etude experiment, and verify full CI/packaging contracts.
- **Work**:
  - Run matched `"arena"` vs `"v11"` speed controls on CUDA (L4, `w160l8` and `w384l8`, bf16 + `bucketed_shapes` + `live_tokens`) and MLX (Apple Silicon, bf16 + `live_tokens`), recording preparation, forward/backward, and whole-update times.
  - Add `experiments/arena_observation.py` (modeled on `experiments/tla_frontier.py`) defining matched `"arena"` vs `"v11"` training jobs and head-to-head paired evaluation jobs.
  - Verify `scripts/public_api.py check`, `tests/test_package_boundaries.py`, `tests/infra/test_release.py`, `tests/training/test_report_helpers.py`, and document exact deletion checklists for retiring either `"v11"` or `"arena"` after the experiment.
