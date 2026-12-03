# Graph-transformer ideas for the Scene policy

## Recommendation

Make arrows act in every layer instead of only once before the trunk. Add a
small **arrow message sublayer** to each of the 8 blocks. It is
the local message-passing half of GraphGPS, sitting beside the existing
all-to-all attention. Delete the one-shot `to_target`/`to_source`
messages and the `about` special case, which becomes an arrow. Leave the
attention kernel unchanged. This needs no masks, no FlexAttention and no
custom kernel. It runs on the packed `LiveTokens` rows with `index_select` and
`index_add`. It adds about 10% of block FLOPs at n≈50, E≈20, and its output
projections start at zero, so at initialisation the trunk is plain
attention.

Second, and only if the first arm leaves binding unreliable, add **arrow-biased
attention**: a per-head logit bias on arrow pairs, in the style of Graphormer, EGT and
GREAT. That needs a pairwise additive bias, and the jagged SDPA path in the
pinned Torch 2.15 rejects every mask. Its cost is engineering: either
FlexAttention with document masking or a padded-attention-only detour.

Do not give arrows their own tokens, and add no graph positional
encodings. Implement the stacking bias `log(count)` now inside the jagged
kernel by augmenting the keys (see below).

Before any of this is judged, fix the supervised probe's recipe. Its
seed-level 0%/100% splits look like an optimisation lottery, not a capacity
limit.

## What the current model does, and why it plausibly fails multi-hop binding

`ScenePolicy.encode_rows` builds row embeddings as sums of kind, card, text and
column projections. For each arrow `a = (s→t)` it computes once:

```
b_a   = [programs[text_a] + words[role_a] ; operand_a]          ∈ R^{d+1}
h_t  += tanh(W_tgt [h_s ; b_a])      h_s += tanh(W_src [h_t ; b_a])   (W: 2d+1 → d)
```

After that, eight pre-norm `GameObjectAttention` blocks run plain all-to-all
attention (`nn.MultiheadAttention`, padded, in `forward_many`). The priority
question in `scene_mode_binding.md` follows the chain
prompt → stack item → (target arrow, consuming instruction) → creature → tapped.
Today the arrow contributes one nonlinear mix of the creature's raw input
embedding into the spell row. Everything after that must be found by content-based
attention. Nothing in the attention logits says "this row is my target", and
the message cannot carry anything the creature learns in context, such as
attacking (an `Attacks` arrow) or being the only untapped creature. The tanh
input is also an unnormalised sum of several embeddings, so it can saturate.
The probe trained four examples per update for 600 AdamW steps at 2e-3 with no
warm-up. Its results split by seed: the same arm reached 40/40 on one seed and
20/40 on another (GRU arm, seeds 612 against 609/614). Both facts point to
optimisation as much as to architecture.

## Survey: how edges enter a transformer

| Work | Edges enter as | Edge state updated? | Cost | Reported evidence |
| --- | --- | --- | --- | --- |
| Graph Transformer (Dwivedi & Bresson 2021, AAAI DLG workshop, arXiv:2012.09699) | Edge features multiply attention scores. Attention is restricted to graph neighbours | Yes (edge stream) | O(E) | The paper reports neighbourhood-restricted attention beating full attention on its benchmarks. Laplacian-eigenvector PE |
| SAN (Kreuzer et al., NeurIPS 2021, arXiv:2106.03893) | Full attention with separate Q/K/V weights for real edges and non-edges | No | O(N²) | First fully connected model to be competitive. Learned spectral PE |
| Graphormer (Ying et al., NeurIPS 2021, arXiv:2106.05234) | Per-head additive logit bias from shortest-path distance and averaged edge features along the path. Virtual node | No | O(N²) plus all-pairs paths | Edge encoding: bias 0.1304 against "add to node" 0.1328 against "in aggregation" 0.1327 valid MAE on PCQM4M (Table 5). Real but small |
| EGT (Hussain et al., KDD 2022, arXiv:2108.03348) | Dense N×N edge channels give a bias E and a sigmoid gate G: `softmax(clip(QKᵀ/√d)+E) ⊙ σ(G)` | Yes, every layer | O(N²·d_e) memory | State of the art on PCQM4Mv2. Ablation adds gating, virtual nodes and so on |
| Relational Transformer (Diao & Loynd, ICLR 2023, arXiv:2210.05062) | Edge vector added to Q, K and V for each pair: `q_ij = n_i W_nQ + e_ij W_eQ`, the same for k and v | Yes, an MLP over (e_ij, e_ji, n_i, n_j) | O(N²·d) | CLRS-30 core 8: 81.3% against 42.3% for a re-tuned plain transformer. Without edge updates, 54.0%. With Working Memory Graphs on Sokoban (RL), error fell from 34% to 29% |
| GraphGPS (Rampášek et al., NeurIPS 2022, arXiv:2205.12454) | Each layer runs a local MPNN over real edges (GINE/GatedGCN, edge features) in parallel with global attention | Optional | O(N+E) local plus attention | **Removing the MPNN: ZINC 0.070→0.217 MAE. Removing global attention: 0.070→0.070** (Table 2). Attention helps elsewhere, but local edge passing carries the structure |
| TokenGT (Kim et al., NeurIPS 2022, arXiv:2207.02505) | Edges become tokens, with orthonormal node identifiers marking incidence | Yes, as tokens | O((N+E)²) | Competitive with Graphormer-style models, not better. At least as expressive as 2-IGN in theory |
| Exphormer (Shirzad et al., ICML 2023, arXiv:2303.06147) | Sparse attention over graph edges, an expander graph and virtual nodes | No | O(N+E) | Scales to large graphs. Matters only when N is large |
| Relation-aware self-attention (Shaw et al., NAACL 2018, arXiv:1803.02155) | Learned relation vectors added to keys and values | No | O(N²) | +1.3 BLEU over absolute positions on WMT En-De |
| RAT-SQL (Wang et al., ACL 2020, arXiv:1911.04942) | Shaw-style relation embeddings for schema-link and graph relation types | No | O(N²) | Spider 57.2% (+8.7 points). Relations are the main contribution |
| GREAT (Hellendoorn et al., ICLR 2020) | Edge-type bias on the query side, `(q_i + b_ij)·k_j`, typed edges over code tokens | No | O(N²) | Variable misuse: 76.4% against 67.7% (Transformer) and 64.0% (GGNN). Reached state of the art in roughly 64 hours against up to 240 hours for GGNN. Sandwich models (RNN or transformer plus message-passing layers) are about as strong: 75.8% |
| Relational deep RL (Zambaldi et al., ICLR 2019, arXiv:1806.01830) | Plain self-attention over entities, without edges | n/a | O(N²) | Box-World generalisation. 4 of 6 SC2 mini-games at grandmaster level |
| AlphaStar (Vinyals et al., Nature 575, 2019) | Transformer over up to 512 entities, with pointer-network selection of units. No explicit edges | n/a | O(N²) | Grandmaster level in StarCraft II |

There is no published card-game agent that uses a graph transformer over
targets. The nearest relevant RL evidence is RT inside WMG on Sokoban and the
entity transformers of Zambaldi and AlphaStar, which have no edges. So the
empirical case here comes from supervised relational tasks: CLRS, code and
molecules.

Three consistent findings follow:
1. **Explicit edges in every layer matter a lot when the answer depends on
   them.** The evidence is GPS without its MPNN (3× worse on ZINC), RT against a plain
   transformer (81% against 42%) and GREAT against a Transformer (+9 points). A
   plain transformer that must rediscover relations from content is the weak
   baseline in every comparison.
2. **How edges enter matters less than whether they enter repeatedly.** In
   Graphormer, bias against node-summing differs by about 2%, and GREAT (a bias) and the
   sandwich models (messages) tie. One-time injection before the trunk, the
   current Scene design, is the "via node" variant, applied once.
3. **Evolving edge state (EGT channels, RT edge updates) pays when edges are
   outputs or carry computation.** CLRS decodes pointers from edges, and RT drops
   from 81% to 54% without edge updates. Scene's arrows are static facts at one
   decision, and its edge-shaped offers (target, block, damage assignment) are
   scored at readout from their endpoints. Persistent edge state is not
   needed yet.

## Do edges get their own tokens? Do positional encodings matter?

**Tokens.** Usually not. Only TokenGT does it, and it needs node identifiers
to say which rows an edge joins. Those identifiers are positional encodings and
would break the exact equivalence between stacked copies. Edge tokens raise the
sequence from n to n+E (50→70, roughly 1.4× FFN cost), and attention has to rediscover
incidence. They pay when edges are numerous, carry state that must be read
out, or need to attend globally themselves. None of these applies to Scene
today. Keep "arrows cost zero rows".

**Positional and structural encodings.** Not needed, and harmful to stacking.
Laplacian, SVD and RWSE encodings exist to expose structure that a model cannot
otherwise see. In GPS, RWSE took ZINC from 0.113 to 0.070, but molecules are all
structure. Scene's graphs are tiny, have many isolated rows and are named
explicitly by arrows, and per-layer messages expose 1–k hop structure
directly. Where order means something (stack position, library position,
timestamps), it belongs in typed columns, which are already the design. A
Graphormer-like "centrality" (in-degree and out-degree per role) can be a cheap
column if a probe ever shows it is needed.

## Designs for Scene, ranked

Notation: packed rows `h ∈ R^{L×d}` (L = Σ n over the batch). Arrow `a` has
`s_a = arrow_source + offset`, `t_a = arrow_target + offset`, and a stack
count `c_r ≥ 1` per row (1 until stacking lands).

### 1. Per-layer arrow messages (GPS-style local MPNN, parallel to attention). Recommended

Compute the edge vector once per forward and share it across layers:

```
e_a = LN_e( programs[arrow_text_a] + words[arrow_role_a] + operand_a · w_op )        ∈ R^d
```

Each block ℓ, in pre-norm form:

```
h ← h + Attn_ℓ(LN1 h)                                 (unchanged jagged SDPA, + log c_j, below)
u = LN_m h
z_a = GELU( W_s u[s_a] + W_t u[t_a] + U e_a + b )       ∈ R^{d_m}   (gather E rows twice)
h ← h + index_add(t_a, c[s_a] · W_fwd z_a)              (to target)
       + index_add(s_a, c[t_a] · W_bwd z_a)             (to source)
h ← h + MLP_ℓ(LN2 h)
```

- The nonlinearity takes the target, the source and the consuming
  instruction jointly, so "which mode went to which creature" stays bound
  together. This is the plan's non-separability requirement, met again in
  every layer.
- The message reads `u`, the contextual state, so the spell row learns that its
  target *is attacking and tapped* after layer 1 or 2. The prompt reaches the
  spell through the `About` arrow, so the four-hop priority chain becomes about
  two message steps plus one attention step.
- Sum aggregation, weighted by the sender's count: three identical stacked attackers
  give the player three messages, exactly as unstacked rows would. Pre-norm
  absorbs fan-in. If one row can receive many arrows (a player
  attacked by 10), divide by √(1+in-degree) and record that as a fixed rule.
- `W_fwd` and `W_bwd` start at zero, so the arm starts as the plain trunk.
  This choice targets reliability, in the spirit of ReZero and zero-initialised residual branches.

Cost, counting MACs as the plan does (block ≈ 20nd² + 2n²d), with d_m = d:
per layer 5·E·d² (three input maps plus two output maps).

| | d = 160 | d = 384 |
| --- | --- | --- |
| Block (n = 50) | 26.4 M MAC | 149 M MAC |
| Messages (E = 20) | 2.6 M (+10%) | 14.7 M (+10%) |
| Params per layer: block / messages | 0.51 M / 0.13 M | 2.95 M / 0.74 M |

With d_m = d/2 these halve. The overhead in wall time will be dominated by a few small
gather and index-add kernels per layer, not FLOPs. That is negligible at learner
batch sizes, and visible only in single-scene CPU evaluation. `index_add` backward
uses atomics on CUDA, so summation order changes run to run but nothing semantic does.

Composition: the arrow indices are host-prepared, like `LiveTokens.index` and
`offsets`, so there is no device-scalar read. It works unchanged with packed
jagged CUDA attention, padded CPU evaluation, and an eventual MLX port (gather
and scatter-add only). Delete `to_target`, `to_source`, the
`about` field and its `self.about` projection; add an `About` arrow role from
prompt to row. The concatenated `operand` scalar becomes `w_op` inside `e_a`.

### 2. Arrow-biased attention (Graphormer/EGT/GREAT bias). Add only if design 1 is not enough

Per head h:

```
logit^h_ij = q_i·k_j / √d_h + log c_j + Σ_{a: s_a=i, t_a=j} β^h_fwd(e_a) + Σ_{a: s_a=j, t_a=i} β^h_bwd(e_a)
β = Linear(d → H)  (per layer, 2·d·H params)
```

Optionally add GREAT's query term `q_i · W^h e_a` on arrow pairs. EGT's sigmoid
gate is out, because it needs dense edge channels. FLOPs barely change. The cost is
in the kernel:

- **Jagged SDPA cannot carry it.** Torch 2.15's
  `nested/_internal/sdpa.py` raises `"Masks are not yet supported!"` for
  jagged inputs, as checked in this venv.
- **FlexAttention** on the packed `[1,H,L,d_h]` tensor works. Use a document
  `BlockMask` (`doc[q]==doc[kv]`), and a `score_mod` that adds `log c[kv]` and
  looks up `bias[q, kv − start[doc[kv]], h]` from a host-built `[L, n_max, H]`
  table holding E nonzeros per scene. The PyTorch team reports 90% of FA2 forward
  and 85% backward speed. The BlockMask has to be rebuilt per batch, once, and
  reused across layers. It requires `torch.compile`, and its 128-row blocks span about 2.5 scenes,
  so some masked work is wasted. Check that the bias table's gradient flows
  through a captured tensor on 2.15 before committing.
- **Padded detour:** scatter the packed rows to `[B, n_max]` only for the attention
  call, build a dense `[B,H,n,n]` float bias by `index_put` (512×8×64² ≈ 17 M
  entries), run SDPA's memory-efficient backend, and gather back. Projections and
  FFN stay packed, so most of the live-token speed-up (1.45–1.91× on L4)
  survives.

Use it only if design 1 binds reliably in the probe but learns slowly in
self-play. A bias changes *who attends to whom* but adds no content. Design 1
already moves the content.

### 3. Arrow tokens (TokenGT). Not recommended now

Each arrow becomes a row initialised from `e_a + W(h_s, h_t)`, with no attention
change and full jagged-SDPA compatibility. Rows rise from n to n+E, adding about 40% of block cost,
incidence has to be relearned after layer 0, and stacking needs care. Revisit
this design only if edge-level offers (multi-blocker damage, split targets) need evolving edge
state.

### Stacking now: `log(count)` inside the jagged kernel

`log c_j` is a per-key bias of rank 1, so it fits in the dot product:
`q̃_i = [q_i, √d_h, 0⁷]`, `k̃_j = [k_j, log c_j, 0⁷]`, and SDPA runs with
`scale = 1/√d_h`, padded to keep head width divisible by 8. Apply this after QK
RMS norm. It is exact, mask-free and works with flash or memory-efficient jagged
kernels. It makes attention-score FLOPs a factor (d_h+8)/d_h larger, under 1% of the block. Pairwise
arrow biases are not low-rank, which is why design 2 needs Flex or padding.

## Risks

- **Message scale.** Fan-in sums can dominate a row: gate them or use
  degree-normalised sums. Log the per-layer message norm against the row norm.
- **Shortcut reliance.** The model may route everything through arrows and
  generalise worse to unseen arrow roles. Keep identity dropout. The blanked-arrow
  control in the probe detects this.
- **Double counting with stacks.** The count weights above must match the plan's
  rule that identical rows have identical arrows. Test that a stacked scene equals its
  unstacked expansion to within floating-point error, logits and value both, for
  every design.
- **Eval latency.** Small kernels per layer on CPU. If it matters, fuse them with
  `torch.compile` or precompute row projections.
- **The probe misleads.** With 4 examples per update, a negative result
  says little. Fix it first.

## How to test it cheaply

1. **Repair the probe (local, USD 0).** Use batch ≥64 decisions, 3k–5k updates,
   LR warm-up, and 5 seeds per arm, with the same held-out printings and
   blanked control. Arms: baseline; design 1; design 1 on layer 0 only (does
   per-layer matter?); design 1 plus design 2 on the padded path. It **works** if design 1
   clears every held-out cell on ≥4/5 seeds where the baseline does not, and
   reaches 95% in fewer updates. The blanked control must stay at 20/40.
2. **Self-play arm (rented L4, under the USD 25 `--max-usd` cap).** Use the
   `tla_frontier` small recipe at w160l8 with 3 seeds per arm and identical
   budgets. Primary measure: head-to-head win rate of design 1 against the
   baseline at matched updates, over the full checkpoint grid, plus
   strength against fixed anchors. Secondary measures: seed spread (reliability) and learner
   samples/s. It **works** if head-to-head is above 55% with seed intervals
   clear of 50% at matched updates, or the arm reaches equal strength
   earlier in wall time, and throughput falls by less than 10%. A tie in strength
   with clearly smaller spread across seeds still counts as a win on reliability.
   Use design 2 only as a follow-up arm.

## Naming

"Edge" is the standard term in graph ML (GNN, GPS, EGT). "Relation" is
standard in relational RL, RAT-SQL and RT, and "message" is the standard MPNN
term. "Scene graph" has an established meaning in vision: objects plus
relationships parsed from an image (Johnson et al., CVPR 2015). Scene's use is
faithful to it, but expect that collision in searches. Keep `arrow` in code,
since it is the domain noun the engine emits. In docs, say "arrows (directed,
typed edges with attributes)" once, and call the new sublayer
"arrow messages".

## References

- Dwivedi & Bresson, A Generalization of Transformer Networks to Graphs, AAAI-21 DLG workshop. https://arxiv.org/abs/2012.09699
- Kreuzer et al., Rethinking Graph Transformers with Spectral Attention (SAN), NeurIPS 2021. https://arxiv.org/abs/2106.03893
- Ying et al., Do Transformers Really Perform Bad for Graph Representation? (Graphormer), NeurIPS 2021. https://arxiv.org/abs/2106.05234
- Hussain, Zaki & Subramanian, Global Self-Attention as a Replacement for Graph Convolution (EGT), KDD 2022. https://arxiv.org/abs/2108.03348
- Diao & Loynd, Relational Attention: Generalizing Transformers for Graph-Structured Tasks, ICLR 2023. https://arxiv.org/abs/2210.05062
- Rampášek et al., Recipe for a General, Powerful, Scalable Graph Transformer (GraphGPS), NeurIPS 2022. https://arxiv.org/abs/2205.12454
- Kim et al., Pure Transformers are Powerful Graph Learners (TokenGT), NeurIPS 2022. https://arxiv.org/abs/2207.02505
- Shirzad et al., Exphormer: Sparse Transformers for Graphs, ICML 2023. https://arxiv.org/abs/2303.06147
- Shaw, Uszkoreit & Vaswani, Self-Attention with Relative Position Representations, NAACL 2018. https://arxiv.org/abs/1803.02155
- Wang et al., RAT-SQL: Relation-Aware Schema Encoding and Linking for Text-to-SQL Parsers, ACL 2020. https://arxiv.org/abs/1911.04942
- Hellendoorn et al., Global Relational Models of Source Code (GREAT), ICLR 2020. https://openreview.net/forum?id=B1lnbRNtwr
- Zambaldi et al., Deep Reinforcement Learning with Relational Inductive Biases, ICLR 2019. https://arxiv.org/abs/1806.01830
- Vinyals et al., Grandmaster level in StarCraft II using multi-agent reinforcement learning, Nature 575 (2019). https://www.nature.com/articles/s41586-019-1724-z
- Loynd et al., Working Memory Graphs, ICML 2020. https://arxiv.org/abs/1911.07141
- Johnson et al., Image Retrieval using Scene Graphs, CVPR 2015. https://openaccess.thecvf.com/content_cvpr_2015/html/Johnson_Image_Retrieval_Using_2015_CVPR_paper.html
- He et al. (PyTorch), FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention, 2024. https://pytorch.org/blog/flexattention/
