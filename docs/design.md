# Design, measurements and validation

Background for [README.md](../README.md): what limits the speed, how the engine works, where the
code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB, measured on 2026-12-19 against the llama.cpp checkout next to this folder.

## The model

GGUF architecture `muse-glimmer`: 52 blocks, width 6656, vocabulary 202,048, no recurrent state.

- **Attention:** 32 query heads and 2 key/value heads of 128. Queries and keys are RMS-normalized
  per head. The attention output is multiplied by `sigmoid(attn_gate · x)` before the output
  projection.
- **Positions:** three of every four blocks see only the last 2,048 positions and use rotary
  positions on adjacent pairs of dimensions; every fourth block sees everything and has no
  positional signal at all.
- **Norms:** a norm before and after each sub-layer; the ones after use epsilon 1e-8.
- **FFN:** dense SwiGLU, 19,968 wide. 484M weights per block, nearly all of the model.
- **Ends:** the token embeddings are RMS-normalized; the logits are scaled by 0.196 and
  soft-capped at ±20 with tanh.

The **drafter** (GGUF architecture `dflash`, the variant with a selector) is a 5-block
non-causal model of the same width that shares the model's embeddings and output head.

- Its attention cache holds, for every position, keys and values computed from the hidden states
  the model had at the inputs of blocks 2, 14, 26, 38 and 50.
- One pass over `[last token, MASK × 15]` gives 16 candidates for each of the next 15 positions.
- Each block mixes neighbouring block positions with a small convolution whose coefficients are
  predicted per token.
- A low-rank pairwise table (the selector) scores each candidate given its predecessor. A
  softmax over the 16 scores is the probability of each candidate after that predecessor.
- It uses rotary positions on split halves of a head, unlike the model.

## What sets the speed

Generation passes after a 2K-token prompt, on a cool machine (after minutes of load they take
5–10% longer):

| Pass over | Q8_0 | Q8_0 before tiling: plain kernel / integer matmul | Q4_K_XL | Q4_K_XL, plain kernel |
|---|---|---|---|---|
| 1 token | 57 ms | 55 ms / – | 39 ms | 44 ms |
| 8 tokens | 57 ms | 93 ms / 83 ms | 39 ms | 72 ms |
| 16 tokens | 61 ms | 192 ms / 84 ms | 41 ms | 166 ms |
| 17 tokens | 68 ms | – | 50 ms | – |
| 24 tokens | 72 ms | – | 53 ms | – |
| 32 tokens | 74 ms | – | 55 ms | – |

- **A generation pass reads every weight once.** 28 GB in 55–58 ms is about 500 GB/s, the memory
  bandwidth of the GPU. Nothing makes a single-token pass of this file faster; llama.cpp takes
  54 ms.
- **Extra tokens in a pass cost arithmetic**, and a hand-written mat-vec kernel pays about 12 ms
  per token beyond the fourth: it decodes each 32-weight unit once and multiplies it with every
  token's activations at 8–9 TFLOPS.
- **Apple's matmul primitive accepts 8-bit weights directly** and is several times faster at
  the arithmetic. A Q8_0 row has a scale per 32 weights, so the primitive is called once per unit
  with K = 32 and the products are scaled and summed in registers (`d_mm8`).
- **The layout of the weights in memory decided whether that paid off.** With rows stored one
  after the other, each call read 32 bytes from each of 64 rows 7 KB apart, and a pass took 84 ms
  however many tokens it held. Stored tiled (`F_Q8T`: for each 64 rows, unit by unit, 64 scales
  then 64 × 32 codes), a call reads one contiguous 2 KB block and a pass takes 58–60 ms for 1 to
  16 tokens. The plain kernel is slower on tiled weights (71 ms for one token) and is no longer
  used for them.
- **4-bit weights go through the same primitive** as 4-bit unsigned tensors (`uint4b_format`),
  stored tiled the same way (`F_N4L`: per 64 rows and unit, 64 scales, 64 offsets, 64 × 32
  nibbles). A weight is `a·q + b`, so the kernel (`d_mm4_{8,16,24,32}`) adds `a` times the product
  and `b` times the sum of the unit's activations, fused directly into `d_resnorm` and
  `d_swiglu_xs`. Merging `[ffn_gate | ffn_up]` into one matrix (`LayerW::GU`) and splitting
  `ffn_down` (`6,656` rows = 104 tiles) 3 ways across K (`d_reduce3`, 312 threadgroups across M5
  Max's 40 GPU cores) brings a 16-token pass down to 41 ms on `Q4_K_XL` (45 ms in v0.1.0).
- **Bucketed passes up to 32 tokens (`BMAX = 32`).** Separate static-extent kernels are compiled
  for buckets of 8, 16 (2 SIMD groups), 24 and 32 rows (4 SIMD groups) with `relaxed_precision`.
  Passing the true step-function bucket cost (`passCost[1..32]`) to the tree selector avoids
  crossing the 16→17 or 24→25 cliffs on low-confidence prose while verifying deep 24–32 token
  chains on predictable code. The step is 9 ms from 16 to 17 tokens, so the larger passes pay
  only when about 20% more tokens are expected from them: over the benchmark requests the nodes
  deeper than 15 supplied under 2% of the accepted tokens. Files with weights the matmul kernels do
  not take (IQ2, IQ3) pay for those per token, so their cost is measured at both ends of each
  bucket and rises in between.
- **Fast 4-bit drafter + hybrid context 4-gram speculation.** Holding the drafter's linear layers
  and output head in 4-bit tiled `F_N4L`, finding top-16 candidates on the GPU (`k_topk16`,
  4-split across 60 threadgroups), and scoring the `Q8_0` selector with ARM NEON cuts a draft
  from 9–10 ms to 7–8 ms. 400 greedy tokens came out the same with the 4-bit drafter as with the
  8-bit one (`MG_DRAFT_Q8=1`), in 54 passes against 52. A 64K-bucket 2-way 4-gram index over the
  active context extends high-confidence depth-15 DFlash leaves out to depth 31, grafts ≥ 8-token
  suffix matches, and skips the draft altogether on verbatim multi-line code copies: 300 tokens
  copied from an 11K-token file take about 10 passes, 400–510 tok/s against 230–290 without the
  index (`MG_LOOKUP=0`).
- **Prompts in 8 bits with Metal 4.1.** FP16 `matmul2d` tops out near 50 TFLOPS: a ceiling of
  about 1,000 tok/s at 50.3 GFLOP per token, less the time to expand the weights (measured:
  690–780 tok/s in the test tool, 660–960 through the server in v0.1.0). Metal 4.1 (macOS 27)
  adds an `int8 × int8 -> int32` matmul, used here in `128 × 128` tiles with 8 SIMD groups
  (`k_gemm_i8`, `k_gemm_i8_h`), that runs at over 100 TOPS. Weights and activations are rotated
  with a 2-pass butterfly Hadamard transform (`B × 128` slices of width `D = 6,656` or
  `DQ = 4,096`) to spread their outliers before rounding; the activation side is fused into
  `k_resnorm_q8`, `k_quant_h_q8` and `k_act_q8`, the weight side is done once at load and kept
  (25 GB). Prompts run at 2,000–2,090 tok/s at 2K tokens, 1,760–1,790 at 11K and 1,560–1,600 at
  30K. The price is accuracy, see [Validation](#validation-against-llamacpp): logits 2.4–3.7%
  RMS from llama.cpp's instead of 0.4–0.8%. It is on by default on Macs with 80 GB or more;
  `--low-mem` keeps the FP16 path.

Selector confidence against what happened (400 greedy tokens, all 15 drafts verified): drafts
with confidence above 0.9 were right 98% of the time, 0.8–0.9: 79%, 0.5–0.8: about 58%,
0.3–0.5: 43%, below 0.3: 14%.

Things measured and dropped or fixed on the way:

- A norm kernel that walked a row with one SIMD group took 150 µs, 16 ms per pass over 104
  calls. Generation uses a 1,024-thread version (`d_resnorm`).
- Rescaling the running sum between units, to use the primitive's accumulate mode, was slower
  (96 ms) than scaling each unit's product into registers.
- Larger tiles for `d_mm8` (128 or 256 rows) were no faster than 64; 2 SIMD groups per tile beat
  1, 4 and 8.
- After a rejected draft, reusing what the previous draft said about the later positions instead
  of drafting again (saving the 9 ms) made generation 3–20% slower: those predictions are much
  worse than their probabilities claim once the text has left the drafted path.
- Prompt lookup (proposing what followed the last occurrence of the current tokens) on its own
  raised accepted tokens per pass by at most 3% on code-editing requests, because the drafter
  already copies well, and was first dropped. It is in the tree now for a different reason: a
  copy can be followed past the drafter's 15 positions, and while it holds no draft is needed.
  On the benchmark requests it adds little; when the model reproduces a long stretch of its
  context it is the difference between 90–150 and 400–500 tok/s.
- Bounds tests on the matmul primitive's tensors (`is_valid_element()` on each index in `d_mm8` /
  `d_mm4`) cost 4 ms per pass in the 24-row kernels. The kernels clamp the indices instead, which
  costs nothing measurable, and bound the tensor's capacity by the size of their own arrays.

## How the engine works

Two paths share the weights and the attention cache (`src/engine.mm`, `src/kernels.metal`).

1. **Prompt batches** (`forward_batch`): up to 4,096 tokens. On ≥ 80 GB Macs (`fastPrefill`),
   fused norms and activations emit 2-pass Hadamard-rotated INT8 tensors consumed directly by
   `128 × 128` INT8 GEMMs (`32 × 128` / `64 × 128` for ≤ 64-token turns); with `--low-mem` (or
   `MG_DUMP`), each block's packed weights are expanded to FP16 into one scratch buffer for FP16
   GEMMs. Attention is a static-extent flash-attention kernel (`k_attn_mpp`). Afterwards the
   drafter's keys and values for the batch are computed from hidden states tapped during the pass.
2. **Generation passes** (`run_pass`): 1–32 tokens straight from the packed weights using
   bucketed `d_mm8_*` / `d_mm4_*` kernels and 3-way Split-K on `ffn_down`. Attention over the
   unified 4-buffer KV cache (`bKVK, bKVV, bDKK, bDKV`) adapts its chunk size (`256..1024`) to
   keep all 40 GPU cores occupied, writing directly when `nChunks == 1`.
   The rows of a pass form a tree: row 0 is the token that is certain, every other row a
   candidate with a parent row. A row's position is the pass's position plus its depth, its keys
   and values are written at cache row "position of the pass + row", and it attends to the cache
   before the pass and to its ancestors only (a 32-bit mask per row in `d_attn_chunk`).
3. **Drafting** (`draft_block`, `build_tree`): the drafter's 5 blocks in 4-bit tiled `F_N4L`,
   4-split GPU `k_topk16` extraction, NEON `Q8_0` selector scoring, and hybrid DFlash + context
   4-gram tree construction up to depth 31.
4. **`append(token)`** moves to the child of the current row that holds the caller's token, if
   there is one: its logits are already there. Otherwise it drafts and runs a pass, after
   `k_compact` has moved the keys and values of the accepted path on the GPU from their rows to
   their positions. Sampling is the caller's, so the output is what token-by-token decoding would
   give.
5. **Prompt cache:** the caches are indexed by position and there is no other state, so
   `set_prompt` keeps the common prefix and evaluates the rest. Rows of rejected drafts are
   simply overwritten. Turns of ≤ 32 new tokens run in a single generation pass; 33+ tokens use
   `forward_batch`.

Start-up builds every pipeline, then at position 2,048 of a made-up prompt measures passes of 1,
2, 8, 16, 24 and 32 tokens (with both kernels where the plain one could win) and one draft, and
prints the table with `--verbose` (`*` marks sizes that use the matmul kernels). The sizes in
between are filled in as steps, since a pass costs what its bucket costs.

The attention caches are four buffers that grow by doubling, up to `--ctx` plus the space a batch
and a pass need; a context that would need a buffer larger than Metal allows on the machine is
refused with a message to lower `--ctx`. Dimensions the kernels take for granted (widths that are
multiples of 128, an FFN that is a whole multiple of the width) are checked when the file is
loaded.

Debugging aids, all environment variables: `MG_PROF=1` (stage times, `2` for per-kernel in
passes), `MG_STATS=1` (every draft's confidence and fate), `MG_DUMP=FILE` (activations of prompt
batches for `build/cmp_dump`; full-precision prompts only), `MG_LOW_MEM=1` (same as `--low-mem`),
`MG_LOOKUP=0` (no context lookup), `MG_DRAFT_Q8=1` (keep the drafter in 8 bits), `MG_MM8=0/1` (never / always use the integer matmul), `MG_TILED=0` (store 8-bit rows untiled),
`MG_DRAFT_BIAS=x` (scale the drafter's probabilities), `MG_TREE=0` (verify the best chain only),
`MG_TREE_DRY=1` (report how many tokens a chain and trees of 15, 31 and 63 nodes would have had
accepted).

## Code layout

| File | What |
|---|---|
| `src/engine.mm`, `src/engine.h`, `src/kernels.metal` | the model and its drafter on Metal |
| `src/weights.h`, `src/quant_tables.h` | GGUF tensor formats to packed rows |
| `src/vision.mm`, `src/kernels_vision.metal` | image encoder (50-block ViT, window attention, 2-D rotary positions, pixel shuffle, MLP adapter) |
| `src/tokenizer.cpp`, `src/chat.cpp` | tokenizer; prompt renderer and streaming output parser |
| `src/server.cpp`, `src/sampler.cpp`, `src/main.cpp` | HTTP API, sampling, options |
| `src/mg_test.cpp`, `src/vision_test.cpp`, `tools/cmp_dump.cpp` | developer tools |
| `ref/tools/*.cpp` | reference programs that link llama.cpp (logits, activations, image embeddings) |
| `tests/` | tokenizer, chat, sampler and API tests |

## Validation against llama.cpp

- **Activations:** on a 51-token prompt every block's output matches llama.cpp's to 0.03–0.11%
  RMS (`MG_DUMP` + `ref/tools/ref_dump`).
- **Logits and greedy text**, llama.cpp without a drafter and with a full-precision cache.
  Logit RMS difference (KL divergence) after the prompt, with prompts at full precision
  (`--low-mem`) and in 8 bits (the default on ≥ 80 GB):

  | File, prompt | Full precision | 8-bit prompt | Greedy tokens identical |
  |---|---|---|---|
  | Q8_0, 51 tokens | 0.04% (0.0000006) | 1.4% (0.0008) | 48 of 48 |
  | Q8_0, 2,035 tokens | 0.6% (0.00008) | 2.4% (0.0039) | 48 of 48 |
  | Q4_K_XL, 2,035 tokens | 0.4% (0.00005) | 2.5% (0.0017) | 48 of 48 |
  | UD-IQ2_XXS, 2,035 tokens | 0.8% (0.0003) | 3.7% (0.043) | 48 of 48 |

  The 48 tokens are the same on both paths.
- **8-bit prompts against full precision, longer runs (Q8_0):** 400 greedy tokens after the
  2,035-token prompt are the same for 80 tokens and differ after that; 300 greedy tokens after an
  11K-token prompt (a copy of part of it) are identical.
- **Tree drafting and lookup:** with prompts at full precision, 400 greedy tokens after the
  2,035-token prompt and 300 after the 11K-token one (Q4_K_XL) are identical with and without the
  drafter.
- **Consistency at 30K tokens** (v0.1.0): the same 32 greedy tokens whether the last tokens of
  the prompt went through a batch or through passes, and with or without the drafter.
- **Prompt cache** (`mg-test --cachetest`): after generating, re-sending, extending and editing
  a 2K prompt, logits equal those of a fresh run to 0.03–0.13% RMS at full precision. With 8-bit
  prompts they differ by 0.7–1.6% in most cases, 4.1% in one (Q8_0, going back deep) and 10.5% in
  another (Q4_K_XL, extending; KL 0.0003): cached and new parts of the prompt have then gone
  through different arithmetic. The most likely token was the same in every case.
- **The drafter was not compared with llama.cpp's implementation directly.** Its first proposal
  is accepted about 90% of the time on greedy text, and llama.cpp reports 46–84% acceptance over
  its drafts on the benchmark requests; drafts never change the output either way.
- **Tokenizer:** 45,318 strings, 4.06M tokens, no mismatch with `llama-tokenize`.
- **Prompt renderer:** 5,077 cases (and three runs of 21,077) against the model's Jinja template
  under jinja2, no mismatch; a rendered chat prompt has the same 154 tokens as llama-server's.
- **Image encoder:** token counts match for nine image shapes; per-block activations agree to
  0.05–0.2% through block 28; final embeddings differ by 1–5% RMS for most images and 23% for one,
  as much as llama.cpp's CPU and GPU backends differ from each other (see the README).
- **End to end:** chat, streaming, a tool-call round trip and an image description were run by
  hand against the real model; the image description again on both prompt paths.
