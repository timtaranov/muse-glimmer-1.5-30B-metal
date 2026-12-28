# Design, measurements and validation

Background for [README.md](../README.md): the measurements in detail, memory use, how to run the
server, what limits the speed, how the engine works, where the code is, and how it was checked
against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB, measured on 2026-12-19 (v0.2.0) and 2026-12-23 against the llama.cpp checkout next to
this folder.

## Measurements

The single-request tables in the README were measured on 2026-12-23 (2.4K and 40K tokens on Q8_0 and Q4_K_XL again on 2026-12-27, with
`--fast`; the ranges cover both days) through the chat API (`reasoning_effort: low`,
greedy): llama.cpp source code of the given length with one of two requests (write a function in the
same style; list the first ten functions), 256 tokens each, one server after the other. Prompt speeds
are those of the first request; the second one reuses its cache. Every case was run once, except that
Q4_K_XL at 2.4K and 40K tokens was run twice here (the ranges cover both runs) and llama.cpp's prompts at 2.4K and 40K tokens were run with and without the drafter, which gives the
ranges. To spare the machine, 100K tokens were run only with Q4_K_XL on both programs and Q8_0 on this
one. llama.cpp (the `llama-server` build in `../llama.cpp`, all layers on the GPU) ran with
`--spec-type draft-dflash --spec-draft-n-max 3 -fa on -ctk q8_0 -ctv q8_0` and the same Q8_0 drafter.

**Modes and versions**, Q4_K_XL with the drafter, same requests:

| | Prompt, 2.4K / 40K tokens | Generation, 2.4K | Generation, 40K | Memory after 40K |
|---|---|---|---|---|
| default | 2,040 / 1,600–1,650 tok/s | 78–93 tok/s | 70–118 tok/s | 46 GB |
| `--low-mem` | 1,660 / 1,470 tok/s | 79–105 tok/s | 68–121 tok/s | 23 GB |
| `--precise` | 1,000 tok/s / not run | 91–109 tok/s | not run | 20 GB (after 2.4K) |
| `--kv8` | 2,050 / 1,690 tok/s | 76–115 tok/s | 69–111 tok/s | 44 GB |
| before the Q4_K layout | 2,040 / 1,560 tok/s | 81–95 tok/s | 63–107 tok/s | 47 GB |
| v0.2.0 | 2,040 / 1,540 tok/s | 75–88 tok/s | 61–102 tok/s | 47 GB |

Single requests vary too much to rank the modes by generation speed: the same settings differ by up to
50% between runs, because start-up timings change how the drafts are cut. A steadier comparison is 400
greedy tokens after a 2K prompt, the two versions alternating three times: 109–110 tok/s with the Q4_K
layout, 103–104 before it. v0.2.0's `--low-mem` ran at full precision, at 700–900 tok/s. `--kv8` saves
memory. It makes 40K-token prompts about 3–5% faster (1,690 against 1,600–1,650 tok/s, one run against
two); at 2.4K and 16K tokens the gain is under 1%, and generation is not measurably faster.

**Other kinds of requests** (v0.2.0, 2026-12-19, not repeated since). Generation in tokens per second, 200–500 tokens. Each request ran with greedy and with default sampling
(temperature 1); a cell is the mean of those, over two runs for this server and one for llama.cpp:

| Request | `UD-Q4_K_XL` | llama.cpp | `Q8_0` | llama.cpp |
|---|---|---|---|---|
| Write a new function after a 1.9K-token source file | **90** | 42 | **62** | 32 |
| The same after a 9.8K-token file | **69** | 39 | **54** | 31 |
| The same after a 34K-token file | **57** | 30 | **73** | 22 |
| Add comments to 120 lines of a 2.4K-token file, print them back | **153** | 52 | **113** | 36 |
| Write an LRU cache class in Python | **110** | 55 | **111** | 43 |
| Rewrite a function without recursion, add unit tests | **131** | 54 | **93** | 40 |
| Word problem, show the work (not code) | **149** | 53 | **100** | 42 |
| 300-word explanation (prose) | **65** | 36 | **52** | 30 |

What these numbers depend on:

- **Generation varies a lot** with the text and with how warm the machine is: the four
  measurements behind a cell are mostly within 10–25% of it, and those of the Q8_0 row after the
  34K-token file ran from 54 to 102 tok/s. By file, the requests gave 57–153 tok/s on
  `UD-Q4_K_XL` and 54–113 on `Q8_0`.
- **Why it varies:** a generation pass reads every weight once whatever it computes, and checks
  up to 31 candidate tokens for that price. A pass of up to 16 tokens takes 32–36 ms with
  Q4_K_XL and 53–55 ms with Q8_0; one of 17–32 tokens 49–50 and 62–65 ms (longer contexts and a warm
  machine add to that). The drafter runs in about 6 ms and proposes 16 candidates for each of the next 15 positions; the pass checks the tree
  of them that is expected to yield the most tokens per second. Predictable text (edits,
  boilerplate, step-by-step arithmetic) gets about 6–8 tokens per pass, prose about 3.
- **Copying:** when the model reproduces a stretch of its context word for word, the candidates
  come from the context itself and the drafter is skipped: 300 tokens of an 11K-token file came
  back in about 10 passes, at 400 (Q8_0) and 510 (Q4_K_XL) tok/s.
- **Without the drafter** the files generate at 28–31 (Q4_K_XL) and 18–19 (Q8_0) tok/s; llama.cpp does
  28–33 and 18–19.
- **IQ2_XXS:** half of its weights are not a plain 4-bit code, so its multi-token passes use a
  slower kernel. On the benchmark requests it generates at 42–74 tok/s, llama.cpp at 35–59
  (0.9–1.4x).
- **Prompt processing** is 2.5–3.2x llama.cpp in 8 bits. At full precision (`--precise`) it is about
  1,000 tok/s, 1.5–1.6x llama.cpp.
- **Follow-up turns** reuse the cached conversation whatever was edited: the caches are indexed
  by position, so going back costs nothing. Adding 50–300 tokens to a cached conversation takes
  0.08–0.25 s before the first token; up to 32 new tokens take one generation pass.
- **Sampling temperature matters for speed:** a candidate is used only if it is the token that
  gets sampled, so lower temperatures usually accept more.

## Model files and memory

- **Which file:** `UD-Q4_K_XL` is the fastest, `Q8_0` the most faithful and 15–45% slower.
  `UD-IQ2_XXS` loads but generates slower than Q4_K_XL. The Q4_K_M image encoder is refused: it stores
  Q4_1 tensors. Any model file works with the Q8_0 drafter.
- **NVFP4** files load, but their weights are not on an even grid and are converted to the engine's 4-bit
  format, which loses accuracy: 8.1% RMS from llama.cpp at full precision after 2,035 tokens, against
  0.3% for Q4_K_XL, and the greedy text parts from llama.cpp's after 6 tokens. `MG_FORCE_Q8=1` holds
  them in 8 bits instead (2.0%). Q4_K_XL is as small and has neither problem.
- **Weights:** memory use is about the size of the model file (IQ2_XXS up to 60%
  more: 2–3 bit weights are held as 4-bit; Q4_K weights take what they take in the file), plus ~2 GB for the
  drafter (held as 4-bit) and 2–4 GB for the image encoder.
- **8-bit copies:** on Macs with 80 GB or more, add 25 GB for
  [8-bit prompt processing](#8-bit-prompt-processing), whatever the model file. `--low-mem`
  makes them block by block in a 0.27 GB buffer and `--precise` does without them. Files with weights
  outside the plain 8-bit and 4-bit formats (IQ2, IQ3) use full precision with `--low-mem`.
- **Conversations:** those on the GPU take what their context needs, see [below](#several-conversations). Those set aside take an eighth of the Mac's memory at
  most, never more than 16 GB, or 4 GB with `--low-mem`.
- **Context:** the attention cache takes 73 KB per token of context with the drafter (53 KB
  without): 0.75 GB at 10K tokens, 7.3 GB at 100K. `--kv8` halves that.

## Running the server

For a coding agent on another machine, start the server with `--host 0.0.0.0 --api-key KEY`.

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. Up to eight requests run [at the same time](#several-conversations); others queue.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

`./run.sh [options]` rebuilds if sources changed and then starts the server. It looks in
`./models/` and next to this folder for these files, unless told otherwise:

| File | Role | Option / variable to choose another |
|---|---|---|
| `Muse-Glimmer-1.5-30B-Q8_0.gguf` | the model | `--model`, `MUSE_MODEL` |
| `Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf` | drafter | `--draft-model`, `MUSE_DRAFT` |
| `Muse-Glimmer-1.5-30B-mmproj-BF16.gguf` | image encoder | `--mmproj`, `MUSE_MMPROJ` |

So `./run.sh --verbose --model ../Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` starts the fast file with
drafter and encoder. Startup takes 9–20 seconds once the files are in the page cache (Q4_K_XL
9, Q8_0 and IQ2_XXS about 20): loading the weights, making their 8-bit copies, building GPU
pipelines and measuring what generation passes cost on this machine.

## Chat behaviour

- Sampling defaults come from the model file: temperature 1.0, top-k 64, top-p 0.95.
- The model always reasons. `reasoning_effort` `low` / `medium` / `high` / `xhigh` set its
  "reasoning strength" to 8 / 32 / 256 / 512 (default `xhigh`; `minimal` and `max` are aliases of
  the ends). There is no off switch in the model's template: `"enable_thinking": false` and
  `"reasoning_effort": "none"` mean `low`.
- The model addresses each message to a recipient. Messages to itself are returned as
  `reasoning_content`; interim updates and the final answer as `content`; tool invocations as
  `tool_calls`, with arguments typed by the tool's JSON schema.
- `max_tokens` counts the message headers the model writes (3 tokens per message). The system
  message the template always adds is about 150 tokens.
- `tool_choice` other than `none`, and `response_format`, are not enforced: there is no
  grammar-constrained output. A JSON schema in `response_format` is shown to the model.
- Extra request fields (top level or in `chat_template_kwargs`): `current_date` (default today),
  `cutoff_date`, `enable_thinking`, `add_generation_prompt`.
- Special-token text inside request content is never treated as a control token.

## Images

With an image encoder loaded (`--mmproj`), send images as base64 `data:` URLs in the usual OpenAI
form:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What is in this picture?"}]}
```

Any format macOS can decode works. An image costs one token per 28 × 28 pixels plus two: 258
tokens for 448 × 448, 1,026 for 896 × 896. Larger images are scaled down to `--image-max-tokens`
(default 1024, up to 4096); small images are not enlarged. Encoding takes 0.03 s for 16 tokens,
0.11 s for 256, 0.5 s for 1,024 and 4.3 s for 4,095; after that the image is part of the cached
conversation. The BF16 and Q8_0 encoder files load; the Q4_K_M one does not (it stores Q4_1
tensors).

## 8-bit prompt processing

Prompts are processed with a second copy of the weights rounded to 8 bits (kept in memory on Macs
with 80 GB or more, made block by block with `--low-mem` and on smaller ones), and with activations rounded to 8 bits too, using the integer matrix multiply that
Metal 4.1 added. Both are rotated first (a Hadamard transform) so that rounding loses less. That
makes prompt processing about twice as fast as at full precision and is what the prompt
speeds in the README are. It is on by default and has a cost in accuracy:

- **What is affected:** the attention cache that a prompt leaves behind is slightly different
  from the exact one, and everything generated afterwards reads it. Generation itself always
  uses the weights of the model file as they are, and new text of up to 32 tokens is processed
  exactly.
- **How much:** after a 2,035-token prompt the logits differ from llama.cpp's by 1.8% RMS with Q4_K_XL
  and 2.9% with Q8_0 (KL divergence 0.002). At full precision the same comparison gives 0.3%
  (KL below 0.00004).
- **Over longer text:** mean KL divergence from v0.2.0 at full precision over 128 teacher-forced steps
  (Q4_K_XL), and in brackets the steps in which the most likely token changed:

  | | after 2K tokens | after 16K tokens |
  |---|---|---|
  | default | 0.0007 (0) | 0.0012 (2) |
  | `--low-mem` | 0.0005 (0) | 0.0019 (3) |
  | `--precise` | 0.00002 (0) | 0.00006 (0) |
  | `--kv8` | 0.0012 (0) | 0.0023 (6) |
  | `--precise --kv8` | 0.0012 (1) | 0.0015 (2) |
  | v0.2.0 default | 0.0005 (0) | 0.0012 (2) |

- **What it does to the text:** the first 48 greedy tokens were the same as llama.cpp's with
  Q4_K_XL and Q8_0; IQ2_XXS parted from it after 35 (48 of 48 with `--precise`), and Q8_0 with
  `--low-mem` after 19. Over a longer run the text does part from what full precision gives: in one test of
  400 greedy tokens (Q8_0) it was the same for 80 tokens and different after that, as it would
  be after any small change of the logits.
- **It is less repeatable:** the same conversation gives slightly different logits depending on
  how much of it was already cached, since cached and new parts may have gone through different
  arithmetic. Four ways of arriving at the same 2K-token prompt differed by 0.8–1.1% RMS (Q4_K_XL) (the
  most likely token was the same in each); at full precision they agree to 0.05–0.17%, 1.4% in one case.
- **To turn it off** start the server with `--precise`: prompts run at about 1,000 tok/s and the server
  takes 25 GB less memory. Up to v0.2.0 that was what `--low-mem` did.

## 4-bit generation (`--fast`)

`--fast` holds the layer matrices and the output head in 4 bits for generation when the file stores them with more. With `Q8_0` that is
every matrix, 12 GB less to keep and to read per pass. Weights that are already 4 bits or fewer stay as they are, so
Q4_K_XL and IQ2_XXS run at their normal speed.

- **Speed**, `Q8_0`: 84–106 instead of 58–63 tok/s with the drafter at 2.4K tokens, 70–102 instead of 54–77 at 40K (same day, one run each); without
  it 27–28 instead of 18–19.
- **Accuracy**, `Q8_0`, against the default over 128 teacher-forced steps after 2K tokens: mean KL divergence 0.019, the most likely
  token changed 7 times. The greedy text parted from llama.cpp's after 6 tokens (48 of 48 the same by default).
- **Prompts** still use 8-bit copies made from the original weights. With `--low-mem` they are made from the 4-bit
  ones: the logits after a 2K-token prompt are then 8.5% RMS from llama.cpp's instead of 3.4%.

## Several conversations

The engine has several slots on the GPU, each with its own conversation: attention caches, the drafter's caches and the index for context
lookup. `-np N` sets their number, 1 to 12; `auto`, the default, is 8 on Macs with 96 GB of memory or more, 6 with 64 GB or with `--low-mem`, and 4 below
that. Requests beyond that wait in a first-come, first-served queue; one whose client goes away leaves it. One thread runs the engine.

- **One to three requests** with the drafter loaded take turns: each gets one drafted pass with all its accepted tokens, then the next. A pass costs
  nearly the same for 1 and 16 tokens, so with few requests drafts fill it better than other requests do.
- **Four or more**, or two or more without the drafter, are generated as a batch: each pass evaluates one token of every answer, without drafts. The weights are read once per pass for all of
  them, which is where the gain comes from. The drafter's caches are kept up to date, so drafting resumes when fewer are left.
- **Prompts** are processed one at a time, ahead of generation. Running answers pause meanwhile.
- **Choosing a slot.** A request takes the idle slot that shares the longest beginning with it (at least 64 tokens), else an empty one, else that of an idle conversation: first of those
  whose last answer ended normally, then the least recently used. What it displaces is set aside (`--sessions`, 3 by default).
- **Expiry.** A conversation is dropped after some time without use, in a slot or set aside, the latest one included: 2 minutes when its last answer
  ended normally (`MG_STASH_STOP_TTL_S`, in seconds), so that finished subagents free their memory soon, and 5 minutes when it ended in a tool call or
  at the token limit (`MG_STASH_TTL_S`). 0 turns either off. The server cannot tell a subagent from a chat waiting for its user.
- **Status line.** While it is working, the server prints speeds, running requests and memory use every 3 seconds; `MG_STATS_INTERVAL_S` changes that,
  0 turns it off.

Measured on 2026-12-27 with the drafter loaded. Distinct 1.8K-token prompts sent at once, 300 greedy tokens each. "Generation" is all answers added up without the time the
prompts took; "all" is the time until the last answer was complete. One or two runs each:

| Q4_K_XL | 2 requests | 3 requests | 4 requests | 8 requests |
|---|---|---|---|---|
| taking turns, generation | **93–95 tok/s** | **85** | 84 | |
| batch, generation | 47–52 tok/s | 77 | **102–106** | **201–202** |
| taking turns, all | **8.2–8.3 s** | **13.6 s** | 18.3 s | |
| batch, all | 13.6–15.0 s | 15.0 s | **15.7–16.0 s** | **20.3–21.1 s** |
| v0.3.0 (one after the other), all | 9.5 s | | 20.2 s | 39.0 s |

The bold figures are what the server does. With Q8_0, turns and batch take 12.5 and 18.5 s for two requests, 18.1 and 19.9 s for three, 24.1 and 21.0 s for four.

Against llama.cpp (`llama-server -np 8 -c 65536 -fa on`, build of 2026-12-19, all layers on the GPU), the same requests streamed to both. This counts the tokens that arrive
while all eight are generating; the last column is all answers divided by the time for the whole set. Two runs each here, one or two with llama.cpp:

| File | Server | 8 requests | 8 requests, with prompts |
|---|---|---|---|
| Q8_0 | default | 137–140 tok/s | 90–91 |
| | `--fast` | 203–204 tok/s | 113–115 |
| | llama.cpp | 114 tok/s | 49 |
| UD-Q4_K_XL | default | 201–202 tok/s | 113–115 |
| | llama.cpp | 132–134 tok/s | 52–53 |
| | llama.cpp, `draft-dflash` | 68 tok/s | 38 |
| UD-IQ2_XXS | default | 96–97 tok/s | 69–71 |
| | llama.cpp | 146 tok/s | 54 |

With Q4_K_XL and the drafter:

| | Result |
|---|---|
| Single request | same tokens as v0.3.0 (8 of 8 answers of 300 tokens) |
| Three in turns, eight in a batch, against each alone | the same 300 tokens for 2 of 3 and 5 of 8, the others part after 42–202 at a near-tie; log-probabilities up to there differ by at most 0.0034 on average, as when a request is repeated |
| 2,200-token answer with three short requests during it | 112 instead of 114 tok/s |
| Those short requests, from sending to complete answer | 0.6–1.0 s (v0.3.0: 12–21 s) |
| Pause of a running answer while a 41K-token prompt is processed | 29 s (v0.3.0 finished the answer first) |
| Four subagents at once with 12K tokens in common, first turn | 12,670, 465, 476 and 471 tokens evaluated |
| Their second turn | 17–85 tokens evaluated, 0.05–0.12 s each (v0.3.0: about 500, 0.4–0.5 s) |
| Return to a 60K-token conversation after an unrelated request | 0.16 s (47 s to evaluate it) |
| Edit in the middle of a 41K-token conversation | the 20,878 tokens after it evaluated, 15 s |
| Memory after eight short conversations | 48 GB (v0.3.0: 43 GB) |

## Limitations in detail

- One model architecture. Text and images only: video
  parts return 400. Images must be sent inline (base64).
- Output follows llama.cpp closely but not bit for bit. Against llama.cpp with a full-precision
  attention cache, logits differ by 0.04–0.8% RMS at full precision (`--precise`) and by 1.4–3.7%
  with the default [8-bit prompt processing](#8-bit-prompt-processing). Greedy continuations of
  48 tokens were identical to llama.cpp's in every run tried with `--precise` (Q8_0 at 51 and 2,035
  tokens of prompt, Q4_K_XL and IQ2_XXS at 2,035), and in the default mode except with IQ2_XXS, which
  parted after 35. The `llama-server` setup used for the
  [measurements](#measurements) has an 8-bit attention cache, so its text differs from both.
- Tested to 103K tokens of context. Longer contexts should work up to `--ctx` but were not run.
- The output parser was written from llama.cpp's parser for this model and tested on scripted
  output and by hand on the real model, not differentially against llama.cpp.
- Image embeddings are within 1–5% RMS of llama.cpp's for most images (23% on one two-window
  image). llama.cpp's own CPU and GPU backends differ from each other by as much: a few tokens
  carry very large activations in the last encoder blocks.
- Not done: exact NVFP4 weights; a fast multi-token pass for IQ2 and IQ3 files (8-bit and plain 4-bit
  weights go through Apple's integer matrix multiply, those formats do not).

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
| 1 token | 53 ms | 55 ms / – | 32 ms | 44 ms |
| 8 tokens | 54 ms | 93 ms / 83 ms | 35 ms | 72 ms |
| 16 tokens | 55 ms | 192 ms / 84 ms | 36 ms | 166 ms |
| 17 tokens | 62 ms | – | 49 ms | – |
| 24 tokens | 62 ms | – | 49 ms | – |
| 32 tokens | 65 ms | – | 50 ms | – |

- **A generation pass reads every weight once.** 28 GB in 53–55 ms is about 520 GB/s, the memory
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
  then 64 × 32 codes), a call reads one contiguous 2 KB block and a pass takes 53–55 ms for 1 to
  16 tokens. The plain kernel is slower on tiled weights (71 ms for one token) and is no longer
  used for them.
- **4-bit weights go through the same primitive** as 4-bit unsigned tensors (`uint4b_format`),
  stored tiled the same way (`F_N4L`: per 64 rows and unit, 64 scales, 64 offsets, 64 × 32
  nibbles). A weight is `a·q + b`, so the kernel (`d_mm4_{8,16,24,32}`) adds `a` times the product
  and `b` times the sum of the unit's activations, fused directly into `d_resnorm` and
  `d_swiglu_xs`. Merging `[ffn_gate | ffn_up]` into one matrix (`LayerW::GU`) and splitting
  `ffn_down` (`6,656` rows = 104 tiles) 3 ways across K (`d_reduce3`, 312 threadgroups across M5
  Max's 40 GPU cores) brought a 16-token pass down to 39 ms on `Q4_K_XL` (45 ms in v0.1.0).
- **Q4_K weights keep the file's two-level scales** (`F_Q4KT`): per 64 rows and 256 weights, 64 pairs of
  half-precision scales, then for each unit of 32 weights 64 pairs of 6-bit factors and the nibbles.
  That is 4.625 bits per weight instead of the 5 of `F_N4L`, 17.0 GB instead of 18.3 with the drafter,
  and nothing is rounded a second time. The kernels (`d_mm4k_{8,16,24,32}`) multiply the two levels while
  summing; computing the products in threadgroup memory first was no faster. Passes of up to 16 tokens
  take 2–5 ms less; those of 17–32 tokens take the same to about 4 ms more, varying between runs. A single
  token has its own mat-vec kernel (`d_mv1_q4kt`), which takes Q4_K_XL without a drafter from 24–26 to
  28–31 tok/s. Other 4-bit formats still use `F_N4L`.
- **The attention projections are split in two across K** in generation passes, like the FFN ones
  (`MG_SK_ATTN=0` turns that off).
- **Bucketed passes up to 32 tokens (`BMAX = 32`).** Separate static-extent kernels are compiled
  for buckets of 8, 16 (2 SIMD groups), 24 and 32 rows (4 SIMD groups) with `relaxed_precision`.
  Passing the true step-function bucket cost (`passCost[1..32]`) to the tree selector avoids
  crossing the 16→17 or 24→25 cliffs on low-confidence prose while verifying deep 24–32 token
  chains on predictable code. The step from 16 to 17 tokens is 13 ms with Q4_K_XL and 7 ms with
  Q8_0, so the larger passes pay only when about 30% and 10% more tokens are expected from them: over the benchmark requests the nodes
  deeper than 15 supplied under 2% of the accepted tokens. Files with weights the matmul kernels do
  not take (IQ2, IQ3) pay for those per token, so their cost is measured at both ends of each
  bucket and rises in between.
- **Fast 4-bit drafter + hybrid context 4-gram speculation.** Holding the drafter's linear layers
  and output head in 4-bit tiled `F_N4L`, finding top-16 candidates on the GPU (`k_topk16`,
  4-split across 60 threadgroups), and scoring the selector with ARM NEON (`Q8_0`, and `BF16` as in the NVFP4 drafter)
  cuts a draft from 9–10 ms to about 6 ms. 400 greedy tokens came out the same with the 4-bit drafter as with the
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
  `--precise` keeps the FP16 path.

Selector confidence against what happened (400 greedy tokens, all 15 drafts verified): drafts
with confidence above 0.9 were right 98% of the time, 0.8–0.9: 79%, 0.5–0.8: about 58%,
0.3–0.5: 43%, below 0.3: 14%.

Things measured and dropped or fixed on the way:

- A norm kernel that walked a row with one SIMD group took 150 µs, 16 ms per pass over 104
  calls. Generation uses a 256-thread version (`d_resnorm`).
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
   `128 × 128` INT8 GEMMs (`32 × 128` / `64 × 128` for ≤ 64-token turns); with `--low-mem` the
   INT8 weights of each matrix are made in a scratch buffer right before use (`k_xhad_*`); with `--precise` (or
   `MG_DUMP`), each block's packed weights are expanded to FP16 into one scratch buffer for FP16
   GEMMs. Attention is a static-extent flash-attention kernel (`k_attn_mpp`) that serves the 16 query heads of 4 tokens at a time.
   With `--kv8` its variant (`k_attn_mpp8`, 2 tokens at a time) also rounds the queries of prompt batches to
   8 bits and multiplies them with the 8-bit keys in integers; generation passes keep FP16 queries. Kernels that
   do not depend on each other overlap, with barriers between those that do (`MG_SERIAL=1` turns that off). Afterwards the
   drafter's keys and values for the batch are computed from hidden states tapped during the pass.
2. **Generation passes** (`run_pass`): 1–32 tokens straight from the packed weights using
   bucketed `d_mm8_*` / `d_mm4_*` / `d_mm4k_*` kernels and 3-way Split-K on `ffn_down`. Attention over the
   unified 4-buffer KV cache (`bKVK, bKVV, bDKK, bDKV`) adapts its chunk size (`256..1024`) to
   keep all 40 GPU cores occupied, writing directly when `nChunks == 1`.
   The rows of a pass form a tree: row 0 is the token that is certain, every other row a
   candidate with a parent row. A row's position is the pass's position plus its depth, its keys
   and values are written at cache row "position of the pass + row", and it attends to the cache
   before the pass and to its ancestors only (a 32-bit mask per row in `d_attn_chunk`).
   With several requests (`forward_slots_batch`) a pass holds one row per request instead: the matrices are multiplied once
   for all rows, attention runs per request on its own caches, and the drafter's caches are filled as well.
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
   `forward_batch`. A request can also start from a copy of the beginning it shares with a conversation in
   another slot. When a request takes over a slot and shares less than half of the conversation in it, that conversation's
   caches are copied aside (up to `--sessions`, within the memory limit, least recently used dropped
   first) and copied back when a request continues it. Setting aside a 41K-token conversation (3 GB)
   added about 0.2 s to the unrelated request; returning to it took 0.07 s.

Start-up builds every pipeline, then at position 2,048 of a made-up prompt measures passes of 1,
2, 8, 16, 24 and 32 tokens (with both kernels where the plain one could win) and one draft, and
prints the table with `--verbose` (`*` marks sizes that use the matmul kernels). The sizes in
between are filled in as steps, since a pass costs what its bucket costs.

The attention caches are four buffers per slot. They start at 8,192 tokens and grow to 16,384, then by 8,192 at a time and from 65,536 by 16,384, up to `--ctx` plus the space a batch
and a pass need; a context that would need a buffer larger than Metal allows on the machine is
refused with a message to lower `--ctx`. Dimensions the kernels take for granted (widths that are
multiples of 128, an FFN that is a whole multiple of the width) are checked when the file is
loaded.

Debugging aids, all environment variables: `MG_PROF=1` (stage times, `2` for per-kernel in
passes), `MG_STATS=1` (every draft's confidence and fate), `MG_DUMP=FILE` (activations of prompt
batches for `build/cmp_dump`; full-precision prompts only), `MG_LOW_MEM=1` (same as `--low-mem`), `MG_KV8=1` (same as `--kv8`;
ignored with `MG_DUMP`), `MG_SESSIONS=N` (same as `--sessions N`), `MG_FAST=1` (same as `--fast`), `MG_PRECISE=1` (same as `--precise`), `MG_PARALLEL=N` (same as `-np N`),
`MG_DRAFT_TURNS=N` (up to N requests take turns with drafts, default 3, 0 = always batch), `MG_SERIAL=1` (no overlapping kernels),
`MG_SK_ATTN=0` (do not split the attention projections), `MG_FORCE_Q8=1` (hold every quantized weight in 8 bits),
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
  (v0.2.0's `--low-mem`, now `--precise`) and in 8 bits. Measured with v0.2.0:

  | File, prompt | Full precision | 8-bit prompt | Greedy tokens identical |
  |---|---|---|---|
  | Q8_0, 51 tokens | 0.04% (0.0000006) | 1.4% (0.0008) | 48 of 48 |
  | Q8_0, 2,035 tokens | 0.6% (0.00008) | 2.4% (0.0039) | 48 of 48 |
  | Q4_K_XL, 2,035 tokens | 0.4% (0.00005) | 2.5% (0.0017) | 48 of 48 |
  | UD-IQ2_XXS, 2,035 tokens | 0.8% (0.0003) | 3.7% (0.043) | 48 of 48 |

  The 48 tokens are the same on both paths. In the current version IQ2_XXS with an 8-bit prompt parts
  from llama.cpp after 35 (logits still 3.7%); the other rows were rechecked at 2,035 tokens in 8 bits
  and hold (Q8_0 2.9%, Q4_K_XL 1.8%).
- **8-bit prompts against full precision, longer runs (Q8_0):** 400 greedy tokens after the
  2,035-token prompt are the same for 80 tokens and differ after that; 300 greedy tokens after an
  11K-token prompt (a copy of part of it) are identical.
- **Tree drafting and lookup:** with prompts at full precision, 400 greedy tokens after the
  2,035-token prompt and 300 after the 11K-token one (Q4_K_XL) are identical with and without the
  drafter.
- **Consistency at 30K tokens** (v0.1.0): the same 32 greedy tokens whether the last tokens of
  the prompt went through a batch or through passes, and with or without the drafter.
- **Prompt cache** (`mg-test --cachetest`, Q4_K_XL): after generating, re-sending, extending and editing
  a 2K prompt, and after an unrelated request, logits equal those of a fresh run to 0.05–0.17% RMS at
  full precision (1.4% in one case, extending by 300 tokens). With 8-bit prompts they differ by 0.8–1.1%, and with
  `--low-mem --kv8` by 1–4.4%. The most likely token was the same in every case. Going back and forth
  between four conversations gives the text of a fresh run at full precision.
- **Overlapping kernels:** without drafts, logits over 64 steps are bit-identical with `MG_SERIAL=1`.
  With drafts, runs differ by rounding (KL below 0.001), serial ones too, because start-up timings
  decide how large the passes are.
- **The drafter was not compared with llama.cpp's implementation directly.** Its first proposal
  is accepted about 90% of the time on greedy text, and llama.cpp reports 46–84% acceptance over
  its drafts on the benchmark requests; drafts never change the output either way.
- **Tokenizer:** 45,318 strings, 4.06M tokens, no mismatch with `llama-tokenize`.
- **Prompt renderer:** 5,077 cases (and three runs of 21,077) against the model's Jinja template
  under jinja2, no mismatch; a rendered chat prompt has the same 154 tokens as llama-server's.
- **Image encoder:** token counts match for nine image shapes; per-block activations agree to
  0.05–0.2% through block 28; final embeddings differ by 1–5% RMS for most images and 23% for one,
  as much as llama.cpp's CPU and GPU backends differ from each other (see
  [Limitations in detail](#limitations-in-detail)).
- **End to end:** chat, streaming, a tool-call round trip and an image description were run by
  hand against the real model; the image description again on both prompt paths.
