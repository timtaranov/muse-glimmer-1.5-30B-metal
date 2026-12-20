# muse-glimmer-1.5-30B-metal

A single-model inference server for
[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) on Apple silicon,
with an OpenAI-compatible API, tool calls and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 1,400–2,050 tokens per
second and, with the model's DFlash drafter, generates code at 54–153 tokens per second
(57–153 on `UD-Q4_K_XL`, 54–113 on `Q8_0`) depending on the model file and how predictable the
text is. On the same files and requests llama.cpp with the same drafter does 510–730 and 22–55.
See [Speed](#speed).

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly the size of the model file plus 8 GB with drafter and image encoder, plus the
  context cache (see [Model files](#model-files)). On Macs with 80 GB or more the server also
  takes 25 GB for [8-bit prompt processing](#8-bit-prompt-processing) unless started with
  `--low-mem`.
- A GGUF of Muse-Glimmer-1.5-30B (GGUF architecture `muse-glimmer`), and optionally its drafter
  and image encoder.

## Quick start

```sh
git clone https://github.com/timtaranov/muse-glimmer-1.5-30B-metal
cd muse-glimmer-1.5-30B-metal
make                                              # builds ./muse-server

mkdir -p models                                   # put the model files here, for example
#   Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf     the model, 15.7 GB
#   Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf    its drafter, 3.0 GB (optional, 2-6x faster generation)
#   Muse-Glimmer-1.5-30B-mmproj-BF16.gguf    its image encoder, 3.9 GB (optional)
#   (from https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)

./muse-server --verbose --model models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
              --draft-model models/Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf \
              --mmproj models/Muse-Glimmer-1.5-30B-mmproj-BF16.gguf
```

- **The drafter** (`--draft-model`) is what makes generation fast: it proposes the next tokens and
  the model checks them, so the output is the same with or without it. Without it the server
  generates at 18–26 tokens per second.
- **The image encoder** (`--mmproj`) lets chat requests carry images (see [Images](#images));
  without it the server is text-only.
- **Which model file:** `UD-Q4_K_XL` is the fastest, `Q8_0` the most faithful and about 20%
  slower. See [Model files](#model-files).

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.
For a coding agent on another machine, start the server with `--host 0.0.0.0 --api-key KEY`.

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. One request runs at a time; others queue.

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

### Chat behaviour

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

### Images

With an image encoder loaded, send images as base64 `data:` URLs in the usual OpenAI form:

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

## Model files

Files from [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
that were tried:

| File | Size on disk | Status |
|---|---|---|
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15.7 GB | supported; the fastest |
| `Muse-Glimmer-1.5-30B-Q8_0.gguf` | 29.6 GB | supported |
| `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` | 10.7 GB | supported, but generates slower than Q4_K_XL (see [Speed](#speed)) |
| `Muse-Glimmer-1.5-30B-NVFP4.gguf` | 16.4 GB | refused: NVFP4 tensors are not decoded |
| `Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf` | 3.0 GB | drafter, supported |
| `Muse-Glimmer-1.5-30B-dflash-NVFP4.gguf` | 1.9 GB | refused |
| `Muse-Glimmer-1.5-30B-mmproj-BF16.gguf`, `…-mmproj-Q8_0.gguf` | 3.9 / 2.1 GB | image encoder, supported |
| `Muse-Glimmer-1.5-30B-mmproj-Q4_K_M.gguf` | 1.7 GB | refused: it stores Q4_1 tensors |

- Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
  IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS. A file that uses any other format is refused.
- Memory use is about the size of the model file (IQ2_XXS and Q4_K files up to 60% more: 2–3 bit
  weights are held as 4-bit, 4-bit ones with a little padding), plus ~2 GB for the drafter (held
  as 4-bit) and 2–4 GB for the image encoder. On Macs with 80 GB or more, add 25 GB for
  [8-bit prompt processing](#8-bit-prompt-processing), whatever the model file.
- The attention cache takes 73 KB per token of context with the drafter (53 KB without): 0.75 GB
  at 10K tokens, 7.3 GB at 100K.
- Any model file works with the Q8_0 drafter.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--draft-model PATH` | `$MUSE_DRAFT` | The model's DFlash drafter |
| `--draft N` | 31 | Max candidate tokens verified per generation pass (0–31). They are verified, so the output is the same for any N; 0 turns drafting off |
| `--low-mem` | off | Process prompts at full precision instead of [in 8 bits](#8-bit-prompt-processing): 25 GB less memory, output closer to llama.cpp's, prompts at 700–900 tok/s. Macs with less than 80 GB always run this way |
| `--mmproj PATH` | `$MUSE_MMPROJ` | Image encoder: accept images in chat requests |
| `--image-max-tokens N` | 1024 | Scale larger images down to N tokens (4–4096) |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

## Speed

Measured on an M5 Max on 2026-12-19 through the chat API (`reasoning_effort: low`, 200–500
generated tokens per request), each model file with the Q8_0 drafter. llama.cpp (the
`llama-server` build in `../llama.cpp`, all layers on the GPU) ran on the same files and requests
with the same drafter: `--spec-type draft-dflash --spec-draft-n-max 3 -fa on -ctk q8_0 -ctv q8_0`.
Expect less on smaller chips.

Prompt processing in tokens per second, a source file of the given length (this server: mean of
two runs; llama.cpp: one run):

| File | 1.9K tokens | llama.cpp | 9.8K tokens | llama.cpp | 34K tokens | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` | **2,050** | 680 | **1,900** | 690 | **1,600** | 600 |
| `Q8_0` | **2,000** | 710 | **1,670** | 700 | **1,430** | 510 |
| `UD-IQ2_XXS` | **2,050** | 700 | **1,730** | 730 | **1,560** | 620 |

Generation in tokens per second. Each request ran with greedy and with default sampling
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

- **Generation is 1.8–2.9x llama.cpp with Q4_K_XL and 1.7–3.3x with Q8_0**, both programs using
  the drafter. Single requests vary a lot with the text and with how warm the machine is: the
  four measurements behind a cell are mostly within 10–25% of it, and those of the Q8_0 row
  after the 34K-token file ran from 54 to 102 tok/s.
- **Why it varies:** a generation pass reads every weight once whatever it computes, and checks
  up to 31 candidate tokens for that price. A pass of up to 16 tokens takes 39–43 ms with
  Q4_K_XL and 57–61 ms with Q8_0; one of 17–32 tokens 50–59 and 68–77 ms. The drafter runs in
  7–8 ms and proposes 16 candidates for each of the next 15 positions; the pass checks the tree
  of them that is expected to yield the most tokens per second. Predictable text (edits,
  boilerplate, step-by-step arithmetic) gets about 6–8 tokens per pass, prose about 3.
- **Copying is fastest.** When the model reproduces a stretch of its context word for word, the
  candidates come from the context itself and the drafter is skipped: 300 tokens of an 11K-token
  file came back in about 10 passes, at 400 (Q8_0) and 510 (Q4_K_XL) tok/s.
- **Without the drafter** the files generate at 26 (Q4_K_XL) and 18 (Q8_0) tok/s; llama.cpp does
  33 and 18.
- **IQ2_XXS is not the fast file here.** Half of its weights are not a plain 4-bit code, so its
  multi-token passes use a slower kernel. On the requests above it generates at 42–74 tok/s,
  llama.cpp at 35–59 (0.9–1.4x). Use Q4_K_XL or Q8_0.
- **Prompt processing is 2.4–3.0x llama.cpp**, in 8 bits (next section). At full precision
  (`--low-mem`, and always on Macs with less than 80 GB) it is 700–900 tok/s, 1.0–1.3x llama.cpp.
- **Follow-up turns** reuse the cached conversation whatever was edited: the caches are indexed
  by position, so going back costs nothing. Adding 50–300 tokens to a cached conversation takes
  0.08–0.25 s before the first token; up to 32 new tokens take one generation pass.
- **Sampling temperature matters for speed**: a candidate is used only if it is the token that
  gets sampled, so lower temperatures usually accept more.
- **Against v0.1.0 of this server:** prompt processing is 2.0–2.4x faster (it was 660–960
  tok/s). Generation is 0–10% faster over the benchmark as a whole: passes and drafts got cheaper,
  the number of tokens accepted per pass is unchanged.

### 8-bit prompt processing

On Macs with 80 GB or more, prompts are processed with a second copy of the weights rounded to
8 bits, and with activations rounded to 8 bits too, using the integer matrix multiply that
Metal 4.1 added. Both are rotated first (a Hadamard transform) so that rounding loses less. That
makes prompt processing 2.3–2.6 times faster than at full precision and is what the prompt
speeds above are. It is on by default and has a cost in accuracy:

- **What is affected:** the attention cache that a prompt leaves behind is slightly different
  from the exact one, and everything generated afterwards reads it. Generation itself always
  uses the weights of the model file as they are, and new text of up to 32 tokens is processed
  exactly.
- **How much:** after a 2,035-token prompt the logits differ from llama.cpp's by 2.4–2.5% RMS
  with Q8_0 and Q4_K_XL (KL divergence 0.002–0.004) and by 3.7% with IQ2_XXS (KL 0.04). At full
  precision the same comparison gives 0.4–0.8% (KL below 0.0004).
- **What it does to the text:** the first 48 greedy tokens were the same as llama.cpp's on every
  file. Over a longer run the text does part from what full precision gives: in one test of
  400 greedy tokens (Q8_0) it was the same for 80 tokens and different after that, as it would
  be after any small change of the logits.
- **It is less repeatable:** the same conversation gives slightly different logits depending on
  how much of it was already cached, since cached and new parts may have gone through different
  arithmetic. Four ways of arriving at the same 2K-token prompt differed by 0.7–10% RMS (the
  most likely token was the same in each); at full precision they agree to 0.03–0.13%.
- **To turn it off** start the server with `--low-mem` (or set `MG_LOW_MEM=1`): prompts run at
  full precision at 700–900 tok/s and the server takes 25 GB less memory.

## Limitations

- One model architecture, one conversation, one request at a time. Text and images only: video
  parts return 400. Images must be sent inline (base64).
- Output follows llama.cpp closely but not bit for bit. Against llama.cpp with a full-precision
  attention cache, logits differ by 0.04–0.8% RMS at full precision (`--low-mem`) and by 1.4–3.7%
  with the default [8-bit prompt processing](#8-bit-prompt-processing). Greedy continuations of
  48 tokens were identical to llama.cpp's in every run tried, either way (Q8_0 at 51 and 2,035
  tokens of prompt, Q4_K_XL and IQ2_XXS at 2,035). The `llama-server` setup above uses an 8-bit
  attention cache, so its text differs from both.
- Tested to 34K tokens of context. Longer contexts should work up to `--ctx` but were not run.
- The output parser was written from llama.cpp's parser for this model and tested on scripted
  output and by hand on the real model, not differentially against llama.cpp.
- Image embeddings are within 1–5% RMS of llama.cpp's for most images (23% on one two-window
  image). llama.cpp's own CPU and GPU backends differ from each other by as much: a few tokens
  carry very large activations in the last encoder blocks.
- Not done: NVFP4 files; a fast multi-token pass for IQ2 and IQ3 files (8-bit and plain 4-bit
  weights go through Apple's integer matrix multiply, those formats do not).

## More

- [docs/design.md](docs/design.md): how the engine works, what was measured, and how it was
  validated against llama.cpp.
- Tests, which need the model file for its vocabulary:
  - `sh tests/build_server_mock.sh && python3 tests/server_test.py` runs the API tests against a
    mock engine, with no GPU work.
  - `python3 tests/chat_test.py --fuzz 4000` compares the prompt renderer with the model's Jinja
    template (needs `jinja2`).
  - `tests/tok_compare.sh` compares the tokenizer with llama.cpp's and so needs a built llama.cpp
    checkout (`LLAMA_DIR`).
  - `build/vision-test MMPROJ IMAGE` runs the image encoder alone and can compare its output
    with a dump made by `ref/tools/ref_mtmd.cpp`, which links llama.cpp.
  - `build/mg-test MODEL TOKENS --draft-model DRAFTER --ref REF --greedy N` times the engine and
    compares logits and greedy tokens with a dump made by `ref/tools/ref_logits.cpp`, which
    links llama.cpp. `--low-mem` selects full-precision prompt processing as in the server,
    `--cachetest` checks the prompt cache, `--passbench` times passes of 1–32 tokens.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own licenses.
