# muse-glimmer-1.5-30B-metal

A single-model inference server for
[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) on Apple silicon,
with an OpenAI-compatible API, tool calls and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 1,380–2,060 tokens per
second and, with the model's DFlash drafter, generates code at 85–158 tokens per second
(102–125 on `Q8_0`, 123–158 on `UD-Q4_K_XL`) depending on the model file and how predictable the
text is. On the same files and requests llama.cpp with the same drafter does 510–730 and 22–58.
See [Speed](#speed).

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 26 or later; the kernels need Metal 4.1.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly the size of the model file plus 8 GB with drafter and image encoder, plus 25 GB
  on ≥ 80 GB Macs for persistent INT8 prefill weights (pass `--low-mem` to omit them), plus the
  context cache (see [Model files](#model-files)).
- A GGUF of Muse-Glimmer-1.5-30B (GGUF architecture `muse-glimmer`), and optionally its drafter
  and image encoder.

## Quick start

```sh
cd muse-glimmer-1.5-30B-metal
make                                              # builds ./muse-server

mkdir -p models                                   # put the model files here, for example
#   Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf     the model, 15.7 GB
#   Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf    its drafter, 3.0 GB (optional, 2-4x faster generation)
#   Muse-Glimmer-1.5-30B-mmproj-BF16.gguf    its image encoder, 3.9 GB (optional)
#   (from https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)

./muse-server --verbose --model models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
              --draft-model models/Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf \
              --mmproj models/Muse-Glimmer-1.5-30B-mmproj-BF16.gguf
```

- **The drafter** (`--draft-model`) is what makes generation fast: it proposes the next tokens and
  the model checks them, so the output is the same with or without it. Without it the server
  generates at 17–30 tokens per second.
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
drafter and encoder. Startup takes 10–15 seconds once the files are in the page cache; 6 of them
go to building GPU pipelines and measuring what generation passes cost on this machine.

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
  in 4-bit tiled format) and 2–4 GB for the image encoder. On Macs with ≥ 80 GB of RAM, the engine
  also keeps a 25 GB Hadamard-rotated INT8 prefill copy of the weights for 2,000+ tok/s prompt
  processing; `--low-mem` (or `MG_LOW_MEM=1`) omits that copy and uses the FP16 expansion path.
- The attention cache takes 73 KB per token of context with the drafter (53 KB without): 0.75 GB
  at 10K tokens, 7.3 GB at 100K.
- Any model file works with the Q8_0 drafter.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--draft-model PATH` | `$MUSE_DRAFT` | The model's DFlash drafter |
| `--draft N` | 31 | Max candidate tokens verified per generation pass (0–31). They are verified, so the output is the same for any N; 0 turns drafting off |
| `--low-mem` | off | Omit persistent INT8 prefill weights (~25 GB less RAM; ~880–960 tok/s prompt processing) |
| `--mmproj PATH` | `$MUSE_MMPROJ` | Image encoder: accept images in chat requests |
| `--image-max-tokens N` | 1024 | Scale larger images down to N tokens (4–4096) |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

## Speed

Measured on an M5 Max on 2026-12-19 through the chat API (`reasoning_effort: low`), each model
file with the Q8_0 drafter. llama.cpp (the `llama-server` build in `../llama.cpp`, all layers on
the GPU) ran on the same files and requests with the same drafter: `--spec-type draft-dflash
--spec-draft-n-max 3 -fa on -ctk q8_0 -ctv q8_0`. Expect less on smaller chips, and 10–20%
variation with how warm the machine is and with the text: one request per cell.

Prompt processing, a source file of the given length in tokens:

| File | ~2K–4K context | llama.cpp | 10K context | llama.cpp | 34K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` | **2,010–2,055 tok/s** | 680 tok/s | **1,750 tok/s** | 690 tok/s | **1,380 tok/s** | 600 tok/s |
| `Q8_0` | **2,010–2,060 tok/s** | 710 tok/s | **1,750 tok/s** | 700 tok/s | **1,440 tok/s** | 510 tok/s |

Generation on coding requests, tokens per second with greedy / default sampling (temperature 1);
full responses (900–2,048 generated tokens each):

| Request | `UD-Q4_K_XL` | llama.cpp | `Q8_0` | llama.cpp |
|---|---|---|---|---|
| Write a C++17 `LRUCache` class + test (no context) | **141 / 144** | 52 / 58 | **114 / 103** | 43 / 42 |
| Rewrite binary search + unit tests | **137 / 135** | 56 / 52 | **119 / 106** | 42 / 39 |
| Add comments to 120 lines of a 2.6K-token file, print them back | **154 / 158** | 52 / 51 | **125 / 114** | 35 / 37 |
| Refactor a 4.1K-token header + implementation (greedy, 1,024 tok) | **123** | 44 | **115** | 33 |
| Prose summarization (2K-token prompt) | **101** | 37 | **73** | 31 |

- **Generation on coding requests is 2.4–3.1x llama.cpp with Q4_K_XL (123–158 tok/s) and 2.5–3.6x
  with Q8_0 (103–125 tok/s)**, both programs using the drafter.
- **Why it varies:** a generation pass reads every weight once whatever it computes, 39–50 ms for
  Q4_K_XL and 57–66 ms for Q8_0 across bucketed 8/16/24/32-token passes, checking up to 31
  candidate tokens for that price. The drafter (stored in 4-bit tiled `F_N4L` with GPU top-16
  selection) runs in **6.2 ms** and proposes a 16×15 tree; high-confidence chains and verbatim
  context n-grams extend out to depth 31 (`BMAX = 32`), and the pass verifies the subtree that
  maximizes expected tokens/s against the step-function bucket cost.
- **Without the drafter** the files generate at ~30 (Q4_K_XL) and ~18 (Q8_0) tok/s; llama.cpp does
  33 and 18.
- **IQ2_XXS is not the fast file here.** Its weights are not a plain 4-bit code, so its
  multi-token passes use a slower kernel and it roughly ties llama.cpp. Use Q4_K_XL or Q8_0.
- **Prompt processing is 2.3–3.0x llama.cpp (2,010–2,060 tok/s at 2K–4K, 1,750 tok/s at 10K,
  1,380–1,440 tok/s at 34K).** On ≥ 80 GB Macs, linear projections run on Metal 4.1's `128 × 128`
  INT8 Neural Accelerator primitive (~120 TOPS) over 2-pass Hadamard-rotated INT8 weights and
  fused dynamic activation quantizers (`--low-mem` uses the ~880–960 tok/s FP16 path).
- **Follow-up turns** reuse the cached conversation whatever was edited: the caches are indexed
  by position, so going back costs nothing. Adding 50–300 tokens to a cached conversation takes
  0.10–0.21 s before the first token; sending ≤ 32 new tokens takes one single decode pass.
- **Sampling temperature matters for speed**: a candidate is used only if it is the token that
  gets sampled, so lower temperatures accept more.

## Limitations

- One model architecture, one conversation, one request at a time. Text and images only: video
  parts return 400. Images must be sent inline (base64).
- Output follows llama.cpp closely but not bit for bit. Against llama.cpp with a full-precision
  attention cache, logits differ by 0.04–0.6% RMS and greedy continuations of 48 tokens were
  identical in every run tried (Q8_0 at 51 and 2,035 tokens of prompt, Q4_K_XL and IQ2_XXS at
  2,035). The
  `llama-server` setup above uses an 8-bit attention cache, so its text differs from both.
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
    links llama.cpp. `--cachetest` checks the prompt cache, `--passbench` times passes of 1–32
    tokens.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own licenses.
