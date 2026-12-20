# muse-glimmer-1.5-30B-metal

A single-model inference server for
[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) on Apple silicon,
with an OpenAI-compatible API, tool calls and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 1,400–2,050 tokens per
second and, with the model's DFlash drafter, generates code at 54–153 tokens per second,
depending on the model file and how predictable the text is. On the same files and requests
llama.cpp with the same drafter does 510–730 and 22–55.

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly the size of the model file plus 8 GB with drafter and image encoder, plus 25 GB
  on a Mac with 80 GB or more unless started with `--low-mem`, plus the context cache
  ([details](docs/design.md#model-files-and-memory)).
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

The drafter and the image encoder are optional. `--draft-model` is what makes generation fast:
the drafter proposes the next tokens and the model checks them, so the output is the same with or
without it. `--mmproj` lets chat requests carry images, sent as base64 `data:` URLs in the usual
OpenAI form (see [docs/design.md](docs/design.md#images)); without it the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.
[docs/design.md](docs/design.md#running-the-server) lists the endpoints and the other ways to
start the server.

## Model files

Files from [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
that were tried:

| File | Size on disk | Status |
|---|---|---|
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15.7 GB | supported; the fastest |
| `Muse-Glimmer-1.5-30B-Q8_0.gguf` | 29.6 GB | supported |
| `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` | 10.7 GB | supported, but generates slower than Q4_K_XL |
| `Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf` | 3.0 GB | drafter, supported |
| `Muse-Glimmer-1.5-30B-mmproj-BF16.gguf`, `…-mmproj-Q8_0.gguf` | 3.9 / 2.1 GB | image encoder, supported |
| `Muse-Glimmer-1.5-30B-mmproj-Q4_K_M.gguf` | 1.7 GB | refused: it stores Q4_1 tensors |

Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS. A file that uses any other format is refused.
[docs/design.md](docs/design.md#model-files-and-memory) has memory use by file and context length.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--draft-model PATH` | `$MUSE_DRAFT` | The model's DFlash drafter |
| `--draft N` | 31 | Max candidate tokens verified per generation pass (0–31). They are verified, so the output is the same for any N; 0 turns drafting off |
| `--low-mem` | off | Process prompts at full precision instead of [in 8 bits](docs/design.md#8-bit-prompt-processing): 25 GB less memory, output closer to llama.cpp's, prompts at 700–900 tok/s. Macs with less than 80 GB always run this way |
| `--mmproj PATH` | `$MUSE_MMPROJ` | Image encoder: accept images in chat requests |
| `--image-max-tokens N` | 1024 | Scale larger images down to N tokens (4–4096) |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

The model always reasons: `reasoning_effort` `low` … `xhigh` sets how much (default `xhigh`), and
a short `max_tokens` can be used up before any answer text
([chat behaviour](docs/design.md#chat-behaviour)).

## Speed

Measured on an M5 Max through the chat API (`reasoning_effort: low`, 200–500 generated tokens per
request), each model file with the Q8_0 drafter, against llama.cpp on the same files and requests
with the same drafter. Expect less on smaller chips, and 10–25% variation with the text and with
how warm the machine is. [docs/design.md](docs/design.md#measurements) has the method and what
sets these numbers.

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

- **Prompt processing is 2.4–3.0x llama.cpp.** On Macs with 80 GB or more it runs in 8 bits,
  which is not exact; `--low-mem` selects full precision at 700–900 tok/s
  ([details](docs/design.md#8-bit-prompt-processing)).
- **Generation is 1.8–2.9x llama.cpp with Q4_K_XL and 1.7–3.3x with Q8_0**, both programs using
  the drafter. A pass checks up to 31 proposed tokens for the price of one, so predictable text
  (edits, boilerplate, step-by-step arithmetic) is fastest and prose slowest.
- **Copying is fastest:** text that repeats a stretch of the context comes back at 400–510 tok/s.
- **Without the drafter** the files generate at 26 (Q4_K_XL) and 18 (Q8_0) tok/s.
- **IQ2_XXS is not the fast file here:** 42–74 tok/s on the requests above. Use Q4_K_XL or Q8_0.
- **Follow-up turns** reuse the cached conversation whatever was edited: adding 50–300 tokens
  takes 0.08–0.25 s before the first token.

## Limitations

- One model architecture, one conversation, one request at a time.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output: `tool_choice` and `response_format` are not enforced.
- Tested to 34K tokens of context.
- Output is close to llama.cpp's but not bit for bit, and prompts are processed in 8 bits by
  default, which is not exact (`--low-mem` selects full precision).

[docs/design.md](docs/design.md#limitations-in-detail) has the details and the measurements.

## More

- [docs/design.md](docs/design.md): measurements in more detail, how the engine works, what was
  tried and dropped, code layout, and how it was validated against llama.cpp.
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
