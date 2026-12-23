# muse-glimmer-1.5-30B-metal

A single-model inference server for
[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) on Apple silicon,
with an OpenAI-compatible API, tool calls and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 1,230–2,040 tokens per
second and, with the model's DFlash drafter, generates at 41–118 tokens per second, depending on
the model file, the context length and how predictable the text is. On the same files and requests
llama.cpp with the same drafter does 450–710 and 26–45.

![Speed on an M5 Max by model file, with llama.cpp in brackets. Q8_0: prompt processing 1,260–2,030 tok/s (620–710), generation 52–86 (26–39). UD-Q4_K_XL: 1,230–2,040 (450–670), 70–118 (28–43). UD-IQ2_XXS: 1,650–2,030 (600–700), 41–55 (36–45).](docs/speed.png)

*Lowest to highest figure over 2.4K–100K tokens of context, both with the drafter. 100K was not run
with UD-IQ2_XXS, nor with llama.cpp on Q8_0; the full tables are under [Speed](#speed).*

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly the size of the model file plus 8 GB with drafter and image encoder, plus 25 GB
  on a Mac with 80 GB or more unless started with `--low-mem` or `--precise`, plus the context cache
  and saved conversations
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
| `Muse-Glimmer-1.5-30B-NVFP4.gguf` | 16.4 GB | loads, but loses accuracy when converted: use Q4_K_XL |
| `Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf`, `…-dflash-NVFP4.gguf` | 3.0 / 1.9 GB | drafter, supported (measured with Q8_0) |
| `Muse-Glimmer-1.5-30B-mmproj-BF16.gguf`, `…-mmproj-Q8_0.gguf` | 3.9 / 2.1 GB | image encoder, supported |
| `Muse-Glimmer-1.5-30B-mmproj-Q4_K_M.gguf` | 1.7 GB | refused: it stores Q4_1 tensors |

Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, NVFP4. A file that uses any other format is refused.
[docs/design.md](docs/design.md#model-files-and-memory) has memory use by file and context length.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--draft-model PATH` | `$MUSE_DRAFT` | The model's DFlash drafter |
| `--draft N` | 31 | Max candidate tokens verified per generation pass (0–31). They are verified, so the output is the same for any N; 0 turns drafting off |
| `--low-mem` | off | Make the 8-bit weight copies for prompts block by block instead of keeping them: 25 GB less memory, prompts 10–20% slower. Macs with less than 80 GB always run this way |
| `--precise` | off | Process prompts at full precision instead of [in 8 bits](docs/design.md#8-bit-prompt-processing): output closer to llama.cpp's, 25 GB less memory, prompts at less than half the speed |
| `--kv8` | off | 8-bit attention cache: half the memory per token of context, slightly less accurate. Long prompts run slightly faster (about 3–5% at 40K tokens); short prompts and generation do not |
| `--sessions N` | 3 | Conversations kept in memory while other requests run, so that returning to one is fast (0 = off) |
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

Measured on an M5 Max against llama.cpp on the same files, through the chat API: a source file of
the given length with one of two requests, then 256 tokens of greedy generation. Expect less on
smaller chips, and 10–30% variation with the text and with how warm the machine is.
[docs/design.md](docs/design.md#measurements) has the method, more kinds of requests and what sets
these numbers.

Prompt processing, by prompt length in tokens:

| File | 2.4K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `Q8_0` | **2,030 tok/s** | 670–710 tok/s | **1,610 tok/s** | 620–640 tok/s | **1,260 tok/s** | not run |
| `UD-Q4_K_XL` | **2,030–2,040 tok/s** | 640–670 tok/s | **1,600–1,650 tok/s** | 550–610 tok/s | **1,230 tok/s** | 450 tok/s |
| `UD-IQ2_XXS` | **2,030 tok/s** | 640–700 tok/s | **1,650 tok/s** | 600–620 tok/s | not run | not run |

Generation after that prompt, with the DFlash drafter on both sides (range over the two requests):

| File | 2.4K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `Q8_0` | **58–86 tok/s** | 36–39 tok/s | **52–73 tok/s** | 26–37 tok/s | **54–61 tok/s** | not run |
| `UD-Q4_K_XL` | **78–93 tok/s** | 41–43 tok/s | **70–118 tok/s** | 28–40 tok/s | **90–110 tok/s** | 28–35 tok/s |
| `UD-IQ2_XXS` | **49–55 tok/s** | 43–45 tok/s | **41–55 tok/s** | 36–44 tok/s | not run | not run |

The same without a drafter:

| File | 2.4K context | llama.cpp | 40K context | llama.cpp |
|---|---|---|---|---|
| `Q8_0` | 19 tok/s | 19 tok/s | 18–19 tok/s | 18 tok/s |
| `UD-Q4_K_XL` | 30–31 tok/s | 32–33 tok/s | 28–30 tok/s | 28–29 tok/s |
| `UD-IQ2_XXS` | 26 tok/s | 35–37 tok/s | 23–25 tok/s | 30–32 tok/s |

- **Prompt processing is 2.5–3.2x llama.cpp.** It runs in 8 bits, which is not exact; `--precise`
  selects full precision at about 1,000 tok/s ([details](docs/design.md#8-bit-prompt-processing)).
- **The drafter is what makes generation fast:** 1.8–3.7x llama.cpp with Q4_K_XL and 1.5–2.4x with
  Q8_0, both programs using it. Without one this server is about as fast as llama.cpp, and slower with
  IQ2_XXS.
- **It depends on the text:** edits, boilerplate and step-by-step arithmetic are fastest, prose is
  slowest, and text copied from the context comes back at 400 tok/s or more.
- **IQ2_XXS is not the fast file here.** Use Q4_K_XL or Q8_0.
- **Follow-up turns** reuse the cached conversation whatever was edited: a short new message takes
  under 0.1 s before the first token, also at 100K tokens. Conversations set aside for other requests
  come back as fast.

## Limitations

- One model architecture, one request at a time.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output: `tool_choice` and `response_format` are not enforced.
- Tested to 103K tokens of context.
- Saved conversations take up to an eighth of the Mac's memory, at most 16 GB (4 GB with `--low-mem`),
  on top of the rest; `--sessions 0` turns them off.
- Output is close to llama.cpp's but not bit for bit, and prompts are processed in 8 bits by
  default, which is not exact (`--precise` selects full precision).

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
    links llama.cpp. `--precise` selects full-precision prompt processing as in the server,
    `--cachetest` checks the prompt cache, `--passbench` times passes of 1–32 tokens.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own licenses.
