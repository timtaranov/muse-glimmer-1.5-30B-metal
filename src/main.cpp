// muse-server: OpenAI-compatible HTTP server for Muse-Glimmer-1.5-30B.
#include "engine.h"
#include "gguf.h"
#include "server.h"
#include "tokenizer.h"
#include "vision.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

const char * DEFAULT_MODEL_NAME = "Muse-Glimmer-1.5-30B-Q8_0.gguf";

// Directory containing the running executable ("." if it cannot be determined).
std::string executable_dir(const char * argv0) {
    char raw[PATH_MAX] = {0};
#if defined(__APPLE__)
    uint32_t size = sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0) raw[0] = 0;
#endif
    if (!raw[0] && argv0) snprintf(raw, sizeof(raw), "%s", argv0);
    char resolved[PATH_MAX];
    std::string path = realpath(raw, resolved) ? resolved : raw;
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

const char * MODEL_HINT =
    "Pass one with --model PATH, or set MUSE_MODEL, or put Muse-Glimmer-1.5-30B-Q8_0.gguf\n"
    "in ./models/ or next to this folder.\n";

void usage(const char * prog, const std::string & default_model) {
    printf("usage: %s [options]\n\n"
           "  --model PATH     GGUF model file of Muse-Glimmer-1.5-30B.  Without it: $MUSE_MODEL, then\n"
           "                   %s in ./models/ or next to this folder\n"
           "  --host HOST      address to listen on (default: 127.0.0.1)\n"
           "  --port N         port to listen on, 0 = any free port (default: 8080)\n"
           "  --ctx N          maximum context length in tokens (default: engine default)\n"
           "  --batch N        prompt-processing batch size (default: engine default)\n"
           "  --draft N        candidate tokens verified per generation pass, 0-31, 0 = off\n"
           "                   (default 31; drafts are verified, so the output is the same for any N)\n"
           "  -np, --parallel N\n"
           "                   requests answered together, 1-12 or auto (default) by memory: 8 with 96 GB or\n"
           "                   more, 6 with 64 GB or with --low-mem, 4 below that. With the drafter, up to 3 requests\n"
           "                   take turns, each with its drafts; more are generated as one batch\n"
           "  --low-mem        skip persistent 8-bit prefill weight copies (25 GB less memory; on-the-fly\n"
           "                   8-bit Hadamard prefill; default on Macs with under 80 GB)\n"
           "  --precise        process prompts at full precision (16 bits) instead of in 8 bits: also 25 GB less\n"
           "                   memory, output closer to llama.cpp's, prompts at less than half the speed\n"
           "  --fast           fastest decode: generate from 4-bit copies of higher-precision layer matrices and\n"
           "                   the output head (faster decode & less memory on Q8/Q6/Q5/BF16 models, not exact;\n"
           "                   prompts keep their precision, except with --low-mem; of --fast and --precise the\n"
           "                   last one given counts)\n"
           "  --kv8            8-bit attention cache: half the memory per token of context, slightly less accurate;\n"
           "                   long prompts slightly faster, generation speed unchanged\n"
           "  --sessions N     stashed prompt-cache sessions kept in RAM for fast context switching\n"
           "                   (default 3, 0 = off)\n"
           "  --draft-model FILE\n"
           "                   GGUF of the model's DFlash drafter (e.g. Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf).\n"
           "                   Without it: $MUSE_DRAFT\n"
           "  --mmproj PATH    image encoder of the model (e.g. Muse-Glimmer-1.5-30B-mmproj-BF16.gguf): accept images in\n"
           "                   chat requests.  Without it: $MUSE_MMPROJ, else image input is refused\n"
           "  --image-max-tokens N\n"
           "                   larger images are scaled down to at most N tokens, 4-4096 (default 1024; one token\n"
           "                   covers 28 x 28 pixels; small images are not scaled up)\n"
           "  --keep-wired S   keep GPU memory wired for S seconds after the last request, 0 = forever\n"
           "                   (default: 1800; the first request after that pays ~0.5 s to re-map)\n"
           "  --keep-warm S    keep the GPU out of its idle power state for S seconds after the last\n"
           "                   request (default: 600, 0 = off; avoids ~0.3 s of latency after idling)\n"
           "  --alias NAME     model id reported by the API (default: muse-glimmer-1.5-30b)\n"
           "  --api-key KEY    require 'Authorization: Bearer KEY'\n"
           "  --verbose        verbose engine logging\n"
           "  --help           show this help\n",
           prog, default_model.c_str());
}

bool parse_int(const char * s, int & out) {
    char * end = nullptr;
    long v = strtol(s, &end, 10);
    if (!*s || *end || v < 0 || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string exe_dir = executable_dir(argv[0]);
    const std::string default_model = DEFAULT_MODEL_NAME;
    std::string model;
    mg::EngineOptions eopt;
    mg::ServerOptions sopt;
    mg::VisionOptions vopt;
    std::string mmproj;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires a value\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto int_value = [&](int & out, int min) {
            const char * v = value();
            if (!parse_int(v, out) || out < min) {
                fprintf(stderr, "error: invalid value for %s: %s\n", arg.c_str(), v);
                exit(2);
            }
        };
        if (arg == "--help" || arg == "-h") {
            usage(argv[0], default_model);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            model = value();
        } else if (arg == "--host") {
            sopt.host = value();
        } else if (arg == "--port") {
            int_value(sopt.port, 0);
            if (sopt.port > 65535) {
                fprintf(stderr, "error: invalid port\n");
                return 2;
            }
        } else if (arg == "--ctx" || arg == "-c") {
            int_value(eopt.max_ctx, 1);
        } else if (arg == "--batch" || arg == "-b") {
            int_value(eopt.batch, 1);
        } else if (arg == "--keep-wired") {
            int_value(eopt.keep_wired_s, 0);
        } else if (arg == "--keep-warm") {
            int_value(eopt.keep_warm_s, 0);
        } else if (arg == "--draft-model") {
            eopt.draft_model = value();
        } else if (arg == "--mmproj") {
            mmproj = value();
        } else if (arg == "--image-max-tokens") {
            int_value(vopt.max_tokens, 4);
            if (vopt.max_tokens > 4096) {
                fprintf(stderr, "error: --image-max-tokens must be 4-4096\n");
                return 2;
            }
        } else if (arg == "--draft") {
            int_value(eopt.draft, 0);
            if (eopt.draft > 31) {
                fprintf(stderr, "error: --draft must be 0-31\n");
                return 2;
            }
        } else if (arg == "--parallel" || arg == "-np" || arg == "--np") {
            if (i + 1 < argc && !strcmp(argv[i + 1], "auto")) { ++i; eopt.parallel = 0; continue; }
            int_value(eopt.parallel, 1);
            if (eopt.parallel > mg::EngineOptions::kMaxParallel) {
                fprintf(stderr, "error: --parallel must be 1-%d\n", mg::EngineOptions::kMaxParallel);
                return 2;
            }
        } else if (arg == "--low-mem") {
            eopt.low_mem = true;
        } else if (arg == "--fast") {
            eopt.fast = true;
            eopt.precise = false;
        } else if (arg == "--precise") {
            eopt.precise = true;
            eopt.fast = false;
        } else if (arg == "--kv8") {
            eopt.kv8 = true;
        } else if (arg == "--sessions") {
            int_value(eopt.kv_sessions, 0);
        } else if (arg == "--alias") {
            sopt.alias = value();
        } else if (arg == "--api-key") {
            sopt.api_key = value();
        } else if (arg == "--verbose" || arg == "-v") {
            eopt.verbose = true;
            sopt.verbose = true;
            vopt.verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n\n", arg.c_str());
            usage(argv[0], default_model);
            return 2;
        }
    }

    // no --model: the environment, then the default file in the usual places
    if (model.empty()) {
        const char * env = getenv("MUSE_MODEL");
        if (env && *env) model = env;
    }
    if (model.empty()) {
        for (const char * dir : {"/models/", "/../", "/"}) {
            const std::string cand = exe_dir + dir + DEFAULT_MODEL_NAME;
            if (access(cand.c_str(), R_OK) == 0) { model = cand; break; }
        }
    }
    if (model.empty() || access(model.c_str(), R_OK) != 0) {
        if (model.empty()) fprintf(stderr, "error: no model file given\n\n%s", MODEL_HINT);
        else fprintf(stderr, "error: cannot read model file %s\n\n%s", model.c_str(), MODEL_HINT);
        return 1;
    }

    if (mmproj.empty()) {
        const char * env = getenv("MUSE_MMPROJ");
        if (env && *env) mmproj = env;
    }
    if (!mmproj.empty() && access(mmproj.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read image encoder file %s\n", mmproj.c_str());
        return 1;
    }
    if (eopt.draft_model.empty()) {
        const char * env = getenv("MUSE_DRAFT");
        if (env && *env) eopt.draft_model = env;
    }
    if (!eopt.draft_model.empty() && access(eopt.draft_model.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read draft model file %s\n", eopt.draft_model.c_str());
        return 1;
    }

    try {
        char resolved[PATH_MAX];
        if (realpath(model.c_str(), resolved)) model = resolved;
        fprintf(stderr, "loading %s\n", model.c_str());
        mg::GGUF gguf(model);
        mg::Tokenizer tokenizer(gguf);
        std::unique_ptr<mg::Engine> engine = mg::Engine::create(gguf, eopt);
        std::unique_ptr<mg::Vision> vision;
        if (!mmproj.empty()) {
            vision = mg::Vision::create(mmproj, vopt);
            if (vision->dim() != engine->n_embd()) {
                fprintf(stderr, "error: the image encoder %s does not match this model (width %d, model %d)\n", mmproj.c_str(), vision->dim(), engine->n_embd());
                return 1;
            }
        }
        char par_buf[48] = "";
        if (engine->max_slots() > 1) snprintf(par_buf, sizeof(par_buf), ", up to %d requests at once", engine->max_slots());
        fprintf(stderr, "model ready: vocab %d, context %d tokens%s%s\n", engine->n_vocab(), engine->max_ctx(), par_buf, vision ? ", image input on" : "");
        return mg::run_server(*engine, tokenizer, gguf, sopt, vision.get());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
