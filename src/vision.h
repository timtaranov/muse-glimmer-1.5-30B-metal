// Image encoder of Muse-Glimmer 1.5 (GGUF "mmproj" file, projector type "muse-glimmer-1.5") on Metal.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mg {

struct ImageEmbedding {
    int nx = 0, ny = 0;          // image tokens per row / rows; the image is nx * ny tokens
    int dim = 0;                 // width of a token (the language model's embedding width)
    std::vector<float> data;     // nx * ny rows of dim floats, row-major
    double ms = 0;               // encoding time
};

struct VisionOptions {
    int max_tokens = 1024;       // larger images are scaled down to at most this many tokens (limit: 4096)
    int min_tokens = 1;          // unused: this encoder does not scale small images up (an image is at least 1 token)
    bool verbose = false;
};

// NOT thread-safe: callers serialize access.
class Vision {
public:
    static std::unique_ptr<Vision> create(const std::string & mmproj_path, const VisionOptions & opt);   // throws std::runtime_error
    virtual ~Vision() = default;
    virtual int dim() const = 0;
    // the number of tokens an image of this size becomes
    virtual int n_tokens(int width, int height) const = 0;
    // rgb: width * height * 3 bytes, rows top to bottom
    virtual ImageEmbedding encode(const uint8_t * rgb, int width, int height) = 0;
    // decode_image() below, reachable without linking it (the server is also built against a mock engine)
    virtual std::vector<uint8_t> decode(const uint8_t * data, size_t len, int * width, int * height) const = 0;
};

// Decode an image file held in memory (JPEG, PNG, GIF, BMP, TIFF, WebP, HEIC: whatever ImageIO reads) to RGB8.
// Transparent pixels are blended onto white.  Throws std::runtime_error.
std::vector<uint8_t> decode_image(const uint8_t * data, size_t len, int * width, int * height);

}  // namespace mg
