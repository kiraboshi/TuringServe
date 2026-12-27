#pragma once
// CPU reference primitives for the pinned DeepSeek V4.1 Flash 1214 split GGUF.
// Engram indexing follows LocalMaxxer 9e79fe7, see LocalMaxxer-LICENSE.
#include "ggml.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef DS_CPU_DOT
#    include "ggml-cpu.h"
#endif
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ds {
using floats = std::vector<float>;
using std::string;
using std::vector;
namespace fs = std::filesystem;

void require(bool ok, const string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct Shard {
    std::ifstream   file;
    const uint8_t * mapped = nullptr;
    size_t          length = 0;

    void map(const fs::path & path) {
        length = fs::file_size(path);
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "Open failed");
        void * ptr = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(ptr != MAP_FAILED, "Mapping failed");
        mapped = static_cast<const uint8_t *>(ptr);
    }

    ggml_context *                                      ctx = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta;

    explicit Shard(const fs::path & path) :
        file(path, std::ios::binary),
        meta(gguf_init_from_file(path.c_str(), { true, &ctx }), gguf_free) {}

    ~Shard() {
        if (mapped) {
            munmap((void *) mapped, length);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    int64_t key(const char * name, gguf_type type) const {
        auto k = gguf_find_key(meta.get(), name);
        require(k >= 0 && gguf_get_kv_type(meta.get(), k) == type, string("Bad field ") + name);
        return k;
    }

    template <class T> vector<T> array(const char * name, gguf_type type, size_t n) const {
        auto   k = key(name, GGUF_TYPE_ARRAY);
        auto * g = meta.get();
        require(gguf_get_arr_type(g, k) == type && gguf_get_arr_n(g, k) == n, name);
        auto * a = static_cast<const T *>(gguf_get_arr_data(g, k));
        return { a, a + n };
    }
};

struct Tensor {
    Shard *       shard;
    ggml_tensor * t;
    uint64_t      offset;

    const uint8_t * data() const { return shard->mapped + offset; }

    vector<uint8_t> read(uint64_t row, uint64_t count) const {
        const uint64_t rows = ggml_nrows(t);
        require(row < rows && count <= rows - row, "Row range outside tensor");
        vector<uint8_t> bytes(count * t->nb[1]);
        auto &          f = shard->file;
        f.seekg(offset + row * t->nb[1]);
        require(bool(f.read(reinterpret_cast<char *>(bytes.data()), bytes.size())), t->name);
        return bytes;
    }

    floats apply(uint32_t slot, const floats & x) const {
        require(slot < t->ne[2] && x.size() == size_t(t->ne[0]), "Bad expert input");
        auto bytes  = read(uint64_t(slot) * t->ne[1], t->ne[1]);
        auto decode = ggml_get_type_traits(t->type)->to_float;
        require(decode != nullptr, "Unsupported quantization");
        floats w(x.size()), y(t->ne[1]);
        for (size_t j = 0; j < y.size(); ++j) {
            decode(bytes.data() + j * t->nb[1], w.data(), t->ne[0]);
            y[j] = std::inner_product(w.begin(), w.end(), x.begin(), 0.0);
        }
        return y;
    }

    floats row(uint64_t id) const {
        auto   packed = read(id, 1);
        floats y(t->ne[0]);
        auto   decode = ggml_get_type_traits(t->type)->to_float;
        require(decode != nullptr, "Unsupported row type");
        decode(packed.data(), y.data(), t->ne[0]);
        return y;
    }
};

struct Model {
    vector<std::unique_ptr<Shard>>     shards;
    std::unordered_map<string, Tensor> tensors;
    vector<uint64_t>                   mult, offsets, sizes;
    vector<int32_t>                    mapping;
    vector<float>                      limits, shared_limits;
    uint32_t                           pad;

    explicit Model(const fs::path & dir) {
        for (int i = 0; i < 5; ++i) {
            auto p = dir / ("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-0000" + std::to_string(i + 1) + "-of-00005.gguf");
            require(fs::is_regular_file(p), "Missing verified shard " + p.string());
            auto & s = *shards.emplace_back(std::make_unique<Shard>(p));
            auto * g = s.meta.get();
            require(g && s.ctx && s.file, "Invalid GGUF " + p.string());
            require(gguf_get_val_u16(g, s.key("split.no", GGUF_TYPE_UINT16)) == i &&
                        gguf_get_val_u16(g, s.key("split.count", GGUF_TYPE_UINT16)) == 5,
                    "Wrong split");
            s.map(p);
            uint64_t length = s.length;
            for (int64_t j = 0; j < gguf_get_n_tensors(g); ++j) {
                auto     name = gguf_get_tensor_name(g, j);
                auto *   t    = ggml_get_tensor(s.ctx, name);
                uint64_t pos  = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, j);
                require(t && pos <= length && ggml_nbytes(t) <= length - pos, string("Truncated ") + name);
                require(tensors.emplace(name, Tensor{ &s, t, pos }).second, "Duplicate tensor");
            }
        }
        auto & s = *shards[0];
        auto * g = s.meta.get();
        require(string(gguf_get_val_str(g, s.key("general.architecture", GGUF_TYPE_STRING))) == "deepseek41",
                "Wrong architecture");
        require(gguf_get_val_i32(g, s.key("split.tensors.count", GGUF_TYPE_INT32)) == int(tensors.size()),
                "Incomplete tensor set");
        auto u32 = [&](const char * key) {
            return gguf_get_val_u32(g, s.key(key, GGUF_TYPE_UINT32));
        };
        require(u32("deepseek41.block_count") == 40 && u32("deepseek41.expert_count") == 384 &&
                    u32("deepseek41.expert_used_count") == 6 && u32("deepseek41.embedding_length") == 5120,
                "Unsupported geometry");
        mapping       = s.array<int32_t>("deepseek41.engram.token_map", GGUF_TYPE_INT32, 129280);
        pad           = u32("deepseek41.engram.pad_token_id");
        mult          = s.array<uint64_t>("deepseek41.ple.layer_multipliers", GGUF_TYPE_UINT64, 8);
        offsets       = s.array<uint64_t>("deepseek41.ple.head_offsets", GGUF_TYPE_UINT64, 48);
        sizes         = s.array<uint64_t>("deepseek41.ple.head_vocab_sizes", GGUF_TYPE_UINT64, 48);
        limits        = s.array<float>("deepseek41.swiglu_clamp_exp", GGUF_TYPE_FLOAT32, 40);
        shared_limits = s.array<float>("deepseek41.swiglu_clamp_shexp", GGUF_TYPE_FLOAT32, 40);
        auto * table  = tensors.at("per_layer_token_embd.weight").t;
        require(table->ne[0] == 256 && table->type == GGML_TYPE_IQ4_NL, "Wrong Engram format");
        for (size_t i = 0; i < 48; ++i) {
            require(sizes[i] && offsets[i] < uint64_t(table->ne[1]) && sizes[i] <= uint64_t(table->ne[1]) - offsets[i],
                    "Invalid Engram range");
        }
        for (int l = 0; l < 40; ++l) {
            require(
                std::isfinite(limits[l]) && limits[l] > 0 && std::isfinite(shared_limits[l]) && shared_limits[l] > 0,
                "Invalid expert clamp");
            for (string op : { "gate", "up", "down" }) {
                auto * t    = projection(l, op).t;
                bool   down = op == "down";
                require(t->ne[0] == (down ? 2304 : 5120) && t->ne[1] == (down ? 5120 : 2304) && t->ne[2] == 384 &&
                            (t->type == GGML_TYPE_IQ1_S || t->type == GGML_TYPE_IQ2_XXS),
                        "Unexpected routed projection");
            }
        }
    }

    void validate_text() const {
        auto dims = [&](const string & name, int x, int y) {
            auto it = tensors.find(name);
            require(it != tensors.end(), "Missing " + name);
            auto * t = it->second.t;
            require(t->ne[0] == x && t->ne[1] == y && t->ne[2] == 1 && t->ne[3] == 1,
                    "Unexpected text tensor shape " + name);
        };
        auto & s = *shards.front();
        require(s.array<uint32_t>("deepseek41.ple.layers", GGUF_TYPE_UINT32, 2) == vector<uint32_t>{ 1, 14 } &&
                    s.array<uint32_t>("deepseek41.attention.kv_source_layers", GGUF_TYPE_UINT32, 4) ==
                        vector<uint32_t>{ 2, 8, 14, 20 } &&
                    s.array<uint32_t>("deepseek41.attention.indexer.source_layers", GGUF_TYPE_UINT32, 8) ==
                        vector<uint32_t>{ 2, 8, 14, 20, 24, 28, 32, 36 },
                "Unexpected attention/Engram plan");
        auto ratios = s.array<int32_t>("deepseek41.attention.compress_ratios", GGUF_TYPE_INT32, 43);
        dims("token_embd.weight", 5120, 129280);
        dims("output.weight", 5120, 129280);
        dims("output_norm.weight", 5120, 1);
        for (int l = 0; l < 40; ++l) {
            auto key = "blk." + std::to_string(l) + ".";
            auto w   = [&](const string & op, int x, int y = 1) {
                dims(key + op + ".weight", x, y);
            };
            require(ratios[l] == (l < 2 ? 0 : l < 20 ? 2 : 1), "Unsupported compression ratio");
            for (string op : { "attn", "ffn" }) {
                w("hc_" + op + "_fn", 20480, 24);
                w("hc_" + op + "_scale", 3);
                w("hc_" + op + "_base", 24);
                w(op + "_norm", 5120);
            }
            w("attn_q_a", 5120, 1280);
            w("attn_q_a_norm", 1280);
            w("attn_q_b", 1280, 32768);
            w("attn_kv", 5120, 512);
            w("attn_kv_a_norm", 512);
            w("attn_output_a", 4096, 8192);
            w("attn_output_b", 8192, 5120);
            w("attn_sinks", 64);
            w("ffn_gate_inp", 5120, 384);
            dims(key + "exp_probs_b.bias", 384, 1);
            w("ffn_gate_shexp", 5120, 2304);
            w("ffn_up_shexp", 5120, 2304);
            w("ffn_down_shexp", 2304, 5120);
            if (l == 1 || l == 14) {
                w("engram_gate", 5120, 4);
                w("engram_kv", 6144, 25600);
            }
            bool owner = l == 2 || l == 8 || l == 14 || l == 20;
            if (owner) {
                w("attn_compressor_kv", 5120, 512);
                w("attn_compressor_norm", 512);
                if (l < 20) {
                    w("attn_compressor_gate", 5120, 512);
                }
                w("indexer.attn_k", 512, 128);
                w("indexer.k_norm", 128);
            }
            if (owner || (l > 20 && l % 4 == 0)) {
                w("indexer.attn_q_b", 1280, 4096);
                w("indexer.proj", 5120, 32);
            }
        }
    }

    const Tensor & projection(int layer, const string & op) const {
        return tensors.at("blk." + std::to_string(layer) + ".ffn_" + op + "_exps.weight");
    }

    floats expert(int layer, int id, const floats & x) const {
        float limit = limits.at(layer);
        require(limit > 0 && std::isfinite(limit), "Invalid clamp");
        auto g = projection(layer, "gate").apply(id, x);
        auto u = projection(layer, "up").apply(id, x);
        for (size_t j = 0; j < g.size(); ++j) {
            float v = std::min(g[j], limit);
            g[j]    = v / (1.0f + std::exp(-v)) * std::clamp(u[j], -limit, limit);
        }
        return projection(layer, "down").apply(id, g);
    }

    vector<uint64_t> rows(const vector<uint32_t> & tokens) const {
        require(!tokens.empty(), "Missing token");
        vector<uint64_t> out;
        for (int l = 0; l < 2; ++l) {
            uint64_t hash = 0;
            for (size_t depth = 0; depth < 4; ++depth) {
                auto token = depth < tokens.size() ? tokens[tokens.size() - 1 - depth] : pad;
                hash ^= uint64_t(mapping.at(token)) * mult[4 * l + depth];
                if (!depth) {
                    continue;
                }
                for (int h = 0; h < 8; ++h) {
                    size_t i = 24 * l + 8 * (depth - 1) + h;
                    // Signed Euclidean remainder after a wrapping 64-bit product.
                    auto   n = sizes[i];
                    auto   r = hash >> 63 ? (n - ((~hash + 1) % n)) % n : hash % n;
                    out.push_back(offsets[i] + r);
                }
            }
        }
        return out;
    }
};

double norm(const floats & x) {
    double sum = 0;
    for (float v : x) {
        sum += double(v) * v;
    }
    require(std::isfinite(sum) && sum > 0, "Nonfinite or empty result");
    return std::sqrt(sum);
}
}  // namespace ds
