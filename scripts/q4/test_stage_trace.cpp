// Host-only accounting and output contract. No CUDA headers needed.
#include "ggml-q4-stage-trace.h"
#include <cassert>
#include <string>

using q4_stage_trace::counter;

static std::string output(const counter & c, int used, bool full, size_t unit, const uint8_t * mask = nullptr) {
    std::FILE * f = std::tmpfile();
    assert(f);
    c.emit(f, 56, used, full, unit, true, mask);
    std::rewind(f);
    char buf[512] = {};
    const size_t n = std::fread(buf, 1, sizeof(buf), f);
    std::fclose(f);
    return std::string(buf, n);
}

int main() {
    assert(q4_stage_trace::requested("1"));
    assert(!q4_stage_trace::requested(nullptr));
    assert(!q4_stage_trace::requested("0"));
    assert(!q4_stage_trace::requested("10"));
    assert(!q4_stage_trace::requested(""));
    const char * gate = "blk.0.ffn_gate_exps.weight";
    for (auto c : {counter(false, gate, 256, 8), counter(true, gate, 128, 8),
                   counter(true, gate, 256, 4), counter(true, nullptr, 256, 8),
                   counter(true, "blk.40.ffn_gate_exps.weight", 256, 8),
                   counter(true, "blk.1.ffn_up_exps.weight.private", 256, 8)}) {
        c.stage(123);
        assert(output(c, 1, false, 123).empty());
    }
    uint8_t mask[256] = {};
    for (int i = 0; i < 256; ++i) {
        mask[i] = i >= 130 || i % 2 == 0;
    }
    counter packed(true, gate, 256, 8);
    for (int i = 0; i < 65; ++i) {
        packed.stage(401408);
    }
    packed.stage(126*401408);
    assert(output(packed, 191, false, 401408, mask) ==
           "q4-stage layer=0 projection=gate tokens=56 unique=191 policy=packed "
           "expert_bytes=401408 weight_bytes=76668928 stage_calls=66 pinned=1 gap1=65 gap2=0\n");
    counter up(true, "blk.9.ffn_up_exps.weight", 256, 8);
    up.stage(191*401408);
    assert(up.calls == 1 && up.bytes == packed.bytes && std::strcmp(up.projection, "up") == 0);
    // Leading one, internal gaps of one, two and three, trailing two.
    // Select 247 experts. Full staging is one call regardless of the gaps.
    for (int i = 0; i < 256; ++i) {
        mask[i] = i > 0 && i < 254 && i != 3 && i != 6 && i != 7 && (i < 10 || i > 12);
    }
    counter full(true, "blk.39.ffn_down_exps.weight", 256, 8);
    full.stage(256*557056);
    assert(output(full, 247, true, 557056, mask) ==
           "q4-stage layer=39 projection=down tokens=56 unique=247 policy=full "
           "expert_bytes=557056 weight_bytes=142606336 stage_calls=1 pinned=1 gap1=1 gap2=1\n");
    for (int i = 0; i < 256; ++i) {
        mask[i] = i >= 64;
    }
    assert(output(full, 192, true, 557056, mask).find("gap1=0 gap2=0") != std::string::npos);
}
