#pragma once

#include <cstdint>

// Values never refer to request buffers, scheduler state or graph objects.
namespace q4_submission {
enum class phase { unknown, prefill, decode, verify };
enum class view { unknown, full, prefix, remainder, callback };

struct origin {
    uint64_t submission = 0;
    unsigned ubatch = 0;
    int request = -1;
    phase kind = phase::unknown;
};

struct record {
    origin source;
    int split = -1;
    view part = view::unknown;
    int begin = 0;
    int end = 0;
};

inline const char * name(phase p) {
    switch (p) {
        case phase::prefill: return "prefill";
        case phase::decode:  return "decode";
        case phase::verify:  return "verify";
        default:             return "unknown";
    }
}

inline const char * name(view v) {
    switch (v) {
        case view::full:      return "full";
        case view::prefix:    return "prefix";
        case view::remainder: return "remainder";
        case view::callback:  return "callback";
        default:              return "unknown";
    }
}

// One owner in ggml-base. Only the inline backend call sees the current view.
class scope {
    const scope * & active;
    const scope * previous;
    const void * backend;
    const void * graph;
    const record value;
public:
    scope(const scope * & slot, const void * b, const void * g, record r)
        : active(slot), previous(slot), backend(b), graph(g), value(r) { active = this; }
    ~scope() { active = previous; }
    scope(const scope &) = delete;
    scope & operator=(const scope &) = delete;

    static record read(const scope * slot, const void * b, const void * g) {
        return slot && slot->backend == b && slot->graph == g ? slot->value : record{};
    }
};
} // namespace q4_submission
