#pragma once

#include <algorithm>
#include <cmath>

namespace q4_resident {

struct result {
    int count;
    float mass;
};

// Input IDs may be unsorted. Preserve slot order, protect the most probable
// routes, and bound loss by the original normalized mass of displaced IDs.
template<typename IsResident>
result prefer(const float (&prob)[256], int (&ids)[8], float bonus, int protect, IsResident resident) {
    if (!(bonus > 0 && bonus <= 0.2f) || protect < 5 || protect > 7) {
        return {};
    }
    for (float p : prob) {
        if (!std::isfinite(p) || p < 0) {
            return {};
        }
    }
    int changes = 0;
    const auto bounds = std::minmax_element(prob, prob + 256);
    const float delta = bonus * (*bounds.second - *bounds.first);
    float total = 0, displaced = 0;
    bool selected[256] = {};
    int order[8];
    for (int i = 0; i < 8; ++i) {
        if (ids[i] < 0 || ids[i] >= 256 || selected[ids[i]]) {
            return {};
        }
        order[i] = i;
        selected[ids[i]] = true;
        total += prob[ids[i]];
    }
    if (!(total > 0)) {
        return {};
    }
    std::stable_sort(order, order + 8, [&](int a, int b) { return prob[ids[a]] > prob[ids[b]]; });
    for (int k = 7; k >= protect; --k) {
        int & id = ids[order[k]];
        if (displaced + prob[id] > 0.05f * total) {
            break;
        }
        if (resident(id)) {
            continue;
        }
        int best = -1;
        for (int e = 0; e < 256; ++e) {
            if (!selected[e] && prob[e] + delta > prob[id] &&
                (best < 0 || prob[e] > prob[best]) && resident(e)) {
                best = e;
            }
        }
        if (best >= 0) {
            displaced += prob[id];
            selected[best] = true;
            id = best;
            ++changes;
        }
    }
    return { changes, displaced / total };
}

} // namespace q4_resident
