// g++ -std=c++17 -O2 test_slot_index.cpp -o test-index
#include "../../ggml/src/ggml-q4-index.h"
#include <cassert>
#include <random>

int main() {
    int matrices[128] = {};
    for (bool enabled : {false, true}) {
        q4_slot_index index;
        index.init(256, enabled);
        for (int i = 0; i < 128; ++i) {
            auto * page = index.bind(&matrices[i]);
            assert(bool(page) == (enabled && i < 120));
            for (int e : {-1, 0, 255, 256}) {
                turing_expert_key key{&matrices[i], e};
                assert(index.lookup(page, key) == -1);
                index.insert(page, key, i);
                assert(index.lookup(page, key) == i);
                index.erase(key);
                assert(index.lookup(page, key) == -1);
            }
        }
        std::mt19937 rng(17);
        std::unordered_map<turing_expert_key, int, turing_expert_key_hash> reference;
        turing_expert_key slots[128]{};
        for (int i = 0; i < 200000; ++i) {
            turing_expert_key key{&matrices[rng()%128], int(rng()%260)};
            auto * page = index.bind(key.base);
            auto it = reference.find(key);
            int found = index.lookup(page, key);
            assert(found == (it == reference.end() ? -1 : it->second));
            if (found >= 0) continue;
            int victim = rng()%128;
            auto old = slots[victim];
            if (old.base) {
                index.erase(old);
                reference.erase(old);
                assert(index.lookup(index.bind(old.base), old) == -1);
            }
            slots[victim] = key;
            index.insert(page, key, victim);
            reference.emplace(key, victim);
            assert(index.lookup(page, key) == victim);
        }
    }
}
