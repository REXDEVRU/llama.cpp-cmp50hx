#include "../common/df15-pair.h"
#include <algorithm>
#include <cstdio>
#include <vector>

struct slot {
    int id, k;
    std::vector<int> spec_i_batch, spec_draft;
};
struct row {
    int id_slot, seq_id;
    bool output, is_prompt;
};
struct view_type {
    std::vector<row> tokens;
    int size() const { return (int) tokens.size(); }
};
struct pair_batch : view_type {
    view_type view;
};

int main() {
    int checks = 0;
    for (int first : {0, 1}) {
        std::vector<slot> slots = {{0, 21, {}, {}}, {1, 21, {}, {}}};
        pair_batch batch;
        for (int j = 0; j < 32; ++j) {
            const int id = first ^ (j/16);
            slots[id].spec_i_batch.push_back(j);
            if (j%16) {
                slots[id].spec_draft.push_back(j);
            }
            batch.tokens.push_back({id, id, true, false});
        }
        batch.view.tokens = batch.tokens;
        auto check = [&](int expected, int off = 0) {
            ++checks;
            return df15_pair_top_k(slots, batch, off, [](const slot & s) { return s.k; }) == expected;
        };
        if (!check(21) || !check(0, 1)) {
            return 1;
        }
        for (int k : {0, 1, 127, 128}) {
            slots[0].k = k;
            if (!check(0)) {
                return 2;
            }
            slots[1].k = k;
            if (!check(k == 1 || k == 127 ? k : 0)) {
                return 3;
            }
            slots[0].k = slots[1].k = 21;
        }
        for (int j = 0; j < 32; ++j) {
            auto & t = batch.tokens[j];
            auto & r = batch.view.tokens[j];
            auto & idx = slots[r.seq_id].spec_i_batch[j%16];
            for (auto * value : {&t.id_slot, &r.seq_id, &idx}) {
                *value ^= 1;
                if (!check(0)) {
                    return 4;
                }
                *value ^= 1;
            }
            for (auto * value : {&t.output, &t.is_prompt, &r.output}) {
                *value = !*value;
                if (!check(0)) {
                    return 5;
                }
                *value = !*value;
            }
        }
        std::swap(slots[0], slots[1]);
        if (!check(21)) {
            return 6;
        }
        slots[0].spec_draft.pop_back();
        if (!check(0)) {
            return 7;
        }
        slots[0].spec_draft.push_back(1);
        batch.view.tokens.pop_back();
        if (!check(0)) {
            return 8;
        }
    }
    printf("PASS: %d DF15 batch and sampler guards\n", checks);
}
