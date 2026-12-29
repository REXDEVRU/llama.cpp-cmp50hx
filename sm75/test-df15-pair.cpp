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
    for (int id : {0, 1}) {
        for (int n : {1, 4, 15, 16, 17, 240, 256, 384, 512, 640, 655, 656, 752, 753}) {
            slot gen{id, 20, {}, {}}, prompt{1-id, 0, {}, {}};
            pair_batch batch;
            for (int i = 0; i < 16+n; ++i) {
                const bool output = i < 16;
                const int owner = output ? id : 1-id;
                if (output) {
                    gen.spec_i_batch.push_back(i);
                    if (i) {
                        gen.spec_draft.push_back(i);
                    }
                }
                batch.tokens.push_back({owner, owner, output, !output});
            }
            batch.view.tokens = batch.tokens;
            auto check = [&](bool expected, int off = 0) {
                ++checks;
                return df15_mixed_layout(gen, prompt, batch, off) == expected;
            };
            const bool valid = n >= 16 && n <= 752;
            if (!check(valid) || !check(false, 1)) {
                return 9;
            }
            if (!valid) {
                continue;
            }
            for (int i = 0; i < n+16; ++i) {
                auto & t = batch.tokens[i];
                auto & r = batch.view.tokens[i];
                for (auto * value : {&t.id_slot, &r.seq_id}) {
                    *value ^= 1;
                    if (!check(false)) {
                        return 10;
                    }
                    *value ^= 1;
                }
                for (auto * value : {&t.output, &t.is_prompt, &r.output}) {
                    *value = !*value;
                    if (!check(false)) {
                        return 11;
                    }
                    *value = !*value;
                }
            }
            prompt.spec_i_batch.push_back(16);
            if (!check(false)) {
                return 12;
            }
            prompt.spec_i_batch.clear();
            std::swap(gen.spec_i_batch[1], gen.spec_i_batch[2]);
            if (!check(false)) {
                return 13;
            }
            std::swap(gen.spec_i_batch[1], gen.spec_i_batch[2]);
            batch.view.tokens.pop_back();
            if (!check(false)) {
                return 14;
            }
        }
    }
    printf("PASS: %d DF15 batch and sampler guards\n", checks);
}
