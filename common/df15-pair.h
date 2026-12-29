#pragma once

// A compact result belongs to the whole batch. Require two complete,
// disjoint blocks and the same sampler width. Either slot may come first.
template<class Slots, class Batch, class Sampler>
int df15_pair_top_k(Slots & slots, const Batch & batch, int off, Sampler sampler) {
    if (off != 0 || slots.size() != 2 || batch.size() != 32 || batch.view.size() != 32) {
        return 0;
    }
    int k = 0;
    unsigned covered = 0;
    for (auto & slot : slots) {
        if (slot.spec_i_batch.size() != 16 || slot.spec_draft.size() != 15) {
            return 0;
        }
        const int first = slot.spec_i_batch[0];
        if (first != 0 && first != 16) {
            return 0;
        }
        for (int j = 0; j < 16; ++j) {
            const int i = first + j;
            if (slot.spec_i_batch[j] != i || batch.tokens[i].id_slot != slot.id ||
                    batch.tokens[i].is_prompt || batch.view.tokens[i].seq_id != slot.id ||
                    !batch.tokens[i].output || !batch.view.tokens[i].output) {
                return 0;
            }
        }
        const int width = sampler(slot);
        if (width < 1 || width > 127 || (k && k != width)) {
            return 0;
        }
        k = width;
        covered |= 1u << (first/16);
    }
    return covered == 3 ? k : 0;
}

// A mid-prompt slice has no sampler output. Require exactly one dense
// verification prefix; the final prompt token always takes the raw path.
template<class Slot, class Batch>
bool df15_mixed_layout(const Slot & gen, const Slot & prompt, const Batch & batch, int off) {
    if (off != 0 || batch.size() != batch.view.size() || batch.size() < 32 || batch.size() > 768 ||
            gen.id == prompt.id || gen.spec_i_batch.size() != 16 || gen.spec_draft.size() != 15 ||
            !prompt.spec_i_batch.empty() || !prompt.spec_draft.empty()) {
        return false;
    }
    for (int i = 0; i < batch.size(); ++i) {
        const bool verify = i < 16;
        const int id = verify ? gen.id : prompt.id;
        const auto & t = batch.tokens[i];
        const auto & v = batch.view.tokens[i];
        if ((verify && gen.spec_i_batch[i] != i) || t.id_slot != id || v.seq_id != id ||
                t.is_prompt == verify || bool(t.output) != verify || bool(v.output) != verify) {
            return false;
        }
    }
    return true;
}
