#pragma once

#include <cstdint>

// Require four full slices and keep the original floor for smaller slices. No unused turns carry over.
struct df15_catchup {
    int decoder = -1;
    int prompt  = -1;
    int next_pos = 0;
    int rows = 0;
    int steps = 0;
    uint64_t first_gen = 0;
    uint64_t last_gen = 0;

    // Run before admitting any prompt rows. Consume the window even on fast output.
    bool due(int gen_task, int prompt_task, int pos, int remaining, uint64_t generated) {
        if (decoder != gen_task || prompt != prompt_task || pos != next_pos ||
                generated <= last_gen || generated - last_gen > 16 || remaining <= 772 + 656) {
            *this = {};
            return false;
        }
        if (steps < 4 || rows < 1920) {
            return false;
        }
        const bool slow = generated - first_gen < 4u * steps;
        *this = {};
        return slow;
    }

    // Count only completed admissions, excluding the rows in the first equal split.
    void admit(int gen_task, int prompt_task, int pos, int count, uint64_t generated) {
        if (!steps) {
            first_gen = generated;
        }
        decoder = gen_task;
        prompt = prompt_task;
        next_pos = pos;
        rows += count;
        ++steps;
        last_gen = generated;
    }
};

// A mixed batch always advances both requests. Do not retain turns across tasks.
struct df15_schedule {
    // Limit only the new prompt rows. With sequential split_equal and slot 0
    // decoding, the first ubatch takes one matching row per decode row.
    static int prompt_rows(int prompt_pos, int gen_pos, int remaining, int gen_slot, int decode_rows,
                           bool short_step = false) {
        const int longest = prompt_pos > gen_pos ? prompt_pos : gen_pos;
        int rows = longest < 32768 ? 640 : longest < 65536 ? 512 : longest < 131072 ? 384 : 256;
        // Leave headroom for the KV snapshot at the start of the final ubatch.
        if (remaining <= 768 + 4 && rows > 512) {
            rows = 512;
        }
        const int shared = gen_slot == 0 ? decode_rows : 0;
        // A short verification result is a hint for one step only. Never split
        // a slice that can already reach the next mandatory KV checkpoint.
        if (short_step && decode_rows == 16 && rows == 640 && remaining > 772 + rows + shared) {
            rows = 512;
        }
        return rows + shared;
    }

    template<class Slot>
    static bool independent(const Slot & slot) {
        const auto & task = *slot.task;
        return slot.track_df7 && slot.df7_max == 15 && !slot.audio_stream && slot.lora.empty() &&
            !task.is_child() && !task.is_parent() && !task.n_tokens_shared && slot.id_slot_donor < 0 &&
            slot.n_tokens_split < 0 && !slot.shares_cells && !task.tokens.n_media() && !slot.prompt.tokens.n_media();
    }

    // Keep the original checkpoints at ubatch + 4 and 4, and all user boundaries.
    // Suppress only intermediate snapshots introduced by slicing the last ubatch.
    static bool redundant(int remaining_at_start, int ubatch, bool user_start, int last_remaining) {
        return !user_start && remaining_at_start > 4 && remaining_at_start < ubatch + 4 &&
               last_remaining > remaining_at_start && last_remaining <= ubatch + 4;
    }
};
