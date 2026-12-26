#pragma once

// A mixed batch always advances both requests. Do not retain turns across tasks.
struct df15_schedule {
    // Limit only the new prompt rows. With sequential split_equal and slot 0
    // decoding, the first ubatch takes one matching row per decode row.
    static int prompt_rows(int prompt_pos, int gen_pos, int remaining, int gen_slot, int decode_rows) {
        const int longest = prompt_pos > gen_pos ? prompt_pos : gen_pos;
        int rows = longest < 32768 ? 640 : longest < 65536 ? 512 : longest < 131072 ? 384 : 256;
        // Leave headroom for the KV snapshot at the start of the final ubatch.
        if (remaining <= 768 + 4 && rows > 512) {
            rows = 512;
        }
        return rows + (gen_slot == 0 ? decode_rows : 0);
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
