#include "../common/df15-schedule.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int checks = 0;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::abort(); } ++checks; } while (0)

struct tokens_mock {
    int media = 0;
    int n_media() const { return media; }
};
struct task_mock {
    tokens_mock tokens;
    bool child = false, parent = false;
    int n_tokens_shared = 0;
    bool is_child() const { return child; }
    bool is_parent() const { return parent; }
};
struct slot_mock {
    task_mock * task;
    struct { tokens_mock tokens; } prompt = {};
    bool track_df7 = true, audio_stream = false, shares_cells = false;
    int df7_max = 15, id_slot_donor = -1, n_tokens_split = -1;
    std::vector<int> lora = {};
};

static void guards() {
    task_mock task;
    slot_mock s{&task};
    CHECK(df15_schedule::independent(s));
#define REJECT(field, value) do { auto saved = field; field = value; CHECK(!df15_schedule::independent(s)); field = saved; } while (0)
    REJECT(task.child, true);
    REJECT(task.parent, true);
    REJECT(task.n_tokens_shared, 1);
    REJECT(task.tokens.media, 1);
    REJECT(s.prompt.tokens.media, 1);
    REJECT(s.track_df7, false);
    REJECT(s.df7_max, 7);
    REJECT(s.id_slot_donor, 0);
    REJECT(s.n_tokens_split, 0);
    REJECT(s.audio_stream, true);
    REJECT(s.shares_cells, true);
    REJECT(s.lora, std::vector<int>(1));
#undef REJECT

    for (int id : {0, 1}) {
        for (int n = 1; n <= 16; ++n) {
            const int shared = id == 0 ? n : 0;
            CHECK(df15_schedule::prompt_rows(0, 32767, 773, id, n) == 640 + shared);
            CHECK(df15_schedule::prompt_rows(0, 0, 772, id, n) == 512 + shared);
            CHECK(df15_schedule::prompt_rows(32768, 0, 3000, id, n) == 512 + shared);
            CHECK(df15_schedule::prompt_rows(0, 65535, 3000, id, n) == 512 + shared);
            CHECK(df15_schedule::prompt_rows(65536, 0, 3000, id, n) == 384 + shared);
            CHECK(df15_schedule::prompt_rows(0, 131071, 772, id, n) == 384 + shared);
            CHECK(df15_schedule::prompt_rows(0, 131072, 772, id, n) == 256 + shared);
        }
    }
    CHECK(!df15_schedule::redundant(516, 768, true, 772));
    CHECK(!df15_schedule::redundant(516, 768, false, 773));
    CHECK(!df15_schedule::redundant(4, 768, false, 772));
    CHECK(!df15_schedule::redundant(4, 768, false, 260));
    CHECK(!df15_schedule::redundant(772, 768, false, 1028));
    CHECK(df15_schedule::redundant(260, 768, false, 772));
}

// Replay text-only prompt boundaries. Full decode blocks stay in front.
static void replay(int cached, int total, int decoder, bool report) {
    int pos = cached, mixed = 0, max_rows = 0;
    std::vector<int> checkpoints;
    while (pos < total) {
        const int start = pos;
        const int limit = df15_schedule::prompt_rows(pos, 23543, total - pos, decoder, 16);
        while (pos < total && pos - start < limit) {
            ++pos;
            if (total - pos == 772 || total - pos == 4) {
                break;
            }
        }
        const int n = pos - start;
        CHECK(n > 0 && n <= limit && n + 16 <= 768);
        max_rows = std::max(max_rows, n);
        ++mixed;
        if (start > 0 && total - pos < 768 && (checkpoints.empty() ||
                !df15_schedule::redundant(total - start, 768, false, checkpoints.back()))) {
            checkpoints.push_back(total - start);
        }
    }
    CHECK(pos == total);
    CHECK(checkpoints.size() <= 2);
    if (total - cached > 772) {
        CHECK(checkpoints == std::vector<int>({772, 4}));
    }
    if (report) {
        std::printf("slot=%d cached=%d total=%d mixed=%d decode_only=0 max_prompt_rows=%d\n",
                    decoder, cached, total, mixed, max_rows);
    }
}

int main() {
    guards();
    for (int slot : {0, 1}) {
        for (int n : {1, 4, 5, 255, 256, 257, 512, 528, 640, 656, 657, 768, 771, 772, 773, 2048, 23543, 524287}) {
            replay(0, n, slot, false);
            replay(4096, 4096 + std::min(n, 520192), slot, false);
        }
        replay(3470, 23543, slot, true);
    }
    std::printf("PASS: %d DF15 scheduling checks\n", checks);
}
