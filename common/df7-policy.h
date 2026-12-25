#pragma once

#include <cstdint>
#include <cstring>

// Keep the trained block intact. Only the eight-position draft supports adaptive verification.
struct df7_policy {
    struct sample {
        int rounds = 0;
        int64_t tokens = 0;
        int64_t us = 0;
        double rate() const { return us > 0 ? 1e6*tokens/us : 0; }
    };
    sample by_length[16] = {};
    int limit = 7;
    bool adaptive = false;

    void configure(const char * value, int max_draft = 7) {
        *this = df7_policy{};
        if (max_draft == 15) {
            limit = 15;
            return;
        }
        if (!value) {
            return;
        }
        adaptive = std::strcmp(value, "auto") == 0;
        if (adaptive || std::strcmp(value, "5") == 0) {
            limit = 5;
        } else if (std::strcmp(value, "4") == 0) {
            limit = 4;
        }
    }

    void observe(int proposed, int accepted, int64_t us) {
        if (proposed != limit || accepted < 0 || accepted > limit || us <= 0) {
            return; // truncated by slot budget or confidence cutoff
        }
        auto & s = by_length[limit];
        ++s.rounds;
        s.tokens += accepted + 1;
        s.us += us;
        if (!adaptive || s.rounds % 24 != 0) {
            return;
        }
        // Probe each length once, then require a 6% gain before switching.
        const int candidates[] = {5, 4, 7};
        int best = limit;
        for (int k : candidates) {
            if (by_length[k].rounds == 0) {
                limit = k;
                return;
            }
            if (by_length[k].rate() > by_length[best].rate()) {
                best = k;
            }
        }
        if (by_length[best].rate() > s.rate()*1.06) {
            limit = best;
        }
    }
};

// Host intervals. GPU work queued by injection can complete in a later interval.
struct df7_stats {
    df7_policy policy;
    int64_t start = 0;
    int64_t draft = 0;
    int64_t verify = 0;
    int64_t inject = 0;
    int64_t sample = 0;
    int64_t rollback = 0;
    int64_t total = 0;
    int rounds = 0;
    int proposed = 0;
    int replays = 0;

    void finish(int accepted, int64_t now) {
        if (!start) {
            return;
        }
        ++rounds;
        total += now - start;
        policy.observe(proposed, accepted, now - start);
        start = 0;
    }
};
