#include "../common/df7-policy.h"
#include <cassert>

int main() {
    df7_policy p;
    p.configure("auto");
    for (int i = 0; i < 80; ++i) {
        p.observe(3, 2, 45);
        p.observe(5, 6, 12);
        p.observe(5, 2, 0);
    }
    assert(p.limit == 5 && p.by_length[5].rounds == 0);
    for (int i = 0; i < 72; ++i) {
        assert(p.limit == (i < 24 ? 5 : i < 48 ? 4 : 7));
        p.observe(p.limit, 2, p.limit*1000);
    }
    assert(p.limit == 4);
    p.configure("auto");
    for (int i = 0; i < 72; ++i) {
        p.observe(p.limit, 1, p.limit == 5 ? 1000 : 1040);
    }
    assert(p.limit == 7); // hysteresis
    p.configure("5");
    for (int i = 0; i < 100; ++i) {
        p.observe(5, 0, 1000);
    }
    assert(p.limit == 5);
    p.configure(nullptr);
    assert(p.limit == 7 && !p.adaptive && p.by_length[5].rounds == 0);
    p.configure("auto", 15);
    for (int i = 0; i < 80; ++i) {
        p.observe(15, 15, 1200);
        p.observe(14, 14, 900);
    }
    assert(!p.adaptive && p.limit == 15 && p.by_length[15].rounds == 80 && p.by_length[15].tokens == 1280);
    p.configure(nullptr);
    assert(p.limit == 7 && p.by_length[15].rounds == 0);
    df7_stats stats;
    stats.start = 100;
    stats.proposed = 7;
    stats.finish(3, 150);
    stats.finish(3, 180);
    assert(stats.rounds == 1 && stats.policy.by_length[7].tokens == 4 && stats.total == 50);
}
