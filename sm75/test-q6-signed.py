"""Compile the actual Q6_K MMVQ arithmetic twice with a scalar signed DP4A on the host."""
import os
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
src = (root / "ggml/src/ggml-cuda/vecdotq.cuh").read_text()
start = src.index("#define VDR_Q6_K_Q8_1_MMVQ")
body = src[start:src.index("\n}", start)+2]
assert "GGML_CUDA_SM75_Q6_SIGNED_DOT" in body
code = r"""
#include <cstdint>
#include <cstdio>
#include <random>
#define __device__
#define __forceinline__ inline
#define __CUDA_ARCH__ 750
#define QR6_K 2
static int ggml_cuda_dp4a(unsigned a, unsigned b, int c) {
    for (int i = 0; i < 32; i += 8) c += int8_t(a >> i) * int8_t(b >> i);
    return c;
}
namespace reference {
""" + body + """
}
#define GGML_CUDA_SM75_Q6_SIGNED_DOT
namespace candidate {
""" + body + """
}
""" + r"""
int main() {
    static_assert(VDR_Q6_K_Q8_1_MMVQ == 2, "update fixture for VDR");
    std::mt19937 rand(75);
    for (int n = 0; n < 16384 + 100000; ++n) {
        int vl[2], vh[2], u[4];
        int8_t scales[8] = {};
        float d8[2] = {0.25f, 0.125f};
        for (auto & x : vl) x = rand();
        for (auto & x : vh) x = rand();
        for (auto & x : u) x = rand();
        scales[0] = rand();
        scales[4] = rand();
        if (n < 16384) {
            unsigned q = n / 256, a = n % 256;
            for (auto & x : vl) x = (q & 15) * 0x11111111u;
            for (auto & x : vh) x = (q >> 4) * 0x11111111u;
            for (auto & x : u) x = a * 0x01010101u;
            scales[0] = scales[4] = 1;
        }
        float ref = reference::vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, 1.f, d8);
        float got = candidate::vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, 1.f, d8);
        if (got != ref || (n < 16384 && got != 3 * (n / 256 - 32) * int8_t(n % 256))) {
            std::fprintf(stderr, "mismatch at %d: %g %g\n", n, ref, got);
            return 1;
        }
    }
    std::puts("PASS: 16384 scalar pairs, 100000 mixed packed inputs");
}
"""
with tempfile.TemporaryDirectory() as tmp:
    target = pathlib.Path(tmp) / "check"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(target)],
                   input=code, text=True, check=True)
    subprocess.run([str(target)], check=True)
