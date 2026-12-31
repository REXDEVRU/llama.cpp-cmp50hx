// Run in a fresh process with CUDA_VISIBLE_DEVICES="" and one local preset.
// Parse the same arguments as a worker. Only device discovery is simulated.
#include "arg.h"
#include "preset.h"
#include "server-sm75.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main(int argc, char ** argv) {
    const bool real = argc == 3 && std::string(argv[2]) == "--probe";
    if (argc != 2 && !real) {
        return 2;
    }
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset global;
    auto profiles = ctx.load_from_ini(argv[1], global);
    profiles = ctx.cascade(global, profiles);
    CHECK(profiles.size() == 1);
    auto & profile = profiles.begin()->second;
    auto args = profile.to_args("llama-server");
    std::vector<char *> cli;
    bool tp = false, draft = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (!real && args[i] == "--device") {
            tp = args.at(++i) == "CUDA0,CUDA1,CUDA2";
        } else if (!real && args[i] == "--device-draft") {
            draft = args.at(++i) == "CUDA1";
        } else {
            cli.push_back(args[i].data());
        }
    }
    common_params p;
    const bool parsed = common_params_parse(cli.size(), cli.data(), p, LLAMA_EXAMPLE_SERVER);
    if (!parsed || (!real && !tp) || p.sm75_optimizations != "auto") {
        return 1;
    }
    using namespace server_sm75;
    const hardware hw = real ? probe(p) : hardware{tp, true, draft};
    if (real) {
        printf("Detected TP3=%d NUMA=%d draft=%d\n", hw.tp3, hw.local, hw.draft_on_rank);
        tp = hw.tp3;
        draft = hw.draft_on_rank;
        CHECK(tp && hw.local);
    }
    const auto & name = profiles.begin()->first;
    const bool muse = name.find("muse-") == 0;
    const bool dense = name.find("qwen38-27b-q6") == 0;
    const bool moe = name.find("qwen4-35b-a3b-q6") == 0 || name.find("qwen4-35b-a3b-q4") == 0;
    CHECK(draft == (muse || name == "qwen4-35b-a3b-q6-k-xl" || name == "qwen4-35b-a3b-q8-k-xl"));
    const bool mtp_local = name == "qwen38-27b-q8-k-xl" || name == "qwen4-35b-a3b-q6-k-xl-256k-mtp";
    const bool local = dense || muse || mtp_local;
    const auto expected = (muse ? 13u : moe ? 3u : 0u) + (draft ? 3u : 0u) + (local ? 2u : 0u);
    const auto auto_flags = select(p, hw);
    printf("%s expected=%u actual=%zu\n", name.c_str(), expected, auto_flags.size());
    CHECK(auto_flags.size() == expected);
    auto has = [&](const char * key) {
        return std::find(auto_flags.begin(), auto_flags.end(), key) != auto_flags.end();
    };
    CHECK(has("GGML_SM75_MUSE_UNIFIED") == muse);
    CHECK(has("GGML_SM75_MUSE_SCHED") == muse);
    CHECK(has("LLAMA_DF7_GPU_TOP_K") == draft);
    CHECK(!has("GGML_SM75_K_MMVQ_8"));
    CHECK(has("GGML_SM75_Q6_PROJECT") == moe);
    CHECK(!has("GGML_SM75_MUSE_WALK") && !has("GGML_SM75_Q8_PAIR"));
    CHECK(select(p, {}).empty());
    CHECK(has("GGML_SM75_NCCL_LOCAL") == local);
    CHECK(has("NCCL_SHM_LOCALITY") == local);
    CHECK(select(p, {tp, false, draft}).size() == expected - (local ? 2 : 0));
    if (mtp_local) {
        auto other = p;
        other.n_ctx = 131072;
        CHECK(select(other, hw).size() == expected - 2);
        other.n_ctx = p.n_ctx;
        other.speculative.draft.n_max++;
        CHECK(select(other, hw).size() == expected - 2);
        other = p;
        other.n_parallel = 2;
        CHECK(select(other, hw).size() == expected - 2);
        other = p;
        other.cache_type_v = GGML_TYPE_F16;
        CHECK(select(other, hw).size() == expected - 2);
        other = p;
        other.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        CHECK(select(other, hw).size() == expected - 2);
    }
    if (draft) {
        CHECK(select(p, {tp, true, false}).size() == expected - (muse ? 8 : 3));
        p.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        CHECK(select(p, hw).size() == expected - (muse ? 8 : 3));
        p.speculative.types.pop_back();
    }
    if (muse) {
        p.n_parallel = 1;
        CHECK(select(p, hw).size() == expected - 5);
        p.n_parallel = 2;
        p.tensor_split[0] = 8;
        CHECK(select(p, hw).empty());
        p.tensor_split[0] = 9;
    }
    common_set_env("GGML_SM75_MUSE_UNIFIED", "0");
    common_set_env("GGML_SM75_MUSE_WALK", "1");
    p.sm75_optimizations = "manual";
    CHECK(configure(p, hw) == "GGML_SM75_MUSE_WALK");
    p.sm75_optimizations = "auto";
    configure(p, hw);
    for (const auto & key : auto_flags) {
        CHECK(common_get_env(key) == (key == "GGML_SM75_MUSE_UNIFIED" ? "0" : "1"));
    }
    if (dense) {
        CHECK(common_get_env("GGML_SM75_K_MMVQ_8").empty());
        common_set_env("GGML_SM75_K_MMVQ_8", "1");
        configure(p, hw);
        CHECK(common_get_env("GGML_SM75_K_MMVQ_8") == "1");
    }
    if (local) {
        common_set_env("GGML_SM75_NCCL_LOCAL", "0");
        configure(p, hw);
        CHECK(common_get_env("GGML_SM75_NCCL_LOCAL") == "0");
    }
    p.sm75_optimizations = "off";
    CHECK(configure(p, hw) == "none");
    CHECK(common_get_env("GGML_SM75_MUSE_WALK").empty());
    CHECK(common_get_env("GGML_SM75_K_MMVQ_8").empty());
    for (const auto & key : auto_flags) {
        CHECK(common_get_env(key).empty());
    }
}
