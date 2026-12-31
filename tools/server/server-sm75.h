#pragma once

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

// One model per worker. Resolve once, after local paths are known and before
// any model, draft, communicator or cached kernel switch is initialized.
namespace server_sm75 {

struct hardware {
    bool tp3 = false;
    bool local = false;
    bool draft_on_rank = false;
};

inline hardware probe(const common_params & p) {
    if (p.split_mode != LLAMA_SPLIT_MODE_TENSOR || p.n_gpu_layers == 0) {
        return {};
    }
    auto devs = p.devices;
    if (devs.empty()) {
        // Match llama_model's default tensor device selection.
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                devs.push_back(dev);
            }
        }
    } else if (!devs.back()) {
        devs.pop_back();
    }
    if (devs.size() != 3 || devs[0] == devs[1] || devs[1] == devs[2] || devs[0] == devs[2]) {
        return {};
    }
    for (auto dev : devs) {
        if (!dev || ggml_backend_dev_backend_reg(dev) != ggml_backend_dev_backend_reg(devs.front())) {
            return {};
        }
    }
    using query_fn = bool (*)(ggml_backend_dev_t *, bool *);
    auto query = reinterpret_cast<query_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(devs.front()), "ggml_backend_cuda_sm75_tp3"));
    hardware hw;
    if (query && query(devs.data(), &hw.local)) {
        hw.tp3 = true;
        const auto & draft = p.speculative.draft.devices;
        hw.draft_on_rank = draft.size() == 2 && !draft.back() &&
                            std::find(devs.begin(), devs.end(), draft.front()) != devs.end();
    }
    return hw;
}

struct metadata {
    gguf_context_ptr ctx;

    explicit metadata(const std::string & path) :
        ctx(path.empty() ? nullptr : gguf_init_from_file(path.c_str(), {true, nullptr})) {}

    bool arch(const std::string & name) const {
        const auto id = ctx ? gguf_find_key(ctx.get(), "general.architecture") : -1;
        return id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_STRING &&
               name == gguf_get_val_str(ctx.get(), id);
    }

    bool matches(const char * key, uint32_t value) const {
        const auto id = gguf_find_key(ctx.get(), key);
        return id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_UINT32 &&
               gguf_get_val_u32(ctx.get(), id) == value;
    }

    bool tensor(const std::string & name, ggml_type type, int width, int rows, int experts = 1) const {
        const auto id = gguf_find_tensor(ctx.get(), name.c_str());
        if (id < 0 || gguf_get_tensor_type(ctx.get(), id) != type) {
            return false;
        }
        const auto * ne = gguf_get_tensor_ne(ctx.get(), id);
        return ne[0] == width && ne[1] == rows && ne[2] == experts && ne[3] == 1;
    }

    // Mixed UD quantizations use different types across layers. Check the
    // tested layout rather than inferring a whole model from one tensor.
    int count(int layers, const char * suffix, ggml_type type, int width, int rows, int experts = 1) const {
        int n = 0;
        for (int i = 0; i < layers; ++i) {
            n += tensor("blk." + std::to_string(i) + suffix, type, width, rows, experts);
        }
        return n;
    }
};

using flags = std::vector<std::string>;

inline flags select(const common_params & p, const hardware & hw) {
    if (!hw.tp3 || p.split_mode != LLAMA_SPLIT_MODE_TENSOR || p.n_gpu_layers == 0) {
        return {};
    }
    const auto & spec = p.speculative;
    const auto & d = spec.draft;
    // The parser appends explicit types to a NONE sentinel.
    const auto single_draft = [&](common_speculative_type wanted) {
        return std::count(spec.types.begin(), spec.types.end(), wanted) == 1 &&
               std::all_of(spec.types.begin(), spec.types.end(), [wanted](common_speculative_type type) {
                   return type == COMMON_SPECULATIVE_TYPE_NONE || type == wanted;
               });
    };
    const bool mtp = hw.local && p.n_parallel == 1 && single_draft(COMMON_SPECULATIVE_TYPE_DRAFT_MTP) &&
        p.cache_type_k == GGML_TYPE_Q8_0 && p.cache_type_v == GGML_TYPE_Q8_0;
    metadata target(p.model.path);
    const bool q6 = target.arch("qwen35") && target.matches("qwen35.block_count", 65) &&
        target.matches("general.file_type", LLAMA_FTYPE_MOSTLY_Q6_K) &&
        target.count(65, ".ffn_gate.weight", GGML_TYPE_Q6_K, 5120, 17408) == 38 &&
        target.count(65, ".ffn_up.weight", GGML_TYPE_Q6_K, 5120, 17408) == 31;
    // Qwen3.8 UD Q8_K_XL has a mixed file-type tag but all 65 gate/up
    // pairs are Q8_0. Only select placement, never the dense Q6 cutoff.
    const bool q8_mtp = mtp && p.n_ctx == 262144 && d.n_max == 4 &&
        target.arch("qwen35") && target.matches("qwen35.block_count", 65) &&
        target.count(65, ".ffn_gate.weight", GGML_TYPE_Q8_0, 5120, 17408) == 65 &&
        target.count(65, ".ffn_up.weight", GGML_TYPE_Q8_0, 5120, 17408) == 65;
    const bool muse = target.arch("muse-glimmer") && target.matches("muse-glimmer.block_count", 52) &&
        p.tensor_split[0] == 9 && p.tensor_split[1] == 8 && p.tensor_split[2] == 9 &&
        p.cache_type_k == GGML_TYPE_Q8_0 && p.cache_type_v == GGML_TYPE_Q8_0;
    const bool moe = target.arch("qwen4exp") && target.matches("qwen4exp.block_count", 41);
    const bool moe_q4 = moe && target.matches("general.file_type", LLAMA_FTYPE_MOSTLY_Q4_K_M) &&
        target.count(41, ".ffn_down_exps.weight", GGML_TYPE_Q6_K, 512, 2048, 256) == 24;
    const bool moe_q6 = moe && target.matches("general.file_type", LLAMA_FTYPE_MOSTLY_Q6_K) &&
        target.count(41, ".ffn_gate_exps.weight", GGML_TYPE_Q6_K, 2048, 512, 256) == 40;
    const bool moe_q8 = moe && target.matches("general.file_type", LLAMA_FTYPE_MOSTLY_Q8_0) &&
        target.count(41, ".ffn_gate_exps.weight", GGML_TYPE_Q8_0, 2048, 512, 256) == 40;
    const bool moe_q6_mtp = moe_q6 && mtp && p.n_ctx == 262144 && d.n_max == 2;
    flags out;
    if (muse) {
        if (target.count(52, ".ffn_gate.weight", GGML_TYPE_Q8_0, 6656, 19968) != 52 ||
            target.count(52, ".ffn_up.weight",   GGML_TYPE_Q8_0, 6656, 19968) != 52) {
            return {};
        }
        out = {"GGML_SM75_MUSE_Q8", "GGML_SM75_MUSE_PROJ", "GGML_SM75_MUSE_NORM",
               "GGML_SM75_MUSE_UPLOAD", "GGML_SM75_MUSE_OVERLAP", "GGML_SM75_MUSE_FFN_OVERLAP",
               "GGML_SM75_MUSE_UNIFIED", "GGML_SM75_MUSE_640"};
    } else if (moe_q4 || moe_q6) {
        out = {"GGML_SM75_Q6_MOE_TILE", "GGML_SM75_Q6_PAIR", "GGML_SM75_Q6_PROJECT"};
    } else if (!q6 && !moe_q8 && !q8_mtp) {
        return {};
    }
    // Keep dense K-quant dispatch identical to the untuned fork. The
    // eight-row cutoff remains an explicit override, independent of NUMA.
    if (hw.local && (muse || q6 || q8_mtp || moe_q6_mtp)) {
        out.push_back("GGML_SM75_NCCL_LOCAL");
        out.push_back("NCCL_SHM_LOCALITY");
    }
    const auto wanted = muse ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
    if ((!moe_q6 && !moe_q8 && !muse) || !hw.draft_on_rank || d.n_gpu_layers == 0 || d.probabilistic ||
            d.p_min != 0 || d.n_max != (muse ? 15 : 7) ||
            !single_draft(wanted)) {
        return out;
    }
    metadata draft(d.mparams.path);
    if (!draft.arch("dflash") || !draft.matches("dflash.block_size", muse ? 16 : 8) ||
            !draft.matches("dflash.embedding_length", muse ? 6656 : 2048) ||
            !draft.matches("dflash.conv_kernel_size", 2) || !draft.matches("dflash.conv_group_size", 16)) {
        return out;
    }
    out.insert(out.end(), {"LLAMA_DF7_LOCAL", "LLAMA_DF7_CONV", "LLAMA_DF7_GPU_TOP_K"});
    if (muse && p.n_parallel == 2 && !p.kv_unified && d.n_ubatch == 256) {
        out.insert(out.end(), {"GGML_SM75_MUSE_DRAFT", "GGML_SM75_MUSE_KV",
                               "GGML_SM75_MUSE_SOLO", "GGML_SM75_MUSE_PAIR"});
        if (p.cont_batching && p.n_batch == 2048 && p.n_ubatch == 768) {
            out.push_back("GGML_SM75_MUSE_SCHED");
        }
    }
    return out;
}

inline std::string configure(const common_params & p, const hardware & hw) {
    const auto & mode = p.sm75_optimizations;
    if (mode == "auto") {
        for (const auto & key : select(p, hw)) {
            if (!std::getenv(key.c_str())) {
                common_set_env(key, "1");
            }
        }
    }
    std::string enabled;
    for (const char * key : {
            "GGML_SM75_MUSE_Q8", "GGML_SM75_MUSE_PROJ", "GGML_SM75_MUSE_NORM", "GGML_SM75_MUSE_UPLOAD",
            "GGML_SM75_MUSE_OVERLAP", "GGML_SM75_MUSE_FFN_OVERLAP", "GGML_SM75_MUSE_UNIFIED", "GGML_SM75_MUSE_640",
            "GGML_SM75_MUSE_DRAFT", "GGML_SM75_MUSE_KV", "GGML_SM75_MUSE_SOLO", "GGML_SM75_MUSE_PAIR",
            "GGML_SM75_MUSE_SCHED", "GGML_SM75_MUSE_WALK", "GGML_SM75_K_MMVQ_8", "GGML_SM75_NCCL_LOCAL",
            "NCCL_SHM_LOCALITY", "GGML_SM75_Q6_MOE_TILE", "GGML_SM75_Q6_PROJECT", "GGML_SM75_Q6_PAIR",
            "GGML_SM75_Q8_PAIR", "GGML_SM75_Q6_MOE_MMVQ_MAX", "LLAMA_DF7_VERIFY", "LLAMA_DF7_LOCAL",
            "LLAMA_DF7_CONV", "LLAMA_DF7_GPU_TOP_K"}) {
        const auto value = common_get_env(key);
        if (mode == "off") {
            if (!value.empty()) {
                common_set_env(key, "");
            }
        } else if (!value.empty() && value != "0") {
            enabled += (enabled.empty() ? "" : ",") + std::string(key);
        }
    }
    return enabled.empty() ? "none" : enabled;
}

} // namespace server_sm75
