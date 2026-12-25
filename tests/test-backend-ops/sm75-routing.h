#pragma once

#include "common.h"

// Rotate ranks between tokens. Include a skipped rank and an odd final assignment.
template<class Base>
struct sm75_routing : Base {
    using Base::Base;

    void initialize_tensors(ggml_context * ctx) override {
        Base::initialize_tensors(ctx);
        auto * ids = ggml_get_tensor(ctx, "ids");
        GGML_ASSERT(ids && ids->ne[0] == this->n_mats && ggml_is_contiguous(ids));
        std::vector<int32_t> data(ggml_nelements(ids), -1);
        for (int t = 0; t < ids->ne[1]; ++t) {
            for (int r = 0; r < this->n_used; ++r) {
                const int id = this->skip ? (t + r) % this->n_used : t*this->n_used + r;
                GGML_ASSERT(id < this->n_mats);
                if (!this->skip || t != 1 || r != 0) {
                    data[t*this->n_mats + r] = id;
                }
            }
        }
        ggml_backend_tensor_set(ids, data.data(), 0, ggml_nbytes(ids));
    }
};
