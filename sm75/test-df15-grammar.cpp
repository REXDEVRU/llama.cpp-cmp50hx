// Linux executable interposes just the context accessors in libllama-common.
// The model vocabulary, template, grammar and both sampling chains are real.
#include "chat.h"
#include "sampling.h"
#include "llama-cpp.h"
#include "llama-ext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

static const llama_model * model;
static std::vector<float> scores;
static std::vector<llama_token_data> prefix;
static bool compact;
static int requested, reads, syncs;

const llama_model * llama_get_model(const llama_context *) { return model; }
void llama_synchronize(llama_context *) { ++syncs; }
llama_token llama_get_sampled_token_ith(llama_context *, int32_t) { return LLAMA_TOKEN_NULL; }
float * llama_get_sampled_probs_ith(llama_context *, int32_t) { return nullptr; }
float * llama_get_sampled_logits_ith(llama_context *, int32_t) { return nullptr; }
llama_token * llama_get_sampled_candidates_ith(llama_context *, int32_t) { return nullptr; }
float * llama_get_logits_ith(llama_context *, int32_t idx) {
    assert(!compact && idx == requested);
    return scores.data();
}
const llama_token_data * llama_df7_candidates(llama_context *, int idx, size_t * n) {
    assert(idx == requested);
    *n = prefix.size();
    return compact ? prefix.data() : nullptr;
}
const float * llama_df15_full_row(llama_context *, int idx) {
    assert(compact && requested == idx && syncs > 0);
    ++reads;
    return scores.data();
}

static llama_token compare_step(common_sampler * ref, common_sampler * opt, int idx, bool first, int expected_reads) {
    requested = idx;
    compact = false;
    syncs = reads = 0;
    const auto a = common_sampler_sample(ref, nullptr, idx, first);
    compact = true;
    syncs = 0;
    const auto b = common_sampler_sample(opt, nullptr, idx, first);
    assert(syncs && a == b && reads == expected_reads);
    const auto * x = common_sampler_get_candidates(ref, false);
    const auto * y = common_sampler_get_candidates(opt, false);
    assert(x->selected == y->selected && x->size == y->size);
    for (size_t j = 0; j < x->size; ++j) {
        assert(x->data[j].id == y->data[j].id);
        assert(x->data[j].logit == y->data[j].logit && x->data[j].p == y->data[j].p);
    }
    common_sampler_accept(ref, a, true);
    common_sampler_accept(opt, b, true);
    return a;
}

static void exercise(common_params_sampling p, int steps) {
    const auto * vocab = llama_model_get_vocab(model);
    common_sampler_ptr ref(common_sampler_init(model, p));
    common_sampler_ptr opt(common_sampler_init(model, p));
    assert(common_sampler_df7_top_k(ref.get(), 16) == 0);
    assert(common_sampler_df15_grammar_top_k(opt.get(), 16) == 20);
    assert(!common_sampler_df15_grammar_top_k(opt.get(), 1));
    assert(!common_sampler_df15_grammar_top_k(opt.get(), 17));

    llama_sampler_ptr mask(llama_sampler_init_grammar(vocab, common_grammar_value(p.grammar).c_str(), "root"));
    assert(mask);
    if (common_grammar_needs_prefill(p.grammar)) {
        for (auto t : common_tokenize(vocab, p.generation_prompt, false, true)) {
            llama_sampler_accept(mask.get(), t);
        }
    }
    const int n = llama_vocab_n_tokens(vocab);
    int32_t ns = 0;
    const auto * suppress = llama_vocab_get_suppress_tokens(vocab, &ns);
    std::vector<llama_token_data> all(n);
    for (int i = 0; i < n; ++i) {
        all[i] = { i, 0.0f, 0.0f };
    }
    llama_token_data_array array = { all.data(), all.size(), -1, false };
    llama_sampler_apply(mask.get(), &array);
    std::vector<int> valid, invalid;
    for (int i = 0; i < n; ++i) {
        if (llama_vocab_is_eog(vocab, i) || (ns && std::find(suppress, suppress + ns, i) != suppress + ns)) {
            continue;
        }
        (std::isfinite(all[i].logit) ? valid : invalid).push_back(i);
    }
    assert(!valid.empty() && invalid.size() >= 20);
    if (steps > 1) {
        // Restrict subsequent steps to single letters, always valid for [a-z]+.
        valid.clear();
        for (int i = 0; i < n && valid.size() < 24; ++i) {
            auto piece = common_token_to_piece(vocab, i, true);
            if (piece.size() == 1 && piece[0] >= 'a' && piece[0] <= 'z' && std::isfinite(all[i].logit)) {
                valid.push_back(i);
            }
        }
        assert(valid.size() >= 20);
    }
    for (int step = 0; step < steps; ++step) {
        const bool reject = step % 3 == 0;
        const bool first = step % 3 == 2;
        scores.assign(n, -1000.0f);
        prefix.clear();
        for (size_t i = 0; i < std::min<size_t>(valid.size(), 24); ++i) {
            scores[valid[i]] = -float(i)*0.023f;
        }
        for (int i = 0; i < 20; ++i) {
            const int id = reject ? invalid[i] : valid[i];
            if (reject) {
                scores[id] = 40.0f - i;
            }
            prefix.push_back({ id, scores[id], 0.0f });
        }
        const int rows[] = {31, -1, -32, 0, 15, 16};
        const auto token = compare_step(ref.get(), opt.get(), rows[step % 6], first, reject || first);
        assert(std::find(valid.begin(), valid.end(), token) != valid.end());
    }
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model_ptr owner(llama_model_load_from_file(argv[1], mp));
    model = owner.get();
    assert(model);
    common_params_sampling p;
    p.top_k = 20;
    p.seed = 7331;
    p.temp = 1.0f;
    p.min_p = 0;
    p.grammar = {COMMON_GRAMMAR_TYPE_USER, "root ::= [a-z]+\n"};
    exercise(p, 60);
    p.temp = 0;
    exercise(p, 6);
    p.temp = 1;
    for (int i = 0; i < 5; ++i) {
        auto q = p;
        if (i == 0) { q.penalty_repeat = 1.1f; }
        if (i == 1) { q.n_probs = 3; }
        if (i == 2) { q.reasoning_control = true; }
        if (i == 3) { q.penalty_present = 0.3f; }
        if (i == 4) { q.samplers.pop_back(); }
        common_sampler_ptr s(common_sampler_init(model, q));
        assert(!common_sampler_df15_grammar_top_k(s.get(), 16));
    }
    auto tmpl = common_chat_templates_init(model, "");
    for (int i = 0; i < 3; ++i) {
        common_chat_templates_inputs in;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.messages.emplace_back();
        in.messages.back().role = "user";
        in.messages.back().content = "Return 7.";
        const char * schema = R"({"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]})";
        if (i == 2) {
            in.json_schema = schema;
        } else {
            in.tools.push_back({ "return_number", "Return an integer", schema });
            in.tool_choice = i == 0 ? COMMON_CHAT_TOOL_CHOICE_AUTO : COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        }
        common_chat_session session(tmpl.get(), llama_model_get_vocab(model), in);
        auto q = p;
        q.grammar = {};
        session.apply_sampling(q);
        exercise(q, 1);
    }
    std::puts("PASS 69 decisions including rank 21, grammar-first, greedy, seeded continuation, auto/required/schema and five guards");
}
