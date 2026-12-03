#include "llama-sampler.h"

#include "llama-impl.h"
#include "llama-grammar.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

//
// candidates
//

static const auto by_logit_desc = [](const llama_token_data & a, const llama_token_data & b) {
    return a.logit > b.logit;
};

// Puts the npartial candidates of cur with the highest logits at the start of res, in descending order;
// res may hold more candidates after them, in no order. cur is not changed.
static void top_logits(const llama_token_data_array & cur, int npartial, std::vector<llama_token_data> & res) {
    // the candidates go into buckets by logit over [-10, 10], and only the buckets that are needed get sorted
    constexpr int   n_buckets = 128;
    constexpr float scale     = n_buckets / 20.0f;
    constexpr float offset    = 10.0f * scale;

    std::vector<int> bucket_of(cur.size);
    int count[n_buckets] = {};
    for (size_t i = 0; i < cur.size; i++) {
        bucket_of[i] = std::clamp(int(scale * cur.data[i].logit + offset), 0, n_buckets - 1);
        count[bucket_of[i]]++;
    }

    int lowest = n_buckets - 1;
    int n_have = count[lowest];
    while (n_have < npartial && lowest > 0) {
        n_have += count[--lowest];
    }
    res.resize(n_have);

    llama_token_data * fill[n_buckets];
    auto * ptr = res.data();
    for (int b = n_buckets - 1; b >= lowest; b--) {
        fill[b] = ptr;
        ptr += count[b];
    }
    for (size_t i = 0; i < cur.size; i++) {
        if (bucket_of[i] >= lowest) {
            *fill[bucket_of[i]]++ = cur.data[i];
        }
    }

    // fill[b] is now the end of bucket b
    for (int b = n_buckets - 1; b > lowest; b--) {
        std::sort(fill[b] - count[b], fill[b], by_logit_desc);
    }
    auto * last = fill[lowest] - count[lowest];
    std::partial_sort(last, res.data() + npartial, fill[lowest], by_logit_desc);
}

// keeps the npartial candidates with the highest logits, sorted
static void keep_top_logits(llama_token_data_array * cur_p, int npartial) {
    if (npartial <= 128) {
        std::partial_sort(cur_p->data, cur_p->data + npartial, cur_p->data + cur_p->size, by_logit_desc);
    } else {
        std::vector<llama_token_data> top;
        top_logits(*cur_p, npartial, top);
        std::copy(top.data(), top.data() + npartial, cur_p->data);
    }
    cur_p->size   = npartial;
    cur_p->sorted = true;
}

static float max_logit(const llama_token_data_array * cur_p) {
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted) {
        for (size_t i = 1; i < cur_p->size; ++i) {
            max_l = std::max(max_l, cur_p->data[i].logit);
        }
    }
    return max_l;
}

static void softmax(llama_token_data_array * cur_p, bool do_sort) {
    GGML_ASSERT(cur_p->size > 0);

    if (do_sort && !cur_p->sorted) {
        keep_top_logits(cur_p, cur_p->size);
    }

    const float max_l = max_logit(cur_p);
    float cum_sum = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        cum_sum += p;
    }
    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= cum_sum;
    }
}

static void divide_probs(llama_token_data_array * cur_p, float by) {
    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= by;
    }
}

static int sample_by_prob(const llama_token_data_array * cur_p, std::mt19937 & rng) {
    std::vector<float> probs(cur_p->size);
    for (size_t i = 0; i < cur_p->size; ++i) {
        probs[i] = cur_p->data[i].p;
    }
    return std::discrete_distribution<int>(probs.begin(), probs.end())(rng);
}

static void apply_temp(llama_token_data_array * cur_p, float temp) {
    if (temp > 0.0f) {
        for (size_t i = 0; i < cur_p->size; ++i) {
            cur_p->data[i].logit /= temp;
        }
        return;
    }

    // only the first of the candidates with the highest logit stays
    size_t best = 0;
    for (size_t i = 1; i < cur_p->size; ++i) {
        const size_t loser = cur_p->data[i].logit > cur_p->data[best].logit ? std::exchange(best, i) : i;
        cur_p->data[loser].logit = -INFINITY;
    }
}

static void apply_top_k(llama_token_data_array * cur_p, int32_t k) {
    if (k <= 0) {
        return;
    }
    k = std::min(k, (int) cur_p->size);
    if (!cur_p->sorted) {
        keep_top_logits(cur_p, k);
    }
    cur_p->size = k;
}

static uint32_t get_rng_seed(uint32_t seed) {
    if (seed != LLAMA_DEFAULT_SEED) {
        return seed;
    }
    // a random_device without entropy is a fixed pseudo random sequence
    static const bool is_rd_prng = std::random_device().entropy() == 0;
    if (is_rd_prng) {
        return (uint32_t) std::chrono::system_clock::now().time_since_epoch().count();
    }
    return std::random_device()();
}

//
// sampler interface
//

struct llama_sampler * llama_sampler_init(struct llama_sampler_i * iface, llama_sampler_context_t ctx) {
    return new llama_sampler { iface, ctx };
}

const char * llama_sampler_name(const struct llama_sampler * smpl) {
    return smpl->iface ? smpl->iface->name(smpl) : "(null)";
}

void llama_sampler_accept(struct llama_sampler * smpl, llama_token token) {
    if (smpl && smpl->iface->accept) {
        smpl->iface->accept(smpl, token);
    }
}

void llama_sampler_apply(struct llama_sampler * smpl, struct llama_token_data_array * cur_p) {
    if (smpl) {
        GGML_ASSERT(smpl->iface->apply);
        smpl->iface->apply(smpl, cur_p);
    }
}

void llama_sampler_reset(struct llama_sampler * smpl) {
    if (smpl && smpl->iface->reset) {
        smpl->iface->reset(smpl);
    }
}

struct llama_sampler * llama_sampler_clone(const struct llama_sampler * smpl) {
    if (!smpl) {
        return nullptr;
    }
    if (smpl->iface->clone) {
        return smpl->iface->clone(smpl);
    }
    if (smpl->ctx == nullptr) {
        return llama_sampler_init(smpl->iface, nullptr);
    }
    GGML_ABORT("the sampler does not support cloning");
}

void llama_sampler_free(struct llama_sampler * smpl) {
    if (smpl == nullptr) {
        return;
    }
    if (smpl->iface->free) {
        smpl->iface->free(smpl);
    }
    delete smpl;
}

void llama_sampler_copy(const struct llama_sampler * src, struct llama_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT(src->iface == dst->iface && "llama_sampler_copy: cannot copy between different sampler types");

    if (dst->iface->copy_state) {
        dst->iface->copy_state(src, dst);
        return;
    }

    // without copy_state, dst takes over the state of a clone of src
    llama_sampler * tmp = llama_sampler_clone(src);
    if (dst->iface->free) {
        dst->iface->free(dst);
    }
    dst->ctx = tmp->ctx;
    delete tmp;
}

// The functions of llama_sampler_i for a sampler whose state is a T: they call the members of T of the same
// name. hooks says which of the optional ones T has.
enum sampler_hooks : int {
    HAS_ACCEPT   = 1,
    HAS_RESET    = 2,
    RUNS_BACKEND = 4, // backend_init, backend_apply, copy_state
    HAS_INPUTS   = 8, // backend_set_input, backend_reset
};

template <typename T, int hooks>
struct sampler_fn {
    static T & self(const llama_sampler * smpl) {
        return *(T *) smpl->ctx;
    }
    static const char * name(const llama_sampler * smpl) {
        return self(smpl).name();
    }
    static void accept(llama_sampler * smpl, llama_token token) {
        self(smpl).accept(token);
    }
    static void apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
        self(smpl).apply(cur_p);
    }
    static void reset(llama_sampler * smpl) {
        self(smpl).reset();
    }
    static llama_sampler * clone(const llama_sampler * smpl) {
        T * copy = new T(self(smpl));
        if constexpr ((hooks & HAS_INPUTS) != 0) {
            // the inputs belong to the sampling graph of the sampler that was copied
            copy->backend_reset();
        }
        return llama_sampler_init(smpl->iface, copy);
    }
    static void free(llama_sampler * smpl) {
        delete &self(smpl);
    }
    static bool backend_init(llama_sampler * smpl, ggml_backend_buffer_type_t buft, uint32_t n_outputs_max_per_seq) {
        return self(smpl).backend_init(smpl, buft, n_outputs_max_per_seq);
    }
    static void backend_apply(llama_sampler * smpl, ggml_context * ctx, ggml_cgraph *, llama_sampler_data * data) {
        self(smpl).backend_apply(ctx, data);
    }
    static void backend_set_input(llama_sampler * smpl) {
        self(smpl).backend_set_input();
    }
    static void backend_reset(llama_sampler * smpl) {
        self(smpl).backend_reset();
    }
    static void copy_state(const llama_sampler * src, llama_sampler * dst) {
        self(dst).copy_state(self(src));
    }
};

template <typename T, int hooks = 0>
constexpr llama_sampler_i sampler_iface() {
    using fn = sampler_fn<T, hooks>;
    llama_sampler_i iface = {
        fn::name, nullptr, fn::apply, nullptr, fn::clone, fn::free, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    };
    if constexpr ((hooks & HAS_ACCEPT) != 0) {
        iface.accept = fn::accept;
    }
    if constexpr ((hooks & HAS_RESET) != 0) {
        iface.reset = fn::reset;
    }
    if constexpr ((hooks & RUNS_BACKEND) != 0) {
        iface.backend_init  = fn::backend_init;
        iface.backend_apply = fn::backend_apply;
        iface.copy_state    = fn::copy_state;
    }
    if constexpr ((hooks & HAS_INPUTS) != 0) {
        iface.backend_set_input = fn::backend_set_input;
        iface.backend_reset     = fn::backend_reset;
    }
    return iface;
}

// A sampler that does nothing, in place of one whose parameters disable it. Its ctx is its name.
static struct llama_sampler_i llama_sampler_empty_i = {
    /* .name              = */ [](const llama_sampler * smpl) { return (const char *) smpl->ctx; },
    /* .accept            = */ [](llama_sampler *, llama_token) {},
    /* .apply             = */ [](llama_sampler *, llama_token_data_array *) {},
    /* .reset             = */ [](llama_sampler *) {},
    /* .clone             = */ [](const llama_sampler * smpl) { return llama_sampler_init(smpl->iface, smpl->ctx); },
    /* .free              = */ nullptr,
    /* .backend_init      = */ [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; },
    /* .backend_accept    = */ [](llama_sampler *, ggml_context *, ggml_cgraph *, ggml_tensor *) {},
    /* .backend_apply     = */ [](llama_sampler *, ggml_context *, ggml_cgraph *, llama_sampler_data *) {},
    /* .backend_set_input = */ [](llama_sampler *) {},
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ nullptr,
};

static struct llama_sampler * llama_sampler_init_empty(const char * name) {
    return llama_sampler_init(&llama_sampler_empty_i, const_cast<char *>(name));
}

//
// backend sampling
//

struct llama_sampler_backend_probe {
    ggml_context_ptr ctx;
    ggml_cgraph * gf;
};

static llama_sampler_backend_probe llama_sampler_backend_probe_graph(
        llama_sampler * sampler,
        int64_t         n_candidates,
        uint32_t        max_nodes,
        bool            with_candidates) {
    ggml_init_params params = {
        /*.mem_size   =*/ max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error("failed to create ggml context");
    }

    auto * ctx = ctx_ptr.get();
    auto * gf  = ggml_new_graph_custom(ctx, max_nodes, false);

    llama_sampler_data data = {
        /*.logits       =*/ ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_candidates),
        /*.probs        =*/ nullptr,
        /*.sampled      =*/ nullptr,
        /*.candidates   =*/ with_candidates ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_candidates) : nullptr,
    };

    if (sampler->iface->backend_reset) {
        sampler->iface->backend_reset(sampler);
    }
    sampler->iface->backend_apply(sampler, ctx, gf, &data);

    for (auto * output : { data.logits, data.probs, data.sampled, data.candidates }) {
        if (output) {
            ggml_build_forward_expand(gf, output);
        }
    }

    if (sampler->iface->backend_reset) {
        sampler->iface->backend_reset(sampler);
    }

    return { std::move(ctx_ptr), gf };
}

static bool llama_sampler_backend_support(
        llama_sampler              * smpl,
        ggml_backend_buffer_type_t   buft) {
    auto * device = ggml_backend_buft_get_device(buft);
    if (!device) {
        // the CPU backend supports all of them
        return true;
    }

    auto probe = llama_sampler_backend_probe_graph(smpl, 128*1024, GGML_DEFAULT_GRAPH_SIZE, true);

    for (int i = 0; i < ggml_graph_n_nodes(probe.gf); i++) {
        struct ggml_tensor * op = ggml_graph_node(probe.gf, i);

        if (!ggml_backend_dev_supports_op(device, op)) {
            LLAMA_LOG_WARN("%s: device '%s' does not have support for op %s needed for sampler '%s'\n",
                    __func__, ggml_backend_dev_name(device), ggml_op_name(op->op), smpl->iface->name(smpl));

            return false;
        }
    }

    return true;
}

// Base of the samplers that can run on the backend. After backend_init the name says how that went:
// "+name" runs on the backend, "-name" uses an op the backend does not support.
struct llama_sampler_backend {
    llama_sampler_backend(const char * name) : plain_name(name), shown_name(name) {}

    // a copy has not been through backend_init
    llama_sampler_backend(const llama_sampler_backend & other) : llama_sampler_backend(other.plain_name.c_str()) {}

    const char * name() const {
        return shown_name.c_str();
    }

    void init(bool support) {
        GGML_ASSERT(this->is_init == false);

        is_init    = true;
        shown_name = (support ? "+" : "-") + plain_name;
    }

    bool backend_init(llama_sampler * smpl, ggml_backend_buffer_type_t buft, uint32_t /*n_outputs_max_per_seq*/) {
        const bool support = llama_sampler_backend_support(smpl, buft);
        init(support);
        return support;
    }

    // for the samplers without state besides their parameters
    void copy_state(const llama_sampler_backend &) {}

private:
    std::string plain_name;
    std::string shown_name;

    bool is_init = false;
};

//
// chain
//

static llama_sampler_chain & chain_of(const llama_sampler * smpl) {
    return *(llama_sampler_chain *) smpl->ctx;
}

// calls f for the samplers at the start of the chain that run on the backend
template <typename F>
static void for_backend_samplers(const llama_sampler * smpl, F && f) {
    for (auto & entry : chain_of(smpl).samplers) {
        if (!entry.is_backend) {
            break;
        }
        f(entry.ptr);
    }
}

static const char * llama_sampler_chain_name(const struct llama_sampler * /*smpl*/) {
    return "chain";
}

static void llama_sampler_chain_accept(struct llama_sampler * smpl, llama_token token) {
    auto & chain = chain_of(smpl);

    time_meas tm(chain.t_sample_us, chain.params.no_perf);

    for (auto & entry : chain.samplers) {
        llama_sampler_accept(entry.ptr, token);
    }
    chain.n_sample++;
}

static void llama_sampler_chain_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto & chain = chain_of(smpl);

    time_meas tm(chain.t_sample_us, chain.params.no_perf);

    // the samplers at the start that ran on the backend are not applied again
    bool on_backend = chain.is_init;

    for (auto & entry : chain.samplers) {
        on_backend = on_backend && entry.is_backend;
        if (!on_backend && entry.ptr->iface->apply) {
            llama_sampler_apply(entry.ptr, cur_p);
        }
    }
}

static void llama_sampler_chain_reset(struct llama_sampler * smpl) {
    for (auto & entry : chain_of(smpl).samplers) {
        llama_sampler_reset(entry.ptr);
    }
}

static struct llama_sampler * llama_sampler_chain_clone(const struct llama_sampler * smpl) {
    const auto & chain = chain_of(smpl);

    auto * result = llama_sampler_chain_init(chain.params);
    for (const auto & entry : chain.samplers) {
        llama_sampler_chain_add(result, llama_sampler_clone(entry.ptr));
    }
    return result;
}

static void llama_sampler_chain_free(struct llama_sampler * smpl) {
    auto * chain = &chain_of(smpl);

    for (auto & entry : chain->samplers) {
        llama_sampler_free(entry.ptr);
    }
    delete chain;
}

static bool llama_sampler_chain_backend_init(
        struct llama_sampler       * smpl,
        ggml_backend_buffer_type_t   buft,
        uint32_t                     n_outputs_max_per_seq) {
    auto * chain = &chain_of(smpl);

    GGML_ASSERT(chain->is_init == false && "llama_sampler_chain_backend_init() called twice");

    chain->is_init = true;

    // the samplers run on the backend up to the first one that cannot
    bool on_backend = true;
    for (auto & entry : chain->samplers) {
        const auto * iface = entry.ptr->iface;
        on_backend = on_backend && iface->backend_init && iface->backend_init(entry.ptr, buft, n_outputs_max_per_seq);
        entry.is_backend = on_backend;
    }

    const auto probe = llama_sampler_backend_probe_graph(smpl, 128*1024, GGML_DEFAULT_GRAPH_SIZE, false);

    uint32_t n_tensors = 0;
    for (auto * t = ggml_get_first_tensor(probe.ctx.get()); t; t = ggml_get_next_tensor(probe.ctx.get(), t)) {
        n_tensors++;
    }
    chain->n_nodes = std::max<uint32_t>(ggml_graph_n_nodes(probe.gf), n_tensors);

    return on_backend;
}

static void llama_sampler_chain_backend_accept(
        struct llama_sampler * smpl,
        ggml_context * ctx,
        ggml_cgraph * gf,
        struct ggml_tensor * selected_token) {
    for_backend_samplers(smpl, [&](llama_sampler * s) {
        if (s->iface->backend_accept) {
            s->iface->backend_accept(s, ctx, gf, selected_token);
        }
    });
}

static void llama_sampler_chain_backend_apply(
          struct llama_sampler      * smpl,
          struct ggml_context       * ctx,
          struct ggml_cgraph        * gf,
          struct llama_sampler_data * data) {
    auto * chain = &chain_of(smpl);

    GGML_ASSERT(chain->is_init && "llama_sampler_chain_backend_init() not called");

    for_backend_samplers(smpl, [&](llama_sampler * s) {
        if (s->iface->backend_apply) {
            s->iface->backend_apply(s, ctx, gf, data);
        }
    });
}

static void llama_sampler_chain_backend_set_input(struct llama_sampler * smpl) {
    for_backend_samplers(smpl, [](llama_sampler * s) {
        if (s->iface->backend_set_input) {
            s->iface->backend_set_input(s);
        }
    });
}

static void llama_sampler_chain_backend_reset(struct llama_sampler * smpl) {
    for_backend_samplers(smpl, [](llama_sampler * s) {
        if (s->iface->backend_reset) {
            s->iface->backend_reset(s);
        }
    });
}

static void llama_sampler_chain_copy_state(const struct llama_sampler * src, struct llama_sampler * dst) {
    const auto & src_chain = chain_of(src);
    auto       & dst_chain = chain_of(dst);

    GGML_ASSERT(src_chain.samplers.size() == dst_chain.samplers.size());

    for (size_t i = 0; i < src_chain.samplers.size(); ++i) {
        llama_sampler_copy(src_chain.samplers[i].ptr, dst_chain.samplers[i].ptr);
    }

    // is_init, n_nodes and is_backend stay: they belong to the sampling graph of dst
    dst_chain.params      = src_chain.params;
    dst_chain.cur         = src_chain.cur;
    dst_chain.t_sample_us = src_chain.t_sample_us;
    dst_chain.n_sample    = src_chain.n_sample;
}

static struct llama_sampler_i llama_sampler_chain_i = {
    /* .name              = */ llama_sampler_chain_name,
    /* .accept            = */ llama_sampler_chain_accept,
    /* .apply             = */ llama_sampler_chain_apply,
    /* .reset             = */ llama_sampler_chain_reset,
    /* .clone             = */ llama_sampler_chain_clone,
    /* .free              = */ llama_sampler_chain_free,
    /* .backend_init      = */ llama_sampler_chain_backend_init,
    /* .backend_accept    = */ llama_sampler_chain_backend_accept,
    /* .backend_apply     = */ llama_sampler_chain_backend_apply,
    /* .backend_set_input = */ llama_sampler_chain_backend_set_input,
    /* .backend_reset     = */ llama_sampler_chain_backend_reset,
    /* .copy_state        = */ llama_sampler_chain_copy_state,
};

static bool is_chain(const llama_sampler * smpl) {
    return smpl && smpl->iface == &llama_sampler_chain_i;
}

struct llama_sampler_chain_params llama_sampler_chain_default_params() {
    return { /*.no_perf =*/ true };
}

struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params) {
    auto * chain = new llama_sampler_chain {};
    chain->params = params;
    return llama_sampler_init(&llama_sampler_chain_i, chain);
}

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler) {
    GGML_ASSERT(sampler != nullptr);
    GGML_ASSERT(sampler->iface == &llama_sampler_chain_i);
    GGML_ASSERT(chain_of(sampler).is_init);

    return chain_of(sampler).n_nodes;
}

llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx) {
    const llama_token   sampled_token  = llama_get_sampled_token_ith     (ctx, idx);
    const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
    const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
    const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

    if (sampled_token != LLAMA_TOKEN_NULL) {
        LLAMA_LOG_DEBUG("%s: Backend sampler selected token for idx %d. Skipping CPU samplers\n", __func__, idx);
        llama_sampler_accept(smpl, sampled_token);
        return sampled_token;
    }

    std::vector<llama_token_data> cur_local;
    auto & cur = is_chain(smpl) ? chain_of(smpl).cur : cur_local;

    if (sampled_probs || sampled_logits) {
        cur.resize(sampled_probs ? llama_get_sampled_probs_count_ith(ctx, idx) : llama_get_sampled_logits_count_ith(ctx, idx));
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] = llama_token_data { sampled_ids[i], sampled_logits[i], sampled_probs ? sampled_probs[i] : 0.0f };
        }
    } else {
        const auto * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);

        cur.resize(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
        for (size_t token_id = 0; token_id < cur.size(); token_id++) {
            cur[token_id] = llama_token_data { (llama_token) token_id, logits[token_id], 0.0f };
        }
    }

    llama_token_data_array cur_p = {
        /* .data       = */ cur.data(),
        /* .size       = */ cur.size(),
        /* .selected   = */ -1,
        /* .sorted     = */ false,
    };

    llama_sampler_apply(smpl, &cur_p);

    GGML_ASSERT(cur_p.selected >= 0 && cur_p.selected < (int32_t) cur_p.size);

    const auto token = cur_p.data[cur_p.selected].id;

    llama_sampler_accept(smpl, token);

    return token;
}

void llama_sampler_chain_add(struct llama_sampler * chain, struct llama_sampler * smpl) {
    chain_of(chain).samplers.push_back({ /* .is_backend = */ false, smpl });
}

struct llama_sampler * llama_sampler_chain_get(struct llama_sampler * chain, int32_t i) {
    if (!is_chain(chain)) {
        return nullptr;
    }
    if (i == -1) {
        return chain;
    }
    const auto & samplers = chain_of(chain).samplers;
    return i < 0 || (size_t) i >= samplers.size() ? nullptr : samplers[i].ptr;
}

struct llama_sampler * llama_sampler_chain_remove(struct llama_sampler * chain, int32_t i) {
    auto & samplers = chain_of(chain).samplers;

    if (i < 0 || (size_t) i >= samplers.size()) {
        return nullptr;
    }
    auto * result = samplers[i].ptr;
    samplers.erase(samplers.begin() + i);
    return result;
}

int32_t llama_sampler_chain_n(const struct llama_sampler * chain) {
    return chain_of(chain).samplers.size();
}

//
// samplers
//

// greedy

struct llama_sampler_greedy : llama_sampler_backend {
    void apply(llama_token_data_array * cur_p) {
        cur_p->selected = 0;
        for (size_t i = 1; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit > cur_p->data[cur_p->selected].logit) {
                cur_p->selected = i;
            }
        }
    }

    void reset() {}

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        ggml_tensor * curl = ggml_argmax(ctx, logits);
        ggml_set_name(curl, "greedy_argmax");

        if (data->candidates != nullptr) {
            ggml_tensor * candidates = ggml_reshape_2d(ctx, data->candidates, 1, ggml_nelements(data->candidates));
            curl = ggml_get_rows(ctx, candidates, curl);
            ggml_set_name(curl, "greedy_sampled_token");
        }

        data->sampled = curl;
    }
};

static llama_sampler_i llama_sampler_greedy_i = sampler_iface<llama_sampler_greedy, HAS_RESET | RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_greedy() {
    return llama_sampler_init(&llama_sampler_greedy_i, new llama_sampler_greedy { "greedy" });
}

// dist

struct llama_sampler_dist : llama_sampler_backend {
    const uint32_t seed;
          uint32_t seed_cur;

    std::mt19937 rng;

    // With several outputs per sequence the uniforms of a graph run come from rng_backend, a copy of rng,
    // and rng advances by one draw for each token that is accepted: the tokens that are sampled and then
    // not accepted do not advance it.
    bool backend_transactional;
    std::mt19937 rng_backend;
    size_t n_backend_draws_generated;
    size_t n_backend_draws_committed;

    std::vector<ggml_tensor *> inp_uniforms; // of the current sampling graph

    // a double, because the float distribution gives another sequence for the same rng
    static double draw(std::mt19937 & rng) {
        return std::uniform_real_distribution<double>(0.0f, 1.0f)(rng);
    }

    void backend_begin() {
        rng_backend               = rng;
        n_backend_draws_generated = 0;
        n_backend_draws_committed = 0;
    }

    void copy_state(const llama_sampler_dist & src) {
        seed_cur                  = src.seed_cur;
        rng                       = src.rng;
        rng_backend               = src.rng_backend;
        n_backend_draws_generated = src.n_backend_draws_generated;
        n_backend_draws_committed = src.n_backend_draws_committed;
    }

    void apply(llama_token_data_array * cur_p) {
        if (cur_p->size == 0) {
            cur_p->selected = -1;
            return;
        }
        cur_p->selected = 0;

        if (cur_p->size == 1) {
            // one draw for each output, as on the backend
            draw(rng);
            cur_p->data[0].p = 1.0f;
            return;
        }

        const float max_l = max_logit(cur_p);
        double sum = 0.0f;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const float p = expf(cur_p->data[i].logit - max_l);
            cur_p->data[i].p = p;
            sum += p;
        }

        const double target = sum * draw(rng);
        double running = 0.0f;
        bool   found   = false;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (!found) {
                running += cur_p->data[i].p;
                if (running >= target) {
                    cur_p->selected = i;
                    found = true;
                }
            }
            cur_p->data[i].p /= sum;
        }
        if (!found) {
            cur_p->selected = cur_p->size - 1;
        }
    }

    void accept(llama_token) {
        if (backend_transactional && n_backend_draws_committed < n_backend_draws_generated) {
            draw(rng);
            ++n_backend_draws_committed;
        }
    }

    void reset() {
        seed_cur = get_rng_seed(seed);
        rng.seed(seed_cur);
        backend_begin();
    }

    bool backend_init(llama_sampler * smpl, ggml_backend_buffer_type_t buft, uint32_t n_outputs_max_per_seq) {
        const bool res = llama_sampler_backend::backend_init(smpl, buft, n_outputs_max_per_seq);

        backend_transactional = n_outputs_max_per_seq > 1;
        backend_begin();

        return res;
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        ggml_tensor * inp_uniform = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_format_name(inp_uniform, "uniform_%zu", inp_uniforms.size());
        ggml_set_input(inp_uniform);
        inp_uniforms.push_back(inp_uniform);

        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ggml_set_name(probs, "dist_probs");

        ggml_tensor * cumsum = ggml_cumsum(ctx, probs);
        ggml_set_name(cumsum, "dist_cumsum");

        // cumsum - uniform turns positive at the candidate to select: the mask is 0 before it and 1 from it on
        ggml_tensor * diff = ggml_sub(ctx, cumsum, inp_uniform);
        ggml_set_name(diff, "dist_cumsum");

        ggml_tensor * mask = ggml_step(ctx, diff);
        ggml_set_name(mask, "dist_mask");

        // so its sum is the number of candidates from the selected one on, and the index is n - sum
        ggml_tensor * idxf = ggml_sum(ctx, mask);
        ggml_set_name(idxf, "dist_index_f32");

        idxf = ggml_clamp(ctx, idxf, 1.0f, mask->ne[0]);

        ggml_tensor * idx = ggml_cast(ctx, ggml_scale_bias(ctx, idxf, -1.0f, mask->ne[0]), GGML_TYPE_I32);
        ggml_set_name(idx, "dist_index_i32");

        ggml_tensor * sampled_token = idx;
        if (data->candidates != nullptr) {
            ggml_tensor * candidates = ggml_reshape_2d(ctx, data->candidates, 1, ggml_nelements(data->candidates));

            sampled_token = ggml_get_rows(ctx, candidates, idx);
            ggml_set_name(sampled_token, "dist_sampled_token");
        }

        data->sampled = sampled_token;
        data->probs   = probs;
    }

    void backend_set_input() {
        GGML_ASSERT(!inp_uniforms.empty());

        auto & rng_cur = backend_transactional ? rng_backend : rng;

        for (auto * inp_uniform : inp_uniforms) {
            GGML_ASSERT(inp_uniform != nullptr);

            const float rnd = draw(rng_cur);
            ggml_backend_tensor_set(inp_uniform, &rnd, 0, sizeof(float));

            n_backend_draws_generated += backend_transactional;
        }
    }

    void backend_reset() {
        inp_uniforms.clear();
    }
};

static llama_sampler_i llama_sampler_dist_i =
    sampler_iface<llama_sampler_dist, HAS_ACCEPT | HAS_RESET | RUNS_BACKEND | HAS_INPUTS>();

struct llama_sampler * llama_sampler_init_dist(uint32_t seed) {
    const auto seed_cur = get_rng_seed(seed);
    return llama_sampler_init(&llama_sampler_dist_i, new llama_sampler_dist {
        "dist", seed, seed_cur, std::mt19937(seed_cur), false, std::mt19937(seed_cur), 0, 0, {},
    });
}

void llama_sampler_backend_begin(llama_sampler * sampler) {
    GGML_ASSERT(sampler != nullptr);

    if (sampler->iface == &llama_sampler_chain_i) {
        for_backend_samplers(sampler, llama_sampler_backend_begin);
    } else if (sampler->iface == &llama_sampler_dist_i) {
        auto * dist = (llama_sampler_dist *) sampler->ctx;
        if (dist->backend_transactional) {
            dist->backend_begin();
        }
    }
}

// top-k

struct llama_sampler_top_k : llama_sampler_backend {
    const int32_t k;

    void apply(llama_token_data_array * cur_p) {
        apply_top_k(cur_p, k);
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        ggml_tensor * top_k = ggml_top_k(ctx, logits, k);
        ggml_set_name(top_k, "top_k");

        if (data->candidates) {
            ggml_tensor * candidates_rows = ggml_reshape_2d(ctx, data->candidates, 1, data->candidates->ne[0]);
            data->candidates = ggml_get_rows(ctx, candidates_rows, top_k);
            ggml_set_name(data->candidates, "top_k_candidates");
        } else {
            data->candidates = top_k;
        }

        ggml_tensor * logits_rows = ggml_reshape_2d(ctx, logits, 1, logits->ne[0]);
        data->logits = ggml_get_rows(ctx, logits_rows, top_k);
        ggml_set_name(data->logits, "top_k_rows");
    }
};

static llama_sampler_i llama_sampler_top_k_i = sampler_iface<llama_sampler_top_k, RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_top_k(int32_t k) {
    if (k <= 0) {
        return llama_sampler_init_empty("?top-k");
    }
    return llama_sampler_init(&llama_sampler_top_k_i, new llama_sampler_top_k { "top-k", k });
}

// top-p

struct llama_sampler_top_p : llama_sampler_backend {
    const float  p;
    const size_t min_keep;

    std::vector<llama_token_data> buf_sort;

    void apply(llama_token_data_array * cur_p) {
        if (p >= 1.0f) {
            return;
        }

        softmax(cur_p, false);

        // of many unsorted candidates only the first k are sorted, into buf_sort; all of them once that is not enough
        size_t k = cur_p->size;
        auto * sorted = cur_p->data;
        auto sort_first = [&](size_t n) {
            k = n;
            top_logits(*cur_p, k, buf_sort);
            sorted = buf_sort.data();
        };

        if (!cur_p->sorted && cur_p->size > 1024) {
            sort_first(256);
        } else if (!cur_p->sorted) {
            keep_top_logits(cur_p, k);
        }

        float cum_sum = 0.0f;
        size_t last_idx = cur_p->size;

        for (size_t i = 0; i < cur_p->size; ++i) {
            cum_sum += sorted[i].p;

            if (cum_sum >= p && i + 1 >= min_keep) {
                last_idx = i + 1;
                break;
            }
            if (!cur_p->sorted && i == k - 1) {
                sort_first(cur_p->size);
            }
        }

        if (!cur_p->sorted) {
            std::copy(sorted, sorted + last_idx, cur_p->data);
            cur_p->sorted = true;
        }
        cur_p->size = last_idx;
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        auto ggml_sort = [ctx](ggml_tensor * a, ggml_tensor * b) {
            GGML_ASSERT(ggml_nrows(a) == 1);
            ggml_tensor * a_reshaped = ggml_reshape_2d(ctx, a, 1, a->ne[0]);
            return ggml_get_rows(ctx, a_reshaped, b);
        };

        ggml_tensor * sorted_idx = ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC);
        ggml_set_name(sorted_idx, "top_p_sorted_idx");

        ggml_tensor * sorted_logits = ggml_sort(logits, sorted_idx);
        ggml_set_name(sorted_logits, "top_p_sorted_logits");

        sorted_logits = ggml_reshape_1d(ctx, sorted_logits, ggml_nelements(sorted_logits));
        ggml_tensor * softmax = ggml_soft_max(ctx, sorted_logits);
        ggml_set_name(softmax, "top_p_softmax");

        if (data->candidates) {
            data->candidates = ggml_sort(data->candidates, sorted_idx);
        } else {
            data->candidates = sorted_idx;
        }
        ggml_set_name(data->candidates, "top_p_candidates");

        ggml_tensor * cdf = ggml_cumsum(ctx, softmax);
        ggml_set_name(cdf, "top_p_cdf");

        // p - cdf is positive for the candidates to keep
        ggml_tensor * cdf_scaled = ggml_scale_bias(ctx, cdf, -1.0f, p);
        ggml_set_name(cdf_scaled, "top_p_cdf_scaled");

        ggml_tensor * mask = ggml_step(ctx, cdf_scaled);
        ggml_set_name(mask, "top_p_mask");

        // the sum of the mask is the index of the first candidate after them, which is kept too
        ggml_tensor * idxf = ggml_sum(ctx, mask);
        ggml_set_name(idxf, "top_p_index_f32");

        idxf = ggml_clamp(ctx, idxf, 0.0f, mask->ne[0] - 1);

        ggml_tensor * ones = ggml_scale_bias(ctx, idxf, 0.0f, 1.0f);
        ggml_set_name(ones, "top_p_ones");

        ggml_tensor * mask_reshaped = ggml_reshape_2d(ctx, mask, 1, mask->ne[0]);

        mask_reshaped = ggml_set_rows(ctx, mask_reshaped, ones, ggml_cast(ctx, idxf, GGML_TYPE_I32));
        mask = ggml_reshape_1d(ctx, mask_reshaped, mask->ne[0]);

        // log(1) = 0 keeps a logit, log(0) = -inf discards it
        ggml_tensor * top_p_bias = ggml_log(ctx, mask);
        ggml_set_name(top_p_bias, "top_p_bias");

        data->logits = ggml_add(ctx, sorted_logits, top_p_bias);
        ggml_set_name(data->logits, "top_p_logits");
    }
};

static llama_sampler_i llama_sampler_top_p_i = sampler_iface<llama_sampler_top_p, RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_top_p(float p, size_t min_keep) {
    if (p >= 1.0f) {
        return llama_sampler_init_empty("?top-p");
    }
    return llama_sampler_init(&llama_sampler_top_p_i, new llama_sampler_top_p { "top-p", p, min_keep, {} });
}

// min-p

struct llama_sampler_min_p : llama_sampler_backend {
    const float  p;
    const size_t min_keep;

    void apply(llama_token_data_array * cur_p) {
        if (p <= 0.0f || !cur_p->size) {
            return;
        }

        // a candidate stays when its probability is at least p times the highest one
        if (!cur_p->sorted) {
            float max_l = -FLT_MAX;
            for (size_t i = 0; i < cur_p->size; ++i) {
                max_l = std::max(max_l, cur_p->data[i].logit);
            }
            const float min_logit = max_l + logf(p);

            size_t n_keep = 0;
            for (size_t i = 0; i < cur_p->size; ++i) {
                n_keep += cur_p->data[i].logit >= min_logit;
            }
            if (n_keep > 0 && n_keep >= min_keep) {
                auto * end = std::remove_if(cur_p->data, cur_p->data + cur_p->size, [&](const llama_token_data & td) {
                    return !(td.logit >= min_logit);
                });
                cur_p->size = end - cur_p->data;
                return;
            }

            keep_top_logits(cur_p, cur_p->size);
        }

        const float min_logit = cur_p->data[0].logit + logf(p);
        size_t i = 1;
        while (i < cur_p->size && (!(cur_p->data[i].logit < min_logit) || i < min_keep)) {
            i++;
        }
        cur_p->size = i;
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        ggml_tensor * max_idx = ggml_argmax(ctx, logits);
        ggml_set_name(max_idx, "max_idx");

        ggml_tensor * logits_rows = ggml_reshape_2d(ctx, logits, 1, logits->ne[0]);
        ggml_set_name(logits_rows, "logits_rows");

        ggml_tensor * max_logit = ggml_get_rows(ctx, logits_rows, max_idx);
        ggml_set_name(max_logit, "max_logit");

        ggml_tensor * threshold = ggml_scale_bias(ctx, max_logit, 1.0f, logf(p));
        ggml_set_name(threshold, "min_p_threshold");

        ggml_tensor * sub = ggml_sub(ctx, logits, threshold);

        // 1 for the logits above the threshold, 0 for the others
        ggml_tensor * mask = ggml_step(ctx, sub);
        ggml_set_name(mask, "min_p_mask");

        ggml_tensor * min_p_bias = ggml_log(ctx, mask);
        ggml_set_name(min_p_bias, "min_p_bias");

        data->logits = ggml_add(ctx, logits, min_p_bias);
        ggml_set_name(data->logits, "min_p_logits");
    }
};

static llama_sampler_i llama_sampler_min_p_i = sampler_iface<llama_sampler_min_p, RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_min_p(float p, size_t min_keep) {
    if (p <= 0.0f) {
        return llama_sampler_init_empty("?min-p");
    }
    return llama_sampler_init(&llama_sampler_min_p_i, new llama_sampler_min_p { "min-p", p, min_keep });
}

// typical

struct llama_sampler_typical {
    const float  p;
    const size_t min_keep;

    const char * name() const {
        return "typical";
    }

    void apply(llama_token_data_array * cur_p) {
        if (p >= 1.0f) {
            return;
        }

        softmax(cur_p, true);

        // the candidates in the order of the distance of their surprise from the entropy
        std::vector<float> distance(cur_p->size);
        float entropy = 0.0f;
        for (size_t i = 0; i < cur_p->size; ++i) {
            distance[i] = -logf(cur_p->data[i].p);
            entropy += cur_p->data[i].p * distance[i];
        }
        for (float & d : distance) {
            d = fabsf(d - entropy);
        }

        std::vector<size_t> indices(cur_p->size);
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
            return distance[a] < distance[b];
        });

        float cum_sum = 0.0f;
        size_t n_keep = 0;
        while (n_keep < indices.size()) {
            cum_sum += cur_p->data[indices[n_keep++]].p;
            if (cum_sum > p && n_keep >= min_keep) {
                break;
            }
        }

        std::vector<llama_token_data> kept(n_keep);
        for (size_t i = 0; i < n_keep; ++i) {
            kept[i] = cur_p->data[indices[i]];
        }
        std::copy(kept.begin(), kept.end(), cur_p->data);
        cur_p->size   = n_keep;
        cur_p->sorted = false;
    }
};

static llama_sampler_i llama_sampler_typical_i = sampler_iface<llama_sampler_typical>();

struct llama_sampler * llama_sampler_init_typical(float p, size_t min_keep) {
    if (p >= 1.0f) {
        return llama_sampler_init_empty("?typical");
    }
    return llama_sampler_init(&llama_sampler_typical_i, new llama_sampler_typical { p, min_keep });
}

// temp

// graph of the plain temperature: scales the logits, or keeps the highest one for a temperature of 0 or below
static void llama_sampler_backend_temp_sampling(
        struct ggml_context       * ctx,
        struct llama_sampler_data * data,
        float                       temp) {
    if (temp <= 0.0f) {
        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        ggml_tensor * max_idx = ggml_argmax(ctx, logits);
        ggml_set_name(max_idx, "temp_max_idx");

        if (data->candidates) {
            ggml_tensor * candidates_rows = ggml_reshape_2d(ctx, data->candidates, 1, ggml_nelements(data->candidates));
            data->candidates = ggml_get_rows(ctx, candidates_rows, max_idx);
        } else {
            data->candidates = max_idx;
        }

        ggml_tensor * logits_rows = ggml_reshape_2d(ctx, logits, 1, ggml_nelements(logits));
        data->logits = ggml_get_rows(ctx, logits_rows, max_idx);

        return;
    }

    data->logits = ggml_scale(ctx, data->logits, 1.0f / temp);
}

struct llama_sampler_temp : llama_sampler_backend {
    const float temp;

    void apply(llama_token_data_array * cur_p) {
        apply_temp(cur_p, temp);
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        llama_sampler_backend_temp_sampling(ctx, data, temp);
    }
};

static llama_sampler_i llama_sampler_temp_i = sampler_iface<llama_sampler_temp, RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_temp(float temp) {
    if (temp == 1.0f) {
        return llama_sampler_init_empty("?temp");
    }
    return llama_sampler_init(&llama_sampler_temp_i, new llama_sampler_temp { "temp", temp });
}

// temp-ext: with a delta, the temperature goes from temp - delta to temp + delta with the entropy of the candidates

struct llama_sampler_temp_ext : llama_sampler_backend {
    const float temp;
    const float delta;
    const float exponent;

    void apply(llama_token_data_array * cur_p) {
        if (!(delta > 0)) {
            apply_temp(cur_p, temp);
            return;
        }
        if (cur_p->size <= 1) {
            return;
        }

        const float min_temp = std::max(0.0f, temp - delta);
        const float max_temp = temp + delta;

        const float max_entropy = -logf(1.0f / cur_p->size);

        softmax(cur_p, true);

        float entropy = 0.0f;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const float prob = cur_p->data[i].p;
            if (prob > 0.0f) {
                entropy -= prob * logf(prob);
            }
        }

        const float dyn_temp = min_temp + (max_temp - min_temp) * powf(entropy / max_entropy, exponent);

        apply_temp(cur_p, dyn_temp);

        // the probabilities of the scaled logits, in double precision
        const double max_l = cur_p->data[0].logit;
        double cum_sum = 0.0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const double prob = exp(cur_p->data[i].logit - max_l);
            cur_p->data[i].p = prob;
            cum_sum += prob;
        }
        for (size_t i = 0; i < cur_p->size; ++i) {
            cur_p->data[i].p /= cum_sum;
        }
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        if (delta <= 0.0f || temp <= 0.0f) {
            llama_sampler_backend_temp_sampling(ctx, data, temp);
            return;
        }

        ggml_tensor * logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));

        const float min_temp    = std::max(0.0f, temp - delta);
        const float max_temp    = temp + delta;
        const float max_entropy = logf(logits->ne[0]);

        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ggml_set_name(probs, "temp_ext_softmax_probs");

        ggml_tensor * probs_clamped = ggml_clamp(ctx, probs, 1e-10f, 1.0f);
        ggml_set_name(probs_clamped, "temp_ext_probs_clamped");

        ggml_tensor * log_probs   = ggml_log(ctx, probs_clamped);
        ggml_tensor * p_log_p     = ggml_mul(ctx, probs_clamped, log_probs);
        ggml_tensor * sum_p_log_p = ggml_sum(ctx, p_log_p);
        ggml_tensor * entropy     = ggml_scale(ctx, sum_p_log_p, -1.0f);
        ggml_set_name(log_probs,   "temp_ext_log_probs");
        ggml_set_name(p_log_p,     "temp_ext_p_log_p");
        ggml_set_name(sum_p_log_p, "temp_ext_sum_p_log_p");
        ggml_set_name(entropy,     "temp_ext_entropy");

        ggml_tensor * norm_entropy = ggml_scale(ctx, entropy, 1.0f / max_entropy);
        ggml_set_name(norm_entropy, "temp_ext_norm_entropy");

        // dyn_temp = min_temp + (max_temp - min_temp) * norm_entropy^exponent, the power as exp(exponent * log)
        ggml_tensor * log_norm_entropy = ggml_log(ctx, norm_entropy);
        ggml_tensor * scaled_log       = ggml_scale(ctx, log_norm_entropy, exponent);
        ggml_tensor * pow_entropy      = ggml_exp(ctx, scaled_log);
        ggml_tensor * dyn_temp         = ggml_scale_bias(ctx, pow_entropy, max_temp - min_temp, min_temp);
        ggml_set_name(log_norm_entropy, "temp_ext_log_norm_entropy");
        ggml_set_name(scaled_log,       "temp_ext_scaled_log");
        ggml_set_name(pow_entropy,      "temp_ext_pow_entropy");
        ggml_set_name(dyn_temp,         "temp_ext_dyn_temp");

        ggml_tensor * scaled_logits = ggml_div(ctx, logits, dyn_temp);
        ggml_set_name(scaled_logits, "temp_ext_scaled_logits");

        data->logits = scaled_logits;
    }
};

static llama_sampler_i llama_sampler_temp_ext_i = sampler_iface<llama_sampler_temp_ext, RUNS_BACKEND>();

struct llama_sampler * llama_sampler_init_temp_ext(float temp, float delta, float exponent) {
    if (temp == 1.0f && delta <= 0.0f) {
        return llama_sampler_init_empty("?temp-ext");
    }
    return llama_sampler_init(&llama_sampler_temp_ext_i, new llama_sampler_temp_ext { "temp-ext", temp, delta, exponent });
}

// xtc

struct llama_sampler_xtc {
    const float    probability;
    const float    threshold;
    const size_t   min_keep;

    const uint32_t seed;
    uint32_t       seed_cur;

    std::mt19937   rng;

    const char * name() const {
        return "xtc";
    }

    void apply(llama_token_data_array * cur_p) {
        if (probability <= 0.0f || threshold > 0.5f || cur_p->size < 2) {
            return;
        }
        if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) > probability) {
            return;
        }

        softmax(cur_p, true);

        // of the candidates at the top that reach the threshold only the last one stays
        size_t pos_last = 0;
        for (size_t i = 0; i < cur_p->size && cur_p->data[i].p >= threshold; ++i) {
            pos_last = i;
        }

        if (cur_p->size - pos_last >= min_keep && pos_last > 0) {
            cur_p->data += pos_last;
            cur_p->size -= pos_last;
        }
    }

    void reset() {
        seed_cur = get_rng_seed(seed);
        rng.seed(seed_cur);
    }
};

static llama_sampler_i llama_sampler_xtc_i = sampler_iface<llama_sampler_xtc, HAS_RESET>();

struct llama_sampler * llama_sampler_init_xtc(float p, float t, size_t min_keep, uint32_t seed) {
    if (p <= 0.0f || t > 0.5f) {
        return llama_sampler_init_empty("?xtc");
    }
    const auto seed_cur = get_rng_seed(seed);
    return llama_sampler_init(&llama_sampler_xtc_i, new llama_sampler_xtc {
        p, t, min_keep, seed, seed_cur, std::mt19937(seed_cur),
    });
}

// mirostat, both versions

struct llama_sampler_mirostat {
    const bool v2;

    const int32_t n_vocab; // version 1 only

    const uint32_t seed;
          uint32_t seed_cur;

    const float tau;
    const float eta;

    const int32_t m; // version 1 only

    float mu;

    std::mt19937 rng;

    const char * name() const {
        return v2 ? "mirostat-v2" : "mirostat";
    }

    void apply(llama_token_data_array * cur_p) {
        softmax(cur_p, true);

        if (v2) {
            cur_p->size = std::find_if(cur_p->data, cur_p->data + cur_p->size, [&](const llama_token_data & candidate) {
                return -log2f(candidate.p) > mu;
            }) - cur_p->data;

            if (cur_p->size == 0) {
                cur_p->size = 1;
            }
        } else {
            // s_hat estimates the exponent of the Zipf distribution of the m most probable candidates
            float sum_ti_bi = 0.0;
            float sum_ti_sq = 0.0;
            for (size_t i = 0; i < size_t(m - 1) && i < cur_p->size - 1; ++i) {
                const float t_i = logf(float(i + 2) / float(i + 1));
                const float b_i = logf(cur_p->data[i].p / cur_p->data[i + 1].p);
                sum_ti_bi += t_i * b_i;
                sum_ti_sq += t_i * t_i;
            }
            const float s_hat = sum_ti_bi / sum_ti_sq;

            // and gives the number of candidates to keep for the target surprise
            const float epsilon_hat = s_hat - 1;
            const float k = powf((epsilon_hat * powf(2, mu)) / (1 - powf(n_vocab, -epsilon_hat)), 1 / s_hat);

            apply_top_k(cur_p, std::max(int(k), 1));
        }

        softmax(cur_p, true);

        const int idx = sample_by_prob(cur_p, rng);
        cur_p->selected = idx;

        const float observed_surprise = -log2f(cur_p->data[idx].p);
        const float e = observed_surprise - tau;
        mu = mu - eta * e;
    }

    void reset() {
        mu       = 2.0f*tau;
        seed_cur = get_rng_seed(seed);
        rng.seed(seed_cur);
    }
};

static llama_sampler_i llama_sampler_mirostat_i = sampler_iface<llama_sampler_mirostat, HAS_RESET>();

static llama_sampler * mirostat_init(bool v2, int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m) {
    const auto seed_cur = get_rng_seed(seed);
    return llama_sampler_init(&llama_sampler_mirostat_i, new llama_sampler_mirostat {
        v2, n_vocab, seed, seed_cur, tau, eta, m, 2.0f*tau, std::mt19937(seed_cur),
    });
}

struct llama_sampler * llama_sampler_init_mirostat(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m) {
    return mirostat_init(false, n_vocab, seed, tau, eta, m);
}

struct llama_sampler * llama_sampler_init_mirostat_v2(uint32_t seed, float tau, float eta) {
    return mirostat_init(true, 0, seed, tau, eta, 0);
}

// grammar

struct llama_sampler_grammar {
    const struct llama_vocab * vocab;

    std::string grammar_str;
    std::string grammar_root;

    struct llama_grammar * grammar = nullptr; // none for an empty grammar_str

    llama_sampler_grammar(const llama_vocab * vocab) : vocab(vocab) {}

    llama_sampler_grammar(const llama_sampler_grammar & other)
        : vocab(other.vocab), grammar_str(other.grammar_str), grammar_root(other.grammar_root),
          grammar(other.grammar ? llama_grammar_clone_impl(*other.grammar) : nullptr) {}

    ~llama_sampler_grammar() {
        llama_grammar_free_impl(grammar);
    }

    const char * name() const {
        return "grammar";
    }

    void accept(llama_token token) {
        if (grammar) {
            llama_grammar_accept_impl(*grammar, token);
        }
    }

    void apply(llama_token_data_array * cur_p) {
        if (grammar) {
            llama_grammar_apply_impl(*grammar, cur_p);
        }
    }

    void reset() {
        if (!grammar) {
            return;
        }

        std::vector<const char *> trigger_patterns_c;
        for (auto & trigger_pattern : grammar->trigger_patterns) {
            trigger_patterns_c.push_back(trigger_pattern.pattern.c_str());
        }

        auto * grammar_new = llama_grammar_init_impl(grammar->vocab, grammar_str.c_str(), grammar_root.c_str(),
                                                     grammar->lazy, trigger_patterns_c.data(), trigger_patterns_c.size(),
                                                     grammar->trigger_tokens.data(), grammar->trigger_tokens.size());

        llama_grammar_free_impl(grammar);
        grammar = grammar_new;
    }
};

static llama_sampler_i llama_sampler_grammar_i = sampler_iface<llama_sampler_grammar, HAS_ACCEPT | HAS_RESET>();

// null for a grammar that cannot be used
static struct llama_sampler * llama_sampler_init_grammar_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns) {
    auto ctx = std::make_unique<llama_sampler_grammar>(vocab);

    if (grammar_str != nullptr && grammar_str[0] != '\0') {
        ctx->grammar = llama_grammar_init_impl(vocab, grammar_str, grammar_root, lazy,
                trigger_patterns, num_trigger_patterns, trigger_tokens, num_trigger_tokens);
        if (!ctx->grammar) {
            return nullptr;
        }
        ctx->grammar_str  = grammar_str;
        ctx->grammar_root = grammar_root;
    }

    return llama_sampler_init(&llama_sampler_grammar_i, ctx.release());
}

struct llama_sampler * llama_sampler_init_grammar(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root) {
    return llama_sampler_init_grammar_impl(vocab, grammar_str, grammar_root, /* lazy= */ false, nullptr, 0, nullptr, 0);
}

struct llama_sampler * llama_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    return llama_sampler_init_grammar_impl(vocab, grammar_str, grammar_root, /* lazy= */ true, trigger_tokens, num_trigger_tokens, trigger_patterns, num_trigger_patterns);
}

// penalties: only made with penalty_last_n > 0 and a penalty that changes logits

struct llama_sampler_penalties : llama_sampler_backend {
    const int32_t n_vocab;
    const int32_t penalty_last_n;
    const float   penalty_repeat;
    const float   penalty_freq;
    const float   penalty_present;

    std::deque<llama_token> prev; // the last penalty_last_n tokens

    std::unordered_map<llama_token, int> token_count; // of the tokens in prev

    // inputs of the current sampling graph: the token ids of token_count in ascending order, and their counts
    ggml_tensor * inp_token_ids;
    ggml_tensor * inp_counts;

    int32_t n_max; // entries of the inputs
    bool    has_candidates;

    std::vector<int32_t> host_token_ids;
    std::vector<int32_t> host_counts;

    void copy_state(const llama_sampler_penalties & src) {
        prev        = src.prev;
        token_count = src.token_count;
    }

    void accept(llama_token token) {
        token_count[token]++;

        if (prev.size() >= (size_t) penalty_last_n) {
            const auto old = token_count.find(prev.front());
            if (--old->second == 0) {
                token_count.erase(old);
            }
            prev.pop_front();
        }
        prev.push_back(token);
    }

    void apply(llama_token_data_array * cur_p) {
        for (size_t i = 0; i < cur_p->size; ++i) {
            const auto found = token_count.find(cur_p->data[i].id);
            if (found == token_count.end()) {
                continue;
            }
            const int count = found->second;
            float & logit = cur_p->data[i].logit;

            // dividing a negative logit would make the token more likely
            if (logit <= 0) {
                logit *= penalty_repeat;
            } else {
                logit /= penalty_repeat;
            }
            logit -= float(count) * penalty_freq + float(count > 0) * penalty_present;
        }

        cur_p->sorted = false;
    }

    void reset() {
        prev.clear();
        token_count.clear();
    }

    bool backend_init(llama_sampler * smpl, ggml_backend_buffer_type_t buft, uint32_t n_outputs_max_per_seq) {
        if (n_outputs_max_per_seq > 1) {
            init(false);
            return false;
        }
        return llama_sampler_backend::backend_init(smpl, buft, n_outputs_max_per_seq);
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        GGML_ASSERT(n_vocab > 0);

        has_candidates = data->candidates != nullptr;
        n_max          = std::min(penalty_last_n, n_vocab);

        inp_token_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_max);
        ggml_set_name(inp_token_ids, "penalties_token_ids");
        ggml_set_input(inp_token_ids);

        inp_counts = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_max);
        ggml_set_name(inp_counts, "penalties_counts");
        ggml_set_input(inp_counts);

        if ((int32_t) host_token_ids.size() != n_max) {
            host_token_ids.assign(n_max, 0);
            host_counts.assign(n_max, 0);
        }

        ggml_tensor * logits     = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));
        ggml_tensor * gathered   = logits;
        ggml_tensor * counts_f32 = ggml_cast(ctx, inp_counts, GGML_TYPE_F32);

        if (has_candidates) {
            ggml_tensor * candidates = ggml_reshape_1d(
                    ctx, data->candidates, ggml_nelements(data->candidates));
            const int64_t n_candidates = candidates->ne[0];
            GGML_ASSERT(n_candidates == ggml_nelements(logits));

            ggml_tensor * counts_rows = ggml_fill(
                    ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_vocab), 0.0f);
            ggml_tensor * scatter_rows = ggml_reshape_2d(ctx, counts_f32, 1, n_max);
            counts_rows = ggml_set_rows(ctx, counts_rows, scatter_rows, inp_token_ids);
            counts_f32 = ggml_get_rows(ctx, counts_rows, candidates);
            counts_f32 = ggml_reshape_1d(ctx, counts_f32, n_candidates);
        } else {
            ggml_tensor * logits_rows = ggml_reshape_2d(ctx, logits, 1, ggml_nelements(logits));
            gathered = ggml_get_rows(ctx, logits_rows, inp_token_ids);
            gathered = ggml_reshape_1d(ctx, gathered, n_max);
        }

        ggml_tensor * active_mask   = ggml_step(ctx, counts_f32);
        ggml_tensor * inactive_mask = ggml_sub(ctx, ggml_fill(ctx, active_mask, 1.0f), active_mask);

        ggml_tensor * penalized = gathered;

        if (penalty_repeat != 1.0f) {
            ggml_tensor * pos_mask = ggml_step(ctx, penalized);
            ggml_tensor * neg_mask = ggml_sub(ctx, ggml_fill(ctx, pos_mask, 1.0f), pos_mask);

            ggml_tensor * pos_scale    = ggml_scale(ctx, pos_mask, 1.0f/penalty_repeat);
            ggml_tensor * neg_scale    = ggml_scale(ctx, neg_mask, penalty_repeat);
            ggml_tensor * repeat_scale = ggml_add(ctx, pos_scale, neg_scale);

            // a scale of 1 for the entries without a count: -inf * 0 would be NaN for logits masked by top-p
            repeat_scale = ggml_mul(ctx, repeat_scale, active_mask);
            repeat_scale = ggml_add(ctx, repeat_scale, inactive_mask);
            penalized = ggml_mul(ctx, gathered, repeat_scale);
        }

        if (penalty_freq != 0.0f) {
            ggml_tensor * freq = ggml_scale(ctx, counts_f32, penalty_freq);
            penalized = ggml_sub(ctx, penalized, freq);
        }

        if (penalty_present != 0.0f) {
            ggml_tensor * present = ggml_scale(ctx, active_mask, penalty_present);
            penalized = ggml_sub(ctx, penalized, present);
        }

        if (has_candidates) {
            data->logits = penalized;
        } else {
            ggml_tensor * logits_rows  = ggml_reshape_2d(ctx, logits, 1, ggml_nelements(logits));
            ggml_tensor * scatter_rows = ggml_reshape_2d(ctx, penalized, 1, n_max);
            logits_rows = ggml_set_rows(ctx, logits_rows, scatter_rows, inp_token_ids);
            data->logits = ggml_reshape_1d(ctx, logits_rows, ggml_nelements(logits));
        }
    }

    void backend_set_input() {
        if (!inp_token_ids || !inp_counts || n_max <= 0 || n_vocab <= 0) {
            return;
        }

        // ggml_set_rows scatters, so the ids are sorted
        std::vector<std::pair<int32_t, int32_t>> entries(token_count.begin(), token_count.end());
        GGML_ASSERT((int32_t) entries.size() <= n_max);
        std::sort(entries.begin(), entries.end(), [](const auto & a, const auto & b) {
            return a.first < b.first;
        });

        // The inputs have a fixed size. The entries after the counted tokens all get one token id that is
        // not counted, with a count of 0, which the mask of the graph leaves out: an id of a counted token
        // there would be scattered twice.
        int32_t filler = 0;
        if ((int32_t) entries.size() < n_max) {
            while (token_count.count(filler)) {
                ++filler;
            }
            GGML_ASSERT(filler < n_vocab);
        }
        entries.resize(n_max, { filler, 0 });

        for (int32_t i = 0; i < n_max; ++i) {
            host_token_ids[i] = entries[i].first;
            host_counts   [i] = entries[i].second;
        }

        ggml_backend_tensor_set(inp_token_ids, host_token_ids.data(), 0, n_max * sizeof(int32_t));
        ggml_backend_tensor_set(inp_counts,    host_counts.data(),    0, n_max * sizeof(int32_t));
    }

    void backend_reset() {
        inp_token_ids = nullptr;
        inp_counts    = nullptr;
    }
};

static llama_sampler_i llama_sampler_penalties_i =
    sampler_iface<llama_sampler_penalties, HAS_ACCEPT | HAS_RESET | RUNS_BACKEND | HAS_INPUTS>();

struct llama_sampler * llama_sampler_init_penalties(
        int32_t n_vocab,
        int32_t penalty_last_n,
        float penalty_repeat,
        float penalty_freq,
        float penalty_present) {
    if (penalty_last_n <= 0 || (penalty_repeat == 1.0f && penalty_freq == 0.0f && penalty_present == 0.0f)) {
        return llama_sampler_init_empty("?penalties");
    }
    return llama_sampler_init(&llama_sampler_penalties_i, new llama_sampler_penalties {
        "penalties", n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
        {}, {}, nullptr, nullptr, 0, false, {}, {},
    });
}

// top-n-sigma

struct llama_sampler_top_n_sigma {
    const float n;

    const char * name() const {
        return "top-n-sigma";
    }

    void apply(llama_token_data_array * cur_p) {
        if (n <= 0.0f || cur_p->size <= 1) {
            return;
        }

        float max = cur_p->data[0].logit;
        float logits_sum = 0;
        size_t valid_count = 0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit != -INFINITY) {
                max = std::max(max, cur_p->data[i].logit);
                logits_sum += cur_p->data[i].logit;
                valid_count++;
            }
        }
        float mean = valid_count > 0 ? logits_sum/valid_count : 0;

        float acc = 0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit != -INFINITY) {
                acc += pow(cur_p->data[i].logit - mean, 2);
            }
        }
        float sigma = valid_count > 0 ? sqrt(acc/valid_count) : 0;

        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit < max - (n * sigma)) {
                cur_p->data[i].logit = -INFINITY;
            }
        }
    }
};

static llama_sampler_i llama_sampler_top_n_sigma_i = sampler_iface<llama_sampler_top_n_sigma>();

struct llama_sampler * llama_sampler_init_top_n_sigma(float n) {
    if (n <= 0.0f) {
        return llama_sampler_init_empty("?top-n-sigma");
    }
    return llama_sampler_init(&llama_sampler_top_n_sigma_i, new llama_sampler_top_n_sigma { n });
}

// DRY: penalizes the tokens that would continue a repetition of the end of the context.
// Only made with a multiplier, a base of 1 or more and dry_penalty_last_n > 0.

using dry_breakers = std::unordered_multimap<llama_token, std::vector<llama_token>>;

struct llama_sampler_dry {
    const float   dry_multiplier;
    const float   dry_base;
    const int32_t dry_allowed_length;
    const int32_t dry_penalty_last_n;

    // Sequences of tokens a repetition does not go across, by their first token; the value is the rest
    // of the sequence, empty for a breaker of one token.
    dry_breakers dry_processed_breakers;

    std::vector<int> dry_repeat_count; // scratch of apply
    std::unordered_map<llama_token, int> dry_max_token_repeat; // scratch of apply

    std::deque<llama_token> last_tokens; // the last dry_penalty_last_n tokens

    const char * name() const {
        return "dry";
    }

    void accept(llama_token token) {
        if (last_tokens.size() >= (size_t) dry_penalty_last_n) {
            last_tokens.pop_front();
        }
        last_tokens.push_back(token);
    }

    void apply(llama_token_data_array * cur_p) {
        const int n = last_tokens.size();
        if (n <= dry_allowed_length) {
            return;
        }

        // the token i places before the last one
        auto back = [&](int i) {
            return last_tokens[n - 1 - i];
        };

        // A repetition does not go further back than the last breaker: rep_limit is the number of tokens
        // after it. Of the breakers that start with the same token, the longest one that is there counts.
        int rep_limit = n;
        for (int i = 0; i < n; ++i) {
            const auto range = dry_processed_breakers.equal_range(back(i));
            int longest_match = -1;
            for (auto it = range.first; it != range.second; ++it) {
                const auto & tail = it->second;
                const int seq_len = tail.size();
                if (seq_len <= longest_match || seq_len > i) {
                    continue;
                }
                bool match = true;
                for (int offset = 0; match && offset < seq_len; ++offset) {
                    match = tail[offset] == back(i - offset - 1);
                }
                if (match) {
                    longest_match = seq_len;
                }
            }
            if (longest_match >= 0) {
                rep_limit = i - longest_match;
                break;
            }
        }
        if (rep_limit < dry_allowed_length) {
            return;
        }

        // Z algorithm on the tokens read backwards: z[k] is the number of tokens for which the end of the
        // context repeats k tokens earlier. The token after such a repetition would continue it, and
        // dry_max_token_repeat gets the longest repetition each token would continue.
        auto & z = dry_repeat_count;
        z.assign(n, 0);
        dry_max_token_repeat.clear();

        for (int k = 1, box_start = 0, box_end = 0; k < n; ++k) {
            int len = k < box_end ? std::min(box_end - k, z[k - box_start]) : 0;
            while (k + len < n && back(len) == back(k + len)) {
                ++len;
            }
            z[k] = len;
            if (k + len > box_end) {
                box_start = k;
                box_end   = k + len;
            }

            const int repeat_len = std::min(len, rep_limit);
            if (repeat_len >= dry_allowed_length) {
                int & longest = dry_max_token_repeat.emplace(back(k - 1), repeat_len).first->second;
                longest = std::max(longest, repeat_len);
            }
        }

        // the exponent is limited so that the power stays a float
        const float FLOAT_MAX_LOG = 88.7228391f;
        int max_exponent = 0;
        if (dry_base > 1.000001f) {
            max_exponent = FLOAT_MAX_LOG / std::log(dry_base);
        }

        for (size_t i = 0; i < cur_p->size; ++i) {
            const auto found = dry_max_token_repeat.find(cur_p->data[i].id);
            if (found == dry_max_token_repeat.end()) {
                continue;
            }

            // a token that is a breaker on its own is not penalized
            const auto range = dry_processed_breakers.equal_range(cur_p->data[i].id);
            const bool is_single_token_breaker = std::any_of(range.first, range.second, [](const auto & breaker) {
                return breaker.second.empty();
            });
            if (is_single_token_breaker) {
                continue;
            }

            int repeat_exp = found->second - dry_allowed_length;
            if (max_exponent > 0 && repeat_exp > max_exponent) {
                repeat_exp = max_exponent;
            }
            const float penalty = dry_multiplier * std::pow(dry_base, repeat_exp);
            cur_p->data[i].logit -= penalty;
        }

        cur_p->sorted = false;
    }

    void reset() {
        last_tokens.clear();
        dry_repeat_count.clear();
        dry_max_token_repeat.clear();
    }
};

static llama_sampler_i llama_sampler_dry_i = sampler_iface<llama_sampler_dry, HAS_ACCEPT | HAS_RESET>();

// Adds to breakers what makes a token the start of the breaker str: nothing more for a token that contains
// str, and for a token that ends with a start of str the tokens of the rest of str, max_tail_len of them at most.
static void get_overlapping_token_sequences(
        const llama_vocab              * vocab,
        const std::vector<std::string> & vocab_words,
        const std::string              & str,
        dry_breakers                   & breakers,
        size_t                           max_tail_len) {
    // the tokens of str.substr(i), tokenized when first needed
    std::vector<std::vector<llama_token>> tails(str.size());
    std::vector<bool> tail_known(str.size(), false);

    for (llama_token token_id = 0; token_id < (llama_token) vocab_words.size(); token_id++) {
        const std::string & word = vocab_words[token_id];
        if (word.find(str) != std::string::npos) {
            breakers.emplace(token_id, std::vector<llama_token>());
            continue;
        }
        for (size_t pos = word.find(str[0]); pos != std::string::npos; pos = word.find(str[0], pos + 1)) {
            const size_t n_matched = word.size() - pos;
            if (n_matched >= str.size() || str.compare(0, n_matched, word, pos, n_matched) != 0) {
                continue;
            }
            if (!tail_known[n_matched]) {
                // more tokens than the tail can hold are not needed: a negative result is their number
                tails[n_matched].resize(max_tail_len);
                const int32_t n_tokens = llama_tokenize(vocab, str.data() + n_matched, str.size() - n_matched,
                        tails[n_matched].data(), max_tail_len, false, false);
                if (n_tokens < 0) {
                    std::vector<llama_token> all(-n_tokens);
                    llama_tokenize(vocab, str.data() + n_matched, str.size() - n_matched, all.data(), all.size(), false, false);
                    std::copy_n(all.begin(), max_tail_len, tails[n_matched].begin());
                } else {
                    tails[n_matched].resize(n_tokens);
                }
                tail_known[n_matched] = true;
            }
            const auto & tail = tails[n_matched];

            const auto range = breakers.equal_range(token_id);
            if (std::none_of(range.first, range.second, [&](const auto & breaker) { return breaker.second == tail; })) {
                breakers.emplace(token_id, tail);
            }
        }
    }
}

// the sampler without breakers, or the empty sampler for parameters that disable it
static llama_sampler * dry_init(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n) {
    if (dry_multiplier == 0.0f || !(dry_base >= 1.0f) || dry_penalty_last_n <= 0) {
        return llama_sampler_init_empty("?dry");
    }
    return llama_sampler_init(&llama_sampler_dry_i, new llama_sampler_dry {
        dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, {}, std::vector<int>(dry_penalty_last_n, 0), {}, {},
    });
}

struct llama_sampler * llama_sampler_init_dry(const struct llama_vocab * vocab, float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const char** seq_breakers, size_t num_breakers) {
    const int MAX_CHAR_LEN = 40;
    const int MAX_SEQ_LEN = 20;

    auto * result = dry_init(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n);

    if (result->iface != &llama_sampler_dry_i || seq_breakers == nullptr || num_breakers == 0) {
        return result;
    }
    auto & breakers = ((llama_sampler_dry *) result->ctx)->dry_processed_breakers;

    std::vector<std::string> vocab_words(llama_vocab_n_tokens(vocab));
    for (llama_token token_id = 0; token_id < (llama_token) vocab_words.size(); ++token_id) {
        std::string & word = vocab_words[token_id];
        word.resize(word.capacity());
        int32_t n_chars = llama_detokenize(vocab, &token_id, 1, &word[0], word.size(), false, true);
        if (n_chars < 0) {
            word.resize(-n_chars);
            n_chars = llama_detokenize(vocab, &token_id, 1, &word[0], word.size(), false, true);
        }
        word.resize(n_chars);
    }

    std::unordered_set<std::string> seen_breakers;

    for (size_t i = 0; i < num_breakers; ++i) {
        if (seq_breakers[i] == nullptr || std::strlen(seq_breakers[i]) == 0) {
            LLAMA_LOG_WARN("skipping null or empty DRY sequence breaker at index %zu\n", i);
            continue;
        }

        std::string sequence_break(seq_breakers[i]);
        if ((int) sequence_break.size() > MAX_CHAR_LEN) {
            LLAMA_LOG_WARN("truncating DRY sequence breaker to %d characters\n", MAX_CHAR_LEN);
            sequence_break.resize(MAX_CHAR_LEN);
        }

        if (!seen_breakers.insert(sequence_break).second) {
            continue;
        }

        if (seen_breakers.size() > LLAMA_DRY_MAX_SEQ_BREAKERS) {
            LLAMA_LOG_WARN("ignoring DRY sequence breaker at index %zu: more than %d distinct breakers\n",
                    i, LLAMA_DRY_MAX_SEQ_BREAKERS);
            break;
        }

        get_overlapping_token_sequences(vocab, vocab_words, sequence_break, breakers, MAX_SEQ_LEN);
    }

    return result;
}

struct llama_sampler * llama_sampler_init_dry_testing(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers) {
    auto * result = dry_init(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n);
    if (result->iface != &llama_sampler_dry_i) {
        return result;
    }
    auto & breakers = ((llama_sampler_dry *) result->ctx)->dry_processed_breakers;

    if (seq_breakers.empty()) {
        LLAMA_LOG_WARN("empty DRY sequence breakers list in llama_sampler_init_dry_testing\n");
        return result;
    }

    for (const auto & breaker : seq_breakers) {
        if (breaker.empty()) {
            LLAMA_LOG_WARN("skipping DRY empty sequence breaker\n");
            continue;
        }
        breakers.emplace(breaker[0], std::vector<llama_token>(breaker.begin() + 1, breaker.end()));
    }

    if (breakers.empty()) {
        LLAMA_LOG_WARN("no valid DRY sequence breakers processed in llama_sampler_init_dry_testing\n");
    }

    return result;
}

// adaptive-p: llama.h describes it

struct llama_sampler_adaptive_p {
    const float        target;       // negative: the sampler only selects, with the probabilities as they are
    const float        decay;        // of the moving average, 0.0 - 0.99
    const uint32_t     seed;
    uint32_t           seed_cur;
    std::mt19937       rng;
    float              weighted_sum; // sum(p_i * decay^i)
    float              total_weight; // sum(decay^i)
    std::vector<float> original_probs;              // of the last apply, before the transformation
    llama_token        pending_token_id  = LLAMA_TOKEN_NULL; // selected by the last apply
    int32_t            pending_token_idx = -1;               // its index in original_probs

    llama_sampler_adaptive_p(float target, float decay, uint32_t seed) : target(target), decay(decay), seed(seed) {
        reset();
    }

    // a copy starts its random numbers again from the seed
    llama_sampler_adaptive_p(const llama_sampler_adaptive_p & other)
        : llama_sampler_adaptive_p(other.target, other.decay, other.seed) {
        weighted_sum      = other.weighted_sum;
        total_weight      = other.total_weight;
        original_probs    = other.original_probs;
        pending_token_id  = other.pending_token_id;
        pending_token_idx = other.pending_token_idx;
    }

    const char * name() const {
        return "adaptive-p";
    }

    void apply(llama_token_data_array * cur_p) {
        softmax(cur_p, false);

        if (target < 0.0f) {
            cur_p->selected = sample_by_prob(cur_p, rng);
            return;
        }

        original_probs.resize(cur_p->size);
        for (size_t i = 0; i < cur_p->size; ++i) {
            original_probs[i] = cur_p->data[i].p;
        }

        const float clamped_target = std::clamp(target, 0.0f, 1.0f);
        const float adapted_target = std::clamp(
            total_weight == 0.0f ? clamped_target : 2.0f * clamped_target - (weighted_sum / total_weight),
            0.0f, 1.0f
        );

        // The new logit of a candidate falls with the distance of its probability from the target, in units
        // of WIDTH: with the square of the distance near the target, linearly far from it.
        constexpr float WIDTH      =  0.3f;
        constexpr float PEAK_LOGIT =  5.0f;
        constexpr float SHARPNESS  = 10.0f;
        constexpr float INV_WIDTH  =  1.0f / WIDTH;

        for (size_t i = 0; i < cur_p->size; ++i) {
            // candidates that were masked out stay masked out
            if (cur_p->data[i].logit != -INFINITY) {
                const float dist = std::abs((cur_p->data[i].p - adapted_target) * INV_WIDTH);
                cur_p->data[i].logit = PEAK_LOGIT - SHARPNESS * dist * dist / (1.0f + dist);
            }
        }

        softmax(cur_p, false);
        const int idx   = sample_by_prob(cur_p, rng);
        cur_p->selected = idx;

        pending_token_id  = cur_p->data[idx].id;
        pending_token_idx = idx;
    }

    void accept(llama_token token) {
        if (pending_token_id == token) {
            GGML_ASSERT(pending_token_id != LLAMA_TOKEN_NULL);
            GGML_ASSERT(pending_token_idx != -1);
            weighted_sum = original_probs[pending_token_idx] + decay * weighted_sum;
            total_weight = 1.0f + decay * total_weight;
        }
        pending_token_id  = LLAMA_TOKEN_NULL;
        pending_token_idx = -1;
    }

    // the average starts as if the target had been met all along
    void reset() {
        weighted_sum      = target / (1.0f - decay);
        total_weight      = 1.0f / (1.0f - decay);
        pending_token_id  = LLAMA_TOKEN_NULL;
        pending_token_idx = -1;
        seed_cur          = get_rng_seed(seed);
        rng.seed(seed_cur);
    }
};

static llama_sampler_i llama_sampler_adaptive_p_i = sampler_iface<llama_sampler_adaptive_p, HAS_ACCEPT | HAS_RESET>();

struct llama_sampler * llama_sampler_init_adaptive_p(
    float    target,
    float    decay,
    uint32_t seed
) {
    return llama_sampler_init(&llama_sampler_adaptive_p_i,
            new llama_sampler_adaptive_p(target, std::clamp(decay, 0.0f, 0.99f), seed));
}

// logit-bias: only made with biases

struct llama_sampler_logit_bias : llama_sampler_backend {
    const int32_t n_vocab;

    const std::vector<llama_logit_bias> logit_bias;

    std::vector<llama_logit_bias> to_search; // scratch of apply

    // inputs of the current sampling graph
    struct ggml_tensor * inp_logit_bias;
    struct ggml_tensor * inp_logit_idxs;

    void apply(llama_token_data_array * cur_p) {
        to_search.clear();

        // most of the time the candidates are all the tokens in order, and the token is its index
        for (const auto & lb : logit_bias) {
            if (lb.token >= 0 && cur_p->size > (size_t) lb.token && cur_p->data[lb.token].id == lb.token) {
                cur_p->data[lb.token].logit += lb.bias;
            } else {
                to_search.push_back(lb);
            }
        }

        if (to_search.empty()) {
            return;
        }

        for (size_t i = 0; i < cur_p->size; ++i) {
            for (const auto & lb : to_search) {
                if (cur_p->data[i].id == lb.token) {
                    cur_p->data[i].logit += lb.bias;
                    break;
                }
            }
        }
    }

    bool backend_init(llama_sampler *, ggml_backend_buffer_type_t, uint32_t) {
        init(true);
        return true;
    }

    void backend_apply(ggml_context * ctx, llama_sampler_data * data) {
        const size_t n = logit_bias.size();

        if (inp_logit_bias == nullptr) {
            GGML_ASSERT(inp_logit_idxs == nullptr);

            inp_logit_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n);
            ggml_set_name(inp_logit_bias, "logit_bias");
            ggml_set_input(inp_logit_bias);

            inp_logit_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
            ggml_set_name(inp_logit_idxs, "logit_idxs");
            ggml_set_input(inp_logit_idxs);
        }

        ggml_tensor * cur = ggml_fill(ctx, data->logits, 0.0f);

        cur = ggml_reshape_2d(ctx, cur, 1, ggml_nelements(cur));
        cur = ggml_set_rows(ctx, cur, inp_logit_bias, inp_logit_idxs);
        cur = ggml_reshape_1d(ctx, cur, ggml_nelements(cur));

        data->logits = ggml_add(ctx, data->logits, cur);
    }

    void backend_set_input() {
        GGML_ASSERT(inp_logit_bias != nullptr);
        GGML_ASSERT(inp_logit_idxs != nullptr);

        const size_t n = logit_bias.size();

        std::vector<float>   data_logit_bias(n, 0.0f);
        std::vector<int32_t> data_logit_idxs(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const auto & lb = logit_bias[i];
            GGML_ASSERT(lb.token >= 0 && lb.token < (int32_t) n_vocab);
            data_logit_bias[i] = lb.bias;
            data_logit_idxs[i] = lb.token;
        }

        ggml_backend_tensor_set(inp_logit_bias, data_logit_bias.data(), 0, ggml_nbytes(inp_logit_bias));
        ggml_backend_tensor_set(inp_logit_idxs, data_logit_idxs.data(), 0, ggml_nbytes(inp_logit_idxs));
    }

    void backend_reset() {
        inp_logit_bias = nullptr;
        inp_logit_idxs = nullptr;
    }
};

static llama_sampler_i llama_sampler_logit_bias_i = sampler_iface<llama_sampler_logit_bias, RUNS_BACKEND | HAS_INPUTS>();

struct llama_sampler * llama_sampler_init_logit_bias(
                         int32_t   n_vocab,
                         int32_t   n_logit_bias,
          const llama_logit_bias * logit_bias) {
    if (n_logit_bias <= 0) {
        return llama_sampler_init_empty("?logit-bias");
    }
    return llama_sampler_init(&llama_sampler_logit_bias_i, new llama_sampler_logit_bias {
        "logit-bias", n_vocab, std::vector<llama_logit_bias>(logit_bias, logit_bias + n_logit_bias), {}, nullptr, nullptr,
    });
}

// infill: for fill-in-the-middle, see llama.h

struct llama_sampler_infill {
    const struct llama_vocab * vocab;

    std::vector<char> buf0;
    std::vector<char> buf1;

    const char * name() const {
        return "infill";
    }

    int piece(llama_token token, std::vector<char> & buf) const {
        int len = llama_token_to_piece(vocab, token, buf.data(), buf.size(), 0, false);
        if (len < 0) {
            buf.resize(-len);
            len = llama_token_to_piece(vocab, token, buf.data(), buf.size(), 0, false);
        }
        return len;
    }

    // keeps the candidates that keep accepts, in their order, and returns the sum of their probabilities
    template <typename F>
    static float keep_if(llama_token_data_array * cur_p, F && keep) {
        const size_t size_org = cur_p->size;
        float p_sum = 0.0f;

        cur_p->size = 0;
        for (size_t i = 0; i < size_org; ++i) {
            if (keep(cur_p->data[i])) {
                p_sum += cur_p->data[i].p;
                cur_p->data[cur_p->size++] = cur_p->data[i];
            }
        }
        return p_sum;
    }

    void apply(llama_token_data_array * cur_p) {
        softmax(cur_p, true);

        auto is_eog = [&](const llama_token_data & td) {
            return llama_vocab_is_eog(vocab, td.id);
        };

        float p_txt_sum = 0.0f;
        float p_eog_sum = 0.0f;
        for (size_t i = 0; i < cur_p->size; ++i) {
            (is_eog(cur_p->data[i]) ? p_eog_sum : p_txt_sum) += cur_p->data[i].p;
        }

        if (3*p_eog_sum*cur_p->size > p_txt_sum) {
            // the end of generation is likely enough: only its tokens stay
            divide_probs(cur_p, keep_if(cur_p, is_eog));
            return;
        }

        // of two tokens of which one starts with the text of the other, the more probable one stays, with
        // the probability of both
        for (size_t i0 = 0; i0 < cur_p->size; ++i0) {
            if (cur_p->data[i0].logit == -INFINITY) {
                continue;
            }
            const int len0 = piece(cur_p->data[i0].id, buf0);

            for (size_t i1 = 0; i1 < cur_p->size && cur_p->data[i0].logit != -INFINITY; ++i1) {
                if (i0 == i1 || cur_p->data[i1].logit == -INFINITY) {
                    continue;
                }
                const int len1 = piece(cur_p->data[i1].id, buf1);

                if (len0 > 0 && len0 <= len1 && memcmp(buf0.data(), buf1.data(), len0) == 0) {
                    const bool i1_wins = cur_p->data[i1].p > cur_p->data[i0].p;
                    auto & dst = cur_p->data[i1_wins ? i1 : i0];
                    auto & src = cur_p->data[i1_wins ? i0 : i1];

                    dst.p    += src.p;
                    src.logit = -INFINITY;
                    src.p     = 0.0f;
                }
            }
        }

        // the text tokens with a probability below the threshold go, in two rounds
        size_t n_non_eog = 0;
        float  thold     = 0.2f;
        auto likely = [&](const llama_token_data & td) {
            const bool eog = is_eog(td);
            if (td.p < thold && !eog) {
                return false;
            }
            n_non_eog += !eog;
            return true;
        };

        float p_sum = keep_if(cur_p, likely);

        if (n_non_eog == 0) {
            // no text token is left: the end of the turn is the one candidate
            cur_p->size = 1;
            cur_p->data[0].id = llama_vocab_eot(vocab);
            if (cur_p->data[0].id == LLAMA_TOKEN_NULL) {
                cur_p->data[0].id = llama_vocab_eos(vocab);
            }
            cur_p->data[0].logit = 1.0f;

            GGML_ASSERT(cur_p->data[0].id != LLAMA_TOKEN_NULL);

            return;
        }
        divide_probs(cur_p, p_sum);

        thold = 1.0/(n_non_eog + 1);
        p_sum = keep_if(cur_p, likely);
        divide_probs(cur_p, p_sum);
    }
};

static llama_sampler_i llama_sampler_infill_i = sampler_iface<llama_sampler_infill>();

struct llama_sampler * llama_sampler_init_infill(const struct llama_vocab * vocab) {
    return llama_sampler_init(&llama_sampler_infill_i, new llama_sampler_infill {
        vocab, std::vector<char>(512), std::vector<char>(512),
    });
}

//
// utils
//

uint32_t llama_sampler_get_seed(const struct llama_sampler * smpl) {
    if (smpl->iface == &llama_sampler_dist_i) {
        return ((const llama_sampler_dist *) smpl->ctx)->seed_cur;
    }

    if (smpl->iface == &llama_sampler_mirostat_i) {
        return ((const llama_sampler_mirostat *) smpl->ctx)->seed_cur;
    }

    if (smpl->iface == &llama_sampler_chain_i) {
        // the seed of the last sampler of the chain that has one
        const auto & samplers = chain_of(smpl).samplers;
        for (auto it = samplers.rbegin(); it != samplers.rend(); ++it) {
            const uint32_t seed = llama_sampler_get_seed(it->ptr);
            if (seed != LLAMA_DEFAULT_SEED) {
                return seed;
            }
        }
    }

    return LLAMA_DEFAULT_SEED;
}

//
// perf
//

static llama_sampler_chain & perf_chain(const llama_sampler * chain, const char * func) {
    if (!is_chain(chain)) {
        GGML_ABORT("%s: invalid sampler passed - requires a sampler created with llama_sampler_chain_init()\n", func);
    }
    return chain_of(chain);
}

struct llama_perf_sampler_data llama_perf_sampler(const struct llama_sampler * chain) {
    const auto & ctx = perf_chain(chain, __func__);

    struct llama_perf_sampler_data data = {};

    data.t_sample_ms = 1e-3 * ctx.t_sample_us;
    data.n_sample    = std::max(0, ctx.n_sample);

    return data;
}

void llama_perf_sampler_print(const struct llama_sampler * chain) {
    const auto data = llama_perf_sampler(chain);

    LLAMA_LOG_INFO("%s:    samplers time = %10.2f ms / %5d runs\n", __func__, data.t_sample_ms, data.n_sample);
}

void llama_perf_sampler_reset(struct llama_sampler * chain) {
    auto & ctx = perf_chain(chain, __func__);

    ctx.t_sample_us = 0;
    ctx.n_sample    = 0;
}
