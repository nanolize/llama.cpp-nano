#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory-recurrent.h" // llama_memory_alloc_ctx
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using scale_tensors = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;
using scale_rows    = std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>;

// The slots of a group of layers, in one LRU list per frequency class.
// The CRF (combined recency and frequency) of an expert is the count of its uses, decayed with a half-life of
// crf_half_life tokens of its layer; it outlives evictions. A slot is in the list of class floor(log2(CRF)),
// as of the last use of its expert. A key is the index of an expert of a layer: layer*n_expert + expert.
struct expert_lru {
    static constexpr int   n_class       = 8; // one more than the class of the largest CRF, 1/(1 - 2^(-1/crf_half_life))
    static constexpr float crf_half_life = 128.0f;

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t n_filled = 0; // slots with an expert

    // [n_layer] data of the host slot maps: the slot of each expert, n_slots or more if it is not cached.
    // An expert that the CPU computes has a zero slot, one of those after the cached ones.
    std::vector<int32_t *> slot_map;

    std::vector<int32_t> key_of;  // [n_slots] -1 for a slot without expert
    std::vector<int32_t> prev;    // [n_slots] neighbours in the list, -1 at its ends
    std::vector<int32_t> next;
    std::vector<int8_t>  list_of; // [n_slots]
    int32_t head[n_class];        // the least recently used slot of each list
    int32_t tail[n_class];

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] clock of the layer at the last use, -1 before the first
    std::vector<int64_t> clock;    // [n_layer] tokens that plan() has seen for the layer

    // scratch of plan()
    std::vector<uint32_t> seen; // [n_expert] equal to seen_gen for the experts that the plan selects
    uint32_t seen_gen = 0;
    std::vector<int32_t>  uniq;
    std::vector<int32_t>  misses;
    std::vector<uint64_t> token_zero; // [n_tokens] bit z: the token reads zero slot z

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);

        this->n_expert = n_expert;
        this->n_slots  = n_slots;

        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        list_of.assign(n_slots, 0);

        // all slots start in list 0, in slot order
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        std::fill_n(head, n_class, -1);
        std::fill_n(tail, n_class, -1);
        head[0] = 0;
        tail[0] = n_slots - 1;

        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // makes slot s the most recently used one of list c
    void touch(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[c]) {
            return;
        }

        (prev[s] >= 0 ? next[prev[s]] : head[from]) = next[s];
        (next[s] >= 0 ? prev[next[s]] : tail[from]) = prev[s];

        prev[s] = tail[c];
        next[s] = -1;
        (tail[c] >= 0 ? next[tail[c]] : head[c]) = s;
        tail[c] = s;

        list_of[s] = c;
    }

    // the class of a key that has been used: its CRF is at least 1
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    void use(int32_t il, int32_t key) {
        crf[key]      = crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life) + 1.0f;
        last_use[key] = clock[il];
    }

    // The slot to give away: an unused one, or among the least recently used slot of each list that the
    // current plan of layer il does not select, the one with the largest age/2^class.
    int32_t victim(int32_t il) const {
        int32_t res   = -1;
        double  score = -1.0;

        for (int c = 0; c < n_class; ++c) {
            int32_t s   = head[c];
            int32_t key = -1;
            for (; s >= 0; s = next[s]) {
                key = key_of[s];
                // seen is per expert, so the key has to be one of the layer
                if (key < 0 || key / n_expert != il || seen[key % n_expert] != seen_gen) {
                    break;
                }
            }
            if (s < 0) {
                continue;
            }
            if (key < 0) {
                return s;
            }

            const int64_t age     = clock[key / n_expert] - last_use[key];
            const double  score_c = std::ldexp((double) age, -c);
            if (score_c > score) {
                res   = s;
                score = score_c;
            }
        }

        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // Gives a slot to every expert that ids (n_used per token) selects in layer il: fills are to be uploaded.
    // n_cpu(n) of the n misses, those with the lowest CRF, go to cpu instead: they are not cached and read one
    // of the n_zero zero slots on the device. A token reads a zero slot for one expert at most, so a miss that
    // finds none free is cached after all. False if more distinct experts are selected than there are slots.
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }

        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // all uses are counted and the hits moved up before a victim is chosen
        misses.clear();
        for (const int32_t e : uniq) {
            const int32_t key = il*n_expert + e;
            use(il, key);
            if (slots[e] < n_slots) {
                touch(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // calls fn with the zero slot bits of every token that selects e
        const auto for_tokens_of = [&](int32_t e, auto && fn) {
            for (int64_t it = 0; it < n_tokens; ++it) {
                if (std::find(ids + it*n_used, ids + (it + 1)*n_used, e) != ids + (it + 1)*n_used) {
                    fn(token_zero[it]);
                }
            }
        };

        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            // the misses were all used at the same clock, so their CRF compare as they are
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[il*n_expert + a];
                const float crf_b = crf[il*n_expert + b];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });

            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);

            // misses[0, n_keep) go to the CPU; one without a free zero slot swaps places with the last of them
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];

                uint64_t taken = 0;
                for_tokens_of(e, [&](uint64_t zero) { taken |= zero; });

                int32_t z = 0;
                while (z < 64 && (taken >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }

                for_tokens_of(e, [&](uint64_t & zero) { zero |= 1ull << z; });

                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // In expert order: victim() goes through unused slots, and through the slots that one plan filled, in
        // list order, so experts in a row often get slots in a row, which are uploaded at once.
        std::sort(misses.begin(), misses.end());
        for (const int32_t e : misses) {
            const int32_t s   = victim(il);
            const int32_t old = key_of[s];
            if (old >= 0) {
                slot_map[old / n_expert][old % n_expert] = n_slots;
            } else {
                n_filled++;
            }

            const int32_t key = il*n_expert + e;
            key_of[s] = key;
            slots[e]  = s;
            touch(s, class_of(key));
            fills.push_back({ e, s });
        }

        clock[il] += n_tokens;
        return true;
    }
};

// gate_up, gate, up, down: the order of the banks
std::vector<ggml_tensor *> layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

std::vector<scale_tensors> expert_scales(const llama_weight_scales & ws, const std::vector<ggml_tensor *> & experts) {
    std::vector<scale_tensors> res;
    for (const ggml_tensor * t : experts) {
        res.push_back({ ws.get(t), ws.get_input(t) });
    }
    return res;
}

bool same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const ggml_tensor * x, const ggml_tensor * y) {
        return x->type == y->type && ggml_are_same_shape(x, y) && x->nb[2] == y->nb[2];
    });
}

bool is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

ggml_context_ptr new_context(size_t n_tensors) {
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr res(ggml_init(params));
    if (!res) {
        throw std::runtime_error("failed to create the MoE cache context");
    }
    return res;
}

}

struct llama_moe_cache::impl {
    // a GPU: it caches the layers assigned to it, in banks of its own
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of its layers
        double split      = 0.0; // weight of its share of the budget

        ggml_context_ptr ctx; // banks and their views
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // the layers of a device whose expert tensors have the same layout: they share banks and an LRU
    struct group {
        int32_t id; // device
        std::vector<ggml_tensor *> ref;     // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks;   // per expert tensor, the storage of all slots
        std::vector<scale_rows> rows;       // per expert tensor, scale values per expert; 0: none, or one for the tensor
        std::vector<scale_tensors> scale_banks;
        size_t n_scalar   = 0; // scales of one value, over all layers
        size_t host_bytes = 0;
        int32_t n_slots   = 0;
        expert_lru lru;
    };

    struct layer {
        int32_t ig = -1; // -1: not cached
        ggml_tensor * slot_map     = nullptr; // I32 [1, n_expert], host
        ggml_tensor * slot_map_cpu = nullptr; // stands for slot_map in a graph with a CPU part; its data is not used
        ggml_tensor * cpu_map      = nullptr; // I32 [1, n_expert], host; these two exist with a CPU share only
        std::vector<int32_t> cpu_experts;     // the experts set in cpu_map
        uint32_t cpu_acc = 0;                 // fraction of a CPU miss carried to the next plan, in 1/65536
        int32_t  n_used  = 0;                 // experts per token in the graph, set by build_lookup
        std::vector<ggml_tensor *> experts;   // host expert tensors, in bank order
        std::vector<scale_tensors> scales_src;
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales; // host copies of the per-expert scales
    };

    struct binding {
        int32_t il;
        int32_t ip; // bank
        ggml_tensor * cached; // view of the bank that replaces the host experts
        scale_tensors scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses left to the CPU
        size_t bytes  = 0;
    };

    // larger ubatches use most experts of a layer: they would gain little and evict what generation uses
    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // ubatches of up to 8 tokens
    stats stats_large;
    stats stats_copy;  // copy_experts

    std::vector<device> devices;
    std::vector<group>  groups;
    std::vector<layer>  layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cache
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, graph has a CPU part

    std::vector<int32_t> ids;
    std::vector<expert_lru::fill> fills;
    std::vector<expert_lru::fill> cpu;

    uint32_t cpu_share_q = 0; // share of the misses for the CPU in 1/65536; an integer so that a simulator gets the same rounding
    int32_t  n_zero      = 0; // zero slots after the slots of a group, and one spare slot after those

    // LLAMA_MOE_CACHE_TRACE: the selected experts of every lookup, for a simulator of the cache
    FILE * trace = nullptr;

    ggml_context_ptr ctx_host; // slot maps and CPU maps
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    ggml_context_ptr ctx_views; // scratch of copy_experts

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        add_layers(model);
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // the device computes a miss that is left to the CPU as zero
        n_zero      = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);

        const double split_sum = split_budget(model);

        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }

        // on a device the budget goes to the groups by the size of their experts, so that each caches the same share of them
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);

            size_t n_scales = 0;
            for (const auto & rows : g.rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            // a bank per tensor and a view of it per layer, and a tensor per scale of one value
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1);
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = new_context(n_tensors[id]);
            }
        }
        ctx_host  = new_context(n_tensors_host);
        ctx_views = new_context(2);

        allocate(no_alloc, create_tensors(no_alloc));

        for (const device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (&devices[g.id] == &d) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // groups the layers that have all of their experts in host memory and are assigned to one of the devices
    void add_layers(const llama_model & model) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            layer & l = layers[il];
            l.experts    = layer_experts(model.layers[il]);
            l.scales_src = expert_scales(model.w_scales, l.experts);
            if (l.experts.empty() || !std::all_of(l.experts.begin(), l.experts.end(), is_host_weight)) {
                continue;
            }

            std::vector<scale_rows> rows(l.experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = l.scales_src[ip][k];
                    if (s == nullptr) {
                        continue;
                    }
                    GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                    if (ggml_nelements(s) > 1) {
                        // a value per expert, or per output row of each expert
                        GGML_ASSERT((s->ne[0] == w->ne[2] && s->ne[1] == 1) ||
                                    (s->ne[0] == w->ne[1] && s->ne[1] == w->ne[2]));
                        rows[ip][k] = ggml_nelements(s)/w->ne[2];
                    } else {
                        n_scalar++;
                    }
                }
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(),
                [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            auto it = std::find_if(groups.begin(), groups.end(),
                [&](const group & g) { return g.id == id && same_layout(g.ref, l.experts) && g.rows == rows; });
            if (it == groups.end()) {
                it = groups.emplace(groups.end());
                it->id   = id;
                it->ref  = l.experts;
                it->rows = rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;

            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(l.experts[ip]) + (rows[ip][0] + rows[ip][1])*l.experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
    }

    // device memory of a group with n_slots slots
    size_t alloc_size(const group & g, int32_t n_slots) const {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        size_t res = 0;
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
            for (const int64_t rows : g.rows[ip]) {
                if (rows > 0) {
                    res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                }
            }
        }
        res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
        return res;
    }

    // Weighs the devices with host experts as the layers are split: by the tensor split, else by free memory.
    // Returns the sum of the weights.
    double split_budget(const llama_model & model) {
        const float * tensor_split = model.tensor_split();
        const bool by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });

        double sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            sum += d.split;
        }

        if (sum == 0.0) {
            // no device reports its free memory
            for (device & d : devices) {
                d.split = d.host_bytes > 0 ? 1.0 : 0.0;
                sum    += d.split;
            }
        }

        return sum;
    }

    // Returns the device copies of the scales of one value, each with the model tensor it is a copy of.
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> create_tensors(bool no_alloc) {
        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales;

        const size_t alignment_host = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }

            ggml_context * ctx = devices[g.id].ctx.get();

            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_read   = g.n_slots + n_zero; // slots that a graph reads
            const int64_t n_bank   = n_read + 1;         // CUDA MMQ can read past the last expert

            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];

                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], n_bank);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);

                scale_tensors scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.rows[ip][k], n_bank);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }

            for (const int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig = (int32_t) ig;
                l.scales.resize(l.experts.size());

                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], n_read, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);

                    scale_tensors bound = l.scales_src[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = l.scales_src[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale == nullptr) {
                            continue;
                        }

                        if (scale_bank == nullptr) {
                            bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                            scalar_scales.emplace_back(bound[k], scale);
                        } else {
                            if (!no_alloc) {
                                l.scales[ip][k].resize(ggml_nelements(scale));
                                ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                            }
                            const int64_t rows = g.rows[ip][k];
                            bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, n_read, 0) :
                                ggml_view_2d(ctx, scale_bank, rows, n_read, scale_bank->nb[1], 0);
                        }
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }

                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }

                const auto new_map = [&](const char * name) {
                    ggml_tensor * map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, n_expert);
                    ggml_format_name(map, "moe_cache.%s-%d", name, il);
                    buf_host_size += GGML_PAD(ggml_nbytes(map), alignment_host);
                    return map;
                };

                l.slot_map = new_map("slot_map");
                layer_of[l.slot_map] = { il, false };
                if (n_zero > 0) {
                    l.slot_map_cpu = new_map("slot_map_cpu");
                    layer_of[l.slot_map_cpu] = { il, true };
                    l.cpu_map = new_map("cpu_map");
                }
            }

            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        return scalar_scales;
    }

    // with no_alloc the sizes computed so far stand for the buffers
    void allocate(bool no_alloc, const std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> & scalar_scales) {
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_alloc_ctx(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }

        buf_host = llama_memory_alloc_ctx(ctx_host.get(), ggml_backend_cpu_buffer_type(), no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // -1 in the CPU maps
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // activations are divided by the input scale, so the zero and unused slots have 1
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (const int32_t il : g.layers) {
                    if (ggml_tensor * map = layers[il].slot_map) {
                        int32_t * slots = (int32_t *) map->data;
                        std::fill(slots, slots + map->ne[1], g.n_slots);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // As weights, the banks keep the ops that read them on the device, and the slot maps are copied to
        // it through the copy callback.
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    template <typename T>
    void trace_put(T v) {
        fwrite(&v, sizeof(v), 1, trace);
    }

    // Trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group.
    // Per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes,
    //            device host bytes, alignment, u32 n_tensors, the bytes of one expert of each tensor (u64).
    // Then per slot lookup: i32 layer, experts per token, n_ids, the ids (i32).
    void write_trace_header(double split_sum) {
        fwrite("MCT1", 1, 4, trace);
        trace_put<uint32_t>(layers.size());
        trace_put<uint32_t>(n_expert_used);
        trace_put<uint32_t>(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            trace_put<uint32_t>(g.id);
            trace_put<uint32_t>(g.ref[0]->ne[2]);
            trace_put<uint32_t>(g.layers.size());
            for (const int32_t il : g.layers) {
                trace_put<uint32_t>(il);
            }
            trace_put<double>(d.split);
            trace_put<double>(split_sum);
            trace_put<uint64_t>(g.host_bytes);
            trace_put<uint64_t>(d.host_bytes);
            trace_put<uint64_t>(ggml_backend_buft_get_alignment(d.buft));
            trace_put<uint32_t>(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                trace_put<uint64_t>(t->nb[2]);
            }
        }
    }

    // The slot map that a graph of n_tokens tokens looks its experts up in, nullptr if layer il does not read
    // the cache for it. cpu_part: the graph computes the misses of the CPU map of the layer.
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // I32 [1, n_expert] in host memory: e for the experts of layer il that the CPU computes, -1 for the others.
    // nullptr if the CPU computes no misses of the layer for ubatches of n_tokens tokens.
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }

        // a device that offloads such a batch from host weights would get the CPU part from the scheduler
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    const binding * find_binding(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? &it->second : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const binding * b = find_binding(w);
        if (b == nullptr) {
            return 0;
        }
        const group & g = groups[layers[b->il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // read only: nothing is evicted for a large batch
        const int32_t * slots = g.lru.slot_map[b->il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b->ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that reads the slots of the selected experts from dst
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // The selection has to be computed by now, that is in an earlier split. The scheduler starts a split at
        // the lookup, which reads a host weight, unless the lookup is the first node of its split. If another
        // backend selects the experts, sel is the copy that the scheduler made before this callback.
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // sel can be a 1D copy, so the experts per token come from the graph that was built
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
            fwrite(rec, sizeof(int32_t), 3, trace);
            fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
        }

        // once the cache is full, the CPU gets its share of the misses; the carry makes the share exact on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        const auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (const int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // experts in a row that go to slots in a row are uploaded at once
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            const size_t expert_size = w->nb[2];

            for (size_t i = 0, n; i < fills.size(); i += n) {
                const auto & first = fills[i];
                for (n = 1; i + n < fills.size(); ++n) {
                    if (fills[i + n].expert != first.expert + (int32_t) n || fills[i + n].slot != first.slot + (int32_t) n) {
                        break;
                    }
                }

                ggml_backend_tensor_set_async(backend, g.banks[ip], (const uint8_t *) w->data + first.expert*expert_size, first.slot*expert_size, n*expert_size);
                bytes += n*expert_size;

                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows       = g.rows[ip][k];
                        const size_t  scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + first.expert*rows, first.slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        const auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    const auto * b = pimpl->find_binding(w);
    return b ? b->cached : nullptr;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    const auto * b = pimpl->find_binding(w);
    return b ? b->scales[kind] : nullptr;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t  il       = layer.il;
    ggml_context * ctx0     = g.ctx0;
    const int64_t  n_used   = selected_experts->ne[0];
    const int64_t  n_tokens = selected_experts->ne[1];

    const std::array<ggml_tensor *, 4> experts = { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps };

    // the CPU cannot take misses with router weights before the FFN, with LoRAs or with rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (const ggml_tensor * w : experts) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, n_tokens) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, n_tokens, n_used, cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }

    // the device of the cache has to run the matmuls, or the scheduler would copy the cache to another backend
    for (ggml_tensor * w : experts) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * cached = get_experts(w);
        if (cached == nullptr) {
            return {};
        }
        ggml_tensor * w_s = g.get_weight_scale(w) ? get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, cached->ne[0], w == layer.down_exps ? n_used : 1, n_tokens);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, cached, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // The slot map is a host weight: the scheduler starts a split here and copies the map with the copy
    // callback, which reads the selection, uploads the missing experts and updates the map.
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) n_used;

    // Added to the graph now: the transform of a Hadamard-folded expert reads host weights too, and its split
    // would otherwise start before this one.
    ggml_build_forward_expand(g.gf, slots);

    // read after the lookup, which decides them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, cpu_map, ids), n_used, n_tokens);
    }

    return { il, ggml_reshape_2d(ctx0, slots, n_used, n_tokens), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // Each part reads the experts of the other as zero. The cached part comes first in the graph, so that
        // the device computes it while the CPU computes the misses.
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
