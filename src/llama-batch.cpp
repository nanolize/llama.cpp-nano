#include "llama-batch.h"

#include "llama-context.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <sstream>

template <typename T>
static T * data_or_null(std::vector<T> & v) {
    return v.empty() ? nullptr : v.data();
}

// the pointers of a ubatch over the arrays that data owns; n_tokens is the size of data.output
static llama_ubatch ubatch_view(
        std::shared_ptr<llama_ubatch::data_t> data,
        bool equal_seqs, uint32_t n_seq_tokens, uint32_t n_seqs, uint32_t n_pos, bool use_token) {
    auto & d = *data;
    return {
        equal_seqs,
        (uint32_t) d.output.size(),
        n_seq_tokens,
        n_seqs,
        (uint32_t) d.seq_id_unq.size(),
        n_pos,
        use_token ? d.token.data() : nullptr,
        data_or_null(d.embd),
        data_or_null(d.embd_state),
        data_or_null(d.embd_row),
        d.pos.data(),
        d.n_seq_id.data(),
        d.seq_id.data(),
        d.seq_id_unq.data(),
        d.seq_idx.data(),
        d.output.data(),
        data_or_null(d.type),
        data_or_null(d.decision_order),
        data_or_null(d.decision_group),
        std::move(data),
    };
}

llama_batch_allocr::llama_batch_allocr(uint32_t n_pos_per_embd, bool allow_mixed)
    : n_pos_per_embd(n_pos_per_embd),
      allow_mixed(allow_mixed),
      seq_idx(LLAMA_MAX_SEQ, -1),
      seq_pos(LLAMA_MAX_SEQ),
      seq_cpl(LLAMA_MAX_SEQ, std::vector<bool>(LLAMA_MAX_SEQ)) {
    const char * env = getenv("LLAMA_BATCH_DEBUG");
    debug = env ? atoi(env) : 0;
}

bool llama_batch_allocr::init(
        const llama_batch_ext & batch_inp,
        const llama_vocab & vocab,
        bool output_all) {
    clear();

    this->vocab  = &vocab;
    n_embd       = batch_inp.n_embd > 0 ? batch_inp.n_embd : batch_inp.n_embd_inp;
    n_embd_state = batch_inp.n_embd_state;
    n_seq_max    = batch_inp.n_seq_max;

    const auto &  toks = batch_inp.tokens;
    const int32_t n    = (int32_t) toks.size();

    GGML_ASSERT(n > 0);

    if (n_seq_max > LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %d > %d\n", __func__, n_seq_max, LLAMA_MAX_SEQ);
        return false;
    }

    const llama_memory_i * mem = batch_inp.mem;

    // what the entries carry: every entry the same, except that token entries and embd entries may be mixed

    const bool has_state = toks[0].has_state;
    const bool has_row   = toks[0].embd_row  >= 0;
    const bool has_srow  = toks[0].state_row >= 0;

    if (has_state && has_srow) {
        LLAMA_LOG_ERROR("%s: the entries have a state embedding and a state row\n", __func__);
        return false;
    }

    int32_t n_tok_only = 0;
    int32_t n_emb_only = 0;
    int32_t n_both     = 0;

    for (int32_t i = 0; i < n; ++i) {
        const auto & t = toks[i];

        const bool is_tok = t.id != LLAMA_TOKEN_NULL;
        const bool is_row = t.embd_row >= 0;

        if (is_row != has_row) {
            LLAMA_LOG_ERROR("%s: all entries in the batch must have the same embd row presence\n", __func__);
            return false;
        }
        if (is_row && (is_tok || t.has_embd)) {
            LLAMA_LOG_ERROR("%s: entry %d has an embd row and a token id or embedding\n", __func__, i);
            return false;
        }
        if (!is_row && !is_tok && !t.has_embd) {
            LLAMA_LOG_ERROR("%s: entry %d has neither a token id nor an embedding\n", __func__, i);
            return false;
        }
        if (t.has_state != has_state) {
            LLAMA_LOG_ERROR("%s: all entries in the batch must have the same state embedding presence\n", __func__);
            return false;
        }
        if ((t.state_row >= 0) != has_srow) {
            LLAMA_LOG_ERROR("%s: all entries in the batch must have the same state row presence\n", __func__);
            return false;
        }

        if (is_tok && t.has_embd) {
            n_both++;
        } else if (is_tok) {
            n_tok_only++;
        } else if (t.has_embd) {
            n_emb_only++;
        }
    }

    if (n_both > 0 && n_both != n) {
        LLAMA_LOG_ERROR("%s: entries with both a token id and an embedding cannot be mixed with other entries\n", __func__);
        return false;
    }

    const bool mixed = n_tok_only > 0 && n_emb_only > 0;
    if (mixed && !allow_mixed) {
        LLAMA_LOG_ERROR("%s: this model or context does not support batches mixing token and embedding entries\n", __func__);
        return false;
    }

    const bool has_token = n_tok_only > 0 || n_both > 0;
    const bool has_embd  = n_emb_only > 0 || n_both > 0;

    // flat arrays

    if (has_token) {
        token_vec.resize(n);
    }
    if (mixed) {
        is_embd_vec.resize(n);
        embd_vec.assign((size_t) n*n_embd, 0.0f);
    } else if (has_embd) {
        embd_vec = batch_inp.embd;
    }
    if (has_state) {
        state_vec = batch_inp.state;
    }
    if (has_row) {
        embd_row_vec.resize(n);
    }
    if (has_srow) {
        state_row_vec.resize(n);
    }

    pos.resize((size_t) n*n_pos_per_embd);
    n_seq_id.resize(n);
    seq_id.assign(n + 1, nullptr);
    output.resize(n);

    size_t n_seq_ids = 0;
    for (const auto & t : toks) {
        n_seq_ids += t.seq_ids.size();
    }
    seq_id_data.reserve(n_seq_ids); // the pointers in seq_id rely on this

    for (int32_t i = 0; i < n; ++i) {
        const auto & t = toks[i];

        if (mixed && t.has_embd) {
            // the token of an embd row stays 0
            is_embd_vec[i] = 1;
            std::copy_n(batch_inp.embd.data() + t.embd_off, n_embd, embd_vec.data() + (size_t) i*n_embd);
        } else if (has_token) {
            if (t.id < 0 || t.id >= batch_inp.n_vocab) {
                LLAMA_LOG_ERROR("%s: invalid token[%d] = %d\n", __func__, i, t.id);
                return false;
            }
            token_vec[i] = t.id;
        }
    }

    for (int32_t i = 0; i < n; ++i) {
        const auto & t = toks[i];

        if (has_row) {
            embd_row_vec[i] = t.embd_row;
        }
        if (has_srow) {
            state_row_vec[i] = t.state_row;
        }

        // section-major; a token has one position p, which M-RoPE reads as [p, p, p, 0]
        for (uint32_t j = 0; j < n_pos_per_embd; ++j) {
            pos[(size_t) j*n + i] = t.id == LLAMA_TOKEN_NULL ? t.pos[j] : j < 3 ? t.pos[0] : 0;
        }

        n_seq_id[i] = (int32_t) t.seq_ids.size();
        seq_id[i]   = seq_id_data.data() + seq_id_data.size();
        seq_id_data.insert(seq_id_data.end(), t.seq_ids.begin(), t.seq_ids.end());
        for (int32_t k = 0; k < n_seq_id[i]; ++k) {
            if (seq_id[i][k] < 0 || seq_id[i][k] >= (llama_seq_id) n_seq_max) {
                LLAMA_LOG_ERROR("%s: invalid seq_id[%d][%d] = %d >= %d\n", __func__, i, k, seq_id[i][k], (llama_seq_id) n_seq_max);
                return false;
            }
        }

        output[i] = t.output;

        if (t.decision_order != 0) {
            decision_order.resize(n, 0);
            decision_order[i] = t.decision_order;
        }
        if (t.decision_group != 0) {
            decision_group.resize(n, 0);
            decision_group[i] = t.decision_group;
        }
    }

    if (output_all && std::find(output.begin(), output.end(), 0) != output.end()) {
        LLAMA_LOG_WARN("%s: embeddings required but some input tokens were not marked as outputs -> overriding\n", __func__);
        std::fill(output.begin(), output.end(), 1);
    }

    batch.n_tokens = n;
    batch.token    = has_token ? token_vec.data() : nullptr;
    batch.embd     = has_embd  ? embd_vec.data()  : nullptr;
    batch.pos      = pos.data();
    batch.n_seq_id = n_seq_id.data();
    batch.seq_id   = seq_id.data();
    batch.logits   = output.data();

    // statistics: outputs, positions and coupling of the sequences, sequence sets

    n_outputs = n - std::count(output.begin(), output.end(), 0);

    has_cpl = false;

    seq_set_t seq_set_unq;

    for (int32_t i = 0; i < n; ++i) {
        seq_set_t cur;
        for (int32_t k = 0; k < n_seq_id[i]; ++k) {
            const llama_seq_id s1 = seq_id[i][k];

            seq_pos[s1].insert(pos[i]);
            cur.set(s1);

            if (k > 0) {
                seq_cpl[s1][seq_id[i][0]] = true;
                has_cpl = true;
            }
        }

        seq_set_unq |= cur;
        seq_set.push_back(cur);
        seq_set_map[cur].push_back(i);
    }

    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (seq_set_unq.test(s)) {
            seq_idx[s] = seq_id_unq.size();
            seq_id_unq.push_back(s);
        }
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: input batch info:\n", __func__);

        llama_ubatch ubatch {
            false,
            (uint32_t) n,
            1,
            (uint32_t) n,
            (uint32_t) seq_id_unq.size(),
            n_pos_per_embd,
            batch.token,
            batch.embd,
            data_or_null(state_vec),
            data_or_null(embd_row_vec),
            batch.pos,
            batch.n_seq_id,
            batch.seq_id,
            seq_id_unq.data(),
            seq_idx.data(),
            batch.logits,
            data_or_null(is_embd_vec),
            data_or_null(decision_order),
            data_or_null(decision_group),
            {},
        };

        ubatch_print(ubatch, debug);

        LLAMA_LOG_DEBUG("%s:   seq       = [\n", __func__);
        for (int s0 = 0; s0 < LLAMA_MAX_SEQ; ++s0) {
            if (seq_pos[s0].empty()) {
                continue;
            }

            std::string cpl;
            for (int s1 = 0; s1 < LLAMA_MAX_SEQ; ++s1) {
                if (seq_cpl[s0][s1]) {
                    cpl += std::to_string(s1) + " ";
                }
            }

            LLAMA_LOG_DEBUG("%s:  %4d: pos = [%4d, %4d], cpl = %s\n",
                    __func__, s0, seq_pos_min(s0), seq_pos_max(s0), cpl.empty() ? "-" : cpl.c_str());
        }
        LLAMA_LOG_DEBUG("%s:   ]\n", __func__);
    }

    // consistency of the positions with what the memory holds

    const bool mrope = n_pos_per_embd > 1;

    // M-RoPE: whether the first entry of each sequence is an embedding
    std::vector<int8_t> seq_first_embd(mrope ? n_seq_max : 0, batch.token ? 0 : 1);
    if (mrope && mixed) {
        std::vector<bool> seen(n_seq_max, false);
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n_seq_id[i]; ++k) {
                const llama_seq_id s = seq_id[i][k];
                if (!seen[s]) {
                    seen[s] = true;
                    seq_first_embd[s] = is_embd_vec[i];
                }
            }
        }
    }

    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (seq_pos[s].empty()) {
            continue;
        }

        const llama_pos p0 = mem ? mem->seq_pos_max(s) : -1; // X
        const llama_pos p1 = seq_pos_min(s);                 // Y

        // M-RoPE positions may jump forward, and embeddings may repeat the last position
        const char * rule = nullptr;
        if (p0 < 0) {
        } else if (!mrope) {
            if (p1 != p0 + 1) {
                rule = "it is required that the sequence positions remain consecutive: Y = X + 1";
            }
        } else if (!seq_first_embd[s]) {
            if (p0 >= p1) {
                rule = "for M-RoPE, it is required that the position satisfies: X < Y";
            }
        } else if (p0 > p1) {
            rule = "for M-RoPE, it is required that the position satisfies: X <= Y";
        }

        if (rule) {
            LLAMA_LOG_ERROR(
                    "%s: the tokens of sequence %d in the input batch have inconsistent sequence positions:\n"
                    " - the last position stored in the memory module of the context (i.e. the KV cache) for sequence %d is X = %d\n"
                    " - the tokens for sequence %d in the input batch have a starting position of Y = %d\n"
                    " %s\n",
                    __func__, s, s, p0, s, p1, rule);
            return false;
        }

        if (!mrope && seq_pos_max(s) - p1 + 1 > (int) seq_pos[s].size()) {
            LLAMA_LOG_ERROR("%s: sequence %d positions are not continuous\n", __func__, s);
            return false;
        }
    }

    if (mem) {
        for (uint32_t s0 = 0; s0 < n_seq_max; ++s0) {
            for (uint32_t s1 = 0; s1 < n_seq_max; ++s1) {
                if (seq_cpl[s0][s1] && (
                            mem->seq_pos_min(s0) != mem->seq_pos_min(s1) ||
                            mem->seq_pos_max(s0) != mem->seq_pos_max(s1))) {
                    LLAMA_LOG_ERROR("%s: sequence %d is coupled to %d in the input batch, but have divereged\n", __func__, s0, s1);
                    return false;
                }
            }
        }
    }

    // the sequence sets of the tokens of a sequence must share a sequence, and its positions must not decrease
    {
        std::vector<seq_set_t> common(n_seq_max, seq_set_t().set());
        std::vector<llama_pos> last(n_seq_max, -1);

        for (int32_t i = 0; i < n; ++i) {
            for (int32_t k = 0; k < n_seq_id[i]; ++k) {
                const llama_seq_id s = seq_id[i][k];

                common[s] &= seq_set[i];
                if (common[s].none()) {
                    LLAMA_LOG_ERROR("%s: sequence %d belongs to incompatible sequence sets (not allowed)\n", __func__, s);
                    return false;
                }

                if (pos[i] < last[s]) {
                    LLAMA_LOG_ERROR("%s: sequence %d positions are decreasing (not allowed)\n", __func__, s);
                    return false;
                }
                last[s] = pos[i];
            }
        }
    }

    split_reset();

    return true;
}

llama_ubatch llama_batch_allocr::ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs) {
    const uint32_t n_tokens = n_seq_tokens*n_seqs;

    clear();
    split_reset();

    auto data = std::make_shared<llama_ubatch::data_t>();

    data->token   .resize(n_tokens);
    data->pos     .resize((size_t) n_tokens*n_pos_per_embd);
    data->n_seq_id.resize(n_tokens);
    data->seq_id  .resize(n_tokens);
    data->seq_idx .resize(LLAMA_MAX_SEQ, -1);
    data->output  .resize(n_tokens);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        data->seq_idx[s] = s;
        data->seq_id_unq.push_back(s);
    }

    return ubatch_view(std::move(data), true, n_seq_tokens, n_seqs, n_pos_per_embd, true);
}

const llama_batch & llama_batch_allocr::get_batch() const {
    return batch;
}

uint32_t llama_batch_allocr::get_n_tokens() const {
    return batch.n_tokens;
}

uint32_t llama_batch_allocr::get_n_outputs() const {
    return n_outputs;
}

uint32_t llama_batch_allocr::get_n_used() const {
    return n_used;
}

std::vector<int32_t> & llama_batch_allocr::get_out_ids() {
    return out_ids;
}

llama_pos llama_batch_allocr::seq_pos_min(llama_seq_id seq_id) const {
    const auto & p = seq_pos[seq_id];
    return p.empty() ? -1 : *p.begin();
}

llama_pos llama_batch_allocr::seq_pos_max(llama_seq_id seq_id) const {
    const auto & p = seq_pos[seq_id];
    return p.empty() ? -1 : *p.rbegin();
}

void llama_batch_allocr::split_reset() {
    out_ids.clear();

    n_used = 0;
    used.assign(get_n_tokens(), false);
}

uint32_t llama_batch_allocr::first_unused() const {
    return std::find(used.begin(), used.end(), false) - used.begin();
}

void llama_batch_allocr::take(std::vector<int32_t> & idxs, int32_t idx) {
    idxs.push_back(idx);
    used[idx] = true;
    ++n_used;
}

llama_ubatch llama_batch_allocr::split_simple(uint32_t n_ubatch) {
    uint32_t cur = first_unused();
    if (cur >= used.size()) {
        return {};
    }

    std::vector<int32_t> idxs;
    do {
        take(idxs, cur++);
    } while (cur < used.size() && idxs.size() < n_ubatch);

    return ubatch_add(idxs, idxs.size(), false);
}

llama_ubatch llama_batch_allocr::split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) {
    if (sequential && has_cpl) {
        LLAMA_LOG_ERROR("%s: sequential split is not supported when there are coupled sequences in the input batch (you may need to use the -kvu flag)\n", __func__);

        return {};
    }

    // a sequence set of this ubatch: its tokens in the batch, the next one to take and the ones taken
    struct seq_run {
        const std::vector<int32_t> * src;
        size_t                       next;
        std::vector<int32_t>         idxs;

        uint32_t n_left() const { return src->size() - next; }
    };

    std::vector<seq_run> runs;

    // sequence sets that share no sequence, in batch order
    {
        seq_set_t   covered;
        llama_seq_id last_seq_id = -1;

        for (int32_t i = 0; i < batch.n_tokens && runs.size() <= n_ubatch; ++i) {
            if (used[i] || (covered & seq_set[i]).any()) {
                continue;
            }
            if (sequential && !runs.empty() && batch.seq_id[i][0] != last_seq_id + 1) {
                continue;
            }

            covered    |= seq_set[i];
            last_seq_id = batch.seq_id[i][0];

            const auto & src = seq_set_map[seq_set[i]];
            const auto first = std::find_if(src.begin(), src.end(), [&](int32_t idx) { return !used[idx]; });
            runs.push_back({ &src, (size_t) (first - src.begin()), {} });
        }
    }

    if (runs.empty()) {
        return {};
    }

    auto take_next = [&](seq_run & run) {
        take(run.idxs, (*run.src)[run.next++]);
    };
    auto give_back = [&](int32_t idx) {
        used[idx] = false;
        --n_used;
    };

    // one more token of every sequence set while each has one and the ubatch has room
    const auto exhausted = [](const seq_run & run) { return run.n_left() == 0; };
    while (std::none_of(runs.begin(), runs.end(), exhausted)) {
        for (auto & run : runs) {
            take_next(run);
        }
        if ((runs[0].idxs.size() + 1)*runs.size() > n_ubatch) {
            break;
        }
    }

    if (n_keep_tail > 0) {
        GGML_ASSERT(n_ubatch > n_keep_tail);

        // a sequence stays if it ends here or leaves at least n_keep_tail tokens; the sequences
        // after the first one that does neither are deferred, to keep the sequence ids sequential
        const auto splits_tail = [&](const seq_run & run) { return run.n_left() != 0 && run.n_left() < n_keep_tail; };

        size_t n_keep = std::find_if(runs.begin(), runs.end(), splits_tail) - runs.begin();

        if (n_keep == 0) {
            // the first sequence alone: completed if it fits, otherwise cut back to leave the tail
            auto & run = runs[0];

            if (run.idxs.size() + run.n_left() <= n_ubatch) {
                while (run.n_left() > 0) {
                    take_next(run);
                }
            } else {
                while (run.n_left() < n_keep_tail) {
                    give_back(run.idxs.back());
                    run.idxs.pop_back();
                    --run.next;
                }
            }

            n_keep = 1;
        }

        for (size_t s = n_keep; s < runs.size(); ++s) {
            for (const int32_t idx : runs[s].idxs) {
                give_back(idx);
            }
        }

        runs.resize(n_keep);
    }

    std::vector<int32_t> idxs;
    for (const auto & run : runs) {
        idxs.insert(idxs.end(), run.idxs.begin(), run.idxs.end());
    }

    return ubatch_add(idxs, runs.size(), true);
}

llama_ubatch llama_batch_allocr::split_seq(uint32_t n_ubatch) {
    uint32_t cur = first_unused();
    if (cur >= used.size()) {
        return {};
    }

    // each next token is an unused one whose sequence set is a subset of the previous one's
    std::vector<int32_t> idxs;
    while (true) {
        take(idxs, cur);
        if (idxs.size() >= n_ubatch) {
            break;
        }

        const auto & cur_set = seq_set[cur];
        do {
            ++cur;
        } while (cur < get_n_tokens() && (used[cur] || (cur_set & seq_set[cur]) != seq_set[cur]));

        if (cur == get_n_tokens()) {
            break;
        }
    }

    return ubatch_add(idxs, 1, true);
}

void llama_batch_allocr::clear() {
    n_outputs = 0;

    batch = {};

    token_vec     .clear();
    embd_vec      .clear();
    is_embd_vec   .clear();
    state_vec     .clear();
    embd_row_vec  .clear();
    state_row_vec .clear();
    seq_id_data   .clear();
    pos           .clear();
    n_seq_id      .clear();
    seq_id        .clear();
    seq_id_unq    .clear();
    output        .clear();
    decision_order.clear();
    decision_group.clear();
    seq_set       .clear();
    seq_set_map   .clear();

    for (auto & cur : seq_pos) {
        cur.clear();
    }
    for (auto & cur : seq_cpl) {
        cur.assign(cur.size(), false);
    }

    seq_idx.assign(seq_idx.size(), -1);
}

llama_ubatch llama_batch_allocr::ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs, bool equal_seqs) {
    const uint32_t n_tokens = idxs.size();

    assert(n_tokens%n_seqs == 0);

    // a ubatch of a mixed batch whose rows are of one kind is a plain token or embd ubatch
    uint32_t n_embd_rows = 0;
    for (const int32_t idx : idxs) {
        n_embd_rows += !is_embd_vec.empty() && is_embd_vec[idx];
    }
    const bool mixed_batch = !is_embd_vec.empty();
    const bool mixed       = n_embd_rows > 0 && n_embd_rows < n_tokens;
    const bool use_token   = batch.token && !(mixed_batch && n_embd_rows == n_tokens);
    const bool use_embd    = batch.embd  && !(mixed_batch && n_embd_rows == 0);

    auto data = std::make_shared<llama_ubatch::data_t>();
    auto & d = *data;

    d.batch_idxs = idxs;

    d.token   .resize(n_tokens);
    d.pos     .resize((size_t) n_tokens*n_pos_per_embd);
    d.n_seq_id.resize(n_tokens);
    d.seq_id  .resize(n_tokens);
    d.seq_idx .resize(LLAMA_MAX_SEQ, -1);
    d.output  .resize(n_tokens);

    d.seq_id_data.reserve(n_tokens);

    // gathers the rows of width n that idxs selects of an array of the batch, if that array is there
    auto gather = [&](auto & dst, const auto * src, size_t n, bool enabled = true) {
        if (!enabled || !src) {
            return;
        }
        dst.resize(n_tokens*n);
        for (size_t i = 0; i < n_tokens; ++i) {
            std::copy_n(src + (size_t) idxs[i]*n, n, dst.data() + i*n);
        }
    };

    gather(d.token,          batch.token,                 1, use_token);
    gather(d.embd,           batch.embd,                  n_embd, use_embd);
    gather(d.embd_state,     data_or_null(state_vec),     n_embd_state);
    gather(d.embd_row,       data_or_null(embd_row_vec),  1);
    gather(d.embd_state_row, data_or_null(state_row_vec), 1);
    gather(d.type,           data_or_null(is_embd_vec),   1, mixed);
    gather(d.n_seq_id,       batch.n_seq_id,              1);
    gather(d.output,         batch.logits,                1);
    gather(d.decision_order, data_or_null(decision_order), 1);
    gather(d.decision_group, data_or_null(decision_group), 1);

    seq_set_t seq_set_unq;

    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = idxs[i];

        for (size_t j = 0; j < n_pos_per_embd; ++j) {
            d.pos[j*n_tokens + i] = batch.pos[j*batch.n_tokens + idx];
        }

        d.seq_id_data.insert(d.seq_id_data.end(), batch.seq_id[idx], batch.seq_id[idx] + d.n_seq_id[i]);
        seq_set_unq |= seq_set[idx];

        if (d.output[i]) {
            out_ids.push_back(idx);
        }
    }

    llama_seq_id * seq_id_ptr = d.seq_id_data.data();
    for (size_t i = 0; i < n_tokens; ++i) {
        d.seq_id[i] = seq_id_ptr;
        seq_id_ptr += d.n_seq_id[i];
    }

    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (seq_set_unq.test(s)) {
            d.seq_idx[s] = d.seq_id_unq.size();
            d.seq_id_unq.push_back(s);
        }
    }

    llama_ubatch res = ubatch_view(std::move(data), equal_seqs, n_tokens/n_seqs, n_seqs, n_pos_per_embd, use_token);

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: added ubatch to split:\n", __func__);

        ubatch_print(res, debug);
    }

    return res;
}

void llama_batch_allocr::ubatch_print(const llama_ubatch & ubatch, int debug) {
    if (debug <= 0) {
        return;
    }

    std::string seq_id_unq = "[ ";
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        seq_id_unq += std::to_string(ubatch.seq_id_unq[s]) + " ";
    }
    seq_id_unq += "]";

    // one character per sequence: the last digit of val(s), or '.' where there is none
    auto digits = [](int n, const auto & val) {
        std::string res;
        for (int s = 0; s < n; ++s) {
            const int v = val(s);
            res += v >= 0 ? (char) ('0' + v%10) : '.';
        }
        return res;
    };

    LLAMA_LOG_DEBUG("%s:   equal_seqs   = %d\n", __func__, ubatch.equal_seqs());
    LLAMA_LOG_DEBUG("%s:   n_tokens     = %d\n", __func__, ubatch.n_tokens);
    LLAMA_LOG_DEBUG("%s:   n_seq_tokens = %d\n", __func__, ubatch.n_seq_tokens);
    LLAMA_LOG_DEBUG("%s:   n_seqs       = %d\n", __func__, ubatch.n_seqs);
    LLAMA_LOG_DEBUG("%s:   n_seqs_unq   = %d\n", __func__, ubatch.n_seqs_unq);
    LLAMA_LOG_DEBUG("%s:   token      = %p\n", __func__, (void *) ubatch.token);
    LLAMA_LOG_DEBUG("%s:   embd       = %p\n", __func__, (void *) ubatch.embd);
    LLAMA_LOG_DEBUG("%s:   embd_state = %p\n", __func__, (void *) ubatch.embd_state);
    LLAMA_LOG_DEBUG("%s:   embd_row   = %p\n", __func__, (void *) ubatch.embd_row);
    LLAMA_LOG_DEBUG("%s:   pos        = %p\n", __func__, (void *) ubatch.pos);
    LLAMA_LOG_DEBUG("%s:   n_seq_id   = %p\n", __func__, (void *) ubatch.n_seq_id);
    LLAMA_LOG_DEBUG("%s:   seq_id     = %p\n", __func__, (void *) ubatch.seq_id);
    LLAMA_LOG_DEBUG("%s:   seq_id_unq = %s\n", __func__, seq_id_unq.c_str());
    LLAMA_LOG_DEBUG("%s:   seq_idx    = [%s]\n", __func__,
            digits(LLAMA_MAX_SEQ, [&](int s) { return ubatch.seq_idx[s]; }).c_str());
    LLAMA_LOG_DEBUG("%s:   output     = %p\n", __func__, (void *) ubatch.output);
    LLAMA_LOG_DEBUG("%s:   type       = %p\n", __func__, (void *) ubatch.type);
    LLAMA_LOG_DEBUG("%s:   n_outputs  = %d\n", __func__, n_outputs);

    int n_seq = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int s = 0; s < ubatch.n_seq_id[i]; ++s) {
            n_seq = std::max(n_seq, ubatch.seq_id[i][s]);
        }
    }
    ++n_seq;

    LLAMA_LOG_DEBUG("%s:   token     = [\n", __func__);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_seq_id * ids = ubatch.seq_id[i];
        const std::string seqs = digits(n_seq, [&](int s) {
            return std::find(ids, ids + ubatch.n_seq_id[i], s) != ids + ubatch.n_seq_id[i] ? s : -1;
        });

        if (ubatch.token && !(ubatch.is_mixed() && ubatch.type[i])) {
            LLAMA_LOG_DEBUG("%s:  %4d: id = %6d (%16s), pos = %4d, n_seq_id = %2d, seq_id = [%s], output = %d\n",
                    __func__, i, ubatch.token[i], vocab->token_to_piece(ubatch.token[i]).c_str(),
                    ubatch.pos[i], ubatch.n_seq_id[i], seqs.c_str(), ubatch.output[i]);
        } else {
            LLAMA_LOG_DEBUG("%s:  %4d: [embd], pos = %4d, n_seq_id = %2d, seq_id = [%s], output = %d\n",
                    __func__, i, ubatch.pos[i], ubatch.n_seq_id[i], seqs.c_str(), ubatch.output[i]);
        }
    }
    LLAMA_LOG_DEBUG("%s:   ]\n", __func__);
}

//
// llama_batch
//

struct llama_batch llama_batch_get_one(
             llama_token * tokens,
                 int32_t   n_tokens) {
    llama_batch batch = {};
    batch.n_tokens = n_tokens;
    batch.token    = tokens;
    return batch;
}

struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t embd, int32_t n_seq_max) {
    const size_t n = n_tokens_alloc;

    llama_batch batch = {};

    if (embd) {
        batch.embd = (float *) malloc(sizeof(float)*n*embd);
    } else {
        batch.token = (llama_token *) malloc(sizeof(llama_token)*n);
    }

    batch.pos      = (llama_pos *)     malloc(sizeof(llama_pos)*n);
    batch.n_seq_id = (int32_t *)       malloc(sizeof(int32_t)*n);
    batch.logits   = (int8_t *)        malloc(sizeof(int8_t)*n);
    batch.seq_id   = (llama_seq_id **) malloc(sizeof(llama_seq_id *)*(n + 1));

    // null-terminated, llama_batch_free() relies on it
    for (int i = 0; i < n_tokens_alloc; ++i) {
        batch.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id)*n_seq_max);
    }
    batch.seq_id[n_tokens_alloc] = nullptr;

    return batch;
}

void llama_batch_free(struct llama_batch batch) {
    if (batch.seq_id) {
        for (llama_seq_id ** s = batch.seq_id; *s; ++s) {
            free(*s);
        }
    }

    free(batch.token);
    free(batch.embd);
    free(batch.pos);
    free(batch.n_seq_id);
    free(batch.seq_id);
    free(batch.logits);
}

//
// llama_batch_ext
//

size_t llama_batch_ext_select_n_embd_inp(llama_context_type ctx_type, llm_arch arch, const llama_hparams & hparams) {
    GGML_UNUSED(ctx_type);
    return arch == LLM_ARCH_DFLASH ? hparams.n_embd_inp_enc() : hparams.n_embd_inp();
}

size_t llama_batch_ext_select_n_embd_state(llama_context_type ctx_type, const llama_hparams & hparams) {
    if (ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        return hparams.n_embd_out();
    }
    if (hparams.lilicorr_candidate_topk > 0) {
        return hparams.n_embd_inp();
    }
    // DSpark rnn head
    return hparams.dspark_f_rnn ? hparams.n_embd : 0;
}

llama_batch_ext::llama_batch_ext(llama_context * ctx) :
        n_tokens_max(ctx->n_batch()),
        n_embd_inp(llama_batch_ext_select_n_embd_inp(ctx->get_cparams().ctx_type, ctx->get_model().arch, ctx->get_model().hparams)),
        n_embd_inp_enc(ctx->get_model().hparams.n_embd_inp_enc()),
        n_embd_state(llama_batch_ext_select_n_embd_state(ctx->get_cparams().ctx_type, ctx->get_model().hparams)),
        n_seq_max(ctx->n_seq_max()),
        mem(ctx->get_memory()),
        n_vocab(ctx->get_model().vocab.n_tokens()),
        n_pos_per_embd(ctx->get_model().hparams.n_pos_per_embd()) {
}

llama_batch_ext::llama_batch_ext(
        size_t n_tokens_max,
        size_t n_embd_inp,
        size_t n_embd_inp_enc,
        llama_seq_id n_seq_max,
        llama_memory_i * mem,
        llama_token n_vocab,
        size_t n_pos_per_embd) :
        n_tokens_max(n_tokens_max),
        n_embd_inp(n_embd_inp),
        n_embd_inp_enc(n_embd_inp_enc),
        n_embd_state(0),
        n_seq_max(n_seq_max),
        mem(mem),
        n_vocab(n_vocab),
        n_pos_per_embd(n_pos_per_embd) {
}

void llama_batch_ext::clear() {
    tokens.clear();
    embd  .clear();
    state .clear();
    n_embd = 0;
}

static bool has_entry(const llama_batch_ext & batch, int32_t idx) {
    return idx >= 0 && idx < (int32_t) batch.tokens.size();
}

int32_t llama_batch_ext::add_token(llama_seq_id seq_id) {
    if (tokens.size() >= n_tokens_max) {
        return -1;
    }
    if (seq_id < 0 || seq_id >= n_seq_max) {
        return -3;
    }

    tokens.emplace_back().seq_ids.insert(seq_id);

    return (int32_t) tokens.size() - 1;
}

bool llama_batch_ext::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (!has_entry(*this, idx) || seq_id < 0 || seq_id >= n_seq_max) {
        return false;
    }
    tokens[idx].seq_ids.insert(seq_id);
    return true;
}

bool llama_batch_ext::set_token_id(int32_t idx, llama_token id) {
    if (!has_entry(*this, idx) || id < 0 || id >= n_vocab) {
        return false;
    }
    tokens[idx].id = id;
    return true;
}

bool llama_batch_ext::set_token_embd(int32_t idx, llama_embd embd_in) {
    if (!has_entry(*this, idx) || !embd_in.data) {
        return false;
    }

    const size_t n_total = embd_in.n_rows * embd_in.n_embd;
    if (n_embd == 0) {
        if (n_total != n_embd_inp && n_total != n_embd_inp_enc) {
            LLAMA_LOG_ERROR("%s: embedding size mismatch, got %zu rows x %zu = %zu, expected %zu or %zu\n",
                    __func__, embd_in.n_rows, embd_in.n_embd, n_total, n_embd_inp, n_embd_inp_enc);
            return false;
        }
        n_embd = n_total;
    } else if (n_total != n_embd) {
        LLAMA_LOG_ERROR("%s: embedding size mismatch, got %zu rows x %zu = %zu, expected %zu\n",
                __func__, embd_in.n_rows, embd_in.n_embd, n_total, n_embd);
        return false;
    }

    token & t = tokens[idx];
    if (t.has_embd) {
        LLAMA_LOG_ERROR("%s: embedding for token %d is already set\n", __func__, idx);
        return false;
    }

    t.has_embd = true;
    t.embd_off = embd.size();
    embd.insert(embd.end(), embd_in.data, embd_in.data + n_total);

    return true;
}

bool llama_batch_ext::set_token_state(int32_t idx, llama_embd state_in) {
    if (!has_entry(*this, idx) || !state_in.data || n_embd_state == 0) {
        return false;
    }

    const size_t n_total = state_in.n_rows * state_in.n_embd;
    if (n_total != n_embd_state) {
        LLAMA_LOG_ERROR("%s: state size mismatch, got %zu rows x %zu = %zu, expected %zu\n",
                __func__, state_in.n_rows, state_in.n_embd, n_total, n_embd_state);
        return false;
    }

    token & t = tokens[idx];
    if (t.has_state) {
        LLAMA_LOG_ERROR("%s: state for token %d is already set\n", __func__, idx);
        return false;
    }

    t.has_state = true;
    t.state_off = state.size();
    state.insert(state.end(), state_in.data, state_in.data + n_total);

    return true;
}

bool llama_batch_ext::set_token_embd_row(int32_t idx, int32_t row) {
    if (!has_entry(*this, idx) || row < 0) {
        return false;
    }

    token & t = tokens[idx];
    if (t.id != LLAMA_TOKEN_NULL || t.has_embd || t.embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: entry %d already has a token id, an embedding or an embd row\n", __func__, idx);
        return false;
    }

    t.embd_row = row;
    return true;
}

bool llama_batch_ext::set_token_state_row(int32_t idx, int32_t row) {
    if (!has_entry(*this, idx) || row < 0) {
        return false;
    }

    token & t = tokens[idx];
    if (t.has_state || t.state_row >= 0) {
        LLAMA_LOG_ERROR("%s: entry %d already has a state embedding or a state row\n", __func__, idx);
        return false;
    }

    t.state_row = row;
    return true;
}

bool llama_batch_ext::set_token_pos(int32_t idx, const llama_pos * pos_in) {
    if (!has_entry(*this, idx) || !pos_in) {
        return false;
    }

    // a token has one position, an embedding n_pos_per_embd
    token & t = tokens[idx];
    std::copy_n(pos_in, t.id != LLAMA_TOKEN_NULL ? 1 : n_pos_per_embd, t.pos.begin());
    return true;
}

bool llama_batch_ext::set_output(int32_t idx, bool output_last) {
    if (!has_entry(*this, idx)) {
        return false;
    }
    tokens[idx].output = output_last;
    return true;
}

bool llama_batch_ext::set_decision_order(int32_t idx, int32_t order) {
    if (!has_entry(*this, idx)) {
        return false;
    }
    tokens[idx].decision_order = order;
    return true;
}

bool llama_batch_ext::set_decision_group(int32_t idx, int32_t group) {
    if (!has_entry(*this, idx) || group < 0) {
        return false;
    }
    tokens[idx].decision_group = group;
    return true;
}

llama_batch_ext * llama_batch_ext_init(llama_context * ctx) {
    return new llama_batch_ext(ctx);
}

void llama_batch_ext_free(llama_batch_ext * batch) {
    delete batch;
}

void llama_batch_ext_clear(llama_batch_ext * batch) {
    batch->clear();
}

int32_t llama_batch_ext_add(llama_batch_ext * batch, llama_seq_id seq_id) {
    return batch->add_token(seq_id);
}

// adds an entry and gives it its content with set(idx): the index, the error of add_token, or -2 when set fails
template <typename F>
static int32_t batch_ext_add(llama_batch_ext * batch, llama_seq_id seq_id, F set) {
    const int32_t idx = batch->add_token(seq_id);
    return idx < 0 || set(idx) ? idx : -2;
}

int32_t llama_batch_ext_add_token(llama_batch_ext * batch, llama_seq_id seq_id, llama_token id) {
    return batch_ext_add(batch, seq_id, [&](int32_t idx) { return batch->set_token_id(idx, id); });
}

int32_t llama_batch_ext_add_embd(llama_batch_ext * batch, llama_seq_id seq_id, llama_embd embd) {
    return batch_ext_add(batch, seq_id, [&](int32_t idx) { return batch->set_token_embd(idx, embd); });
}

int32_t llama_batch_ext_add_embd_row(llama_batch_ext * batch, llama_seq_id seq_id, int32_t row) {
    return batch_ext_add(batch, seq_id, [&](int32_t idx) { return batch->set_token_embd_row(idx, row); });
}

bool llama_batch_ext_add_seq(llama_batch_ext * batch, int32_t idx, llama_seq_id seq_id) {
    return batch->add_seq(idx, seq_id);
}

bool llama_batch_ext_set_pos(llama_batch_ext * batch, int32_t idx, const llama_pos * pos) {
    return batch->set_token_pos(idx, pos);
}

bool llama_batch_ext_set_embd_token(llama_batch_ext * batch, int32_t idx, llama_embd embd) {
    return batch->set_token_embd(idx, embd);
}

bool llama_batch_ext_set_embd_state(llama_batch_ext * batch, int32_t idx, llama_embd embd) {
    return batch->set_token_state(idx, embd);
}

bool llama_batch_ext_set_embd_state_row(llama_batch_ext * batch, int32_t idx, int32_t row) {
    return batch->set_token_state_row(idx, row);
}

bool llama_batch_ext_set_output_embd(llama_batch_ext * batch, int32_t idx, bool value) {
    return batch->set_output(idx, value);
}

bool llama_batch_ext_set_output_logits(llama_batch_ext * batch, int32_t idx, bool value) {
    return batch->set_output(idx, value);
}

bool llama_batch_ext_set_decision_order(llama_batch_ext * batch, int32_t idx, llama_decision_order order) {
    return batch->set_decision_order(idx, order);
}

bool llama_batch_ext_set_decision_group(llama_batch_ext * batch, int32_t idx, int32_t group) {
    return batch->set_decision_group(idx, group);
}

//
// llama_batch_compat
//

void llama_batch_compat::init(llama_batch_ext & dst, const llama_batch & src, size_t n_embd_row) {
    if (n_embd_row == 0) {
        n_embd_row = dst.n_embd_inp;
    }

    const bool has_token = src.token != nullptr;
    const bool has_embd  = src.embd  != nullptr;

    // a batch with token ids and embeddings carries the hidden state of the MTP hook in the embeddings
    const bool embd_is_state = has_embd && has_token && dst.n_embd_state > 0;

    // without positions in the batch, each sequence continues after what the memory holds
    std::vector<llama_pos> pos_next(dst.n_seq_max);
    for (llama_seq_id s = 0; s < dst.n_seq_max; ++s) {
        pos_next[s] = llama_memory_seq_pos_max(dst.mem, s) + 1;
    }

    const llama_seq_id seq_id_default = 0;

    auto append_row = [&](std::vector<float> & rows, int32_t i, size_t n) {
        const size_t off = rows.size();
        rows.insert(rows.end(), src.embd + (size_t) i*n, src.embd + (size_t) (i + 1)*n);
        return off;
    };

    for (int32_t i = 0; i < src.n_tokens; ++i) {
        const llama_seq_id * seq_ids = src.seq_id ? src.seq_id[i] : &seq_id_default;

        llama_batch_ext::token t;

        // one by one: a range insert may order the set differently
        for (int32_t k = 0; k < (src.n_seq_id ? src.n_seq_id[i] : 1); ++k) {
            t.seq_ids.insert(seq_ids[k]);
        }

        if (!src.pos) {
            t.pos[0] = pos_next[seq_ids[0]]++;
        } else if (has_token) {
            t.pos[0] = src.pos[i];
        } else {
            // section-major
            for (uint32_t j = 0; j < dst.n_pos_per_embd; ++j) {
                t.pos[j] = src.pos[(int32_t) j*src.n_tokens + i];
            }
        }

        if (has_token) {
            t.id = src.token[i];
        }

        if (embd_is_state) {
            t.has_state = true;
            t.state_off = append_row(dst.state, i, dst.n_embd_state);
        } else if (has_embd) {
            t.has_embd = true;
            t.embd_off = append_row(dst.embd, i, n_embd_row);
            dst.n_embd = n_embd_row;
        }

        // without output flags, only the last token is an output
        t.output = src.logits ? src.logits[i] != 0 : i == src.n_tokens - 1;

        dst.tokens.push_back(std::move(t));
    }
}

llama_batch_compat::llama_batch_compat(llama_context * ctx, const llama_batch & batch_inp, size_t n_embd_row)
    : batch_ext(new llama_batch_ext(ctx)) {
    init(*batch_ext, batch_inp, n_embd_row);
}

llama_batch_compat::~llama_batch_compat() {
    delete batch_ext;
}
