#include "llama-kv-cache-dsv4.h"

#include "ggml-backend.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

using comp_plan       = llama_kv_cache_dsv4_context::comp_plan;
using slot_info       = llama_kv_cache::slot_info;
using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

static constexpr uint32_t DSV4_CSA_RATIO = 4;
static constexpr uint32_t DSV4_HCA_RATIO = 128;

static constexpr uint32_t DSV4_STATE_MAGIC        = 0x34565344; // "DSV4"
static constexpr uint32_t DSV4_STATE_VERSION      = 1;
static constexpr uint32_t DSV4_STATE_MODE_FULL    = 0;
static constexpr uint32_t DSV4_STATE_MODE_PARTIAL = 1;
static constexpr uint32_t DSV4_K_CACHE_STATE_VER  = 2;
static constexpr uint32_t DSV4_COMP_STATE_VER     = 1;

static void dsv4_clear_tensor_stream(ggml_tensor * tensor, uint32_t stream) {
    GGML_ASSERT(ggml_is_contiguous(tensor));
    GGML_ASSERT(tensor->ne[3] == 1);
    GGML_ASSERT(stream < (uint32_t) tensor->ne[2]);

    ggml_backend_tensor_memset(tensor, 0, stream*tensor->nb[2], tensor->nb[2]);
}

// first row of the sequence in a storage with `size` rows per stream
static int64_t dsv4_stream_offset(uint32_t n_stream, llama_seq_id seq_id, uint32_t size) {
    if (n_stream <= 1) {
        return 0;
    }
    if (seq_id < 0 || (uint32_t) seq_id >= n_stream) {
        throw std::runtime_error("DSV4 sequence id out of stream range");
    }

    return (int64_t) seq_id*size;
}

// whether a token belongs to several sequences; B: llama_batch or llama_ubatch
template <typename B>
static bool dsv4_has_coupled(const B & batch) {
    return batch.n_seq_id &&
        std::any_of(batch.n_seq_id, batch.n_seq_id + batch.n_tokens, [](int32_t n) { return n > 1; });
}

static bool dsv4_token_has_seq(const llama_ubatch & ubatch, uint32_t i, llama_seq_id seq_id) {
    const llama_seq_id * ids = ubatch.seq_id[i];

    return std::find(ids, ids + ubatch.n_seq_id[i], seq_id) != ids + ubatch.n_seq_id[i];
}

// The ubatch as the raw cache stores it. A coupled ubatch becomes one copy of its tokens per sequence, the
// sequences one after the other, each token with a single sequence.
static llama_ubatch dsv4_build_raw_write_ubatch(const llama_ubatch & ubatch) {
    if (!dsv4_has_coupled(ubatch)) {
        return ubatch;
    }

    GGML_ASSERT(!ubatch.token != !ubatch.embd);
    if (ubatch.embd) {
        throw std::runtime_error("DSV4 coupled embedding ubatches are not supported");
    }

    auto data = std::make_shared<llama_ubatch::data_t>();
    data->seq_id_unq.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    data->seq_idx.assign(LLAMA_MAX_SEQ, -1);

    std::vector<uint32_t> src; // the token of the ubatch that each written token copies
    uint32_t n_seq_tokens = 0;

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id   = ubatch.seq_id_unq[s];
        const size_t       n_before = src.size();

        data->seq_idx[seq_id] = s;

        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (dsv4_token_has_seq(ubatch, i, seq_id)) {
                src.push_back(i);
                data->seq_id_data.push_back(seq_id);
            }
        }

        if (s == 0) {
            n_seq_tokens = src.size();
        } else if (src.size() - n_before != n_seq_tokens) {
            throw std::runtime_error("DSV4 coupled raw writes require equal sequence lengths");
        }
    }

    const uint32_t n_tokens = src.size();
    if (n_tokens == 0) {
        return ubatch;
    }

    data->pos.resize((size_t) n_tokens*ubatch.n_pos);
    data->n_seq_id.assign(n_tokens, 1);
    data->output.assign(n_tokens, 0);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        data->token.push_back(ubatch.token[src[i]]);
        data->seq_id.push_back(&data->seq_id_data[i]);

        for (uint32_t p = 0; p < ubatch.n_pos; ++p) {
            data->pos[(size_t) p*n_tokens + i] = ubatch.pos[(size_t) p*ubatch.n_tokens + src[i]];
        }
    }

    llama_ubatch res = ubatch;

    res.b_equal_seqs = true;
    res.n_tokens     = n_tokens;
    res.n_seq_tokens = n_seq_tokens;
    res.n_seqs       = ubatch.n_seqs_unq;

    res.token      = data->token.data();
    res.pos        = data->pos.data();
    res.n_seq_id   = data->n_seq_id.data();
    res.seq_id     = data->seq_id.data();
    res.seq_id_unq = data->seq_id_unq.data();
    res.seq_idx    = data->seq_idx.data();
    res.output     = data->output.data();

    // per-token inputs that are not carried over
    res.embd_state     = nullptr;
    res.embd_row       = nullptr;
    res.type           = nullptr;
    res.decision_order = nullptr;
    res.decision_group = nullptr;

    res.data = std::move(data);

    return res;
}

// Streams of the compressed attention graph of the ubatch. Sequences that share tokens share their compressed
// state too and stay in one stream, independent sequences get one each.
static int64_t dsv4_comp_graph_n_stream(const llama_ubatch & ubatch, uint32_t n_stream) {
    if (n_stream <= 1 || ubatch.n_seqs_unq <= 1 || dsv4_has_coupled(ubatch)) {
        return 1;
    }

    return ubatch.n_seqs_unq;
}

static uint32_t dsv4_read_u32(llama_io_read_i & io) {
    uint32_t value;
    io.read(&value, sizeof(value));
    return value;
}

static void dsv4_write_u32(llama_io_write_i & io, std::initializer_list<uint32_t> values) {
    io.write(values.begin(), values.size()*sizeof(uint32_t));
}

// first stream and number of streams that hold the state of seq_id (negative = all sequences)
static std::pair<uint32_t, uint32_t> dsv4_state_streams(uint32_t n_stream, llama_seq_id seq_id) {
    if (seq_id < 0) {
        return { 0, n_stream };
    }
    if (n_stream <= 1) {
        return { 0, 1 };
    }
    if ((uint32_t) seq_id >= n_stream) {
        throw std::runtime_error("DSV4 state sequence id out of stream range");
    }

    return { (uint32_t) seq_id, 1 };
}

// first stream that a state of ns streams is read into
static uint32_t dsv4_state_dst_stream(uint32_t n_stream, llama_seq_id seq_id, uint32_t ns) {
    if (ns != (seq_id >= 0 ? 1 : n_stream)) {
        throw std::runtime_error(seq_id >= 0 ?
                "DSV4 sequence state stream count mismatch" : "DSV4 full state stream count mismatch");
    }

    return dsv4_state_streams(n_stream, seq_id).first;
}

// what precedes the rows of a state tensor: its type (i32), row width, row count and row size (u64 each)
static std::array<uint8_t, 28> dsv4_tensor_meta(const ggml_tensor * tensor, uint32_t n_rows) {
    const int32_t  type   = tensor->type;
    const uint64_t dims[] = { (uint64_t) tensor->ne[0], n_rows, ggml_row_size(tensor->type, tensor->ne[0]) };

    std::array<uint8_t, 28> res;
    memcpy(res.data(),                &type, sizeof(type));
    memcpy(res.data() + sizeof(type), dims,  sizeof(dims));

    return res;
}

// writes the first n_rows of the tensor_rows rows of each of the streams
static void dsv4_state_write_streams(llama_io_write_i & io, ggml_tensor * tensor, uint32_t tensor_rows, uint32_t n_rows,
        const std::vector<uint32_t> & streams) {
    if (n_rows > tensor_rows) {
        throw std::runtime_error("DSV4 state tensor row count exceeds storage");
    }

    const auto meta = dsv4_tensor_meta(tensor, n_rows);
    io.write(meta.data(), meta.size());

    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
    if (n_rows*row_size == 0) {
        return;
    }

    for (uint32_t stream : streams) {
        if ((int64_t) stream >= tensor->ne[2]) {
            throw std::runtime_error("DSV4 state tensor stream out of range");
        }

        io.write_tensor(tensor, (size_t) stream*tensor_rows*row_size, n_rows*row_size);
    }
}

// reads what dsv4_state_write_streams wrote into the streams s0 ... s0 + ns - 1
static void dsv4_state_read_streams(llama_io_read_i & io, ggml_tensor * tensor, uint32_t tensor_rows, uint32_t n_rows,
        uint32_t s0, uint32_t ns) {
    auto meta = dsv4_tensor_meta(tensor, n_rows);
    io.read(meta.data(), meta.size());

    if (meta != dsv4_tensor_meta(tensor, n_rows)) {
        throw std::runtime_error("DSV4 state tensor metadata mismatch");
    }
    if (n_rows > tensor_rows) {
        throw std::runtime_error("DSV4 state tensor row count exceeds storage");
    }

    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
    if (n_rows*row_size == 0) {
        return;
    }

    for (uint32_t s = s0; s < s0 + ns; ++s) {
        io.read_tensor(tensor, (size_t) s*tensor_rows*row_size, n_rows*row_size);
    }
}

// The layers of a compressed cache that are serialized. A mirror (kv_src[il] != il) is refilled from its
// source after a read, so the state does not depend on how the layers are split over devices.
static std::vector<uint32_t> dsv4_k_cache_state_layers(const llama_kv_cache * kv, const std::vector<int32_t> & kv_src) {
    std::vector<uint32_t> res;
    for (uint32_t il : kv->get_layer_ids()) {
        if (kv_src[il] == (int32_t) il) {
            res.push_back(il);
        }
    }
    return res;
}

static void dsv4_state_write_k_cache(llama_io_write_i & io, const llama_kv_cache * kv, llama_seq_id seq_id,
        uint32_t n_rows, const std::vector<int32_t> & kv_src) {
    const auto [s0, ns] = dsv4_state_streams(kv->get_n_stream(), seq_id);

    const uint32_t kv_size   = kv->get_size();
    const auto     layer_ids = dsv4_k_cache_state_layers(kv, kv_src);

    if (n_rows > kv_size) {
        throw std::runtime_error("DSV4 K-cache state row count exceeds cache size");
    }

    std::vector<uint32_t> streams(ns);
    std::iota(streams.begin(), streams.end(), s0);

    dsv4_write_u32(io, { DSV4_K_CACHE_STATE_VER, n_rows, ns, (uint32_t) layer_ids.size() });

    for (uint32_t il : layer_ids) {
        dsv4_write_u32(io, { il });
        dsv4_state_write_streams(io, kv->get_k_storage(il), kv_size, n_rows, streams);
    }
}

static void dsv4_state_read_k_cache(llama_io_read_i & io, llama_kv_cache * kv, llama_seq_id seq_id,
        const std::vector<int32_t> & kv_src) {
    const uint32_t version = dsv4_read_u32(io);
    const uint32_t n_rows  = dsv4_read_u32(io);
    const uint32_t ns      = dsv4_read_u32(io);
    const uint32_t n_layer = dsv4_read_u32(io);

    if (version != 1 && version != DSV4_K_CACHE_STATE_VER) {
        throw std::runtime_error("DSV4 K-cache state version mismatch");
    }

    // version 1 always holds all the rows of the cache
    const uint32_t kv_size  = kv->get_size();
    const bool     bad_size = version == 1 && n_rows != kv_size;
    if (bad_size || n_rows > kv_size) {
        LLAMA_LOG_INFO("kv %s ref %d kv %d\n", bad_size ? "size" : "rows", n_rows, kv_size);
        throw std::runtime_error("DSV4 K-cache state size mismatch");
    }

    const uint32_t s0 = dsv4_state_dst_stream(kv->get_n_stream(), seq_id, ns);

    const auto layer_ids = dsv4_k_cache_state_layers(kv, kv_src);
    if (n_layer != layer_ids.size()) {
        throw std::runtime_error("DSV4 K-cache layer count mismatch");
    }

    for (uint32_t il : layer_ids) {
        if (dsv4_read_u32(io) != il) {
            throw std::runtime_error("DSV4 K-cache layer id mismatch");
        }

        dsv4_state_read_streams(io, kv->get_k_storage(il), kv_size, n_rows, s0, ns);
    }
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        ss << (i > 0 ? ", " : "") << values[i];
    }
    ss << "]";
    return ss.str();
}

static uint32_t dsv4_pending_rollback(const std::vector<uint32_t> & rs_idx, llama_seq_id seq_id) {
    return seq_id >= 0 && (size_t) seq_id < rs_idx.size() ? rs_idx[seq_id] : 0;
}

// kv_size: cells per stream of the compressed cache of the compressor
// pad_blocks: commit the same number of blocks whatever the positions of the ubatch (see the reserve plan)
// rs_idx: pending rollback of each sequence
static comp_plan dsv4_build_comp_plan(const llama_ubatch & ubatch, const llama_dsv4_comp_state & state,
        bool pad_blocks, uint32_t kv_size, const std::vector<uint32_t> & rs_idx) {
    const uint32_t ratio      = state.get_ratio();
    const uint32_t state_size = state.get_state_size();
    const uint32_t n_stream   = state.get_n_stream(); // of the storage, the graph of the ubatch can use fewer
    const uint32_t n_rs_seq   = state.get_n_rs_seq();
    const bool     overlap    = state.is_overlap();
    const uint32_t n_tokens   = ubatch.n_tokens;

    comp_plan plan;
    plan.n_visible.resize(n_tokens);
    plan.n_stream = dsv4_comp_graph_n_stream(ubatch, n_stream);

    if (n_stream <= 1 && ubatch.n_seqs_unq > 1) {
        throw std::runtime_error("DSV4 single compressed stream cannot serve multiple sequences");
    }

    const int64_t state_rows = (int64_t) state_size*n_stream;

    // (sequence, position) -> token of the ubatch
    std::map<std::pair<llama_seq_id, llama_pos>, uint32_t> token_at;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            token_at[{ ubatch.seq_id[i][s], ubatch.pos[i] }] = i;
        }
    }

    // the row that a commit reads for a position of the sequence
    const auto source_row = [&](llama_seq_id seq_id, llama_pos pos) -> int32_t {
        if (pos < 0) {
            // before the sequence (previous window of its first block): the zero/-inf row
            return state_rows + n_tokens;
        }

        const auto it = token_at.find({ seq_id, pos });
        if (it != token_at.end()) {
            return state_rows + it->second;
        }

        return dsv4_stream_offset(n_stream, seq_id, state_size) + pos%state_size;
    };

    std::vector<int32_t> reads_prev; // with overlap only
    std::vector<int32_t> reads_cur;

    // Commits a block of the sequence to `row` of its stream of the compressed cache. The block compresses the
    // ratio positions first, first + step, ... and with overlap the ratio positions before them.
    const auto add_block = [&](llama_seq_id seq_id, int64_t row, llama_pos pos_write, llama_pos first, int32_t step) {
        plan.state_write_idxs.push_back(dsv4_stream_offset(n_stream, seq_id, kv_size) + row);
        plan.state_write_pos .push_back(pos_write);

        for (int32_t j = 0; j < (int32_t) ratio; ++j) {
            if (overlap) {
                reads_prev.push_back(source_row(seq_id, first + (j - (int32_t) ratio)*step));
            }
            reads_cur.push_back(source_row(seq_id, first + j*step));
        }
    };

    // A block that only keeps the graph the same: it reads the row of token i and goes to the last row of the
    // stream, which is masked.
    const auto add_dummy_block = [&](llama_seq_id seq_id, uint32_t i) {
        add_block(seq_id, (int64_t) kv_size - 1, 0, ubatch.pos[i], 0);
    };

    // first token with a position, of the sequence if seq_id >= 0
    const auto first_token = [&](llama_seq_id seq_id) {
        uint32_t i = 0;
        while (i < n_tokens && (ubatch.pos[i] < 0 || (seq_id >= 0 && !dsv4_token_has_seq(ubatch, i, seq_id)))) {
            ++i;
        }
        return i;
    };

    // state row -> (position, token) of the last position that lands on it
    std::map<int32_t, std::pair<llama_pos, int32_t>> persist;

    std::map<llama_seq_id, uint32_t> n_blocks_seq;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i];
        if (pos < 0) {
            continue;
        }

        plan.state_pos.push_back(pos%ratio);

        plan.n_visible[i] = (pos + 1)/ratio;
        plan.n_kv = std::max<int64_t>(plan.n_kv, plan.n_visible[i]);

        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            const int32_t      row    = dsv4_stream_offset(n_stream, seq_id, state_size) + pos%state_size;

            const auto it = persist.find(row);
            if (it == persist.end() || pos > it->second.first) {
                persist[row] = { pos, (int32_t) i };
            }

            if ((pos + 1)%ratio == 0) {
                const llama_pos first = pos + 1 - ratio;

                add_block(seq_id, pos/ratio, first, first, 1);
                ++n_blocks_seq[seq_id];
            }
        }
    }

    if (!plan.state_pos.empty()) {
        if (!pad_blocks || dsv4_has_coupled(ubatch)) {
            // keep the compress and write ops in the graph when no block completes in this ubatch
            if (plan.state_write_idxs.empty()) {
                const uint32_t i = first_token(-1);
                add_dummy_block(ubatch.seq_id[i][0], i);
            }
        } else {
            // every sequence gets the block count of the reserve plan
            const uint32_t n_blocks = (std::max<uint32_t>(1, ubatch.n_seq_tokens) + ratio - 1)/ratio;

            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                const llama_seq_id seq_id = ubatch.seq_id_unq[s];
                const uint32_t     n      = n_blocks_seq[seq_id];

                if (n >= n_blocks) {
                    continue;
                }
                if (n + 1 != n_blocks) {
                    throw std::runtime_error("DSV4 CSA sequence positions are not contiguous");
                }

                add_dummy_block(seq_id, first_token(seq_id));
            }
        }
    }

    plan.state_read_idxs = std::move(reads_prev);
    plan.state_read_idxs.insert(plan.state_read_idxs.end(), reads_cur.begin(), reads_cur.end());

    // never empty, so that the compressed attention is in the graph before the first block; the padding is masked
    plan.n_kv = std::max<int64_t>(GGML_PAD(plan.n_kv, 256u), 256);

    for (const auto & [row, src] : persist) {
        plan.state_persist_src_idxs.push_back(src.second);
        plan.state_persist_dst_idxs.push_back(row);
    }

    if (n_rs_seq > 0) {
        // entries for every stream of the storage, so that the graph does not depend on the sequences of the ubatch
        const int64_t scratch_off = state_rows*(1 + n_rs_seq);

        std::vector<uint32_t> tokens;
        std::vector<int32_t>  rows(state_size);

        for (uint32_t stream = 0; stream < n_stream; ++stream) {
            // the sequence of the stream that is in the ubatch; a single stream serves any one sequence
            llama_seq_id seq_id = -1;
            if (n_stream == 1) {
                if (ubatch.n_seqs_unq > 0) {
                    seq_id = ubatch.seq_id_unq[0];
                }
            } else if (std::find(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq, (llama_seq_id) stream) !=
                    ubatch.seq_id_unq + ubatch.n_seqs_unq) {
                seq_id = stream;
            }

            const int64_t stream_off = (int64_t) stream*state_size;

            // a pending rollback restores its snapshot, otherwise the state is copied onto itself
            const uint32_t rollback  = dsv4_pending_rollback(rs_idx, seq_id);
            const int64_t  src_plane = rollback <= n_rs_seq ? rollback*state_rows : 0;

            for (uint32_t r = 0; r < state_size; ++r) {
                plan.state_restore_src_idxs.push_back(src_plane + stream_off + r);
                plan.state_restore_dst_idxs.push_back(stream_off + r);
            }

            tokens.clear();
            if (seq_id >= 0) {
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    if (dsv4_token_has_seq(ubatch, i, seq_id)) {
                        tokens.push_back(i);
                    }
                }
            }

            // snapshot d is the state before the last d tokens of the sequence
            for (uint32_t d = 1; d <= n_rs_seq; ++d) {
                const int64_t dst_off = d*state_rows + stream_off;

                std::iota(rows.begin(), rows.end(), (int32_t) (tokens.empty() ? dst_off : stream_off));

                for (size_t j = 0; j + d < tokens.size(); ++j) {
                    const llama_pos pos = ubatch.pos[tokens[j]];
                    if (pos >= 0) {
                        rows[pos%state_size] = scratch_off + tokens[j];
                    }
                }

                for (uint32_t r = 0; r < state_size; ++r) {
                    plan.state_snapshot_src_idxs.push_back(rows[r]);
                    plan.state_snapshot_dst_idxs.push_back(dst_off + r);
                }
            }
        }
    }

    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    if (debug) {
        LLAMA_LOG_DEBUG("%s: ratio=%u, n_tokens=%u, n_seqs_unq=%u, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, ratio, n_tokens, ubatch.n_seqs_unq,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());

        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id_unq[s];

            LLAMA_LOG_DEBUG("%s:   seq %d pos [%d, %d] rollback=%u\n", __func__, seq_id,
                    ubatch.pos[0], ubatch.pos[n_tokens - 1], dsv4_pending_rollback(rs_idx, seq_id));
        }
    }

    return plan;
}

static std::vector<comp_plan> dsv4_build_comp_plans(const std::vector<llama_ubatch> & ubatches,
        const llama_dsv4_comp_state & state, bool pad_blocks, uint32_t kv_size, std::vector<uint32_t> rs_idx) {
    std::vector<comp_plan> plans;

    for (const llama_ubatch & ubatch : ubatches) {
        plans.push_back(dsv4_build_comp_plan(ubatch, state, pad_blocks, kv_size, rs_idx));

        // the first ubatch with tokens of a sequence consumes its pending rollback
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id_unq[s];
            if (seq_id >= 0 && (size_t) seq_id < rs_idx.size()) {
                rs_idx[seq_id] = 0;
            }
        }
    }

    return plans;
}

// a plan with the largest tensors that a ubatch of this shape can need; the indices mean nothing
static comp_plan dsv4_build_reserve_comp_plan(const llama_ubatch & ubatch, const llama_dsv4_comp_state & state,
        uint32_t kv_size) {
    comp_plan plan;
    plan.n_visible.resize(ubatch.n_tokens);
    plan.n_stream = dsv4_comp_graph_n_stream(ubatch, state.get_n_stream());
    plan.n_kv     = kv_size;

    if (ubatch.n_tokens == 0) {
        return plan;
    }

    // however the tokens are split over the sequences, sum of ceil(tokens/ratio) <= n_tokens/ratio + n_seqs
    const size_t n_blocks = (size_t) ubatch.n_tokens/state.get_ratio() + std::max<uint32_t>(1, ubatch.n_seqs);
    const size_t n_rows   = (size_t) state.get_state_size()*state.get_n_stream();
    const size_t n_persist  = std::min<size_t>(ubatch.n_tokens, n_rows);
    const size_t n_restore  = state.get_n_rs_seq() > 0 ? n_rows : 0;
    const size_t n_snapshot = state.get_n_rs_seq()*n_rows;

    plan.state_pos.resize(ubatch.n_tokens);
    plan.state_persist_src_idxs.resize(n_persist);
    plan.state_persist_dst_idxs.resize(n_persist);
    plan.state_restore_src_idxs.resize(n_restore);
    plan.state_restore_dst_idxs.resize(n_restore);
    plan.state_snapshot_src_idxs.resize(n_snapshot);
    plan.state_snapshot_dst_idxs.resize(n_snapshot);
    plan.state_read_idxs .resize((state.is_overlap() ? 2 : 1)*state.get_ratio()*n_blocks);
    plan.state_write_idxs.resize(n_blocks);
    plan.state_write_pos .resize(n_blocks);

    return plan;
}

// all the streams of the cache, for a graph that covers it whole
static slot_info dsv4_build_full_sinfo(const llama_kv_cache * kv) {
    const uint32_t n_stream = kv->get_n_stream();

    slot_info sinfo;
    sinfo.s0 = 0;
    sinfo.s1 = n_stream - 1;
    sinfo.resize(n_stream);
    std::iota(sinfo.strm.begin(), sinfo.strm.end(), 0);
    std::fill(sinfo.idxs.begin(), sinfo.idxs.end(), slot_info::idx_vec_t { 0 });

    return sinfo;
}

// per ubatch, the streams of a compressed cache that its graph reads
static slot_info_vec_t dsv4_build_comp_sinfos(const std::vector<llama_ubatch> & ubatches, uint32_t n_stream) {
    slot_info_vec_t sinfos;

    for (const llama_ubatch & ubatch : ubatches) {
        if (n_stream <= 1 && ubatch.n_seqs_unq > 1) {
            throw std::runtime_error("DSV4 single compressed stream cannot serve multiple sequences");
        }

        const uint32_t ns = dsv4_comp_graph_n_stream(ubatch, n_stream);

        slot_info sinfo;
        sinfo.resize(ns);
        for (uint32_t s = 0; s < ns; ++s) {
            sinfo.strm[s] = dsv4_stream_offset(n_stream, n_stream > 1 ? ubatch.seq_id_unq[s] : 0, 1);
            sinfo.idxs[s] = { 0 };
        }

        const auto [s0, s1] = std::minmax_element(sinfo.strm.begin(), sinfo.strm.end());
        sinfo.s0 = *s0;
        sinfo.s1 = *s1;

        if (sinfo.s1 - sinfo.s0 + 1 != ns) {
            throw std::runtime_error("DSV4 compressed streams are not contiguous in ubatch");
        }

        sinfos.push_back(std::move(sinfo));
    }

    return sinfos;
}

// per ubatch, the raw cells that its graph reads: those written, of the first sequence only if it is coupled
static slot_info_vec_t dsv4_build_raw_read_sinfos(const slot_info_vec_t & sinfos_write,
        const std::vector<llama_ubatch> & ubatches) {
    slot_info_vec_t sinfos = sinfos_write;

    for (size_t i = 0; i < ubatches.size(); ++i) {
        if (!dsv4_has_coupled(ubatches[i])) {
            continue;
        }

        const auto & strm = sinfos_write[i].strm;
        const auto   it   = std::find(strm.begin(), strm.end(), ubatches[i].seq_id[0][0]);
        if (it == strm.end()) {
            throw std::runtime_error("DSV4 raw write stream not found for coupled read");
        }

        slot_info & sinfo = sinfos[i];
        sinfo.s0   = *it;
        sinfo.s1   = *it;
        sinfo.strm = { *it };
        sinfo.idxs = { sinfos_write[i].idxs[it - strm.begin()] };
    }

    return sinfos;
}

llama_dsv4_comp_state::llama_dsv4_comp_state(
        const llama_model & model,
                     bool   no_alloc,
                     bool   offload,
                     bool   unified,
                 uint32_t   n_seq_max,
                 uint32_t   ratio,
                 uint32_t   state_size,
                 uint32_t   n_embd_state,
                 uint32_t   n_rs_seq,
               const char * name,
        const llama_memory_i::layer_filter_cb & filter) :
    ratio(ratio),
    state_size(state_size),
    n_embd_state(n_embd_state),
    n_stream(unified ? 1 : n_seq_max),
    n_rs_seq(n_rs_seq),
    ctxs_bufs(no_alloc) {
    const uint32_t n_layer = model.hparams.n_layer();

    // one context per buffer type, in the order of their names
    using buft_t = ggml_backend_buffer_type_t;
    const auto by_name = [](buft_t lhs, buft_t rhs) {
        return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
    };
    std::map<buft_t, ggml_context_ptr, bool (*)(buft_t, buft_t)> ctx_map(by_name);

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (filter && !filter(il)) {
            continue;
        }

        const char * dev_name = "CPU";
        buft_t       buft     = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);

            dev_name = ggml_backend_dev_name(dev);
            buft     = ggml_backend_dev_buffer_type(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context_ptr & ctx_ptr = ctx_map[buft];
        if (!ctx_ptr) {
            // per layer: 2 state tensors and their stream views
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ctx_ptr.reset(ggml_init(params));
            if (!ctx_ptr) {
                throw std::runtime_error("failed to create ggml context for DSV4 compressor state");
            }
        }

        ggml_context * ctx = ctx_ptr.get();

        layer l;
        l.il = il;

        for (int k = 0; k < N_KIND; ++k) {
            l.state[k] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_state, state_size, n_stream*(1 + n_rs_seq));
            ggml_format_name(l.state[k], "dsv4_%s_state_%s_l%d", name, k == KV ? "kv" : "score", il);
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            for (int k = 0; k < N_KIND; ++k) {
                ggml_tensor * t = l.state[k];
                l.stream[k].push_back(ggml_view_2d(ctx, t, n_embd_state, state_size, t->nb[1], s*t->nb[2]));
            }
        }

        map_layer_ids[il] = layers.size();
        layers.push_back(std::move(l));
    }

    size_t size = 0;

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "DSV4 compressor state");

        size += ggml_backend_buffer_get_size(buf);

        LLAMA_LOG_INFO("%s: %10s DSV4 %s state buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf), name, ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    LLAMA_LOG_INFO("%s: %s ratio = %u, state = %u x %u, streams = %u, rs_seq = %u, layers = %zu, size = %7.2f MiB\n",
            __func__, name, ratio, state_size, n_embd_state, n_stream, n_rs_seq, layers.size(), size/1024.0/1024.0);
}

void llama_dsv4_comp_state::clear(llama_seq_id seq_id, bool data) {
    if (!data) {
        return;
    }

    if (seq_id < 0) {
        for (auto & ctx_buf : ctxs_bufs) {
            ggml_backend_buffer_clear(ctx_buf.second.get(), 0);
        }
        return;
    }

    GGML_ASSERT((uint32_t) seq_id < n_stream);

    // the current rows of the stream and its snapshots
    for (const auto & l : layers) {
        for (uint32_t d = 0; d <= n_rs_seq; ++d) {
            for (ggml_tensor * t : l.state) {
                dsv4_clear_tensor_stream(t, d*n_stream + (uint32_t) seq_id);
            }
        }
    }
}

void llama_dsv4_comp_state::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    GGML_ASSERT(seq_id_src >= 0 && (uint32_t) seq_id_src < n_stream);
    GGML_ASSERT(seq_id_dst >= 0 && (uint32_t) seq_id_dst < n_stream);

    if (seq_id_src == seq_id_dst) {
        return;
    }

    clear(seq_id_dst, true);

    sc_info.ssrc.push_back(seq_id_src);
    sc_info.sdst.push_back(seq_id_dst);
}

void llama_dsv4_comp_state::apply_copies(const stream_copy_info & sc) const {
    for (size_t i = 0; i < sc.ssrc.size(); ++i) {
        for (const auto & l : layers) {
            for (const auto & stream : l.stream) {
                ggml_backend_tensor_copy(stream[sc.ssrc[i]], stream[sc.sdst[i]]);
            }
        }
    }
}

void llama_dsv4_comp_state::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags,
        const std::vector<uint32_t> & rs_idx) const {
    const auto [s0, ns] = dsv4_state_streams(n_stream, seq_id);

    // a sequence with a pending rollback is written from the snapshot that the rollback restores
    std::vector<uint32_t> streams(ns);
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t seq = seq_id >= 0 ? (uint32_t) seq_id : s0 + s;
        if (seq >= rs_idx.size() || rs_idx[seq] > n_rs_seq) {
            throw std::runtime_error("DSV4 recurrent state rollback index out of range");
        }

        streams[s] = rs_idx[seq]*n_stream + s0 + s;
    }

    dsv4_write_u32(io, { DSV4_COMP_STATE_VER, ratio, state_size, n_embd_state, ns, (uint32_t) layers.size() });

    for (const auto & l : layers) {
        dsv4_write_u32(io, { l.il });

        for (ggml_tensor * t : l.state) {
            dsv4_state_write_streams(io, t, state_size, state_size, streams);
        }
    }
}

void llama_dsv4_comp_state::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags) {
    const uint32_t version          = dsv4_read_u32(io);
    const uint32_t ratio_ref        = dsv4_read_u32(io);
    const uint32_t state_size_ref   = dsv4_read_u32(io);
    const uint32_t n_embd_state_ref = dsv4_read_u32(io);
    const uint32_t ns               = dsv4_read_u32(io);
    const uint32_t n_layer_ref      = dsv4_read_u32(io);

    if (version != DSV4_COMP_STATE_VER) {
        throw std::runtime_error("DSV4 compressor state version mismatch");
    }
    if (ratio_ref != ratio || state_size_ref != state_size || n_embd_state_ref != n_embd_state) {
        throw std::runtime_error("DSV4 compressor state metadata mismatch");
    }
    if (n_layer_ref != layers.size()) {
        throw std::runtime_error("DSV4 compressor state layer count mismatch");
    }

    const uint32_t s0 = dsv4_state_dst_stream(n_stream, seq_id, ns);

    for (const auto & l : layers) {
        if (dsv4_read_u32(io) != l.il) {
            throw std::runtime_error("DSV4 compressor state layer id mismatch");
        }

        for (ggml_tensor * t : l.state) {
            dsv4_state_read_streams(io, t, state_size, state_size, s0, ns);
        }
    }
}

ggml_tensor * llama_dsv4_comp_state::view(ggml_context * ctx, int32_t il, int kind, bool all) const {
    ggml_tensor * t = layers[map_layer_ids.at(il)].state[kind];

    t = ggml_view_2d(ctx, t, t->ne[0], get_n_rows()*(1 + n_rs_seq), t->nb[1], 0);

    return all ? t : ggml_view_2d(ctx, t, t->ne[0], get_n_rows(), t->nb[1], 0);
}

llama_kv_cache_dsv4::llama_kv_cache_dsv4(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   /* unified */,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse) :
    hparams_raw(model.hparams),
    n_seq_max(n_seq_max),
    n_rs_seq(n_rs_seq),
    rs_idx(n_seq_max, 0),
    rs_max(n_seq_max, 0) {
    const llama_hparams & hparams = model.hparams;

    // llama_kv_cache allocates K-only storage for MLA hparams
    const auto make_k_only = [](llama_hparams & hp) {
        hp.n_embd_head_k_mla_impl = hp.n_embd_head_v_mla_impl = hp.n_embd_head_k();
    };

    // one key head of n_embd per layer
    const auto set_head = [](llama_hparams & hp, uint32_t n_embd) {
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = hp.n_embd_head_k_swa = hp.n_embd_head_v_swa = n_embd;
    };

    hparams_raw.n_layer_nextn = 0;
    hparams_comp.fill(hparams_raw);

    LLAMA_LOG_INFO("%s: creating DSV4 raw KV cache\n", __func__);

    make_k_only(hparams_raw);

    kv_raw = std::make_unique<llama_kv_cache_iswa>(
            model, no_alloc, hparams_raw, type_k, type_v, v_trans, offload, swa_full, false, kv_size, n_seq_max,
            n_ubatch, nullptr, filter, reuse, nullptr);

    // V4.1: the CSA slot has ratio 2 and the HCA slot ratio 1, without overlap and without indexer compressor.
    // The index K is stored next to the compressed KV ([kv | index K]) and only the KV source layers own rows.
    const bool     is_v41    = model.arch == LLM_ARCH_DEEPSEEK41;
    const uint32_t ratio_csa = is_v41 ? 2 : DSV4_CSA_RATIO;
    const uint32_t ratio_hca = is_v41 ? 1 : DSV4_HCA_RATIO;

    if (is_v41) {
        set_head(hparams_comp[CSA], hparams.n_embd_head_k() + hparams.indexer_head_size);
        set_head(hparams_comp[HCA], hparams.n_embd_head_k() + hparams.indexer_head_size);
    }

    set_head(hparams_comp[LID], hparams.indexer_head_size);
    hparams_comp[LID].rope_type = LLAMA_ROPE_TYPE_NEOX;

    for (llama_hparams & hp : hparams_comp) {
        make_k_only(hp);
    }

    // V4.1 shares compressed KV across layers: a layer reads the storage of its kv source. If the source is on
    // another device (and the cache is offloaded), it reads a mirror on its own device that is fed the new rows
    // of the source, so that the cache never crosses devices.
    const uint32_t n_layer = hparams.n_layer();
    comp_read.assign(n_layer, -1);
    comp_il_src.resize(n_layer);

    for (int32_t il = 0; il < (int32_t) n_layer; ++il) {
        const int32_t src = is_v41 ? hparams.dsv41_kv_src[il] : il;

        comp_il_src[il] = src >= 0 ? src : il;

        if (hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }

        comp_read[il] = src;

        if (src == il || !offload || model.dev_layer(src) == model.dev_layer(il)) {
            continue;
        }

        // the mirror is held by the first layer of the source on this device
        comp_read[il] = il;
        for (int32_t j = src + 1; j < il; ++j) {
            if (comp_read[j] == j && comp_il_src[j] == src && model.dev_layer(j) == model.dev_layer(il)) {
                comp_read[il] = j;
                break;
            }
        }
    }

    // compressed-KV storage is owned by the kv sources and the mirrors, compressor state by the kv sources
    const auto comp_filter = [&](uint32_t ratio, bool state, bool enabled = true) -> layer_filter_cb {
        return [&, ratio, state, enabled](int32_t il) {
            if (!enabled || (filter && !filter(il)) || hparams.dsv4_compress_ratios[il] != ratio) {
                return false;
            }

            return state ? !is_v41 || hparams.dsv41_kv_src[il] == il : comp_read[il] == il;
        };
    };

    const layer_filter_cb filter_lid = comp_filter(ratio_csa, false, !is_v41);

    const auto create_kv = [&](int type, const char * name, uint32_t ratio, const layer_filter_cb & filter_kv) {
        const uint32_t size = std::max<uint32_t>(1, (kv_size + ratio - 1)/ratio);

        LLAMA_LOG_INFO("llama_kv_cache_dsv4: creating DSV4 %s KV cache, size = %u cells\n", name, size);

        kv_comp[type] = std::make_unique<llama_kv_cache>(
                model, no_alloc, hparams_comp[type], type_k, type_v, v_trans, offload, false, GGML_PAD(size, 256u),
                n_seq_max, 0, LLAMA_SWA_TYPE_NONE, nullptr, filter_kv, nullptr, nullptr);
    };

    create_kv(CSA, "CSA compressed",    ratio_csa, comp_filter(ratio_csa, false));
    create_kv(HCA, "HCA compressed",    ratio_hca, comp_filter(ratio_hca, false));
    create_kv(LID, "lightning-indexer", ratio_csa, filter_lid);

    const auto create_state = [&](int type, const char * name, const char * tag, uint32_t ratio, uint32_t state_size,
            uint32_t n_embd_state, const layer_filter_cb & filter_state) {
        LLAMA_LOG_INFO("llama_kv_cache_dsv4: creating DSV4 %s compressor state\n", name);

        states[type] = std::make_unique<llama_dsv4_comp_state>(
                model, no_alloc, offload, false, n_seq_max, ratio, state_size, n_embd_state, n_rs_seq, tag, filter_state);
    };

    // the V4 CSA and indexer compressors overlap: they keep two windows of rows of twice the width
    create_state(CSA, "CSA", "csa", ratio_csa, is_v41 ? ratio_csa : 2*ratio_csa,
            is_v41 ? hparams.n_embd_head_k() : 2*hparams.n_embd_head_k(), comp_filter(ratio_csa, true));
    create_state(HCA, "HCA", "hca", ratio_hca, ratio_hca, hparams.n_embd_head_k(), comp_filter(ratio_hca, true));
    create_state(LID, "lightning-indexer", "lid", DSV4_CSA_RATIO, 2*DSV4_CSA_RATIO, 2*hparams.indexer_head_size, filter_lid);

    // The attention reads rows of the compressed caches and states that no graph has written yet: without
    // zeroing them, what the buffers happened to hold would leak into the result.
    clear_compressed(-1, true);
}

// Engram hashes the n-gram that ends at each token, so a token shared by several sequences is well-defined
// only if all of them agree on the n_hist tokens before it. Returns false (and logs) if they do not.
static bool dsv41_shared_history_ok(const llama_batch & batch, const llama_kv_cache & kv, uint32_t n_hist) {
    if (n_hist == 0 || !batch.token || !dsv4_has_coupled(batch)) {
        return true;
    }

    std::map<std::pair<llama_seq_id, llama_pos>, llama_token> in_batch;
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
            in_batch[{ batch.seq_id[i][s], batch.pos[i] }] = batch.token[i];
        }
    }

    // token of the sequence at the last position <= p: the batch continues the cache, so it is looked up first
    const auto tok_at = [&](llama_seq_id seq_id, llama_pos p) {
        auto it = in_batch.upper_bound({ seq_id, p });
        if (it != in_batch.begin() && (--it)->first.first == seq_id) {
            return it->second;
        }

        return kv.get_cells(seq_id).seq_pos_tok_le(seq_id, p);
    };

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const llama_seq_id * seq_id = batch.seq_id[i];

        for (llama_pos p = batch.pos[i] - 1; batch.n_seq_id[i] > 1 && p >= 0 && (uint32_t) (batch.pos[i] - p) <= n_hist; --p) {
            const llama_token t0 = tok_at(seq_id[0], p);

            for (int32_t s = 1; s < batch.n_seq_id[i]; ++s) {
                const llama_token ts = tok_at(seq_id[s], p);
                if (ts != t0) {
                    LLAMA_LOG_ERROR("%s: token %d at pos %d is shared by seq %d and seq %d, whose Engram n-gram histories "
                            "differ at pos %d (%d vs %d); decode such tokens per sequence\n", __func__,
                            i, batch.pos[i], seq_id[0], seq_id[s], p, t0, ts);
                    return false;
                }
            }
        }
    }

    return true;
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool) {
    const auto fail = []() {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    };

    const llama_batch & batch = balloc.get_batch();

    const bool has_coupled = dsv4_has_coupled(batch);

    if (hparams_raw.ple_n_heads > 0 && !dsv41_shared_history_ok(batch, *kv_raw->get_swa(), hparams_raw.ple_ngram_size - 1)) {
        return fail();
    }

    // coupled sequences are processed one set at a time: the compressed streams do not handle shared state
    auto ubatches = llama_batch_split_all(balloc, [&]() {
        if (has_coupled) {
            return balloc.split_seq(n_ubatch);
        }

        // the last 1 + n_rs_seq tokens of a sequence stay in one ubatch, which then holds all its rollback snapshots
        return balloc.split_equal(n_ubatch, n_seq_max != 1, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
    });

    if (balloc.get_n_used() < balloc.get_n_tokens()) {
        return fail();
    }

    std::vector<llama_ubatch> ubatches_raw;
    for (const llama_ubatch & ubatch : ubatches) {
        ubatches_raw.push_back(dsv4_build_raw_write_ubatch(ubatch));
    }

    auto sinfos_base_write = kv_raw->get_base()->prepare(ubatches_raw);
    if (sinfos_base_write.empty()) {
        return fail();
    }

    auto sinfos_swa_write = kv_raw->get_swa()->prepare(ubatches_raw);
    if (sinfos_swa_write.empty()) {
        return fail();
    }

    auto sinfos_swa_read = dsv4_build_raw_read_sinfos(sinfos_swa_write, ubatches);

    return std::make_unique<llama_kv_cache_dsv4_context>(
            this, std::move(sinfos_base_write), std::move(sinfos_swa_write), std::move(sinfos_swa_read),
            std::move(ubatches), std::move(ubatches_raw));
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full() {
    return std::make_unique<llama_kv_cache_dsv4_context>(this);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsv4_context>(this, lctx, optimize,
            std::move(states[CSA]->sc_info), std::move(states[HCA]->sc_info), std::move(states[LID]->sc_info));
}

void llama_kv_cache_dsv4::clear(bool data) {
    kv_raw->clear(data);

    // the compressed buffers must never expose stale rows, whatever `data` says
    clear_compressed(-1, true);
}

bool llama_kv_cache_dsv4::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p1 >= 0) {
        return false;
    }

    if (p0 <= 0) {
        const bool res = kv_raw->seq_rm(seq_id, p0, p1);
        if (res) {
            clear_compressed(seq_id, true);
        }

        return res;
    }

    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return false;
    }

    const llama_pos pos_max = kv_raw->seq_pos_max(seq_id);

    // nothing of the sequence is removed
    if (p0 > pos_max) {
        bool res = kv_raw->seq_rm(seq_id, p0, -1);
        for (int type = 0; type < N_COMP; ++type) {
            res = kv_comp[type]->seq_rm(seq_id, p0/states[type]->get_ratio(), -1) && res;
        }

        return res;
    }

    // The last tokens can go if a snapshot of the compressors reaches back that far. A pending rollback is
    // single-use: partial removals do not stack.
    const llama_pos rollback = pos_max - (p0 - 1);
    if (rollback < 1 || rollback > (llama_pos) rs_max[seq_id] || rs_idx[seq_id] != 0) {
        return false;
    }

    const bool res = kv_raw->seq_rm(seq_id, p0, p1);
    if (res) {
        rs_idx[seq_id] = rollback;
    }

    return res;
}

void llama_kv_cache_dsv4::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "DSV4 only supports full sequence copies");

    kv_raw->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    for (const auto & kv : kv_comp) {
        kv->seq_cp(seq_id_src, seq_id_dst, -1, -1);
    }
    for (const auto & state : states) {
        state->seq_cp(seq_id_src, seq_id_dst);
    }

    if (seq_id_src != seq_id_dst) {
        reset_rs(seq_id_dst);
    }
}

void llama_kv_cache_dsv4::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < n_seq_max);

    kv_raw->seq_keep(seq_id);

    for (llama_seq_id id = 0; id < (llama_seq_id) n_seq_max; ++id) {
        if (id != seq_id) {
            kv_raw->seq_rm(id, -1, -1);
            clear_compressed(id, true);
        }
    }
}

llama_pos llama_kv_cache_dsv4::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
        return -1;
    }

    return kv_raw->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsv4::memory_breakdown() const {
    auto mb = kv_raw->memory_breakdown();

    const auto add = [&](const std::map<ggml_backend_buffer_type_t, size_t> & other) {
        for (const auto & [buft, size] : other) {
            mb[buft] += size;
        }
    };

    for (const auto & kv : kv_comp) {
        add(kv->memory_breakdown());
    }
    for (const auto & state : states) {
        add(state->memory_breakdown());
    }

    return mb;
}

void llama_kv_cache_dsv4::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool partial_only = flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    dsv4_write_u32(io, { DSV4_STATE_MAGIC, DSV4_STATE_VERSION, partial_only ? DSV4_STATE_MODE_PARTIAL : DSV4_STATE_MODE_FULL });

    kv_raw->state_write(io, seq_id, flags);

    if (!partial_only) {
        for (int type = 0; type < N_COMP; ++type) {
            // of a single sequence, only the rows of its completed blocks
            uint32_t n_rows = kv_comp[type]->get_size();
            if (seq_id >= 0) {
                const uint32_t n_pos = std::max(0, kv_raw->seq_pos_max(seq_id) + 1);
                n_rows = std::min(n_rows, n_pos/states[type]->get_ratio());
            }

            dsv4_state_write_k_cache(io, kv_comp[type].get(), seq_id, n_rows, comp_il_src);
        }
    }

    for (const auto & state : states) {
        state->state_write(io, seq_id, flags, rs_idx);
    }
}

void llama_kv_cache_dsv4::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (dsv4_read_u32(io) != DSV4_STATE_MAGIC) {
        throw std::runtime_error("DSV4 state magic mismatch");
    }
    if (dsv4_read_u32(io) != DSV4_STATE_VERSION) {
        throw std::runtime_error("DSV4 state version mismatch");
    }

    const uint32_t mode = dsv4_read_u32(io);
    if (mode != DSV4_STATE_MODE_FULL && mode != DSV4_STATE_MODE_PARTIAL) {
        throw std::runtime_error("DSV4 state mode mismatch");
    }

    const bool partial_only = mode == DSV4_STATE_MODE_PARTIAL;
    if (partial_only != !!(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        throw std::runtime_error("DSV4 state flags mismatch");
    }

    kv_raw->state_read(io, seq_id, flags);

    if (!partial_only) {
        clear_compressed(seq_id, true);

        for (const auto & kv : kv_comp) {
            dsv4_state_read_k_cache(io, kv.get(), seq_id, comp_il_src);
        }

        // the io can defer the tensor reads until it is destroyed: the mirrors are refilled before the next graph
        comp_mirrors_stale = true;
    }

    for (const auto & state : states) {
        state->state_read(io, seq_id, flags);
    }

    reset_rs(seq_id);
}

void llama_kv_cache_dsv4::update_rs_for_ubatches(const std::vector<llama_ubatch> & ubatches) {
    if (n_rs_seq == 0) {
        return;
    }

    std::vector<uint32_t> n_seq_tokens(n_seq_max);

    for (const llama_ubatch & ubatch : ubatches) {
        std::fill(n_seq_tokens.begin(), n_seq_tokens.end(), 0);

        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                const llama_seq_id seq_id = ubatch.seq_id[i][s];
                if (seq_id >= 0 && (uint32_t) seq_id < n_seq_max) {
                    n_seq_tokens[seq_id]++;
                }
            }
        }

        for (uint32_t seq_id = 0; seq_id < n_seq_max; ++seq_id) {
            if (n_seq_tokens[seq_id] > 0) {
                rs_idx[seq_id] = 0;
                rs_max[seq_id] = std::min(n_seq_tokens[seq_id], n_rs_seq);
            }
        }
    }
}

void llama_kv_cache_dsv4::refill_comp_mirrors() {
    if (!comp_mirrors_stale) {
        return;
    }

    comp_mirrors_stale = false;

    // a mirror is fed the same rows as its source, so copying the whole tensor is exact
    for (const auto & kv : kv_comp) {
        for (uint32_t il : kv->get_layer_ids()) {
            const int32_t src = comp_il_src[il];
            if (src == (int32_t) il) {
                continue;
            }

            ggml_tensor * t_src = kv->get_k_storage(src);
            ggml_tensor * t_dst = kv->get_k_storage(il);
            GGML_ASSERT(t_src->type == t_dst->type && ggml_are_same_shape(t_src, t_dst));

            ggml_backend_tensor_copy(t_src, t_dst);
        }
    }
}

void llama_kv_cache_dsv4::clear_compressed(llama_seq_id seq_id, bool data) {
    GGML_ASSERT(seq_id < (llama_seq_id) n_seq_max);

    for (const auto & kv : kv_comp) {
        if (seq_id < 0) {
            kv->clear(data);
            continue;
        }

        kv->seq_rm(seq_id, -1, -1);

        if (data) {
            for (uint32_t il : kv->get_layer_ids()) {
                dsv4_clear_tensor_stream(kv->get_k_storage(il), seq_id);
            }
        }
    }

    for (const auto & state : states) {
        state->clear(seq_id, data);
    }

    reset_rs(seq_id);
}

void llama_kv_cache_dsv4::reset_rs(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id < (llama_seq_id) n_seq_max);

    if (seq_id >= 0) {
        rs_idx[seq_id] = 0;
        rs_max[seq_id] = 0;
    } else {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        std::fill(rs_max.begin(), rs_max.end(), 0);
    }
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(llama_kv_cache_iswa * kv) :
    kv_swa(kv->get_swa()),
    sinfos_write({ dsv4_build_full_sinfo(kv_swa) }),
    sinfos_read(sinfos_write),
    n_kv(kv_swa->get_size()) {
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    kv_swa(kv->get_swa()),
    ctx_base_mem(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa_mem(kv_swa->init_update(lctx, optimize)),
    n_kv(kv_swa->get_size()),
    status(llama_memory_status_combine(ctx_base_mem->get_status(), ctx_swa_mem->get_status())) {
}

llama_kv_cache_dsv4_raw_context::llama_kv_cache_dsv4_raw_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base_write,
        slot_info_vec_t sinfos_swa_write,
        slot_info_vec_t sinfos_swa_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_ubatch> ubatches_write) :
    kv_swa(kv->get_swa()),
    sinfos_write(std::move(sinfos_swa_write)),
    sinfos_read(std::move(sinfos_swa_read)),
    ubatches(std::move(ubatches)),
    ubatches_write(std::move(ubatches_write)),
    ctx_base_mem(std::make_unique<llama_kv_cache_context>(
                kv->get_base(), std::move(sinfos_base_write), this->ubatches_write)),
    n_kv(kv_swa->get_size()) {
}

bool llama_kv_cache_dsv4_raw_context::next() {
    if (ubatches.empty()) {
        return true;
    }

    if (ctx_base_mem) {
        ctx_base_mem->next();
    }

    return ++i_next < ubatches.size();
}

bool llama_kv_cache_dsv4_raw_context::apply() {
    bool res = true;

    for (auto * ctx : { ctx_base_mem.get(), ctx_swa_mem.get() }) {
        if (ctx) {
            res = ctx->apply() && res;
        }
    }

    if (!ubatches_write.empty()) {
        kv_swa->apply_ubatch(sinfos_write[i_next], ubatches_write[i_next]);
        n_kv = kv_swa->get_n_kv(sinfos_read[i_next]);
    }

    return res;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    const auto & sinfo = sinfos_write[i_next];

    if (k_cur->ne[2] == k_idxs->ne[0]) {
        return kv_swa->cpy_k(ctx, k_cur, k_idxs, il, sinfo);
    }

    // coupled ubatch: k_cur holds the tokens once and k_idxs their cells in each stream, one stream after the other
    const size_t n_tokens = sinfo.size();

    GGML_ASSERT(sinfo.n_stream() > 1);
    GGML_ASSERT(k_cur->ne[2] == (int64_t) n_tokens);
    GGML_ASSERT(k_idxs->ne[0] == (int64_t) (n_tokens*sinfo.n_stream()));

    ggml_tensor * res = nullptr;
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        ggml_tensor * idxs = ggml_view_1d(ctx, k_idxs, n_tokens, s*n_tokens*ggml_element_size(k_idxs));
        ggml_tensor * cur  = kv_swa->cpy_k(ctx, k_cur, idxs, il, sinfo);

        // adding zero makes the result depend on every copy, so that all of them are computed
        res = res ? ggml_add(ctx, res, ggml_sub(ctx, cur, cur)) : cur;
    }

    return res;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ubatches_write.empty() ? ubatch.n_tokens : get_n_write());
    ggml_set_input(k_idxs);

    return k_idxs;
}

llama_kv_cache_dsv4_comp_context::llama_kv_cache_dsv4_comp_context(llama_kv_cache * kv) :
    kv(kv), sinfos({ dsv4_build_full_sinfo(kv) }) {
}

llama_kv_cache_dsv4_comp_context::llama_kv_cache_dsv4_comp_context(
        llama_kv_cache * kv,
        slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) :
    kv(kv), n_ubatches(ubatches.size()), sinfos(std::move(sinfos)) {
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(llama_kv_cache_dsv4 * kv) :
    kv(kv),
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(kv->get_raw())),
    reserve_plans(true),
    status(ctx_raw->get_status()) {
    for (int type = 0; type < llama_kv_cache_dsv4::N_COMP; ++type) {
        ctx_mem[type]  = kv->get_comp(type)->init_full();
        ctx_comp[type] = std::make_unique<llama_kv_cache_dsv4_comp_context>(kv->get_comp(type));

        status = llama_memory_status_combine(status, ctx_mem[type]->get_status());
    }
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        llama_context * lctx,
        bool optimize,
        stream_copy_info sc_info_csa,
        stream_copy_info sc_info_hca,
        stream_copy_info sc_info_lid) :
    kv(kv),
    ctx_raw(std::make_unique<llama_kv_cache_dsv4_raw_context>(kv->get_raw(), lctx, optimize)),
    sc_info {{ std::move(sc_info_csa), std::move(sc_info_hca), std::move(sc_info_lid) }},
    status(ctx_raw->get_status()) {
    bool has_copies = false;

    for (int type = 0; type < llama_kv_cache_dsv4::N_COMP; ++type) {
        ctx_mem[type] = kv->get_comp(type)->init_update(lctx, optimize);

        status     = llama_memory_status_combine(status, ctx_mem[type]->get_status());
        has_copies = has_copies || !sc_info[type].empty();
    }

    // pending copies of compressor state are an update of their own
    status = llama_memory_status_combine(status, has_copies ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE);
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        slot_info_vec_t sinfos_raw_base_write,
        slot_info_vec_t sinfos_raw_swa_write,
        slot_info_vec_t sinfos_raw_swa_read,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_ubatch> ubatches_raw) :
    kv(kv),
    ubatches(std::move(ubatches)) {
    // the blocks of CSA and of the indexer are padded per sequence, HCA commits at most a dummy block
    const bool pad_blocks[] = { true, false, true };

    for (int type = 0; type < llama_kv_cache_dsv4::N_COMP; ++type) {
        plans[type] = dsv4_build_comp_plans(this->ubatches, *kv->get_comp_state(type), pad_blocks[type],
                kv->get_comp(type)->get_size(), kv->get_rs_idx());
    }

    ctx_raw = std::make_unique<llama_kv_cache_dsv4_raw_context>(kv->get_raw(),
            std::move(sinfos_raw_base_write), std::move(sinfos_raw_swa_write), std::move(sinfos_raw_swa_read),
            this->ubatches, std::move(ubatches_raw));

    for (int type = 0; type < llama_kv_cache_dsv4::N_COMP; ++type) {
        llama_kv_cache * kv_comp = kv->get_comp(type);

        ctx_comp[type] = std::make_unique<llama_kv_cache_dsv4_comp_context>(kv_comp,
                dsv4_build_comp_sinfos(this->ubatches, kv_comp->get_n_stream()), this->ubatches);
    }

    status = ctx_raw->get_status();

    // after the plans, which read the pending rollbacks
    kv->update_rs_for_ubatches(this->ubatches);
}

bool llama_kv_cache_dsv4_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_raw->next();
    for (const auto & ctx : ctx_comp) {
        ctx->next();
    }

    return ++i_next < ubatches.size();
}

bool llama_kv_cache_dsv4_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = ctx_raw->apply();

    for (const auto & ctx : ctx_mem) {
        if (ctx) {
            res = ctx->apply() && res;
        }
    }

    // update context: the stream copies that seq_cp() left pending
    if (ubatches.empty()) {
        for (int type = 0; type < llama_kv_cache_dsv4::N_COMP; ++type) {
            kv->get_comp_state(type)->apply_copies(sc_info[type]);
        }
    }

    kv->refill_comp_mirrors();

    return res;
}

const comp_plan & llama_kv_cache_dsv4_context::get_plan(int type) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    static const comp_plan empty;

    return plans[type].empty() ? empty : plans[type][i_next];
}

const comp_plan & llama_kv_cache_dsv4_context::get_plan(int type, const llama_ubatch & ubatch) const {
    if (!reserve_plans) {
        return get_plan(type);
    }

    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    reserve_plan[type] = dsv4_build_reserve_comp_plan(ubatch, *kv->get_comp_state(type), ctx_comp[type]->get_n_kv());

    return reserve_plan[type];
}
