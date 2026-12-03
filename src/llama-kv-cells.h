#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

struct llama_kv_cell_ext {
    // 2D position (M-RoPE)
    llama_pos x = 0;
    llama_pos y = 0;

    // LLAMA_TOKEN_NULL for a cell written from an input embedding
    llama_token tok = LLAMA_TOKEN_NULL;

    // whether this 2D position comes after (ox, oy) in row order
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return y != oy ? y > oy : x > ox;
    }

    void reset() {
        *this = {};
    }
};

// one slice of a ubatch for the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // their cells make up the row list of the slice

    llama_pos p_min = -1; // cells below this position are left out (SWA); -1 keeps all
};

// Bookkeeping of the KV cells: position, extra data, pending shift and set of sequences of each cell.
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    void reset() {
        const size_t n = pos.size();

        pos.assign(n, -1);
        ext.assign(n, {});
        shift.assign(n, 0);
        seq.assign(n, {});

        has_shift = false;
        used.clear();

        for (auto & sp : seq_pos) {
            sp.clear();
        }
        for (auto & bits : seq_bits) {
            std::fill(bits.begin(), bits.end(), 0);
        }
    }

    void reset_shift() {
        has_shift = false;
        std::fill(shift.begin(), shift.end(), 0);
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);

        for (auto & bits : seq_bits) {
            bits.clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] >= -1);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // index of the first used cell, 0 if there is none
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // index after the last used cell, 0 if there is none
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // snapshot of pos, ext and seq of cells [i, i + n), to give back to set()
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        return snapshot(n, [i](uint32_t j) { return i + j; });
    }

    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        return snapshot(idxs.size(), [&](uint32_t j) { return idxs[j]; });
    }

    // puts a snapshot back into cells [i, i + other.size())
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        restore(other, [i](uint32_t j) { return i + j; });
    }

    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        restore(other, [&](uint32_t j) { return idxs[j]; });
    }

    // empties a used cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();
        release(i);
    }

    // the cell must hold seq_id; true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq_id >= 0);
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].any()) {
            return false;
        }

        release(i);

        return true;
    }

    // takes seq_id out of its cells at positions [p0, p1)
    // returns the lowest cell that becomes empty, size() if none does
    uint32_t seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        uint32_t res = size();

        const auto & sp = seq_pos_get(seq_id);

        for (auto it = sp.lower_bound({ p0, 0 }); it != sp.end() && it->first < p1; ) {
            // the entry is erased below
            const uint32_t i = (it++)->second;

            if (seq_rm(i, seq_id)) {
                res = std::min(res, i);
            }
        }

        return res;
    }

    // leaves only seq_id in the cell; true if the cell becomes empty
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());

        if (seq[i].none()) {
            assert(pos[i] == -1);
            return false;
        }

        const bool keep = seq[i].test(seq_id);

        seq_pos_rm(i);
        seq[i].reset();

        if (!keep) {
            release(i);
            return true;
        }

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);

        return false;
    }

    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // (pos, cell) of every cell of the sequence, ordered
    const std::set<std::pair<llama_pos, uint32_t>> & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // Token of the cell of seq_id at the largest position <= p (the highest cell among equal positions),
    // LLAMA_TOKEN_NULL if there is no such cell.
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        const auto & sp = seq_pos_get(seq_id);

        const auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });

        return it == sp.begin() ? LLAMA_TOKEN_NULL : ext[std::prev(it)->second].tok;
    }

    // the cell must be used and must not hold seq_id yet
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // the sequence of a cell that holds exactly one
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        return seq_pos_get(seq_id).size();
    }

    // number of cells of seq_id at positions >= p_min
    uint32_t seq_n_cells(llama_seq_id seq_id, llama_pos p_min) const {
        const auto & sp = seq_pos_get(seq_id);

        return std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
    }

    // For each slice, the cells that hold any of its sequences at a position >= p_min, in cell order.
    // data: [n_per_seq, slices.size()], padded with -1
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        assert(!slices.empty());

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (const auto & slice : slices) {
            int32_t * const end = data + n_per_seq;

            for (uint32_t w = 0; w < n_words; ++w) {
                uint64_t word = 0;
                for (const llama_seq_id seq_id : slice.seq_ids) {
                    if (w < seq_bits[seq_id].size()) {
                        word |= seq_bits[seq_id][w];
                    }
                }

                for (; word != 0; word &= word - 1) {
                    const int32_t i = 64*w + ctz64(word);
                    if (pos[i] >= slice.p_min) {
                        GGML_ASSERT(data < end);
                        *data++ = i;
                    }
                }
            }

            std::fill(data, end, -1);
            data = end;
        }
    }

    // -1 if the sequence has no cells
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        const auto & sp = seq_pos_get(seq_id);

        return sp.empty() ? -1 : sp.begin()->first;
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        const auto & sp = seq_pos_get(seq_id);

        return sp.empty() ? -1 : sp.rbegin()->first;
    }

    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // false for an empty cell
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // the cell must be empty; has_shift is left alone
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());

        ext[i] = p;
    }

    // Moves a used cell by d and records the shift; a cell that ends below 0 is emptied (true).
    bool pos_add(uint32_t i, llama_pos d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] >= 0) {
            seq_pos_add(i);
            return false;
        }

        // ext keeps its value here, unlike in the other ways a cell is emptied
        seq[i].reset();
        pos[i]   = -1;
        shift[i] = 0;
        used.erase(i);

        return true;
    }

    // divides the position of a used cell by d and records the shift
    void pos_div(uint32_t i, int d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        const llama_pos p_new = pos[i]/d;

        shift[i] += pos[i] - p_new;
        pos[i]    = p_new;

        seq_pos_add(i);

        has_shift = true;
    }

private:
    bool has_shift = false;

    // cells with pos != -1 (a used cell may have no sequence for a moment)
    std::set<uint32_t> used;

    std::vector<llama_pos> pos;

    std::vector<llama_kv_cell_ext> ext;

    // position changes since the last reset_shift(), which a K-shift applies to the data in one go
    std::vector<llama_pos> shift;

    std::vector<seq_set_t> seq;

    // The cell is part of the key: a sequence can hold one position in several cells (rm + add reuse, image embeddings).
    std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];

    // bit i of seq_bits[s]: cell i holds sequence s. Sized on the first cell of s, so snapshots never allocate it.
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    // a snapshot fills pos, ext and seq only
    template <typename F>
    llama_kv_cells snapshot(uint32_t n, F && idx_of) const {
        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t idx = idx_of(j);

            assert(shift[idx] == 0);

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];
        }

        return res;
    }

    template <typename F>
    void restore(const llama_kv_cells & other, F && idx_of) {
        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const uint32_t idx = idx_of(j);

            assert(shift[idx] == 0);

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
                used.insert(idx);
            } else {
                used.erase(idx);
            }
        }
    }

    // empties a cell whose sequences are already taken out
    void release(uint32_t i) {
        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i);
    }

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        [[maybe_unused]] const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    void seq_pos_inc(llama_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // take cell i out of / put it into the indexes of all its sequences
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
