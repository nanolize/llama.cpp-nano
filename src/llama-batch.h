#pragma once

#include "llama.h"

#include "llama-arch.h"
#include "llama-cparams.h"

#include <array>
#include <bitset>
#include <memory>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Aggregate: other sources initialize it positionally, so the member order is part of the interface.
struct llama_ubatch {
    bool equal_seqs() const { return b_equal_seqs != 0; }

    // M-RoPE: section 0 is the sequential position, 1 and 2 are y and x in the image
    bool is_pos_2d() const { return n_pos >= 3; }

    // type picks token or embd per row
    bool is_mixed() const { return type != nullptr; }

    uint32_t b_equal_seqs; // boolean, 32 bits wide for alignment

    uint32_t n_tokens;     // n_seq_tokens * n_seqs
    uint32_t n_seq_tokens; // tokens per sequence set
    uint32_t n_seqs;       // sequence sets
    uint32_t n_seqs_unq;   // unique sequence ids
    uint32_t n_pos;        // positions per token

    llama_token  *  token;          // [n_tokens]
    float        *  embd;           // [n_embd, n_tokens]
    float        *  embd_state;     // [n_embd_state, n_tokens] hidden state of a previous stage (MTP)
    int32_t      *  embd_row;       // [n_tokens] row of ctx_other's layer input device buffer
    llama_pos    *  pos;            // [n_tokens*n_pos], section-major
    int32_t      *  n_seq_id;       // [n_tokens]
    llama_seq_id ** seq_id;         // [n_tokens]
    llama_seq_id *  seq_id_unq;     // [n_seqs_unq]
    int32_t      *  seq_idx;        // [LLAMA_MAX_SEQ] index of a sequence id in seq_id_unq, -1 if absent
    int8_t       *  output;         // [n_tokens]
    int8_t       *  type;           // [n_tokens] mixed ubatch only: 0 token, 1 embd
    int32_t      *  decision_order; // [n_tokens] or nullptr
    int32_t      *  decision_group; // [n_tokens] or nullptr

    struct data_t {
        std::vector<llama_token>    token;
        std::vector<float>          embd;
        std::vector<float>          embd_state;
        std::vector<int32_t>        embd_row;
        std::vector<int32_t>        embd_state_row; // row of ctx_state_src's h_nextn device buffer, empty if none
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id *> seq_id; // into seq_id_data
        std::vector<llama_seq_id>   seq_id_unq;
        std::vector<int32_t>        seq_idx;
        std::vector<int8_t>         output;
        std::vector<int8_t>         type;
        std::vector<int32_t>        batch_idxs; // index in the input batch of each token
        std::vector<int32_t>        decision_order;
        std::vector<int32_t>        decision_group;

        std::vector<llama_seq_id> seq_id_data;
    };

    // owner of the arrays above when set, otherwise they are not owned
    std::shared_ptr<data_t> data;
};

#define ASSERT_EMBD_OR_TOKEN(ubatch) GGML_ASSERT(!(ubatch).is_mixed() && "mixed token/embd ubatch is not supported here")

struct llama_hparams;

// width of an embd row of a batch
size_t llama_batch_ext_select_n_embd_inp(llama_context_type ctx_type, llm_arch arch, const llama_hparams & hparams);

// width of a state row of a batch, 0 when the context takes no state
size_t llama_batch_ext_select_n_embd_state(llama_context_type ctx_type, const llama_hparams & hparams);

struct llama_batch_ext {
    const size_t n_tokens_max;
    const size_t n_embd_inp;      // decoder embd row width
    const size_t n_embd_inp_enc;  // encoder embd row width
    const size_t n_embd_state;    // 0 if the context takes no state
    const llama_seq_id n_seq_max;
    llama_memory_i * mem;         // source of the positions already stored
    const llama_token n_vocab;
    const size_t n_pos_per_embd;

    // embd row width of this batch (n_embd_inp or n_embd_inp_enc), 0 until the first embedding is set
    size_t n_embd = 0;

    struct token {
        llama_token  id = LLAMA_TOKEN_NULL;
        bool         has_embd = false;
        size_t       embd_off = 0;  // offset in embd
        bool         has_state = false;
        size_t       state_off = 0; // offset in state
        int32_t      embd_row = -1;  // -1 if none
        int32_t      state_row = -1; // -1 if none
        bool         output = false;
        int32_t      decision_order = 0;
        int32_t      decision_group = 0;
        std::unordered_set<llama_seq_id> seq_ids;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos = {0, 0, 0, 0};
    };
    std::vector<token> tokens;
    std::vector<float> embd;
    std::vector<float> state;

    llama_batch_ext(llama_context * ctx);

    llama_batch_ext(
            size_t n_tokens_max,
            size_t n_embd_inp,
            size_t n_embd_inp_enc,
            llama_seq_id n_seq_max,
            llama_memory_i * mem,
            llama_token n_vocab,
            size_t n_pos_per_embd);

    void clear();

    // returns the index of the new entry, -1 when the batch is full, -3 for an invalid sequence id
    // the position is not set
    int32_t add_token(llama_seq_id seq_id);

    bool add_seq(int32_t idx, llama_seq_id seq_id);
    bool set_token_id(int32_t idx, llama_token id);
    bool set_token_embd(int32_t idx, llama_embd embd_in);
    bool set_token_state(int32_t idx, llama_embd state_in);
    bool set_token_embd_row(int32_t idx, int32_t row);
    bool set_token_state_row(int32_t idx, int32_t row);
    bool set_token_pos(int32_t idx, const llama_pos * pos_in);
    bool set_output(int32_t idx, bool output_last);
    bool set_decision_order(int32_t idx, int32_t order);
    bool set_decision_group(int32_t idx, int32_t group);
};

// validates a batch and splits it into ubatches
class llama_batch_allocr {
public:
    llama_batch_allocr(uint32_t n_pos_per_embd, bool allow_mixed = false);

    bool init(
            const llama_batch_ext & batch_inp,
            const llama_vocab & vocab,
            bool output_all);

    const llama_batch & get_batch() const;

    uint32_t get_n_tokens()  const;
    uint32_t get_n_outputs() const;
    uint32_t get_n_used()    const;

    // batch indices of the outputs, in the order the ubatches took them
    std::vector<int32_t> & get_out_ids();

    // of the input batch, -1 for a sequence that is not in it
    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // to call before a batch is split (again)
    void split_reset();

    // each split returns n_tokens == 0 once the batch is consumed

    // up to n_ubatch tokens in batch order
    llama_ubatch split_simple(uint32_t n_ubatch);

    // sequence sets of equal length; sequential: only increasing sequence ids
    // n_keep_tail: the last n_keep_tail tokens of a sequence are never split across ubatches
    llama_ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail);

    // a single sequence set
    llama_ubatch split_seq(uint32_t n_ubatch);

    // a token ubatch of n_seqs sequences 0..n_seqs-1 for the caller to fill
    llama_ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

private:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    void clear();

    // first token no ubatch has taken, get_n_tokens() if none
    uint32_t first_unused() const;
    void take(std::vector<int32_t> & idxs, int32_t idx);

    llama_ubatch ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs, bool equal_seqs);

    void ubatch_print(const llama_ubatch & ubatch, int debug);

    llama_batch batch;

    const llama_vocab * vocab;

    const uint32_t n_pos_per_embd;
    const bool allow_mixed;

    uint32_t n_embd;
    uint32_t n_embd_state;
    uint32_t n_seq_max;
    uint32_t n_outputs;

    // storage of batch, with what llama_batch has no member for
    std::vector<llama_token>    token_vec;
    std::vector<float>          embd_vec;
    std::vector<int8_t>         is_embd_vec; // mixed batch only
    std::vector<float>          state_vec;
    std::vector<int32_t>        embd_row_vec;
    std::vector<int32_t>        state_row_vec;
    std::vector<llama_seq_id>   seq_id_data;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_id_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;
    std::vector<int32_t>        decision_order; // empty if no entry has one
    std::vector<int32_t>        decision_group; // empty if no entry has one

    bool has_cpl = false;

    std::vector<std::set<llama_pos>> seq_pos; // [seq] positions in the batch
    std::vector<std::vector<bool>>   seq_cpl; // [s0][s1] a token of s0 has s1 as its first sequence

    std::vector<seq_set_t> seq_set; // [token]
    std::unordered_map<seq_set_t, std::vector<int32_t>> seq_set_map; // tokens of each sequence set

    std::vector<int32_t> out_ids;

    uint32_t n_used;
    std::vector<bool> used; // [token] taken by a ubatch

    int debug; // env LLAMA_BATCH_DEBUG
};

// a llama_batch_ext filled from a llama_batch
struct llama_batch_compat {
    llama_batch_ext * batch_ext;

    // n_embd_row: embd row width of batch_inp, 0 for the decoder width
    llama_batch_compat(llama_context * ctx, const llama_batch & batch_inp, size_t n_embd_row = 0);
    ~llama_batch_compat();

    static void init(llama_batch_ext & batch_ext, const llama_batch & batch_inp, size_t n_embd_row = 0);
};
