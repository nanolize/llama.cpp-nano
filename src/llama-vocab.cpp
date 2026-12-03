#include "llama-vocab.h"

#include "ggml.h"
#include "gguf.h"
#include "llama-impl.h"
#include "llama-model-loader.h"
#include "unicode.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>

#define PRE(name) LLAMA_VOCAB_PRE_TYPE_##name

namespace {

const std::string META_SPACE = "\xE2\x96\x81"; // U+2581, the escaped space

// U+E000 suffix of the hybriddna k-mer tokens in token_to_id: keeps them apart from equal BPE tokens
static const std::string DNA_MARKER = "\xEE\x80\x80";

enum special_token {
    TK_BOS, TK_EOS, TK_EOT, TK_EOM, TK_UNK, TK_SEP, TK_PAD, TK_MASK,
    TK_FIM_PRE, TK_FIM_SUF, TK_FIM_MID, TK_FIM_PAD, TK_FIM_REP, TK_FIM_SEP,
    N_SPECIAL,
};

static const char * const SPECIAL_NAMES[N_SPECIAL] = {
    "BOS", "EOS", "EOT", "EOM", "UNK", "SEP", "PAD", "MASK", "FIM PRE", "FIM SUF", "FIM MID", "FIM PAD", "FIM REP", "FIM SEP",
};

// the first N_SPECIAL keys are in special_token order, the deprecated ones after them alias TK_FIM_PRE, _SUF and _MID
static const llm_kv SPECIAL_KEYS[] = {
    LLM_KV_TOKENIZER_BOS_ID,     LLM_KV_TOKENIZER_EOS_ID,     LLM_KV_TOKENIZER_EOT_ID,     LLM_KV_TOKENIZER_EOM_ID,
    LLM_KV_TOKENIZER_UNK_ID,     LLM_KV_TOKENIZER_SEP_ID,     LLM_KV_TOKENIZER_PAD_ID,     LLM_KV_TOKENIZER_MASK_ID,
    LLM_KV_TOKENIZER_FIM_PRE_ID, LLM_KV_TOKENIZER_FIM_SUF_ID, LLM_KV_TOKENIZER_FIM_MID_ID, LLM_KV_TOKENIZER_FIM_PAD_ID,
    LLM_KV_TOKENIZER_FIM_REP_ID, LLM_KV_TOKENIZER_FIM_SEP_ID,
    LLM_KV_TOKENIZER_PREFIX_ID,  LLM_KV_TOKENIZER_SUFFIX_ID,  LLM_KV_TOKENIZER_MIDDLE_ID,
};

struct vocab_model {
    const char *          name;
    enum llama_vocab_type type;
    llama_token           bos, eos, unk, sep, pad, mask; // defaults, LLAMA_TOKEN_NULL = none
};

static const vocab_model VOCAB_MODELS[] = {
    { "no_vocab",   LLAMA_VOCAB_TYPE_NONE,   -1,  -1, -1,  -1,  -1, -1  },
    { "none",       LLAMA_VOCAB_TYPE_NONE,   -1,  -1, -1,  -1,  -1, -1  },
    { "llama",      LLAMA_VOCAB_TYPE_SPM,    1,   2,  0,   -1,  -1, -1  },
    { "bert",       LLAMA_VOCAB_TYPE_WPM,    101, -1, 100, 102, 0,  103 },
    { "gpt2",       LLAMA_VOCAB_TYPE_BPE,    11,  11, -1,  -1,  -1, -1  },
    { "hybriddna",  LLAMA_VOCAB_TYPE_BPE,    11,  11, -1,  -1,  -1, -1  },
    { "whitespace", LLAMA_VOCAB_TYPE_BPE,    11,  11, -1,  -1,  -1, -1  },
    { "gemma4",     LLAMA_VOCAB_TYPE_BPE,    -1,  -1, -1,  -1,  -1, -1  },
    { "t5",         LLAMA_VOCAB_TYPE_UGM,    -1,  1,  2,   -1,  0,  -1  },
    { "rwkv",       LLAMA_VOCAB_TYPE_RWKV,   -1,  -1, -1,  -1,  -1, -1  },
    { "test",       LLAMA_VOCAB_TYPE_TEST,   -1,  -1, -1,  -1,  -1, -1  },
    { "plamo2",     LLAMA_VOCAB_TYPE_PLAMO2, 1,   2,  0,   -1,  3,  -1  },
    { "plamo3",     LLAMA_VOCAB_TYPE_PLAMO3, 1,   2,  0,   -1,  3,  -1  },
};

enum pre_flag {
    RAW_SPACES    = 1,   // clean_spaces off
    IGNORE_MERGES = 2,
    ADD_BOS       = 4,
    ADD_SEP       = 8,
    ESCAPE_WS     = 16,
    NO_BOS_ID     = 32,  // no default BOS token
    META_ALWAYS   = 64,
    KEEP_CASE     = 128,
};

struct pre_tokenizer {
    std::vector<const char *> names; // values of tokenizer.ggml.pre
    llama_vocab_pre_type      type;
    int                       flags;
};

static const pre_tokenizer PRE_TOKENIZERS[] = {
    { { "default" },                                   PRE(DEFAULT),           0 },
    { { "flint" },                                     PRE(FLINT),             RAW_SPACES },
    { { "minicpm5" },                                  PRE(MINICPM5),          RAW_SPACES | IGNORE_MERGES },
    { { "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano" },
                                                       PRE(LLAMA3),            IGNORE_MERGES | ADD_BOS },
    { { "lfm2" },                                      PRE(LLAMA3),            RAW_SPACES | IGNORE_MERGES | ADD_BOS },
    { { "deepseek-llm" },                              PRE(DEEPSEEK_LLM),      RAW_SPACES },
    { { "deepseek-coder" },                            PRE(DEEPSEEK_CODER),    RAW_SPACES },
    { { "deepseek-v3" },                               PRE(DEEPSEEK3_LLM),     RAW_SPACES },
    { { "spark2_5" },                                  PRE(SPARK2_5),          RAW_SPACES },
    { { "youtu" },                                     PRE(YOUTU),             RAW_SPACES | IGNORE_MERGES },
    { { "falcon" },                                    PRE(FALCON),            0 },
    { { "mpt" },                                       PRE(MPT),               0 },
    { { "starcoder" },                                 PRE(STARCODER),         0 },
    { { "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum", "modern-bert" },
                                                       PRE(GPT2),              0 },
    { { "jina-v1-en", "jina-v2-code", "roberta-bpe" }, PRE(GPT2),              ADD_SEP },
    { { "exaone4" },                                   PRE(GPT2),              RAW_SPACES },
    { { "jais-2" },                                    PRE(JAIS2),             0 },
    { { "gemma4", "granite-embed-multi-311m" },        PRE(GEMMA4),            RAW_SPACES | ESCAPE_WS },
    { { "mmbert" },                                    PRE(MMBERT),            ESCAPE_WS | META_ALWAYS },
    { { "sarvam-moe" },                                PRE(SARVAM_MOE),        RAW_SPACES | ESCAPE_WS },
    { { "domyn-small" },                               PRE(DOMYN_SMALL),       ESCAPE_WS },
    { { "whitespace" },                                PRE(WHITESPACE),        KEEP_CASE },
    { { "refact" },                                    PRE(REFACT),            0 },
    { { "command-r" },                                 PRE(COMMAND_R),         RAW_SPACES },
    { { "qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge" },
                                                       PRE(QWEN2),             RAW_SPACES },
    { { "megrez" },                                    PRE(QWEN2),             0 },
    { { "raon" },                                      PRE(RAON),              RAW_SPACES },
    { { "qwen35" },                                    PRE(QWEN35),            RAW_SPACES },
    { { "stablelm2" },                                 PRE(STABLELM2),         0 },
    { { "olmo" },                                      PRE(OLMO),              0 },
    { { "dbrx" },                                      PRE(DBRX),              RAW_SPACES },
    { { "smaug-bpe" },                                 PRE(SMAUG),             0 },
    { { "poro-chat" },                                 PRE(PORO),              RAW_SPACES },
    { { "chatglm-bpe" },                               PRE(CHATGLM4),          RAW_SPACES | NO_BOS_ID },
    { { "glm4", "glm5" },                              PRE(CHATGLM4),          RAW_SPACES | NO_BOS_ID | IGNORE_MERGES },
    { { "viking" },                                    PRE(VIKING),            RAW_SPACES },
    { { "jais" },                                      PRE(JAIS),              0 },
    { { "tekken", "pixtral" },                         PRE(TEKKEN),            RAW_SPACES | IGNORE_MERGES | ADD_BOS },
    { { "tekken-num3" },                               PRE(TEKKEN_NUM3),       RAW_SPACES | IGNORE_MERGES | ADD_BOS },
    { { "smollm" },                                    PRE(SMOLLM),            RAW_SPACES },
    { { "codeshell" },                                 PRE(CODESHELL),         0 },
    { { "bloom" },                                     PRE(BLOOM),             0 },
    { { "gpt3-finnish" },                              PRE(GPT3_FINNISH),      0 },
    { { "exaone" },                                    PRE(EXAONE),            0 },
    { { "exaone-moe" },                                PRE(EXAONE_MOE),        0 },
    { { "chameleon" },                                 PRE(CHAMELEON),         RAW_SPACES | ADD_BOS },
    { { "minerva-7b" },                                PRE(MINERVA),           0 },
    { { "gpt-4o", "llama4", "kanana2", "talkie" },     PRE(GPT4O),             RAW_SPACES },
    { { "inkling2" },                                  PRE(GPT4O),             RAW_SPACES | NO_BOS_ID | IGNORE_MERGES },
    { { "granite-embed-multi-97m" },                   PRE(GRANITE_EMB_MULTI), RAW_SPACES | IGNORE_MERGES },
    { { "tiny_aya", "cohere2moe" },                    PRE(TINY_AYA),          RAW_SPACES },
    { { "superbpe" },                                  PRE(SUPERBPE),          RAW_SPACES },
    { { "trillion" },                                  PRE(TRILLION),          RAW_SPACES },
    { { "granite-docling" },                           PRE(GRANITE_DOCLING),   RAW_SPACES },
    { { "bailingmoe", "bailingmoe2", "llada-moe" },    PRE(BAILINGMOE),        RAW_SPACES },
    { { "seed-coder" },                                PRE(SEED_CODER),        RAW_SPACES },
    { { "hunyuan" },                                   PRE(HUNYUAN),           RAW_SPACES },
    { { "hunyuan-dense" },                             PRE(HUNYUAN_DENSE),     RAW_SPACES },
    { { "hy_v4" },                                     PRE(HY_V4),             RAW_SPACES },
    { { "joyai-llm" },                                 PRE(JOYAI_LLM),         RAW_SPACES },
    { { "kimi-k2" },                                   PRE(KIMI_K2),           RAW_SPACES },
    { { "ufakzeka" },                                  PRE(UFAKZEKA),          RAW_SPACES },
    { { "grok-2" },                                    PRE(GROK_2),            RAW_SPACES },
    { { "afmoe" },                                     PRE(AFMOE),             RAW_SPACES },
    { { "laguna" },                                    PRE(LAGUNA),            RAW_SPACES },
    { { "minimax-m2" },                                PRE(MINIMAX_M2),        RAW_SPACES },
    { { "solar-open" },                                PRE(SOLAR_OPEN),        RAW_SPACES },
    { { "mellum2" },                                   PRE(MELLUM2),           RAW_SPACES },
    { { "k2-horizon" },                                PRE(K2_HORIZON),        RAW_SPACES },
    { { "nemotron-3.5-embed" },                        PRE(NEMOTRON_3_5_EMBD), IGNORE_MERGES | ADD_BOS },
    { { "soprano" },                                   PRE(SOPRANO),           0 },
    { { "zonos3" },                                    PRE(ZONOS3),            RAW_SPACES },
};

// Pieces of the pre-tokenizer regular expressions. unicode_regex_split() recognises some whole
// expressions by their text, so what these compose to is fixed.
#define RX_APOS      "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
#define RX_GPT2      "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)"
#define RX_LEAD      "[^\\r\\n\\p{L}\\p{N}]?"
#define RX_OTHER     "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
#define RX_OTHER_S   "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
#define RX_SPACE     "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
#define RX_LINES     "[^\\n]+|[\\n]+"
#define RX_NUM3      "\\p{N}{1,3}"
#define RX_NUM3_TAIL "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"
#define RX_CJK       "一-龥぀-ゟ゠-ヿ"
#define RX_CJK_KR    "[一-龥ࠀ-一가-퟿]+"
#define RX_UPPER     "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]"
#define RX_LOWER     "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]"
#define RX_NOT_LOWER "((?=[\\p{L}\\p{M}])([^a-z]))"
#define RX_NOT_UPPER "((?=[\\p{L}\\p{M}])([^A-Z]))"
#define RX_PUNCT_WORD "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
#define RX_RAON_WORD "(?:(?:(?![" RX_CJK "])\\p{L})\\p{M}*)+"
#define RX_SENTENCE  " ?[^(\\s|.,!?…。，、।۔،)]+"
// a word as upper case letters then lower case ones, with `tail` after either form
#define RX_CASED(up, lo, tail) RX_LEAD up "*" lo "+" tail "|" RX_LEAD up "+" lo "*" tail
#define RX_WORDS(number) RX_APOS "|" RX_LEAD "\\p{L}+|" number RX_OTHER RX_SPACE

static std::vector<std::string> bpe_regexes(llama_vocab_pre_type pre) {
    switch (pre) {
        case PRE(FLINT):
            return { RX_NUM3, "[" RX_CJK "]+",
                     RX_CASED(RX_UPPER, RX_LOWER, RX_APOS "?") "| ?[\\p{P}\\p{S}]+[\\r\\n]*" RX_SPACE };
        case PRE(LLAMA3):
        case PRE(DBRX):
        case PRE(SMAUG):
        case PRE(CHATGLM4):
            return { RX_WORDS(RX_NUM3) };
        case PRE(JAIS2):
            return { RX_APOS "|" RX_LEAD "\\p{L}+|" RX_NUM3 RX_OTHER "|\\s*[\\r\\n]+|\\s{512}(?!\\S)|\\s{256}(?!\\S)|\\s{128}(?!\\S)"
                     "|\\s{64}(?!\\S)|\\s{32}(?!\\S)|\\s{16}(?!\\S)|\\s{8}(?!\\S)|\\s{4}(?!\\S)|\\s{1,2}(?!\\S)|\\s{1}" };
        case PRE(DEEPSEEK_LLM):
            return { "[\r\n]", "\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+", "\\s?[!-/:-~！-／：-～‘-‟　-。]+", "\\s+$", RX_CJK_KR, "\\p{N}+" };
        case PRE(DEEPSEEK_CODER):
            return { "[\r\n]", "\\s?\\p{L}+", "\\s?\\p{P}+", RX_CJK_KR, "\\p{N}" };
        case PRE(DEEPSEEK3_LLM):
        case PRE(HUNYUAN_DENSE):
        case PRE(JOYAI_LLM):
        case PRE(HY_V4):
            return { RX_NUM3, "[" RX_CJK "]+",
                     RX_PUNCT_WORD "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+" };
        case PRE(SPARK2_5):
            return { RX_NUM3, "[" RX_CJK "]+",
                     RX_PUNCT_WORD "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+", "\\p{N}" };
        case PRE(AFMOE):
            return { "\\p{AFMoE_digits}", "[一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ]+",
                     RX_PUNCT_WORD "[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*" RX_SPACE };
        case PRE(YOUTU):
            return { "[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[" RX_CJK "]+",
                     RX_CASED(RX_UPPER, RX_LOWER, RX_APOS "?") "|\\p{N}" RX_OTHER_S RX_SPACE };
        case PRE(FALCON):
            return { "[\\p{P}\\$\\+<=>\\^~\\|`]+", RX_GPT2, "[0-9][0-9][0-9]" };
        case PRE(STARCODER):
        case PRE(REFACT):
        case PRE(COMMAND_R):
        case PRE(SMOLLM):
        case PRE(CODESHELL):
        case PRE(EXAONE):
        case PRE(MINERVA):
        case PRE(MELLUM2):
            return { "\\p{N}", RX_GPT2 };
        case PRE(GPT2):
        case PRE(MPT):
        case PRE(OLMO):
        case PRE(JAIS):
        case PRE(TRILLION):
        case PRE(GRANITE_DOCLING):
            return { RX_GPT2 };
        case PRE(STABLELM2):
        case PRE(QWEN2):
        case PRE(HUNYUAN):
        case PRE(SOLAR_OPEN):
        case PRE(GROK_2):
            return { RX_WORDS("\\p{N}") };
        case PRE(LAGUNA):
            return { RX_LINES, RX_WORDS("\\p{N}") };
        case PRE(MINICPM5):
            return { RX_NUM3, RX_WORDS("\\p{N}+") };
        case PRE(RAON):
            return { " ?[" RX_CJK "]+| ?" RX_RAON_WORD "(?: " RX_RAON_WORD ")*|" RX_NUM3_TAIL RX_OTHER_S RX_SPACE };
        case PRE(QWEN35):
            return { RX_APOS "|" RX_LEAD "[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" RX_SPACE };
        case PRE(PORO):
        case PRE(BLOOM):
        case PRE(GPT3_FINNISH):
            return { RX_SENTENCE };
        case PRE(VIKING):
            return { RX_SENTENCE, "\\p{N}" };
        case PRE(TEKKEN):
        case PRE(NEMOTRON_3_5_EMBD):
            return { RX_CASED(RX_NOT_LOWER, RX_NOT_UPPER, "") "|\\p{N}" RX_OTHER_S RX_SPACE };
        case PRE(TEKKEN_NUM3):
            return { RX_CASED(RX_NOT_LOWER, RX_NOT_UPPER, "") "|" RX_NUM3_TAIL "|\\p{N}{1,2}" RX_OTHER_S RX_SPACE };
        case PRE(CHAMELEON):
            return { "<sentinel:[0-9]+>", "(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z", "([\\t\\n]|    |  )", "\\p{N}",
                     "[\\p{P}!-/:-@\\[-`{-~]", RX_GPT2 };
        case PRE(GPT4O):
        case PRE(MINIMAX_M2):
        case PRE(GRANITE_EMB_MULTI):
            return { RX_CASED(RX_NOT_LOWER, RX_NOT_UPPER, RX_APOS "?") "|" RX_NUM3 RX_OTHER_S RX_SPACE };
        case PRE(TINY_AYA):
            return { "\\d{1,3}(?=(?:\\d{3})*\\b)",
                     RX_CASED(RX_UPPER, RX_LOWER, RX_APOS "?") "|" RX_NUM3 RX_OTHER_S RX_SPACE };
        case PRE(KIMI_K2):
            return { "\\p{Han}+" };
        case PRE(SUPERBPE):
            return { "\\p{N}+", "(?=(\\d{3})+(?!\\d))" };
        case PRE(BAILINGMOE):
            return { "'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|" RX_LEAD "\\p{L}+|\\p{N}" RX_OTHER "|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+" };
        case PRE(SEED_CODER):
            return { RX_APOS "|" RX_LEAD "\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\\r\\n]+" RX_SPACE };
        case PRE(UFAKZEKA):
            return { RX_LEAD "\\p{L}+|\\p{N}" RX_OTHER RX_SPACE };
        case PRE(EXAONE_MOE):
            return { RX_APOS "|" RX_LEAD "(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?"
                     "|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+" };
        case PRE(GEMMA4):
        case PRE(SARVAM_MOE):
        case PRE(DOMYN_SMALL):
        case PRE(MMBERT):
            return { RX_LINES };
        case PRE(K2_HORIZON):
            return { RX_APOS "|" RX_LEAD "(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|" RX_NUM3 RX_OTHER RX_SPACE };
        case PRE(SOPRANO):
            return { "\\p{N}", "\\s+|[\\p{L}\\p{N}_]+|[^\\p{L}\\p{N}_\\s]+" };
        case PRE(ZONOS3):
            return { RX_NUM3 "| ?[^\\s\\p{L}\\p{N}]{2,}[\\r\\n/]*| +(?!\\S)" };
        case PRE(WHITESPACE):
            return { "\\S+" };
        default:
            return { "[\\p{P}\\$\\+<=>\\^~\\|]+", RX_GPT2, "\\p{N}+", "[0-9][0-9][0-9]" };
    }
}

// false for the SPM-style BPE vocabularies, whose tokens are raw UTF-8 instead of GPT-2 byte encoded
static bool bpe_byte_encoded(llama_vocab_pre_type pre) {
    switch (pre) {
        case PRE(GEMMA4):
        case PRE(SARVAM_MOE):
        case PRE(DOMYN_SMALL):
        case PRE(MMBERT):
        case PRE(SOPRANO):
        case PRE(WHITESPACE):
            return false;
        default:
            return true;
    }
}

// Token texts that name a special token when the metadata does not: the first vocabulary entry found wins.
struct special_texts {
    special_token             slot;
    std::vector<const char *> texts;
};

static const special_texts SPECIAL_TEXTS[] = {
    { TK_EOT,     { "<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>",
                    "[EOT]", "<｜end▁of▁sentence｜>", "<end_of_utterance>" } },
    { TK_EOM,     { "<|eom_id|>" } },
    { TK_FIM_PRE, { "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "\xE2\x96\x81<PRE>",
                    "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>" } },
    { TK_FIM_SUF, { "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "\xE2\x96\x81<SUF>",
                    "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>" } },
    { TK_FIM_MID, { "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "\xE2\x96\x81<MID>",
                    "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>" } },
    { TK_FIM_PAD, { "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]" } },
    { TK_FIM_REP, { "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>" } },
    { TK_FIM_SEP, { "<|file_sep|>", "<|plamo:file_separator|>" } },
};

static const std::vector<const char *> EOG_TEXTS = {
    "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>",
    "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>",
    "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>",
};

static const std::vector<const char *> ALWAYS_RENDERED_TEXTS = { "<|channel|>", "<|message|>", "<|start|>", "<|constrain|>" };

static bool one_of(const std::string & text, const std::vector<const char *> & texts) {
    return std::any_of(texts.begin(), texts.end(), [&](const char * t) { return text == t; });
}

static bool contains_any(const std::string & text, const std::vector<const char *> & parts) {
    return std::any_of(parts.begin(), parts.end(), [&](const char * p) { return text.find(p) != std::string::npos; });
}

static bool starts_with_meta_space(const std::string & text) {
    return text.compare(0, META_SPACE.size(), META_SPACE) == 0;
}

static std::string hex_byte_token(uint8_t byte) {
    return format("<0x%02X>", byte);
}

// value of a "<0xHH>" token text, -1 for any other text
static int parse_hex_byte_token(const std::string & text) {
    if (text.size() != 6 || text.compare(0, 3, "<0x") != 0 || text[5] != '>' ||
        !isxdigit((unsigned char) text[3]) || !isxdigit((unsigned char) text[4])) {
        return -1;
    }
    return std::stoi(text.substr(3, 2), nullptr, 16);
}

// RWKV token texts escape arbitrary bytes: \t \n \r \xHH (lower case hex), any other \c is c
static std::string unescape_rwkv_token(const std::string & escaped) {
    std::string out;
    out.reserve(escaped.size());
    int hex_left = 0;
    uint8_t hex = 0;
    bool escape = false;
    for (const char c : escaped) {
        if (hex_left > 0) {
            hex = (hex << 4) + (c >= 'a' ? c - 'a' + 10 : c - '0');
            if (--hex_left == 0) {
                out += (char) hex;
                hex = 0;
            }
        } else if (escape) {
            escape = false;
            switch (c) {
                case 't': out += '\t'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 'x': hex_left = 2; break;
                default:  out += c;
            }
        } else if (c == '\\') {
            escape = true;
        } else {
            out += c;
        }
    }
    return out;
}

// GPT-2 byte encoded token text back to bytes
static std::string decode_bpe_text(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (const uint32_t cpt : unicode_cpts_from_utf8(text)) {
        try {
            out += (char) unicode_cpt_to_byte(cpt);
        } catch (const std::out_of_range &) {
            out += "[UNK_BYTE_0x";
            for (const char c : unicode_cpt_to_utf8(cpt)) {
                out += format("%02x", (uint8_t) c);
            }
            out += text + "]";
        }
    }
    return out;
}

static bool is_wpm_cjk(uint32_t cpt) {
    // 0x2B920 instead of 0x2B820 is what the HF tokenizer has
    static const uint32_t ranges[][2] = {
        { 0x4E00, 0x9FFF },   { 0x3400, 0x4DBF },   { 0x20000, 0x2A6DF }, { 0x2A700, 0x2B73F },
        { 0x2B740, 0x2B81F }, { 0x2B920, 0x2CEAF }, { 0xF900, 0xFAFF },   { 0x2F800, 0x2FA1F },
    };
    for (const auto & r : ranges) {
        if (cpt >= r[0] && cpt <= r[1]) {
            return true;
        }
    }
    return false;
}

// WordPiece pre-tokenization: normalized words, with punctuation and CJK characters as words of their own
static std::vector<std::string> wpm_words(const std::string & text, const llama_vocab::normalizer_options & opts) {
    std::vector<uint32_t> cpts = unicode_cpts_from_utf8(text);
    if (opts.strip_accents) {
        cpts = unicode_cpts_normalize_nfd(cpts);
    }
    std::vector<std::string> words(1);
    const auto end_word = [&] {
        if (!words.back().empty()) {
            words.emplace_back();
        }
    };
    for (const uint32_t cpt : cpts) {
        const auto flags = unicode_cpt_flags_from_cpt(cpt);
        if (flags.is_whitespace) {
            end_word();
            continue;
        }
        assert(!flags.is_separator);
        if (cpt == 0 || cpt == 0xFFFD || flags.is_control || (opts.strip_accents && flags.is_accent_mark)) {
            continue;
        }
        const std::string s = unicode_cpt_to_utf8(opts.lowercase ? unicode_tolower(cpt) : cpt);
        if (flags.is_punctuation || (cpt < 0x7F && flags.is_symbol) || is_wpm_cjk(cpt)) {
            end_word();
            words.back() = s;
            words.emplace_back();
        } else {
            words.back() += s;
        }
    }
    if (words.back().empty()) {
        words.pop_back();
    }
    return words;
}

// Byte trie. Node 0 is the root; a negative node is "no such path".
struct byte_trie {
    std::unordered_map<uint64_t, int32_t> edges;                        // node << 8 | byte -> child node
    std::vector<llama_token>              values = { LLAMA_TOKEN_NULL }; // by node, LLAMA_TOKEN_NULL where no key ends

    void insert(const std::string & key, llama_token value) {
        int32_t node = 0;
        for (const unsigned char c : key) {
            const auto res = edges.try_emplace((uint64_t) node << 8 | c, (int32_t) values.size());
            if (res.second) {
                values.push_back(LLAMA_TOKEN_NULL);
            }
            node = res.first->second;
        }
        values[node] = value;
    }

    int32_t step(int32_t node, unsigned char c) const {
        const auto it = edges.find((uint64_t) node << 8 | c);
        return it == edges.end() ? -1 : it->second;
    }
};

// A piece of the text being merged; n == 0 once it was merged into its left neighbour.
struct symbol {
    int          prev, next; // -1 = none
    const char * text;
    size_t       n;
};

struct bigram {
    double prio; // higher merges first, ties leftmost first
    int    left, right;
    size_t size; // bytes of both symbols when queued, to detect stale entries

    bool operator<(const bigram & o) const {
        return prio < o.prio || (prio == o.prio && left > o.left);
    }
};

// buffers reused across the words of one tokenize call
struct merge_scratch {
    std::vector<symbol> syms;
    std::vector<bigram> heap;
    std::string         key;
};

static void split_utf8(const std::string & text, std::vector<symbol> & syms) {
    for (size_t offs = 0; offs < text.size();) {
        const size_t n = std::min(unicode_len_utf8(text[offs]), text.size() - offs);
        const int    i = (int) syms.size();
        syms.push_back({ i - 1, offs + n == text.size() ? -1 : i + 1, text.data() + offs, n });
        offs += n;
    }
}

// Greedy pair merging shared by SPM (token scores) and BPE (merge ranks).
// priority(left, right, prio) says whether two neighbours may merge and sets prio.
template <typename F>
static void merge_symbols(merge_scratch & w, F && priority) {
    auto & syms = w.syms;
    auto & heap = w.heap;
    const auto offer = [&](int l, int r) {
        double prio;
        if (l >= 0 && r >= 0 && priority(syms[l], syms[r], prio)) {
            heap.push_back({ prio, l, r, syms[l].n + syms[r].n });
            std::push_heap(heap.begin(), heap.end());
        }
    };
    heap.clear();
    for (int i = 1; i < (int) syms.size(); i++) {
        offer(i - 1, i);
    }
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end());
        const bigram top = heap.back();
        heap.pop_back();

        symbol & l = syms[top.left];
        symbol & r = syms[top.right];
        if (l.n == 0 || r.n == 0 || l.n + r.n != top.size) {
            continue;
        }
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) {
            syms[r.next].prev = top.left;
        }
        offer(l.prev, top.left);
        offer(top.left, l.next);
    }
}

static bool is_dna_base(char c) {
    return c == 'A' || c == 'C' || c == 'G' || c == 'T';
}

static bool is_ascii_letter(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static char ascii_upper(char c) {
    return c >= 'a' && c <= 'z' ? c - 32 : c;
}

static bool is_iupac_base(char c) {
    return c != 0 && strchr("ACGTRYSWKMBDHVN", ascii_upper(c)) != nullptr;
}

// Joins DNA written as blank-separated chunks ("ACGTA CGTAC ..."): at least six chunks of 1-5 upper case
// bases that touch no letter, when they hold twelve bases or more.
static std::string join_spaced_dna(const std::string & text) {
    const auto is_blank = [](char c) { return c == ' ' || c == '\t'; };
    std::string out;
    for (size_t p = 0; p < text.size();) {
        size_t match = 0; // end of the longest such run starting at p, 0 = none
        if (is_dna_base(text[p]) && (p == 0 || !is_ascii_letter(text[p - 1]))) {
            size_t pos = p;
            for (int n_chunks = 1;; n_chunks++) {
                size_t end = pos;
                while (end < text.size() && end - pos < 5 && is_dna_base(text[end])) {
                    end++;
                }
                if (end == pos) {
                    break;
                }
                if (n_chunks >= 6 && (end == text.size() || !is_ascii_letter(text[end]))) {
                    match = end;
                }
                pos = end;
                while (pos < text.size() && is_blank(text[pos])) {
                    pos++;
                }
                if (pos == end) {
                    break;
                }
            }
        }
        if (match == 0) {
            out += text[p++];
            continue;
        }
        std::string bases;
        std::remove_copy_if(text.begin() + p, text.begin() + match, std::back_inserter(bases), is_blank);
        out += bases.size() >= 12 ? bases : text.substr(p, match - p);
        p = match;
    }
    return out;
}

// index of an array key whose elements have one of `types`, -1 when the key is absent
static int find_array(const gguf_context * ctx, const std::string & key, std::initializer_list<gguf_type> types) {
    const int idx = gguf_find_key(ctx, key.c_str());
    if (idx != -1 && (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY ||
                      std::find(types.begin(), types.end(), gguf_get_arr_type(ctx, idx)) == types.end())) {
        throw std::runtime_error(format("invalid gguf type for %s", key.c_str()));
    }
    return idx;
}

// Compacts text[0, n) in place and returns the new length: the character before position i is
// dropped wherever drop_before(i) holds.
template <typename F>
static int32_t drop_chars(char * text, int32_t n, F && drop_before) {
    int32_t out = n ? 1 : 0;
    for (int32_t i = 1; i < n; i++) {
        const char x = text[i];
        if (drop_before(i)) {
            out--;
        }
        text[out++] = x;
    }
    return out;
}

} // namespace

struct llama_vocab::impl {
    uint32_t n_token_types = 0; // BERT-style token types

    std::string tokenizer_model;
    std::string tokenizer_pre;

    enum llama_vocab_type type     = LLAMA_VOCAB_TYPE_SPM;
    llama_vocab_pre_type  pre_type = LLAMA_VOCAB_PRE_TYPE_DEFAULT;

    int max_token_len = 0;

    llama_token special[N_SPECIAL] = { 1, 2, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    llama_token linefeed_id        = 13;

    bool add_space_prefix           = false;
    bool add_bos                    = false;
    bool add_eos                    = false;
    bool add_sep                    = false;
    bool dna_auto_tags              = false; // hybriddna: tag untagged DNA runs before tokenizing
    bool ignore_merges              = false;
    bool clean_spaces               = false;
    bool remove_extra_whitespaces   = false;
    bool escape_whitespaces         = true;
    bool treat_whitespace_as_suffix = false;

    normalizer_options             normalizer_opts;
    llama_metaspace_prepend_scheme metaspace = LLAMA_METASPACE_PREPEND_SCHEME_NEVER;

    // the iteration order of this map decides which token is detected as a special token: keep type and fill order
    std::unordered_map<std::string, llama_token> token_to_id;
    std::vector<token_data>                      id_to_token;

    std::vector<llama_token> cache_special_tokens; // longest text first
    std::vector<std::string> cache_token_to_piece; // pieces as rendered with special = true
    std::set<llama_token>    special_eog_ids;
    std::vector<llama_token> suppress_tokens;
    std::vector<char>        precompiled_charsmap;

    bool tokenizer_ready = false;

    // BPE
    using rank_key = std::pair<std::string_view, std::string_view>;
    struct rank_hash {
        size_t operator()(const rank_key & k) const {
            std::hash<std::string_view> h;
            return h(k.first) * 31 + h(k.second);
        }
    };
    std::vector<std::string>                      merges; // "left right", backs the keys of bpe_ranks; never resized after load
    std::unordered_map<rank_key, int, rank_hash>  bpe_ranks;
    std::vector<std::string>                      regex_exprs;
    bool                                          byte_encode = true;

    // UGM and RWKV
    byte_trie    token_matcher;
    byte_trie    user_defined_matcher;
    float        unknown_token_score = 0;
    const char * xcda                = nullptr; // little-endian uint32 entries inside precompiled_charsmap
    size_t       xcda_size           = 0;       // in entries
    const char * replacements        = nullptr; // null-terminated strings after the XCDA
    size_t       replacements_size   = 0;

    // PLaMo: an automaton over the code point suffixes of the tokens, walked from the end of the text
    struct plamo_row {
        int32_t length; // of the piece, in code points
        int32_t token;  // -1 when the piece is no token
        int32_t score;  // 1e4 * log probability, or one of the two constants below
        int32_t piece;  // first row of the piece taken as a suffix
    };
    static constexpr int32_t PLAMO_INVALID = -20000000; // suffix of a token, no token itself
    static constexpr int32_t PLAMO_UNKNOWN = -10000000; // the row that ends the rows of a suffix: one unknown code point
    std::vector<plamo_row>               plamo_table;
    std::unordered_map<int64_t, int32_t> plamo_suffix; // code point << 32 | first row of a suffix -> first row of the longer one
    std::vector<llama_token>             plamo_bytes;  // byte value -> token

    llama_token find_token(const std::string & text) const {
        const auto it = token_to_id.find(text);
        return it == token_to_id.end() ? LLAMA_TOKEN_NULL : it->second;
    }

    int find_bpe_rank(std::string_view left, std::string_view right) const {
        GGML_ASSERT(left.find(' ') == std::string_view::npos);
        GGML_ASSERT(right.find(' ') == std::string_view::npos);
        const auto it = bpe_ranks.find({ left, right });
        return it == bpe_ranks.end() ? -1 : it->second;
    }

    uint8_t token_to_byte(llama_token id) const {
        GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
        const token_data & data = id_to_token.at(id);
        GGML_ASSERT(id_to_token[id].attr & LLAMA_TOKEN_ATTR_BYTE);
        if (type != LLAMA_VOCAB_TYPE_SPM && type != LLAMA_VOCAB_TYPE_UGM && type != LLAMA_VOCAB_TYPE_BPE) {
            GGML_ABORT("fatal error");
        }
        return strtol(data.text.substr(3, 2).c_str(), NULL, 16);
    }

    llama_token byte_to_token(uint8_t ch) const {
        switch (type) {
            case LLAMA_VOCAB_TYPE_SPM:
            case LLAMA_VOCAB_TYPE_UGM: {
                const llama_token id = find_token(hex_byte_token(ch));
                return id != LLAMA_TOKEN_NULL ? id : token_to_id.at(std::string(1, (char) ch));
            }
            case LLAMA_VOCAB_TYPE_WPM:
            case LLAMA_VOCAB_TYPE_BPE:
                return token_to_id.at(unicode_byte_to_utf8(ch));
            case LLAMA_VOCAB_TYPE_PLAMO2:
            case LLAMA_VOCAB_TYPE_PLAMO3:
                return token_to_id.at(hex_byte_token(ch));
            case LLAMA_VOCAB_TYPE_TEST:
                return LLAMA_TOKEN_NULL;
            default:
                GGML_ABORT("fatal error");
        }
    }

    void load(llama_model_loader & ml, const LLM_KV & kv);
    bool load_merges(const gguf_context * ctx, const std::string & key);
    void init_tokenizer();
    void init_plamo();

    //
    // tokenizers: each appends the tokens of a text without special tokens to output
    //

    void tokenize_spm(const std::string & text, std::vector<llama_token> & output, merge_scratch & w) const {
        w.syms.clear();
        split_utf8(text, w.syms);
        merge_symbols(w, [&](const symbol & l, const symbol & r, double & prio) {
            w.key.assign(l.text, l.n + r.n);
            const llama_token id = find_token(w.key);
            if (id == LLAMA_TOKEN_NULL) {
                return false;
            }
            prio = id_to_token[id].score;
            return true;
        });
        for (const symbol & s : w.syms) {
            if (s.n == 0) {
                continue;
            }
            w.key.assign(s.text, s.n);
            const llama_token id = find_token(w.key);
            if (id != LLAMA_TOKEN_NULL) {
                output.push_back(id);
                continue;
            }
            for (size_t i = 0; i < s.n; i++) {
                output.push_back(byte_to_token(s.text[i]));
            }
        }
    }

    void tokenize_bpe(const std::string & text, std::vector<llama_token> & output, merge_scratch & w) const {
        std::string normalized;
        bool        use_normalized = true;
        if (pre_type == PRE(NEMOTRON_3_5_EMBD)) {
            normalized = text;
            replace_all(normalized, "[\xE2\x80\x8C", "["); // drops a zero width non-joiner
            replace_all(normalized, "<\xE2\x80\x8C", "<");
        } else if (pre_type == PRE(SOPRANO)) {
            bool in_space = false;
            for (const uint32_t cpt : unicode_cpts_from_utf8(text)) {
                const bool space = unicode_cpt_flags_from_cpt(cpt).is_whitespace;
                if (!space) {
                    // the full lower case of U+0130 is two code points
                    normalized += cpt == 0x0130 ? "i\xCC\x87" : unicode_cpt_to_utf8(unicode_tolower(cpt));
                } else if (!in_space) {
                    normalized += ' ';
                }
                in_space = space;
            }
        } else if (pre_type == PRE(RAON)) {
            for (const uint32_t cpt : unicode_cpts_normalize_nfc(unicode_cpts_from_utf8(text))) {
                normalized += unicode_cpt_to_utf8(cpt);
            }
        } else {
            use_normalized = false;
        }
        std::vector<std::string> words = unicode_regex_split(use_normalized ? normalized : text, regex_exprs, byte_encode);

        if (metaspace == LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS) {
            // every chunk that is not only newlines starts with an escaped space, and every escaped space starts a word
            std::vector<std::string> split;
            for (std::string & word : words) {
                if (word.find_first_not_of('\n') != std::string::npos) {
                    if (!starts_with_meta_space(word)) {
                        word.insert(0, META_SPACE);
                    }
                    for (size_t start = 0, end; start < word.size(); start = end) {
                        end = std::min(word.find(META_SPACE, start + META_SPACE.size()), word.size());
                        split.push_back(word.substr(start, end - start));
                    }
                } else {
                    split.push_back(std::move(word));
                }
            }
            words = std::move(split);
        }

        const bool newline_tokens = pre_type == PRE(GEMMA4) || pre_type == PRE(MMBERT);
        for (const std::string & word : words) {
            w.syms.clear();
            if ((ignore_merges || (newline_tokens && word.find_first_not_of('\n') == std::string::npos)) &&
                find_token(word) != LLAMA_TOKEN_NULL) {
                w.syms.push_back({ -1, -1, word.data(), word.size() });
            } else {
                split_utf8(word, w.syms);
            }
            merge_symbols(w, [&](const symbol & l, const symbol & r, double & prio) {
                const int rank = find_bpe_rank({ l.text, l.n }, { r.text, r.n });
                prio = -rank;
                return rank >= 0;
            });
            for (const symbol & s : w.syms) {
                if (s.n == 0) {
                    continue;
                }
                w.key.assign(s.text, s.n);
                llama_token id = find_token(w.key);
                if (id != LLAMA_TOKEN_NULL) {
                    output.push_back(id);
                } else if (pre_type == PRE(SOPRANO)) {
                    output.push_back(special[TK_UNK]);
                } else {
                    // bytes without a token of their own are dropped
                    for (size_t i = 0; i < s.n; i++) {
                        id = find_token(byte_encode ? std::string(1, s.text[i]) : hex_byte_token(s.text[i]));
                        if (id != LLAMA_TOKEN_NULL) {
                            output.push_back(id);
                        }
                    }
                }
            }
        }
    }

    // tokenizer model "whitespace": words between whitespace, optionally lower cased, each through BPE
    void tokenize_whitespace(const std::string & text, std::vector<llama_token> & output, merge_scratch & w) const {
        std::string word;
        const auto flush = [&] {
            if (!word.empty()) {
                tokenize_bpe(word, output, w);
                word.clear();
            }
        };
        for (const uint32_t cpt : unicode_cpts_from_utf8(text)) {
            if (unicode_cpt_flags_from_cpt(cpt).is_whitespace) {
                flush();
            } else {
                word += unicode_cpt_to_utf8(normalizer_opts.lowercase ? unicode_tolower(cpt) : cpt);
            }
        }
        flush();
    }

    // tokenizer model "hybriddna": DNA inside <dna>...</dna> becomes one token per six bases, the rest goes through BPE
    struct dna_tokens {
        llama_token begin, end, oov;
        char        pad; // fills a last partial k-mer: 'N' when the vocabulary has N-padded k-mers, else 'A'
    };
    static constexpr size_t DNA_K = 6;

    void tokenize_hybriddna(const std::string & text, std::vector<llama_token> & output, merge_scratch & w) const {
        static const std::string open_tag = "<dna>", close_tag = "</dna>";
        dna_tokens dna = { find_token(open_tag), find_token(close_tag), find_token("<oov>"), 'A' };
        if (dna.begin == LLAMA_TOKEN_NULL || dna.end == LLAMA_TOKEN_NULL || dna.oov == LLAMA_TOKEN_NULL) {
            tokenize_bpe(text, output, w);
            return;
        }
        if (find_token("A" + std::string(DNA_K - 1, 'N') + DNA_MARKER) != LLAMA_TOKEN_NULL) {
            dna.pad = 'N';
        }

        for (size_t pos = 0; pos < text.size();) {
            const size_t open  = text.find(open_tag, pos);
            const size_t close = text.find(close_tag, pos);
            if (open == std::string::npos && close == std::string::npos) {
                tokenize_dna_text(text.substr(pos), dna, output, w);
                break;
            }
            if (open == std::string::npos || close < open) {
                // text before a closing tag without an opening one is DNA
                tokenize_dna(text.substr(pos, close - pos), false, true, dna, output);
                pos = close + close_tag.size();
                continue;
            }
            tokenize_dna_text(text.substr(pos, open - pos), dna, output, w);
            const size_t start = open + open_tag.size();
            if (close == std::string::npos) {
                tokenize_dna(text.substr(start), true, false, dna, output);
                break;
            }
            tokenize_dna(text.substr(start, close - start), true, true, dna, output);
            pos = close + close_tag.size();
        }
    }

    // Text outside tags. With dna_auto_tags its DNA runs are tokenized as DNA: runs of IUPAC codes that are
    // six or more plain bases, or twelve or more codes of which at most a fifth are ambiguity codes.
    void tokenize_dna_text(const std::string & raw, const dna_tokens & dna, std::vector<llama_token> & output, merge_scratch & w) const {
        const auto bpe = [&](const std::string & piece) {
            if (!piece.empty()) {
                tokenize_bpe(piece, output, w);
            }
        };
        if (!dna_auto_tags) {
            bpe(raw);
            return;
        }
        const std::string text = join_spaced_dna(raw);
        size_t done = 0;
        for (size_t i = 0; i < text.size();) {
            size_t end = i, n_ambiguous = 0;
            for (; end < text.size() && is_iupac_base(text[end]); end++) {
                n_ambiguous += !is_dna_base(ascii_upper(text[end]));
            }
            const size_t len = end - i;
            if (n_ambiguous == 0 ? len >= 6 : (len >= 12 && 5 * n_ambiguous <= len)) {
                bpe(text.substr(done, i - done));
                tokenize_dna(text.substr(i, len), true, true, dna, output);
                done = end;
            }
            i = std::max(end, i + 1);
        }
        bpe(text.substr(done));
    }

    // Trimmed and upper cased, one token per DNA_K code points; a k-mer with anything but ACGT is <oov>.
    void tokenize_dna(const std::string & content, bool has_begin, bool has_end, const dna_tokens & dna, std::vector<llama_token> & output) const {
        if (has_begin) {
            output.push_back(dna.begin);
        }
        const auto cpts = unicode_cpts_from_utf8(content);
        size_t first = 0, last = cpts.size();
        while (first < last && unicode_cpt_flags_from_cpt(cpts[first]).is_whitespace) {
            first++;
        }
        while (last > first && unicode_cpt_flags_from_cpt(cpts[last - 1]).is_whitespace) {
            last--;
        }
        for (size_t i = first; i < last; i += DNA_K) {
            std::string kmer;
            for (size_t j = i; j < std::min(i + DNA_K, last) && cpts[j] < 128 && is_dna_base(ascii_upper((char) cpts[j])); j++) {
                kmer += ascii_upper((char) cpts[j]);
            }
            llama_token id = LLAMA_TOKEN_NULL;
            if (kmer.size() == std::min(DNA_K, last - i)) {
                kmer.append(DNA_K - kmer.size(), dna.pad);
                id = find_token(kmer + DNA_MARKER);
            }
            output.push_back(id != LLAMA_TOKEN_NULL ? id : dna.oov);
        }
        if (has_end) {
            output.push_back(dna.end);
        }
    }

    // greedy longest match of each word after a phantom escaped space; a word that cannot be covered is unknown
    void tokenize_wpm(const std::string & text, std::vector<llama_token> & output) const {
        std::string key;
        for (const std::string & word : wpm_words(text, normalizer_opts)) {
            if (word.empty()) {
                continue;
            }
            const std::string piece = META_SPACE + word;
            const int         n     = (int) piece.size();
            const size_t      mark  = output.size();
            for (int i = 0; i < n;) {
                llama_token id = LLAMA_TOKEN_NULL;
                int         j  = std::min(n, i + max_token_len + 1);
                for (; j > i; j--) {
                    key.assign(piece, i, j - i);
                    if ((id = find_token(key)) != LLAMA_TOKEN_NULL) {
                        break;
                    }
                }
                if (id == LLAMA_TOKEN_NULL) {
                    output.resize(mark);
                    break;
                }
                output.push_back(id);
                i = j;
            }
            if (output.size() == mark) {
                output.push_back(special[TK_UNK]);
            }
        }
    }

    // One step of the UGM normalization at input[offset]: the text to emit and the input bytes it replaces.
    struct ugm_replacement {
        const char * text;
        size_t       len;
        size_t       consumed;
    };

    ugm_replacement ugm_normalize_prefix(const std::string & input, size_t offset) const {
        const char * in   = input.data() + offset;
        const size_t left = input.size() - offset;

        // bytes that walk the trie of the user-defined tokens pass unchanged, also when they complete no token
        size_t  walked = 0;
        int32_t trie   = 0;
        while (walked < left && (trie = user_defined_matcher.step(trie, in[walked])) >= 0) {
            walked++;
        }
        if (walked > 0) {
            return { in, walked, walked };
        }

        if (xcda_size > 0) {
            // XOR-compressed compact double array, an entry is: bits 10-30 BASE (times 256 when bit 9 is set),
            // bit 8 LEAF, bits 0-7 and 31 LCHECK; a leaf's BASE leads to the entry holding the replacement offset
            const auto entry = [&](size_t i) {
                if (i >= xcda_size) {
                    throw std::runtime_error("Index out of array bounds in XCDA array!");
                }
                uint32_t e;
                memcpy(&e, xcda + i * sizeof(e), sizeof(e));
                return e;
            };
            const auto base = [&](size_t i) {
                const uint32_t e = entry(i);
                return (e >> 10) << ((e & (1U << 9)) >> 6);
            };
            size_t   match = 0, replacement = 0;
            uint32_t node  = base(0);
            for (size_t i = 0; i < left && in[i] != 0; i++) {
                const unsigned char c = in[i];
                node ^= c;
                const uint32_t e = entry(node);
                if ((e & ((1U << 31) | 0xFF)) != c) {
                    break;
                }
                node ^= base(node);
                if ((e >> 8) & 1) {
                    match       = i + 1;
                    replacement = entry(node) & ((1U << 31) - 1);
                }
            }
            if (match > 0) {
                if (replacement >= replacements_size) {
                    throw std::runtime_error("Index out of array bounds in precompiled charsmap!");
                }
                const char * text    = replacements + replacement;
                const size_t max_len = replacements_size - replacement;
                const size_t len     = strnlen(text, max_len);
                if (len == max_len) {
                    throw std::runtime_error("Unterminated string in precompiled charsmap!");
                }
                return { text, len, match };
            }
        }

        try {
            size_t end = offset;
            unicode_cpt_from_utf8(input, end);
            return { in, end - offset, end - offset };
        } catch (const std::invalid_argument &) {
            return { "\xEF\xBF\xBD", 3, 1 }; // U+FFFD for one invalid byte
        }
    }

    std::string ugm_normalize(const std::string & input) const {
        const std::string space   = escape_whitespaces ? META_SPACE : " ";
        const bool        prepend = add_space_prefix && !treat_whitespace_as_suffix;
        const bool        append  = add_space_prefix && treat_whitespace_as_suffix;
        const bool        merge   = remove_extra_whitespaces;

        std::string out;
        out.reserve(input.size() * 3);
        bool prepended = false, in_word = false;
        for (size_t offset = 0; offset < input.size();) {
            const ugm_replacement r = ugm_normalize_prefix(input, offset);
            for (size_t i = 0; i < r.len; i++) {
                const char c = r.text[i];
                if (c == ' ') {
                    in_word = false;
                    if (!merge) {
                        out += space;
                    }
                    continue;
                }
                if (!in_word) {
                    in_word = true;
                    if ((prepend && !prepended) || merge) {
                        out += space;
                        prepended = true;
                    }
                }
                out += c;
            }
            offset += r.consumed;
        }
        if (append) {
            out += space;
        }
        return out;
    }

    // Viterbi search of the best scoring segmentation into tokens; unmatched code points cost a penalty
    // and runs of them become one unknown token.
    void tokenize_ugm(const std::string & text, std::vector<llama_token> & output) const {
        std::string normalized;
        bool        is_normalized = false;
        if (normalizer_opts.nfc) {
            try {
                std::string canonical;
                for (const uint32_t cpt : unicode_cpts_normalize_nfc(unicode_cpts_from_utf8(text))) {
                    canonical += unicode_cpt_to_utf8(cpt);
                }
                normalized    = ugm_normalize(canonical);
                is_normalized = true;
            } catch (const std::invalid_argument &) {
            }
        }
        if (!is_normalized) {
            normalized = ugm_normalize(text);
        }
        const size_t len = normalized.size();
        if (len == 0) {
            return;
        }

        struct best_end {
            llama_token token;
            size_t      start;
            double      score; // doubles reproduce the sums of SentencePiece
        };
        const llama_token     unk = special[TK_UNK];
        std::vector<best_end> best(len + 1, { unk, 0, -DBL_MAX });
        best[0].score = 0;

        for (size_t pos = 0; pos < len;) {
            const size_t cpt_len   = std::min(unicode_len_utf8(normalized[pos]), len - pos);
            const double score     = best[pos].score;
            bool         whole_cpt = false;
            int32_t      node      = 0;
            for (size_t end = pos; end < len && (node = token_matcher.step(node, normalized[end])) >= 0;) {
                end++;
                const llama_token id = token_matcher.values[node];
                if (id == LLAMA_TOKEN_NULL) {
                    continue;
                }
                whole_cpt |= end - pos == cpt_len;
                const token_data & data = id_to_token[id];
                // user-defined tokens count as certain
                const double challenger = score + ((data.attr & LLAMA_TOKEN_ATTR_USER_DEFINED) ? 0.0 : data.score);
                if (challenger > best[end].score) {
                    best[end] = { id, pos, challenger };
                }
            }
            if (!whole_cpt) {
                const double challenger = score + unknown_token_score;
                if (challenger > best[pos + cpt_len].score) {
                    best[pos + cpt_len] = { unk, pos, challenger };
                }
            }
            pos += cpt_len;
        }

        const size_t first        = output.size();
        bool         prev_unknown = false;
        for (size_t end = len;;) {
            const best_end & b       = best[end];
            const bool       unknown = b.token == unk;
            if (!(prev_unknown && unknown)) {
                output.push_back(b.token);
            }
            if (b.start == 0) {
                break;
            }
            prev_unknown = unknown;
            end          = b.start;
        }
        std::reverse(output.begin() + first, output.end());
    }

    // greedy longest match, one unknown token for a byte that starts no token
    void tokenize_rwkv(const std::string & text, std::vector<llama_token> & output) const {
        for (size_t pos = 0; pos < text.size();) {
            llama_token id   = special[TK_UNK];
            size_t      next = pos + 1;
            int32_t     node = 0;
            for (size_t i = pos; i < text.size() && (node = token_matcher.step(node, text[i])) >= 0; i++) {
                if (token_matcher.values[node] != LLAMA_TOKEN_NULL) {
                    id   = token_matcher.values[node];
                    next = i + 1;
                }
            }
            output.push_back(id);
            pos = next;
        }
    }

    void tokenize_plamo(const std::string & text, std::vector<llama_token> & output) const {
        const std::vector<uint32_t> cpts = unicode_cpts_from_utf8(text);
        const size_t                n    = cpts.size();
        if (type == LLAMA_VOCAB_TYPE_PLAMO2) {
            const size_t bom = n > 0 && cpts[0] == 0xFEFF;
            plamo_encode(cpts.data() + bom, n - bom, output);
            return;
        }

        // PLaMo-3 encodes these segments separately: <|plamo:...|> tags, runs of two or more spaces and
        // runs of four or more equal characters other than newlines
        std::vector<bool> cut(n + 1, false);
        static const uint32_t tag[] = { '<', '|', 'p', 'l', 'a', 'm', 'o', ':' };
        const size_t          n_tag = std::size(tag);
        for (size_t i = 0; i + n_tag <= n;) {
            size_t j = i + n_tag;
            if (std::equal(tag, tag + n_tag, cpts.begin() + i)) {
                // a body of up to 64 characters without whitespace, as \s of Python has it
                while (j < n && j - i - n_tag < 64 && cpts[j] != '|' && (cpts[j] < 0x1C || cpts[j] > 0x1F) &&
                       !unicode_cpt_flags_from_cpt(cpts[j]).is_whitespace) {
                    j++;
                }
                if (j + 1 < n && cpts[j] == '|' && cpts[j + 1] == '>') {
                    cut[i]     = true;
                    cut[j + 2] = true;
                    i          = j + 2;
                    continue;
                }
            }
            i++;
        }
        for (size_t i = 0, run; i < n; i += run) {
            const uint32_t c = cpts[i];
            for (run = 1; i + run < n && cpts[i + run] == c && !cut[i + run]; run++) {
            }
            if ((c != '\n' && run >= 4) || (c == ' ' && run >= 2)) {
                cut[i]       = true;
                cut[i + run] = true;
            }
        }
        for (size_t start = 0, end = 0; end <= n; end++) {
            // U+EE00 is the boundary marker of the tokenizer: it splits and is not encoded
            const bool marker = end < n && cpts[end] == 0xEE00;
            if (end == n || cut[end] || marker) {
                plamo_encode(cpts.data() + start, end - start, output);
                start = end + marker;
            }
        }
    }

    // cheapest segmentation of cpts[0, n), found from the end of the text backwards
    void plamo_encode(const uint32_t * cpts, size_t n, std::vector<llama_token> & output) const {
        struct best_start {
            int64_t cost;
            int32_t length;
            int32_t token;
        };
        std::vector<best_start> best(n + 1, { (int64_t) 1 << 60, 0, 0 });
        best[n].cost = 0;

        int32_t state = 0; // first row of the longest suffix that the text at i starts with
        for (size_t i = n; i-- > 0;) {
            const int64_t c = cpts[i];
            for (size_t p = state; p < plamo_table.size(); p++) {
                const auto it = plamo_suffix.find(c << 32 | plamo_table[p].piece);
                state         = it == plamo_suffix.end() ? 0 : it->second;
                if (state > 0 || plamo_table[p].score == PLAMO_UNKNOWN) {
                    break;
                }
            }
            for (size_t p = state; p < plamo_table.size(); p++) {
                const plamo_row & row = plamo_table[p];
                if (row.score > PLAMO_INVALID) {
                    const int64_t cost = best[i + row.length].cost - row.score;
                    if (cost < best[i].cost) {
                        best[i] = { cost, row.length, row.token };
                    }
                }
                if (row.score == PLAMO_UNKNOWN) {
                    break;
                }
            }
        }

        for (size_t pos = 0; pos < n; pos += best[pos].length) {
            assert(best[pos].length > 0);
            if (best[pos].token >= 0) {
                output.push_back(best[pos].token);
                continue;
            }
            // no token: the UTF-8 bytes of the code point
            const uint32_t c       = cpts[pos];
            const int      n_bytes = 1 + (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
            for (int k = n_bytes - 1; k >= 0; k--) {
                const uint32_t lead = k < n_bytes - 1 ? 0x80 : n_bytes == 1 ? 0 : 0xF00 >> n_bytes;
                output.push_back(plamo_bytes[(uint8_t) (lead | ((c >> (6 * k)) & (n_bytes == 1 ? 0x7F : 0x3F)))]);
            }
        }
    }

    //
    // tokenization of a whole text
    //

    struct fragment {
        llama_token token;  // a special token, or LLAMA_TOKEN_NULL for raw text
        size_t      offset; // of the raw text
        size_t      length;
    };

    // splits the raw text at the special tokens it contains, longest tokens first
    std::vector<fragment> partition(const std::string & raw_text, bool parse_special) const {
        std::vector<fragment> fragments, next;
        if (!raw_text.empty()) {
            fragments.push_back({ LLAMA_TOKEN_NULL, 0, raw_text.size() });
        }
        for (const llama_token id : cache_special_tokens) {
            const token_data & data = id_to_token[id];
            // user-defined tokens are always split off, as the HF tokenizers do
            if (!parse_special && (data.attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN))) {
                continue;
            }
            bool found = false; // from the first match on, next holds the fragments of this pass
            for (size_t k = 0; k < fragments.size(); k++) {
                const fragment f = fragments[k];
                if (f.token != LLAMA_TOKEN_NULL) {
                    if (found) {
                        next.push_back(f);
                    }
                    continue;
                }
                size_t       offset = f.offset;
                const size_t end    = f.offset + f.length;
                for (size_t match; (match = std::string_view(raw_text.data(), end).find(data.text, offset)) != std::string::npos;) {
                    if (!found) {
                        found = true;
                        next.assign(fragments.begin(), fragments.begin() + k);
                    }
                    size_t left = match;
                    if (data.attr & LLAMA_TOKEN_ATTR_LSTRIP) {
                        while (left > offset && isspace((unsigned char) raw_text[left - 1])) {
                            left--;
                        }
                    }
                    if (left > offset) {
                        next.push_back({ LLAMA_TOKEN_NULL, offset, left - offset });
                    }
                    next.push_back({ id, 0, 0 });
                    offset = match + data.text.size();
                    if (data.attr & LLAMA_TOKEN_ATTR_RSTRIP) {
                        while (offset < end && isspace((unsigned char) raw_text[offset])) {
                            offset++;
                        }
                    }
                }
                if (found && offset < end) {
                    next.push_back({ LLAMA_TOKEN_NULL, offset, end - offset });
                }
            }
            if (found) {
                fragments.swap(next);
            }
        }
        return fragments;
    }

    std::vector<llama_token> tokenize(const std::string & raw_text, bool add_special, bool parse_special) const {
        GGML_ASSERT(tokenizer_ready && "Tokenizer not initialized. Call llama_vocab::init_tokenizer() first.");

        const bool is_bpe = type == LLAMA_VOCAB_TYPE_BPE;
        const bool is_wpm = type == LLAMA_VOCAB_TYPE_WPM;
        // RWKV and TEST have no special tokens around the text, WPM always has [CLS] and [SEP]
        const bool framed = add_special && type != LLAMA_VOCAB_TYPE_RWKV && type != LLAMA_VOCAB_TYPE_TEST;

        std::vector<llama_token> output;
        if (framed && (add_bos || is_wpm)) {
            GGML_ASSERT(special[TK_BOS] != LLAMA_TOKEN_NULL);
            output.push_back(special[TK_BOS]);
        }

        const bool    prepend_first = metaspace == LLAMA_METASPACE_PREPEND_SCHEME_FIRST;
        bool          prepend_space = add_space_prefix; // SPM: before the first text and after every special token
        bool          first         = true;
        merge_scratch w;
        for (const fragment & f : partition(raw_text, parse_special)) {
            if (f.token != LLAMA_TOKEN_NULL) {
                output.push_back(f.token);
                prepend_space = add_space_prefix && !prepend_first;
                first         = false;
                continue;
            }
            std::string text = raw_text.substr(f.offset, f.length);
            switch (type) {
                case LLAMA_VOCAB_TYPE_SPM:
                    replace_all(text, " ", META_SPACE);
                    if (prepend_space && !(prepend_first && starts_with_meta_space(text))) {
                        text.insert(0, META_SPACE);
                    }
                    tokenize_spm(text, output, w);
                    prepend_space = false;
                    break;
                case LLAMA_VOCAB_TYPE_BPE:
                    if (escape_whitespaces) {
                        replace_all(text, " ", META_SPACE);
                    }
                    if (prepend_first && first && !starts_with_meta_space(text)) {
                        text.insert(0, META_SPACE);
                    }
                    if (tokenizer_model == "hybriddna") {
                        tokenize_hybriddna(text, output, w);
                    } else if (tokenizer_model == "whitespace") {
                        tokenize_whitespace(text, output, w);
                    } else {
                        tokenize_bpe(text, output, w);
                    }
                    break;
                case LLAMA_VOCAB_TYPE_WPM:
                    tokenize_wpm(text, output);
                    break;
                case LLAMA_VOCAB_TYPE_UGM:
                    tokenize_ugm(text, output);
                    break;
                case LLAMA_VOCAB_TYPE_RWKV:
                    tokenize_rwkv(text, output);
                    break;
                case LLAMA_VOCAB_TYPE_PLAMO2:
                case LLAMA_VOCAB_TYPE_PLAMO3:
                    tokenize_plamo(text, output);
                    break;
                default:
                    // TEST: a rolling hash of every chunk of five bytes
                    for (size_t pos = 0; pos < text.size(); pos += 5) {
                        uint64_t hash = 0;
                        for (size_t i = pos; i < std::min(pos + 5, text.size()); i++) {
                            hash = hash * 31 + (uint8_t) text[i];
                        }
                        output.push_back((llama_token) (hash % id_to_token.size()));
                    }
            }
            first = false;
        }

        if (!framed) {
            return output;
        }
        const auto warn_double = [&](const char * func, const char * name, const char * edge) {
            LLAMA_LOG_WARN(
                "%s: Added a %s token to the prompt as specified by the model but the prompt "
                "also %s with a %s token. So now the final prompt %s with 2 %s tokens. "
                "Are you sure this is what you want?\n", func, name, edge, name, edge, name);
        };
        const auto check_double_bos = [&](const char * func) {
            if (add_bos && output.size() >= 2 && output[1] == special[TK_BOS]) {
                warn_double(func, "BOS", "starts");
            }
        };
        if (is_wpm) {
            GGML_ASSERT(special[TK_SEP] != LLAMA_TOKEN_NULL);
            output.push_back(special[TK_SEP]);
            return output;
        }
        if (!is_bpe) {
            check_double_bos("tokenize");
        }
        if (add_eos) {
            GGML_ASSERT(special[TK_EOS] != LLAMA_TOKEN_NULL);
            output.push_back(special[TK_EOS]);
        }
        if (is_bpe) {
            check_double_bos("check_double_bos_eos");
            if (add_eos && output.size() >= 2 && output[output.size() - 2] == special[TK_EOS]) {
                warn_double("check_double_bos_eos", "EOS", "ends");
            }
        }
        return output;
    }

    //
    // detokenization
    //

    // the piece of a token as token_to_piece gives it with special = true and lstrip = 0
    std::string render_piece(llama_token id) const {
        const token_data & data = id_to_token[id];
        const int          attr = data.attr;
        switch (type) {
            case LLAMA_VOCAB_TYPE_WPM:
            case LLAMA_VOCAB_TYPE_SPM:
            case LLAMA_VOCAB_TYPE_UGM:
            case LLAMA_VOCAB_TYPE_BPE: {
                const bool is_bpe = type == LLAMA_VOCAB_TYPE_BPE;
                if (attr & (LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) {
                    return data.text;
                }
                if (attr & LLAMA_TOKEN_ATTR_NORMAL) {
                    if (is_bpe && pre_type == PRE(SOPRANO)) {
                        return data.text;
                    }
                    if (is_bpe && !escape_whitespaces) {
                        return decode_bpe_text(data.text);
                    }
                    std::string piece = data.text;
                    replace_all(piece, META_SPACE, " ");
                    return piece;
                }
                if (attr & LLAMA_TOKEN_ATTR_BYTE) {
                    return std::string(1, (char) token_to_byte(id));
                }
                return ""; // other token types render as nothing
            }
            case LLAMA_VOCAB_TYPE_RWKV:
                return unescape_rwkv_token(data.text);
            case LLAMA_VOCAB_TYPE_TEST:
                return format("%x", id);
            case LLAMA_VOCAB_TYPE_PLAMO2:
            case LLAMA_VOCAB_TYPE_PLAMO3: {
                const int byte = (attr & LLAMA_TOKEN_ATTR_BYTE) ? parse_hex_byte_token(data.text) : -1;
                return byte >= 0 ? std::string(1, (char) byte) : data.text;
            }
            default:
                GGML_ABORT("fatal error");
        }
    }

    int32_t token_to_piece(llama_token token, char * buf, int32_t length, int32_t lstrip, bool special) const {
        GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
        if (!special && (id_to_token.at(token).attr & (LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_CONTROL))) {
            return 0;
        }
        const std::string & piece = cache_token_to_piece.at(token);
        const char *        text  = piece.data();
        size_t              size  = piece.size();
        if (size >= (size_t) std::numeric_limits<int32_t>::max()) {
            GGML_ABORT("invalid token size: %zu exceeds int32_t limit", size);
        }
        for (int32_t i = 0; i < lstrip && size > 0 && *text == ' '; i++) {
            text++;
            size--;
        }
        if (length < (int32_t) size) {
            return -(int32_t) size;
        }
        memcpy(buf, text, size);
        return (int32_t) size;
    }

    int32_t detokenize(const llama_token * tokens, int32_t n_tokens, char * text, int32_t text_len_max, bool remove_special, bool unparse_special) const {
        if (type == LLAMA_VOCAB_TYPE_NONE) {
            return 0;
        }
        GGML_ASSERT(tokenizer_ready && "Tokenizer not initialized. Call llama_vocab::init_tokenizer() first.");

        bool remove_space = add_space_prefix; // the space that tokenization put before the text
        if (remove_special && add_bos && n_tokens > 0 && tokens[0] == special[TK_BOS]) {
            remove_space = false;
            tokens++;
            n_tokens--;
        }
        if (remove_special && add_eos && n_tokens > 0 && tokens[n_tokens - 1] == special[TK_EOS]) {
            n_tokens--;
        }
        // metaspace "first": the space goes from the first piece that is rendered, so a skipped BOS does not use it up
        bool remove_first_space = (type == LLAMA_VOCAB_TYPE_BPE || type == LLAMA_VOCAB_TYPE_SPM) &&
                                  metaspace == LLAMA_METASPACE_PREPEND_SCHEME_FIRST;

        int32_t avail = text_len_max;
        int32_t total = 0; // bytes of all pieces, also of those that did not fit
        char *  out   = text;
        for (int32_t i = 0; i < n_tokens; i++) {
            GGML_ASSERT(avail >= 0);
            const int32_t n_chars = token_to_piece(tokens[i], out, avail, remove_space || remove_first_space, unparse_special);
            remove_space = false;
            if (unparse_special || !(id_to_token.at(tokens[i]).attr & (LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_CONTROL))) {
                remove_first_space = false;
            }
            if (n_chars < 0) {
                avail = 0;
                total -= n_chars;
            } else {
                avail -= n_chars;
                out   += n_chars;
                total += n_chars;
            }
        }
        if (total > text_len_max) {
            return -total;
        }

        if (clean_spaces) {
            // a space goes before ? ! . ,
            total = drop_chars(text, total, [&](int32_t i) {
                return text[i - 1] == ' ' && strchr("?!.,", text[i]) != nullptr && text[i] != 0;
            });
            // " ' " becomes "'"; the space after it is blanked so that it cannot begin the next match
            const int32_t n2 = total;
            total = drop_chars(text, total, [&](int32_t & i) {
                if (text[i] != '\'' || i + 1 >= n2 || text[i - 1] != ' ' || text[i + 1] != ' ') {
                    return false;
                }
                text[++i] = '\0';
                return true;
            });
            // a space goes before the contractions 's 'm 're 've, and stays before 't 'd 'll
            const int32_t n3 = total;
            total = drop_chars(text, total, [&](int32_t i) {
                if (text[i - 1] != ' ' || text[i] != '\'' || i + 1 >= n3) {
                    return false;
                }
                const char a = text[i + 1];
                if (a == 's' || a == 'm') {
                    return true;
                }
                return (a == 'r' || a == 'v') && i + 2 < n3 && text[i + 2] == 'e';
            });
        }
        return total <= text_len_max ? total : -total;
    }

    void print_info() const {
        const char * func = __func__;
        LLAMA_LOG_INFO("%s: %-21s = %s\n", func, "vocab type", type_name());
        LLAMA_LOG_INFO("%s: %-21s = %u\n", func, "n_vocab", (uint32_t) id_to_token.size());
        LLAMA_LOG_INFO("%s: %-21s = %u\n", func, "n_merges", (uint32_t) bpe_ranks.size());

        const auto print_token = [&](const std::string & label, llama_token id) {
            if (id != LLAMA_TOKEN_NULL) {
                LLAMA_LOG_INFO("%s: %-21s = %d '%s'\n", func, label.c_str(), id, id_to_token.at(id).text.c_str());
            }
        };
        for (int i = 0; i < N_SPECIAL; i++) {
            if (i == TK_FIM_PRE) {
                print_token("LF token", linefeed_id);
            }
            print_token(SPECIAL_NAMES[i] + std::string(" token"), special[i]);
        }
        for (const llama_token id : special_eog_ids) {
            print_token("EOG token", id);
        }
        LLAMA_LOG_INFO("%s: %-21s = %d\n", func, "max token length", max_token_len);
    }

    const char * type_name() const {
        switch (type) {
            case LLAMA_VOCAB_TYPE_NONE:   return "no vocab";
            case LLAMA_VOCAB_TYPE_SPM:    return "SPM";
            case LLAMA_VOCAB_TYPE_BPE:    return "BPE";
            case LLAMA_VOCAB_TYPE_WPM:    return "WPM";
            case LLAMA_VOCAB_TYPE_UGM:    return "UGM";
            case LLAMA_VOCAB_TYPE_RWKV:   return "RWKV";
            case LLAMA_VOCAB_TYPE_PLAMO2: return "PLaMo2";
            case LLAMA_VOCAB_TYPE_PLAMO3: return "PLaMo3";
            case LLAMA_VOCAB_TYPE_TEST:   return "TEST";
            default:                      return "unknown";
        }
    }
};

//
// loading
//

bool llama_vocab::impl::load_merges(const gguf_context * ctx, const std::string & key) {
    const int idx = find_array(ctx, key, { GGUF_TYPE_STRING });
    if (idx == -1) {
        return false;
    }
    const int n_merges = gguf_get_arr_n(ctx, idx);
    merges.reserve(n_merges);
    bpe_ranks.reserve(n_merges);
    for (int i = 0; i < n_merges; i++) {
        const std::string_view merge = merges.emplace_back(gguf_get_arr_str(ctx, idx, i));
        // the separator is the first space after the first character; a merge without one is a pair of empty strings
        const size_t sep = merge.find(' ', 1);
        if (sep == std::string_view::npos) {
            bpe_ranks.emplace(rank_key(), i);
        } else {
            bpe_ranks.emplace(rank_key(merge.substr(0, sep), merge.substr(sep + 1)), i);
        }
    }
    return true;
}

void llama_vocab::impl::init_tokenizer() {
    LLAMA_LOG_DEBUG("%s: initializing tokenizer for type %d\n", __func__, type);

    switch (type) {
        case LLAMA_VOCAB_TYPE_SPM:
        case LLAMA_VOCAB_TYPE_WPM:
        case LLAMA_VOCAB_TYPE_TEST:
            break;
        case LLAMA_VOCAB_TYPE_BPE:
            regex_exprs = bpe_regexes(pre_type);
            byte_encode = bpe_byte_encoded(pre_type);
            break;
        case LLAMA_VOCAB_TYPE_UGM: {
            if (!precompiled_charsmap.empty()) {
                // a uint32 with the byte size of the XCDA, the XCDA, then the replacement strings
                uint32_t xcda_bytes;
                memcpy(&xcda_bytes, precompiled_charsmap.data(), sizeof(xcda_bytes));
                xcda              = precompiled_charsmap.data() + sizeof(xcda_bytes);
                xcda_size         = xcda_bytes / sizeof(uint32_t);
                replacements      = xcda + xcda_bytes;
                replacements_size = precompiled_charsmap.size() - sizeof(xcda_bytes) - xcda_bytes;
            }
            float min_score = FLT_MAX;
            for (size_t id = 0; id < id_to_token.size(); id++) {
                const token_data & data = id_to_token[id];
                if (data.attr & LLAMA_TOKEN_ATTR_NORMAL) {
                    min_score = std::min(min_score, data.score);
                }
                if (data.attr & (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNUSED)) {
                    token_matcher.insert(data.text, (llama_token) id);
                }
                if (data.attr & LLAMA_TOKEN_ATTR_USER_DEFINED) {
                    user_defined_matcher.insert(data.text, 0);
                }
            }
            unknown_token_score = min_score - 10.0f;
            break;
        }
        case LLAMA_VOCAB_TYPE_RWKV:
            for (size_t id = 0; id < id_to_token.size(); id++) {
                token_matcher.insert(unescape_rwkv_token(id_to_token[id].text), (llama_token) id);
            }
            break;
        case LLAMA_VOCAB_TYPE_PLAMO2:
        case LLAMA_VOCAB_TYPE_PLAMO3:
            init_plamo();
            break;
        default:
            GGML_ABORT("unsupported vocab type");
    }
    tokenizer_ready = true;
}

void llama_vocab::impl::init_plamo() {
    const auto next_cpt = [](std::string_view s, size_t i) { return i + std::min(s.size() - i, unicode_len_utf8(s[i])); };

    // every suffix of a token that starts at a code point, with the token's score or NaN when it is no token itself;
    // the views are into the token texts
    std::unordered_map<std::string_view, float>       scores;
    std::unordered_map<std::string_view, llama_token> ids;
    scores.reserve(id_to_token.size() * 4);
    ids.reserve(id_to_token.size());

    plamo_bytes.assign(256, 0);
    for (size_t id = 0; id < id_to_token.size(); id++) {
        const std::string_view text = id_to_token[id].text;
        ids[text] = (llama_token) id;
        if (id_to_token[id].attr & LLAMA_TOKEN_ATTR_BYTE) {
            const int byte = parse_hex_byte_token(id_to_token[id].text);
            if (byte >= 0) {
                plamo_bytes[byte] = (llama_token) id;
            }
            continue;
        }
        scores[text] = id_to_token[id].score;
        for (size_t i = text.empty() ? 0 : next_cpt(text, 0); i < text.size(); i = next_cpt(text, i)) {
            scores.try_emplace(text.substr(i), std::numeric_limits<float>::quiet_NaN());
        }
    }
    for (int i = 0; i < 256; i++) {
        if (plamo_bytes[i] == 0) {
            throw std::runtime_error("Byte token for <0x" + std::to_string(i) + "> is not set");
        }
    }

    // sorted by their reversed bytes, so that a suffix comes after the suffixes it ends with
    std::vector<std::string_view> suffixes;
    suffixes.reserve(scores.size() + 1);
    for (const auto & entry : scores) {
        suffixes.push_back(entry.first);
    }
    suffixes.push_back("");
    std::sort(suffixes.begin(), suffixes.end(), [](std::string_view a, std::string_view b) {
        return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend(),
                                            [](char x, char y) { return (unsigned char) x < (unsigned char) y; });
    });

    // The rows of a suffix: its code point prefixes that are suffixes too, longest first, then the unknown row.
    std::unordered_map<std::string_view, int32_t> first_row;
    std::vector<std::string_view>                 row_piece; // by row
    std::vector<size_t>                           ends;      // byte length of each code point prefix
    first_row.reserve(suffixes.size());
    for (const std::string_view suffix : suffixes) {
        const int32_t row = (int32_t) plamo_table.size();
        first_row[suffix] = row;

        ends.clear();
        for (size_t i = 0; i < suffix.size();) {
            ends.push_back(i = next_cpt(suffix, i));
        }
        if (!ends.empty()) {
            const int64_t cpt = unicode_cpts_from_utf8(std::string(suffix.substr(0, ends[0])))[0];
            plamo_suffix[cpt << 32 | first_row[suffix.substr(ends[0])]] = row;
        }
        for (size_t k = ends.size(); k-- > 0;) {
            const std::string_view piece = suffix.substr(0, ends[k]);
            const auto             score = scores.find(piece);
            if (score == scores.end()) {
                continue;
            }
            const auto id = ids.find(piece);
            plamo_table.push_back({ (int32_t) k + 1, id == ids.end() ? -1 : id->second,
                                    std::isfinite(score->second) ? (int32_t) std::round(score->second * 1e4) : PLAMO_INVALID, 0 });
            row_piece.push_back(piece);
        }
        plamo_table.push_back({ 1, -1, PLAMO_UNKNOWN, 0 });
        row_piece.push_back("");
    }
    for (size_t row = 0; row < plamo_table.size(); row++) {
        plamo_table[row].piece = first_row[row_piece[row]];
    }
}

void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
    const char *                func = __func__;
    const struct gguf_context * ctx  = ml.metadata;

    ml.get_key(LLM_KV_TOKENIZER_MODEL, tokenizer_model);
    ml.get_key(LLM_KV_TOKENIZER_PRE, tokenizer_pre, false);
    ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, n_token_types, false);

    const vocab_model * model = std::find_if(std::begin(VOCAB_MODELS), std::end(VOCAB_MODELS),
                                             [&](const vocab_model & m) { return tokenizer_model == m.name; });
    if (model == std::end(VOCAB_MODELS)) {
        throw std::runtime_error(format("unknown tokenizer: '%s'", tokenizer_model.c_str()));
    }
    type             = model->type;
    special[TK_BOS]  = model->bos;
    special[TK_EOS]  = model->eos;
    special[TK_UNK]  = model->unk;
    special[TK_SEP]  = model->sep;
    special[TK_PAD]  = model->pad;
    special[TK_MASK] = model->mask;

    if (type == LLAMA_VOCAB_TYPE_NONE) {
        linefeed_id = LLAMA_TOKEN_NULL;

        uint32_t n_tokens = 0;
        if (ml.get_key(LLM_KV_VOCAB_SIZE, n_tokens, false)) {
            LLAMA_LOG_WARN("%s: adding %u dummy tokens\n", func, n_tokens);
            id_to_token.resize(n_tokens);
        }
        return;
    }

    if (type == LLAMA_VOCAB_TYPE_BPE) {
        const bool is_gemma4 = tokenizer_model == "gemma4";
        if (!load_merges(ctx, kv(LLM_KV_TOKENIZER_MERGES))) {
            // Kimi-K2 tokenizes without merges
            if (is_gemma4 || tokenizer_pre != "kimi-k2") {
                throw std::runtime_error("cannot find tokenizer merges in model file\n");
            }
            LLAMA_LOG_INFO("%s: Kimi-K2 tokenizer detected, skipping BPE merges\n", func);
        }
        if (is_gemma4) {
            tokenizer_pre = "gemma4";
        }

        escape_whitespaces = false;
        clean_spaces       = true;
        if (tokenizer_pre.empty()) {
            for (const char * line : { "missing pre-tokenizer type, using: 'default'", "", "************************************",
                                       "GENERATION QUALITY WILL BE DEGRADED!", "CONSIDER REGENERATING THE MODEL",
                                       "************************************", "" }) {
                LLAMA_LOG_WARN("%s: %-44s\n", func, line);
            }
        } else {
            const pre_tokenizer * pre = std::find_if(std::begin(PRE_TOKENIZERS), std::end(PRE_TOKENIZERS), [&](const pre_tokenizer & p) {
                return std::find(p.names.begin(), p.names.end(), tokenizer_pre) != p.names.end();
            });
            if (pre == std::end(PRE_TOKENIZERS)) {
                throw std::runtime_error(format("unknown pre-tokenizer type: '%s'", tokenizer_pre.c_str()));
            }
            pre_type           = pre->type;
            clean_spaces       = !(pre->flags & RAW_SPACES);
            ignore_merges      = pre->flags & IGNORE_MERGES;
            add_bos            = pre->flags & ADD_BOS;
            add_sep            = pre->flags & ADD_SEP;
            escape_whitespaces = pre->flags & ESCAPE_WS;
            if (pre->flags & NO_BOS_ID) {
                special[TK_BOS] = LLAMA_TOKEN_NULL;
            }
            if (pre->flags & META_ALWAYS) {
                metaspace = LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS;
            }
            if (pre->flags & KEEP_CASE) {
                normalizer_opts.lowercase = false;
            }
        }
    } else if (type == LLAMA_VOCAB_TYPE_SPM) {
        add_space_prefix = true;
        add_bos          = true;
    } else if (type == LLAMA_VOCAB_TYPE_WPM) {
        clean_spaces = true;
        add_bos      = true;
        add_sep      = true;
    } else if (type == LLAMA_VOCAB_TYPE_UGM) {
        add_eos = true;

        const std::string key = kv(LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP);
        const int         idx = find_array(ctx, key, { GGUF_TYPE_INT8, GGUF_TYPE_UINT8 });
        if (idx != -1) {
            const char * data = (const char *) gguf_get_arr_data(ctx, idx);
            precompiled_charsmap.assign(data, data + gguf_get_arr_n(ctx, idx));
            if (precompiled_charsmap.size() < sizeof(uint32_t)) {
                throw std::runtime_error("precompiled_charsmap too small for xcda_blob_size header!");
            }
            uint32_t * xcda_blob_size = (uint32_t *) &precompiled_charsmap[0];
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            *xcda_blob_size = __builtin_bswap32(*xcda_blob_size);
#endif
            if (*xcda_blob_size + sizeof(uint32_t) >= precompiled_charsmap.size()) {
                throw std::runtime_error("Index out of array bounds in precompiled charsmap!");
            }
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            size_t xcda_array_size = *xcda_blob_size / sizeof(uint32_t);
            uint32_t * xcda_array = (uint32_t *) &precompiled_charsmap[sizeof(uint32_t)];
            for (size_t i = 0; i < xcda_array_size; ++i) {
                xcda_array[i] = __builtin_bswap32(xcda_array[i]);
            }
#endif
        }
    }

    ml.get_key(LLM_KV_TOKENIZER_ADD_PREFIX, add_space_prefix, false);
    ml.get_key(LLM_KV_TOKENIZER_REMOVE_EXTRA_WS, remove_extra_whitespaces, false);
    ml.get_key(LLM_KV_TOKENIZER_CLEAN_SPACES, clean_spaces, false);

    // tokens with their scores and types

    const int token_idx = find_array(ctx, kv(LLM_KV_TOKENIZER_LIST), { GGUF_TYPE_STRING });
    if (token_idx == -1) {
        throw std::runtime_error("cannot find tokenizer vocab in model file\n");
    }
    const uint32_t n_tokens = gguf_get_arr_n(ctx, token_idx);

    // data of an optional array with an element for every token
    const auto token_array = [&](int idx, const char * what) -> const void * {
        if (idx == -1) {
            return nullptr;
        }
        const uint32_t n = gguf_get_arr_n(ctx, idx);
        if (n < n_tokens) {
            throw std::runtime_error(std::string("Index out of array bounds for ") + what + " (" + std::to_string(n) + " < " +
                                     std::to_string(n_tokens) + ")\n");
        }
        return gguf_get_arr_data(ctx, idx);
    };
    const int     score_idx  = find_array(ctx, kv(LLM_KV_TOKENIZER_SCORES), { GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32 });
    const void *  scores     = token_array(score_idx, "scores");
    const bool    int_scores = scores && gguf_get_arr_type(ctx, score_idx) == GGUF_TYPE_INT32;
    const int32_t * toktypes =
        (const int32_t *) token_array(find_array(ctx, kv(LLM_KV_TOKENIZER_TOKEN_TYPE), { GGUF_TYPE_INT32 }), "toktypes");

    static const llama_token_attr type_attrs[] = { // by llama_token_type
        LLAMA_TOKEN_ATTR_UNDEFINED, LLAMA_TOKEN_ATTR_NORMAL, LLAMA_TOKEN_ATTR_UNKNOWN, LLAMA_TOKEN_ATTR_CONTROL,
        LLAMA_TOKEN_ATTR_USER_DEFINED, LLAMA_TOKEN_ATTR_UNUSED, LLAMA_TOKEN_ATTR_BYTE,
    };

    id_to_token.resize(n_tokens);
    token_to_id.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        std::string word = gguf_get_arr_str(ctx, token_idx, i);
        if (word.empty()) {
            LLAMA_LOG_WARN("%s: empty token at index %u\n", func, i);
            word = "[EMPTY_" + std::to_string(i) + "]";
        }
        token_to_id[word] = i;
        max_token_len     = std::max(max_token_len, (int) word.size());

        token_data & data = id_to_token[i];
        data.text  = std::move(word);
        data.score = !scores ? 0.0f : int_scores ? (float) ((const int32_t *) scores)[i] : ((const float *) scores)[i];
        data.attr  = !toktypes ? LLAMA_TOKEN_ATTR_NORMAL
                   : toktypes[i] >= 0 && toktypes[i] < (int) std::size(type_attrs) ? type_attrs[toktypes[i]] : LLAMA_TOKEN_ATTR_UNDEFINED;
    }
    GGML_ASSERT(id_to_token.size() == token_to_id.size());

    if (tokenizer_model == "hybriddna") {
        // the k-mers follow <oov>; they detokenize to their bases, without the marker and the N padding of a last partial k-mer
        const auto oov = token_to_id.find("<oov>");
        for (size_t id = oov == token_to_id.end() ? n_tokens : oov->second + 1; id < n_tokens; id++) {
            std::string & text = id_to_token[id].text;
            if (text.size() > DNA_MARKER.size() && text.compare(text.size() - DNA_MARKER.size(), DNA_MARKER.size(), DNA_MARKER) == 0) {
                text.erase(text.size() - DNA_MARKER.size());
                const size_t last_base = text.find_last_not_of('N');
                if (last_base != std::string::npos) {
                    text.erase(last_base + 1);
                }
            }
        }
    }

    init_tokenizer();

    // the newline token
    if (type == LLAMA_VOCAB_TYPE_SPM) {
        try {
            linefeed_id = byte_to_token('\n');
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: SPM vocabulary, but newline token not found: %s! Using special_pad_id instead.", func, e.what());
            linefeed_id = special[TK_PAD];
        }
    } else if (type == LLAMA_VOCAB_TYPE_WPM) {
        linefeed_id = special[TK_PAD];
    } else {
        const std::vector<llama_token> ids = tokenize("\n", false, false);
        if (type == LLAMA_VOCAB_TYPE_RWKV) {
            GGML_ASSERT(!ids.empty() && "model vocab missing newline token");
        }
        if (ids.empty()) {
            LLAMA_LOG_WARN("%s: model vocab missing newline token, using special_pad_id instead\n", func);
            linefeed_id = special[TK_PAD];
        } else {
            linefeed_id = ids[0];
        }
    }

    // special tokens

    for (size_t i = 0; i < std::size(SPECIAL_KEYS); i++) {
        llama_token &     id  = special[i < N_SPECIAL ? i : TK_FIM_PRE + i - N_SPECIAL];
        const std::string key = kv(SPECIAL_KEYS[i]);
        if (id >= 0 && (size_t) id >= id_to_token.size()) {
            LLAMA_LOG_WARN("%s: default special token '%s' = %d out of vocab range, disabling\n", func, key.c_str(), id);
            id = LLAMA_TOKEN_NULL;
        }
        uint32_t new_id;
        if (!ml.get_key(SPECIAL_KEYS[i], new_id, false)) {
            continue;
        }
        if (new_id >= id_to_token.size()) {
            LLAMA_LOG_WARN("%s: bad special token: '%s' = %u, using default id %d\n", func, key.c_str(), new_id, id);
        } else {
            id = new_id;
        }
    }

    ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, add_bos, false);
    ml.get_key(LLM_KV_TOKENIZER_ADD_EOS, add_eos, false);
    ml.get_key(LLM_KV_TOKENIZER_ADD_SEP, add_sep, false);
    ml.get_key(LLM_KV_TOKENIZER_DNA_AUTO_TAGS, dna_auto_tags, false);
    if (pre_type == PRE(GEMMA4) && !add_bos) {
        add_bos = true;
        LLAMA_LOG_WARN("%s: override '%s' to 'true' for Gemma4\n", func, kv(LLM_KV_TOKENIZER_ADD_BOS).c_str());
    }

    ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_NFC, normalizer_opts.nfc, false);
    ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_LOWERCASE, normalizer_opts.lowercase, false);
    normalizer_opts.strip_accents = normalizer_opts.lowercase;
    ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_STRIP_ACCENTS, normalizer_opts.strip_accents, false);

    std::string scheme;
    if (ml.get_key(LLM_KV_TOKENIZER_METASPACE_PREPEND_SCHEME, scheme, false)) {
        static const char * const schemes[] = { "never", "first", "always" }; // by llama_metaspace_prepend_scheme
        const auto found = std::find(std::begin(schemes), std::end(schemes), scheme);
        if (found == std::end(schemes)) {
            throw std::runtime_error(format("unknown metaspace prepend_scheme: '%s'", scheme.c_str()));
        }
        metaspace = (llama_metaspace_prepend_scheme) (found - schemes);
    }

    const int suppress_idx = find_array(ctx, kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS), { GGUF_TYPE_INT32 });
    if (suppress_idx != -1) {
        const int       n   = gguf_get_arr_n(ctx, suppress_idx);
        const int32_t * ids = (const int32_t *) gguf_get_arr_data(ctx, suppress_idx);
        suppress_tokens.reserve(n);
        std::copy_if(ids, ids + n, std::back_inserter(suppress_tokens), [&](int32_t id) { return id >= 0 && id < (int) n_tokens; });
    }

    // special tokens that the metadata does not name are found by their text

    const auto make_control = [&](const std::string & text, llama_token id) {
        llama_token_attr & attr = id_to_token[id].attr;
        if (!(attr & LLAMA_TOKEN_ATTR_CONTROL)) {
            LLAMA_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                           func, id, text.c_str());
            attr = (llama_token_attr) (attr | LLAMA_TOKEN_ATTR_CONTROL);
        }
    };

    for (const auto & t : token_to_id) {
        for (const special_texts & s : SPECIAL_TEXTS) {
            if (special[s.slot] == LLAMA_TOKEN_NULL && one_of(t.first, s.texts)) {
                special[s.slot] = t.second;
                make_control(t.first, t.second);
            }
        }
    }

    // control tokens named "unused" are unused
    uint32_t n_unused = 0;
    for (const auto & t : token_to_id) {
        llama_token_attr & attr = id_to_token[t.second].attr;
        if (!(attr & LLAMA_TOKEN_ATTR_CONTROL)) {
            continue;
        }
        if (t.first.find("unused") != std::string::npos) {
            attr = (llama_token_attr) (attr | LLAMA_TOKEN_ATTR_UNUSED);
        }
        n_unused += (attr & LLAMA_TOKEN_ATTR_UNUSED) != 0;
    }
    LLAMA_LOG_INFO("%s: %u unused tokens\n", func, n_unused);

    // the tokens that end generation, by their text as well
    special_eog_ids.clear();
    for (const special_token slot : { TK_FIM_PAD, TK_FIM_REP, TK_FIM_SEP }) {
        if (special[slot] != LLAMA_TOKEN_NULL) {
            special_eog_ids.insert(special[slot]);
        }
    }
    for (const auto & t : token_to_id) {
        const int attr = id_to_token[t.second].attr;
        if (one_of(t.first, EOG_TEXTS) || (pre_type == PRE(FLINT) && (t.first == "<|user|>" || t.first == "<|observation|>"))) {
            special_eog_ids.insert(t.second);
            make_control(t.first, t.second);
        } else if ((attr & LLAMA_TOKEN_ATTR_CONTROL) && !(attr & LLAMA_TOKEN_ATTR_UNUSED) && special_eog_ids.count(t.second) == 0) {
            LLAMA_LOG_DEBUG("%s: control token: %6d '%s' is not marked as EOG\n", func, t.second, t.first.c_str());
        }
    }

    // gpt-oss: these tokens are always rendered
    for (const auto & t : token_to_id) {
        if (one_of(t.first, ALWAYS_RENDERED_TEXTS)) {
            llama_token_attr & attr = id_to_token[t.second].attr;
            LLAMA_LOG_WARN("%s: setting token '%s' (%d) attribute to USER_DEFINED (%u), old attributes: %u\n",
                           func, t.first.c_str(), t.second, LLAMA_TOKEN_ATTR_USER_DEFINED, attr);
            attr = LLAMA_TOKEN_ATTR_USER_DEFINED;
        }
    }

    if (pre_type == PRE(SOPRANO)) {
        special_eog_ids.insert(special[TK_EOS]);
    }
    for (const special_token slot : { TK_EOS, TK_EOT, TK_EOM }) {
        static const char * const names[] = { "", "eos", "eot", "eom" }; // by special_token
        if (special[slot] != LLAMA_TOKEN_NULL && special_eog_ids.insert(special[slot]).second) {
            LLAMA_LOG_WARN("%s: special_%s_id is not in special_eog_ids - the tokenizer config may be incorrect\n", func, names[slot]);
        }
    }

    LLAMA_LOG_INFO("%s: printing all EOG tokens:\n", func);
    for (const llama_token id : special_eog_ids) {
        if (id < 0 || id >= (llama_token) n_tokens) {
            LLAMA_LOG_WARN("%s: EOG token id %d is out of range (vocab size %zu), skipping\n", func, id, id_to_token.size());
            continue;
        }
        LLAMA_LOG_INFO("%s:   - %d ('%s')\n", func, id, id_to_token[id].text.c_str());
    }
    // the EOG token with this text, LLAMA_TOKEN_NULL when there is none
    const auto eog_token = [&](const char * text) {
        const llama_token id = find_token(text);
        return id != LLAMA_TOKEN_NULL && special_eog_ids.count(id) ? id : LLAMA_TOKEN_NULL;
    };
    const auto is_eog_text = [&](const char * text) { return eog_token(text) != LLAMA_TOKEN_NULL; };

    // o200k_harmony and solar-open: "<|end|>" ends no generation where these tokens do
    const llama_token end_id = eog_token("<|end|>");
    if (end_id != LLAMA_TOKEN_NULL && (is_eog_text("<|call|>") || is_eog_text("<|calls|>")) &&
        (is_eog_text("<|return|>") || is_eog_text("<|flush|>"))) {
        special_eog_ids.erase(end_id);
        id_to_token[end_id].attr = LLAMA_TOKEN_ATTR_USER_DEFINED;
        LLAMA_LOG_WARN("%s: special_eog_ids contains both '<|return|>' and '<|call|>', or '<|calls|>' and '<|flush|>' tokens, removing '<|end|>' token from EOG list\n", func);
    }

    // gemma4, plamo and beam have "</s>" as a normal token
    const llama_token s_id = eog_token("</s>");
    if (s_id != LLAMA_TOKEN_NULL &&
        (token_to_id.count("<rfl:parameter name=\"") > 0 || is_eog_text("<|tool_response>") || is_eog_text("<|plamo:eos|>"))) {
        special_eog_ids.erase(s_id);
        id_to_token[s_id].attr = LLAMA_TOKEN_ATTR_NORMAL;
        LLAMA_LOG_WARN("%s: '</s>' is a normal token here, removing it from EOG list\n", func);
    }

    // caches

    for (llama_token id = 0; id < (llama_token) n_tokens; id++) {
        if (id_to_token[id].attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
            cache_special_tokens.push_back(id);
        }
    }
    std::sort(cache_special_tokens.begin(), cache_special_tokens.end(), [&](llama_token a, llama_token b) {
        return id_to_token[a].text.size() > id_to_token[b].text.size();
    });
    LLAMA_LOG_INFO("%s: special tokens cache size = %u\n", func, (uint32_t) cache_special_tokens.size());

    std::vector<std::string> pieces(n_tokens);
    size_t                   size_cache = 0;
    for (uint32_t id = 0; id < n_tokens; id++) {
        pieces[id] = render_piece(id);
        size_cache += pieces[id].size();
    }
    cache_token_to_piece = std::move(pieces);
    LLAMA_LOG_INFO("%s: token to piece cache size = %.4f MB\n", func, size_cache / 1024.0 / 1024.0);

    // token attributes that the metadata lacks, by model

    std::string model_name, file_pre, general_arch;
    ml.get_key(LLM_KV_GENERAL_NAME, model_name, false);
    ml.get_key(LLM_KV_TOKENIZER_PRE, file_pre, false);
    ml.get_key(LLM_KV_GENERAL_ARCHITECTURE, general_arch, false);
    for (char & c : model_name) {
        c = (char) std::tolower((unsigned char) c);
    }

    const auto set_attr = [&](llama_token id, llama_token_attr attr, bool value) {
        const int current      = id_to_token.at(id).attr;
        id_to_token[id].attr = (llama_token_attr) (value ? current | attr : current & ~attr);
    };
    if (contains_any(file_pre, { "jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert" }) ||
        contains_any(general_arch, { "nomic-bert-moe", "jina-bert-v3" })) {
        if (token_to_id.count("<mask>") == 0) {
            LLAMA_LOG_WARN("%s: Mask token is missing in vocab, please reconvert model!\n", func);
        } else {
            set_attr(token_to_id.at("<mask>"), LLAMA_TOKEN_ATTR_LSTRIP, true);
        }
    } else if (contains_any(model_name, { "phi-3", "phi3" })) {
        for (const llama_token id : cache_special_tokens) {
            set_attr(id, LLAMA_TOKEN_ATTR_RSTRIP, true);
        }
        set_attr(token_to_id.at("</s>"), LLAMA_TOKEN_ATTR_RSTRIP, true);
        for (const char * text : { "<unk>", "<s>", "<|endoftext|>" }) {
            set_attr(token_to_id.at(text), LLAMA_TOKEN_ATTR_RSTRIP, false);
        }
    } else if (contains_any(model_name, { "modern-bert" })) {
        if (token_to_id.count("[MASK]") == 0) {
            LLAMA_LOG_WARN("%s: Mask token missing in vocab!\n", func);
        } else {
            set_attr(token_to_id.at("[MASK]"), LLAMA_TOKEN_ATTR_LSTRIP, true);
        }
    }
}

//
// llama_vocab
//

llama_vocab::llama_vocab() : pimpl(new impl()) {
}

llama_vocab::~llama_vocab() = default;

void llama_vocab::load(llama_model_loader & ml, const LLM_KV & kv) {
    pimpl->load(ml, kv);
}

#define VOCAB_GETTER(type, name, value) \
    type llama_vocab::name() const {    \
        return pimpl->value;            \
    }

VOCAB_GETTER(std::string,               get_tokenizer_model,            tokenizer_model)
VOCAB_GETTER(std::string,               get_tokenizer_pre,              tokenizer_pre)
VOCAB_GETTER(enum llama_vocab_type,     get_type,                       type)
VOCAB_GETTER(enum llama_vocab_pre_type, get_pre_type,                   pre_type)
VOCAB_GETTER(uint32_t,                  n_tokens,                       id_to_token.size())
VOCAB_GETTER(uint32_t,                  n_token_types,                  n_token_types)
VOCAB_GETTER(std::string,               type_name,                      type_name())
VOCAB_GETTER(llama_token,               token_bos,                      special[TK_BOS])
VOCAB_GETTER(llama_token,               token_eos,                      special[TK_EOS])
VOCAB_GETTER(llama_token,               token_eot,                      special[TK_EOT])
VOCAB_GETTER(llama_token,               token_eom,                      special[TK_EOM])
VOCAB_GETTER(llama_token,               token_unk,                      special[TK_UNK])
VOCAB_GETTER(llama_token,               token_sep,                      special[TK_SEP])
VOCAB_GETTER(llama_token,               token_nl,                       linefeed_id)
VOCAB_GETTER(llama_token,               token_pad,                      special[TK_PAD])
VOCAB_GETTER(llama_token,               token_mask,                     special[TK_MASK])
VOCAB_GETTER(llama_token,               token_prefix,                   special[TK_FIM_PRE])
VOCAB_GETTER(llama_token,               token_middle,                   special[TK_FIM_MID])
VOCAB_GETTER(llama_token,               token_suffix,                   special[TK_FIM_SUF])
VOCAB_GETTER(llama_token,               token_fim_pre,                  special[TK_FIM_PRE])
VOCAB_GETTER(llama_token,               token_fim_suf,                  special[TK_FIM_SUF])
VOCAB_GETTER(llama_token,               token_fim_mid,                  special[TK_FIM_MID])
VOCAB_GETTER(llama_token,               token_fim_pad,                  special[TK_FIM_PAD])
VOCAB_GETTER(llama_token,               token_fim_rep,                  special[TK_FIM_REP])
VOCAB_GETTER(llama_token,               token_fim_sep,                  special[TK_FIM_SEP])
VOCAB_GETTER(bool,                      get_add_space_prefix,           add_space_prefix)
VOCAB_GETTER(bool,                      get_add_bos,                    add_bos)
VOCAB_GETTER(bool,                      get_add_eos,                    add_eos)
VOCAB_GETTER(bool,                      get_add_sep,                    add_sep)
VOCAB_GETTER(bool,                      get_dna_auto_tags,              dna_auto_tags)
VOCAB_GETTER(bool,                      get_ignore_merges,              ignore_merges)
VOCAB_GETTER(bool,                      get_clean_spaces,               clean_spaces)
VOCAB_GETTER(bool,                      get_remove_extra_whitespaces,   remove_extra_whitespaces)
VOCAB_GETTER(bool,                      get_escape_whitespaces,         escape_whitespaces)
VOCAB_GETTER(bool,                      get_treat_whitespace_as_suffix, treat_whitespace_as_suffix)
VOCAB_GETTER(int,                       max_token_len,                  max_token_len)
VOCAB_GETTER(std::vector<char>,         get_precompiled_charsmap,       precompiled_charsmap)
VOCAB_GETTER(enum llama_metaspace_prepend_scheme,       get_metaspace_prepend_scheme, metaspace)
VOCAB_GETTER(const llama_vocab::normalizer_options &,   get_normalizer_opts,          normalizer_opts)
VOCAB_GETTER(const std::vector<llama_token> &,          get_suppress_tokens,          suppress_tokens)

#define VOCAB_ATTR_TEST(name, flag)                          \
    bool llama_vocab::name(llama_token id) const {           \
        GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);   \
        return pimpl->id_to_token[id].attr & LLAMA_TOKEN_ATTR_##flag; \
    }

VOCAB_ATTR_TEST(is_normal,       NORMAL)
VOCAB_ATTR_TEST(is_unknown,      UNKNOWN)
VOCAB_ATTR_TEST(is_control,      CONTROL)
VOCAB_ATTR_TEST(is_byte,         BYTE)
VOCAB_ATTR_TEST(is_user_defined, USER_DEFINED)
VOCAB_ATTR_TEST(is_unused,       UNUSED)

bool llama_vocab::is_eog(llama_token id) const {
    return id != LLAMA_TOKEN_NULL && pimpl->special_eog_ids.count(id) > 0;
}

uint8_t llama_vocab::token_to_byte(llama_token id) const {
    return pimpl->token_to_byte(id);
}

llama_token llama_vocab::byte_to_token(uint8_t ch) const {
    GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);
    return pimpl->byte_to_token(ch);
}

llama_token llama_vocab::text_to_token(const std::string & text) const {
    GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);
    return pimpl->find_token(text);
}

const llama_vocab::token_data & llama_vocab::get_token_data(llama_token id) const {
    GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);
    return pimpl->id_to_token.at(id);
}

const char * llama_vocab::token_get_text(llama_token id) const {
    return get_token_data(id).text.c_str();
}

float llama_vocab::token_get_score(llama_token id) const {
    return get_token_data(id).score;
}

llama_token_attr llama_vocab::token_get_attr(llama_token id) const {
    return get_token_data(id).attr;
}

int llama_vocab::find_bpe_rank(std::string_view token_left, std::string_view token_right) const {
    return pimpl->find_bpe_rank(token_left, token_right);
}

std::vector<std::string> llama_vocab::get_bpe_merges() const {
    int max_rank = -1;
    for (const auto & merge : pimpl->bpe_ranks) {
        max_rank = std::max(max_rank, merge.second);
    }
    std::vector<std::string> result(max_rank + 1);
    for (const auto & merge : pimpl->bpe_ranks) {
        result[merge.second] = std::string(merge.first.first) + " " + std::string(merge.first.second);
    }
    return result;
}

int32_t llama_vocab::tokenize(const char * text, int32_t text_len, llama_token * tokens, int32_t n_tokens_max, bool add_special, bool parse_special) const {
    const std::vector<llama_token> res = tokenize(std::string(text, text_len), add_special, parse_special);
    if (res.size() >= (size_t) std::numeric_limits<int32_t>::max()) {
        LLAMA_LOG_ERROR("%s: tokenization result size %zu exceeds int32_t limit\n", __func__, res.size());
        return std::numeric_limits<int32_t>::min();
    }
    if (n_tokens_max < (int) res.size()) {
        return -(int) res.size();
    }
    std::copy(res.begin(), res.end(), tokens);
    return (int32_t) res.size();
}

std::vector<llama_token> llama_vocab::tokenize(const std::string & raw_text, bool add_special, bool parse_special) const {
    return pimpl->tokenize(raw_text, add_special, parse_special);
}

const std::string & llama_vocab::token_to_piece(llama_token token) const {
    return pimpl->cache_token_to_piece.at(token);
}

int32_t llama_vocab::token_to_piece(llama_token token, char * buf, int32_t length, int32_t lstrip, bool special) const {
    return pimpl->token_to_piece(token, buf, length, lstrip, special);
}

int32_t llama_vocab::detokenize(const llama_token * tokens, int32_t n_tokens, char * text, int32_t text_len_max, bool remove_special, bool unparse_special) const {
    return pimpl->detokenize(tokens, n_tokens, text, text_len_max, remove_special, unparse_special);
}

std::string llama_vocab::detokenize(const std::vector<llama_token> & tokens, bool special) const {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = detokenize(tokens.data(), (int32_t) tokens.size(), &text[0], (int32_t) text.size(), false, special);
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = detokenize(tokens.data(), (int32_t) tokens.size(), &text[0], (int32_t) text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t) text.size()); // cleaning spaces only shortens the text
    }
    text.resize(n_chars);
    return text;
}

void llama_vocab::print_info() const {
    pimpl->print_info();
}

//
// C API
//

#define VOCAB_API(type, name, method)              \
    type name(const struct llama_vocab * vocab) {  \
        return vocab->method();                    \
    }

VOCAB_API(int32_t,               llama_vocab_n_tokens,    n_tokens)
VOCAB_API(enum llama_vocab_type, llama_vocab_type,        get_type)
VOCAB_API(llama_token,           llama_vocab_bos,         token_bos)
VOCAB_API(llama_token,           llama_vocab_eos,         token_eos)
VOCAB_API(llama_token,           llama_vocab_eot,         token_eot)
VOCAB_API(llama_token,           llama_vocab_sep,         token_sep)
VOCAB_API(llama_token,           llama_vocab_nl,          token_nl)
VOCAB_API(llama_token,           llama_vocab_pad,         token_pad)
VOCAB_API(llama_token,           llama_vocab_mask,        token_mask)
VOCAB_API(bool,                  llama_vocab_get_add_bos, get_add_bos)
VOCAB_API(bool,                  llama_vocab_get_add_eos, get_add_eos)
VOCAB_API(bool,                  llama_vocab_get_add_sep, get_add_sep)
VOCAB_API(llama_token,           llama_vocab_fim_pre,     token_fim_pre)
VOCAB_API(llama_token,           llama_vocab_fim_suf,     token_fim_suf)
VOCAB_API(llama_token,           llama_vocab_fim_mid,     token_fim_mid)
VOCAB_API(llama_token,           llama_vocab_fim_pad,     token_fim_pad)
VOCAB_API(llama_token,           llama_vocab_fim_rep,     token_fim_rep)
VOCAB_API(llama_token,           llama_vocab_fim_sep,     token_fim_sep)

const char * llama_vocab_get_text(const struct llama_vocab * vocab, llama_token token) {
    return vocab->token_get_text(token);
}

float llama_vocab_get_score(const struct llama_vocab * vocab, llama_token token) {
    return vocab->token_get_score(token);
}

enum llama_token_attr llama_vocab_get_attr(const struct llama_vocab * vocab, llama_token token) {
    return vocab->token_get_attr(token);
}

bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token) {
    return vocab->is_eog(token);
}

bool llama_vocab_is_control(const struct llama_vocab * vocab, llama_token token) {
    return vocab->is_control(token);
}

const llama_token * llama_vocab_get_suppress_tokens(const struct llama_vocab * vocab, int32_t * n_suppress_tokens) {
    const std::vector<llama_token> & tokens = vocab->get_suppress_tokens();
    if (n_suppress_tokens) {
        *n_suppress_tokens = (int32_t) tokens.size();
    }
    return tokens.data();
}

int32_t llama_tokenize(const struct llama_vocab * vocab, const char * text, int32_t text_len, llama_token * tokens, int32_t n_tokens_max, bool add_special, bool parse_special) {
    return vocab->tokenize(text, text_len, tokens, n_tokens_max, add_special, parse_special);
}

int32_t llama_token_to_piece(const struct llama_vocab * vocab, llama_token token, char * buf, int32_t length, int32_t lstrip, bool special) {
    return vocab->token_to_piece(token, buf, length, lstrip, special);
}

int32_t llama_detokenize(const struct llama_vocab * vocab, const llama_token * tokens, int32_t n_tokens, char * text, int32_t text_len_max, bool remove_special, bool unparse_special) {
    return vocab->detokenize(tokens, n_tokens, text, text_len_max, remove_special, unparse_special);
}
