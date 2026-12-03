#include "unicode.h"
#include "unicode-data.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <unordered_map>

size_t unicode_len_utf8(char src) {
    const uint8_t lead = src;
    return lead < 0xc0 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
}

// Decodes the sequence at offset and moves offset past it. A sequence that is truncated, has a wrong
// continuation byte, is longer than its value needs or lies above U+10FFFF is refused and offset stays.
static bool utf8_decode(const std::string & utf8, size_t & offset, uint32_t & cpt) {
    const uint8_t lead = utf8[offset];
    if (lead < 0x80) {
        cpt = lead;
        offset += 1;
        return true;
    }
    const size_t len = lead < 0xc0 ? 0 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : lead < 0xf8 ? 4 : 0;
    if (len == 0 || offset + len > utf8.size()) {
        return false;
    }
    uint32_t value = lead & (0x7f >> len);
    for (size_t i = 1; i < len; i++) {
        const uint8_t byte = utf8[offset + i];
        if ((byte & 0xc0) != 0x80) {
            return false;
        }
        value = value << 6 | (byte & 0x3f);
    }
    static const uint32_t smallest[] = { 0, 0, 0x80, 0x800, 0x10000 };
    if (value < smallest[len] || value > 0x10ffff) {
        return false;
    }
    cpt = value;
    offset += len;
    return true;
}

static void utf8_append(std::string & out, uint32_t cpt) {
    if (cpt < 0x80) {
        out += (char) cpt;
        return;
    }
    if (cpt > 0x10ffff) {
        throw std::invalid_argument("invalid codepoint");
    }
    const int n_cont = cpt < 0x800 ? 1 : cpt < 0x10000 ? 2 : 3;
    out += (char) (uint8_t) (0xf0 << (3 - n_cont) | cpt >> (6 * n_cont));
    for (int shift = 6 * (n_cont - 1); shift >= 0; shift -= 6) {
        out += (char) (0x80 | (cpt >> shift & 0x3f));
    }
}

std::string unicode_cpt_to_utf8(uint32_t cpt) {
    std::string result;
    utf8_append(result, cpt);
    return result;
}

uint32_t unicode_cpt_from_utf8(const std::string & utf8, size_t & offset) {
    assert(offset < utf8.size());
    uint32_t cpt;
    if (!utf8_decode(utf8, offset, cpt)) {
        throw std::invalid_argument((uint8_t) utf8[offset] < 0xf8 ? "invalid character" : "failed to convert utf8 to codepoint");
    }
    return cpt;
}

std::vector<uint32_t> unicode_cpts_from_utf8(const std::string & utf8) {
    std::vector<uint32_t> result;
    result.reserve(utf8.size());
    for (size_t offset = 0; offset < utf8.size(); ) {
        uint32_t cpt = 0xFFFD;
        if (!utf8_decode(utf8, offset, cpt)) {
            offset++;
        }
        result.push_back(cpt);
    }
    return result;
}

unicode_cpt_flags unicode_cpt_flags_from_cpt(const uint32_t cpt) {
    static const auto table = [] {
        std::vector<unicode_cpt_flags> flags(MAX_CODEPOINTS, unicode_cpt_flags::UNDEFINED);

        // each entry holds from its code point up to the code point of the next entry
        assert(unicode_ranges_flags.begin()->first == 0 && (unicode_ranges_flags.end() - 1)->first == MAX_CODEPOINTS);
        for (auto range = unicode_ranges_flags.begin(); range + 1 != unicode_ranges_flags.end(); ++range) {
            std::fill(flags.begin() + range->first, flags.begin() + (range + 1)->first, unicode_cpt_flags(range->second));
        }

        for (const uint32_t whitespace : unicode_set_whitespace) {
            flags[whitespace].is_whitespace = true;
        }
        for (const auto & upper_lower : unicode_map_lowercase) {
            flags[upper_lower.second].is_lowercase = true;
        }
        for (const auto & lower_upper : unicode_map_uppercase) {
            flags[lower_upper.second].is_uppercase = true;
        }
        for (const auto & range : unicode_ranges_nfd) {
            flags[range.nfd].is_nfd = true;
        }
        return flags;
    }();

    return cpt < table.size() ? table[cpt] : unicode_cpt_flags(unicode_cpt_flags::UNDEFINED);
}

unicode_cpt_flags unicode_cpt_flags_from_utf8(const std::string & utf8) {
    if (utf8.empty()) {
        return unicode_cpt_flags::UNDEFINED;
    }
    size_t offset = 0;
    return unicode_cpt_flags_from_cpt(unicode_cpt_from_utf8(utf8, offset));
}

uint32_t unicode_tolower(uint32_t cpt) {
    const auto it = std::lower_bound(unicode_map_lowercase.begin(), unicode_map_lowercase.end(), cpt,
        [](const std::pair<uint32_t, uint32_t> & upper_lower, uint32_t value) {
            return upper_lower.first < value;
        });
    return it != unicode_map_lowercase.end() && it->first == cpt ? it->second : cpt;
}

bool unicode_cpt_is_han(uint32_t cpt) {
    // CJK unified ideographs with their extensions A and B to F, and the compatibility ideographs
    static const std::pair<uint32_t, uint32_t> blocks[] = {
        { 0x3400,  0x4DBF  }, { 0x4E00,  0x9FFF  }, { 0xF900,  0xFAFF  },
        { 0x20000, 0x2A6DF }, { 0x2A700, 0x2EBEF }, { 0x2F800, 0x2FA1F },
    };
    for (const auto & block : blocks) {
        if (cpt <= block.second) {
            return cpt >= block.first;
        }
    }
    return false;
}

namespace {
struct byte_tables {
    std::array<std::string, 256>             utf8;
    std::unordered_map<std::string, uint8_t> from_utf8;
    std::vector<int>                         from_cpt; // -1: stands for no byte

    byte_tables() {
        uint32_t next_cpt = 256;
        for (uint32_t byte = 0; byte < 256; byte++) {
            const bool printable = (0x21 <= byte && byte <= 0x7E) || (0xA1 <= byte && byte <= 0xAC) || 0xAE <= byte;
            const uint32_t cpt = printable ? byte : next_cpt++;

            utf8[byte] = unicode_cpt_to_utf8(cpt);
            from_utf8[utf8[byte]] = byte;
            from_cpt.resize(std::max<size_t>(from_cpt.size(), cpt + 1), -1);
            from_cpt[cpt] = byte;
        }
    }
};
}

static const byte_tables & bytes() {
    static const byte_tables tables;
    return tables;
}

std::string unicode_byte_to_utf8(uint8_t byte) {
    return bytes().utf8[byte];
}

uint8_t unicode_utf8_to_byte(const std::string & utf8) {
    return bytes().from_utf8.at(utf8);
}

uint8_t unicode_cpt_to_byte(uint32_t cpt) {
    const auto & from_cpt = bytes().from_cpt;
    if (cpt >= from_cpt.size() || from_cpt[cpt] < 0) {
        throw std::out_of_range("unicode_cpt_to_byte: not a byte token code point");
    }
    return from_cpt[cpt];
}

std::vector<uint32_t> unicode_cpts_normalize_nfd(const std::vector<uint32_t> & cpts) {
    std::vector<uint32_t> result = cpts;
    for (uint32_t & cpt : result) {
        // the last range that starts at or before the code point
        const auto next = std::upper_bound(unicode_ranges_nfd.begin(), unicode_ranges_nfd.end(), cpt,
            [](uint32_t value, const range_nfd & range) {
                return value < range.first;
            });
        if (next != unicode_ranges_nfd.begin() && cpt <= (next - 1)->last) {
            cpt = (next - 1)->nfd;
        }
    }
    return result;
}

// Hangul syllables are composed of a leading consonant, a vowel and an optional trailing consonant by
// arithmetic (UAX #15) and have no entries in the tables.
static const uint32_t HANGUL_SYLLABLES = 0xAC00;
static const uint32_t HANGUL_LEADS     = 0x1100;
static const uint32_t HANGUL_VOWELS    = 0x1161;
static const uint32_t HANGUL_TRAILS    = 0x11A7; // one before the first trailing consonant
static const uint32_t N_HANGUL_LEADS   = 19;
static const uint32_t N_HANGUL_VOWELS  = 21;
static const uint32_t N_HANGUL_TRAILS  = 28; // with "no trailing consonant"
static const uint32_t N_HANGUL_SYLLABLES = N_HANGUL_LEADS * N_HANGUL_VOWELS * N_HANGUL_TRAILS;

static uint8_t combining_class(uint32_t cpt) {
    const auto it = unicode_combining_class.find(cpt);
    return it == unicode_combining_class.end() ? 0 : it->second;
}

static void decompose_canonical(uint32_t cpt, std::vector<uint32_t> & out) {
    const uint32_t syllable = cpt - HANGUL_SYLLABLES;
    if (syllable < N_HANGUL_SYLLABLES) {
        out.push_back(HANGUL_LEADS  + syllable / (N_HANGUL_VOWELS * N_HANGUL_TRAILS));
        out.push_back(HANGUL_VOWELS + syllable / N_HANGUL_TRAILS % N_HANGUL_VOWELS);
        if (syllable % N_HANGUL_TRAILS) {
            out.push_back(HANGUL_TRAILS + syllable % N_HANGUL_TRAILS);
        }
        return;
    }
    const auto it = unicode_decomposition.find(cpt);
    if (it == unicode_decomposition.end()) {
        out.push_back(cpt);
        return;
    }
    decompose_canonical(it->second.first, out);
    if (it->second.second) {
        decompose_canonical(it->second.second, out);
    }
}

// the code point that the pair composes to, or 0
static uint32_t compose_canonical(uint32_t first, uint32_t second) {
    const uint32_t lead = first - HANGUL_LEADS, vowel = second - HANGUL_VOWELS;
    if (lead < N_HANGUL_LEADS && vowel < N_HANGUL_VOWELS) {
        return HANGUL_SYLLABLES + (lead * N_HANGUL_VOWELS + vowel) * N_HANGUL_TRAILS;
    }
    const uint32_t syllable = first - HANGUL_SYLLABLES, trail = second - HANGUL_TRAILS;
    if (syllable < N_HANGUL_SYLLABLES && syllable % N_HANGUL_TRAILS == 0 && 0 < trail && trail < N_HANGUL_TRAILS) {
        return first + trail;
    }
    const auto it = unicode_composition.find(uint64_t(first) << 32 | second);
    return it == unicode_composition.end() ? 0 : it->second;
}

std::vector<uint32_t> unicode_cpts_normalize_nfc(const std::vector<uint32_t> & cpts) {
    std::vector<uint32_t> decomposed;
    decomposed.reserve(cpts.size());
    for (const uint32_t cpt : cpts) {
        decompose_canonical(cpt, decomposed);
    }

    // canonical order: the marks between two starters go by rising class, in their own order where it is equal
    auto is_mark = [](uint32_t cpt) { return combining_class(cpt) != 0; };
    for (auto it = decomposed.begin(); it != decomposed.end(); ) {
        const auto marks = std::find_if(it, decomposed.end(), is_mark);
        it = std::find_if_not(marks, decomposed.end(), is_mark);
        std::stable_sort(marks, it, [](uint32_t a, uint32_t b) {
            return combining_class(a) < combining_class(b);
        });
    }

    std::vector<uint32_t> result;
    result.reserve(decomposed.size());
    size_t  starter    = 0; // index in result of what the next code points may compose with
    uint8_t last_class = 0; // of the code point that was appended last
    for (const uint32_t cpt : decomposed) {
        const uint8_t cpt_class = combining_class(cpt);
        // a mark between the two that is not of a lower class blocks the composition
        const bool blocked = result.empty() || (last_class != 0 && last_class >= cpt_class);
        const uint32_t composed = blocked ? 0 : compose_canonical(result[starter], cpt);
        if (composed) {
            result[starter] = composed;
            continue;
        }
        if (cpt_class == 0) {
            starter = result.size();
        }
        result.push_back(cpt);
        last_class = cpt_class;
    }
    return result;
}

enum split_kind {
    SPLIT_GPT2,
    SPLIT_LLAMA3,
    SPLIT_K2_HORIZON,
    SPLIT_QWEN2,
    SPLIT_QWEN35,
    SPLIT_KIMI_K2,
    SPLIT_RAON,
    SPLIT_DIGIT_GROUPS,
    SPLIT_NEWLINES,
    SPLIT_REGEX, // none: goes to std::regex
};

#define RE_CONTRACTIONS "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
#define RE_WORD         "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
#define RE_SPACES       "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
#define RE_OTHER_SPACES "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*" RE_SPACES
#define RE_RAON_CJK     "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]"

// The regexes are compared as text, so each has to be what the vocabulary passes, byte for byte.
static const struct {
    const char * regex;
    split_kind   kind;
} k_custom_splits[] = {
    { "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",                         SPLIT_GPT2         },
    { "(?i:'s|'t|'re|'ve|'m|'ll|'d)" RE_WORD "|\\p{N}{1,3}" RE_OTHER_SPACES,                                     SPLIT_LLAMA3       },
    { RE_CONTRACTIONS RE_WORD "|\\p{N}{1,3}" RE_OTHER_SPACES,                                                    SPLIT_LLAMA3       },
    { RE_CONTRACTIONS RE_WORD "|\\p{N}" RE_OTHER_SPACES,                                                         SPLIT_QWEN2        },
    { RE_CONTRACTIONS "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" RE_SPACES, SPLIT_QWEN35  },
    { RE_CONTRACTIONS "|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|\\p{N}{1,3}" RE_OTHER_SPACES,   SPLIT_K2_HORIZON   },
    // the first regex of Kimi K2 stands for all of them
    { "\\p{Han}+",                                                                                               SPLIT_KIMI_K2      },
    { "\\p{AFMoE_digits}",                                                                                       SPLIT_DIGIT_GROUPS },
    { "\\d{1,3}(?=(?:\\d{3})*\\b)",                                                                              SPLIT_DIGIT_GROUPS },
    { "[^\\n]+|[\\n]+",                                                                                          SPLIT_NEWLINES     },
    { " ?" RE_RAON_CJK "+| ?(?:(?:(?!" RE_RAON_CJK ")\\p{L})\\p{M}*)+(?: (?:(?:(?!" RE_RAON_CJK ")\\p{L})\\p{M}*)+)*"
      "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*" RE_SPACES,                      SPLIT_RAON         },
};

namespace {
// one of the pieces that the regexes before left of the text: the code points [pos, end)
struct segment {
    static constexpr uint32_t NONE = 0xFFFFFFFF;

    const std::vector<uint32_t> & cpts;
    size_t pos;
    size_t end;
    size_t n_grouped_digits = 0; // Raon: digits after pos that go in threes

    // behind the end of the segment there is NONE, without any flag
    uint32_t cpt(size_t at) const {
        return at < end ? cpts[at] : NONE;
    }

    unicode_cpt_flags flags(size_t at) const {
        return at < end ? unicode_cpt_flags_from_cpt(cpts[at]) : unicode_cpt_flags{};
    }

    size_t n_digits(size_t at) const {
        size_t n = 0;
        while (flags(at + n).is_number) {
            n++;
        }
        return n;
    }
};
}

// The end of the token at seg.pos, as the first alternative of the regex that matches there ends it. The
// kinds share the order of their alternatives: contractions or CJK runs, words, digits, other code points,
// whitespace; where none matches the token is one code point.
static size_t token_end(split_kind kind, segment & seg) {
    const size_t   pos   = seg.pos;
    const uint32_t cpt   = seg.cpt(pos);
    const auto     flags = seg.flags(pos);

    const bool gpt2 = kind == SPLIT_GPT2;
    const bool kimi = kind == SPLIT_KIMI_K2;
    const bool raon = kind == SPLIT_RAON;

    // where the alternatives that take a leading space go on
    const size_t spaced = pos + (cpt == ' ');

    auto contraction_len = [&](size_t at) -> size_t {
        if (seg.cpt(at) != '\'') {
            return 0;
        }
        uint32_t c1 = seg.cpt(at + 1);
        uint32_t c2 = seg.cpt(at + 2);
        if (!gpt2) {
            c1 = unicode_tolower(c1);
            c2 = unicode_tolower(c2);
        }
        if (kind == SPLIT_K2_HORIZON && c1 == 0x017F) {
            c1 = 's'; // the long s folds to s
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return 2;
        }
        return ((c1 == 'r' || c1 == 'v') && c2 == 'e') || (c1 == 'l' && c2 == 'l') ? 3 : 0;
    };

    auto is_raon_cjk = [&](size_t at) {
        const uint32_t c = seg.cpt(at);
        return (0x4e00 <= c && c <= 0x9fa5) || (0x3040 <= c && c <= 0x30ff);
    };

    auto in_word = [&](size_t at) -> bool {
        const uint32_t c = seg.cpt(at);
        const auto     f = seg.flags(at);
        switch (kind) {
            case SPLIT_K2_HORIZON: return f.is_letter || f.is_accent_mark || c == 0x200C || c == 0x200D;
            case SPLIT_QWEN35:     return f.is_letter || f.is_accent_mark;
            case SPLIT_KIMI_K2:    return f.is_letter && !unicode_cpt_is_han(c);
            case SPLIT_RAON:       return f.is_letter && !is_raon_cjk(at);
            default:               return f.is_letter;
        }
    };

    auto is_other = [&](size_t at) -> bool {
        const auto f = seg.flags(at);
        return f.as_uint() && !(f.is_whitespace || f.is_letter || f.is_number || (kind == SPLIT_QWEN35 && f.is_accent_mark));
    };

    size_t end;

    if (kimi) {
        if (unicode_cpt_is_han(cpt)) {
            for (end = pos + 1; unicode_cpt_is_han(seg.cpt(end)); end++) {}
            return end;
        }
    } else if (raon) {
        if (is_raon_cjk(spaced)) {
            for (end = spaced + 1; is_raon_cjk(end); end++) {}
            return end;
        }
    } else if (const size_t len = contraction_len(pos)) {
        return pos + len;
    }

    if (gpt2 || raon) {
        if (in_word(spaced)) {
            end = spaced;
            do {
                end++;
                if (raon) {
                    // a letter keeps its marks, and one space joins two words
                    while (seg.flags(end).is_accent_mark) {
                        end++;
                    }
                    end += seg.cpt(end) == ' ' && in_word(end + 1);
                }
            } while (in_word(end));
            return end;
        }
    } else if (cpt != '\r' && cpt != '\n' && !flags.is_number && (in_word(pos) || in_word(pos + 1))) {
        for (end = pos + 1; in_word(end); end++) {}
        return kimi ? end + contraction_len(end) : end;
    }

    if (gpt2 ? seg.flags(spaced).is_number : flags.is_number) {
        switch (kind) {
            case SPLIT_GPT2:
                return spaced + seg.n_digits(spaced);
            case SPLIT_QWEN2:
            case SPLIT_QWEN35:
                return pos + 1;
            case SPLIT_RAON: {
                // groups of three from the right: the first group of a run takes what is over
                size_t n = 3;
                if (seg.n_grouped_digits == 0) {
                    seg.n_grouped_digits = seg.n_digits(pos);
                    n = (seg.n_grouped_digits + 2) % 3 + 1;
                }
                seg.n_grouped_digits -= n;
                return pos + n;
            }
            default:
                for (end = pos + 1; end < pos + 3 && seg.flags(end).is_number; end++) {}
                return end;
        }
    }

    if (is_other(spaced)) {
        for (end = spaced + 1; is_other(end); end++) {}
        while (!gpt2 && (seg.cpt(end) == '\r' || seg.cpt(end) == '\n' || (raon && seg.cpt(end) == '/'))) {
            end++;
        }
        return end;
    }

    size_t n_spaces   = 0;
    size_t line_end   = 0;
    for (; seg.flags(pos + n_spaces).is_whitespace; n_spaces++) {
        const uint32_t c = seg.cpt(pos + n_spaces);
        if (c == '\r' || c == '\n') {
            line_end = pos + n_spaces + 1;
        }
    }
    if (line_end > 0 && !gpt2) {
        return line_end;
    }
    if (n_spaces > 1 && seg.cpt(pos + n_spaces) != segment::NONE) {
        return pos + n_spaces - 1;
    }
    return pos + std::max<size_t>(n_spaces, 1);
}

// splits each piece of offsets code points further and returns the lengths of the new pieces
static std::vector<size_t> split_custom(split_kind kind, const std::vector<uint32_t> & cpts, const std::vector<size_t> & offsets) {
    std::vector<size_t> result;
    result.reserve(offsets.size());

    size_t start = 0;
    for (const size_t offset : offsets) {
        segment seg{ cpts, start, start + offset };
        start += offset;

        if (kind == SPLIT_NEWLINES) {
            while (seg.pos < seg.end) {
                const bool is_newline = cpts[seg.pos] == '\n';
                const size_t run = seg.pos;
                while (seg.pos < seg.end && (cpts[seg.pos] == '\n') == is_newline) {
                    seg.pos++;
                }
                result.push_back(seg.pos - run);
            }
        } else if (kind == SPLIT_DIGIT_GROUPS) {
            // Runs of digits are cut into groups of three from the right. What precedes a run stays with
            // its first group, and what follows the last run is a piece.
            size_t piece = seg.pos;
            while (seg.pos < seg.end) {
                const size_t n = seg.n_digits(seg.pos);
                for (size_t group_end = seg.pos + (n + 2) % 3 + 1; group_end <= seg.pos + n; group_end += 3) {
                    result.push_back(group_end - piece);
                    piece = group_end;
                }
                seg.pos += std::max<size_t>(n, 1);
            }
            if (piece < seg.end) {
                result.push_back(seg.end - piece);
            }
        } else {
            while (seg.pos < seg.end) {
                const size_t end = token_end(kind, seg);
                assert(seg.pos < end && end <= seg.end);
                result.push_back(end - seg.pos);
                seg.pos = end;
            }
        }
    }
    return result;
}

// std::regex knows no Unicode categories. A regex that uses them runs on "collapsed" text of one byte per code
// point, in which a code point above ASCII is the byte of its category, and has each \p{..} replaced by a
// class of that byte and the ASCII members of the category.
namespace {
struct category {
    int          flag;
    char         byte;
    const char * ascii; // as the inside of a regex class
};
}
static const category k_categories[] = {
    { unicode_cpt_flags::NUMBER,      '\xD1', "0-9"                             },
    { unicode_cpt_flags::LETTER,      '\xD2', "A-Za-z"                          },
    { unicode_cpt_flags::PUNCTUATION, '\xD3', "!-#%-*,-/:-;?-@\\[-\\]_\\{\\}"   },
    { unicode_cpt_flags::ACCENT_MARK, '\xD4', ""                                },
    { unicode_cpt_flags::SYMBOL,      '\xD5', "\\$\\+<->^`\\|\\~"               },
};
static const char COLLAPSED_OTHER      = '\xD0';
static const char COLLAPSED_WHITESPACE = '\x0B'; // \s of std::regex matches no whitespace above ASCII

static const std::pair<const char *, int> k_category_names[] = {
    { "\\p{N}",  unicode_cpt_flags::NUMBER      },
    { "\\p{L}",  unicode_cpt_flags::LETTER      },
    { "\\p{Lu}", unicode_cpt_flags::LETTER      },
    { "\\p{Ll}", unicode_cpt_flags::LETTER      },
    { "\\p{Lt}", unicode_cpt_flags::LETTER      },
    { "\\p{Lm}", unicode_cpt_flags::LETTER      },
    { "\\p{Lo}", unicode_cpt_flags::LETTER      },
    { "\\p{P}",  unicode_cpt_flags::PUNCTUATION },
    { "\\p{M}",  unicode_cpt_flags::ACCENT_MARK },
    { "\\p{S}",  unicode_cpt_flags::SYMBOL      },
};

static const category * find_category(int flag) {
    for (const auto & cat : k_categories) {
        if (cat.flag == flag) {
            return &cat;
        }
    }
    return nullptr;
}

static bool uses_categories(const std::string & regex) {
    for (const auto & name : k_category_names) {
        if (regex.find(name.first) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static std::string collapse_text(const std::vector<uint32_t> & cpts) {
    std::string text(cpts.size(), COLLAPSED_OTHER);
    for (size_t i = 0; i < cpts.size(); i++) {
        if (cpts[i] < 128) {
            text[i] = cpts[i];
            continue;
        }
        const auto flags = unicode_cpt_flags_from_cpt(cpts[i]);
        if (flags.is_whitespace) {
            text[i] = COLLAPSED_WHITESPACE;
        } else if (const category * cat = find_category(flags.category_flag())) {
            text[i] = cat->byte;
        }
    }
    return text;
}

static std::string collapse_regex(const std::string & regex) {
    if (std::any_of(regex.begin(), regex.end(), [](char c) { return (uint8_t) c >= 128; })) {
        throw std::runtime_error("Regex includes both unicode categories and non-ASCII characters - not supported");
    }

    std::string collapsed;
    bool in_class = false; // classes do not nest: a category inside one only adds its members
    for (size_t i = 0; i < regex.size(); i++) {
        const category * cat = nullptr;
        for (const auto & name : k_category_names) {
            const size_t len = strlen(name.first);
            if (regex.compare(i, len, name.first) == 0) {
                cat = find_category(name.second);
                i += len - 1;
                break;
            }
        }
        if (cat) {
            collapsed += in_class ? "" : "[";
            collapsed += cat->byte;
            collapsed += cat->ascii;
            collapsed += in_class ? "" : "]";
            continue;
        }

        const bool escaped = i > 0 && regex[i - 1] == '\\';
        if (regex[i] == '[' && !escaped) {
            in_class = true;
        } else if (regex[i] == ']' && !escaped) {
            in_class = false;
        }
        collapsed += regex[i];
    }
    return collapsed;
}

// as split_custom, with the matches of the regex and what lies between them as the new pieces
template <typename CharT>
static std::vector<size_t> split_regex(const std::basic_string<CharT> & text, const std::basic_string<CharT> & regex, const std::vector<size_t> & offsets) {
#ifdef _MSC_VER
    // optimize | nosubs runs into a bug of the regex of MSVC
    constexpr auto regex_flags = std::regex_constants::ECMAScript;
#else
    constexpr auto regex_flags = std::regex_constants::optimize | std::regex_constants::nosubs;
#endif
    using iterator = std::regex_iterator<typename std::basic_string<CharT>::const_iterator>;

    const std::basic_regex<CharT> expr(regex, regex_flags);

    std::vector<size_t> result;
    result.reserve(offsets.size());

    auto piece = text.begin();
    for (const size_t offset : offsets) {
        size_t done = 0;
        for (iterator match(piece, piece + offset, expr), none; match != none; ++match) {
            const size_t at = match->position();
            if (at > done) {
                result.push_back(at - done);
            }
            result.push_back(match->length());
            done = at + match->length();
        }
        if (done < offset) {
            result.push_back(offset - done);
        }
        piece += offset;
    }
    return result;
}

std::vector<std::string> unicode_regex_split(const std::string & text, const std::vector<std::string> & regex_exprs, bool byte_encode) {
    if (text.empty()) {
        return {};
    }

    const auto cpts = unicode_cpts_from_utf8(text);

    // lengths in code points of the pieces that the text is split into so far
    std::vector<size_t> offsets = { cpts.size() };

    for (const auto & regex_expr : regex_exprs) {
        split_kind kind = SPLIT_REGEX;
        for (const auto & custom : k_custom_splits) {
            if (regex_expr == custom.regex) {
                kind = custom.kind;
                break;
            }
        }
        if (kind != SPLIT_REGEX) {
            offsets = split_custom(kind, cpts, offsets);
            continue;
        }

        try {
            if (uses_categories(regex_expr)) {
                offsets = split_regex(collapse_text(cpts), collapse_regex(regex_expr), offsets);
            } else {
                const auto regex_cpts = unicode_cpts_from_utf8(regex_expr);

                std::wstring wtext(cpts.begin(), cpts.end());
                for (auto & wc : wtext) {
                    if (wc > 0x7F && unicode_cpt_flags_from_cpt(wc).is_whitespace) {
                        wc = COLLAPSED_WHITESPACE;
                    }
                }
                offsets = split_regex(wtext, std::wstring(regex_cpts.begin(), regex_cpts.end()), offsets);
            }
        } catch (std::regex_error & e) {
            fprintf(stderr, "Failed to process regex: '%s'\n", regex_expr.c_str());
            fprintf(stderr, "Regex error: %s\n", e.what());
            throw std::runtime_error("Failed to process regex");
        }
    }

    std::vector<std::string> words;
    words.reserve(offsets.size());

    size_t pos = 0;
    for (const size_t offset : offsets) {
        std::string word;
        for (const size_t end = pos + offset; pos < end; pos++) {
            utf8_append(word, cpts[pos]);
        }
        if (byte_encode) {
            std::string encoded;
            for (const char byte : word) {
                encoded += bytes().utf8[(uint8_t) byte];
            }
            word = std::move(encoded);
        }
        words.push_back(std::move(word));
    }
    return words;
}
