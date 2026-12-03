#include "llama-grammar.h"

#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

static const uint64_t MAX_REPETITIONS = 2000;
static const uint32_t MAX_DEPTH       = 256;
static const uint64_t UNBOUNDED       = UINT64_MAX;

//
// UTF-8
//

// one character of grammar text; stops early at the end of the text
static std::pair<uint32_t, const char *> text_char(const char * src) {
    const uint8_t lead = *src;
    const int     len  = lead < 0xC0 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    uint32_t      cp   = lead & ((1 << (8 - len)) - 1);
    const char *  p    = src + 1;
    for (; p < src + len && *p; p++) {
        cp = (cp << 6) + (*p & 0x3F);
    }
    return { cp, p };
}

// appends the code points of the 0-terminated src and a terminating 0 to out, returns the sequence src ends in
static llama_partial_utf8 decode_into(const char * src, llama_partial_utf8 partial, std::vector<uint32_t> & out) {
    const size_t out_start = out.size();
    const auto * p         = (const uint8_t *) src;
    uint32_t     value     = partial.value;
    int          n_remain  = partial.n_remain;

    auto invalid = [&]() {
        out.resize(out_start);
        out.push_back(0);
        return llama_partial_utf8 { 0, -1 };
    };

    for (; *p && n_remain > 0; p++, n_remain--) {
        if (*p >> 6 != 2) {
            return invalid();
        }
        value = (value << 6) + (*p & 0x3F);
    }
    if (partial.n_remain > 0 && n_remain == 0) {
        out.push_back(value);
    }

    while (*p) {
        const uint8_t lead = *p++;
        n_remain = lead < 0x80 ? 0 : lead < 0xC0 ? -1 : lead < 0xE0 ? 1 : lead < 0xF0 ? 2 : 3;
        if (n_remain < 0) {
            return invalid();
        }
        value = lead & ((1 << (7 - n_remain)) - 1);
        // continuation bytes are not validated here
        for (; *p && n_remain > 0; p++, n_remain--) {
            value = (value << 6) + (*p & 0x3F);
        }
        if (n_remain == 0) {
            out.push_back(value);
        }
    }
    out.push_back(0);
    return { value, n_remain };
}

std::pair<std::vector<uint32_t>, llama_partial_utf8> llama_grammar_decode_utf8(
        const std::string  & src,
        llama_partial_utf8   partial_start) {
    std::vector<uint32_t> code_points;
    code_points.reserve(src.size() + 1);
    const auto partial = decode_into(src.c_str(), partial_start, code_points);
    return std::make_pair(std::move(code_points), partial);
}

//
// GBNF text
//

[[noreturn]] static void fail(const std::string & what, const char * at) {
    throw std::runtime_error(what + at);
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static const char * parse_space(const char * pos, bool newline_ok) {
    for (;;) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else if (*pos == ' ' || *pos == '\t' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
            pos++;
        } else {
            return pos;
        }
    }
}

// end of the run of chars that is_part accepts; an empty run is an error
static const char * parse_run(const char * src, bool (*is_part)(char), const char * what) {
    const char * pos = src;
    while (is_part(*pos)) {
        pos++;
    }
    if (pos == src) {
        fail(std::string("expecting ") + what + " at ", src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    uint32_t value = 0;
    for (int i = 0; i < size; i++) {
        const char c = src[i];
        const int digit = is_digit_char(c)       ? c - '0'
                        : 'a' <= c && c <= 'f'   ? c - 'a' + 10
                        : 'A' <= c && c <= 'F'   ? c - 'A' + 10
                        :                          -1;
        if (digit < 0) {
            fail("expecting " + std::to_string(size) + " hex chars at ", src);
        }
        value = value << 4 | digit;
    }
    return { value, src + size };
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (!*src) {
        throw std::runtime_error("unexpected end of input");
    }
    if (*src != '\\') {
        return text_char(src);
    }
    const char esc = src[1];
    switch (esc) {
        case 'x': return parse_hex(src + 2, 2);
        case 'u': return parse_hex(src + 2, 4);
        case 'U': return parse_hex(src + 2, 8);
        case 't': return { '\t', src + 2 };
        case 'r': return { '\r', src + 2 };
        case 'n': return { '\n', src + 2 };
    }
    if (esc && strchr("\\\"[]-", esc)) {
        return { esc, src + 2 };
    }
    fail("unknown escape at ", src);
}

static std::pair<uint32_t, const char *> parse_token_id(const char * src) {
    const char * end = parse_run(src, is_digit_char, "integer");
    const unsigned long id = std::stoul(std::string(src, end));
    if (id > std::numeric_limits<uint32_t>::max()) {
        fail("parsed token id is too big at ", src);
    }
    return { (uint32_t) id, end };
}

static void expect(const char * pos, char c) {
    if (*pos != c) {
        fail(std::string("expecting '") + c + "' at ", pos);
    }
}

// <[id,id-id,...]> or <text of one token>
static const char * parse_token(const llama_vocab * vocab, const char * src, llama_gretype type, llama_grammar_rule & rule) {
    expect(src, '<');
    const char * pos = src + 1;

    if (*pos == '[') {
        for (bool first = true; first || *pos == ','; first = false) {
            const auto low = parse_token_id(pos + 1);
            pos = low.second;
            rule.push_back({ first ? type : LLAMA_GRETYPE_TOKEN_ALT, low.first });
            if (*pos == '-') {
                const auto high = parse_token_id(++pos);
                if (high.first < low.first) {
                    fail("invalid token range at ", pos);
                }
                pos = high.second;
                rule.push_back({ LLAMA_GRETYPE_TOKEN_RNG_UPPER, high.first });
            }
        }
        expect(pos, ']');
        expect(pos + 1, '>');
        return pos + 2;
    }

    if (vocab == nullptr) {
        fail("no vocab to parse token at ", src);
    }
    while (*pos && *pos != '>') {
        pos++;
    }
    expect(pos, '>');
    pos++;

    llama_token tokens[2];
    if (llama_tokenize(vocab, src, (int32_t) (pos - src), tokens, 2, false, true) != 1) {
        throw std::runtime_error("invalid token '" + std::string(src, pos) + "'");
    }
    rule.push_back({ type, (uint32_t) tokens[0] });
    return pos;
}

static bool is_char_type(llama_gretype type) {
    return LLAMA_GRETYPE_CHAR <= type && type <= LLAMA_GRETYPE_CHAR_ANY;
}

static bool is_token_type(llama_gretype type) {
    return type >= LLAMA_GRETYPE_TOKEN;
}

static bool is_alternate_end(const llama_grammar_element * pos) {
    return pos->type == LLAMA_GRETYPE_END || pos->type == LLAMA_GRETYPE_ALT;
}

static void print_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fputc(c, file);
    } else {
        fprintf(file, "<U+%04X>", c);
    }
}

static void print_rule(
        FILE * file,
        uint32_t rule_id,
        const llama_grammar_rule & rule,
        const std::map<uint32_t, std::string> & names) {
    const std::string id = std::to_string(rule_id);
    if (rule.empty() || rule.back().type != LLAMA_GRETYPE_END) {
        throw std::runtime_error("malformed rule, does not end with LLAMA_GRETYPE_END: " + id);
    }
    fprintf(file, "%s ::= ", names.at(rule_id).c_str());

    for (size_t i = 0; i + 1 < rule.size(); i++) {
        const auto elem = rule[i];
        const auto next = rule[i + 1].type;

        auto continues = [&](bool (*same_kind)(llama_gretype), const char * type_name, const char * kind) {
            if (i == 0 || !same_kind(rule[i - 1].type)) {
                throw std::runtime_error(
                        std::string(type_name) + " without preceding " + kind + ": " + id + "," + std::to_string(i));
            }
        };

        switch (elem.type) {
            case LLAMA_GRETYPE_END:
                throw std::runtime_error("unexpected end of rule: " + id + "," + std::to_string(i));
            case LLAMA_GRETYPE_ALT:
                fputs("| ", file);
                break;
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "%s ", names.at(elem.value).c_str());
                break;
            case LLAMA_GRETYPE_CHAR:
            case LLAMA_GRETYPE_CHAR_NOT:
                fputs(elem.type == LLAMA_GRETYPE_CHAR ? "[" : "[^", file);
                print_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                continues(is_char_type, "LLAMA_GRETYPE_CHAR_RNG_UPPER", "char");
                fputc('-', file);
                print_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ALT:
                continues(is_char_type, "LLAMA_GRETYPE_CHAR_ALT", "char");
                print_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ANY:
                fputc('.', file);
                break;
            case LLAMA_GRETYPE_TOKEN:
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "%s<[%u", elem.type == LLAMA_GRETYPE_TOKEN ? "" : "!", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_RNG_UPPER:
                continues(is_token_type, "LLAMA_GRETYPE_TOKEN_RNG_UPPER", "token");
                fprintf(file, "-%u", elem.value);
                break;
            case LLAMA_GRETYPE_TOKEN_ALT:
                continues(is_token_type, "LLAMA_GRETYPE_TOKEN_ALT", "token");
                fprintf(file, ",%u", elem.value);
                break;
        }

        if (is_token_type(elem.type) && next != LLAMA_GRETYPE_TOKEN_ALT && next != LLAMA_GRETYPE_TOKEN_RNG_UPPER) {
            fputs("]> ", file);
        }
        if (is_char_type(elem.type) && next != LLAMA_GRETYPE_CHAR_ALT && next != LLAMA_GRETYPE_CHAR_RNG_UPPER &&
                next != LLAMA_GRETYPE_CHAR_ANY) {
            fputs("] ", file);
        }
    }
    fputc('\n', file);
}

size_t llama_grammar_trigger_pattern::find(const std::string & input) const {
    // a pattern anchored at both ends has to match the whole input
    const bool whole = !pattern.empty() && pattern.front() == '^' && pattern.back() == '$';

    std::smatch match;
    if (!(whole ? std::regex_match(input, match, regex) : std::regex_search(input, match, regex))) {
        return std::string::npos;
    }
    for (size_t group = 1; group < match.size(); group++) {
        if (match.length(group) > 0) {
            return match.position(group);
        }
    }
    return match.position(0);
}

//
// parser
//

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    return symbol_ids.emplace(std::string(src, len), (uint32_t) symbol_ids.size()).first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    const uint32_t id = symbol_ids.size();
    symbol_ids[base_name + '_' + std::to_string(id)] = id;
    return id;
}

void llama_grammar_parser::add_rule(uint32_t rule_id, const llama_grammar_rule & rule) {
    if (rules.size() <= rule_id) {
        rules.resize(rule_id + 1);
    }
    rules[rule_id] = rule;
}

const char * llama_grammar_parser::parse_alternates(
        const char        * src,
        const std::string & rule_name,
        uint32_t            rule_id,
        bool                is_nested,
        uint32_t            depth) {
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested, depth);
    while (*pos == '|') {
        rule.push_back({ LLAMA_GRETYPE_ALT, 0 });
        pos = parse_sequence(parse_space(pos + 1, true), rule_name, rule, is_nested, depth);
    }
    rule.push_back({ LLAMA_GRETYPE_END, 0 });
    add_rule(rule_id, rule);
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested,
        uint32_t           depth) {
    const char * pos = src;

    // the item a repetition operator applies to starts here; n_item_rules is how many rules it stands for
    size_t   item_start   = rule.size();
    uint64_t n_item_rules = 1;

    auto begin_item = [&]() {
        item_start   = rule.size();
        n_item_rules = 1;
    };
    auto skip_space = [&](const char * p) {
        return parse_space(p, is_nested);
    };
    auto end_of_input = [&]() {
        if (!*pos) {
            throw std::runtime_error("unexpected end of input");
        }
    };

    // S{m,n} becomes m copies of S and a chain of n-m rules  S' ::= S S'' |  (the last without a reference);
    // S{m,} becomes m copies of S and one rule  S' ::= S S' |
    auto repeat = [&](uint64_t min_times, uint64_t max_times) {
        if (item_start == rule.size()) {
            fail("expecting preceding item to */+/?/{ at ", pos);
        }
        const bool bounded = max_times != UNBOUNDED;
        const llama_grammar_rule item(rule.begin() + item_start, rule.end());

        const uint64_t n_copies = bounded && max_times > 0 ? max_times : std::max<uint64_t>(min_times, 1);
        if (n_item_rules * n_copies > MAX_REPETITIONS) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        if (min_times == 0) {
            rule.resize(item_start);
        }
        for (uint64_t i = 1; i < min_times; i++) {
            rule.insert(rule.end(), item.begin(), item.end());
        }

        const uint64_t n_optional = bounded ? max_times - min_times : 1;
        uint32_t tail_id = 0;
        for (uint64_t i = 0; i < n_optional; i++) {
            const uint32_t id = generate_symbol_id(rule_name);
            llama_grammar_rule tail(item);
            if (!bounded || i > 0) {
                tail.push_back({ LLAMA_GRETYPE_RULE_REF, bounded ? tail_id : id });
            }
            tail.push_back({ LLAMA_GRETYPE_ALT, 0 });
            tail.push_back({ LLAMA_GRETYPE_END, 0 });
            add_rule(id, tail);
            tail_id = id;
        }
        if (n_optional > 0) {
            rule.push_back({ LLAMA_GRETYPE_RULE_REF, tail_id });
        }
        n_item_rules *= n_copies;
        GGML_ASSERT(n_item_rules >= 1);
    };

    auto parse_count = [&]() {
        const char * end = parse_run(pos, is_digit_char, "integer");
        const uint64_t count = std::stoull(std::string(pos, end));
        pos = skip_space(end);
        return count;
    };

    for (;;) {
        const char c = *pos;
        if (c == '"') {
            pos++;
            begin_item();
            while (*pos != '"') {
                end_of_input();
                const auto chr = parse_char(pos);
                pos = chr.second;
                rule.push_back({ LLAMA_GRETYPE_CHAR, chr.first });
            }
            pos = skip_space(pos + 1);
        } else if (c == '[') {
            const bool negated = *++pos == '^';
            pos += negated;
            begin_item();
            while (*pos != ']') {
                end_of_input();
                const auto chr = parse_char(pos);
                pos = chr.second;
                rule.push_back({
                    item_start < rule.size() ? LLAMA_GRETYPE_CHAR_ALT : negated ? LLAMA_GRETYPE_CHAR_NOT : LLAMA_GRETYPE_CHAR,
                    chr.first });
                if (pos[0] == '-' && pos[1] != ']') {
                    pos++;
                    end_of_input();
                    const auto upper = parse_char(pos);
                    pos = upper.second;
                    rule.push_back({ LLAMA_GRETYPE_CHAR_RNG_UPPER, upper.first });
                }
            }
            pos = skip_space(pos + 1);
        } else if (c == '<' || c == '!') {
            begin_item();
            pos = skip_space(parse_token(vocab, pos + (c == '!'), c == '!' ? LLAMA_GRETYPE_TOKEN_NOT : LLAMA_GRETYPE_TOKEN, rule));
        } else if (is_word_char(c)) {
            const char * name_end = parse_run(pos, is_word_char, "name");
            const uint32_t ref_id = get_symbol_id(pos, name_end - pos);
            pos = skip_space(name_end);
            begin_item();
            rule.push_back({ LLAMA_GRETYPE_RULE_REF, ref_id });
        } else if (c == '(') {
            if (depth >= MAX_DEPTH) {
                throw std::runtime_error("grammar recursion depth limit exceeded (max " + std::to_string(MAX_DEPTH) + "), please reduce nesting depth");
            }
            const uint32_t n_symbols_before = symbol_ids.size();
            const uint32_t group_id = generate_symbol_id(rule_name);
            pos = parse_alternates(parse_space(pos + 1, true), rule_name, group_id, true, depth + 1);
            item_start   = rule.size();
            n_item_rules = std::max(1u, (uint32_t) symbol_ids.size() - n_symbols_before);
            rule.push_back({ LLAMA_GRETYPE_RULE_REF, group_id });
            expect(pos, ')');
            pos = skip_space(pos + 1);
        } else if (c == '.') {
            begin_item();
            rule.push_back({ LLAMA_GRETYPE_CHAR_ANY, 0 });
            pos = skip_space(pos + 1);
        } else if (c == '*' || c == '+' || c == '?') {
            pos = skip_space(pos + 1);
            repeat(c == '+', c == '?' ? 1 : UNBOUNDED);
        } else if (c == '{') {
            pos = skip_space(pos + 1);
            if (!is_digit_char(*pos)) {
                fail("expecting an int at ", pos);
            }
            const uint64_t min_times = parse_count();
            uint64_t       max_times = UNBOUNDED;

            if (*pos == '}') {
                max_times = min_times;
            } else if (*pos == ',') {
                pos = skip_space(pos + 1);
                if (is_digit_char(*pos)) {
                    max_times = parse_count();
                }
                expect(pos, '}');
            } else {
                fail("expecting ',' at ", pos);
            }
            pos = skip_space(pos + 1);

            if (min_times > MAX_REPETITIONS) {
                throw std::runtime_error("number of repetitions exceeds sane defaults, please reduce the number of repetitions");
            }
            // an upper bound above the limit counts as no upper bound
            if (max_times > MAX_REPETITIONS) {
                max_times = UNBOUNDED;
            }
            if (max_times < min_times) {
                throw std::runtime_error("incorrect number of repetitions");
            }
            repeat(min_times, max_times);
        } else {
            return pos;
        }
    }
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_run(src, is_word_char, "name");
    const char * pos      = parse_space(name_end, false);
    const std::string name(src, name_end);
    const uint32_t rule_id = get_symbol_id(src, name.size());

    if (strncmp(pos, "::=", 3) != 0) {
        fail("expecting ::= at ", pos);
    }
    pos = parse_alternates(parse_space(pos + 3, true), name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        fail("expecting newline or end at ", pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        for (const char * pos = parse_space(src, true); *pos; ) {
            pos = parse_rule(pos);
        }
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type != LLAMA_GRETYPE_RULE_REF || (elem.value < rules.size() && !rules[elem.value].empty())) {
                    continue;
                }
                for (const auto & symbol : symbol_ids) {
                    if (symbol.second == elem.value) {
                        throw std::runtime_error("Undefined rule identifier '" + symbol.first + "'");
                    }
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }
    return true;
}

void llama_grammar_parser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> names;
        for (const auto & symbol : symbol_ids) {
            names[symbol.second] = symbol.first;
        }
        for (size_t i = 0; i < rules.size(); i++) {
            print_rule(file, (uint32_t) i, rules[i], names);
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

llama_grammar_stack llama_grammar_parser::c_rules() const {
    llama_grammar_stack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

//
// matching
//

// pos starts a char set or a token set: whether the set (negated or not) accepts some value of [lo, hi],
// and the element that follows the set
static inline std::pair<bool, const llama_grammar_element *> match_set(
        const llama_grammar_element * pos, uint32_t lo, uint32_t hi) {
    const auto type      = pos->type;
    const bool of_tokens = is_token_type(type);
    const bool negated   = type == LLAMA_GRETYPE_CHAR_NOT || type == LLAMA_GRETYPE_TOKEN_NOT;
    GGML_ASSERT(negated || type == LLAMA_GRETYPE_CHAR || type == LLAMA_GRETYPE_CHAR_ANY || type == LLAMA_GRETYPE_TOKEN);

    const auto upper = of_tokens ? LLAMA_GRETYPE_TOKEN_RNG_UPPER : LLAMA_GRETYPE_CHAR_RNG_UPPER;
    const auto more  = of_tokens ? LLAMA_GRETYPE_TOKEN_ALT       : LLAMA_GRETYPE_CHAR_ALT;

    bool found = type == LLAMA_GRETYPE_CHAR_ANY;
    do {
        const uint32_t first = pos->value;
        const uint32_t last  = pos[1].type == upper ? (++pos)->value : first;
        found = found || (first <= hi && lo <= last);
        pos++;
    } while (pos->type == more);

    return { found != negated, pos };
}

// whether some completion of the partial sequence can match the char set at pos
static bool match_partial_char(const llama_grammar_element * pos, llama_partial_utf8 partial) {
    const int n_remain = partial.n_remain;

    // invalid, or an overlong encoding of a 7-bit char
    if (n_remain < 0 || (n_remain == 1 && partial.value < 2)) {
        return false;
    }

    uint32_t       low  = partial.value << (n_remain * 6);
    const uint32_t high = low | ((1 << (n_remain * 6)) - 1);
    if (low == 0 && n_remain >= 2) {
        // the smallest code point that needs this many bytes
        low = n_remain == 2 ? 1 << 11 : 1 << 16;
    }
    return match_set(pos, low, high).first;
}

static std::vector<std::pair<uint32_t, uint32_t>> opaque_token_ranges(const llama_grammar_rules & rules) {
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto & rule : rules) {
        for (size_t i = 0; i < rule.size(); i++) {
            const auto type = rule[i].type;
            if (type == LLAMA_GRETYPE_TOKEN || type == LLAMA_GRETYPE_TOKEN_NOT || type == LLAMA_GRETYPE_TOKEN_ALT) {
                const bool is_range = i + 1 < rule.size() && rule[i + 1].type == LLAMA_GRETYPE_TOKEN_RNG_UPPER;
                ranges.emplace_back(rule[i].value, rule[i + is_range].value);
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());

    size_t n = 0;
    for (const auto & r : ranges) {
        if (n > 0 && r.first <= (uint64_t) ranges[n - 1].second + 1) {
            ranges[n - 1].second = std::max(ranges[n - 1].second, r.second);
        } else {
            ranges[n++] = r;
        }
    }
    ranges.resize(n);
    return ranges;
}

bool llama_grammar_is_opaque(const llama_grammar & grammar, llama_token token) {
    const auto & ranges = grammar.opaque_tokens;
    const auto   id     = (uint32_t) token;
    auto after = std::upper_bound(ranges.begin(), ranges.end(), std::make_pair(id, UINT32_MAX));
    return after != ranges.begin() && after[-1].second >= id;
}

// calls f with the first element of each alternate of the rule that starts at pos
template <typename F>
static void for_each_alternate(const llama_grammar_element * pos, F && f) {
    for (;; pos++) {
        f(pos);
        while (!is_alternate_end(pos)) {
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_END) {
            return;
        }
    }
}

// expands the rule references on top of stack: appends to out the stacks that have a char set or a token set
// on top, or are empty, without the ones out already holds
static void advance_stack(
        const llama_grammar_rules & rules,
        llama_grammar_stack         stack,
        llama_grammar_stacks      & out) {
    // last in, first out: the order of the stacks in out depends on it
    std::vector<llama_grammar_stack> todo;
    std::set<llama_grammar_stack>    expanded;

    for (;;) {
        const auto * top = stack.empty() ? nullptr : stack.back();

        if (top && top->type == LLAMA_GRETYPE_RULE_REF) {
            const auto inserted = expanded.insert(std::move(stack));
            if (inserted.second) {
                const llama_grammar_stack & cur = *inserted.first;
                for_each_alternate(rules[top->value].data(), [&](const llama_grammar_element * alt) {
                    llama_grammar_stack next(cur.begin(), cur.end() - 1);
                    if (!is_alternate_end(top + 1)) {
                        next.push_back(top + 1);
                    }
                    if (!is_alternate_end(alt)) {
                        next.push_back(alt);
                    }
                    todo.push_back(std::move(next));
                });
            }
        } else {
            if (top && top->type != LLAMA_GRETYPE_CHAR && top->type != LLAMA_GRETYPE_CHAR_NOT && top->type != LLAMA_GRETYPE_CHAR_ANY &&
                    top->type != LLAMA_GRETYPE_TOKEN && top->type != LLAMA_GRETYPE_TOKEN_NOT) {
                // a stack never rests on the end of an alternate or inside a set
                GGML_ABORT("fatal error");
            }
            if (std::find(out.begin(), out.end(), stack) == out.end()) {
                out.push_back(std::move(stack));
            }
        }

        if (todo.empty()) {
            return;
        }
        stack = std::move(todo.back());
        todo.pop_back();
    }
}

// replaces the top of stack by the element after its set (when the alternate goes on) and advances
static void advance_past(
        const llama_grammar_rules   & rules,
        const llama_grammar_stack   & stack,
        const llama_grammar_element * after,
        llama_grammar_stacks        & out) {
    llama_grammar_stack next(stack.begin(), stack.end() - 1);
    if (!is_alternate_end(after)) {
        next.push_back(after);
    }
    advance_stack(rules, std::move(next), out);
}

// Left factoring: a rule with four alternates or more that share a prefix becomes  prefix rule'  with
// rule' ::= suffix | suffix | ...  so that the prefix is matched by one stack instead of one per alternate.
// When every alternate of a given rule is a reference to a rule with one alternate, the prefix is looked
// for in those rules.
static void left_factor(llama_grammar_rules & rules) {
    struct span {
        size_t rule, begin, end;
    };
    auto alternate_end = [&](size_t rule, size_t from) {
        while (!is_alternate_end(&rules[rule][from])) {
            from++;
        }
        return from;
    };
    auto at = [&](const span & s, size_t i) -> const llama_grammar_element & {
        return rules[s.rule][s.begin + i];
    };

    // rules added here get factored too, but their references are not followed: that could go on forever
    const size_t n_given = rules.size();

    for (bool changed = true; changed; ) {
        changed = false;

        for (size_t ri = 0, n_rules = rules.size(); ri < n_rules; ri++) {
            std::vector<span> alts;
            for (size_t begin = 0; begin < rules[ri].size(); ) {
                const size_t end = alternate_end(ri, begin);
                alts.push_back({ ri, begin, end });
                begin = end + 1;
            }
            if (alts.size() < 4) {
                continue;
            }

            std::vector<span> bodies;
            for (const auto & alt : alts) {
                const auto & ref = at(alt, 0);
                if (ri >= n_given || alt.end - alt.begin != 1 || ref.type != LLAMA_GRETYPE_RULE_REF || ref.value >= rules.size()) {
                    break;
                }
                const size_t end = alternate_end(ref.value, 0);
                if (rules[ref.value][end].type != LLAMA_GRETYPE_END) {
                    break;
                }
                bodies.push_back({ ref.value, 0, end });
            }
            if (bodies.size() != alts.size()) {
                bodies = alts;
            }

            auto shared = [&](size_t i) {
                for (const auto & body : bodies) {
                    if (body.begin + i >= body.end || at(body, i).type != at(bodies[0], i).type || at(body, i).value != at(bodies[0], i).value) {
                        return false;
                    }
                }
                return true;
            };
            size_t prefix = 0;
            while (shared(prefix)) {
                prefix++;
            }
            // a char set is not split
            for (const auto & body : bodies) {
                while (prefix > 0 && (at(body, prefix).type == LLAMA_GRETYPE_CHAR_ALT || at(body, prefix).type == LLAMA_GRETYPE_CHAR_RNG_UPPER)) {
                    prefix--;
                }
            }
            if (prefix == 0) {
                continue;
            }

            llama_grammar_rule head(&at(bodies[0], 0), &at(bodies[0], prefix));
            head.push_back({ LLAMA_GRETYPE_RULE_REF, (uint32_t) rules.size() });
            head.push_back({ LLAMA_GRETYPE_END, 0 });

            llama_grammar_rule suffixes;
            for (const auto & body : bodies) {
                suffixes.insert(suffixes.end(), &at(body, prefix), &at(body, body.end - body.begin));
                suffixes.push_back({ LLAMA_GRETYPE_ALT, 0 });
            }
            suffixes.back().type = LLAMA_GRETYPE_END;

            rules.push_back(std::move(suffixes));
            rules[ri] = std::move(head);
            changed = true;
        }
    }
}

struct left_recursion_check {
    const llama_grammar_rules & rules;
    std::vector<bool> visited, in_progress, may_be_empty;

    left_recursion_check(const llama_grammar_rules & rules)
        : rules(rules), visited(rules.size()), in_progress(rules.size()), may_be_empty(rules.size()) {}

    bool visit(size_t ri, uint32_t depth = 0) {
        if (in_progress[ri]) {
            return true;
        }
        if (depth > MAX_DEPTH) {
            throw std::runtime_error("grammar rules are chained more than " + std::to_string(MAX_DEPTH) + " levels deep");
        }
        in_progress[ri] = true;

        const auto & rule = rules[ri];

        for (size_t i = 0; i < rule.size() && !may_be_empty[ri]; i++) {
            may_be_empty[ri] = is_alternate_end(&rule[i]) && (i == 0 || is_alternate_end(&rule[i - 1]));
        }

        // follow the references an alternate can start with: the first one, and the next ones while the
        // rules before them may be empty
        bool leftmost = true;
        for (const auto & elem : rule) {
            if (elem.type == LLAMA_GRETYPE_RULE_REF && leftmost) {
                if (visit(elem.value, depth + 1)) {
                    return true;
                }
                leftmost = may_be_empty[elem.value];
            } else {
                leftmost = is_alternate_end(&elem);
            }
        }

        in_progress[ri] = false;
        visited[ri]     = true;
        return false;
    }
};

const llama_grammar_rules & llama_grammar_get_rules(const struct llama_grammar * grammar) {
    return *grammar->rules;
}

llama_grammar_stacks & llama_grammar_get_stacks(struct llama_grammar * grammar) {
    return grammar->stacks;
}

static void accept_chr(
        const llama_grammar_rules & rules,
        const llama_grammar_stack & stack,
        uint32_t                    chr,
        llama_grammar_stacks      & out) {
    if (stack.empty() || is_token_type(stack.back()->type)) {
        return;
    }
    const auto match = match_set(stack.back(), chr, chr);
    if (match.first) {
        advance_past(rules, stack, match.second, out);
    }
}

void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr) {
    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar->stacks.size());

    for (const auto & stack : grammar->stacks) {
        accept_chr(*grammar->rules, stack, chr, stacks_new);
    }
    grammar->stacks = std::move(stacks_new);
}

// The candidates that none of the stacks accepts. Each stack narrows what the stacks before it rejected: it
// rejects some candidates at once and the others when the stacks that follow the next code point reject them,
// in that order. Iterative, one frame per code point, because a token of a model file can be long.
static llama_grammar_candidates reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    GGML_ASSERT(!stacks.empty());

    using indices = std::vector<uint32_t>;

    struct frame {
        llama_grammar_stacks stacks;
        size_t  n_done;   // stacks that have narrowed left
        indices left;     // candidates that reach this code point and that stacks[0, n_done) reject
        indices rejected; // what stacks[n_done] rejects at this code point, while the next frame is open
    };

    std::vector<frame> frames;
    frames.push_back({ stacks, 0, indices(candidates.size()), {} });
    std::iota(frames[0].left.begin(), frames[0].left.end(), 0u);

    for (;;) {
        const size_t depth = frames.size() - 1;
        frame & cur = frames.back();

        if (cur.n_done == cur.stacks.size() || cur.left.empty()) {
            if (depth == 0) {
                break;
            }
            frame & parent = frames[depth - 1];
            parent.rejected.insert(parent.rejected.end(), cur.left.begin(), cur.left.end());
            parent.left.swap(parent.rejected);
            parent.rejected.clear();
            parent.n_done++;
            frames.pop_back();
            continue;
        }

        const auto & stack = cur.stacks[cur.n_done];
        const auto * top   = stack.empty() ? nullptr : stack.back();

        indices rejected, matched;
        rejected.reserve(cur.left.size());

        if (!top || is_token_type(top->type)) {
            // a token set takes a whole token by its id; otherwise the candidate has to end here
            const bool by_id = top && depth == 0;
            for (const uint32_t i : cur.left) {
                const auto & tok = candidates[i];
                const bool accepted = by_id
                    ? tok.partial_utf8.n_remain >= 0 && match_set(top, tok.id, tok.id).first
                    : tok.code_points[depth] == 0 && tok.partial_utf8.n_remain == 0;
                if (!accepted) {
                    rejected.push_back(i);
                }
            }
        } else {
            for (const uint32_t i : cur.left) {
                const auto &   tok = candidates[i];
                const uint32_t chr = tok.code_points[depth];
                if (tok.opaque) {
                    rejected.push_back(i);
                } else if (chr == 0) {
                    if (tok.partial_utf8.n_remain != 0 && !match_partial_char(top, tok.partial_utf8)) {
                        rejected.push_back(i);
                    }
                } else if (match_set(top, chr, chr).first) {
                    matched.push_back(i);
                } else {
                    rejected.push_back(i);
                }
            }
        }

        if (matched.empty()) {
            cur.left = std::move(rejected);
            cur.n_done++;
            continue;
        }

        llama_grammar_stacks next_stacks;
        advance_past(rules, stack, match_set(top, 0, 0).second, next_stacks);
        cur.rejected = std::move(rejected);
        frames.push_back({ std::move(next_stacks), 0, std::move(matched), {} });
    }

    llama_grammar_candidates rejects;
    rejects.reserve(frames[0].left.size());
    for (const uint32_t i : frames[0].left) {
        rejects.push_back(candidates[i]);
    }
    return rejects;
}

llama_grammar_candidates llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates) {
    return reject_candidates(rules, { stack }, candidates);
}

//
// grammar
//

// copies the rules, factors them and positions the stacks at the start rule; logs and returns null for a
// grammar that is not supported
static llama_grammar * grammar_from_rules(
        const llama_vocab            * vocab,
        const llama_grammar_element * const * rules,
        size_t                         n_rules,
        size_t                         start_rule_index,
        bool                           from_text) {
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        const auto * end = rules[i];
        while (end->type != LLAMA_GRETYPE_END) {
            end++;
        }
        vec_rules[i].assign(rules[i], end);
        vec_rules[i].push_back({ LLAMA_GRETYPE_END, 0 });
    }

    if (!from_text) {
        for (size_t i = 0; i < n_rules; i++) {
            for (const auto & elem : vec_rules[i]) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF && elem.value >= n_rules) {
                    LLAMA_LOG_ERROR("invalid grammar: rule %zu references undefined rule %u\n", i, elem.value);
                    return nullptr;
                }
            }
        }
    }

    left_factor(vec_rules);

    try {
        left_recursion_check check(vec_rules);
        for (size_t i = 0; i < vec_rules.size(); i++) {
            if (!check.visited[i] && check.visit(i)) {
                LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu%s", i, from_text ? "\n" : "");
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    llama_grammar_stacks stacks;
    for_each_alternate(vec_rules[start_rule_index].data(), [&](const llama_grammar_element * alt) {
        llama_grammar_stack stack;
        if (!is_alternate_end(alt)) {
            stack.push_back(alt);
        }
        advance_stack(vec_rules, std::move(stack), stacks);
    });

    // moving the rules keeps the elements the stacks point to in place
    auto * grammar = new llama_grammar {
        vocab,
        std::make_shared<const llama_grammar_rules>(std::move(vec_rules)),
        std::move(stacks),
        {}, false, false, {}, {}, {}, {}, {},
    };
    grammar->opaque_tokens = opaque_token_ranges(*grammar->rules);
    return grammar;
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index) {
    return grammar_from_rules(vocab, rules, n_rules, start_rule_index, false);
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    llama_grammar_parser parser(vocab);

    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        LLAMA_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    const auto root = parser.symbol_ids.find(grammar_root);
    if (root == parser.symbol_ids.end()) {
        LLAMA_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    const auto c_rules = parser.c_rules();
    std::unique_ptr<llama_grammar> grammar(grammar_from_rules(vocab, c_rules.data(), c_rules.size(), root->second, true));
    if (!grammar) {
        return nullptr;
    }

    grammar->lazy             = lazy;
    grammar->awaiting_trigger = lazy;

    GGML_ASSERT(num_trigger_tokens == 0 || trigger_tokens != nullptr);
    grammar->trigger_tokens.assign(trigger_tokens, trigger_tokens + num_trigger_tokens);

    GGML_ASSERT(num_trigger_patterns == 0 || trigger_patterns != nullptr);
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        grammar->trigger_patterns.push_back({ trigger_patterns[i], std::regex(trigger_patterns[i]) });
    }

    return grammar.release();
}

void llama_grammar_free_impl(struct llama_grammar * grammar) {
    delete grammar;
}

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar) {
    return new llama_grammar(grammar);
}

// puts the text of the token, special tokens as their text, 0-terminated into buf (not empty) and returns its length
static int32_t token_piece(const llama_vocab * vocab, llama_token token, std::vector<char> & buf) {
    int32_t n = llama_token_to_piece(vocab, token, buf.data(), buf.size() - 1, 0, true);
    if (n < 0) {
        buf.resize(-n + 1);
        n = llama_token_to_piece(vocab, token, buf.data(), buf.size() - 1, 0, true);
    }
    buf[n] = 0;
    return n;
}

static bool accepts_end(const llama_grammar & grammar) {
    return std::any_of(grammar.stacks.begin(), grammar.stacks.end(), [](const llama_grammar_stack & stack) {
        return stack.empty();
    });
}

void llama_grammar_apply_impl(const struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    const bool allow_eog = accepts_end(grammar);

    // the code points of all candidates, one buffer
    std::vector<uint32_t> code_points;
    std::vector<size_t>   starts;
    llama_grammar_candidates candidates;
    candidates.reserve(cur_p->size);
    starts.reserve(cur_p->size);

    std::vector<char> piece(64);
    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id = cur_p->data[i].id;
        token_piece(grammar.vocab, id, piece);

        if (llama_vocab_is_eog(grammar.vocab, id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            starts.push_back(code_points.size());
            const auto partial = decode_into(piece.data(), grammar.partial_utf8, code_points);
            candidates.push_back({ i, nullptr, partial, id, llama_grammar_is_opaque(grammar, id) });
        }
    }
    for (size_t i = 0; i < candidates.size(); i++) {
        candidates[i].code_points = code_points.data() + starts[i];
    }

    for (const auto & reject : reject_candidates(*grammar.rules, grammar.stacks, candidates)) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
}

void llama_grammar_accept_impl(struct llama_grammar & grammar, llama_token token) {
    GGML_ASSERT(grammar.vocab != nullptr);

    std::vector<char> buf(64);
    const std::string piece(buf.data(), token_piece(grammar.vocab, token, buf));

    if (!grammar.awaiting_trigger) {
        if (llama_vocab_is_eog(grammar.vocab, token)) {
            if (!accepts_end(grammar)) {
                GGML_ABORT("fatal error");
            }
            return;
        }
        llama_grammar_accept_token(grammar, token, piece);
        return;
    }

    if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
        grammar.awaiting_trigger = false;
        grammar.trigger_buffer.clear();
        llama_grammar_accept_token(grammar, token, piece);
        LLAMA_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
        return;
    }

    auto & buffer = grammar.trigger_buffer;
    grammar.trigger_buffer_positions.push_back({ token, { buffer.size(), buffer.size() + piece.size() } });
    buffer += piece;

    for (const auto & trigger_pattern : grammar.trigger_patterns) {
        const size_t start = trigger_pattern.find(buffer);
        if (start == std::string::npos) {
            continue;
        }
        grammar.awaiting_trigger = false;

        // the grammar gets the buffered tokens from start on, the first of them possibly in part
        for (const auto & buffered : grammar.trigger_buffer_positions) {
            const size_t tok_end = buffered.second.second;
            if (tok_end > start) {
                const size_t from = std::max(buffered.second.first, start);
                llama_grammar_accept_token(grammar, buffered.first, buffer.substr(from, tok_end - from));
            }
        }

        LLAMA_LOG_DEBUG("Grammar triggered on regex: '%s'\n", buffer.c_str() + start);
        buffer.clear();
        grammar.trigger_buffer_positions.clear();
        return;
    }
    LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
}

void llama_grammar_accept_str(struct llama_grammar & grammar, const std::string & piece) {
    const auto decoded = llama_grammar_decode_utf8(piece, grammar.partial_utf8);

    for (size_t i = 0; i + 1 < decoded.first.size(); i++) {
        llama_grammar_accept(&grammar, decoded.first[i]);
    }

    grammar.partial_utf8 = decoded.second;
    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void llama_grammar_accept_token(struct llama_grammar & grammar, llama_token token, const std::string & piece) {
    const auto decoded = llama_grammar_decode_utf8(piece, grammar.partial_utf8);
    auto what = [&]() {
        return piece + " (" + std::to_string(token) + ")";
    };

    // the mask of llama_grammar_apply_impl rejects such a piece too
    if (decoded.second.n_remain < 0) {
        throw std::runtime_error("Invalid UTF-8 continuation in piece: " + what());
    }

    const auto & rules  = *grammar.rules;
    const bool   opaque = llama_grammar_is_opaque(grammar, token);

    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar.stacks.size());

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }
        if (is_token_type(stack.back()->type)) {
            const auto match = match_set(stack.back(), token, token);
            if (match.first) {
                advance_past(rules, stack, match.second, stacks_new);
            }
        } else if (!opaque) {
            llama_grammar_stacks alive { stack };
            for (size_t i = 0; i + 1 < decoded.first.size() && !alive.empty(); i++) {
                llama_grammar_stacks next;
                for (const auto & s : alive) {
                    accept_chr(rules, s, decoded.first[i], next);
                }
                alive = std::move(next);
            }
            for (auto & s : alive) {
                if (std::find(stacks_new.begin(), stacks_new.end(), s) == stacks_new.end()) {
                    stacks_new.push_back(std::move(s));
                }
            }
        }
    }

    grammar.stacks       = std::move(stacks_new);
    grammar.partial_utf8 = decoded.second;

    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + what());
    }
}
