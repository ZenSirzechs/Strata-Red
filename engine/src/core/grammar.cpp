// GBNF parser and pushdown matcher extracted from llama.cpp's src/llama-grammar.cpp/.h.
// The vocabulary adapter and request sampler below use Strata's tokenizer and logits.
// No llama.cpp model, vocabulary, or sampler objects are linked.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "strata/core/grammar.hpp"

#include "strata/kernels/sampler.hpp"
#include "strata/spec/pack_bpe_codec.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace strata::core {
namespace {
using llama_token = int32_t;
#define MAX_REPETITION_THRESHOLD 2000
// grammar element type
enum llama_gretype {
    // end of rule definition
    LLAMA_GRETYPE_END            = 0,

    // start of alternate definition for rule
    LLAMA_GRETYPE_ALT            = 1,

    // non-terminal element: reference to rule
    LLAMA_GRETYPE_RULE_REF       = 2,

    // terminal element: character (code point)
    LLAMA_GRETYPE_CHAR           = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    LLAMA_GRETYPE_CHAR_NOT       = 4,

    // modifies a preceding LLAMA_GRETYPE_CHAR or LLAMA_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    LLAMA_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding LLAMA_GRETYPE_CHAR or
    // LLAMA_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    LLAMA_GRETYPE_CHAR_ALT       = 6,

    // any character (.)
    LLAMA_GRETYPE_CHAR_ANY       = 7,

    // terminal element: token (<[token-id]>)
    LLAMA_GRETYPE_TOKEN          = 8,

    // inverse token (!<[token-id]>)
    LLAMA_GRETYPE_TOKEN_NOT      = 9,
};

typedef struct llama_grammar_element {
    enum llama_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} llama_grammar_element;

struct llama_partial_utf8 {
    uint32_t value;    // bit value so far (unshifted)
    int      n_remain; // num bytes remaining; -1 indicates invalid sequence
};

using llama_grammar_rule  = std::vector<      llama_grammar_element>;
using llama_grammar_stack = std::vector<const llama_grammar_element *>;

using llama_grammar_rules      = std::vector<llama_grammar_rule>;
using llama_grammar_stacks     = std::vector<llama_grammar_stack>;

struct llama_grammar_parser {
    const GrammarVocabulary * vocab;
    size_t depth = 0;
    std::map<std::string, uint32_t> symbol_ids;

    llama_grammar_rules rules;

    llama_grammar_parser(const GrammarVocabulary * vocab) : vocab(vocab) {}

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const llama_grammar_rule & rule);

    const char * parse_alternates(
            const char        * src,
            const std::string & rule_name,
            uint32_t            rule_id,
            bool                is_nested);

    const char * parse_sequence(
            const char         * src,
            const std::string  & rule_name,
            llama_grammar_rule & rule,
            bool               is_nested);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
};

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t  first_byte = static_cast<uint8_t>(*src);
    uint8_t  highbits   = first_byte >> 4;
    int      len        = lookup[highbits];
    uint8_t  mask       = (1 << (8 - len)) - 1;
    uint32_t value      = first_byte & mask;
    const char * end    = src + len; // may overrun!
    const char * pos    = src + 1;
    for ( ; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex_digits(const char * src, int size) {
    const char * pos   = src;
    const char * end   = src + size;
    uint32_t     value = 0;
    for ( ; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex_digits(src + 2, 2);
            case 'u': return parse_hex_digits(src + 2, 4);
            case 'U': return parse_hex_digits(src + 2, 8);
            case 't': return std::make_pair('\t', src + 2);
            case 'r': return std::make_pair('\r', src + 2);
            case 'n': return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                      return std::make_pair(src[1], src + 2);
            default:
                      throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token(const GrammarVocabulary * vocab, const char * src) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id]>
    if (*pos == '[') {
        pos++;
        const char * int_end = parse_int(pos);
        uint32_t token_id = std::stoul(std::string(pos, int_end - pos));
        pos = int_end;
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return std::make_pair(token_id, pos);
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    const std::string_view text(src, pos - src);
    const int32_t token = vocab->token(text);
    if (token < 0) throw std::runtime_error("invalid token '" + std::string(text) + "'");
    return std::make_pair(token, pos);
}

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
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
        bool                is_nested) {
    if (++depth > 256) throw std::runtime_error("too many nested grammar groups");
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested);
    while (*pos == '|') {
        rule.push_back({LLAMA_GRETYPE_ALT, 0});
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested);
    }
    rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rule_id, rule);
    --depth;
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
    // (though it's technically the same as -1 now)
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1; // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        if (n_prev_rules * total_rules > MAX_REPETITION_THRESHOLD) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }

        uint32_t last_rec_rule_id = 0;
        auto n_opt = no_max ? 1 : max_times - min_times;

        llama_grammar_rule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id( rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
            }
            rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
            rec_rule.push_back({LLAMA_GRETYPE_END, 0});
            add_rule( rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
        }
        n_prev_rules *= total_rules;
        assert(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') { // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                rule.push_back({LLAMA_GRETYPE_CHAR, char_pair.first});
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') { // char range(s)
            pos++;
            enum llama_gretype start_type = LLAMA_GRETYPE_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = LLAMA_GRETYPE_CHAR_NOT;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                enum llama_gretype type = last_sym_start < rule.size()
                    ? LLAMA_GRETYPE_CHAR_ALT
                    : start_type;

                rule.push_back({type, char_pair.first});
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                         pos          = endchar_pair.second;
                    rule.push_back({LLAMA_GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') { // token
            auto type = LLAMA_GRETYPE_TOKEN;
            if (*pos == '!') { // token inverse
                type = LLAMA_GRETYPE_TOKEN_NOT;
                pos++;
            }
            auto token_pair = parse_token(vocab, pos);
            const char * token_end  = token_pair.second;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({type, token_pair.first});
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) { // rule reference
            const char * name_end    = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_RULE_REF, ref_rule_id});
        } else if (*pos == '(') { // grouping
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true);
            n_prev_rules = std::max(1u, (uint32_t)symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({LLAMA_GRETYPE_RULE_REF, sub_rule_id});
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') { // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_CHAR_ANY, 0});
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, -1);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, -1);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX; // default: no max limit

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) {
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) {
                max_times = UINT64_MAX;
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos      = parse_space(name_end, false);
    size_t       name_len = name_end - src;
    uint32_t     rule_id  = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
    } catch (...) {
        rules.clear();
        throw;
    }

    return true;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool llama_grammar_is_end_of_sequence(const llama_grammar_element * pos) {
    switch (pos->type) {
        case LLAMA_GRETYPE_END: return true;  // NOLINT
        case LLAMA_GRETYPE_ALT: return true;  // NOLINT
        default:                return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_char(
        const llama_grammar_element * pos,
        const uint32_t                chr) {
    bool found            = false;
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;

    assert(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool llama_grammar_match_partial_char(
        const llama_grammar_element * pos,
        const llama_partial_utf8      partial_utf8) {
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    assert(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    uint32_t partial_value = partial_utf8.value;
    int      n_remain      = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low  = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static bool llama_grammar_match_token(
    const llama_grammar_element * pos,
    const llama_token             token) {
    assert(pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT);
    if (pos->type == LLAMA_GRETYPE_TOKEN) {
        return pos->value == static_cast<uint32_t>(token);
    }
    if (pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return pos->value != static_cast<uint32_t>(token);
    }
    return false;
}

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
static void llama_grammar_advance_stack(
        const llama_grammar_rules  & rules,
        const llama_grammar_stack  & stack,
        llama_grammar_stacks & new_stacks) {
    std::vector<llama_grammar_stack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const llama_grammar_stack & a, const llama_grammar_stack & b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
            [](const llama_grammar_element * pa, const llama_grammar_element * pb) {
                return pa < pb;  // Compare pointer addresses
            }
        );
    };

    std::set<llama_grammar_stack, decltype(stack_cmp)> seen(stack_cmp);

    while (!todo.empty()) {
        llama_grammar_stack curr_stack_candidate = std::move(todo.back());
        todo.pop_back();

        auto [curr_stack_it, inserted] = seen.insert(std::move(curr_stack_candidate));
        if (seen.size() > 65536 || curr_stack_it->size() > 4096)
            throw std::runtime_error("grammar has too many alternatives or nested rules");
        if (!inserted) {
            continue;
        }
        const llama_grammar_stack & curr_stack = *curr_stack_it;

        if (curr_stack.empty()) {
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                new_stacks.emplace_back(curr_stack);
            }
            continue;
        }

        const llama_grammar_element * pos = curr_stack.back();

        switch (pos->type) {
        case LLAMA_GRETYPE_RULE_REF: {
            const size_t                  rule_id = static_cast<size_t>(pos->value);
            const llama_grammar_element * subpos  = rules[rule_id].data();
            do {
                // init new stack without the top (pos)
                llama_grammar_stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    // if this rule ref is followed by another element, add that to stack
                    next_stack.push_back(pos + 1);
                }
                if (!llama_grammar_is_end_of_sequence(subpos)) {
                    // if alternate is nonempty, add to stack
                    next_stack.push_back(subpos);
                }
                todo.push_back(std::move(next_stack));
                while (!llama_grammar_is_end_of_sequence(subpos)) {
                    // scan to end of alternate def
                    subpos++;
                }
                if (subpos->type == LLAMA_GRETYPE_ALT) {
                    // there's another alternate def of this rule to process
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case LLAMA_GRETYPE_CHAR:
        case LLAMA_GRETYPE_CHAR_NOT:
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_TOKEN:
        case LLAMA_GRETYPE_TOKEN_NOT:
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                // only add the stack if it's not a duplicate of one we already have
                new_stacks.emplace_back(curr_stack);
            }
            break;
        default:
            // end of alternate (LLAMA_GRETYPE_END, LLAMA_GRETYPE_ALT) or middle of char range
            // (LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_RNG_UPPER); stack should never be left on
            // those
            throw std::runtime_error("invalid grammar stack");
        }
    }
}

static bool llama_grammar_detect_left_recursion(
        const llama_grammar_rules & rules,
        size_t rule_index,
        std::vector<bool> * rules_visited,
        std::vector<bool> * rules_in_progress,
        std::vector<bool> * rules_may_be_empty) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }

    (*rules_in_progress)[rule_index] = true;

    const llama_grammar_rule & rule = rules[rule_index];

    // First check if the rule might produce the empty string. This could be done combined with the second
    // step but it's more readable as two steps.
    bool at_rule_start = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (llama_grammar_is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty)
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == LLAMA_GRETYPE_RULE_REF && recurse_into_nonterminal) {
            if (llama_grammar_detect_left_recursion(rules, (size_t)rule[i].value, rules_visited, rules_in_progress, rules_may_be_empty)) {
                return true;
            }
            if (!((*rules_may_be_empty)[(size_t)rule[i].value])) {
                recurse_into_nonterminal = false;
            }
        } else if (llama_grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

// Decode a piece without requiring it to end on a Unicode scalar boundary. Unlike the parser's
// NUL-terminated input, pieces can contain a literal NUL and can split a UTF-8 character.
struct Utf8 {
    uint32_t value = 0, minimum = 0;
    int remaining = 0;

    bool push(unsigned char byte, std::vector<uint32_t>& chars) {
        if (!remaining) {
            if (byte < 0x80) { chars.push_back(byte); return true; }
            if (byte < 0xC2 || byte > 0xF4) return false;
            remaining = byte < 0xE0 ? 1 : byte < 0xF0 ? 2 : 3;
            value = byte & (0x7F >> (remaining + 1));
            minimum = remaining == 1 ? 0x80 : remaining == 2 ? 0x800 : 0x10000;
        } else {
            if ((byte & 0xC0) != 0x80) return false;
            value = (value << 6) | (byte & 0x3F);
            --remaining;
        }
        const uint32_t low = value << (6 * remaining);
        const uint32_t high = low | ((1u << (6 * remaining)) - 1);
        if (high < minimum || low > 0x10FFFF || (low >= 0xD800 && high <= 0xDFFF)) return false;
        if (!remaining) chars.push_back(value);
        return true;
    }
};

bool token_rule(const llama_grammar_element* element) {
    return element->type == LLAMA_GRETYPE_TOKEN || element->type == LLAMA_GRETYPE_TOKEN_NOT;
}

void advance(const llama_grammar_rules& rules, const llama_grammar_stack& stack,
             const llama_grammar_element* after, llama_grammar_stacks& next) {
    llama_grammar_stack step(stack.begin(), stack.end() - 1);
    if (!llama_grammar_is_end_of_sequence(after)) step.push_back(after);
    llama_grammar_advance_stack(rules, step, next);
}

bool transition(const llama_grammar_rules& rules, const llama_grammar_stacks& stacks, Utf8& utf8,
                int32_t id, std::string_view piece, llama_grammar_stacks& next) {
    if (piece.empty()) return false;
    const bool boundary_before = utf8.remaining == 0;
    std::vector<uint32_t> chars;
    for (const unsigned char byte : piece)
        if (!utf8.push(byte, chars)) return false;
    llama_grammar_stacks text;
    for (const auto& stack : stacks) {
        if (stack.empty()) continue;
        const auto* element = stack.back();
        if (!token_rule(element)) text.push_back(stack);
        else if (boundary_before && utf8.remaining == 0 && llama_grammar_match_token(element, id))
            advance(rules, stack, element + 1, next);
    }
    for (uint32_t cp : chars) {
        llama_grammar_stacks after_char;
        for (const auto& stack : text) {
            if (stack.empty() || token_rule(stack.back())) continue;
            auto [matches, after] = llama_grammar_match_char(stack.back(), cp);
            if (matches) advance(rules, stack, after, after_char);
        }
        text = std::move(after_char);
        if (text.empty()) break;
    }
    for (auto& stack : text) {
        if (utf8.remaining != 0 && (stack.empty() || token_rule(stack.back()) ||
            !llama_grammar_match_partial_char(stack.back(), {utf8.value, utf8.remaining}))) continue;
        if (std::find(next.begin(), next.end(), stack) == next.end()) next.push_back(std::move(stack));
    }
    return !next.empty();
}

}  // namespace

struct GrammarVocabulary::Data {
    spec::PackBpeCodec codec;
    std::vector<std::string> pieces;
};

GrammarVocabulary::GrammarVocabulary() = default;
GrammarVocabulary::~GrammarVocabulary() = default;

bool GrammarVocabulary::load(const std::string& pack, int64_t vocab_size, std::string& error) {
    if (data_) return true;
    auto data = std::make_unique<Data>();
    if (!data->codec.load(pack, error)) return false;
    std::ifstream types(std::filesystem::path(pack) / "tokenizer" / "token_type.json");
    char sep = 0;
    if (!(types >> sep) || sep != '[') { error = "cannot read tokenizer/token_type.json"; return false; }
    data->pieces.resize((size_t) vocab_size);
    for (int32_t id = 0; id < vocab_size; ++id) {
        int type = 0;
        if (!(types >> type >> sep) || sep != (id + 1 == vocab_size ? ']' : ',')) {
            error = "token_type.json does not match the head vocabulary";
            return false;
        }
        // In the Qwen4 pack, ordinary tokens are NORMAL or BYTE. Control and reserved tokens have no piece.
        if (type == 1 || type == 6) data->codec.decode(&id, 1, data->pieces[(size_t) id]);
    }
    data_ = std::move(data);
    return true;
}

std::string_view GrammarVocabulary::piece(int32_t id) const {
    return id >= 0 && (size_t) id < data_->pieces.size() ? data_->pieces[(size_t) id] : std::string_view{};
}

int32_t GrammarVocabulary::token(std::string_view text) const {
    std::vector<int32_t> ids;
    return data_->codec.encode(text.data(), text.size(), ids) && ids.size() == 1 ? ids.front() : -1;
}

struct Grammar::State {
    llama_grammar_rules rules;
    llama_grammar_stacks stacks;
    Utf8 utf8;
};

Grammar::Grammar() = default;
Grammar::~Grammar() = default;

bool Grammar::parse_hex(std::string_view wire, const GrammarVocabulary& vocab, std::string& error) {
    state_.reset();
    try {
        if (wire.size() > 2 * 65536 || wire.size() % 2 != 0)
            throw std::runtime_error("expected hex-encoded UTF-8 GBNF of at most 65536 bytes");
        std::string source;
        source.reserve(wire.size() / 2);
        for (size_t i = 0; i < wire.size(); i += 2) {
            const char hx[] = {wire[i], wire[i + 1], '\0'};
            const auto byte = parse_hex_digits(hx, 2).first;
            if (byte == 0) throw std::runtime_error("NUL in grammar source, use an escape instead");
            source.push_back((char) byte);
        }
        Utf8 valid_utf8;
        std::vector<uint32_t> codepoints;
        for (const unsigned char byte : source)
            if (!valid_utf8.push(byte, codepoints)) throw std::runtime_error("invalid UTF-8 in grammar source");
        if (valid_utf8.remaining) throw std::runtime_error("incomplete UTF-8 in grammar source");
        llama_grammar_parser parser(&vocab);
        parser.parse(source.c_str());
        const auto root = parser.symbol_ids.find("root");
        if (root == parser.symbol_ids.end()) throw std::runtime_error("grammar has no root rule");
        auto state = std::make_unique<State>();
        state->rules = std::move(parser.rules);
        const size_t count = state->rules.size();
        if (count > 4096) throw std::runtime_error("too many grammar rules");
        std::vector<bool> visited(count), active(count), nullable(count);
        for (size_t i = 0; i < count; ++i)
            if (!visited[i] && llama_grammar_detect_left_recursion(state->rules, i, &visited, &active, &nullable))
                throw std::runtime_error("grammar contains left recursion");
        const auto* pos = state->rules[root->second].data();
        for (;;) {
            llama_grammar_stack stack;
            if (!llama_grammar_is_end_of_sequence(pos)) stack.push_back(pos);
            llama_grammar_advance_stack(state->rules, stack, state->stacks);
            while (!llama_grammar_is_end_of_sequence(pos)) ++pos;
            if (pos++->type == LLAMA_GRETYPE_END) break;
        }
        state_ = std::move(state);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        std::replace(error.begin(), error.end(), '\n', ' ');
        std::replace(error.begin(), error.end(), '\r', ' ');
        return false;
    }
}

bool Grammar::accepting() const {
    return state_->utf8.remaining == 0 && std::any_of(state_->stacks.begin(), state_->stacks.end(),
                                                      [](const auto& stack) { return stack.empty(); });
}

bool Grammar::complete() const {
    return state_->utf8.remaining == 0 && std::all_of(state_->stacks.begin(), state_->stacks.end(),
                                                      [](const auto& stack) { return stack.empty(); });
}

bool Grammar::allows(int32_t token, const GrammarVocabulary& vocab, std::span<const int64_t> eos) const {
    if (std::find(eos.begin(), eos.end(), token) != eos.end()) return accepting();
    Utf8 utf8 = state_->utf8;
    llama_grammar_stacks next;
    return transition(state_->rules, state_->stacks, utf8, token, vocab.piece(token), next);
}

void Grammar::accept(int32_t token, const GrammarVocabulary& vocab) {
    // EOS (a non-text piece) already passed accepting() and requires no stack update.
    const auto piece = vocab.piece(token);
    if (piece.empty()) return;
    llama_grammar_stacks next;
    if (!transition(state_->rules, state_->stacks, state_->utf8, token, piece, next))
        throw std::runtime_error("selected token no longer matches grammar");
    state_->stacks = std::move(next);
}

int32_t Grammar::sample(std::span<float> logits, const GrammarVocabulary& vocab, std::span<const int64_t> eos,
                        const kernels::SamplerParams& settings, std::span<const float> bias,
                        std::span<const int32_t> history, int64_t position) const {
    for (size_t i = 0; i < bias.size(); ++i) logits[i] += bias[i];
    std::map<int32_t, int> counts;
    for (int32_t id : history)
        if (id >= 0 && (size_t) id < logits.size()) ++counts[id];
    for (auto [id, count] : counts) {
        float& logit = logits[(size_t) id];
        logit = (logit >= 0.0f ? logit / settings.penalty_repeat : logit * settings.penalty_repeat)
                - settings.penalty_freq * count - settings.penalty_present;
    }
    const bool greedy = settings.greedy || settings.temperature <= 0.0f;
    auto score = [&](int32_t id) {
        const float s = logits[(size_t) id];
        return std::isnan(s) ? -INFINITY : s;
    };
    auto higher = [&](int32_t a, int32_t b) { return score(a) == score(b) ? a < b : score(a) > score(b); };
    auto allowed = [&](int32_t id) { return score(id) > -INFINITY && allows(id, vocab, eos); };
    const size_t k = std::min<size_t>(logits.size(), settings.top_k > 0 ? std::min(64, settings.top_k) : 64);
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), higher);
    std::mt19937_64 random(settings.seed ^ (uint64_t) position * 0x9E3779B97F4A7C15ull);
    auto pick = [&](std::span<int32_t> ranked) -> int32_t {
        while (!ranked.empty() && score(ranked.back()) == -INFINITY) ranked = ranked.first(ranked.size() - 1);
        if (ranked.empty()) return -1;
        if (greedy) {
            for (int32_t id : ranked) if (allowed(id)) return id;
            return -1;
        }
        const double top = score(ranked.front());
        auto weight = [&](int32_t id, double temperature) {
            const double v = score(id);
            return v == top ? 1.0 : std::exp((v - top) / temperature);
        };
        double sum = 0;
        for (int32_t id : ranked) sum += weight(id, 1.0);
        double cumulative = 0;
        std::vector<int32_t> valid;
        std::vector<double> weights;
        for (size_t i = 0; i < ranked.size(); ++i) {
            const int32_t id = ranked[i];
            const double w = weight(id, 1.0);
            if (i && ((i >= (size_t) settings.min_keep && cumulative >= settings.top_p * sum) || w < settings.min_p)) break;
            cumulative += w;
            if (allowed(id)) { valid.push_back(id); weights.push_back(weight(id, settings.temperature)); }
        }
        if (valid.empty()) return -1;
        if (std::accumulate(weights.begin(), weights.end(), 0.0) == 0.0) return valid.front();
        return valid[std::discrete_distribution<size_t>(weights.begin(), weights.end())(random)];
    };
    if (const auto top = pick(std::span<int32_t>(ids).first(k)); top >= 0) return top;

    if (greedy) {
        int32_t best = -1;
        for (int32_t id : ids)
            if ((best < 0 || higher(id, best)) && allowed(id)) best = id;
        return best;
    }
    ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int32_t id) { return !allowed(id); }), ids.end());
    const size_t kept = std::min(k, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + kept, ids.end(), higher);
    return pick(std::span<int32_t>(ids).first(kept));
}

}  // namespace strata::core

