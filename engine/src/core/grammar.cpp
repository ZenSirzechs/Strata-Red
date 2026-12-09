// Grammar constraints for generation, written for Strata.
//
// A GBNF text is compiled into one flat program: every rule is a run of alternatives, and repetitions
// become synthetic rules. A parse state is a set of stacks of program positions. Each stack is expanded
// until its top is a character set, a token reference or empty, so the state only ever waits on the next
// character or token. A token is allowed when its bytes can advance some stack. Partial UTF-8 sequences
// carry over to the next token. Lookups for the first character of a token are memoized per state.
#include "strata/core/grammar.hpp"

#include "strata/kernels/sampler.hpp"
#include "strata/spec/pack_bpe_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {
namespace {

// Limits. A grammar past one of them is refused at parse time, or the call that reaches it throws.
constexpr uint64_t kNoUpperBound = UINT64_MAX;
constexpr uint64_t kRepeatLimit = 2000;
constexpr size_t kMaxRules = 4096;
constexpr size_t kMaxNesting = 256;
constexpr size_t kMaxStackLength = 4096;
constexpr size_t kMaxExpansions = 65536;

enum Kind : uint8_t { kEnd, kAlt, kRule, kSet, kAny, kToken, kNotToken };

bool is_separator(Kind kind) { return kind == kEnd || kind == kAlt; }
bool is_terminal(Kind kind) { return kind == kSet || kind == kAny || kind == kToken || kind == kNotToken; }

struct Op {
    Kind kind;
    uint32_t arg;  // rule id, set index or token id
};

using Range = std::pair<uint32_t, uint32_t>;  // inclusive code point range

struct CharSet {
    bool negated = false;
    std::vector<Range> ranges;
    uint64_t ascii[2] = {0, 0};  // membership of code points below 128, before negation

    bool in_union(uint32_t cp) const {
        if (cp < 128) return (ascii[cp >> 6] >> (cp & 63)) & 1u;
        for (const Range& r : ranges)
            if (r.first <= cp && cp <= r.second) return true;
        return false;
    }
    bool matches(uint32_t cp) const { return in_union(cp) != negated; }
};

struct Program {
    std::vector<Op> ops;
    std::vector<uint32_t> rule_start;  // first op of each rule; a rule ends at its kEnd
    std::vector<CharSet> sets;
    uint32_t root = 0;
};

// Decodes UTF-8 one byte at a time. Code points come out whole, and a sequence may stop mid-character.
struct Utf8State {
    enum Step { kBad, kMore, kDone };
    uint32_t value = 0;
    uint32_t minimum = 0;
    int remaining = 0;

    Step feed(uint8_t byte, uint32_t& cp) {
        if (remaining == 0) {
            if (byte < 0x80) {
                cp = byte;
                return kDone;
            }
            if (byte < 0xC2 || byte > 0xF4) return kBad;
            remaining = byte < 0xE0 ? 1 : byte < 0xF0 ? 2 : 3;
            value = byte & (0x7Fu >> (remaining + 1));
            minimum = remaining == 1 ? 0x80u : remaining == 2 ? 0x800u : 0x10000u;
        } else {
            if ((byte & 0xC0) != 0x80) return kBad;
            value = (value << 6) | (byte & 0x3Fu);
            --remaining;
        }
        const uint32_t low = value << (6 * remaining);
        const uint32_t high = low | ((1u << (6 * remaining)) - 1);
        if (high < minimum || low > 0x10FFFF || (low >= 0xD800 && high <= 0xDFFF)) return kBad;
        if (remaining == 0) {
            cp = value;
            return kDone;
        }
        return kMore;
    }
};

// Can a code point that this terminal accepts still complete the partial sequence `u`?
// Negated sets keep the established behaviour: such a set fails as soon as one of its ranges overlaps the
// window of possible code points, even if other code points in the window would be accepted.
bool partial_may_match(const Program& prog, const Op& op, const Utf8State& u) {
    if (u.remaining == 1 && u.value < 2) return false;
    uint32_t low = u.value << (6 * u.remaining);
    const uint32_t high = low | ((1u << (6 * u.remaining)) - 1);
    if (low == 0) {
        if (u.remaining == 2) low = 1u << 11;
        else if (u.remaining == 3) low = 1u << 16;
    }
    if (op.kind == kAny) return true;
    if (op.kind != kSet) return false;
    const CharSet& set = prog.sets[op.arg];
    bool overlap = false;
    for (const Range& r : set.ranges)
        if (r.first <= high && low <= r.second) {
            overlap = true;
            break;
        }
    return set.negated ? !overlap : overlap;
}

bool is_digit(char c) { return '0' <= c && c <= '9'; }
bool is_word(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit(c); }

int hex_value(char c) {
    if ('0' <= c && c <= '9') return c - '0';
    if ('a' <= c && c <= 'f') return c - 'a' + 10;
    if ('A' <= c && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool covers(const std::vector<Range>& ranges, uint32_t cp) {
    for (const Range& r : ranges)
        if (r.first <= cp && cp <= r.second) return true;
    return false;
}

// Stacks stored back to back. The last value of a stack is its top.
class StackArena {
public:
    struct View {
        const uint32_t* data;
        size_t size;
    };

    void clear() {
        values_.clear();
        ends_.clear();
    }
    size_t count() const { return ends_.size(); }
    View view(size_t i) const {
        const uint32_t begin = i == 0 ? 0 : ends_[i - 1];
        return {values_.data() + begin, ends_[i] - begin};
    }
    void append(const uint32_t* data, size_t size) {
        values_.insert(values_.end(), data, data + size);
        ends_.push_back(static_cast<uint32_t>(values_.size()));
    }
    void pop_back() {
        const uint32_t begin = ends_.size() < 2 ? 0 : ends_[ends_.size() - 2];
        values_.resize(begin);
        ends_.pop_back();
    }

private:
    std::vector<uint32_t> values_;
    std::vector<uint32_t> ends_;
};

// A set of distinct stacks. Clearing is constant time: slots carry a generation number.
class StackSet {
public:
    void clear() {
        arena_.clear();
        if (++generation_ == 0) {
            slots_.assign(slots_.size(), Slot{});
            generation_ = 1;
        }
    }

    // Returns true when the stack was not already in the set.
    bool insert(const uint32_t* data, size_t size) {
        if ((arena_.count() + 1) * 2 > slots_.size()) rebuild(std::max<size_t>(16, slots_.size() * 2));
        const size_t mask = slots_.size() - 1;
        size_t i = hash(data, size) & mask;
        while (slots_[i].generation == generation_) {
            const StackArena::View v = arena_.view(slots_[i].index);
            if (v.size == size && std::equal(data, data + size, v.data)) return false;
            i = (i + 1) & mask;
        }
        slots_[i] = {generation_, static_cast<uint32_t>(arena_.count())};
        arena_.append(data, size);
        return true;
    }

    const StackArena& items() const { return arena_; }
    size_t count() const { return arena_.count(); }

private:
    struct Slot {
        uint32_t generation = 0;
        uint32_t index = 0;
    };

    static size_t hash(const uint32_t* data, size_t size) {
        uint64_t h = 1469598103934665603ull ^ size;
        for (size_t i = 0; i < size; ++i) {
            h ^= data[i];
            h *= 1099511628211ull;
        }
        return static_cast<size_t>(h ^ (h >> 29));
    }

    void rebuild(size_t capacity) {
        slots_.assign(capacity, Slot{});
        const size_t mask = capacity - 1;
        for (size_t k = 0; k < arena_.count(); ++k) {
            const StackArena::View v = arena_.view(k);
            size_t i = hash(v.data, v.size) & mask;
            while (slots_[i].generation == generation_) i = (i + 1) & mask;
            slots_[i] = {generation_, static_cast<uint32_t>(k)};
        }
    }

    StackArena arena_;
    std::vector<Slot> slots_;
    uint32_t generation_ = 1;
};

// Scratch buffers reused by every call, so the token scan does not allocate.
struct Work {
    StackArena pending;              // expansion: stacks waiting to be expanded
    StackSet expanded;               // expansion: distinct stacks popped in one call
    std::vector<uint32_t> popped;    // expansion: copy of the stack being expanded
    std::vector<uint32_t> child;     // expansion: successor under construction
    std::vector<uint32_t> step;      // one step: successor under construction
    std::vector<uint32_t> signature;  // one step: set id, then indices of the stacks that take the character
    StackSet build;                  // one step: result before it is interned
    StackSet next;                   // accept: surviving stacks of the new state
};

// Pushes the successors of one stack top onto `out`, expanding rule references until every stack ends
// on a terminal or is empty. The limits count distinct stacks popped per call, as they always have.
void expand(const Program& prog, const uint32_t* data, size_t size, StackSet& out, Work& w) {
    w.pending.clear();
    w.expanded.clear();
    w.pending.append(data, size);
    while (w.pending.count() > 0) {
        const StackArena::View top = w.pending.view(w.pending.count() - 1);
        w.popped.assign(top.data, top.data + top.size);
        w.pending.pop_back();
        const bool fresh = w.expanded.insert(w.popped.data(), w.popped.size());
        if (w.expanded.count() > kMaxExpansions || w.popped.size() > kMaxStackLength)
            throw std::runtime_error("grammar has too many alternatives or nested rules");
        if (!fresh) continue;
        if (w.popped.empty()) {
            out.insert(nullptr, 0);
            continue;
        }
        const uint32_t pos = w.popped.back();
        const Op op = prog.ops[pos];
        if (is_terminal(op.kind)) {
            out.insert(w.popped.data(), w.popped.size());
            continue;
        }
        // A rule reference: each alternative of the rule goes on top of the rest of the stack.
        const size_t rest = w.popped.size() - 1;
        const uint32_t after = pos + 1;
        size_t alt = prog.rule_start[op.arg];
        for (;;) {
            w.child.assign(w.popped.begin(), w.popped.begin() + static_cast<std::ptrdiff_t>(rest));
            if (!is_separator(prog.ops[after].kind)) w.child.push_back(after);
            if (!is_separator(prog.ops[alt].kind)) w.child.push_back(static_cast<uint32_t>(alt));
            w.pending.append(w.child.data(), w.child.size());
            while (!is_separator(prog.ops[alt].kind)) ++alt;
            if (prog.ops[alt].kind != kAlt) break;
            ++alt;
        }
    }
}

// Builds a grammar program from GBNF text. The syntax is the one Strata has always accepted, with two
// changes: "{m,n}" with n < m is refused, and "{,n}" means "{0,n}".
class Compiler {
public:
    explicit Compiler(const GrammarVocabulary& vocab) : vocab_(vocab) {}

    Program build(std::string source) {
        src_ = std::move(source);
        size_t p = skip_space(0, true);
        while (at(p) != '\0') p = parse_rule(p);
        for (const std::vector<Op>& body : bodies_)
            if (body.empty()) throw std::runtime_error("Undefined rule");
        for (const std::vector<Op>& body : bodies_)
            for (const Op& op : body)
                if (op.kind == kRule && bodies_[op.arg].empty())
                    throw std::runtime_error("Undefined rule identifier");
        const auto root = names_.find("root");
        if (root == names_.end()) throw std::runtime_error("grammar has no root rule");
        if (bodies_.size() > kMaxRules) throw std::runtime_error("too many grammar rules");

        Program prog;
        prog.rule_start.resize(bodies_.size());
        for (size_t r = 0; r < bodies_.size(); ++r) {
            prog.rule_start[r] = static_cast<uint32_t>(prog.ops.size());
            prog.ops.insert(prog.ops.end(), bodies_[r].begin(), bodies_[r].end());
        }
        if (has_left_recursion(prog)) throw std::runtime_error("grammar contains left recursion");
        prog.sets = std::move(sets_);
        prog.root = prog.rule_start[root->second];
        return prog;
    }

private:
    const GrammarVocabulary& vocab_;
    std::string src_;
    std::unordered_map<std::string, uint32_t> names_;
    std::vector<std::vector<Op>> bodies_;  // by rule id; an empty body is a rule that is not defined
    std::vector<CharSet> sets_;
    size_t depth_ = 0;

    char at(size_t p) const { return p < src_.size() ? src_[p] : '\0'; }

    uint32_t new_rule() {
        bodies_.emplace_back();
        return static_cast<uint32_t>(bodies_.size() - 1);
    }

    uint32_t symbol_for(const std::string& name) {
        const auto it = names_.find(name);
        if (it != names_.end()) return it->second;
        const uint32_t id = new_rule();
        names_.emplace(name, id);
        return id;
    }

    uint32_t add_set(bool negated, std::vector<Range> ranges) {
        CharSet set;
        set.negated = negated;
        for (uint32_t c = 0; c < 128; ++c)
            if (covers(ranges, c)) set.ascii[c >> 6] |= uint64_t{1} << (c & 63);
        set.ranges = std::move(ranges);
        sets_.push_back(std::move(set));
        return static_cast<uint32_t>(sets_.size() - 1);
    }

    size_t skip_space(size_t p, bool newlines) const {
        for (;;) {
            const char c = at(p);
            if (c == ' ' || c == '\t') {
                ++p;
            } else if (c == '#') {
                while (at(p) != '\0' && at(p) != '\r' && at(p) != '\n') ++p;
            } else if (newlines && (c == '\r' || c == '\n')) {
                ++p;
            } else {
                return p;
            }
        }
    }

    size_t word_end(size_t p) const {
        while (is_word(at(p))) ++p;
        return p;
    }

    size_t digits_end(size_t p) const {
        while (is_digit(at(p))) ++p;
        return p;
    }

    std::pair<uint32_t, size_t> decode(size_t p) const {
        const uint8_t lead = static_cast<uint8_t>(at(p));
        const size_t len = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        uint32_t cp = lead & (len == 1 ? 0x7Fu : len == 2 ? 0x1Fu : len == 3 ? 0x0Fu : 0x07u);
        for (size_t i = 1; i < len; ++i) cp = (cp << 6) | (static_cast<uint8_t>(at(p + i)) & 0x3Fu);
        return {cp, p + len};
    }

    std::pair<uint32_t, size_t> read_hex(size_t p, size_t digits) const {
        uint32_t value = 0;
        for (size_t i = 0; i < digits; ++i) {
            const int d = hex_value(at(p + i));
            if (d < 0) throw std::runtime_error("expecting " + std::to_string(digits) + " hex chars");
            value = (value << 4) | static_cast<uint32_t>(d);
        }
        return {value, p + digits};
    }

    // One character, possibly escaped: returns its code point and the position after it.
    std::pair<uint32_t, size_t> read_char(size_t p) const {
        if (at(p) != '\\') {
            if (at(p) == '\0') throw std::runtime_error("unexpected end of input");
            return decode(p);
        }
        switch (at(p + 1)) {
            case 'x': return read_hex(p + 2, 2);
            case 'u': return read_hex(p + 2, 4);
            case 'U': return read_hex(p + 2, 8);
            case 't': return {static_cast<uint32_t>('\t'), p + 2};
            case 'r': return {static_cast<uint32_t>('\r'), p + 2};
            case 'n': return {static_cast<uint32_t>('\n'), p + 2};
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-': return {static_cast<uint32_t>(at(p + 1)), p + 2};
            default: throw std::runtime_error("unknown escape");
        }
    }

    // "<text>" (tokenized through the vocabulary) or "<[id]>" (a literal id). Returns the id and the position after it.
    std::pair<uint32_t, size_t> read_token(size_t p) const {
        if (at(p) != '<') throw std::runtime_error("expecting '<'");
        size_t q = p + 1;
        if (at(q) == '[') {
            ++q;
            if (!is_digit(at(q))) throw std::runtime_error("expecting integer in token reference");
            const size_t end = digits_end(q);
            const uint32_t id = static_cast<uint32_t>(std::stoul(src_.substr(q, end - q)));
            q = end;
            if (at(q) != ']') throw std::runtime_error("expecting ']' in token reference");
            ++q;
            if (at(q) != '>') throw std::runtime_error("expecting '>' in token reference");
            return {id, q + 1};
        }
        while (at(q) != '\0' && at(q) != '>') ++q;
        if (at(q) != '>') throw std::runtime_error("expecting '>' in token reference");
        ++q;
        const std::string_view text(src_.data() + p, q - p);
        const int32_t token = vocab_.token(text);
        if (token < 0) throw std::runtime_error("no vocabulary piece matches the token reference " + std::string(text));
        return {static_cast<uint32_t>(token), q};
    }

    // Parses the alternatives of one rule or group into bodies_[id].
    size_t parse_alternatives(size_t p, uint32_t id, bool nested) {
        if (++depth_ > kMaxNesting) throw std::runtime_error("too many nested grammar groups");
        std::vector<Op> body;
        p = parse_sequence(p, body, nested);
        while (at(p) == '|') {
            body.push_back({kAlt, 0});
            p = skip_space(p + 1, true);
            p = parse_sequence(p, body, nested);
        }
        body.push_back({kEnd, 0});
        bodies_[id] = std::move(body);
        --depth_;
        return p;
    }

    // Parses one sequence of items. `last` is where the most recent item starts in `body`, and `n_prev`
    // counts the synthetic rules the item stands for (the limit on repetitions).
    size_t parse_sequence(size_t p, std::vector<Op>& body, bool nested) {
        size_t last = body.size();
        uint64_t n_prev = 1;
        while (at(p) != '\0') {
            const char c = at(p);
            if (c == '"') {
                ++p;
                last = body.size();
                n_prev = 1;
                while (at(p) != '"') {
                    if (at(p) == '\0') throw std::runtime_error("unexpected end of input");
                    const auto [cp, next] = read_char(p);
                    p = next;
                    body.push_back({kSet, add_set(false, {{cp, cp}})});
                }
                p = skip_space(p + 1, nested);
            } else if (c == '[') {
                ++p;
                const bool negated = at(p) == '^';
                if (negated) ++p;
                last = body.size();
                n_prev = 1;
                std::vector<Range> ranges;
                while (at(p) != ']') {
                    if (at(p) == '\0') throw std::runtime_error("unexpected end of input");
                    const auto [lo, after] = read_char(p);
                    p = after;
                    uint32_t hi = lo;
                    if (at(p) == '-' && at(p + 1) != ']') {
                        if (at(p + 1) == '\0') throw std::runtime_error("unexpected end of input");
                        const auto [end, after_end] = read_char(p + 1);
                        p = after_end;
                        hi = end;
                    }
                    ranges.push_back({lo, hi});
                }
                p = skip_space(p + 1, nested);
                // An empty class adds nothing.
                if (!ranges.empty()) body.push_back({kSet, add_set(negated, std::move(ranges))});
            } else if (c == '<' || c == '!') {
                Kind kind = kToken;
                if (c == '!') {
                    kind = kNotToken;
                    ++p;
                }
                const auto [id, after] = read_token(p);
                last = body.size();
                n_prev = 1;
                body.push_back({kind, id});
                p = skip_space(after, nested);
            } else if (is_word(c)) {
                const size_t end = word_end(p);
                const uint32_t rule = symbol_for(src_.substr(p, end - p));
                p = skip_space(end, nested);
                last = body.size();
                n_prev = 1;
                body.push_back({kRule, rule});
            } else if (c == '(') {
                p = skip_space(p + 1, true);
                const size_t before = bodies_.size();
                const uint32_t sub = new_rule();
                p = parse_alternatives(p, sub, true);
                n_prev = std::max<uint64_t>(1, bodies_.size() - before);
                last = body.size();
                body.push_back({kRule, sub});
                if (at(p) != ')') throw std::runtime_error("expecting ')'");
                p = skip_space(p + 1, nested);
            } else if (c == '.') {
                last = body.size();
                n_prev = 1;
                body.push_back({kAny, 0});
                p = skip_space(p + 1, nested);
            } else if (c == '*') {
                p = skip_space(p + 1, nested);
                repeat(body, last, n_prev, 0, kNoUpperBound);
            } else if (c == '+') {
                p = skip_space(p + 1, nested);
                repeat(body, last, n_prev, 1, kNoUpperBound);
            } else if (c == '?') {
                p = skip_space(p + 1, nested);
                repeat(body, last, n_prev, 0, 1);
            } else if (c == '{') {
                p = skip_space(p + 1, nested);
                const bool has_lo = is_digit(at(p));
                uint64_t lo = 0;
                if (has_lo) {
                    const size_t end = digits_end(p);
                    lo = std::stoull(src_.substr(p, end - p));
                    p = skip_space(end, nested);
                } else if (at(p) != ',') {
                    throw std::runtime_error("expecting an int");
                }
                uint64_t hi = kNoUpperBound;
                bool has_hi = false;
                if (at(p) == '}') {
                    hi = lo;
                    has_hi = true;
                    p = skip_space(p + 1, nested);
                } else if (at(p) == ',') {
                    p = skip_space(p + 1, nested);
                    if (is_digit(at(p))) {
                        const size_t end = digits_end(p);
                        hi = std::stoull(src_.substr(p, end - p));
                        has_hi = true;
                        p = skip_space(end, nested);
                    }
                    if (!has_lo && !has_hi) throw std::runtime_error("expecting an int");
                    if (at(p) != '}') throw std::runtime_error("expecting '}'");
                    p = skip_space(p + 1, nested);
                } else {
                    throw std::runtime_error("expecting ','");
                }
                // Checked before the clamp below, which would otherwise hide a bad upper bound.
                if (has_hi && hi < lo) throw std::runtime_error("repetition upper bound is below its lower bound");
                if (lo > kRepeatLimit)
                    throw std::runtime_error("number of repetitions exceeds sane defaults, please reduce the number of repetitions");
                if (has_hi && hi > kRepeatLimit) hi = kNoUpperBound;
                repeat(body, last, n_prev, lo, hi);
            } else {
                break;
            }
        }
        return p;
    }

    // Rewrites the item at body[last..] for a repetition of lo to hi times (hi == kNoUpperBound: unbounded):
    // S{m,n} is m copies of S followed by a chain of n-m optional copies; S{m,} ends in a self-recursive rule.
    void repeat(std::vector<Op>& body, size_t last, uint64_t& n_prev, uint64_t lo, uint64_t hi) {
        if (last == body.size()) throw std::runtime_error("expecting preceding item to */+/?/{");
        const bool unbounded = hi == kNoUpperBound;
        const std::vector<Op> unit(body.begin() + static_cast<std::ptrdiff_t>(last), body.end());
        uint64_t copies = 1;
        if (!unbounded && hi > 0) copies = hi;
        else if (lo > 0) copies = lo;
        if (n_prev * copies > kRepeatLimit)
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition "
                                     "exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        if (lo == 0) {
            body.resize(last);
        } else {
            for (uint64_t i = 1; i < lo; ++i) body.insert(body.end(), unit.begin(), unit.end());
        }
        const uint64_t optional = unbounded ? 1 : hi - lo;
        uint32_t tail = 0;
        for (uint64_t i = 0; i < optional; ++i) {
            const uint32_t id = new_rule();
            std::vector<Op> rec = unit;
            if (i > 0 || unbounded) rec.push_back({kRule, unbounded ? id : tail});
            rec.push_back({kAlt, 0});
            rec.push_back({kEnd, 0});
            bodies_[id] = std::move(rec);
            tail = id;
        }
        if (optional > 0) body.push_back({kRule, tail});
        n_prev *= copies;
    }

    size_t parse_rule(size_t p) {
        const size_t end = word_end(p);
        if (end == p) throw std::runtime_error("expecting name");
        const uint32_t id = symbol_for(src_.substr(p, end - p));
        size_t q = skip_space(end, false);
        if (!(at(q) == ':' && at(q + 1) == ':' && at(q + 2) == '=')) throw std::runtime_error("expecting ::=");
        q = skip_space(q + 3, true);
        q = parse_alternatives(q, id, false);
        if (at(q) == '\r') q += at(q + 1) == '\n' ? 2 : 1;
        else if (at(q) == '\n') ++q;
        else if (at(q) != '\0') throw std::runtime_error("expecting newline or end");
        return skip_space(q, true);
    }

    // Rules that can reach themselves without consuming a character. A rule is nullable when one of its
    // alternatives is empty. Edges follow the leftmost rule references, skipping past nullable ones.
    static bool has_left_recursion(const Program& prog) {
        const size_t n = prog.rule_start.size();
        auto body_end = [&](size_t r) { return r + 1 < n ? prog.rule_start[r + 1] : prog.ops.size(); };
        std::vector<char> nullable(n, 0);
        for (size_t r = 0; r < n; ++r) {
            bool at_start = true;
            for (size_t i = prog.rule_start[r]; i < body_end(r); ++i) {
                if (is_separator(prog.ops[i].kind)) {
                    if (at_start) {
                        nullable[r] = 1;
                        break;
                    }
                    at_start = true;
                } else {
                    at_start = false;
                }
            }
        }
        std::vector<std::vector<uint32_t>> edges(n);
        for (size_t r = 0; r < n; ++r) {
            bool leftmost = true;
            for (size_t i = prog.rule_start[r]; i < body_end(r); ++i) {
                const Op& op = prog.ops[i];
                if (op.kind == kRule && leftmost) {
                    edges[r].push_back(op.arg);
                    if (!nullable[op.arg]) leftmost = false;
                } else if (is_separator(op.kind)) {
                    leftmost = true;
                } else {
                    leftmost = false;
                }
            }
        }
        // Depth-first search for a cycle: 0 unvisited, 1 on the current path, 2 finished.
        std::vector<char> color(n, 0);
        std::vector<std::pair<uint32_t, size_t>> path;
        for (size_t s = 0; s < n; ++s) {
            if (color[s]) continue;
            color[s] = 1;
            path.push_back({static_cast<uint32_t>(s), 0});
            while (!path.empty()) {
                const uint32_t v = path.back().first;
                const size_t k = path.back().second;
                if (k < edges[v].size()) {
                    path.back().second = k + 1;
                    const uint32_t w = edges[v][k];
                    if (color[w] == 1) return true;
                    if (color[w] == 0) {
                        color[w] = 1;
                        path.push_back({w, 0});
                    }
                } else {
                    color[v] = 2;
                    path.pop_back();
                }
            }
        }
        return false;
    }
};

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

namespace {

// Interned sets of stacks. Equal sets share one id. The result of reading one character from a set is
// cached, so once a set has been seen, a token only costs table lookups per character.
class SetTable {
public:
    struct Entry {
        uint32_t first = 0;  // stacks of this set are [first, first + count) in `stacks_`
        uint32_t count = 0;
        bool has_empty = false;  // a stack is empty: the text so far is a complete match
        bool all_empty = true;   // every stack is empty (also true for no stacks)
    };

    static constexpr size_t kMaxSets = 65536;

    void reset() {
        stacks_.clear();
        entries_.clear();
        ascii_next_.clear();
        wide_next_.clear();
        by_content_.clear();
        by_signature_.clear();
    }

    bool full() const { return entries_.size() >= kMaxSets; }
    const Entry& entry(uint32_t id) const { return entries_[id]; }
    StackArena::View stack(const Entry& e, uint32_t i) const { return stacks_.view(e.first + i); }

    // Returns the id of the set holding exactly the stacks of `items`.
    uint32_t intern(const StackArena& items) {
        std::vector<StackArena::View> views;
        views.reserve(items.count());
        for (size_t i = 0; i < items.count(); ++i) views.push_back(items.view(i));
        std::sort(views.begin(), views.end(), [](const StackArena::View& a, const StackArena::View& b) {
            return std::lexicographical_compare(a.data, a.data + a.size, b.data, b.data + b.size);
        });
        std::vector<uint32_t> key;
        for (const StackArena::View& v : views) {
            key.push_back(static_cast<uint32_t>(v.size));
            key.insert(key.end(), v.data, v.data + v.size);
        }
        const auto found = by_content_.find(key);
        if (found != by_content_.end()) return found->second;

        Entry e;
        e.first = static_cast<uint32_t>(stacks_.count());
        e.count = static_cast<uint32_t>(views.size());
        for (const StackArena::View& v : views) {
            stacks_.append(v.data, v.size);
            if (v.size == 0) e.has_empty = true;
            else e.all_empty = false;
        }
        const uint32_t id = static_cast<uint32_t>(entries_.size());
        entries_.push_back(e);
        ascii_next_.insert(ascii_next_.end(), 128, -1);
        by_content_.emplace(std::move(key), id);
        return id;
    }

    // The set after reading character `cp` from set `id`.
    uint32_t step(const Program& prog, uint32_t id, uint32_t cp, Work& w) {
        if (cp < 128) {
            const int32_t cached = ascii_next_[id * 128 + cp];
            if (cached >= 0) return static_cast<uint32_t>(cached);
        } else {
            const auto it = wide_next_.find(key_of(id, cp));
            if (it != wide_next_.end()) return it->second;
        }
        const uint32_t result = compute_step(prog, id, cp, w);
        if (cp < 128) ascii_next_[id * 128 + cp] = static_cast<int32_t>(result);
        else wide_next_.emplace(key_of(id, cp), result);
        return result;
    }

private:
    static uint64_t key_of(uint32_t id, uint32_t cp) { return (static_cast<uint64_t>(id) << 32) | cp; }

    // Stacks whose top accepts `cp` advance; the rest vanish. Two characters that make the same stacks
    // advance give the same successor set, so results are also shared by that signature.
    uint32_t compute_step(const Program& prog, uint32_t id, uint32_t cp, Work& w) {
        const Entry e = entries_[id];
        w.signature.clear();
        w.signature.push_back(id);
        for (uint32_t i = 0; i < e.count; ++i) {
            const StackArena::View s = stack(e, i);
            if (s.size == 0) continue;
            const Op& op = prog.ops[s.data[s.size - 1]];
            if (op.kind == kAny || (op.kind == kSet && prog.sets[op.arg].matches(cp))) w.signature.push_back(i);
        }
        const auto found = by_signature_.find(w.signature);
        if (found != by_signature_.end()) return found->second;

        w.build.clear();
        for (size_t k = 1; k < w.signature.size(); ++k) {
            const StackArena::View s = stack(e, w.signature[k]);
            const uint32_t pos = s.data[s.size - 1];
            w.step.assign(s.data, s.data + s.size - 1);
            if (!is_separator(prog.ops[pos + 1].kind)) w.step.push_back(pos + 1);
            expand(prog, w.step.data(), w.step.size(), w.build, w);
        }
        const uint32_t result = intern(w.build.items());
        by_signature_.emplace(w.signature, result);
        return result;
    }

    StackArena stacks_;
    std::vector<Entry> entries_;
    std::vector<int32_t> ascii_next_;                         // [id * 128 + cp] -> next set, or -1
    std::unordered_map<uint64_t, uint32_t> wide_next_;        // (id, cp >= 128) -> next set
    std::map<std::vector<uint32_t>, uint32_t> by_content_;    // canonical stacks -> set id
    std::map<std::vector<uint32_t>, uint32_t> by_signature_;  // (id, advancing stacks) -> next set
};

}  // namespace

struct Grammar::State {
    Program prog;
    mutable SetTable table;
    mutable Work work;
    uint32_t configs = 0;  // set id: the stacks the state is in
    uint32_t text = 0;     // set id: the stacks of `configs` whose top is a character set or any
    Utf8State utf8;

    // Derives `text` from `configs`. Call after `configs` changes.
    void refresh() {
        work.build.clear();
        const SetTable::Entry e = table.entry(configs);
        for (uint32_t i = 0; i < e.count; ++i) {
            const StackArena::View s = table.stack(e, i);
            if (s.size == 0) continue;
            const Kind kind = prog.ops[s.data[s.size - 1]].kind;
            if (kind == kSet || kind == kAny) work.build.insert(s.data, s.size);
        }
        text = table.intern(work.build.items());
    }

    // Applies one token's bytes. `u` is the partial UTF-8 state before the token and is not changed.
    // Returns true when some stack survives. With `out` non-null, the surviving stacks are written there.
    bool transition(int32_t token, std::string_view piece, Utf8State& u, StackSet* out) const {
        if (piece.empty()) return false;
        const Utf8State start = u;
        Utf8State end = start;
        uint32_t cp = 0;
        for (const unsigned char byte : piece)
            if (end.feed(byte, cp) == Utf8State::kBad) return false;
        u = end;

        bool any = false;
        // Token references: the token must complete a character that started on a boundary.
        const uint32_t id = static_cast<uint32_t>(token);
        if (start.remaining == 0 && end.remaining == 0) {
            const SetTable::Entry e = table.entry(configs);
            for (uint32_t i = 0; i < e.count; ++i) {
                const StackArena::View s = table.stack(e, i);
                if (s.size == 0) continue;
                const uint32_t pos = s.data[s.size - 1];
                const Op& op = prog.ops[pos];
                const bool hit = (op.kind == kToken && op.arg == id) || (op.kind == kNotToken && op.arg != id);
                if (!hit) continue;
                if (out == nullptr) return true;
                any = true;
                work.step.assign(s.data, s.data + s.size - 1);
                if (!is_separator(prog.ops[pos + 1].kind)) work.step.push_back(pos + 1);
                expand(prog, work.step.data(), work.step.size(), *out, work);
            }
        }

        // Characters: each completed code point moves the text stacks on.
        uint32_t cur = text;
        Utf8State walk = start;
        for (const unsigned char byte : piece) {
            if (walk.feed(byte, cp) != Utf8State::kDone) continue;
            cur = table.step(prog, cur, cp, work);
            if (table.entry(cur).count == 0) break;
        }

        const SetTable::Entry e = table.entry(cur);
        for (uint32_t i = 0; i < e.count; ++i) {
            const StackArena::View s = table.stack(e, i);
            if (end.remaining != 0) {
                // A partial character is still open: the stack must be able to complete it.
                if (s.size == 0) continue;
                if (!partial_may_match(prog, prog.ops[s.data[s.size - 1]], end)) continue;
            }
            if (out == nullptr) return true;
            any = true;
            out->insert(s.data, s.size);
        }
        return any;
    }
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
            const int high = hex_value(wire[i]), low = hex_value(wire[i + 1]);
            if (high < 0 || low < 0) throw std::runtime_error("expecting two hex digits in grammar");
            const char byte = static_cast<char>(high * 16 + low);
            if (byte == 0) throw std::runtime_error("NUL in grammar source, use an escape instead");
            source.push_back(byte);
        }
        Utf8State check;
        uint32_t cp = 0;
        for (const unsigned char byte : source)
            if (check.feed(byte, cp) == Utf8State::kBad) throw std::runtime_error("invalid UTF-8 in grammar source");
        if (check.remaining) throw std::runtime_error("incomplete UTF-8 in grammar source");

        auto state = std::make_unique<State>();
        state->prog = Compiler(vocab).build(std::move(source));
        const Program& prog = state->prog;
        // Each alternative of the root rule, expanded into the initial stacks.
        StackSet& initial = state->work.next;
        initial.clear();
        size_t pos = prog.root;
        for (;;) {
            if (is_separator(prog.ops[pos].kind)) {
                expand(prog, nullptr, 0, initial, state->work);
            } else {
                const uint32_t start = static_cast<uint32_t>(pos);
                expand(prog, &start, 1, initial, state->work);
            }
            while (!is_separator(prog.ops[pos].kind)) ++pos;
            if (prog.ops[pos++].kind == kEnd) break;
        }
        state->configs = state->table.intern(initial.items());
        state->refresh();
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
    return state_->utf8.remaining == 0 && state_->table.entry(state_->configs).has_empty;
}

bool Grammar::complete() const {
    return state_->utf8.remaining == 0 && state_->table.entry(state_->configs).all_empty;
}

bool Grammar::allows(int32_t token, const GrammarVocabulary& vocab, std::span<const int64_t> eos) const {
    if (std::find(eos.begin(), eos.end(), token) != eos.end()) return accepting();
    Utf8State u = state_->utf8;
    return state_->transition(token, vocab.piece(token), u, nullptr);
}

void Grammar::accept(int32_t token, const GrammarVocabulary& vocab) {
    // EOS (a non-text piece) already passed accepting() and requires no stack update.
    const auto piece = vocab.piece(token);
    if (piece.empty()) return;
    State& s = *state_;
    Utf8State u = s.utf8;
    StackSet& next = s.work.next;
    next.clear();
    if (!s.transition(token, piece, u, &next)) throw std::runtime_error("selected token no longer matches grammar");
    s.utf8 = u;
    if (s.table.full()) {
        // The cache grew too large: start it again, keeping only the new state.
        s.table.reset();
    }
    s.configs = s.table.intern(next.items());
    s.refresh();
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

