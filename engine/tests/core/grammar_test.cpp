// Unit test for the GBNF grammar (engine/src/core/grammar.cpp): which grammars parse, and what the matcher allows
// token by token. The expected values are fixed here. CPU only: it reads the tokenizer files of the Qwen4 pack.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

#include "strata/core/grammar.hpp"

using strata::core::Grammar;
using strata::core::GrammarVocabulary;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

// A Qwen4 pack folder; set STRATA_TEST_QWEN4_PACK to point at one. Without it the test is skipped.
const char* qwen4_pack() {
    const char* env = std::getenv("STRATA_TEST_QWEN4_PACK");
    return env && *env ? env : "";
}
constexpr int64_t kVocab = 248320;
const std::array<int64_t, 2> kEos{248046, 248044};

// A JSON object: every value kind, string escapes, numbers with fraction and exponent, nesting through value.
constexpr const char* kJsonObject = R"g(
root   ::= object
value  ::= object | array | string | number | "true" | "false" | "null"
object ::= "{" ws ( member ( "," ws member )* )? "}"
member ::= string ws ":" ws value ws
array  ::= "[" ws ( value ws ( "," ws value ws )* )? "]"
string ::= "\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
ws     ::= [ \t\n]*
)g";

// parse_hex takes the grammar as hex-encoded UTF-8 bytes.
std::string hex_of(std::string_view bytes) {
    static const char digits[] = "0123456789abcdef";
    std::string out;
    for (const unsigned char c : bytes) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

bool parses(const GrammarVocabulary& vocab, std::string_view gbnf) {
    Grammar g;
    std::string error;
    return g.parse_hex(hex_of(gbnf), vocab, error);
}

// Returns the id of a token written as text, or -1 (the caller checks it).
int32_t tok(const GrammarVocabulary& vocab, const char* text) {
    const int32_t id = vocab.token(text);
    if (id < 0) {
        std::fprintf(stderr, "FAIL no single token for \"%s\"\n", text);
        ++failed;
    }
    return id;
}

// The id of the token whose piece is exactly these bytes (used for pieces that cut a UTF-8 character).
int32_t find_piece(const GrammarVocabulary& vocab, std::string_view bytes) {
    for (int32_t id = 0; id < kVocab; ++id)
        if (vocab.piece(id) == bytes) return id;
    return -1;
}

}  // namespace

int main() {
    const char* kPack = qwen4_pack();
    if (!*kPack || !std::filesystem::exists(std::string(kPack) + "/tokenizer/token_type.json")) {
        std::printf("SKIP grammar_test: vocabulary pack not found at %s\n", kPack);
        return 77;
    }
    GrammarVocabulary vocab;
    std::string error;
    if (!vocab.load(kPack, kVocab, error)) {
        std::printf("SKIP grammar_test: cannot load vocabulary: %s\n", error.c_str());
        return 77;
    }

    // An undefined rule is named in the error.
    {
        Grammar g;
        std::string perr;
        CHECK(!g.parse_hex(hex_of("root ::= missing-rule"), vocab, perr));
        CHECK(perr.find("missing-rule") != std::string::npos);
    }

    // Grammars that must parse.
    CHECK(parses(vocab, R"(root ::= "a")"));
    CHECK(parses(vocab, R"(root ::= "\n\r\t\\\"\[\]\x41\u00e9\U0001F600")"));
    CHECK(parses(vocab, R"(root ::= [a-z0-9_])"));
    CHECK(parses(vocab, R"(root ::= [^a-z\n\]])"));
    CHECK(parses(vocab, R"(root ::= .)"));
    CHECK(parses(vocab, R"(root ::= "a"* "b"+ "c"? "d"{2} "e"{2,} "f"{2,4} "g"{,3})"));
    CHECK(parses(vocab, R"(root ::= ("a" | "b")+)"));
    CHECK(parses(vocab, R"(root ::= "x" | ("y" ("z" | "")))"));
    CHECK(parses(vocab, "root ::= item\nitem ::= \"a\""));  // rule used before it is defined
    CHECK(parses(vocab, "root ::=\n  \"a\" \"b\"\n"));  // one rule, body on the next line
    CHECK(parses(vocab, "root ::= \"a\" |\n  \"b\"\n"));  // alternatives continued after a trailing |
    CHECK(parses(vocab, "root ::= (\"a\"\n  | \"b\")\n"));  // alternatives inside a group over two lines
    CHECK(parses(vocab, "# a comment\nroot ::= \"a\" # trailing comment\n"));

    CHECK(parses(vocab, kJsonObject));  // a JSON object grammar: nested rules, classes, counts, recursion

    // Grammars that must fail.
    CHECK(!parses(vocab, R"(foo ::= "a")"));                   // no root
    CHECK(!parses(vocab, R"(root ::= missing)"));              // undefined rule
    CHECK(!parses(vocab, R"(root ::= root "a" | "a")"));       // left recursion
    CHECK(!parses(vocab, "a ::= b \"x\"\nb ::= a \"y\"\nroot ::= a"));  // indirect left recursion
    CHECK(!parses(vocab, R"(root ::= "a"{3,2})"));             // n below m
    CHECK(!parses(vocab, R"(root ::= "\q")"));                 // bad escape
    CHECK(!parses(vocab, R"(root ::= "abc)"));                 // unclosed string
    CHECK(!parses(vocab, R"(root ::= ("a")"));                 // unclosed group
    CHECK(!parses(vocab, std::string("root ::= \"") + '\xFF' + "\""));  // invalid UTF-8 source

    // {"a":1} through the JSON object grammar: only "{" may start, "}" may close at once, and the grammar is
    // complete only after the final "}".
    {
        Grammar g;
        CHECK(g.parse_hex(hex_of(kJsonObject), vocab, error));
        const std::span<const int64_t> eos(kEos);
        const int32_t open = tok(vocab, "{"), close = tok(vocab, "}"), quote = tok(vocab, "\""), a = tok(vocab, "a"),
                      colon = tok(vocab, ":"), one = tok(vocab, "1");
        CHECK(g.allows(open, vocab, eos) && !g.allows(close, vocab, eos) && !g.allows(a, vocab, eos));
        g.accept(open, vocab);
        CHECK(g.allows(close, vocab, eos) && g.allows(quote, vocab, eos) && !g.allows(one, vocab, eos));
        for (const int32_t id : {quote, a, quote, colon}) {
            CHECK(g.allows(id, vocab, eos));
            g.accept(id, vocab);
        }
        CHECK(!g.allows(close, vocab, eos) && g.allows(one, vocab, eos));
        g.accept(one, vocab);
        CHECK(!g.accepting() && g.allows(close, vocab, eos) && !g.allows(kEos[0], vocab, eos));
        g.accept(close, vocab);
        CHECK(g.accepting() && g.complete() && g.allows(kEos[0], vocab, eos) && !g.allows(open, vocab, eos));
    }

    // "yes" | "no": EOS is refused before the grammar can end, and the grammar is complete after "yes".
    {
        Grammar g;
        CHECK(g.parse_hex(hex_of(R"(root ::= "yes" | "no")"), vocab, error));
        const int32_t yes = tok(vocab, "yes"), no = tok(vocab, "no");
        const std::span<const int64_t> eos(kEos);
        CHECK(g.allows(yes, vocab, eos) && g.allows(no, vocab, eos));
        CHECK(!g.allows(kEos[0], vocab, eos));
        CHECK(!g.accepting() && !g.complete());
        g.accept(yes, vocab);
        CHECK(g.accepting() && g.complete());
        CHECK(g.allows(kEos[0], vocab, eos));
        CHECK(!g.allows(no, vocab, eos));
    }

    // [0-9]+: accepting after one digit, but not complete, since more digits may follow.
    {
        Grammar g;
        CHECK(g.parse_hex(hex_of("root ::= [0-9]+"), vocab, error));
        const int32_t one = tok(vocab, "1"), letter = tok(vocab, "a");
        const std::span<const int64_t> eos(kEos);
        CHECK(!g.accepting());
        CHECK(g.allows(one, vocab, eos) && !g.allows(letter, vocab, eos));
        g.accept(one, vocab);
        CHECK(g.accepting() && !g.complete());
        CHECK(g.allows(one, vocab, eos) && g.allows(kEos[0], vocab, eos));
        CHECK(!g.allows(letter, vocab, eos));
    }

    // "é" (C3 A9) with the two bytes in separate tokens: the text is not accepting between them.
    {
        const int32_t lead = find_piece(vocab, "\xC3");
        const int32_t tail = find_piece(vocab, "\xA9");
        CHECK(lead >= 0 && tail >= 0);
        if (lead >= 0 && tail >= 0) {
            Grammar g;
            CHECK(g.parse_hex(hex_of(R"(root ::= "é")"), vocab, error));
            const std::span<const int64_t> eos(kEos);
            CHECK(g.allows(lead, vocab, eos) && !g.allows(tail, vocab, eos));
            g.accept(lead, vocab);
            CHECK(!g.accepting() && !g.complete());
            CHECK(!g.allows(kEos[0], vocab, eos));
            CHECK(g.allows(tail, vocab, eos));
            g.accept(tail, vocab);
            CHECK(g.accepting() && g.complete());
        }
    }

    // [a]{2,3}: two or three a's. Accepting from two; complete only after three.
    {
        Grammar g;
        CHECK(g.parse_hex(hex_of("root ::= [a]{2,3}"), vocab, error));
        const int32_t a = tok(vocab, "a");
        const std::span<const int64_t> eos(kEos);
        g.accept(a, vocab);
        CHECK(!g.accepting() && !g.complete());
        CHECK(!g.allows(kEos[0], vocab, eos));
        g.accept(a, vocab);
        CHECK(g.accepting() && !g.complete());
        CHECK(g.allows(a, vocab, eos) && g.allows(kEos[0], vocab, eos));
        g.accept(a, vocab);
        CHECK(g.accepting() && g.complete());
        CHECK(!g.allows(a, vocab, eos) && g.allows(kEos[0], vocab, eos));
    }

    // "a"{,2}: the empty text is already a complete match, and the grammar is complete after two a's.
    {
        Grammar g;
        CHECK(g.parse_hex(hex_of(R"(root ::= "a"{,2})"), vocab, error));
        const int32_t a = tok(vocab, "a");
        const std::span<const int64_t> eos(kEos);
        CHECK(g.accepting() && !g.complete());
        CHECK(g.allows(a, vocab, eos));
        g.accept(a, vocab);
        g.accept(a, vocab);
        CHECK(g.accepting() && g.complete());
        CHECK(!g.allows(a, vocab, eos));
    }

    if (failed == 0) std::printf("all checks passed\n");
    else std::printf("%d check(s) failed\n", failed);
    return failed == 0 ? 0 : 1;
}
