#pragma once

#include "strata/ling32/ling32_json.hpp"

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>

namespace strata::spec {

struct ThinkTokenIds {
    int32_t start = -1, end = -1;

    bool valid() const { return start >= 0 && end >= 0 && start != end; }
};

inline bool parse_think_token_ids(std::string_view start, std::string_view end, ThinkTokenIds& ids) {
    auto parse = [](std::string_view text, int32_t& id) {
        if (text.empty()) return false;
        const char* last = text.data() + text.size();
        const auto r = std::from_chars(text.data(), last, id);
        return r.ec == std::errc{} && r.ptr == last;
    };
    return parse(start, ids.start) && parse(end, ids.end) && ids.valid();
}

// Pack vocab.json includes special tokens. An embedded HF tokenizer can list them in added_tokens instead.
inline ThinkTokenIds think_tokens_from_json(std::string_view text, int64_t vocab_size = INT64_MAX) {
    using namespace strata::ling32::json;
    if (text.empty()) return {};
    auto id = [vocab_size](const JVal* v) -> int32_t {
        return v && v->is_int && v->i64 >= 0 && v->i64 <= INT32_MAX && v->i64 < vocab_size ? (int32_t) v->i64 : -1;
    };
    try {
        const JVal root = JsonParser(text.data(), text.size()).parse();
        const JVal* model = root.get("model");
        const JVal* vocab = model ? model->get("vocab") : &root;
        ThinkTokenIds ids{vocab ? id(vocab->get("<think>")) : -1, vocab ? id(vocab->get("</think>")) : -1};
        if (const JVal* added = root.get("added_tokens")) {
            for (const JVal& token : added->a) {
                const JVal* content = token.get("content");
                if (!content) continue;
                if (content->s == "<think>") ids.start = id(token.get("id"));
                if (content->s == "</think>") ids.end = id(token.get("id"));
            }
        }
        return ids;
    } catch (const std::runtime_error&) {
        return {};
    }
}

inline ThinkTokenIds think_tokens_from_pack(const std::filesystem::path& pack, int64_t vocab_size = INT64_MAX) {
    std::ifstream file(pack / "tokenizer" / "vocab.json", std::ios::binary);
    if (!file) {
        file.clear();
        file.open(pack / "vocab.json", std::ios::binary);
    }
    if (!file) return {};
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    return think_tokens_from_json(text, vocab_size);
}

inline ThinkTokenIds resolve_think_tokens(const std::filesystem::path& pack, ThinkTokenIds override_ids = {},
                                         int64_t vocab_size = INT64_MAX, std::string_view embedded = {}) {
    const ThinkTokenIds from_tokenizer = embedded.empty() ? think_tokens_from_pack(pack, vocab_size)
                                                         : think_tokens_from_json(embedded, vocab_size);
    if (override_ids.valid()) {
        const char* source = override_ids.start == from_tokenizer.start && override_ids.end == from_tokenizer.end
                                 ? "tokenizer" : "--loop-cd-think-ids";
        std::fprintf(stderr, "strata: think tokens <think>=%d </think>=%d (from %s)\n",
                     (int) override_ids.start, (int) override_ids.end, source);
        return override_ids;
    }
    std::fprintf(stderr, "strata: think tokens <think>=%d </think>=%d (from tokenizer)%s\n",
                 (int) from_tokenizer.start, (int) from_tokenizer.end,
                 from_tokenizer.valid() ? "" : ". Tokenizer has no usable pair. Thinking gates and STRATA_LOOP_ANSWER_T1 are disabled.");
    return from_tokenizer.valid() ? from_tokenizer : ThinkTokenIds{};
}

}  // namespace strata::spec
