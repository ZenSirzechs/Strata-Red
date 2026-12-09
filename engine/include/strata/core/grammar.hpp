#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace strata::kernels { struct SamplerParams; }

namespace strata::core {

class GrammarVocabulary {
public:
    GrammarVocabulary();
    ~GrammarVocabulary();
    bool load(const std::string& pack, int64_t vocab_size, std::string& error);
    std::string_view piece(int32_t id) const;
    int32_t token(std::string_view text) const;

private:
    struct Data;
    std::unique_ptr<Data> data_;
};

// One instance per generation. Its stacks and partial UTF-8 state only advance on accepted tokens.
class Grammar {
public:
    Grammar();
    ~Grammar();
    bool parse_hex(std::string_view wire, const GrammarVocabulary& vocab, std::string& error);
    bool accepting() const;
    bool complete() const;
    bool allows(int32_t token, const GrammarVocabulary& vocab, std::span<const int64_t> eos) const;
    void accept(int32_t token, const GrammarVocabulary& vocab);
    int32_t sample(std::span<float> logits, const GrammarVocabulary& vocab, std::span<const int64_t> eos,
                   const kernels::SamplerParams& settings, std::span<const float> bias,
                   std::span<const int32_t> history, int64_t position) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::core
