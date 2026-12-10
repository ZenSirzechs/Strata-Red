#include "strata/kernels/loop_adapter.hpp"

#include <cstdio>

using namespace strata::kernels;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    constexpr int32_t close = 248069;
    const int32_t tokens[] = {close, 7, close, 8};
    // A prompt's closing token and an uncommitted draft do not trigger the switch.
    CHECK(loop_answer_switch_after_commit(tokens, 1, 99, 100, close) == -1);
    CHECK(loop_answer_switch_after_commit(tokens, 2, 99, 100, close) == -1);
    CHECK(loop_answer_switch_after_commit(tokens, 3, 99, 100, close) == 102);
    CHECK(loop_answer_switch_after_commit(tokens, 4, 100, 100, close) == 104);
    CHECK(loop_answer_switch_after_commit(tokens, 4, 100, 100, -1) == -1);
    const int32_t path[] = {1, 3, 2};
    CHECK(loop_answer_switch_after_commit(tokens, 2, 100, 100, close, path) == -1);
    CHECK(loop_answer_switch_after_commit(tokens, 3, 100, 100, close, path) == 103);

    // Both the rewind and the carry use an exclusive end position.
    CHECK(loop_stale_after_rewind(102, 101) == -1);
    CHECK(loop_stale_after_rewind(102, 102) == -1);
    CHECK(loop_stale_after_rewind(102, 103) == 102);
    CHECK(loop_stale_after_rewind(-1, 103) == -1);
    CHECK(loop_pass_carry_from(102, 103) == 102);       // direct decode or an ordinary read
    CHECK(loop_pass_carry_from(102, 102) == -1);
    CHECK(loop_pass_carry_from(102, 160, 110) == 102);  // stale answer followed by fast continuation
    CHECK(loop_pass_carry_from(102, 160, 90) == 90);
    CHECK(loop_pass_carry_from(-1, 160, 0) == 0);       // cold fast prefill
    CHECK(loop_pass_carry_from(-1, 160, 110) == 110);    // fast continuation of a complete session

    CHECK(loop_passes_checkpointable(102, 102));
    CHECK(!loop_passes_checkpointable(102, 103));       // a park or file save must carry first
    CHECK(loop_passes_checkpointable(-1, 103));

    const uint64_t full = loop_cache_key_for(true, 3, 0.0f, false, 248068, close);
    const uint64_t answer = loop_cache_key_for(true, 3, 0.0f, false, 248068, close, true);
    CHECK(full != answer);
    CHECK(answer != loop_cache_key_for(true, 3, 0.0f, false, 248068, close + 1, true));
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, 248068, close, true) == 1);
    CHECK(loop_cache_key_for(false, 3, 0.0f, false, 248068, close, true) == 0);

    std::puts("loop_answer_rules_test: all checks passed");
    return 0;
}
