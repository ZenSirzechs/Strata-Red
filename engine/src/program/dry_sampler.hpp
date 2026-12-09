#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::program {

struct DrySampler {
    float multiplier = 0.0f;
    float base = 1.75f;
    int allowed = 2;
    int last_n = -1;

    bool enabled() const { return multiplier > 0 && base >= 1 && last_n != 0; }

    // Token sequences separated by semicolons. The server resolves text breakers with its tokenizer.
    bool parse_breakers(const std::string& text, int vocab) {
        std::istringstream list(text);
        std::string sequence;
        while (std::getline(list, sequence, ';')) {
            std::istringstream ids(sequence);
            std::string value;
            std::vector<int32_t> tokens;
            while (std::getline(ids, value, ',')) {
                char* end = nullptr;
                const long id = std::strtol(value.c_str(), &end, 10);
                if (end == value.c_str() || *end || id < 0 || id >= vocab) return false;
                tokens.push_back((int32_t) id);
            }
            if (tokens.empty()) return false;
            breakers[tokens.front()].emplace_back(tokens.begin() + 1, tokens.end());
        }
        return true;
    }

    bool apply(const std::vector<int32_t>& history, std::vector<float>& bias) {
        const int n = last_n < 0 ? (int) history.size() : std::min(last_n, (int) history.size());
        if (n <= allowed) return false;
        const auto recent = [&](int i) { return history[history.size() - 1 - (size_t) i]; };
        int limit = n;
        for (int i = 0; i < n; ++i) {
            const auto it = breakers.find(recent(i));
            if (it == breakers.end()) continue;
            int longest = -1;
            for (const auto& tail : it->second) {
                const int length = (int) tail.size();
                if (length <= i && length > longest &&
                    std::equal(tail.rbegin(), tail.rend(), history.rbegin() + (i - length)))
                    longest = length;
            }
            if (longest >= 0) {
                limit = i - longest;
                break;
            }
        }
        if (limit < allowed) return false;

        // The Z algorithm finds all earlier matches of the current suffix in linear time.
        matches.assign(n, 0);
        repeats.clear();
        int left = 0, right = 0;
        for (int i = 1; i < n; ++i) {
            int length = i < right ? std::min(right - i, matches[i - left]) : 0;
            while (i + length < n && recent(length) == recent(i + length)) ++length;
            matches[i] = length;
            if (i + length > right) {
                left = i;
                right = i + length;
            }
            length = std::min(length, limit);
            if (length >= allowed) {
                const int32_t next = recent(i - 1);
                if (next >= 0 && (size_t) next < bias.size())
                    repeats[next] = std::max(repeats[next], length);
            }
        }
        const int max_exp = base > 1.000001f ? (int) (88.7228391f / std::log(base)) : 0;
        bool applied = false;
        for (const auto& [token, length] : repeats) {
            const auto it = breakers.find(token);
            if (it != breakers.end() && std::any_of(it->second.begin(), it->second.end(),
                                                   [](const auto& tail) { return tail.empty(); }))
                continue;
            const int exponent = max_exp > 0 ? std::min(length - allowed, max_exp) : length - allowed;
            bias[(size_t) token] -= multiplier * std::pow(base, exponent);
            applied = true;
        }
        return applied;
    }

private:
    std::unordered_map<int32_t, std::vector<std::vector<int32_t>>> breakers;
    std::vector<int> matches;
    std::unordered_map<int32_t, int> repeats;
};

}  // namespace strata::program
