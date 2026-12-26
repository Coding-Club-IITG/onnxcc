#include <cmath>

#include "golden_compare.h"

GoldenCompareResult compare_golden(std::span<const float> expected, std::span<const float> actual, float tolerance) {
    GoldenCompareResult result;
    if (expected.size() != actual.size()) {
        result.size_mismatch = true;
        result.expected_size = expected.size();
        result.actual_size = actual.size();
        return result;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        const float err = std::fabs(expected[i] - actual[i]);
        if (!std::isfinite(err) || !std::isfinite(expected[i]) || !std::isfinite(actual[i])) {
            result.worst_index = i;
            result.expected = expected[i];
            result.actual = actual[i];
            result.error = err;
            return result;
        }
        if(err > result.error) {
            result.worst_index = i;
            result.error = err;
            result.expected = expected[i];
            result.actual = actual[i];
        }
    }
    if (result.error <= tolerance) result.passed = true;
    return result;
}