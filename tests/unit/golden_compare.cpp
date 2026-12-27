#include <cmath>
#include <format>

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

testing::AssertionResult golden_matches(std::span<const float> expected, std::span<const float> actual, float tolerance) {
    const GoldenCompareResult result = compare_golden(expected, actual, tolerance);

    if(result.passed) {
        return testing::AssertionSuccess();
    }

    if(result.size_mismatch) {
        return testing::AssertionFailure() << std::format("size mismatch: expected {} elements, actual {} elements", result.expected_size, result.actual_size);
    }

    return testing::AssertionFailure() << std::format("worst [{}]: expected {}, actual {}, error {}, tolerance {}", result.worst_index, result.expected, result.actual, result.error, tolerance);
}