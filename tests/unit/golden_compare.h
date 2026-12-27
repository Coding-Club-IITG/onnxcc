#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <span>

struct GoldenCompareResult {
    bool passed = false;
    bool size_mismatch = false;
    std::size_t expected_size = 0;
    std::size_t actual_size = 0;
    std::size_t worst_index = 0;
    float expected = 0.0f;
    float actual = 0.0f;
    float error = 0.0f;
};

GoldenCompareResult compare_golden(std::span<const float> expected, std::span<const float> actual, float tolerance);

testing::AssertionResult golden_matches(std::span<const float> expected, std::span<const float> actual, float tolerance);