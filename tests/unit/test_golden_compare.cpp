#include <gtest/gtest.h>

#include <cstddef>
#include <cmath>
#include <limits>
#include <vector>
#include <string>

#include "golden_compare.h"

// two identical buffers must pass with zero error.
TEST(GoldenCompare, IdenticalBuffersPass) {
    const std::vector<float> expected = {0.0f, 1.5f, -2.25f, 3.75f};
    const std::vector<float> actual = {0.0f, 1.5f, -2.25f, 3.75f};

    const GoldenCompareResult result = compare_golden(expected, actual, 1e-5f);

    EXPECT_TRUE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_FLOAT_EQ(result.error, 0.0f);
}

// A single out-of-tolerance element must fail and report its exact index,
// expected value, actual value, and absolute error.
TEST(GoldenCompare, SingleValueChangedFailsWithIndexAndValues) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> actual = {1.0f, 2.0f, 3.5f, 4.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.25f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 2u);
    EXPECT_NEAR(result.expected, 3.0f, 1e-9);
    EXPECT_NEAR(result.actual, 3.5f, 1e-9);
    EXPECT_NEAR(result.error, 0.5f, 1e-9);
}

// When multiple elements exceed the tolerance, the comparator must report
// the element with the largest absolute error, not just the first failure.
TEST(GoldenCompare, TwoBadValuesReportsBiggerError) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> actual = {1.5f, 2.0f, 1.5f, 4.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.25f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 2u);
    EXPECT_FLOAT_EQ(result.expected, 3.0f);
    EXPECT_FLOAT_EQ(result.actual, 1.5f);
    EXPECT_FLOAT_EQ(result.error, 1.5f);
}

TEST(GoldenCompare, ErrorJustUnderTolerancePasses) {
    const std::vector<float> expected = {1.0f, 2.0f};
    const std::vector<float> actual = {1.25f, 2.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_TRUE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 0u);
    EXPECT_FLOAT_EQ(result.error, 0.25f);
}

TEST(GoldenCompare, ErrorJustOverToleranceFails) {
    const std::vector<float> expected = {1.0f, 2.0f};
    const std::vector<float> actual = {1.75f, 2.0f}; 

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 0u);
    EXPECT_FLOAT_EQ(result.expected, 1.0f);
    EXPECT_FLOAT_EQ(result.actual, 1.75f);
    EXPECT_FLOAT_EQ(result.error, 0.75f);
}

// Mismatched buffer lengths must fail via size_mismatch without reading
// past the end of the shorter buffer.
TEST(GoldenCompare, DifferentSizesFail) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
    const std::vector<float> actual = {1.0f, 2.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 1.0f);

    EXPECT_FALSE(result.passed);
    EXPECT_TRUE(result.size_mismatch);
    EXPECT_EQ(result.expected_size, 3u);
    EXPECT_EQ(result.actual_size, 2u);
}

// the comparator must fail on NaN and treat it as worse than any finite
// error (before or after).
TEST(GoldenCompare, NanInActualFailsAsWorstElement) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
    const std::vector<float> actual = {100.0f, nan, 200.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 1u);
    EXPECT_FLOAT_EQ(result.expected, 2.0f);
    EXPECT_TRUE(std::isnan(result.actual));
    EXPECT_TRUE(std::isnan(result.error));
}

// +/-inf in actual output must fail and be reported as the
// worst element over large finite errors.
TEST(GoldenCompare, InfinityInActualFailsAsWorstElement) {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
    const std::vector<float> actual = {100.0f, 2.0f, -inf};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 2u);
    EXPECT_FLOAT_EQ(result.expected, 3.0f);
    EXPECT_TRUE(std::isinf(result.actual));
    EXPECT_TRUE(std::isinf(result.error));
}

// Bigger error comes before a smaller error, so a buggy loop that simply
// overwrites with the last bad element will fail this test.
TEST(GoldenCompare, TwoBadValuesBiggerFirstReportsBiggerError) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> actual = {2.5f, 2.0f, 3.5f, 4.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.25f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 0u);
    EXPECT_FLOAT_EQ(result.expected, 1.0f);
    EXPECT_FLOAT_EQ(result.actual, 2.5f);
    EXPECT_FLOAT_EQ(result.error, 1.5f);
}

// exact error 0.5 with tolerance 0.5 must pass, catching an
// accidental `<` instead of `<=`.
TEST(GoldenCompare, ErrorEqualToTolerancePasses) {
    const std::vector<float> expected = {1.0f, 2.0f};
    const std::vector<float> actual = {1.5f, 2.0f};  // exact error: 0.5 == 0.5

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_TRUE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 0u);
    EXPECT_FLOAT_EQ(result.error, 0.5f);
}

// Matching infinities at the same index produce (inf - inf) == NaN and must fail.
TEST(GoldenCompare, InfinityInBothBuffersAtSameIndexFails) {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> expected = {1.0f, inf, 3.0f};
    const std::vector<float> actual = {1.0f, inf, 3.0f};

    const GoldenCompareResult result = compare_golden(expected, actual, 0.5f);

    EXPECT_FALSE(result.passed);
    EXPECT_FALSE(result.size_mismatch);
    EXPECT_EQ(result.worst_index, 1u);
    EXPECT_TRUE(std::isinf(result.expected));
    EXPECT_TRUE(std::isinf(result.actual));
    EXPECT_TRUE(std::isnan(result.error));
}

// Passing comparison returns a truthy AssertionResult.
TEST(GoldenMatches, IdenticalBuffersPass) {
    const std::vector<float> expected = {0.0f, 1.5f, -2.25f, 3.75f};
    const std::vector<float> actual = {0.0f, 1.5f, -2.25f, 3.75f};

    const testing::AssertionResult result = golden_matches(expected, actual, 1e-5f);

    EXPECT_TRUE(result);
}

// A single out-of-tolerance value fails and formats the worst index, actual value,
// and error into the assertion message.
TEST(GoldenMatches, OneBadValueIncludesDetailsInMessage) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> actual = {1.0f, 2.0f, 3.5f, 4.0f};

    const testing::AssertionResult result = golden_matches(expected, actual, 0.25f);

    EXPECT_FALSE(result);
    const std::string msg = result.message();
    EXPECT_NE(msg.find("[2]"), std::string::npos) << msg;
    EXPECT_NE(msg.find("3.5"), std::string::npos) << msg;
    EXPECT_NE(msg.find("0.5"), std::string::npos) << msg;
}

// Size mismatch fails early and includes both buffer lengths in the message.
TEST(GoldenMatches, DifferentSizesIncludeBothSizesInMessage) {
    const std::vector<float> expected = {1.0f, 2.0f, 3.0f};
    const std::vector<float> actual = {1.0f, 2.0f};

    const testing::AssertionResult result = golden_matches(expected, actual, 0.25f);

    EXPECT_FALSE(result);
    const std::string msg = result.message();
    EXPECT_NE(msg.find("3"), std::string::npos) << msg;
    EXPECT_NE(msg.find("2"), std::string::npos) << msg;
}