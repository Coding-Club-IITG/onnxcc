#include "golden_loader.h"

#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

// each TEST_F get a new GoldenLoader object
class GoldenLoader : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        temp_dir_ = std::filesystem::temp_directory_path() / ("onnxcc_" + std::string(info->test_suite_name()) + "_" + info->name());

        std::error_code ec;
        std::filesystem::remove_all(temp_dir_, ec);
        std::filesystem::create_directories(temp_dir_);
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(temp_dir_, ec);
    }

    void write_text(std::string_view filename, std::string_view content) const {
        std::ofstream out(temp_dir_ / filename);
        ASSERT_TRUE(out.is_open()) << "failed to create " << filename;
        out << content;
    }

    void write_floats(std::string_view filename, std::span<const float> data) const {
        std::ofstream out(temp_dir_ / filename, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << "failed to create " << filename;
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size_bytes()));
    }

    std::filesystem::path temp_dir_;
};

// Valid JSON sidecar + matching raw float32 .bin loads both values and shape.
TEST_F(GoldenLoader, GoodJsonAndBinLoadsValuesAndShape) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "ort_version": "1.30.0",
        "outputs": [
            { "dtype": "float32", "file": "expected_mlp.bin", "name": "output", "shape": [1, 2] }
        ]
    })");
    const std::vector<float> raw = {1.5f, -2.25f};
    write_floats("expected_mlp.bin", raw);

    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(out.shape, onnxcc::TensorShape({1, 2}));
    ASSERT_EQ(out.values.size(), 2u);
    EXPECT_FLOAT_EQ(out.values[0], 1.5f);
    EXPECT_FLOAT_EQ(out.values[1], -2.25f);
}

// Missing JSON sidecar must fail and name the missing file in the error.
TEST_F(GoldenLoader, MissingJsonReturnsErrorWithFilename) {
    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("expected_mlp.json"), std::string::npos) << msg;
}

// Malformed JSON syntax must fail cleanly and name the JSON file.
TEST_F(GoldenLoader, BrokenJsonReturnsError) {
    write_text("expected_mlp.json", "{ not valid json");

    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("expected_mlp.json"), std::string::npos) << msg;
}

// Missing "outputs" key must return an error mentioning "outputs" without crashing.
TEST_F(GoldenLoader, MissingOutputsKeyReturnsError) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "ort_version": "1.30.0"
    })");

    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("outputs"), std::string::npos) << msg;
}

// Unsupported dtype (float64) must fail and mention "float64" in the message.
TEST_F(GoldenLoader, UnsupportedDtypeFloat64ReturnsError) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "outputs": [
            { "dtype": "float64", "file": "expected_mlp.bin", "name": "output", "shape": [1, 2] }
        ]
    })");

    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("float64"), std::string::npos) << msg;
}

// Valid JSON pointing to a non-existent .bin file must fail and name the .bin file.
TEST_F(GoldenLoader, MissingBinReturnsError) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "outputs": [
            { "dtype": "float32", "file": "expected_mlp.bin", "name": "output", "shape": [1, 2] }
        ]
    })");

    GoldenData out;
    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("expected_mlp.bin"), std::string::npos) << msg;
}

// A truncated .bin file (4 bytes instead of 8) must fail with both byte counts
// in the error message and leave the caller's output parameter untouched.
TEST_F(GoldenLoader, BinTooShortReturnsErrorWithBothSizesAndLeavesOutUnchanged) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "outputs": [
            { "dtype": "float32", "file": "expected_mlp.bin", "name": "output", "shape": [1, 2] }
        ]
    })");
    // Shape [1, 2] float32 requires 8 bytes, but only 4 bytes (1 float) are written.
    const std::vector<float> truncated = {1.0f};
    write_floats("expected_mlp.bin", truncated);

    GoldenData out;
    out.values = {99.0f};
    out.shape = onnxcc::TensorShape({1});

    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("8 bytes"), std::string::npos) << msg;
    EXPECT_NE(msg.find("4 bytes"), std::string::npos) << msg;

    // Verify all-or-nothing guarantee: out must remain completely unchanged.
    EXPECT_EQ(out.shape, onnxcc::TensorShape({1}));
    ASSERT_EQ(out.values.size(), 1u);
    EXPECT_FLOAT_EQ(out.values[0], 99.0f);
}

// Each dimension is valid alone, but the product is 2^64, which does not fit in size_t.
TEST_F(GoldenLoader, ShapeTooLargeReturnsErrorAndLeavesOutUnchanged) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "outputs": [
            { "dtype": "float32", "file": "expected_mlp.bin", "name": "output", "shape": [4294967296, 4294967296] }
        ]
    })");
    // The .bin must exist, otherwise the loader stops at the missing file.
    const std::vector<float> raw = {1.0f};
    write_floats("expected_mlp.bin", raw);

    GoldenData out;
    out.values = {99.0f};
    out.shape = onnxcc::TensorShape({1});

    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("expected_mlp.json"), std::string::npos) << msg;
    EXPECT_NE(msg.find("too large"), std::string::npos) << msg;

    EXPECT_EQ(out.shape, onnxcc::TensorShape({1}));
    ASSERT_EQ(out.values.size(), 1u);
    EXPECT_FLOAT_EQ(out.values[0], 99.0f);
}

// 1e300 is a finite whole number but does not fit in int64_t, so it must be rejected before the cast.
TEST_F(GoldenLoader, DimensionBeyondInt64ReturnsErrorAndLeavesOutUnchanged) {
    write_text("expected_mlp.json", R"({
        "model": "mlp",
        "outputs": [
            { "dtype": "float32", "file": "expected_mlp.bin", "name": "output", "shape": [1e300] }
        ]
    })");

    GoldenData out;
    out.values = {99.0f};
    out.shape = onnxcc::TensorShape({1});

    const onnxcc::Status status = load_golden(temp_dir_, "mlp", out);

    EXPECT_FALSE(status.ok());
    const std::string msg(status.message());
    EXPECT_NE(msg.find("expected_mlp.json"), std::string::npos) << msg;
    EXPECT_NE(msg.find("invalid dimension"), std::string::npos) << msg;

    EXPECT_EQ(out.shape, onnxcc::TensorShape({1}));
    ASSERT_EQ(out.values.size(), 1u);
    EXPECT_FLOAT_EQ(out.values[0], 99.0f);
}
