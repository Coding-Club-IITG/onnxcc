#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "onnxcc/io/bin_io.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor_shape.h"

using onnxcc::read_bin;
using onnxcc::Status;
using onnxcc::TensorShape;
using onnxcc::write_bin;

namespace {

// one file per test, named after the test, so tests running in parallel never share a file

std::filesystem::path temp_bin() {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    return std::filesystem::temp_directory_path() /
           (std::string("onnxcc_bin_io_") + info->name() + ".bin");
}

// the raw bytes of a file, to check the layout without going through read_bin

std::vector<std::uint8_t> file_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>{f}, std::istreambuf_iterator<char>{}};
}

bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

// write -> read gives back the same values

TEST(BinIo, RoundTrip) {
    const auto path = temp_bin();
    const std::vector<float> values = {0.5f, -1.25f, 3.0f, 0.0f, 1e-7f, -100.0f};

    ASSERT_TRUE(write_bin(path.string(), values).ok());

    std::vector<float> got;
    const Status s = read_bin(path.string(), TensorShape{{2, 3}}, got);
    ASSERT_TRUE(s.ok()) << s.message();
    EXPECT_EQ(got, values);

    std::filesystem::remove(path);
}

// 1.0f is 0x3F800000, so little-endian puts 00 00 80 3F in the file

TEST(BinIo, WritesLittleEndianBytes) {
    const auto path = temp_bin();
    const std::vector<float> one = {1.0f};

    ASSERT_TRUE(write_bin(path.string(), one).ok());

    const std::vector<std::uint8_t> expected = {0x00, 0x00, 0x80, 0x3F};
    EXPECT_EQ(file_bytes(path), expected);

    std::filesystem::remove(path);
}

// the "done when" line of T5.1: a wrong size states both sizes

TEST(BinIo, WrongSizeStatesBothSizes) {
    const auto path = temp_bin();
    const std::vector<float> five(5, 1.0f);  // 20 bytes
    ASSERT_TRUE(write_bin(path.string(), five).ok());

    std::vector<float> got;
    const Status s = read_bin(path.string(), TensorShape{{1, 8}}, got);  // needs 32 bytes

    ASSERT_FALSE(s.ok());
    EXPECT_TRUE(contains(s.message(), "20 bytes")) << s.message();
    EXPECT_TRUE(contains(s.message(), "32 bytes")) << s.message();

    std::filesystem::remove(path);
}

// a failed read must not touch out, same rule as parse_file

TEST(BinIo, FailedReadLeavesOutUntouched) {
    const auto path = temp_bin();
    const std::vector<float> two = {1.0f, 2.0f};
    ASSERT_TRUE(write_bin(path.string(), two).ok());

    std::vector<float> out = {42.0f};
    EXPECT_FALSE(read_bin(path.string(), TensorShape{{3}}, out).ok());
    EXPECT_EQ(out, std::vector<float>{42.0f});

    std::filesystem::remove(path);
}

TEST(BinIo, MissingFileNamesThePath) {
    const auto path = temp_bin();
    std::filesystem::remove(path);

    std::vector<float> got;
    const Status s = read_bin(path.string(), TensorShape{{4}}, got);

    ASSERT_FALSE(s.ok());
    EXPECT_TRUE(contains(s.message(), path.string())) << s.message();
}

// a directory opens fine on Linux and only fails on read, so it must be caught before that

TEST(BinIo, DirectoryIsRejected) {
    std::vector<float> got;
    const Status s = read_bin(std::filesystem::temp_directory_path().string(), TensorShape{{4}}, got);

    ASSERT_FALSE(s.ok());
    EXPECT_TRUE(contains(s.message(), "not a regular file")) << s.message();
}

// a dynamic dim has no byte count to check against

TEST(BinIo, DynamicShapeIsRejected) {
    std::vector<float> got;
    const Status s = read_bin("unused.bin", TensorShape{{-1, 4}}, got);

    ASSERT_FALSE(s.ok());
    EXPECT_TRUE(contains(s.message(), "dynamic")) << s.message();
}

// shape [0] has zero elements, so an empty file is the correct size

TEST(BinIo, ZeroElementShapeReadsEmptyFile) {
    const auto path = temp_bin();
    ASSERT_TRUE(write_bin(path.string(), std::vector<float>{}).ok());
    EXPECT_EQ(std::filesystem::file_size(path), 0u);

    std::vector<float> got = {1.0f};
    const Status s = read_bin(path.string(), TensorShape{{0}}, got);
    ASSERT_TRUE(s.ok()) << s.message();
    EXPECT_TRUE(got.empty());

    std::filesystem::remove(path);
}

// trunc: writing fewer values over a longer file leaves no old bytes at the end

TEST(BinIo, WriteOverwritesLongerFile) {
    const auto path = temp_bin();
    const std::vector<float> four = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> one = {9.0f};

    ASSERT_TRUE(write_bin(path.string(), four).ok());
    ASSERT_TRUE(write_bin(path.string(), one).ok());

    EXPECT_EQ(std::filesystem::file_size(path), 4u);

    std::filesystem::remove(path);
}

TEST(BinIo, WriteToMissingFolderFails) {
    const auto path = std::filesystem::temp_directory_path() / "onnxcc_no_such_dir" / "out.bin";
    const std::vector<float> one = {1.0f};

    const Status s = write_bin(path.string(), one);

    ASSERT_FALSE(s.ok());
    EXPECT_TRUE(contains(s.message(), path.string())) << s.message();
}

}  // namespace
