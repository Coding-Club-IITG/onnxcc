#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor_shape.h"
#include "onnxcc/parser/parser.h"

using onnxcc::Graph;
using onnxcc::Status;

namespace {

// ── Helpers ────

// Writes bytes to a temp file and returns its path
std::filesystem::path write_temp_file(const std::string& name,const std::vector<std::uint8_t>& bytes) {
    auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), 
            static_cast<std::streamsize>(bytes.size()));
    return path;
}

// ── parse_file tests ────

// A file that does not exist must return an error that includes the path
TEST(Parser, MissingFileReturnsError) {
    Graph g;
    Status s = onnxcc::parser::parse_file("does_not_exist.onnx", g);
    EXPECT_FALSE(s.ok());
    EXPECT_NE(std::string::npos, s.message().find("does_not_exist.onnx"));
}

// A directory path must return an error that names the problem, not crash
TEST(Parser, DirectoryPathReturnsError) {
    Graph g;
    Status s = onnxcc::parser::parse_file(
        std::filesystem::temp_directory_path().string(), g);
    EXPECT_FALSE(s.ok());
    EXPECT_NE(std::string::npos, s.message().find("not a regular file"));
}

// A valid model must load completely: structure, opset and every weight's bytes
TEST(Parser, ParsesMlpFixture) {
    const auto model = std::filesystem::path(ONNXCC_FIXTURE_DIR) / "mlp.onnx";
    // a missing fixture must fail, not skip: a skip made this test silently never run in CI
    ASSERT_TRUE(std::filesystem::exists(model))
        << "Required ONNX fixture missing: " << model
        << " (run: python scripts/generate_test_models.py)";

    Graph g;
    Status s = onnxcc::parser::parse_file(model.string(), g);
    ASSERT_TRUE(s.ok()) << s.message();

    EXPECT_EQ(6u, g.nodes.size());
    EXPECT_EQ(4u, g.initializers.size());
    EXPECT_EQ(13, g.opset_version);

    // Weights are stored in float_data in this fixture; they must not come out empty
    for (const auto& t : g.initializers) {
        EXPECT_FALSE(t.data.empty()) << t.name;
        EXPECT_EQ(t.shape.num_bytes(t.dtype), t.data.size()) << t.name;
    }
}

// ── parse_bytes tests ────

// Zero bytes is not a valid ONNX model
TEST(Parser, ZeroBytesReturnsError) {
    Graph g;
    Status s = onnxcc::parser::parse_bytes({}, g);
    EXPECT_FALSE(s.ok());
}

// Random non-ONNX bytes must not crash
TEST(Parser, NonOnnxBytesReturnsError) {
    const std::vector<std::byte> junk = {
        std::byte{0xDE}, std::byte{0xAD}, std::byte{0xBE}, std::byte{0xEF},
        std::byte{0x00}, std::byte{0xFF}, std::byte{0x12}, std::byte{0x34}
    };
    Graph g;
    Status s = onnxcc::parser::parse_bytes(junk, g);
    EXPECT_FALSE(s.ok());
}

// Truncated ONNX bytes must not crash
TEST(Parser, TruncatedBytesReturnsError) {
    // Valid protobuf prefix for a ModelProto but cut short
    const std::vector<std::byte> truncated = {
        std::byte{0x08}, std::byte{0x07},  // ir_version: 7
        std::byte{0x12}                     // start of next field, then cut
    };
    Graph g;
    Status s = onnxcc::parser::parse_bytes(truncated, g);
    EXPECT_FALSE(s.ok());
}

// A zero byte file on disk must not crash
TEST(Parser, ZeroByteFileReturnsError) {
    auto path = write_temp_file("onnxcc_zero_byte.bin", {});
    Graph g;
    Status s = onnxcc::parser::parse_file(path.string(), g);
    EXPECT_FALSE(s.ok());
    std::filesystem::remove(path);
}

// A file with random junk bytes must not crash  
TEST(Parser, JunkFileReturnsError) {
    auto path = write_temp_file("onnxcc_junk.bin", {0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF});
    Graph g;
    Status s = onnxcc::parser::parse_file(path.string(), g);
    EXPECT_FALSE(s.ok());
    std::filesystem::remove(path);
}

} 