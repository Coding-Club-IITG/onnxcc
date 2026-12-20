#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <onnx/onnx_pb.h>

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

// ── initializers that are also listed as graph inputs (ir_version < 4) ────

// Builds a tiny model Y = MatMul(x, w) the way an old exporter did: the weight "w" is
// listed in graph.input AND graph.initializer. Built in memory because onnx.helper
// (and so our mlp.onnx fixture) does not list weights as inputs.
std::vector<std::byte> old_style_model_bytes(bool weight_also_in_inputs) {
    onnx::ModelProto model;
    model.set_ir_version(3);
    model.add_opset_import()->set_version(13);

    onnx::GraphProto* graph = model.mutable_graph();
    graph->set_name("old_style");

    auto add_float_input = [&](const char* name, std::int64_t d0, std::int64_t d1) {
        onnx::ValueInfoProto* vi = graph->add_input();
        vi->set_name(name);
        onnx::TypeProto_Tensor* tt = vi->mutable_type()->mutable_tensor_type();
        tt->set_elem_type(onnx::TensorProto::FLOAT);
        tt->mutable_shape()->add_dim()->set_dim_value(d0);
        tt->mutable_shape()->add_dim()->set_dim_value(d1);
    };
    add_float_input("x", 1, 2);
    if (weight_also_in_inputs) add_float_input("w", 2, 2);

    onnx::TensorProto* w = graph->add_initializer();
    w->set_name("w");
    w->set_data_type(onnx::TensorProto::FLOAT);
    w->add_dims(2);
    w->add_dims(2);
    for (float v : {1.0f, 2.0f, 3.0f, 4.0f}) w->add_float_data(v);

    onnx::NodeProto* node = graph->add_node();
    node->set_op_type("MatMul");
    node->add_input("x");
    node->add_input("w");
    node->add_output("y");

    graph->add_output()->set_name("y");

    const std::string text = model.SerializeAsString();
    const auto* begin = reinterpret_cast<const std::byte*>(text.data());
    return std::vector<std::byte>(begin, begin + text.size());
}

// A weight listed in both graph.input and graph.initializer is a constant, so only the
// real runtime input "x" may remain in Graph::inputs
TEST(Parser, InitializerListedAsInputIsNotARuntimeInput) {
    Graph g;
    Status s = onnxcc::parser::parse_bytes(old_style_model_bytes(true), g);
    ASSERT_TRUE(s.ok()) << s.message();

    ASSERT_EQ(1u, g.inputs.size());
    EXPECT_EQ("x", g.inputs[0].name);

    // the weight is still there, with its data, as an initializer
    ASSERT_EQ(1u, g.initializers.size());
    EXPECT_EQ("w", g.initializers[0].name);
    EXPECT_EQ(16u, g.initializers[0].data.size());
}

// Newer models that list only the real input must behave the same way
TEST(Parser, ModelWithoutWeightsInInputsKeepsItsInputs) {
    Graph g;
    Status s = onnxcc::parser::parse_bytes(old_style_model_bytes(false), g);
    ASSERT_TRUE(s.ok()) << s.message();

    ASSERT_EQ(1u, g.inputs.size());
    EXPECT_EQ("x", g.inputs[0].name);
    EXPECT_EQ(1u, g.initializers.size());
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