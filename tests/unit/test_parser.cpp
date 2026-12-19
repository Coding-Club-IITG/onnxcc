#include <gtest/gtest.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

// ── models built in memory ────
// onnx::ModelProto lets a test craft models that onnx.helper would not produce (unnamed
// nodes, odd versions, broken tensors) without needing the Python fixtures.

std::vector<std::byte> to_bytes(const onnx::ModelProto& model) {
    const std::string text = model.SerializeAsString();
    const auto* begin = reinterpret_cast<const std::byte*>(text.data());
    return std::vector<std::byte>(begin, begin + text.size());
}

// A model with a graph, the given versions and no nodes yet
onnx::ModelProto empty_model(std::int64_t ir_version = 8, std::int64_t opset = 13) {
    onnx::ModelProto model;
    if (ir_version != 0) model.set_ir_version(ir_version);
    model.add_opset_import()->set_version(opset);
    model.mutable_graph()->set_name("test_graph");
    return model;
}

onnx::NodeProto* add_node(onnx::ModelProto& model, const std::string& op_type, const std::string& name,
                          std::initializer_list<const char*> inputs, std::initializer_list<const char*> outputs) {
    onnx::NodeProto* node = model.mutable_graph()->add_node();
    node->set_op_type(op_type);
    if (!name.empty()) node->set_name(name);
    for (const char* in : inputs) node->add_input(in);
    for (const char* out : outputs) node->add_output(out);
    return node;
}

// y = Relu(MatMul(x, w)) with w = [[1, 2], [3, 4]], the weights stored as float_data
onnx::ModelProto matmul_relu_model() {
    onnx::ModelProto model = empty_model();
    onnx::GraphProto* graph = model.mutable_graph();

    onnx::ValueInfoProto* x = graph->add_input();
    x->set_name("x");
    onnx::TypeProto_Tensor* tt = x->mutable_type()->mutable_tensor_type();
    tt->set_elem_type(onnx::TensorProto::FLOAT);
    tt->mutable_shape()->add_dim()->set_dim_value(1);
    tt->mutable_shape()->add_dim()->set_dim_value(2);

    onnx::TensorProto* w = graph->add_initializer();
    w->set_name("w");
    w->set_data_type(onnx::TensorProto::FLOAT);
    w->add_dims(2);
    w->add_dims(2);
    for (float v : {1.0f, 2.0f, 3.0f, 4.0f}) w->add_float_data(v);

    add_node(model, "MatMul", "matmul_1", {"x", "w"}, {"h"});
    add_node(model, "Relu", "relu_1", {"h"}, {"y"});
    graph->add_output()->set_name("y");
    return model;
}

// ── the structure of a parsed model ────

// Op types, input and output names and an initializer's values must all arrive intact
TEST(Parser, ExtractsNodeStructure) {
    Graph g;
    Status s = onnxcc::parser::parse_bytes(to_bytes(matmul_relu_model()), g);
    ASSERT_TRUE(s.ok()) << s.message();

    ASSERT_EQ(2u, g.nodes.size());
    EXPECT_EQ("MatMul", g.nodes[0].op_type);
    EXPECT_EQ("matmul_1", g.nodes[0].name);
    EXPECT_EQ((std::vector<std::string>{"x", "w"}), g.nodes[0].inputs);
    EXPECT_EQ((std::vector<std::string>{"h"}), g.nodes[0].outputs);
    EXPECT_EQ("Relu", g.nodes[1].op_type);
    EXPECT_EQ((std::vector<std::string>{"h"}), g.nodes[1].inputs);
    EXPECT_EQ((std::vector<std::string>{"y"}), g.nodes[1].outputs);

    ASSERT_EQ(1u, g.inputs.size());
    EXPECT_EQ("x", g.inputs[0].name);
    ASSERT_EQ(1u, g.outputs.size());
    EXPECT_EQ("y", g.outputs[0].name);

    // the weight's values, not just its size
    ASSERT_EQ(1u, g.initializers.size());
    const auto& w = g.initializers[0];
    EXPECT_EQ("w", w.name);
    EXPECT_EQ((std::vector<std::int64_t>{2, 2}), w.shape.dims);
    ASSERT_EQ(4 * sizeof(float), w.data.size());
    float values[4];
    std::memcpy(values, w.data.data(), sizeof(values));
    EXPECT_EQ(1.0f, values[0]);
    EXPECT_EQ(2.0f, values[1]);
    EXPECT_EQ(3.0f, values[2]);
    EXPECT_EQ(4.0f, values[3]);
}

// An empty input name is an absent optional input and must stay in place (node.h)
TEST(Parser, KeepsEmptyOptionalInputNames) {
    onnx::ModelProto model = empty_model();
    add_node(model, "Conv", "conv_1", {"x", "w", ""}, {"y"});
    Graph g;
    ASSERT_TRUE(onnxcc::parser::parse_bytes(to_bytes(model), g).ok());
    ASSERT_EQ(1u, g.nodes.size());
    EXPECT_EQ((std::vector<std::string>{"x", "w", ""}), g.nodes[0].inputs);
}

// ── names for unnamed nodes ────

TEST(Parser, UnnamedNodesAreNamedAfterOpTypeAndIndex) {
    onnx::ModelProto model = empty_model();
    add_node(model, "Relu", "", {"a"}, {"b"});
    add_node(model, "Add", "", {"b", "c"}, {"d"});
    Graph g;
    ASSERT_TRUE(onnxcc::parser::parse_bytes(to_bytes(model), g).ok());
    ASSERT_EQ(2u, g.nodes.size());
    EXPECT_EQ("Relu_0", g.nodes[0].name);
    EXPECT_EQ("Add_1", g.nodes[1].name);
}

// A generated name must not take one a real node already has, even a node that comes later
TEST(Parser, GeneratedNodeNameAvoidsRealNames) {
    onnx::ModelProto model = empty_model();
    add_node(model, "Relu", "", {"a"}, {"b"});          // would be "Relu_0"
    add_node(model, "Relu", "Relu_0", {"b"}, {"c"});    // a real node with that name
    add_node(model, "Relu", "Relu_0_1", {"c"}, {"d"});  // and the first fallback name is taken too
    Graph g;
    ASSERT_TRUE(onnxcc::parser::parse_bytes(to_bytes(model), g).ok());
    ASSERT_EQ(3u, g.nodes.size());
    EXPECT_EQ("Relu_0_2", g.nodes[0].name);
    EXPECT_EQ("Relu_0", g.nodes[1].name);
    EXPECT_EQ("Relu_0_1", g.nodes[2].name);
}

// ── out is untouched when parsing fails ────

TEST(Parser, FailedParseLeavesOutUntouched) {
    // valid header and inputs, then an initializer whose data does not match its shape
    onnx::ModelProto model = matmul_relu_model();
    onnx::TensorProto* bad = model.mutable_graph()->add_initializer();
    bad->set_name("bad");
    bad->set_data_type(onnx::TensorProto::FLOAT);
    bad->add_dims(2);
    bad->add_dims(2);
    bad->add_float_data(1.0f);  // 4 bytes, the shape needs 16

    Graph g;
    g.name = "keep";
    g.ir_version = 99;
    g.opset_version = 98;
    g.nodes.emplace_back();
    g.nodes[0].name = "existing";

    Status s = onnxcc::parser::parse_bytes(to_bytes(model), g);
    ASSERT_FALSE(s.ok());

    EXPECT_EQ("keep", g.name);
    EXPECT_EQ(99, g.ir_version);
    EXPECT_EQ(98, g.opset_version);
    EXPECT_TRUE(g.inputs.empty());
    EXPECT_TRUE(g.outputs.empty());
    EXPECT_TRUE(g.initializers.empty());
    ASSERT_EQ(1u, g.nodes.size());
    EXPECT_EQ("existing", g.nodes[0].name);
}

// ── size limit ────

// ParseFromArray takes an int, so a span over INT_MAX bytes has to be refused before it is read
TEST(Parser, InputLargerThanIntMaxIsRejected) {
    if constexpr (sizeof(std::size_t) < 8) {
        GTEST_SKIP() << "size_t cannot hold more than INT_MAX + 1 here";
    }
    // the span only claims the size, the check fails before any byte is read
    static const std::byte dummy{0};
    const std::span<const std::byte> huge(&dummy, static_cast<std::size_t>(INT_MAX) + 1);

    Graph g;
    Status s = onnxcc::parser::parse_bytes(huge, g);
    EXPECT_FALSE(s.ok());
    EXPECT_NE(std::string::npos, s.message().find("too large"));
}

// ── version checks and warnings ────

TEST(Parser, MissingIrVersionIsRejected) {
    Graph g;
    Status s = onnxcc::parser::parse_bytes(to_bytes(empty_model(/*ir_version=*/0)), g);
    EXPECT_FALSE(s.ok());
    EXPECT_NE(std::string::npos, s.message().find("ir_version"));
}

TEST(Parser, SupportedVersionsGiveNoWarnings) {
    std::vector<std::string> warnings;
    Graph g;
    ASSERT_TRUE(onnxcc::parser::parse_bytes(to_bytes(empty_model(8, 13)), g, &warnings).ok());
    EXPECT_TRUE(warnings.empty());

    // both ends of the tested opset range
    ASSERT_TRUE(onnxcc::parser::parse_bytes(to_bytes(empty_model(8, 21)), g, &warnings).ok());
    EXPECT_TRUE(warnings.empty());
}

TEST(Parser, OldOpsetWarnsButParses) {
    std::vector<std::string> warnings;
    Graph g;
    Status s = onnxcc::parser::parse_bytes(to_bytes(empty_model(8, 11)), g, &warnings);
    ASSERT_TRUE(s.ok()) << s.message();
    EXPECT_EQ(11, g.opset_version);
    ASSERT_EQ(1u, warnings.size());
    EXPECT_NE(std::string::npos, warnings[0].find("opset 11"));
}

TEST(Parser, NewerOpsetWarnsButParses) {
    std::vector<std::string> warnings;
    Graph g;
    Status s = onnxcc::parser::parse_bytes(to_bytes(empty_model(8, 22)), g, &warnings);
    ASSERT_TRUE(s.ok()) << s.message();
    ASSERT_EQ(1u, warnings.size());
    EXPECT_NE(std::string::npos, warnings[0].find("opset 22"));
}

TEST(Parser, NewerIrVersionWarnsButParses) {
    std::vector<std::string> warnings;
    Graph g;
    const std::int64_t newer = static_cast<std::int64_t>(onnx::IR_VERSION) + 1;
    Status s = onnxcc::parser::parse_bytes(to_bytes(empty_model(newer, 13)), g, &warnings);
    ASSERT_TRUE(s.ok()) << s.message();
    EXPECT_EQ(newer, g.ir_version);
    ASSERT_EQ(1u, warnings.size());
    EXPECT_NE(std::string::npos, warnings[0].find("ir_version"));
}

// warnings is optional, a caller that does not want them passes nothing
TEST(Parser, WarningsAreOptional) {
    Graph g;
    EXPECT_TRUE(onnxcc::parser::parse_bytes(to_bytes(empty_model(8, 11)), g).ok());
}

// ── the shared path check ────

TEST(Parser, CheckModelFileReportsMissingFileAndDirectory) {
    const Status missing = onnxcc::parser::check_model_file("no_such_model_xyz.onnx");
    EXPECT_FALSE(missing.ok());
    EXPECT_NE(std::string::npos, std::string(missing.message()).find("no_such_model_xyz.onnx"));
    EXPECT_NE(std::string::npos, std::string(missing.message()).find("does not exist"));

    const Status dir = onnxcc::parser::check_model_file(std::filesystem::temp_directory_path().string());
    EXPECT_FALSE(dir.ok());
    EXPECT_NE(std::string::npos, std::string(dir.message()).find("not a regular file"));

    auto path = write_temp_file("onnxcc_check_model_file.bin", {0x01});
    EXPECT_TRUE(onnxcc::parser::check_model_file(path.string()).ok());
    std::filesystem::remove(path);
}

}
