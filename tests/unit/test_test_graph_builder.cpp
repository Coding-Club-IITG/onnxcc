#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_graph_builder.h"

namespace onnxcc {
namespace {

// Tensor::data is raw bytes, so copy them back into typed values to compare
template <typename T>
std::vector<T> values_of(const Tensor& tensor) {
    std::vector<T> values(tensor.data.size() / sizeof(T));
    std::memcpy(values.data(), tensor.data.data(), values.size() * sizeof(T));
    return values;
}

TEST(TestGraphBuilder, PutsEachPartInItsPlace) {
    const Graph g = TestGraphBuilder()
                        .add_input("x", DataType::FLOAT32, {-1, 4})
                        .add_initializer("w", DataType::FLOAT32, {4, 2})
                        .add_node("MatMul", {"x", "w"}, {"y"}, "mm")
                        .add_output("y", DataType::FLOAT32, {-1, 2})
                        .build();

    ASSERT_EQ(g.inputs.size(), 1u);
    EXPECT_EQ(g.inputs[0].name, "x");
    EXPECT_EQ(g.inputs[0].dtype, DataType::FLOAT32);
    EXPECT_EQ(g.inputs[0].shape.dims, (std::vector<std::int64_t>{-1, 4}));
    EXPECT_FALSE(g.inputs[0].is_initializer);

    ASSERT_EQ(g.outputs.size(), 1u);
    EXPECT_EQ(g.outputs[0].name, "y");
    EXPECT_EQ(g.outputs[0].shape.dims, (std::vector<std::int64_t>{-1, 2}));

    ASSERT_EQ(g.initializers.size(), 1u);
    EXPECT_EQ(g.initializers[0].name, "w");

    ASSERT_EQ(g.nodes.size(), 1u);
    EXPECT_EQ(g.nodes[0].name, "mm");
    EXPECT_EQ(g.nodes[0].op_type, "MatMul");
    EXPECT_EQ(g.nodes[0].inputs, (std::vector<std::string>{"x", "w"}));
    EXPECT_EQ(g.nodes[0].outputs, (std::vector<std::string>{"y"}));
    EXPECT_TRUE(g.nodes[0].attributes.empty());
}

TEST(TestGraphBuilder, ShapeOnlyInitializerIsZeroFilled) {
    const Graph g = TestGraphBuilder().add_initializer("w", DataType::FLOAT32, {4, 2}).build();

    const Tensor* w = g.find_initializer("w");
    ASSERT_NE(w, nullptr);
    EXPECT_TRUE(w->is_initializer);
    EXPECT_EQ(w->data, std::vector<std::uint8_t>(32, 0));
}

TEST(TestGraphBuilder, StoresFloatValues) {
    const std::vector<float> values{1.5f, -2.0f};
    const Graph g = TestGraphBuilder().add_initializer("b", {2}, values).build();

    const Tensor* b = g.find_initializer("b");
    ASSERT_NE(b, nullptr);
    EXPECT_TRUE(b->is_initializer);
    EXPECT_EQ(b->dtype, DataType::FLOAT32);
    EXPECT_EQ(b->shape.dims, (std::vector<std::int64_t>{2}));
    EXPECT_EQ(values_of<float>(*b), values);
}

TEST(TestGraphBuilder, StoresInt64Values) {
    const std::vector<std::int64_t> values{2, -1};
    const Graph g = TestGraphBuilder().add_initializer("target", {2}, values).build();

    const Tensor* target = g.find_initializer("target");
    ASSERT_NE(target, nullptr);
    EXPECT_TRUE(target->is_initializer);
    EXPECT_EQ(target->dtype, DataType::INT64);
    EXPECT_EQ(target->shape.dims, (std::vector<std::int64_t>{2}));
    EXPECT_EQ(values_of<std::int64_t>(*target), values);
}

TEST(TestGraphBuilder, RejectsWrongNumberOfValues) {
    TestGraphBuilder builder;
    EXPECT_THROW(builder.add_initializer("b", {3}, std::vector<float>{1.0f}),
                 std::invalid_argument);
    EXPECT_TRUE(builder.build().initializers.empty());
}

TEST(TestGraphBuilder, UnnamedNodesGetOpTypeAndIndex) {
    const Graph g = TestGraphBuilder()
                        .add_node("MatMul", {"x", "w"}, {"h"})
                        .add_node("Relu", {"h"}, {"y"})
                        .build();

    ASSERT_EQ(g.nodes.size(), 2u);
    EXPECT_EQ(g.nodes[0].name, "MatMul_0");
    EXPECT_EQ(g.nodes[1].name, "Relu_1");
}

TEST(TestGraphBuilder, GeneratedNameSkipsAnEarlierGivenName) {
    const Graph g = TestGraphBuilder()
                        .add_node("Relu", {"x"}, {"h"}, "Relu_1")
                        .add_node("Relu", {"h"}, {"y"})
                        .build();

    ASSERT_EQ(g.nodes.size(), 2u);
    EXPECT_EQ(g.nodes[0].name, "Relu_1");
    EXPECT_EQ(g.nodes[1].name, "Relu_1_1");
}

TEST(TestGraphBuilder, GeneratedNameSkipsALaterGivenName) {
    const Graph g = TestGraphBuilder()
                        .add_node("Relu", {"x"}, {"h"})
                        .add_node("Relu", {"h"}, {"y"}, "Relu_0")
                        .build();

    ASSERT_EQ(g.nodes.size(), 2u);
    EXPECT_EQ(g.nodes[0].name, "Relu_0_1");
    EXPECT_EQ(g.nodes[1].name, "Relu_0");
}

TEST(TestGraphBuilder, KeepsAttributesAndAbsentOptionalInput) {
    const Graph g =
        TestGraphBuilder()
            .add_node("Conv", {"x", "w", ""}, {"y"}, "conv", {{"group", std::int64_t{1}}})
            .build();

    ASSERT_EQ(g.nodes.size(), 1u);
    EXPECT_EQ(g.nodes[0].inputs, (std::vector<std::string>{"x", "w", ""}));
    EXPECT_EQ(get_attr_required<std::int64_t>(g.nodes[0], "group"), 1);
}

// Graph analysis tests need broken graphs, so the builder must not reject or reorder them
TEST(TestGraphBuilder, AllowsCyclicGraph) {
    const Graph g = TestGraphBuilder()
                        .add_node("Relu", {"b"}, {"a"}, "n1")
                        .add_node("Relu", {"a"}, {"b"}, "n2")
                        .build();

    ASSERT_EQ(g.nodes.size(), 2u);
    EXPECT_EQ(g.nodes[0].name, "n1");
    EXPECT_EQ(g.nodes[1].name, "n2");
}

TEST(TestGraphBuilder, BuildLeavesBuilderEmpty) {
    TestGraphBuilder builder;
    builder.add_input("x", DataType::FLOAT32, {1}).add_node("Relu", {"x"}, {"y"});

    EXPECT_EQ(builder.build().nodes.size(), 1u);

    const Graph second = builder.build();
    EXPECT_TRUE(second.inputs.empty());
    EXPECT_TRUE(second.nodes.empty());
}

}  // namespace
}  // namespace onnxcc
