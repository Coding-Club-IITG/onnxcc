#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "onnxcc/ir/shape_propagation.h"
#include "onnxcc/operators/builtin_ops.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

// Every test needs a registry with Dummy in it
class ShapePropagation : public ::testing::Test {
protected:
    ShapePropagation() { register_builtin_ops(registry); }

    OpRegistry registry;
    TensorShapeMap shapes;
};

TEST_F(ShapePropagation, CarriesTheShapeThroughAChain) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1, 4})
                            .add_node("Dummy", {"x"}, {"h"})
                            .add_node("Dummy", {"h"}, {"y"})
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(shapes.size(), 3u);
    EXPECT_EQ(shapes.at("h").dims, (TensorShape{{1, 4}}.dims));
    EXPECT_EQ(shapes.at("y").dims, (TensorShape{{1, 4}}.dims));
}

// The second node is listed first, so this only passes if the nodes are sorted
TEST_F(ShapePropagation, VisitsNodesInDependencyOrder) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {2, 3})
                            .add_node("Dummy", {"h"}, {"y"})
                            .add_node("Dummy", {"x"}, {"h"})
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(shapes.at("y").dims, (TensorShape{{2, 3}}.dims));
}

TEST_F(ShapePropagation, RecordsInitializerShapes) {
    const Graph graph = TestGraphBuilder()
                            .add_initializer("w", DataType::FLOAT32, {4, 2})
                            .add_node("Dummy", {"w"}, {"y"})
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(shapes.at("w").dims, (TensorShape{{4, 2}}.dims));
    EXPECT_EQ(shapes.at("y").dims, (TensorShape{{4, 2}}.dims));
}

TEST_F(ShapePropagation, RejectsADynamicInput) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {-1, 4})
                            .add_node("Dummy", {"x"}, {"y"})
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'x'")) << status.message();
    EXPECT_TRUE(contains(status.message(), "dynamic")) << status.message();
}

TEST_F(ShapePropagation, NamesAnUnsupportedOperator) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1})
                            .add_node("Softmax", {"x"}, {"y"}, "last")
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'last'")) << status.message();
    EXPECT_TRUE(contains(status.message(), "'Softmax'")) << status.message();
}

// Dummy takes one input, so validate fails on the second node
TEST_F(ShapePropagation, FailureLeavesOutUntouched) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1})
                            .add_node("Dummy", {"x"}, {"h"})
                            .add_node("Dummy", {"x", "h"}, {"y"}, "bad")
                            .build();
    shapes = {{"old", TensorShape{{7}}}};

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'bad'")) << status.message();
    ASSERT_EQ(shapes.size(), 1u);
    EXPECT_TRUE(shapes.contains("old"));
}

TEST_F(ShapePropagation, ReturnsTheErrorForACycle) {
    const Graph graph = TestGraphBuilder()
                            .add_node("Dummy", {"b"}, {"a"}, "A")
                            .add_node("Dummy", {"a"}, {"b"}, "B")
                            .build();

    const Status status = propagate_shapes(graph, registry, shapes);

    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "cycle")) << status.message();
}

}  // namespace
}  // namespace onnxcc
