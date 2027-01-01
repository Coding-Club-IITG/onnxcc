#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "onnxcc/operators/maxpool.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

using Ints = std::vector<std::int64_t>;

// a graph with one stride 2 MaxPool node
Graph make_graph(const Ints& kernel, const Ints& pads) {
    Graph graph = TestGraphBuilder().add_node("MaxPool", {"x"}, {"y"}).build();
    graph.nodes[0].attributes["kernel_shape"] = kernel;
    graph.nodes[0].attributes["strides"] = Ints{2, 2};
    graph.nodes[0].attributes["pads"] = pads;
    return graph;
}

// validate, infer the shape and run the kernel
std::vector<float> run(const Graph& graph, const TensorShape& in_shape,
                       std::vector<float> in_values, const Ints& expected_dims) {
    const auto compiler = make_maxpool_compiler();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{{"x", in_shape}};

    EXPECT_TRUE(compiler->validate(node, graph, shapes).ok());
    const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
    EXPECT_EQ(out_shapes.at(0).dims, expected_dims);

    std::vector<float> out_values(out_shapes.at(0).num_elements());
    TensorView in(reinterpret_cast<std::byte*>(in_values.data()), in_values.size() * sizeof(float),
                  in_shape, DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(out_values.data()), out_values.size() * sizeof(float),
                   out_shapes.at(0), DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};
    compiler->compile(node, graph, shapes)->execute({&in}, outputs);
    return out_values;
}

TEST(MaxPool, TakesTheMaxOfEachWindow) {
    const Graph graph = make_graph({2, 2}, {0, 0, 0, 0});
    const std::vector<float> out = run(graph, TensorShape{{1, 1, 4, 4}},
                                       {1, 3, 2, 4,
                                        5, 6, 1, 0,
                                        7, 2, 9, 8,
                                        8, 1, 3, 5},
                                       {1, 1, 2, 2});
    EXPECT_EQ(out, (std::vector<float>{6, 4, 8, 9}));
}

// padding must never win the max, even when every real value is negative
TEST(MaxPool, PaddingNeverWinsWithNegativeInput) {
    const Graph graph = make_graph({2, 2}, {1, 1, 1, 1});
    const std::vector<float> out = run(graph, TensorShape{{1, 1, 2, 2}},
                                       {-5, -2, -8, -3}, {1, 1, 2, 2});
    EXPECT_EQ(out, (std::vector<float>{-5, -2, -8, -3}));
}

TEST(MaxPool, PoolsEachChannelSeparately) {
    const Graph graph = make_graph({2, 2}, {0, 0, 0, 0});
    const std::vector<float> out = run(graph, TensorShape{{1, 2, 2, 2}},
                                       {1, 2, 3, 4,
                                        -4, -3, -2, -1},
                                       {1, 2, 1, 1});
    EXPECT_EQ(out, (std::vector<float>{4, -1}));
}

TEST(MaxPool, RejectsAWindowLargerThanTheInput) {
    const Graph graph = make_graph({3, 3}, {0, 0, 0, 0});
    const TensorShapeMap shapes{{"x", TensorShape{{1, 1, 2, 2}}}};
    EXPECT_FALSE(make_maxpool_compiler()->validate(graph.nodes[0], graph, shapes).ok());
}

}  // namespace
}  // namespace onnxcc