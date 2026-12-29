#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "onnxcc/ir/graph_analysis.h"
#include "onnxcc/ir/graph_sort.h"
#include "onnxcc/parser/parser.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

using Indices = std::vector<std::size_t>;

bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

// Every node appears once and after the producers of its inputs
void expect_valid_order(const Graph& graph, const Indices& order) {
    ASSERT_EQ(order.size(), graph.nodes.size());
    std::vector<bool> done(graph.nodes.size(), false);
    ProducerConsumerMaps maps;
    ASSERT_TRUE(build_maps(graph, maps).ok());
    for (std::size_t node : order) {
        ASSERT_LT(node, graph.nodes.size());
        EXPECT_FALSE(done[node]) << "node " << node << " appears twice";
        for (const std::string& input : graph.nodes[node].inputs) {
            const auto it = maps.producer.find(input);
            if (it != maps.producer.end()) {
                EXPECT_TRUE(done[it->second]) << "node " << node << " runs before " << it->second;
            }
        }
        done[node] = true;
    }
}

// Model files are already sorted, so the order must not change.
// With the nodes reversed the sort has to find a valid order itself
void check_model(const std::string& file) {
    const std::filesystem::path path = std::filesystem::path(ONNXCC_FIXTURE_DIR) / file;
    ASSERT_TRUE(std::filesystem::exists(path)) << "Run scripts/generate_test_models.py";
    Graph graph;
    const Status parsed = parser::parse_file(path.string(), graph);
    ASSERT_TRUE(parsed.ok()) << parsed.message();
    ASSERT_FALSE(graph.nodes.empty());

    Indices order;
    Status status = topological_sort(graph, order);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(order.size(), graph.nodes.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(order[i], i);
    }

    std::reverse(graph.nodes.begin(), graph.nodes.end());
    status = topological_sort(graph, order);
    ASSERT_TRUE(status.ok()) << status.message();
    expect_valid_order(graph, order);
}

TEST(TopologicalSort, DiamondAlwaysSameOrder) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1})
                            .add_node("Relu", {"x"}, {"a"}, "A")
                            .add_node("Relu", {"a"}, {"b"}, "B")
                            .add_node("Relu", {"a"}, {"c"}, "C")
                            .add_node("Add", {"b", "c"}, {"d"}, "D")
                            .build();
    for (int run = 0; run < 5; ++run) {
        Indices order;
        const Status status = topological_sort(graph, order);
        ASSERT_TRUE(status.ok()) << status.message();
        EXPECT_EQ(order, (Indices{0, 1, 2, 3}));
    }
}

// B and C are both ready after A, C has the lower index here so it goes first
TEST(TopologicalSort, TiesGoToLowestIndex) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1})
                            .add_node("Add", {"b", "c"}, {"d"}, "D")
                            .add_node("Relu", {"a"}, {"c"}, "C")
                            .add_node("Relu", {"a"}, {"b"}, "B")
                            .add_node("Relu", {"x"}, {"a"}, "A")
                            .build();
    Indices order;
    const Status status = topological_sort(graph, order);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(order, (Indices{3, 1, 2, 0}));
}

TEST(TopologicalSort, SameInputTwice) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1})
                            .add_node("Add", {"a", "a"}, {"b"}, "B")
                            .add_node("Relu", {"x"}, {"a"}, "A")
                            .build();
    Indices order;
    const Status status = topological_sort(graph, order);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(order, (Indices{1, 0}));
}

TEST(TopologicalSort, EmptyGraph) {
    Indices order;
    const Status status = topological_sort(Graph{}, order);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_TRUE(order.empty());
}

// C only reads from the cycle, so it is stuck but must not be named
TEST(TopologicalSort, CycleNamesOnlyItsNodes) {
    const Graph graph = TestGraphBuilder()
                            .add_node("Relu", {"b"}, {"c"}, "C")
                            .add_node("Relu", {"b"}, {"a"}, "A")
                            .add_node("Relu", {"a"}, {"b"}, "B")
                            .build();
    Indices order{99};
    const Status status = topological_sort(graph, order);
    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'A'")) << status.message();
    EXPECT_TRUE(contains(status.message(), "'B'")) << status.message();
    EXPECT_FALSE(contains(status.message(), "'C'")) << status.message();
    EXPECT_EQ(order, (Indices{99}));  // unchanged on failure
}

TEST(TopologicalSort, NodeReadingItsOwnOutputIsACycle) {
    const Graph graph = TestGraphBuilder().add_node("Relu", {"a"}, {"a"}, "A").build();
    Indices order;
    const Status status = topological_sort(graph, order);
    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'A'")) << status.message();
}

TEST(TopologicalSort, RejectsInputNobodyProduces) {
    const Graph graph = TestGraphBuilder().add_node("Relu", {"missing"}, {"a"}, "A").build();
    Indices order{99};
    const Status status = topological_sort(graph, order);
    ASSERT_FALSE(status.ok());
    EXPECT_TRUE(contains(status.message(), "'A'")) << status.message();
    EXPECT_TRUE(contains(status.message(), "'missing'")) << status.message();
    EXPECT_EQ(order, (Indices{99}));
}

TEST(TopologicalSort, MlpModel) { check_model("mlp.onnx"); }

TEST(TopologicalSort, LenetModel) { check_model("lenet.onnx"); }

}  // namespace
}  // namespace onnxcc
