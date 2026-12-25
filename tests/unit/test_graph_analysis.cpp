#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "onnxcc/ir/graph_analysis.h"
#include "onnxcc/parser/parser.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

using Indices = std::vector<std::size_t>;

// Expects build_maps to fail with a message containing every part
void expect_error(const Graph& graph, const std::vector<std::string>& parts) {
    ProducerConsumerMaps maps;
    const Status status = build_maps(graph, maps);
    ASSERT_FALSE(status.ok());
    for (const std::string& part : parts) {
        EXPECT_NE(status.message().find(part), std::string_view::npos)
            << "'" << part << "' not in: " << status.message();
    }
}

TEST(BuildMaps, Diamond) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {2})
                            .add_node("Relu", {"x"}, {"a"}, "A")
                            .add_node("Relu", {"a"}, {"b"}, "B")
                            .add_node("Relu", {"a"}, {"c"}, "C")
                            .add_node("Add", {"b", "c"}, {"d"}, "D")
                            .add_output("d", DataType::FLOAT32, {2})
                            .build();
    ProducerConsumerMaps maps;
    const Status status = build_maps(graph, maps);
    ASSERT_TRUE(status.ok()) << status.message();

    EXPECT_EQ(maps.producer.size(), 4u);
    EXPECT_EQ(maps.producer.at("a"), 0u);
    EXPECT_EQ(maps.producer.at("d"), 3u);
    EXPECT_FALSE(maps.producer.contains("x"));

    EXPECT_EQ(maps.consumer.at("x"), (Indices{0}));
    EXPECT_EQ(maps.consumer.at("a"), (Indices{1, 2}));
    EXPECT_EQ(maps.consumer.at("c"), (Indices{3}));
    EXPECT_FALSE(maps.consumer.contains("d"));
}

TEST(BuildMaps, NodeOrderDoesNotMatter) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {2})
                            .add_node("Relu", {"a"}, {"b"})
                            .add_node("Relu", {"x"}, {"a"})
                            .build();
    ProducerConsumerMaps maps;
    ASSERT_TRUE(build_maps(graph, maps).ok());
    EXPECT_EQ(maps.producer.at("a"), 1u);
    EXPECT_EQ(maps.consumer.at("a"), (Indices{0}));
}

TEST(BuildMaps, SkipsEmptyNames) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {1, 1, 4, 4})
                            .add_initializer("w", DataType::FLOAT32, {1, 1, 3, 3})
                            .add_node("Conv", {"x", "w", ""}, {"y", ""})
                            .build();
    ProducerConsumerMaps maps;
    ASSERT_TRUE(build_maps(graph, maps).ok());
    EXPECT_FALSE(maps.producer.contains(""));
    EXPECT_FALSE(maps.consumer.contains(""));
    EXPECT_FALSE(maps.producer.contains("w"));
    EXPECT_EQ(maps.consumer.at("w"), (Indices{0}));
}

TEST(BuildMaps, SameInputTwiceIsListedOnce) {
    const Graph graph = TestGraphBuilder()
                            .add_input("x", DataType::FLOAT32, {2})
                            .add_node("Add", {"x", "x"}, {"y"})
                            .build();
    ProducerConsumerMaps maps;
    ASSERT_TRUE(build_maps(graph, maps).ok());
    EXPECT_EQ(maps.consumer.at("x"), (Indices{0}));
}

TEST(BuildMaps, RejectsTwoProducers) {
    expect_error(TestGraphBuilder()
                     .add_input("x", DataType::FLOAT32, {2})
                     .add_node("Relu", {"x"}, {"y"}, "n1")
                     .add_node("Relu", {"x"}, {"y"}, "n2")
                     .build(),
                 {"'y'", "'n1'", "'n2'"});
}

TEST(BuildMaps, RejectsNodeProducingInputOrInitializer) {
    expect_error(TestGraphBuilder()
                     .add_input("x", DataType::FLOAT32, {2})
                     .add_node("Relu", {"x"}, {"x"}, "n1")
                     .build(),
                 {"'x'", "'n1'"});
    expect_error(TestGraphBuilder()
                     .add_input("x", DataType::FLOAT32, {2})
                     .add_initializer("w", DataType::FLOAT32, {2})
                     .add_node("Relu", {"x"}, {"w"}, "n1")
                     .build(),
                 {"'w'", "'n1'"});
}

TEST(BuildMaps, RejectsInputNobodyProduces) {
    expect_error(TestGraphBuilder().add_node("Relu", {"ghost"}, {"y"}, "n1").build(),
                 {"'ghost'", "'n1'"});
}

TEST(BuildMaps, RejectsGraphOutputNobodyProduces) {
    expect_error(TestGraphBuilder()
                     .add_input("x", DataType::FLOAT32, {2})
                     .add_node("Relu", {"x"}, {"y"})
                     .add_output("missing", DataType::FLOAT32, {2})
                     .build(),
                 {"'missing'"});
}

TEST(BuildMaps, FailureLeavesOutUntouched) {
    ProducerConsumerMaps maps;
    maps.producer["old"] = 7;
    const Graph graph = TestGraphBuilder().add_node("Relu", {"ghost"}, {"y"}).build();
    ASSERT_FALSE(build_maps(graph, maps).ok());
    EXPECT_EQ(maps.producer.size(), 1u);
    EXPECT_EQ(maps.producer.at("old"), 7u);
    EXPECT_TRUE(maps.consumer.empty());
}

// mlp.onnx is a chain: every node feeds only the next one
TEST(BuildMaps, MlpModel) {
    const std::filesystem::path path = std::filesystem::path(ONNXCC_FIXTURE_DIR) / "mlp.onnx";
    ASSERT_TRUE(std::filesystem::exists(path)) << "Run scripts/generate_test_models.py";
    Graph graph;
    const Status parsed = parser::parse_file(path.string(), graph);
    ASSERT_TRUE(parsed.ok()) << parsed.message();

    ProducerConsumerMaps maps;
    const Status status = build_maps(graph, maps);
    ASSERT_TRUE(status.ok()) << status.message();

    ASSERT_EQ(graph.nodes.size(), 6u);
    EXPECT_EQ(maps.producer.size(), 6u);
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const std::string& output = graph.nodes[i].outputs.at(0);
        EXPECT_EQ(maps.producer.at(output), i);
        if (i + 1 < graph.nodes.size()) {
            EXPECT_EQ(maps.consumer.at(output), (Indices{i + 1}));
        } else {
            EXPECT_FALSE(maps.consumer.contains(output));
        }
    }
    for (const Tensor& init : graph.initializers) {
        EXPECT_FALSE(maps.producer.contains(init.name));
        EXPECT_EQ(maps.consumer.at(init.name).size(), 1u);
    }
}

}  // namespace
}  // namespace onnxcc
