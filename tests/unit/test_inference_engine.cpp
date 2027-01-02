
#include <gtest/gtest.h>

#include <memory>
#include <vector>
#include <utility>
#include <string_view>

#include "onnxcc/engine/inference_engine.h"
#include "onnxcc/operators/builtin_ops.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

class InferenceEngineTest : public ::testing::Test {
protected:
    InferenceEngineTest() { register_builtin_ops(registry); }

    OpRegistry registry;
    std::unique_ptr<InferenceEngine> engine;
    std::vector<float> output;
};

TEST_F(InferenceEngineTest, RunsASingleRelu) {

    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_node("Relu", {"x"}, {"y"})
                    .add_output("y", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> input = {-1.0f, 0.0f, 1.0f};
    ASSERT_TRUE(engine->run(input, output).ok());

    std::vector<float> expected_output = {0.0f, 0.0f, 1.0f};
    ASSERT_EQ(output, expected_output);
}

TEST_F(InferenceEngineTest, RunsMatMulWithAWeight) {
    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_initializer("w", {3, 2},
std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f})
                    .add_node("MatMul", {"x", "w"}, {"y"})
                    .add_output("y", DataType::FLOAT32, {1, 2})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> input = {1.0f, 2.0f, 3.0f};
    ASSERT_TRUE(engine->run(input, output).ok());

    // 1*1 + 2*3 + 3*5 = 22 and 1*2 + 2*4 + 3*6 = 28
    std::vector<float> expected_output = {22.0f, 28.0f};
    ASSERT_EQ(output, expected_output);
}

TEST_F(InferenceEngineTest, NodesInWrongOrder) {
    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_node("Relu", {"y"}, {"z"})
                    .add_node("Relu", {"x"}, {"y"})
                    .add_output("z", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> input = {-1.0f, 0.0f, 1.0f};
    ASSERT_TRUE(engine->run(input, output).ok());

    std::vector<float> expected_output = {0.0f, 0.0f, 1.0f};
    ASSERT_EQ(output, expected_output);
}

TEST_F(InferenceEngineTest, TwoRunsOnOneEngine) {

    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_node("Relu", {"x"}, {"y"})
                    .add_node("Relu", {"y"}, {"z"})
                    .add_output("z", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> input = {-1.0f, 1.0f, 1.0f};
    
    ASSERT_TRUE(engine->run(input, output).ok());

    std::vector<float> expected_output = {0.0f, 1.0f, 1.0f};
    ASSERT_EQ(output, expected_output);

    input = {-2.0f, 1.0f, 0.0f};
    ASSERT_TRUE(engine->run(input, output).ok());

    expected_output = {0.0f, 1.0f, 0.0f};
    ASSERT_EQ(output, expected_output);
}

TEST_F(InferenceEngineTest, UnsupportedOperator) {
    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_node("UnsupportedOp", {"x"}, {"y"})
                    .add_output("y", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_FALSE(status.ok());
    ASSERT_EQ(engine, nullptr);
    EXPECT_NE(status.message().find("unsupported operator 'UnsupportedOp'"), std::string_view::npos) << status.message();
}

TEST_F(InferenceEngineTest, TwoInputs) {
    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_input("y", DataType::FLOAT32, {1, 3})
                    .add_node("Relu", {"x"}, {"z"})
                    .add_output("z", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_FALSE(status.ok());
    ASSERT_EQ(engine, nullptr);
    EXPECT_NE(status.message().find("model has 2 inputs"), std::string_view::npos) << status.message();
}

TEST_F(InferenceEngineTest, WrongInputSize){
    Graph graph = TestGraphBuilder()
                    .add_input("x", DataType::FLOAT32, {1, 3})
                    .add_node("Relu", {"x"}, {"y"})
                    .add_output("y", DataType::FLOAT32, {1, 3})
                    .build();
    const Status status = InferenceEngine::initialize(std::move(graph), registry, engine);
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> input = {-1.0f, 0.0f};
    const Status run_status = engine->run(input, output);
    ASSERT_FALSE(run_status.ok());
    EXPECT_NE(run_status.message().find("input size 2 does not match expected size 3"), std::string_view::npos) << run_status.message();
}

} 
}

