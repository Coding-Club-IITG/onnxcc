#include <gtest/gtest.h>  // GoogleTest framework (TEST, ASSERT_*, EXPECT_*)

#include <cstddef>  // For std::byte and std::size_t
#include <cstdint>  // For std::int64_t (matches TensorShape::dims)
#include <memory>   // For std::unique_ptr
#include <vector>

#include "onnxcc/operators/builtin_ops.h"  // For register_builtin_ops()
#include "onnxcc/operators/relu.h"         // For ReluCompiler
#include "test_graph_builder.h"            // Helper to build Graphs without .onnx files

namespace onnxcc {
namespace {  // Anonymous namespace: keeps these test helpers private to this file

// ASSERT_* stops this test immediately if it fails (prevents crashing on nullptr below).
// EXPECT_* records the failure but keeps checking the rest of the test.
TEST(Relu, RegisteredAndComputesElementwise) {
    // 1. Confirm Relu is registered in OpRegistry via register_builtin_ops.
    OpRegistry registry;
    register_builtin_ops(registry);
    const OpCompiler* compiler = registry.get("Relu");
    ASSERT_NE(compiler, nullptr);
    EXPECT_EQ(compiler->name(), "Relu");

    // 2. Build a tiny 1-node Relu graph and provide input shape [2, 3].
    const Graph graph = TestGraphBuilder().add_node("Relu", {"x"}, {"y"}).build();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{{"x", TensorShape{{2, 3}}}};

    // 3. Validate and infer output shape (must match input shape [2, 3]).
    ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
    const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
    ASSERT_EQ(out_shapes.size(), 1u);
    EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 3}));

    // 4. Wrap raw float arrays as TensorViews (simulating arena memory).
    // reinterpret_cast<std::byte*> views the float memory as raw bytes for TensorView.
    float in_values[6] = {-3.5f, 0.0f, 1.25f, -0.01f, 4.0f, -100.0f};
    float out_values[6] = {9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f};  // pre-filled to prove overwrite
    TensorView in(reinterpret_cast<std::byte*>(in_values), sizeof(in_values),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(out_values), sizeof(out_values),
                   out_shapes[0], DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 5. Compile and execute the kernel.
    std::unique_ptr<OpKernel> kernel = compiler->compile(node, graph, shapes);
    ASSERT_NE(kernel, nullptr);
    kernel->execute({&in}, outputs);

    // 6. Check every element (EXPECT_FLOAT_EQ handles float precision safely).
    const float expected[6] = {0.0f, 0.0f, 1.25f, 0.0f, 4.0f, 0.0f};
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(out_values[i], expected[i]);
    }
}

// Verify validate() returns an error Status (instead of crashing) on bad nodes.
TEST(Relu, ValidateRejectsBadNodes) {
    const ReluCompiler compiler;
    const TensorShapeMap shapes{{"x", TensorShape{{2}}}};

    const Graph two_inputs = TestGraphBuilder().add_node("Relu", {"x", "z"}, {"y"}).build();
    EXPECT_FALSE(compiler.validate(two_inputs.nodes[0], two_inputs, shapes).ok());

    const Graph two_outputs = TestGraphBuilder().add_node("Relu", {"x"}, {"y1", "y2"}).build();
    EXPECT_FALSE(compiler.validate(two_outputs.nodes[0], two_outputs, shapes).ok());

    const Graph empty_input = TestGraphBuilder().add_node("Relu", {""}, {"y"}).build();
    EXPECT_FALSE(compiler.validate(empty_input.nodes[0], empty_input, shapes).ok());

    const Graph missing_shape = TestGraphBuilder().add_node("Relu", {"x"}, {"y"}).build();
    EXPECT_FALSE(compiler.validate(missing_shape.nodes[0], missing_shape, {}).ok());
}

}  // namespace
}  // namespace onnxcc