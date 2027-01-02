#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "onnxcc/operators/builtin_ops.h"
#include "onnxcc/operators/matmul.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

TEST(MatMul, RegisteredAndMultiplies2x3By3x2) {
    // 1. Confirm MatMul is registered in OpRegistry via register_builtin_ops.
    OpRegistry registry;
    register_builtin_ops(registry);
    const OpCompiler* compiler = registry.get("MatMul");
    ASSERT_NE(compiler, nullptr);
    EXPECT_EQ(compiler->name(), "MatMul");

    // 2. Build a tiny 1-node MatMul graph and provide input shapes [2, 3] and [3, 2].
    const Graph graph = TestGraphBuilder().add_node("MatMul", {"a", "b"}, {"c"}).build();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{
        {"a", TensorShape{{2, 3}}},
        {"b", TensorShape{{3, 2}}},
    };

    // 3. Validate and infer output shape (must be [2, 2]).
    ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
    const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
    ASSERT_EQ(out_shapes.size(), 1u);
    EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 2}));

    // 4. Wrap raw float arrays as TensorViews (simulating arena memory).
    float a_values[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float b_values[6] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    float c_values[4] = {9.0f, 9.0f, 9.0f, 9.0f};  // pre-filled to prove overwrite
    TensorView a(reinterpret_cast<std::byte*>(a_values), sizeof(a_values),
                 shapes.at("a"), DataType::FLOAT32);
    TensorView b(reinterpret_cast<std::byte*>(b_values), sizeof(b_values),
                 shapes.at("b"), DataType::FLOAT32);
    TensorView c(reinterpret_cast<std::byte*>(c_values), sizeof(c_values),
                 out_shapes[0], DataType::FLOAT32);
    std::vector<TensorView*> outputs{&c};

    // 5. Compile and execute the kernel.
    std::unique_ptr<OpKernel> kernel = compiler->compile(node, graph, shapes);
    ASSERT_NE(kernel, nullptr);
    kernel->execute({&a, &b}, outputs);

    // 6. Check every element.
    const float expected[4] = {58.0f, 64.0f, 139.0f, 154.0f};
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(c_values[i], expected[i]);
    }
}

// Verify validate() returns an error Status (instead of crashing) on mismatched inner dims.
TEST(MatMul, RejectsMismatchedInnerDims) {
    const std::unique_ptr<OpCompiler> compiler = make_matmul_compiler();
    const Graph graph = TestGraphBuilder().add_node("MatMul", {"a", "b"}, {"c"}).build();
    const TensorShapeMap shapes{
        {"a", TensorShape{{2, 3}}},
        {"b", TensorShape{{4, 2}}},
    };
    const Status status = compiler->validate(graph.nodes[0], graph, shapes);

    ASSERT_FALSE(status.ok());
    EXPECT_NE(status.message().find("[2, 3]"), std::string_view::npos);
    EXPECT_NE(status.message().find("[4, 2]"), std::string_view::npos);
}

// A dynamic (-1) dimension must be rejected even when the inner dims match.
TEST(MatMul, RejectsDynamicDims) {
    const std::unique_ptr<OpCompiler> compiler = make_matmul_compiler();
    const Graph graph = TestGraphBuilder().add_node("MatMul", {"a", "b"}, {"c"}).build();
    const TensorShapeMap shapes{
        {"a", TensorShape{{-1, 3}}},
        {"b", TensorShape{{3, 2}}},
    };

    EXPECT_FALSE(compiler->validate(graph.nodes[0], graph, shapes).ok());
}

}  // namespace
}  // namespace onnxcc