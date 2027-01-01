#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "onnxcc/operators/reshape.h"
#include "test_graph_builder.h"

namespace onnxcc
{
    namespace
    {

        // Basic reshape: [2, 3, 4] -> [6, 4].
        // Also verifies that the kernel preserves the tensor's data.
        TEST(Reshape, BasicReshape)
        {
            const Graph graph = TestGraphBuilder()
                                    .add_input("x", DataType::FLOAT32, {2, 3, 4})
                                    .add_initializer("shape", {2}, std::vector<std::int64_t>{6, 4})
                                    .add_node("Reshape", {"x", "shape"}, {"y"})
                                    .build();

            const Node &node = graph.nodes[0];
            const TensorShapeMap shapes{{"x", TensorShape{{2, 3, 4}}}};

            const std::unique_ptr<OpCompiler> compiler = make_reshape_compiler();

            ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());

            const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);

            ASSERT_EQ(out_shapes.size(), 1u);
            EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{6, 4}));

            // Execute the reshape kernel.
            float input_values[24];
            float output_values[24] = {};

            for (std::size_t i = 0; i < 24; ++i)
            {
                input_values[i] = static_cast<float>(i + 1);
            }

            TensorView input(
                reinterpret_cast<std::byte *>(input_values),
                sizeof(input_values),
                shapes.at("x"),
                DataType::FLOAT32);

            TensorView output(
                reinterpret_cast<std::byte *>(output_values),
                sizeof(output_values),
                out_shapes[0],
                DataType::FLOAT32);

            std::vector<TensorView *> outputs{&output};

            const std::unique_ptr<OpKernel> kernel = compiler->compile(node, graph, shapes);

            ASSERT_NE(kernel, nullptr);
            kernel->execute({&input}, outputs);

            for (std::size_t i = 0; i < 24; ++i)
            {
                EXPECT_FLOAT_EQ(output_values[i], input_values[i]);
            }
        }

        // -1 means that the dimension should be inferred.
        // [2, 3, 4] -> [2, 6, 2]
        TEST(Reshape, InfersDimensionWithMinusOne)
        {
            const Graph graph = TestGraphBuilder()
                                    .add_input("x", DataType::FLOAT32, {2, 3, 4})
                                    .add_initializer("shape", {3}, std::vector<std::int64_t>{2, -1, 2})
                                    .add_node("Reshape", {"x", "shape"}, {"y"})
                                    .build();

            const Node &node = graph.nodes[0];
            const TensorShapeMap shapes{{"x", TensorShape{{2, 3, 4}}}};

            const std::unique_ptr<OpCompiler> compiler = make_reshape_compiler();

            ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());

            const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);

            ASSERT_EQ(out_shapes.size(), 1u);
            EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 6, 2}));
        }

        // 0 means that the corresponding input dimension should be copied.
        // [2, 3, 4] -> [2, 12]
        TEST(Reshape, CopiesDimensionWithZero)
        {
            const Graph graph = TestGraphBuilder()
                                    .add_input("x", DataType::FLOAT32, {2, 3, 4})
                                    .add_initializer("shape", {2},
                                                     std::vector<std::int64_t>{0, -1})
                                    .add_node("Reshape", {"x", "shape"}, {"y"})
                                    .build();

            const Node &node = graph.nodes[0];
            const TensorShapeMap shapes{{"x", TensorShape{{2, 3, 4}}}};

            const std::unique_ptr<OpCompiler> compiler = make_reshape_compiler();

            ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());

            const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);

            ASSERT_EQ(out_shapes.size(), 1u);
            EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 12}));
        }

        // The shape input must be a constant initializer.
        // A runtime input must be rejected.
        TEST(Reshape, RejectsNonConstantShapeInput)
        {
            const Graph graph = TestGraphBuilder()
                                    .add_input("x", DataType::FLOAT32, {2, 3, 4})
                                    .add_input("shape", DataType::INT64, {2})
                                    .add_node("Reshape", {"x", "shape"}, {"y"})
                                    .build();

            const Node &node = graph.nodes[0];
            const TensorShapeMap shapes{
                {"x", TensorShape{{2, 3, 4}}},
                {"shape", TensorShape{{2}}}};

            const std::unique_ptr<OpCompiler> compiler = make_reshape_compiler();

            EXPECT_FALSE(compiler->validate(node, graph, shapes).ok());
        }

    } // namespace
} // namespace onnxcc
