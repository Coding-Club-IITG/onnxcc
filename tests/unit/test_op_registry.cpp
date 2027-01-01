#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "onnxcc/operators/builtin_ops.h"
#include "test_graph_builder.h"

namespace onnxcc
{
    namespace
    {

        // Does nothing. For tests that only care about what the registry stores
        class StubCompiler final : public OpCompiler
        {
        public:
            Status validate(const Node &, const Graph &, const TensorShapeMap &) const override
            {
                return Status::ok_value();
            }
            std::unique_ptr<OpKernel> compile(const Node &, const Graph &, const TensorShapeMap &) const override
            {
                return nullptr;
            }
            std::vector<TensorShape> infer_shape(const Node &, const Graph &, const TensorShapeMap &) const override
            {
                return {};
            }
            std::string_view name() const override { return "Stub"; }
        };

        TEST(OpRegistry, DummyIsFoundValidatesInfersAndRuns)
        {
            OpRegistry registry;
            register_builtin_ops(registry);
            ASSERT_TRUE(registry.has("Dummy"));
            const OpCompiler *compiler = registry.get("Dummy");
            ASSERT_NE(compiler, nullptr);

            const Graph graph = TestGraphBuilder().add_node("Dummy", {"x"}, {"y"}).build();
            const Node &node = graph.nodes[0];
            const TensorShapeMap shapes{{"x", TensorShape{{2}}}};

            ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
            const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
            ASSERT_EQ(out_shapes.size(), 1u);
            EXPECT_EQ(out_shapes[0].dims, shapes.at("x").dims);

            float in_values[2] = {1.0f, -2.0f};
            float out_values[2] = {0.0f, 0.0f};
            TensorView in(reinterpret_cast<std::byte *>(in_values), sizeof(in_values), shapes.at("x"), DataType::FLOAT32);
            TensorView out(reinterpret_cast<std::byte *>(out_values), sizeof(out_values), out_shapes[0], DataType::FLOAT32);
            std::vector<TensorView *> outputs{&out};
            compiler->compile(node, graph, shapes)->execute({&in}, outputs);

            EXPECT_EQ(out_values[0], 1.0f);
            EXPECT_EQ(out_values[1], -2.0f);
        }

        TEST(OpRegistry, ValidateRejectsAMissingInputShape)
        {
            OpRegistry registry;
            register_builtin_ops(registry);
            const Graph graph = TestGraphBuilder().add_node("Dummy", {"x"}, {"y"}).build();
            EXPECT_FALSE(registry.get("Dummy")->validate(graph.nodes[0], graph, {}).ok());
        }

        TEST(OpRegistry, RejectsDuplicates)
        {
            OpRegistry registry;
            register_builtin_ops(registry);
            EXPECT_THROW(register_builtin_ops(registry), std::logic_error);
        }

        TEST(OpRegistry, DuplicateKeepsTheFirstCompiler)
        {
            OpRegistry registry;
            auto first = std::make_unique<StubCompiler>();
            const OpCompiler *first_ptr = first.get();

            EXPECT_TRUE(registry.register_op("Relu", std::move(first)).ok());
            EXPECT_FALSE(registry.register_op("Relu", std::make_unique<StubCompiler>()).ok());
            EXPECT_EQ(registry.get("Relu"), first_ptr);
        }

        TEST(OpRegistry, UnknownNameAndListing)
        {
            OpRegistry registry;
            EXPECT_EQ(registry.get("Relu"), nullptr);
            EXPECT_FALSE(registry.has("Relu"));
            EXPECT_TRUE(registry.registered().empty());

            register_builtin_ops(registry);
            EXPECT_EQ(registry.registered(), (std::vector<std::string_view>{"Dummy", "Relu", "Reshape"}));
        }

        TEST(OpRegistry, ListsNamesSorted)
        {
            OpRegistry registry;
            for (const char *op_type : {"Relu", "Add", "MatMul"})
            {
                ASSERT_TRUE(registry.register_op(op_type, std::make_unique<StubCompiler>()).ok());
            }
            EXPECT_EQ(registry.registered(), (std::vector<std::string_view>{"Add", "MatMul", "Relu"}));
        }

    } // namespace
} // namespace onnxcc