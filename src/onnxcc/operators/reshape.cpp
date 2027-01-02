#include "onnxcc/operators/reshape.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxcc
{
    namespace
    {

        // Resolve the requested output shape.
        Status resolve_reshape(const TensorShape &input_shape, const std::vector<std::int64_t> &target_shape, TensorShape &output_shape)
        {

            const std::size_t input_elements = input_shape.num_elements();

            output_shape.dims = target_shape;

            std::int64_t inferred_index = -1;
            std::size_t known_elements = 1;

            for (std::size_t i = 0; i < target_shape.size(); ++i)
            {
                const std::int64_t dim = target_shape[i];

                if (dim == -1)
                {
                    if (inferred_index != -1)
                        return Status::error("Reshape: target shape contains multiple -1 dimensions");

                    inferred_index = static_cast<std::int64_t>(i);
                    continue;
                }

                if (dim == 0)
                {
                    if (i >= input_shape.dims.size())
                        return Status::error("Reshape: zero dimension index exceeds input rank");

                    output_shape.dims[i] = input_shape.dims[i];
                }
                else if (dim < 0)
                    return Status::error("Reshape: target shape contains an invalid negative dimension");

                const std::size_t resolved_dim = static_cast<std::size_t>(output_shape.dims[i]);

                if (resolved_dim != 0 &&
                    known_elements > std::numeric_limits<std::size_t>::max() / resolved_dim)
                {
                    return Status::error("Reshape: target element count overflows");
                }

                known_elements *= resolved_dim;
            }

            // Infer the dimension represented by -1.
            if (inferred_index != -1)
            {

                if (known_elements == 0 || input_elements % known_elements != 0)
                {
                    return Status::error("Reshape: cannot infer the missing dimension");
                }

                const std::size_t inferred_dim = input_elements / known_elements;

                if (inferred_dim > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
                {
                    return Status::error("Reshape: inferred dimension overflows");
                }

                output_shape.dims[static_cast<std::size_t>(inferred_index)] = static_cast<std::int64_t>(inferred_dim);
            }
            else if (input_elements != known_elements)
            {
                return Status::error("Reshape: input and output element counts differ");
            }

            return Status::ok_value();
        }

        // Extract the target shape from the constant initializer.
        Status get_target_shape(const Node &node, const Graph &graph, std::vector<std::int64_t> &target_shape)
        {

            const Tensor *shape_tensor = graph.find_initializer(node.inputs[1]);

            if (shape_tensor == nullptr)
            {
                return Status::error("Reshape: shape input must be a constant initializer");
            }
            if (shape_tensor->dtype != DataType::INT64)
            {
                return Status::error("Reshape: shape input must have INT64 dtype");
            }

            const std::size_t num_dims = shape_tensor->data.size() / sizeof(std::int64_t);

            target_shape.resize(num_dims);

            if (!shape_tensor->data.empty())
            {
                std::memcpy(target_shape.data(), shape_tensor->data.data(), shape_tensor->data.size());
            }

            return Status::ok_value();
        }

        class ReshapeKernel final : public OpKernel
        {
        public:
            void execute(const std::vector<TensorView *> &inputs, std::vector<TensorView *> &outputs) override
            {

                // Reshape preserves the underlying element sequence.
                const std::size_t bytes = inputs[0]->shape().num_bytes(inputs[0]->dtype());

                if (bytes > 0)
                {
                    std::memmove(outputs[0]->data(), inputs[0]->data(), bytes);
                }
            }
        };

        class ReshapeCompiler final : public OpCompiler
        {
        public:
            Status validate(const Node &node, const Graph &graph, const TensorShapeMap &shapes) const override
            {

                // Reshape requires exactly 2 inputs and 1 output.
                if (node.inputs.size() != 2 || node.outputs.size() != 1)
                {
                    return Status::error(std::format(
                        "node '{}': Reshape needs 2 inputs and 1 output, got {} and {}",
                        node.name, node.inputs.size(), node.outputs.size()));
                }

                // Both input names must be non-empty.
                if (node.inputs[0].empty() || node.inputs[1].empty())
                {
                    return Status::error(std::format(
                        "node '{}': Reshape input name is empty", node.name));
                }

                // Input tensor must have a known shape.
                if (!shapes.contains(node.inputs[0]))
                {
                    return Status::error(std::format(
                        "node '{}': no shape for input '{}'",
                        node.name, node.inputs[0]));
                }

                const TensorShape &input_shape = shapes.at(node.inputs[0]);

                if (input_shape.is_dynamic())
                {
                    return Status::error(std::format(
                        "node '{}': Reshape requires a static input shape", node.name));
                }

                // Extract the target shape.
                std::vector<std::int64_t> target_shape;

                Status status = get_target_shape(node, graph, target_shape);

                if (!status.ok())
                {
                    return Status::error(std::format(
                        "node '{}': {}",
                        node.name, status.message()));
                }

                // Verify that the requested reshape is attainable.
                TensorShape output_shape;

                status = resolve_reshape(input_shape, target_shape, output_shape);

                if (!status.ok())
                {
                    return Status::error(std::format(
                        "node '{}': {}",
                        node.name, status.message()));
                }

                return Status::ok_value();
            }

            std::unique_ptr<OpKernel> compile(const Node &, const Graph &, const TensorShapeMap &) const override
            {
                return std::make_unique<ReshapeKernel>();
            }

            std::vector<TensorShape> infer_shape(const Node &node, const Graph &graph, const TensorShapeMap &shapes) const override
            {

                std::vector<std::int64_t> target_shape;
                Status status = get_target_shape(node, graph, target_shape);
                TensorShape output_shape;
                status = resolve_reshape(shapes.at(node.inputs[0]), target_shape, output_shape);

                return {output_shape};
            }

            std::string_view name() const override
            {
                return "Reshape";
            }
        };

    } // namespace

    std::unique_ptr<OpCompiler> make_reshape_compiler()
    {
        return std::make_unique<ReshapeCompiler>();
    }

} // namespace onnxcc
