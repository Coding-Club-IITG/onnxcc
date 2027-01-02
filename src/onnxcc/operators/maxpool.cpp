#include "onnxcc/operators/maxpool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxcc {
namespace {

using i64 = std::int64_t;  // signed, because positions in the padding are negative
using Ints = std::vector<i64>;

// Plain scalar reference kernel for MaxPool
// Tensors are [N, C, H, W], stored as one flat array
class MaxPoolKernel final : public OpKernel {
public:
    // kernel and strides are [height, width], pads is [top, left, bottom, right]
    MaxPoolKernel(Ints kernel, Ints strides, Ints pads)
        : m_kernel(std::move(kernel)), m_strides(std::move(strides)), m_pads(std::move(pads)) {}

    void execute(const std::vector<TensorView*>& inputs,
                 std::vector<TensorView*>& outputs) override {
        const std::span<const float> in = std::as_const(*inputs[0]).as<float>();
        const std::span<float> out = outputs[0]->as<float>();

        const Ints& in_dims = inputs[0]->shape().dims;
        const Ints& out_dims = outputs[0]->shape().dims;
        const i64 h = in_dims[2];
        const i64 w = in_dims[3];
        const i64 out_h = out_dims[2];
        const i64 out_w = out_dims[3];

        // Every channel of every image is pooled on its own, so treat each as one 2D plane
        const i64 planes = in_dims[0] * in_dims[1];

        for (i64 plane = 0; plane < planes; ++plane) {
            // where this plane starts in the flat input and output arrays
            const i64 in_offset = plane * h * w;
            const i64 out_offset = plane * out_h * out_w;

            // one iteration per output element
            for (i64 row = 0; row < out_h; ++row) {
                for (i64 col = 0; col < out_w; ++col) {
                    // -infinity so that any real value replaces it, including negative ones
                    float max_val = -std::numeric_limits<float>::infinity();

                    // visit every cell of the window
                    for (i64 kr = 0; kr < m_kernel[0]; ++kr) {
                        // input row: window start, plus offset in the window, minus top pad
                        const i64 r = row * m_strides[0] + kr - m_pads[0];
                        if (r < 0 || r >= h) continue;  // padding never wins the max

                        for (i64 kc = 0; kc < m_kernel[1]; ++kc) {
                            // input column, using the left pad
                            const i64 c = col * m_strides[1] + kc - m_pads[1];
                            if (c < 0 || c >= w) continue;  // padding never wins the max

                            const float value = in[in_offset + r * w + c];
                            // NaN is kept, std::max would drop it
                            if (std::isnan(value) || value > max_val)
                                max_val = value;
                        }
                    }
                    out[out_offset + row * out_w + col] = max_val;
                }
            }
        }
    }

private:
    Ints m_kernel;
    Ints m_strides;
    Ints m_pads;
};

class MaxPoolCompiler final : public OpCompiler {
public:
    // check that the node has 1 input and 1 output, the input is a static 4D tensor,
    // and the window settings are usable on it
    Status validate(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        if (node.inputs.size() != 1 || node.outputs.size() != 1) {
            return Status::error(std::format("node '{}': MaxPool needs 1 input and 1 output, got {} and {}",
                                             node.name, node.inputs.size(), node.outputs.size()));
        }
        if (!shapes.contains(node.inputs[0])) {
            return Status::error(std::format("node '{}': no shape for input '{}'", node.name, node.inputs[0]));
        }
        const TensorShape& in = shapes.at(node.inputs[0]);
        if (in.dims.size() != 4 || in.is_dynamic()) {
            return Status::error(std::format("node '{}': MaxPool input must be static 4D, got {}",
                                             node.name, in.to_string()));
        }

        // kernel_shape is required, so its empty fallback fails the size check below
        const Ints kernel = get_attr_or<Ints>(node, "kernel_shape", {});
        const Ints strides = get_attr_or<Ints>(node, "strides", {1, 1});
        const Ints pads = get_attr_or<Ints>(node, "pads", {0, 0, 0, 0});

        // sizes are checked first so that the indexing below is safe
        if (kernel.size() != 2 || strides.size() != 2 || pads.size() != 4) {
            return Status::error(std::format(
                "node '{}': MaxPool needs kernel_shape and strides of size 2 and pads of size 4, got {}, {} and {}",
                node.name, kernel.size(), strides.size(), pads.size()));
        }
        // a zero stride would divide by zero in infer_shape
        if (kernel[0] <= 0 || kernel[1] <= 0 || strides[0] <= 0 || strides[1] <= 0) {
            return Status::error(std::format(
                "node '{}': MaxPool kernel_shape and strides must be positive, got [{}, {}] and [{}, {}]",
                node.name, kernel[0], kernel[1], strides[0], strides[1]));
        }
        // a pad as large as the kernel would give a window made only of padding
        if (std::any_of(pads.begin(), pads.end(), [](i64 p) { return p < 0; }) ||
            pads[0] >= kernel[0] || pads[2] >= kernel[0] ||
            pads[1] >= kernel[1] || pads[3] >= kernel[1]) {
            return Status::error(std::format(
                "node '{}': MaxPool pads must be from 0 to kernel - 1, got [{}, {}, {}, {}]",
                node.name, pads[0], pads[1], pads[2], pads[3]));
        }
        // checked here because integer division in infer_shape would hide a negative size
        if (in.dims[2] + pads[0] + pads[2] < kernel[0] || in.dims[3] + pads[1] + pads[3] < kernel[1]) {
            return Status::error(std::format("node '{}': MaxPool window [{}, {}] does not fit in padded input {}",
                                             node.name, kernel[0], kernel[1], in.to_string()));
        }
        const i64 ceil_mode = get_attr_or<i64>(node, "ceil_mode", 0);
        const auto auto_pad = get_attr_or<std::string>(node, "auto_pad", "NOTSET");
        const Ints dilations = get_attr_or<Ints>(node, "dilations", {1, 1});
        if (ceil_mode != 0 || auto_pad != "NOTSET" || dilations != Ints{1, 1})
        {
            return Status::error(std::format(
                "node '{}': MaxPool does not support ceil_mode = {}, auto_pad = '{}' or non-default dilations",
                node.name, ceil_mode, auto_pad));
        }
        return Status::ok_value();
    }

    // output is [N, C, out_h, out_w], only height and width change
    std::vector<TensorShape> infer_shape(const Node& node, const Graph&,
                                         const TensorShapeMap& shapes) const override {
        const TensorShape& in = shapes.at(node.inputs[0]);
        const Ints kernel = get_attr_or<Ints>(node, "kernel_shape", {});
        const Ints strides = get_attr_or<Ints>(node, "strides", {1, 1});
        const Ints pads = get_attr_or<Ints>(node, "pads", {0, 0, 0, 0});

        // out = floor((in + pad_begin + pad_end - kernel) / stride) + 1
        const i64 out_h = (in.dims[2] + pads[0] + pads[2] - kernel[0]) / strides[0] + 1;
        const i64 out_w = (in.dims[3] + pads[1] + pads[3] - kernel[1]) / strides[1] + 1;
        return {TensorShape{{in.dims[0], in.dims[1], out_h, out_w}}};
    }

    // attributes are read once here, so execute never has to
    std::unique_ptr<OpKernel> compile(const Node& node, const Graph&,
                                      const TensorShapeMap&) const override {
        return std::make_unique<MaxPoolKernel>(get_attr_or<Ints>(node, "kernel_shape", {}),
                                               get_attr_or<Ints>(node, "strides", {1, 1}),
                                               get_attr_or<Ints>(node, "pads", {0, 0, 0, 0}));
    }

    std::string_view name() const override { return "MaxPool"; }
};

}  // namespace

std::unique_ptr<OpCompiler> make_maxpool_compiler() {
    return std::make_unique<MaxPoolCompiler>();
}

}  // namespace onnxcc