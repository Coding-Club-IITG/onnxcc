#include "onnxcc/operators/relu.h"

#include <cstddef>  // For std::size_t (loop index type)
#include <format>   // For std::format (building error messages)
#include <memory>   // For std::make_unique
#include <span>     // For std::span (pointer + length view, no copy)
#include <utility>  // For std::as_const (makes input view read-only)

namespace onnxcc{

    void ReluKernel::execute (const std::vector<TensorView*>& inputs,std::vector<TensorView*>& outputs){
    
    // std::as_const ensures we get a read-only span<const float> for the input.
    // outputs[0] points to pre-allocated memory in the arena.
    const std::span<const float> in = std::as_const(*inputs[0]).as<float>(); //read-only input float window.
    const std::span<float> out = outputs[0]->as<float>(); //write window for output

    // Reference scalar loop: keep positive values,negatives to 0.
    for (std::size_t i = 0; i < in.size(); ++i) {
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }
    }

    Status ReluCompiler::validate(const Node& node, const Graph&,const TensorShapeMap& shapes) const {
        // Check 1: Relu must have exactly 1 input and 1 output.
        if (node.inputs.size() != 1 || node.outputs.size() != 1) {
            return Status::error(std::format(
                "node '{}': Relu needs 1 input and 1 output, got {} and {}",
                node.name, node.inputs.size(), node.outputs.size()));
        }
        // Check 2: Empty input name means an absent optional input (invalid for Relu).
        if (node.inputs[0].empty()) {
            return Status::error(std::format(
                "node '{}': Relu input name is empty", node.name));
        }
        // Check 3: Input tensor must have a known shape in the shape map.
        if (!shapes.contains(node.inputs[0])) {
            return Status::error(std::format(
                "node '{}': no shape for input '{}'", node.name, node.inputs[0]));
        }
        return Status::ok_value();
    
    }

    std::unique_ptr<OpKernel> ReluCompiler::compile(const Node&, const Graph&,const TensorShapeMap&) const {
        // Creates a fresh ReluKernel wrapped in a smart pointer (auto-freed later).
        // Relu doesn't need to copy anything from Node or Graph.
        return std::make_unique<ReluKernel>();
    }

    std::vector<TensorShape> ReluCompiler::infer_shape(const Node& node, const Graph&,const TensorShapeMap& shapes) const {
        // Relu doesn't change shape: output shape is the same as input shape.
        // Returned as a vector because some ops can have multiple outputs.
        return {shapes.at(node.inputs[0])};
    }

    std::string_view ReluCompiler::name() const {
        return "Relu";
    }
}