#pragma once // Prevents this header from being included twice in one build

#include <memory> // For std::unique_ptr
#include <string_view>
#include <vector>
#include "onnxcc/operators/op_compiler.h"  // Base OpCompiler interface (plus Node, Graph, Status, TensorShapeMap)
#include "onnxcc/operators/op_kernel.h"    // Base OpKernel interface (plus TensorView for execute())

namespace onnxcc{

    // Worker class: runs the actual Relu math at runtime.
    // ": public OpKernel" = inherits the OpKernel contract (no copied code).
    // "final" = nothing else is meant to inherit from ReluKernel.
    class ReluKernel final : public OpKernel{
        public:
        // Inputs are read-only TensorView pointers; outputs point to pre-allocated arena memory.
        // Returns void because we write directly into the output pointer (kernels never allocate).
        // "override" = confirms this matches OpKernel's virtual execute().
        void execute(const std::vector<TensorView*>& inputs, std::vector<TensorView*>& outputs) override;
    };

    // Builder/inspector class: checks the node, predicts output shape, and creates ReluKernel.
    class ReluCompiler final : public OpCompiler{
        public:
        // All methods take const& (read-only, no copying) and end in const (won't modify this compiler).
        // Status =error type from status.h (empty message means OK).
        Status validate(const Node& node, const Graph& graph, const TensorShapeMap& shapes) const override;

        // Returns a smart pointer (unique_ptr) that owns and auto-deletes the created ReluKernel.
        std::unique_ptr<OpKernel> compile(const Node& node, const Graph& graph,const TensorShapeMap& shapes) const override;

        // Tells the engine what shape to reserve in the memory arena before running.
        std::vector<TensorShape> infer_shape(const Node& node, const Graph& graph,const TensorShapeMap& shapes) const override;

        // Returns "Relu" for error messages and diagnostics.
        std::string_view name() const override;

    };

} // namespace onnxcc