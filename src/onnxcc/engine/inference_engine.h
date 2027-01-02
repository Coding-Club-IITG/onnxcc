#pragma once

#include "onnxcc/operators/op_kernel.h"
#include "onnxcc/memory/tensor_view.h"
#include "onnxcc/memory/arena.h"
#include "onnxcc/memory/memory_plan.h"
#include "onnxcc/ir/graph.h"
#include "onnxcc/operators/op_registry.h"
#include "onnxcc/ir/status.h"
#include <memory>
#include <span>
#include <vector>


namespace onnxcc {
// The inference engine is the main entry point for running a model. It owns the model and
// provides a simple interface for running inference.

class InferenceEngine {
    public:

    // Reads the graph, finds the compiler for each node and reserves memory for the full pass.
    // Returns an ok Status if successful, otherwise an error Status.
    // On success, out holds the initialized engine. On failure, out is not changed.
    // Compiles a kernel for each node and stores it in a NodeExecutor with its inputs and outputs.
    // static, so it can be called without an existing InferenceEngine.
    static Status initialize(Graph graph,const OpRegistry& registry, std::unique_ptr<InferenceEngine>& out);

    // Runs the model on the input data and fills out with the results.
    // Returns an error Status if input does not have as many values as the model expects.
    // Can be called many times on the same engine.
    Status run(std::span<const float> input, std::vector<float>& out);

    // Read-only, so that --verbose can print the memory plan.
    const MemoryPlan& memory_plan() const { return m_plan; }
    private:
    InferenceEngine() = default;

    // As nodes are composed of these three elements, its easier to use a struct for them.
    struct NodeExecutor {
        std::unique_ptr<OpKernel> kernel;
        std::vector<TensorView*> inputs;
        std::vector<TensorView*> outputs;
    };
    
    // required member functions:
    // 1. graph, of the model obtained from parse_file
    // 2. Vector of NodeExecutors, one for each node in the graph
    // 3. memoryplan for the model, which contains the memory layout for all tensors in the graph.
     // m_plan's views of weights point into m_graph, so both must live as long as the engine

    Graph m_graph;
    std::vector<NodeExecutor> m_node_executors;
    MemoryPlan m_plan;

};

}
