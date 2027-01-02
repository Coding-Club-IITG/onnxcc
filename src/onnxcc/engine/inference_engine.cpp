#include "onnxcc/engine/inference_engine.h"
#include "onnxcc/operators/op_kernel.h"
#include "onnxcc/memory/tensor_view.h"
#include "onnxcc/memory/arena.h"
#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/graph_sort.h"
#include "onnxcc/ir/shape_propagation.h"

#include <algorithm>
#include <format>

namespace onnxcc {
    Status InferenceEngine::initialize(Graph graph, const OpRegistry& registry,  std::unique_ptr<InferenceEngine>& out) {

        // Prepares a model once, so that run() only has to execute it.
        //   1. sort the nodes, so each one comes after the nodes it depends on
        //   2. work out the shape of every tensor (this also validates every node)
        //   3. reserve memory for every tensor and make a view for each
        //   4. for each node, compile its kernel and look up the views it reads and writes
        // The engine is built locally and moved into out at the end, so out is unchanged on failure.

        // check that the graph has exactly one input and one output, as required by the engine.
        if (graph.inputs.size() != 1) {
            return Status::error(std::format("model has {} inputs, only 1 is supported", graph.inputs.size()));
        }
        if (graph.outputs.size() != 1) {
            return Status::error(std::format("model has {} outputs, only 1 is supported", graph.outputs.size()));
        }



        // unique_ptr owns the engine, so it is freed automatically if we return early with an error.
        // new and not make_unique, because make_unique cannot call the private constructor.
        std::unique_ptr<InferenceEngine> engine(new InferenceEngine());

        engine->m_graph = std::move(graph);
        
        std::vector<std::size_t> order;
        Status status = topological_sort(engine->m_graph, order);      
        if(!status.ok()) {
            return status;
        }

        TensorShapeMap shapes_map;
        status = propagate_shapes(engine->m_graph, registry, shapes_map);
        if(!status.ok()) {
            return status;
        }
        
        status = build_memory_plan(engine->m_graph, shapes_map, engine->m_plan);
        if(!status.ok()) {
            return status;
        }   
        // turning the tensor names of each node into addresses, for utility.  
        for (std::size_t index : order) {
            const Node& node = engine->m_graph.nodes[index];
            const OpCompiler* compiler = registry.get(node.op_type);
            if (compiler == nullptr) {
            return Status::error(std::format("node '{}': unsupported operator '{}'",
                                            node.name, node.op_type));
            }
        
            NodeExecutor step;

            // compile the kernel for this node, using the graph and shapes map.
            // returns the object/kernel that can be executed for this node.
            step.kernel = compiler->compile(node, engine->m_graph, shapes_map);

            //loop through the inputs and outputs of the node, and get the corresponding TensorView from the memory plan.
            // to update the nodeexecutor
                for (const std::string& name : node.inputs) {
                    if (name.empty()) {
                        step.inputs.push_back(nullptr);      // optional input the model does not use, use nullptr to keep other tensors aligned.
                        continue;
                    }
                    step.inputs.push_back(&engine->m_plan.views.at(name));
                }

                for (const std::string& name : node.outputs) {
                    if(name.empty()) {
                        step.outputs.push_back(nullptr);      // same as in input
                        continue;
                    }
                    step.outputs.push_back(&engine->m_plan.views.at(name));
                }
                engine->m_node_executors.push_back(std::move(step));
        }
        out = std::move(engine);

        return Status::ok_value();
        }

    Status InferenceEngine::run(std::span<const float> input, std::vector<float>& out) {

        
        // Runs the prepared model on one input. Can be called many times.
        //   1. copy the input into its slot
        //   2. execute every node in order, each one reads and writes the slots
        //   3. copy the output slot into out
        // Every run overwrites the slots, so nothing has to be reset in between.

        const std::string& name = m_graph.inputs[0].name;
        TensorView& view = m_plan.views.at(name);
        if(input.size() != view.num_elements()) {
            return Status::error(std::format("input size {} does not match expected size {}", input.size(), view.num_elements()));
        }
        // copy the input data into the input tensor view as float
        std::copy(input.begin(), input.end(), view.as<float>().begin());

        // execute each node in order, using the compiled kernels and the tensor views.
        for (NodeExecutor& step : m_node_executors) {
            step.kernel->execute(step.inputs, step.outputs);
        }
        // copy the output data from the output tensor view to the output vector as float
        const std::span<const float> result = m_plan.views.at(m_graph.outputs[0].name).as<float>();
        out.assign(result.begin(), result.end());
        
        return Status::ok_value();

    }

    
}
