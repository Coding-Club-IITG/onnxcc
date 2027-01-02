#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor_shape.h"
#include "onnxcc/memory/arena.h"
#include "onnxcc/memory/tensor_view.h"

namespace onnxcc {

// One tensor in the arena.

struct TensorSlot {
    std::string name;
    TensorShape shape;
    std::size_t bytes = 0;   // the size of the tensor
    std::size_t offset = 0;  // the start of the tensor in the arena. It is a multiple of 64
};

// The memory of all tensors in a graph.
// Use arena.bytes_total() to get the arena size for --verbose.

struct MemoryPlan {
    MemoryArena arena{0};

    // The tensors in the arena. The graph inputs are first, then the node outputs.

    std::vector<TensorSlot> slots;

    // A view for each tensor, with the tensor name as the key. Initializers are included.
    // A pointer to a view stays correct when the map gets larger.
    // Thus the engine can find a view one time and keep the pointer.

    std::unordered_map<std::string, TensorView> views;
};

// Makes one arena slot for each graph input and each node output.
// Each tensor gets its own slot. Slots are not used again yet.
// Initializers do not get a slot. Their views point to the data in graph.initializers.
// Thus the graph must stay in memory while you use the plan.
// graph is not const because over_tensor needs a Tensor&.
// Only float32 is supported. A graph input with a different dtype gives an error.
// Returns an error Status if a tensor has no shape, has a dynamic shape or is too large.
// If there is an error, out does not change.

Status build_memory_plan(Graph& graph, const TensorShapeMap& shapes, MemoryPlan& out);

}  // namespace onnxcc
