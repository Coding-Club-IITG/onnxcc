#include "onnxcc/memory/memory_plan.h"

#include <cassert>
#include <cstddef>
#include <format>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnxcc/ir/datatype.h"

namespace onnxcc {
namespace {

// The arena buffer and each allocate() start on a multiple of 64.
constexpr std::size_t kSlotAlign = 64;

// Adds one tensor to the slot list. Returns an error if the shape is missing, dynamic or too large.

Status add_slot(const std::string& name, const TensorShapeMap& shapes, std::vector<TensorSlot>& slots) {
    const auto it = shapes.find(name);
    if (it == shapes.end()) {
        return Status::error(std::format("tensor '{}' has no shape", name));
    }
    const TensorShape& shape = it->second;

    // A dynamic dimension has no size, so the tensor cannot get a slot. Dynamic batch is not supported yet.
    if (shape.is_dynamic()) {
        return Status::error(std::format("tensor '{}' has a dynamic shape {}", name, shape.to_string()));
    }

    // num_bytes throws on overflow. A shape that large comes from a bad model, so give a Status.
    std::size_t bytes = 0;
    try {
        bytes = shape.num_bytes(DataType::FLOAT32);
    } catch (const std::overflow_error&) {
        return Status::error(std::format("tensor '{}' with shape {} is too large", name, shape.to_string()));
    }

    slots.push_back(TensorSlot{name, shape, bytes, 0});
    return Status::ok_value();
}

// Stage 1: makes the list of tensors that need arena memory, in a fixed order.
// Initializers, empty names and names that are already in the list are skipped.

Status collect_slots(const Graph& graph, const TensorShapeMap& shapes, std::vector<TensorSlot>& slots) {
    // Initializer names go in first, so an initializer never gets a slot.
    std::unordered_set<std::string> seen;
    for (const Tensor& init : graph.initializers) {
        seen.insert(init.name);
    }

    for (const Tensor& input : graph.inputs) {
        // insert().second is false if the name is already in the set.
        if (!seen.insert(input.name).second) {
            continue;
        }
        // The kernels read float32 only.
        if (input.dtype != DataType::FLOAT32) {
            return Status::error(std::format("graph input '{}' has dtype {}, only float32 is supported",
                                             input.name, dtype_name(input.dtype)));
        }
        if (const Status s = add_slot(input.name, shapes, slots); !s.ok()) {
            return s;
        }
    }

    for (const Node& node : graph.nodes) {
        for (const std::string& name : node.outputs) {
            // An empty name is an optional output that the model does not use.
            if (name.empty() || !seen.insert(name).second) {
                continue;
            }
            // The shape map has no dtype. Node outputs are float32 for now.
            if (const Status s = add_slot(name, shapes, slots); !s.ok()) {
                return s;
            }
        }
    }
    return Status::ok_value();
}

// Stage 2: gives each slot its offset. Each tensor gets its own slot (no reuse yet).
// Only this function changes when slots are used again in a later phase.
// Sets total to the arena size. Returns an error if the total does not fit in a size_t.

Status assign_offsets_no_reuse(std::vector<TensorSlot>& slots, std::size_t& total) {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t offset = 0;
    for (TensorSlot& slot : slots) {
        slot.offset = offset;

        // Round the size up to a multiple of 64, so the next slot starts on a multiple of 64.
        if (slot.bytes > kMax - (kSlotAlign - 1)) {
            return Status::error(std::format("tensor '{}' is too large", slot.name));
        }
        const std::size_t rounded = (slot.bytes + kSlotAlign - 1) / kSlotAlign * kSlotAlign;

        if (rounded > kMax - offset) {
            return Status::error("the tensors of the graph are too large for one arena");
        }
        offset += rounded;
    }
    total = offset;
    return Status::ok_value();
}

}  // anonymous namespace

Status build_memory_plan(Graph& graph, const TensorShapeMap& shapes, MemoryPlan& out) {
    std::vector<TensorSlot> slots;
    if (const Status s = collect_slots(graph, shapes, slots); !s.ok()) {
        return s;
    }

    std::size_t total = 0;
    if (const Status s = assign_offsets_no_reuse(slots, total); !s.ok()) {
        return s;
    }

    // Stage 3: allocate the arena one time at the exact total, then make the views.
    // A total that fits in a size_t can still be too large for the machine. Then the arena
    // constructor throws std::bad_alloc, so give a Status.
    MemoryArena arena(0);
    try {
        arena = MemoryArena(total);
    } catch (const std::bad_alloc&) {
        return Status::error(std::format("cannot allocate an arena of {} bytes", total));
    }

    // If all tensors have 0 bytes, the arena has no buffer. Then the views get a null pointer,
    // which is correct because a view with 0 bytes is never read.
    std::byte* base = nullptr;
    if (total > 0) {
        base = static_cast<std::byte*>(arena.allocate(total));
        // The arena size is at least total and this is the first allocation, so it cannot fail.
        assert(base != nullptr && "arena too small for the planned total");
    }

    std::unordered_map<std::string, TensorView> views;
    for (const TensorSlot& slot : slots) {
        views.emplace(slot.name, TensorView(base + slot.offset, slot.bytes, slot.shape, DataType::FLOAT32));
    }

    // Initializers are viewed in place. Their bytes stay in graph.initializers.
    for (Tensor& init : graph.initializers) {
        views.emplace(init.name, TensorView::over_tensor(init));
    }

    // Moving the arena keeps the same buffer, so the views still point to the correct memory.
    MemoryPlan plan;
    plan.arena = std::move(arena);
    plan.slots = std::move(slots);
    plan.views = std::move(views);
    out = std::move(plan);
    return Status::ok_value();
}

}  // namespace onnxcc
