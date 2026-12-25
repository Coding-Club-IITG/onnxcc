#pragma once

#include "onnxcc/operators/op_registry.h"

namespace onnxcc {

// Registers every built-in operator.
// Throws std::logic_error if two built-ins share a name
void register_builtin_ops(OpRegistry& registry);

}  // namespace onnxcc
