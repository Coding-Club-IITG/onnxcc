#pragma once

#include <memory>

#include "onnxcc/operators/op_compiler.h"

namespace onnxcc {
    // MatMul: 2D float32, [M,K] X [K,N] -> [M,N].
    std::unique_ptr<OpCompiler> make_matmul_compiler();
} // namespace onnxcc