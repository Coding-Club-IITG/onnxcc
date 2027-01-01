#pragma once

#include "onnxcc/operators/op_compiler.h"

namespace onnxcc {

    // compiler for Reshape operator.
    std::unique_ptr<OpCompiler> make_reshape_compiler();

} // namespace onnxcc