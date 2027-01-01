#pragma once

#include "onnxcc/operators/op_compiler.h"
#include <memory>

namespace onnxcc {
    // Maxpool: 2D float32
    std::unique_ptr<OpCompiler> make_maxpool_compiler();
}
