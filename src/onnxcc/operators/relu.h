#pragma once 

#include <memory> // For std::unique_ptr
#include "onnxcc/operators/op_compiler.h" 

namespace onnxcc{

    // Creates the compiler for Relu operator.
    std::unique_ptr<OpCompiler> make_relu_compiler();

} // namespace onnxcc