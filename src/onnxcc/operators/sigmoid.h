#pragma once 

#include <memory> // For std::unique_ptr
#include "onnxcc/operators/op_compiler.h" 

namespace onnxcc{

    // Creates the compiler for Sigmoid operator.
    std::unique_ptr<OpCompiler> make_sigmoid_compiler();

} // namespace onnxcc