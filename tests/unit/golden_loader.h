#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor_shape.h"

struct GoldenData {
    std::vector<float> values;
    onnxcc::TensorShape shape;
};

onnxcc::Status load_golden(const std::filesystem::path& dir, std::string_view model_name, GoldenData& out);