#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <stdexcept>
#include <climits>

#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>

#include "onnxcc/ir/datatype.h"

#include "golden_loader.h"

namespace {

const google::protobuf::Value* find_field(const google::protobuf::Struct& obj, const std::string& key, google::protobuf::Value::KindCase expected_kind) {
    const auto& fields = obj.fields();
    const auto it = fields.find(key);
    if(it == fields.end() || it->second.kind_case() != expected_kind) {
        return nullptr;
    }
    return &it->second;
}

}

onnxcc::Status load_golden(const std::filesystem::path& dir, std::string_view model_name, GoldenData& out) {
    // open expected_{model_name}.json
    const std::filesystem::path json_path = dir / std::format("expected_{}.json", model_name);
    std::ifstream json_file(json_path);
    if(!json_file.is_open()) {
        return onnxcc::Status::error(std::format("failed to open golden metadata file: {}", json_path.string()));
    }
    
    // read into string and parse into protobuf Struct
    const std::string json_text((std::istreambuf_iterator<char>(json_file)), std::istreambuf_iterator<char>());
    if(json_file.bad()) {
        return onnxcc::Status::error(std::format("failed to read golden metadata file: {}", json_path.string()));
    }
    google::protobuf::Struct root;
    const absl::Status parse_status = google::protobuf::util::JsonStringToMessage(json_text, &root);
    if(!parse_status.ok()) {
        return onnxcc::Status::error(std::format("failed to parse {}: {}", json_path.string(), parse_status.message()));
    }
    
    // validate "outputs" is a 1-element list of objects
    const google::protobuf::Value* outputs_val = find_field(root, "outputs", google::protobuf::Value::kListValue);
    if(outputs_val == nullptr) {
        return onnxcc::Status::error(std::format("{}: missing or invalid 'outputs' list",json_path.string()));
    }
    const auto& outputs_list = outputs_val->list_value().values();
    if(outputs_list.size() != 1) {
        return onnxcc::Status::error(std::format("{}: expected 1 entry in 'outputs', got {}",json_path.string(), outputs_list.size()));
    }
    if (outputs_list.Get(0).kind_case() != google::protobuf::Value::kStructValue) {
        return onnxcc::Status::error(std::format("{}: 'outputs[0]' must be a JSON object", json_path.string()));
    }
    const google::protobuf::Struct& entry = outputs_list.Get(0).struct_value();

    // Read dtype, file, and shape
    const google::protobuf::Value* dtype_val =
        find_field(entry, "dtype", google::protobuf::Value::kStringValue);
    if (dtype_val == nullptr) {
        return onnxcc::Status::error(std::format("{}: missing or invalid 'dtype' string", json_path.string()));
    }
    if (dtype_val->string_value() != "float32") {
        return onnxcc::Status::error(std::format("{}: unsupported dtype '{}' (only float32 is supported)", json_path.string(), dtype_val->string_value()));
    }
    const google::protobuf::Value* file_val = find_field(entry, "file", google::protobuf::Value::kStringValue);
    if (file_val == nullptr || file_val->string_value().empty()) {
        return onnxcc::Status::error(std::format("{}: missing or invalid 'file' string", json_path.string()));
    }
    const google::protobuf::Value* shape_val = find_field(entry, "shape", google::protobuf::Value::kListValue);
    if (shape_val == nullptr) {
        return onnxcc::Status::error(std::format("{}: missing or invalid 'shape' list", json_path.string()));
    }
    std::vector<int64_t> dims;
    dims.reserve(static_cast<std::size_t>(shape_val->list_value().values_size()));
    for (const auto& dim_val : shape_val->list_value().values()) {
        if (dim_val.kind_case() != google::protobuf::Value::kNumberValue) {
            return onnxcc::Status::error(std::format("{}: non-numeric dimension in 'shape'", json_path.string()));
        }
        const double raw_dim = dim_val.number_value();
        if (!std::isfinite(raw_dim) || raw_dim < 0.0 || std::floor(raw_dim) != raw_dim || raw_dim >= static_cast<double>(LLONG_MAX)) {
            return onnxcc::Status::error(std::format("{}: invalid dimension {} in 'shape'", json_path.string(), raw_dim));
        }
        dims.push_back(static_cast<int64_t>(raw_dim));
    }
    onnxcc::TensorShape shape(std::move(dims));

    // Check .bin exists and get its byte size
    const std::filesystem::path bin_path = dir / file_val->string_value();
    std::error_code ec;
    const std::uintmax_t actual_bytes = std::filesystem::file_size(bin_path, ec);
    if (ec) {
        return onnxcc::Status::error(std::format("failed to stat golden binary {}: {}", bin_path.string(), ec.message()));
    }

    // compare .bin byte size against shape
    std::size_t expected_bytes;
    try {
        expected_bytes = shape.num_bytes(onnxcc::DataType::FLOAT32);
    } catch (const std::overflow_error&) {
        return onnxcc::Status::error(std::format("{}: shape in 'outputs[0]' is too large", json_path.string()));
    }
    if (actual_bytes != expected_bytes) {
        return onnxcc::Status::error(std::format("{}: size mismatch, expected {} bytes, got {} bytes", bin_path.string(), expected_bytes, actual_bytes));
    }
    // read bytes into a local GoldenData, then move into out
    std::ifstream bin_file(bin_path, std::ios::binary);
    if (!bin_file.is_open()) {
        return onnxcc::Status::error(std::format("failed to open golden binary: {}", bin_path.string()));
    }
    GoldenData loaded;
    loaded.shape = std::move(shape);
    loaded.values.resize(expected_bytes / sizeof(float));
    if (expected_bytes > 0) {
        bin_file.read(reinterpret_cast<char*>(loaded.values.data()), static_cast<std::streamsize>(expected_bytes));
        if (!bin_file || static_cast<std::size_t>(bin_file.gcount()) != expected_bytes) {
            return onnxcc::Status::error(std::format("failed to read {} bytes from {}", expected_bytes, bin_path.string()));
        }
    }
    out = std::move(loaded);
    return onnxcc::Status::ok_value();
}
