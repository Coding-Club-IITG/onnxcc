#include "onnxcc/parser/parser.h"
#include "onnxcc/parser/parser_internal.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include <google/protobuf/message_lite.h>
#include <onnx/onnx_pb.h>

#include "onnxcc/ir/attribute.h"
#include "onnxcc/ir/datatype.h"
#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/node.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor.h"
#include "onnxcc/ir/tensor_shape.h"

namespace onnxcc::parser {

// Verify at startup that the runtime protobuf library matches
// the headers we compiled against. This is a no-op if versions match,
// and aborts with a clear message if they don't.
// ShutdownProtobufLibrary() is intentionally called here via atexit
// rather than a destructor to avoid ordering issues with static objects.
namespace {

void shutdown_protobuf() {
    google::protobuf::ShutdownProtobufLibrary();
}

// Runs before main via static initialisation
const bool kProtobufInit = []() {
    GOOGLE_PROTOBUF_VERIFY_VERSION;
    std::atexit(shutdown_protobuf);
    return true;
}();

} // namespace

// ── parse_file ──

// The one place that decides whether a path can be read as a model. The CLI calls this too,
// so both report a bad path in the same words.
Status check_model_file(std::string_view path) {
    // non-throwing overloads, so an unreadable parent dir reports instead of aborting
    std::error_code ec;
    const std::filesystem::path p{std::string(path)};
    if (!std::filesystem::exists(p, ec) || ec) {
        return Status::error(std::format("model file '{}' does not exist", path));
    }
    // exists() is also true for dirs, devices and fifos (named pipes, where a read waits
    // for whoever writes), so a fifo would hang the parser instead of failing. A directory
    // also opens fine with ifstream on Linux and only throws on read
    if (!std::filesystem::is_regular_file(p, ec) || ec) {
        return Status::error(std::format("'{}' is not a regular file", path));
    }
    return Status::ok_value();
}

Status parse_file(std::string_view path, Graph& out, std::vector<std::string>* warnings) {
    if (const Status path_status = check_model_file(path); !path_status.ok()) {
        return path_status;
    }
    // Open in binary mode — ONNX files are binary protobuf
    std::ifstream file{std::string(path), std::ios::binary};
    if (!file.is_open()) {
        return Status::error(std::format("cannot open model file '{}'", path));
    }

    // Read entire file into memory
    std::vector<char> buffer{
        std::istreambuf_iterator<char>{file},
        std::istreambuf_iterator<char>{}
    };

    if (!file.good() && !file.eof()) {
        return Status::error(std::format("failed to read model file '{}'", path));
    }

    return parse_bytes(
        std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(buffer.data()),
            buffer.size()
        },
        out,
        warnings
    ).with_context(std::format("model file '{}'", path));
}

// ── parse_bytes ──

Status parse_bytes(std::span<const std::byte> bytes, Graph& out, std::vector<std::string>* warnings) {
    // An empty span is not a valid ONNX model
    if (bytes.empty()) {
        return Status::error("model is empty (zero bytes)");
    }

    if (const Status size_status = internal::check_model_size(bytes.size()); !size_status.ok()) {
        return size_status;
    }

    onnx::ModelProto model;
    const bool ok = model.ParseFromArray(
        bytes.data(),
        static_cast<int>(bytes.size())
    );
    if (!ok) {
        return Status::error("failed to parse bytes as a valid ONNX model");
    }

    return internal::model_to_graph(model, out, warnings);
}

} 


// ── internal: model_to_graph ──

namespace onnxcc::parser::internal {

namespace {

// Maps an ONNX TensorProto::DataType integer code to our DataType enum.
// Returns DataType::UNDEFINED for any code we do not support.
DataType map_dtype(int onnx_code) {
    switch (onnx_code) {
        case 1:  return DataType::FLOAT32;
        case 6:  return DataType::INT32;
        case 7:  return DataType::INT64;
        case 9:  return DataType::BOOL;
        case 11: return DataType::FLOAT64;
        default: return DataType::UNDEFINED;
    }
}

// Converts an ONNX TensorShapeProto to our TensorShape.
// Unknown/dynamic dimensions are mapped to -1 as documented in tensor_shape.h.
TensorShape map_shape(const onnx::TensorShapeProto& proto) {
    TensorShape shape;
    for (const auto& dim : proto.dim()) {
        shape.dims.push_back(
            dim.has_dim_value() ? dim.dim_value() : -1
        );
    }
    return shape;
}

// Copies a typed protobuf field (float_data, int32_data, ...) into raw bytes.
// Assumes a little-endian host, like ONNX raw_data.
template <typename T>
void copy_bytes(const google::protobuf::RepeatedField<T>& src, std::vector<std::uint8_t>& dst) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(src.data());
    dst.assign(p, p + src.size() * sizeof(T));
}

// Converts an ONNX TensorProto (initializer/weight) to our Tensor.
Status map_initializer(const onnx::TensorProto& proto, Tensor& out) {
    out.name  = proto.name();

    if (proto.data_location() == onnx::TensorProto::EXTERNAL) {
        std::string location = "<unknown>";
        for (const auto& entry : proto.external_data()) {
            if (entry.key() == "location" && !entry.value().empty()) {
                location = entry.value();
                break;
            }
        }
        return Status::error(std::format(
            "initializer '{}' stores weights in external file '{}', "
            "and external data is not supported yet",
            proto.name(), location
        ));
    }

    out.dtype = map_dtype(proto.data_type());

    if (out.dtype == DataType::UNDEFINED) {
        return Status::error(std::format(
            "initializer '{}' uses unsupported dtype code {}",
            proto.name(), proto.data_type()
        ));
    }

    for (const std::int64_t d : proto.dims()) {
        out.shape.dims.push_back(d);
    }

    // ONNX stores initializer data either as raw_data or in a typed field
    // (float_data, int32_data, ...). onnx.helper.make_tensor writes typed fields unless raw=True.
    if (proto.has_raw_data()) {
        const std::string& raw = proto.raw_data();
        out.data.assign(
            reinterpret_cast<const std::uint8_t*>(raw.data()),
            reinterpret_cast<const std::uint8_t*>(raw.data()) + raw.size()
        );
    } else if (out.dtype == DataType::FLOAT32 && proto.float_data_size() > 0) {
        copy_bytes(proto.float_data(), out.data);
    } else if (out.dtype == DataType::INT32 && proto.int32_data_size() > 0) {
        copy_bytes(proto.int32_data(), out.data);
    } else if (out.dtype == DataType::INT64 && proto.int64_data_size() > 0) {
        copy_bytes(proto.int64_data(), out.data);
    } else if (out.dtype == DataType::FLOAT64 && proto.double_data_size() > 0) {
        copy_bytes(proto.double_data(), out.data);
    } else if (out.dtype == DataType::BOOL && proto.int32_data_size() > 0) {
        // ONNX stores bool in int32_data, one int per element
        for (const int v : proto.int32_data()) out.data.push_back(v ? 1 : 0);
    }

    // The data must match the shape, otherwise later code reads out of bounds
    // num_bytes throws on a dynamic shape, so reject that first.
    if (out.shape.is_dynamic()) {
        return Status::error(std::format("initializer '{}' has a dynamic shape", proto.name()));
    }
    std::size_t expected = 0;
    try {
        expected = out.shape.num_bytes(out.dtype);
    } catch (const std::overflow_error&) {
        return Status::error(std::format("initializer '{}' has a shape too large", proto.name()));
    }
    if (out.data.size() != expected) {
        return Status::error(std::format(
            "initializer '{}' has {} bytes of data but its shape needs {}",
            proto.name(), out.data.size(), expected
        ));
    }

    out.is_initializer = true;
    return Status::ok_value();
}

// Converts an ONNX ValueInfoProto (input, output, or value_info entry to our Tensor.
// Only shape and dtype are filled ,no data.
Tensor map_value_info(const onnx::ValueInfoProto& proto) {
    Tensor t;
    t.name = proto.name();

    if (proto.type().has_tensor_type()) {
        const auto& tt = proto.type().tensor_type();
        t.dtype = map_dtype(tt.elem_type());
        if (tt.has_shape()) {
            t.shape = map_shape(tt.shape());
        }
    }

    return t;
}

// Converts an ONNX AttributeProto to our Attribute variant.
// Unsupported types return an error so that no data is dropped silently.
Status map_attribute(const onnx::AttributeProto& proto, Attribute& out) {
    switch (proto.type()) {
        case onnx::AttributeProto::INT:
            out = Attribute{proto.i()};
            return Status::ok_value();
        case onnx::AttributeProto::FLOAT:
            out = Attribute{proto.f()};
            return Status::ok_value();
        case onnx::AttributeProto::STRING:
            out = Attribute{proto.s()};
            return Status::ok_value();
        case onnx::AttributeProto::INTS:
            out = Attribute{std::vector<std::int64_t>{
                proto.ints().begin(), proto.ints().end()
            }};
            return Status::ok_value();
        case onnx::AttributeProto::FLOATS:
            out = Attribute{std::vector<float>{
                proto.floats().begin(), proto.floats().end()
            }};
            return Status::ok_value();
        case onnx::AttributeProto::TENSOR: {
            // Constant nodes keep their value here
            Tensor t;
            Status s = map_initializer(proto.t(), t);
            if (!s.ok()) return s;
            t.is_initializer = false;  // a constant attribute, not a graph initializer
            out = Attribute{std::move(t)};
            return Status::ok_value();
        }
        default:
            // GRAPH, SPARSE_TENSOR etc. are not supported yet
            return Status::error(std::format(
                "attribute '{}' has unsupported type {}",
                proto.name(), static_cast<int>(proto.type())
            ));
    }
}

// Name for a node the ONNX file left unnamed: "<op_type>_<index>", e.g. "Relu_3".
// node.h guarantees the name is non-empty and diagnostics rely on it being unique, so if
// a real node already has that name a counter is added until the name is free.
// used_names holds every name in the graph, and receives the one chosen here.
std::string make_unnamed_node_name(const std::string& op_type, int index,
                                   std::unordered_set<std::string>& used_names) {
    const std::string base = std::format("{}_{}", op_type, index);
    std::string name = base;
    for (int attempt = 1; used_names.contains(name); ++attempt) {
        name = std::format("{}_{}", base, attempt);
    }
    used_names.insert(name);
    return name;
}

// Converts an ONNX NodeProto to our Node.
// Auto-generates a name if the ONNX file omits it, node.h guarantees
// the name field is always non-empty.
Status map_node(const onnx::NodeProto& proto, int index,
                std::unordered_set<std::string>& used_names, Node& node) {
    node.op_type = proto.op_type();
    node.name    = proto.name().empty()
                       ? make_unnamed_node_name(node.op_type, index, used_names)
                       : proto.name();

    for (const auto& in  : proto.input())  node.inputs.push_back(in);
    for (const auto& out : proto.output()) node.outputs.push_back(out);

    // Map each attribute; an unsupported type is an error, not silently dropped
    for (const auto& attr_proto : proto.attribute()) {
        Attribute attr;
        Status s = map_attribute(attr_proto, attr);
        if (!s.ok()) {
            return s.with_context(std::format("node '{}' ({})", node.name, node.op_type));
        }
        node.attributes.emplace(attr_proto.name(), std::move(attr));
    }

    return Status::ok_value();
}

} 

// ── check_model_size ──

// ParseFromArray takes an int, so a bigger buffer would be cut or wrap to a negative size.
// Protobuf cannot parse a message over 2 GiB anyway, such models keep their weights in
// external data files, which are not supported yet
Status check_model_size(std::size_t bytes) {
    if (bytes > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return Status::error(std::format(
            "model is too large ({} bytes): protobuf cannot parse more than 2 GiB at once, "
            "models with external data files are not supported yet",
            bytes
        ));
    }
    return Status::ok_value();
}

// ── model_to_graph ──

namespace {

// The opset range onnxcc is tested against. Outside it a model may still work, so it only warns.
constexpr std::int64_t kMinTestedOpset = 13;
constexpr std::int64_t kMaxTestedOpset = 21;

}  // namespace

Status model_to_graph(const onnx::ModelProto& model, Graph& out, std::vector<std::string>* warnings) {
    // The parser never prints. Findings that do not stop the parse go back to the caller,
    // which decides where they are shown (the CLI writes them to stderr)
    const auto warn = [warnings](std::string message) {
        if (warnings != nullptr) {
            warnings->push_back(std::move(message));
        }
    };

    if (!model.has_graph()) {
        return Status::error("ONNX model has no graph");
    }

    // Everything is built in this local graph and moved into out at the end, so a parse
    // that fails partway leaves the caller's graph exactly as it was
    Graph result;

    // A missing ir_version reads as 0, which is not a valid ONNX model
    if (model.ir_version() <= 0) {
        return Status::error("model has no ir_version (missing or 0), this is not a valid ONNX model");
    }
    result.ir_version = model.ir_version();
    // Unknown protobuf fields are ignored safely, and real problems fail later with
    // precise errors, so a newer ir_version is only a warning
    if (model.ir_version() > static_cast<std::int64_t>(onnx::IR_VERSION)) {
        warn(std::format("model ir_version {} is newer than {}, the version this onnxcc was built against",
                         model.ir_version(), static_cast<std::int64_t>(onnx::IR_VERSION)));
    }

    // Read the opset version from the empty-string domain (the standard
    // ONNX domain). Do NOT use opset_import(0),index order is not
    // guaranteed. Both "" and "ai.onnx" refer to the standard domain.
    bool found_opset = false;
    for (const auto& opset : model.opset_import()) {
        if (opset.domain().empty() || opset.domain() == "ai.onnx") {
            result.opset_version = opset.version();
            found_opset = true;
            break;
        }
    }
    // Without a default-domain opset the version would stay 0, which does not exist
    if (!found_opset) {
        return Status::error("model has no opset for the default ONNX domain");
    }
    // Only some operators changed meaning at opset 13, so an older model is not rejected here.
    // Each operator's validate step rejects what it cannot handle
    if (result.opset_version < kMinTestedOpset || result.opset_version > kMaxTestedOpset) {
        warn(std::format("model uses opset {}; onnxcc is tested with {}-{}",
                         result.opset_version, kMinTestedOpset, kMaxTestedOpset));
    }

    const onnx::GraphProto& graph = model.graph();
    result.name = graph.name();

    // Older exporters (ir_version < 4) list every weight in graph.input as well as in
    // graph.initializer. A name that is an initializer is a constant, not something the
    // caller supplies at run time, so it is kept only in Graph::initializers.
    std::unordered_set<std::string> initializer_names;
    for (const auto& init : graph.initializer()) initializer_names.insert(init.name());

    for (const auto& vi : graph.input()) {
        if (initializer_names.contains(vi.name())) continue;
        result.inputs.push_back(map_value_info(vi));
    }
    for (const auto& vi   : graph.output())     result.outputs.push_back(map_value_info(vi));
    for (const auto& vi   : graph.value_info()) result.value_info.push_back(map_value_info(vi));

    for (const auto& init : graph.initializer()) {
        Tensor t;
        Status s = map_initializer(init, t);
        if (!s.ok()) return s;
        result.initializers.push_back(std::move(t));
    }

    // Collect the real names first, so a generated name never takes one a later node already has
    std::unordered_set<std::string> used_names;
    for (const auto& node_proto : graph.node()) {
        if (!node_proto.name().empty()) {
            used_names.insert(node_proto.name());
        }
    }

    int index = 0;
    for (const auto& node_proto : graph.node()) {
        Node node;
        Status s = map_node(node_proto, index++, used_names, node);
        if (!s.ok()) return s;
        result.nodes.push_back(std::move(node));
    }

    out = std::move(result);
    return Status::ok_value();
}

}
