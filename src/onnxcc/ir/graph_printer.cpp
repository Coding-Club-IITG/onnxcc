#include "onnxcc/ir/graph_printer.h"

#include <cstddef>
#include <exception>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "onnxcc/ir/datatype.h"
#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/node.h"
#include "onnxcc/ir/tensor.h"
#include "onnxcc/ir/tensor_shape.h"

namespace onnxcc {

namespace {

// Formats a comma-separated list of tensor names with their shapes and dtypes for the header block
void print_tensor_summary(const std::vector<Tensor>& tensors, std::ostream& out) {
    bool first = true;
    for (const Tensor& t : tensors) {
        if (!first) {
            out << ", ";
        }
        out << t.name;
        if (t.dtype != DataType::UNDEFINED) {
            out << " (" << dtype_name(t.dtype) << " " << t.shape.to_string() << ")";
        }
        first = false;
    }
}

// Computes the size in bytes of a tensor's data. If data is stored in memory,
// uses data.size(); otherwise computes from shape and dtype if defined.
// Returns std::nullopt for dynamic shapes or calculation overflows to distinguish from genuinely 0-byte tensors.
std::optional<std::size_t> get_tensor_byte_size(const Tensor& t) {
    if (!t.data.empty()) {
        return t.data.size();
    }
    if (t.dtype != DataType::UNDEFINED && !t.shape.is_dynamic()) {
        try {
            return t.shape.num_bytes(t.dtype);
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

// Escapes characters that are special inside Graphviz DOT double-quoted strings.
std::string escape_dot(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (ch == '\\' || ch == '"') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

std::string format_dot_tensor_label(const Tensor& t) {
    std::string label = escape_dot(t.name);
    if (t.dtype != DataType::UNDEFINED) {
        label += "\\n";
        label += dtype_name(t.dtype);
        label += ' ';
        label += escape_dot(t.shape.to_string());
    }
    return label;
}

}  // namespace

void print_graph(const Graph& graph, std::ostream& out) {
    // header block
    out << "graph: " << (graph.name.empty() ? "<unnamed>" : graph.name) << "\n";
    out << "ir_version: " << graph.ir_version << "\n";
    out << "opset: " << graph.opset_version << "\n";

    out << "inputs: ";
    if (graph.inputs.empty()) {
        out << "<none>";
    } else {
        print_tensor_summary(graph.inputs, out);
    }
    out << "\n";

    out << "outputs: ";
    if (graph.outputs.empty()) {
        out << "<none>";
    } else {
        print_tensor_summary(graph.outputs, out);
    }
    out << "\n";

    // nodes: [idx] op_type (name): in0, in1 -> out0
    out << "nodes (" << graph.nodes.size() << "):\n";
    std::size_t node_idx = 0;
    for (const Node& node : graph.nodes) {
        out << "[" << node_idx << "] " << node.op_type;
        if (!node.name.empty()) {
            out << " (" << node.name << ")";
        }
        out << ":";

        // empty name represents an absent optional input (node.h), skip to avoid phantom edges
        bool first_input = true;
        for (const std::string& input_name : node.inputs) {
            if (input_name.empty()) {
                continue;
            }
            if (!first_input) {
                out << ", ";
            } else {
                out << " ";
            }
            out << input_name;
            first_input = false;
        }

        out << " ->";

        bool first_output = true;
        for (const std::string& output_name : node.outputs) {
            if (output_name.empty()) {
                continue;
            }
            if (!first_output) {
                out << ", ";
            } else {
                out << " ";
            }
            out << output_name;
            first_output = false;
        }

        out << "\n";
        ++node_idx;
    }

    // initializers with dtype, shape, byte size and a total
    out << "initializers (" << graph.initializers.size() << "):\n";
    std::size_t total_bytes = 0;
    bool has_unknown_size = false;
    for (const Tensor& init : graph.initializers) {
        const auto maybe_bytes = get_tensor_byte_size(init);

        out << init.name << ": "
            << dtype_name(init.dtype) << " "
            << init.shape.to_string();

        if (maybe_bytes.has_value()) {
            total_bytes += *maybe_bytes;
            out << " (" << *maybe_bytes << " bytes)\n";
        } else {
            has_unknown_size = true;
            out << " (unknown)\n";
        }
    }
    out << "total initializer size: ";
    if (has_unknown_size) {
        out << "unknown\n";
    } else {
        out << total_bytes << " bytes\n";
    }
}

void print_dot(const Graph& graph, std::ostream& out) {
    const std::string graph_label = graph.name.empty() ? "<unnamed>" : graph.name;
    out << "digraph \"" << escape_dot(graph_label) << "\" {\n";
    out << "  rankdir=TB;\n";

    std::unordered_map<std::string, std::string> producer;

    for (std::size_t i = 0; i < graph.inputs.size(); ++i) {
        const Tensor& input = graph.inputs[i];
        const std::string id = "in_" + std::to_string(i);
        out << "  " << id << " [label=\"" << format_dot_tensor_label(input)
            << "\", shape=oval, style=filled, fillcolor=\"#e8f4fd\"];\n";
        producer.emplace(input.name, id);
    }

    for (std::size_t i = 0; i < graph.initializers.size(); ++i) {
        const Tensor& init = graph.initializers[i];
        const std::string id = "init_" + std::to_string(i);
        out << "  " << id << " [label=\"" << format_dot_tensor_label(init)
            << "\", shape=ellipse, style=\"filled,dashed\", fillcolor=\"#fff3cd\"];\n";
        producer.emplace(init.name, id);
    }

    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const Node& node = graph.nodes[i];
        const std::string id = "node_" + std::to_string(i);
        std::string label = escape_dot(node.op_type);
        if (!node.name.empty()) {
            label += "\\n(";
            label += escape_dot(node.name);
            label += ')';
        }
        out << "  " << id << " [label=\"" << label << "\", shape=box];\n";

        for (const std::string& output_name : node.outputs) {
            if (!output_name.empty()) {
                producer.emplace(output_name, id);
            }
        }
    }

    for (std::size_t i = 0; i < graph.outputs.size(); ++i) {
        const Tensor& output = graph.outputs[i];
        const std::string id = "out_" + std::to_string(i);
        out << "  " << id << " [label=\"" << format_dot_tensor_label(output)
            << "\", shape=doublecircle, style=filled, fillcolor=\"#e8f8e8\"];\n";
    }

    std::size_t missing_idx = 0;
    auto resolve_producer = [&](const std::string& tensor_name) -> std::string {
        const auto it = producer.find(tensor_name);
        if (it != producer.end()) {
            return it->second;
        }
        // Keep partial/hand-built graphs renderable even if a referenced tensor has no producer node.
        const std::string id = "missing_" + std::to_string(missing_idx++);
        out << "  " << id << " [label=\"" << escape_dot(tensor_name)
            << "\", shape=oval, style=dotted];\n";
        producer.emplace(tensor_name, id);
        return id;
    };

    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const Node& node = graph.nodes[i];
        const std::string consumer_id = "node_" + std::to_string(i);
        for (const std::string& input_name : node.inputs) {
            if (input_name.empty()) {
                continue;
            }
            const std::string producer_id = resolve_producer(input_name);
            out << "  " << producer_id << " -> " << consumer_id
                << " [label=\"" << escape_dot(input_name) << "\"];\n";
        }
    }

    for (std::size_t i = 0; i < graph.outputs.size(); ++i) {
        const std::string& output_name = graph.outputs[i].name;
        if (output_name.empty()) {
            continue;
        }
        const std::string producer_id = resolve_producer(output_name);
        out << "  " << producer_id << " -> out_" << i
            << " [label=\"" << escape_dot(output_name) << "\"];\n";
    }

    out << "}\n";
}

void print_shapes(const Graph& graph, std::ostream& out) {
    std::vector<const Tensor*> tensors;
    std::unordered_set<std::string_view> seen;

    auto collect = [&](const std::vector<Tensor>& list) {
        for (const Tensor& t : list) {
            if (!t.name.empty() && seen.insert(t.name).second) {
                tensors.push_back(&t);
            }
        }
    };

    collect(graph.inputs);
    collect(graph.initializers);
    collect(graph.value_info);
    collect(graph.outputs);

    out << "shapes (" << tensors.size() << "):\n";
    for (const Tensor* t : tensors) {
        if (t->dtype == DataType::UNDEFINED && t->shape.dims.empty()) {
            out << t->name << ": unknown\n";
        } else {
            out << t->name << ": " << dtype_name(t->dtype) << " " << t->shape.to_string() << "\n";
        }
    }
}

}  // namespace onnxcc
