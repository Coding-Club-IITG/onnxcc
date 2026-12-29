#include "test_graph_builder.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace onnxcc {

namespace {

Tensor make_tensor(std::string name, DataType dtype, std::vector<std::int64_t> dims) {
    Tensor tensor;
    tensor.name = std::move(name);
    tensor.dtype = dtype;
    tensor.shape = TensorShape{std::move(dims)};
    return tensor;
}

}  // namespace

TestGraphBuilder& TestGraphBuilder::add_input(std::string name, DataType dtype,
                                              std::vector<std::int64_t> dims) {
    graph_.inputs.push_back(make_tensor(std::move(name), dtype, std::move(dims)));
    return *this;
}

TestGraphBuilder& TestGraphBuilder::add_output(std::string name, DataType dtype,
                                               std::vector<std::int64_t> dims) {
    graph_.outputs.push_back(make_tensor(std::move(name), dtype, std::move(dims)));
    return *this;
}

// Initializer without values, filled with zeros
TestGraphBuilder& TestGraphBuilder::add_initializer(std::string name, DataType dtype,
                                                    std::vector<std::int64_t> dims) {
    Tensor tensor = make_tensor(std::move(name), dtype, std::move(dims));
    tensor.data.resize(tensor.shape.num_bytes(dtype));
    tensor.is_initializer = true;
    graph_.initializers.push_back(std::move(tensor));
    return *this;
}

template <typename T>
TestGraphBuilder& TestGraphBuilder::add_initializer(std::string name,
                                                    std::vector<std::int64_t> dims,
                                                    const std::vector<T>& values) {
    constexpr DataType dtype = std::is_same_v<T, float> ? DataType::FLOAT32 : DataType::INT64;
    Tensor tensor = make_tensor(std::move(name), dtype, std::move(dims));

    // Number of values must match the shape
    if (values.size() != tensor.shape.num_elements()) {
        throw std::invalid_argument("initializer '" + tensor.name + "' has " +
                                    std::to_string(values.size()) + " values but shape " +
                                    tensor.shape.to_string());
    }

    // Copy the values as raw bytes
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    tensor.data.assign(bytes, bytes + values.size() * sizeof(T));
    tensor.is_initializer = true;
    graph_.initializers.push_back(std::move(tensor));
    return *this;
}

// Only float and int64 are supported
template TestGraphBuilder& TestGraphBuilder::add_initializer<float>(
    std::string, std::vector<std::int64_t>, const std::vector<float>&);
template TestGraphBuilder& TestGraphBuilder::add_initializer<std::int64_t>(
    std::string, std::vector<std::int64_t>, const std::vector<std::int64_t>&);

TestGraphBuilder& TestGraphBuilder::add_node(std::string op_type, std::vector<std::string> inputs,
                                             std::vector<std::string> outputs, std::string name,
                                             std::unordered_map<std::string, Attribute> attributes) {
    Node node;
    node.name = std::move(name);  // if empty, build() names it
    node.op_type = std::move(op_type);
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    node.attributes = std::move(attributes);

    graph_.nodes.push_back(std::move(node));
    return *this;
}

Graph TestGraphBuilder::build() {
    // Collect the given names first, so a generated name never takes one a later node has
    std::unordered_set<std::string> used_names;
    for (const Node& node : graph_.nodes) {
        if (!node.name.empty()) {
            used_names.insert(node.name);
        }
    }

    for (std::size_t i = 0; i < graph_.nodes.size(); ++i) {
        Node& node = graph_.nodes[i];
        if (!node.name.empty()) {
            continue;
        }
        const std::string base = node.op_type + "_" + std::to_string(i);
        std::string name = base;
        for (int attempt = 1; used_names.contains(name); ++attempt) {
            name = base + "_" + std::to_string(attempt);
        }
        used_names.insert(name);
        node.name = std::move(name);
    }

    return std::exchange(graph_, {});
}

}  // namespace onnxcc
