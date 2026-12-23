#include "test_graph_builder.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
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

//intializer without values; illed with zeroes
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

    //checks whether number of elements in values equal the number required from the dimension
    if (values.size() != tensor.shape.num_elements()) {
        throw std::invalid_argument("initializer '" + tensor.name + "' has " +
                                    std::to_string(values.size()) + " values but shape " +
                                    tensor.shape.to_string());
    }

    //since opset 5 onnx includes the reshape as input instead of attribute (present in attribute for earlier opset versions)
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    tensor.data.assign(bytes, bytes + values.size() * sizeof(T));
    tensor.is_initializer = true;
    graph_.initializers.push_back(std::move(tensor));
    return *this;
}

// The only two value types supported. The dtype choice above relies on this list
template TestGraphBuilder& TestGraphBuilder::add_initializer<float>(
    std::string, std::vector<std::int64_t>, const std::vector<float>&);
template TestGraphBuilder& TestGraphBuilder::add_initializer<std::int64_t>(
    std::string, std::vector<std::int64_t>, const std::vector<std::int64_t>&);

TestGraphBuilder& TestGraphBuilder::add_node(std::string op_type, std::vector<std::string> inputs,
                                             std::vector<std::string> outputs, std::string name,
                                             std::unordered_map<std::string, Attribute> attributes) {
    Node node;
    
    node.name = name.empty() ? op_type + "_" + std::to_string(graph_.nodes.size()) : std::move(name);
    node.op_type = std::move(op_type);
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    node.attributes = std::move(attributes);

    graph_.nodes.push_back(std::move(node));
    return *this;
}

Graph TestGraphBuilder::build() {
    return std::move(graph_);
}

}  // namespace onnxcc
