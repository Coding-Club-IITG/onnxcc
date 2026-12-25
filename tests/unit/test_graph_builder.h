#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxcc/ir/attribute.h"
#include "onnxcc/ir/datatype.h"
#include "onnxcc/ir/graph.h"

namespace onnxcc {

// Builds a Graph by hand, so tests don't need .onnx files.
//
//   Graph g = TestGraphBuilder()
//                 .add_input("x", DataType::FLOAT32, {1, 4})
//                 .add_initializer("w", DataType::FLOAT32, {4, 2})
//                 .add_node("MatMul", {"x", "w"}, {"h"})
//                 .add_node("Relu", {"h"}, {"y"})
//                 .add_output("y", DataType::FLOAT32, {1, 2})
//                 .build();
//
// Does not validate, so tests can build broken graphs on purpose.
class TestGraphBuilder {
public:
    // Use -1 for a dynamic dim
    TestGraphBuilder& add_input(std::string name, DataType dtype, std::vector<std::int64_t> dims);
    TestGraphBuilder& add_output(std::string name, DataType dtype, std::vector<std::int64_t> dims);

    // Zero-filled. dims must not be dynamic
    TestGraphBuilder& add_initializer(std::string name, DataType dtype, std::vector<std::int64_t> dims);

    // With values, float or int64 only. Throws if the count does not match dims
    //   add_initializer("shape", {2}, std::vector<std::int64_t>{1, -1})
    template <typename T>
    TestGraphBuilder& add_initializer(std::string name, std::vector<std::int64_t> dims,
                                      const std::vector<T>& values);

    // An empty name is filled in by build() as "<op_type>_<index>", e.g. "Relu_1". If a node
    // was given that name, a counter is added ("Relu_1_1"), as the parser does
    TestGraphBuilder& add_node(std::string op_type, std::vector<std::string> inputs,
                               std::vector<std::string> outputs, std::string name = "",
                               std::unordered_map<std::string, Attribute> attributes = {});

    // Returns the graph and resets the builder
    Graph build();

private:
    Graph graph_;
};

}  // namespace onnxcc
