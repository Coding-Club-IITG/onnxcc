#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxcc/ir/attribute.h"
#include "onnxcc/ir/datatype.h"
#include "onnxcc/ir/graph.h"

namespace onnxcc {

// Builds a Graph by hand so operator, analysis and engine tests don't need .onnx files.
//
//   Graph g = TestGraphBuilder()
//                 .add_input("x", DataType::FLOAT32, {1, 4})
//                 .add_initializer("w", DataType::FLOAT32, {4, 2})
//                 .add_node("MatMul", {"x", "w"}, {"h"})
//                 .add_node("Relu", {"h"}, {"y"})
//                 .add_output("y", DataType::FLOAT32, {1, 2})
//                 .build();
//
// The graph is not validated: nodes are kept in the order they were added, and cycles,
// dangling inputs and duplicate names are allowed, so tests can build broken graphs on purpose.
class TestGraphBuilder {
public:
    // Use -1 for a dynamic dim
    TestGraphBuilder& add_input(std::string name, DataType dtype, std::vector<std::int64_t> dims);
    TestGraphBuilder& add_output(std::string name, DataType dtype, std::vector<std::int64_t> dims);

    // Zero-filled, for tests that only care about the shape. dims must not be dynamic
    TestGraphBuilder& add_initializer(std::string name, DataType dtype, std::vector<std::int64_t> dims);

    // With values. T is float or std::int64_t, and the dtype follows it (FLOAT32 or INT64).
    // Any other T is a link error. Spell the vector type out:
    // Throws std::invalid_argument if the number of values does not match dims
    template <typename T>
    TestGraphBuilder& add_initializer(std::string name, std::vector<std::int64_t> dims,
                                      const std::vector<T>& values);

    // An empty name becomes "<op_type>_<index>", because node.h guarantees a non-empty name.
    TestGraphBuilder& add_node(std::string op_type, std::vector<std::string> inputs,
                               std::vector<std::string> outputs, std::string name = "",
                               std::unordered_map<std::string, Attribute> attributes = {});

    Graph build();

private:
    Graph graph_;
};

}  // namespace onnxcc
