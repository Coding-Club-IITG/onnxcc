#include "onnxcc/operators/op_registry.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

namespace onnxcc {

// adds a new operator. If the name is already taken, return an error
Status OpRegistry::register_op(std::string op_type, std::unique_ptr<OpCompiler> compiler) {
    // if someone gives no operator, it's our mistake, so stop with an error.
    if (compiler == nullptr) {
        throw std::invalid_argument(std::format("register_op: null compiler for '{}'", op_type));
    }

    const auto [entry, inserted] = m_compilers.try_emplace(std::move(op_type), std::move(compiler));
    if (!inserted) {
        return Status::error(std::format("operator '{}' is already registered", entry->first));
    }
    return Status::ok_value();
}

// find an operator by name. If there is none, give back nullptr
OpCompiler* OpRegistry::get(std::string_view op_type) const {
    const auto entry = m_compilers.find(op_type);
    return entry == m_compilers.end() ? nullptr : entry->second.get();
}

// only answers yes or no: is this operator registered?
bool OpRegistry::has(std::string_view op_type) const {
    return m_compilers.contains(op_type);
}

// list the names of all operators, in alphabetical order
std::vector<std::string_view> OpRegistry::registered() const {
    std::vector<std::string_view> names;
    names.reserve(m_compilers.size());
    for (const auto& [name, compiler] : m_compilers) {
        names.push_back(name);
    }
    // an unordered_map has no fixed order, sorting makes messages the same every run
    std::sort(names.begin(), names.end());
    return names;
}

}  // namespace onnxcc
