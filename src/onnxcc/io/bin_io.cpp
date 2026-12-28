#include "onnxcc/io/bin_io.h"

#include <bit>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "onnxcc/ir/datatype.h"

namespace onnxcc {

// refusing to build on a big-endian machine instead of reading garbage there

static_assert(std::endian::native == std::endian::little,
              ".bin I/O assumes a little-endian machine");

Status write_bin(std::string_view path, std::span<const float> data) {

    // trunc empties an existing file first, so a shorter write leaves no old bytes behind

    std::ofstream file{std::string(path), std::ios::binary | std::ios::trunc};

    if (!file.is_open()) {
        return Status::error(std::format("cannot open '{}' for writing", path));
    }

    if (!data.empty()) {

        // viewing floats as raw bytes through char* is allowed by the aliasing rules

        file.write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(data.size_bytes()));
    }

    // close() flushes the buffer

    file.close();

    if (!file) {
        return Status::error(std::format("failed to write {} bytes to '{}'", data.size_bytes(), path));
    }
    return Status::ok_value();
}

Status read_bin(std::string_view path, const TensorShape& shape, std::vector<float>& out) {

    // a dynamic dim has no fixed size, so there is nothing to check the file against

    if (shape.is_dynamic()) {
        return Status::error(std::format("cannot read '{}': shape {} is dynamic", path, shape.to_string()));
    }

    // num_bytes throws on overflow. a shape that big comes from a bad model, not a bug

    std::size_t expected = 0;
    try {
        expected = shape.num_bytes(DataType::FLOAT32);
    } catch (const std::overflow_error&) {
        return Status::error(std::format("cannot read '{}': shape {} is too large", path, shape.to_string()));
    }

    // non-throwing overloads, so a missing file gives a Status and not an exception

    std::error_code ec;
    const std::filesystem::path p{std::string(path)};

    // ec is set for problems like permission denied, report the OS reason instead of "does not exist"

    const bool found = std::filesystem::exists(p, ec);
    if (ec) {
        return Status::error(std::format("cannot access '{}': {}", path, ec.message()));
    }
    if (!found) {
        return Status::error(std::format("input file '{}' does not exist", path));
    }

    // a directory opens fine on Linux and only fails on read, see the parser bug in #8

    const bool regular = std::filesystem::is_regular_file(p, ec);
    if (ec) {
        return Status::error(std::format("cannot access '{}': {}", path, ec.message()));
    }
    if (!regular) {
        return Status::error(std::format("'{}' is not a regular file", path));
    }

    const auto actual = std::filesystem::file_size(p, ec);
    if (ec) {
        return Status::error(std::format("cannot get the size of '{}'", path));
    }

    // the size check: the file has no header, so its size is the only thing we can verify

    if (actual != expected) {
        return Status::error(std::format(
            "'{}' has {} bytes but shape {} needs {} bytes (float32)",
            path, actual, shape.to_string(), expected));
    }

    // read into a local first so out stays untouched if the read fails halfway
    
    std::vector<float> values(expected / sizeof(float));
    if (expected > 0) {
        std::ifstream file{std::string(path), std::ios::binary};
        if (!file.is_open()) {
            return Status::error(std::format("cannot open '{}' for reading", path));
        }
        file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(expected));
        if (!file || static_cast<std::size_t>(file.gcount()) != expected) {
            return Status::error(std::format("failed to read {} bytes from '{}'", expected, path));
        }
    }

    out = std::move(values);
    return Status::ok_value();
}

}  // namespace onnxcc
