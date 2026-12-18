#include "onnxcc/cli/dump_command.h"

#include <filesystem>
#include <ostream>
#include <system_error>

#include "onnxcc/cli/exit_codes.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/parser/parser.h"
#include "onnxcc/version.h"

namespace onnxcc::cli {

    Status validate_model_path(const std::filesystem::path& model) {
        // the checks live in the parser, so the CLI and parse_file report a bad path the same way
        return parser::check_model_file(model.string());
    }

    int run_dump(const DumpOptions& options, std::ostream& out, std::ostream& err) {
        const std::filesystem::path model(options.model);

        const Status status = validate_model_path(model);
        if (!status.ok()) {
            err << "onnxcc dump: error: " << status.message() << "\n";
            return kExitFailure;
        }

        out << "model: " << options.model << "\n";

        if (options.verbose) {
            std::error_code ec;
            const std::uintmax_t size = std::filesystem::file_size(model, ec);
            out << "onnxcc: " << get_version() << " (" << get_version_codename() << ")\n";
            if (!ec) {
                out << "size: " << size << " bytes\n";
            }
        }

        if (options.show_graph) {
            out << "graph: not parsed yet, the model is only validated as a path for now\n";
        }

        return kExitOk;
    }
}
