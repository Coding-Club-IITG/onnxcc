#include "onnxcc/cli/dump_command.h"

#include <filesystem>
#include <ostream>
#include <string>
#include <system_error>
#include <vector>

#include "onnxcc/cli/exit_codes.h"
#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/graph_printer.h"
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

        // --show-dot writes pure DOT to stdout so `onnxcc dump --show-dot | dot -Tpng` stays valid.
        if (!options.show_dot) {
            out << "model: " << options.model << "\n";

            if (options.verbose) {
                std::error_code ec;
                const std::uintmax_t size = std::filesystem::file_size(model, ec);
                out << "onnxcc: " << get_version() << " (" << get_version_codename() << ")\n";
                if (!ec) {
                    out << "size: " << size << " bytes\n";
                }
            }
        }

        if (options.show_graph || options.show_dot || options.show_shapes) {
            Graph graph;
            std::vector<std::string> warnings;
            const Status parse_status = parser::parse_file(options.model, graph, &warnings);
            // stderr, so that stdout stays clean for the graph itself
            for (const std::string& warning : warnings) {
                err << "onnxcc dump: warning: " << warning << "\n";
            }
            if (!parse_status.ok()) {
                err << "onnxcc dump: error: " << parse_status.message() << "\n";
                return kExitFailure;
            }
            if (options.show_dot) {
                print_dot(graph, out);
            } else {
                if (options.show_graph) {
                    print_graph(graph, out);
                }
                if (options.show_shapes) {
                    print_shapes(graph, out);
                }
            }
        }

        return kExitOk;
    }
}
