add_executable(unit_tests
    unit/test_sanity.cpp
    unit/test_bin_io.cpp
    unit/test_cli.cpp
    unit/test_parse.cpp
    unit/test_arena.cpp
    unit/test_headers_compile.cpp
    unit/test_attribute.cpp
    unit/test_datatype.cpp
    unit/test_graph.cpp
    unit/test_graph_analysis.cpp
    unit/test_graph_builder.cpp
    unit/test_graph_printer.cpp
    unit/test_graph_sort.cpp
    unit/test_shape_propagation.cpp
    unit/test_tensor_shape.cpp
    unit/test_test_graph_builder.cpp
    unit/test_op_registry.cpp
    unit/test_tensor_view.cpp
    unit/test_memory_plan.cpp
    unit/test_status.cpp
    unit/test_parser.cpp
    unit/test_relu.cpp 
    unit/test_inference_engine.cpp
    unit/test_matmul.cpp
    unit/golden_compare.cpp
    unit/test_golden_compare.cpp
    unit/golden_loader.cpp
    unit/test_golden_loader.cpp
)

# link the onnxcc_lib library to the unit_tests executable.
# link the gtest_main library to the unit_tests executable so that the main function for the tests is provided by gtest_main.
target_link_libraries(unit_tests
    PRIVATE
        onnxcc_lib
        GTest::gtest_main
        # test_parser.cpp builds ModelProto objects in memory to craft models that
        # onnx.helper would never produce, so it needs the ONNX protobuf headers
        onnx_proto
        protobuf::libprotobuf
)

# Make the directory path available to the executable as a preprocessor macro because ctest runs from build/ while relative paths are relative to source dir
target_compile_definitions(unit_tests
    PRIVATE
        ONNXCC_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

# test_status_alloc.cpp replaces the global operator new to count allocations.
# A replacement applies to the whole program, so it gets its own executable
# instead of changing the allocator for every test in unit_tests.
add_executable(status_alloc_tests
    unit/test_status_alloc.cpp
)

target_link_libraries(status_alloc_tests
    PRIVATE
        onnxcc_lib
        GTest::gtest_main
)


include(GoogleTest)
# run the exe in background and discover all the tests in the unit_tests executable and register them with CTest. 
gtest_discover_tests(unit_tests)
gtest_discover_tests(status_alloc_tests)

target_compile_options(unit_tests PRIVATE ${ONNXCC_WARNINGS})
target_compile_options(status_alloc_tests PRIVATE ${ONNXCC_WARNINGS} ${ONNXCC_SANITIZER_FLAGS})

# GLOB_RECURSE recurses the folders to find all the headers files and CONFIGURE_DEPENDS watch the folders if any .h file is added or removed
file(GLOB_RECURSE ONNXCC_PUBLIC_HEADERS CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/src/onnxcc/io/*.h
    ${CMAKE_SOURCE_DIR}/src/onnxcc/ir/*.h
    ${CMAKE_SOURCE_DIR}/src/onnxcc/memory/*.h
    ${CMAKE_SOURCE_DIR}/src/onnxcc/operators/*.h
    ${CMAKE_SOURCE_DIR}/src/onnxcc/engine/*.h
)

# create a dummy .cpp file and compile it to check
set(ONNXCC_SELFCHECK_SOURCES "")
foreach(_hdr IN LISTS ONNXCC_PUBLIC_HEADERS)
    file(RELATIVE_PATH _rel ${CMAKE_SOURCE_DIR}/src ${_hdr})
    string(MAKE_C_IDENTIFIER ${_rel} _stem)
    set(_gen ${CMAKE_CURRENT_BINARY_DIR}/selfcheck/${_stem}.cpp)
    file(GENERATE OUTPUT ${_gen} CONTENT "#include \"${_rel}\"\n")
    list(APPEND ONNXCC_SELFCHECK_SOURCES ${_gen})
endforeach()

# build all those dummy files, generate object files and skip the linker to expose any hidden dependencies
add_library(header_selfcheck OBJECT ${ONNXCC_SELFCHECK_SOURCES})
# For onnxcc_lib's PUBLIC include directories. Nothing is linked so it never produces a binary
target_link_libraries(header_selfcheck PRIVATE onnxcc_lib)
target_compile_options(header_selfcheck PRIVATE ${ONNXCC_WARNINGS})

# Python determinism test for the fixture and golden scripts.
# The script exits with 77 when onnx/onnxruntime are not installed, which ctest reports as skipped instead of failed.
# Labelled "python" so it can be run alone with: ctest --test-dir build -L python
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME golden_determinism
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/test_golden_determinism.py
                --repo-root ${CMAKE_SOURCE_DIR}
    )
    set_tests_properties(golden_determinism PROPERTIES
        SKIP_RETURN_CODE 77
        LABELS python
        TIMEOUT 600
    )
else()
    message(STATUS "Python3 not found: golden_determinism test not registered")
endif()

target_compile_options(unit_tests PRIVATE ${ONNXCC_SANITIZER_FLAGS})
