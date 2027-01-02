#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/memory/memory_plan.h"
#include "onnxcc/parser/parser.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

// x -> Relu -> t -> Relu -> y, all [1,3] float32 (12 bytes each)
Graph chain_graph() {
    return TestGraphBuilder()
        .add_input("x", DataType::FLOAT32, {1, 3})
        .add_node("Relu", {"x"}, {"t"})
        .add_node("Relu", {"t"}, {"y"})
        .add_output("y", DataType::FLOAT32, {1, 3})
        .build();
}

TensorShapeMap chain_shapes() {
    return {{"x", TensorShape{{1, 3}}}, {"t", TensorShape{{1, 3}}}, {"y", TensorShape{{1, 3}}}};
}

void expect_error_contains(const Status& s, std::string_view part) {
    ASSERT_FALSE(s.ok());
    EXPECT_NE(s.message().find(part), std::string_view::npos) << s.message();
}

// Each tensor gets its own 64-byte slot, in order, and the arena is exactly used up.
TEST(MemoryPlan, ChainOffsetsAndArenaSize) {
    Graph graph = chain_graph();
    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, chain_shapes(), plan).ok());

    ASSERT_EQ(plan.slots.size(), 3u);
    EXPECT_EQ(plan.slots[0].name, "x");
    EXPECT_EQ(plan.slots[1].name, "t");
    EXPECT_EQ(plan.slots[2].name, "y");
    EXPECT_EQ(plan.slots[0].offset, 0u);
    EXPECT_EQ(plan.slots[1].offset, 64u);
    EXPECT_EQ(plan.slots[2].offset, 128u);
    EXPECT_EQ(plan.slots[0].bytes, 12u);

    EXPECT_EQ(plan.arena.bytes_total(), 192u);
    EXPECT_EQ(plan.arena.bytes_used(), 192u);
    EXPECT_EQ(plan.views.size(), 3u);
}

// Every view points to base + its offset, so slots do not overlap and stay inside the arena.
TEST(MemoryPlan, ViewsSitAtBasePlusOffset) {
    Graph graph = chain_graph();
    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, chain_shapes(), plan).ok());

    const std::byte* base = plan.views.at("x").data();
    for (const TensorSlot& slot : plan.slots) {
        const TensorView& view = plan.views.at(slot.name);
        EXPECT_EQ(view.data(), base + slot.offset) << slot.name;
        EXPECT_EQ(view.num_elements() * sizeof(float), slot.bytes) << slot.name;
        EXPECT_LE(slot.offset + slot.bytes, plan.arena.bytes_total()) << slot.name;
    }
}

TEST(MemoryPlan, ArenaViewsAre64ByteAligned) {
    Graph graph = chain_graph();
    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, chain_shapes(), plan).ok());

    for (const TensorSlot& slot : plan.slots) {
        const auto address = reinterpret_cast<std::uintptr_t>(plan.views.at(slot.name).data());
        EXPECT_EQ(address % 64, 0u) << slot.name;
    }
}

// An initializer gets no slot. Its view points to the bytes in the graph.
TEST(MemoryPlan, InitializerIsViewedInPlace) {
    Graph graph = TestGraphBuilder()
                      .add_input("x", DataType::FLOAT32, {1, 3})
                      .add_initializer("w", DataType::FLOAT32, {3})
                      .add_node("Add", {"x", "w"}, {"y"})
                      .add_output("y", DataType::FLOAT32, {1, 3})
                      .build();
    const TensorShapeMap shapes = {{"x", TensorShape{{1, 3}}}, {"y", TensorShape{{1, 3}}}};

    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, shapes, plan).ok());

    ASSERT_EQ(plan.slots.size(), 2u);
    for (const TensorSlot& slot : plan.slots) {
        EXPECT_NE(slot.name, "w");
    }
    const auto* weight_bytes = reinterpret_cast<const std::byte*>(graph.initializers[0].data.data());
    EXPECT_EQ(plan.views.at("w").data(), weight_bytes);
    EXPECT_EQ(plan.arena.bytes_total(), 128u);
}

// A missing shape is an error that names the tensor, and out keeps its old content.
TEST(MemoryPlan, MissingShapeNamesTensorAndLeavesOutUntouched) {
    Graph graph = chain_graph();
    TensorShapeMap shapes = chain_shapes();
    shapes.erase("t");

    Graph marker_graph = chain_graph();
    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(marker_graph, chain_shapes(), plan).ok());
    const std::byte* before = plan.views.at("x").data();

    expect_error_contains(build_memory_plan(graph, shapes, plan), "'t'");
    EXPECT_EQ(plan.slots.size(), 3u);
    EXPECT_EQ(plan.views.at("x").data(), before);
}

TEST(MemoryPlan, DynamicShapeIsRejected) {
    Graph graph = chain_graph();
    TensorShapeMap shapes = chain_shapes();
    shapes["x"] = TensorShape{{-1, 3}};

    MemoryPlan plan;
    expect_error_contains(build_memory_plan(graph, shapes, plan), "[?, 3]");
}

TEST(MemoryPlan, NonFloatGraphInputIsRejected) {
    Graph graph = TestGraphBuilder()
                      .add_input("ids", DataType::INT64, {1, 3})
                      .add_node("Relu", {"ids"}, {"y"})
                      .add_output("y", DataType::FLOAT32, {1, 3})
                      .build();
    const TensorShapeMap shapes = {{"ids", TensorShape{{1, 3}}}, {"y", TensorShape{{1, 3}}}};

    MemoryPlan plan;
    const Status s = build_memory_plan(graph, shapes, plan);
    expect_error_contains(s, "'ids'");
    expect_error_contains(s, "float32");
}

// An empty output name is an unused optional output. It gets no slot.
TEST(MemoryPlan, EmptyOutputNameGetsNoSlot) {
    Graph graph = TestGraphBuilder()
                      .add_input("x", DataType::FLOAT32, {1, 3})
                      .add_node("Relu", {"x"}, {"y", ""})
                      .add_output("y", DataType::FLOAT32, {1, 3})
                      .build();
    const TensorShapeMap shapes = {{"x", TensorShape{{1, 3}}}, {"y", TensorShape{{1, 3}}}};

    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, shapes, plan).ok());
    EXPECT_EQ(plan.slots.size(), 2u);
    EXPECT_EQ(plan.views.count(""), 0u);
}

// A name that is a graph input and also a node output gets only one slot.
TEST(MemoryPlan, DuplicateNameGetsOneSlot) {
    Graph graph = TestGraphBuilder()
                      .add_input("x", DataType::FLOAT32, {1, 3})
                      .add_node("Relu", {"x"}, {"x"})
                      .build();
    const TensorShapeMap shapes = {{"x", TensorShape{{1, 3}}}};

    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, shapes, plan).ok());
    EXPECT_EQ(plan.slots.size(), 1u);
    EXPECT_EQ(plan.arena.bytes_total(), 64u);
}

// All tensors have 0 bytes: the arena is empty and nothing throws.
TEST(MemoryPlan, ZeroSizeTensorsGiveEmptyArena) {
    Graph graph = TestGraphBuilder()
                      .add_input("x", DataType::FLOAT32, {0})
                      .add_node("Relu", {"x"}, {"y"})
                      .add_output("y", DataType::FLOAT32, {0})
                      .build();
    const TensorShapeMap shapes = {{"x", TensorShape{{0}}}, {"y", TensorShape{{0}}}};

    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, shapes, plan).ok());
    EXPECT_EQ(plan.arena.bytes_total(), 0u);
    EXPECT_EQ(plan.views.at("y").num_elements(), 0u);
}

// A size that does not overflow but is too large for the machine gives a Status, not bad_alloc.
TEST(MemoryPlan, ArenaTooLargeToAllocateGivesStatus) {
    // asan stops the program on a huge allocation instead of returning null
#if defined(__SANITIZE_ADDRESS__)
    GTEST_SKIP() << "asan aborts on huge allocations";
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    GTEST_SKIP() << "asan aborts on huge allocations";
#endif
#endif
    const std::int64_t huge = std::int64_t{1} << 58;  // 2^60 bytes as float32
    Graph graph = TestGraphBuilder()
                      .add_input("x", DataType::FLOAT32, {huge})
                      .add_node("Relu", {"x"}, {"y"})
                      .build();
    const TensorShapeMap shapes = {{"x", TensorShape{{huge}}}, {"y", TensorShape{{1}}}};

    MemoryPlan plan;
    expect_error_contains(build_memory_plan(graph, shapes, plan), "cannot allocate");
    EXPECT_TRUE(plan.slots.empty());
}

// Moving the plan keeps the arena buffer, so the view pointers do not change.
TEST(MemoryPlan, MoveKeepsViewPointers) {
    Graph graph = chain_graph();
    MemoryPlan plan;
    ASSERT_TRUE(build_memory_plan(graph, chain_shapes(), plan).ok());
    const std::byte* before = plan.views.at("t").data();

    MemoryPlan moved = std::move(plan);
    EXPECT_EQ(moved.views.at("t").data(), before);
    EXPECT_EQ(moved.arena.bytes_total(), 192u);
}

// Every tensor of mlp.onnx gets a view.
TEST(MemoryPlan, MlpFixture) {
    const auto model = std::filesystem::path(ONNXCC_FIXTURE_DIR) / "mlp.onnx";
    ASSERT_TRUE(std::filesystem::exists(model)) << "run scripts/generate_test_models.py first";

    Graph graph;
    ASSERT_TRUE(parser::parse_file(model.string(), graph).ok());

    // typed by hand until shape propagation lands
    const TensorShapeMap shapes = {
        {"input", TensorShape{{1, 4}}},     {"hidden_mm", TensorShape{{1, 8}}},
        {"hidden_add", TensorShape{{1, 8}}}, {"hidden_relu", TensorShape{{1, 8}}},
        {"output_mm", TensorShape{{1, 2}}},  {"output_add", TensorShape{{1, 2}}},
        {"output", TensorShape{{1, 2}}},
    };

    MemoryPlan plan;
    const Status s = build_memory_plan(graph, shapes, plan);
    ASSERT_TRUE(s.ok()) << s.message();

    EXPECT_EQ(plan.slots.size(), 7u);
    EXPECT_EQ(plan.views.size(), 11u);
    EXPECT_EQ(plan.arena.bytes_total(), 448u);
    for (const char* name : {"input", "hidden_mm", "hidden_add", "hidden_relu", "output_mm",
                             "output_add", "output", "w1", "b1", "w2", "b2"}) {
        EXPECT_EQ(plan.views.count(name), 1u) << name;
    }
}

}  // namespace
}  // namespace onnxcc
