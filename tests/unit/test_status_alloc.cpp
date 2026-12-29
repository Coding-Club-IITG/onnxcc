#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <utility>
#include <string_view>
#include <new>

#include "onnxcc/ir/status.h"

namespace {

std::size_t g_heap_allocations = 0;
bool g_track_allocations = false;

}

void* operator new(std::size_t size) {
    if (g_track_allocations) {
        ++g_heap_allocations;
    }
    void* ptr = std::malloc(size==0?1:size);
    if(ptr) return ptr;
    throw std::bad_alloc();
}

// without these, ASan's nothrow new gets paired with our free() and reports a mismatch
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    if (g_track_allocations) {
        ++g_heap_allocations;
    }
    return std::malloc(size == 0 ? 1 : size);
}

void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    std::free(ptr);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

using onnxcc::Status;

TEST(StatusTest, SuccessPathIsAllocationFree) {
    g_heap_allocations = 0;
    g_track_allocations = true;

    Status s1 = Status::ok_value();
    Status s2 = s1;
    Status s3 = std::move(s1);
    const bool is_ok = s2.ok();
    const std::string_view msg = s2.message();

    g_track_allocations = false;

    EXPECT_EQ(0u, g_heap_allocations);
    EXPECT_TRUE(is_ok);
    EXPECT_TRUE(msg.empty());
}

}