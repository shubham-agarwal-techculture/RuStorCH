#include "rustorch_compile.h"

#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8));
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_u64(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_string(std::vector<std::uint8_t>& bytes, const char* value) {
    std::uint32_t length = 0;
    while (value[length] != '\0') {
        ++length;
    }
    append_u32(bytes, length);
    for (std::uint32_t index = 0; index < length; ++index) {
        bytes.push_back(static_cast<std::uint8_t>(value[index]));
    }
}

std::vector<std::uint8_t> relu_graph_payload() {
    std::vector<std::uint8_t> bytes = {
        'R', '8', 'G', 'R', 'A', 'P', 'H', '\0',
    };
    append_u16(bytes, 1);
    append_u16(bytes, 0);
    append_string(bytes, "cpp-smoke");
    append_u32(bytes, 1);
    append_u64(bytes, 1);
    append_string(bytes, "input");
    append_u32(bytes, 13);
    append_u32(bytes, 1);
    append_u64(bytes, 2);
    append_u32(bytes, 1);
    append_u64(bytes, 2);
    append_u32(bytes, 0);
    append_u32(bytes, 1);
    append_u64(bytes, 2);
    append_u32(bytes, 7);
    append_u64(bytes, 2);
    append_u32(bytes, 1);
    append_u64(bytes, 1);
    append_u32(bytes, 0);
    append_u32(bytes, 1);
    append_string(bytes, "relu");
    return bytes;
}

} // namespace

int main() {
    assert(rustorch_compile_abi_version() == 1);
    rustorch::compile::Graph graph(relu_graph_payload());
    rustorch::compile::Graph moved(std::move(graph));
    const std::vector<double> output = moved.run({-2.0, 3.0}, 2);
    assert(output.size() == 2);
    assert(output[0] == 0.0);
    assert(output[1] == 3.0);
}
