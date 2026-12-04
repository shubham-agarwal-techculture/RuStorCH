#ifndef RUSTORCH_COMPILE_H
#define RUSTORCH_COMPILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t rustorch_compile_abi_version(void);

size_t rustorch_compile_last_error(unsigned char* output, size_t capacity);

int64_t rustorch_compile_load_graph(const uint8_t* payload, size_t payload_len);

int32_t rustorch_compile_unload_graph(int64_t handle);

// input_value_count and output_value_count are flattened f64 element counts,
// not the number of graph inputs or outputs. Input tensors are concatenated
// in graph-input order; output tensors are concatenated in graph-output order.
int32_t rustorch_compile_run_f64(
    int64_t handle,
    const double* inputs,
    size_t input_value_count,
    double* outputs,
    size_t output_value_count
);

#ifdef __cplusplus
}

#include <stdexcept>
#include <string>
#include <vector>

namespace rustorch {
namespace compile {

class Graph {
public:
    explicit Graph(const std::vector<std::uint8_t>& payload)
        : handle_(rustorch_compile_load_graph(payload.data(), payload.size())) {
        if (handle_ <= 0) {
            throw std::runtime_error(last_error());
        }
    }

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    Graph(Graph&& other) noexcept : handle_(other.handle_) {
        other.handle_ = 0;
    }

    Graph& operator=(Graph&& other) noexcept {
        if (this != &other) {
            unload();
            handle_ = other.handle_;
            other.handle_ = 0;
        }
        return *this;
    }

    ~Graph() {
        unload();
    }

    std::vector<double> run(
        const std::vector<double>& inputs,
        std::size_t output_count
    ) {
        std::vector<double> outputs(output_count, 0.0);
        if (rustorch_compile_run_f64(
                handle_,
                inputs.data(),
                inputs.size(),
                outputs.data(),
                outputs.size()) != 0) {
            throw std::runtime_error(last_error());
        }
        return outputs;
    }

private:
    std::int64_t handle_;

    void unload() noexcept {
        if (handle_ > 0) {
            rustorch_compile_unload_graph(handle_);
            handle_ = 0;
        }
    }

    static std::string last_error() {
        std::size_t size = rustorch_compile_last_error(nullptr, 0);
        std::string message(size, '\0');
        if (size > 0) {
            rustorch_compile_last_error(
                reinterpret_cast<unsigned char*>(&message[0]),
                size
            );
        }
        return message;
    }
};

} // namespace compile
} // namespace rustorch
#endif

#endif
