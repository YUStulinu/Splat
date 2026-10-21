// Device memory helpers (CUDA builds only).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace splat {

#define SPLAT_CUDA_CHECK(x)                                                                                    \
    do {                                                                                                       \
        cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess)                                                                                 \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " __FILE__ ":" + \
                                     std::to_string(__LINE__));                                                \
    } while (0)

// A growable device array: `reserve` keeps the old contents when it reallocates.
template <class T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t size = 0, capacity = 0;

    DeviceArray() = default;
    explicit DeviceArray(size_t n) { resize(n); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&& o) noexcept : ptr(o.ptr), size(o.size), capacity(o.capacity) { o.ptr = nullptr, o.size = o.capacity = 0; }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr, size = o.size, capacity = o.capacity;
            o.ptr = nullptr, o.size = o.capacity = 0;
        }
        return *this;
    }
    ~DeviceArray() { release(); }

    void release() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        size = capacity = 0;
    }
    void reserve(size_t n, bool keep = true) {
        if (n <= capacity) return;
        T* p = nullptr;
        SPLAT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
        if (keep && ptr && size) SPLAT_CUDA_CHECK(cudaMemcpy(p, ptr, size * sizeof(T), cudaMemcpyDeviceToDevice));
        if (ptr) cudaFree(ptr);
        ptr = p;
        capacity = n;
    }
    // Resizes; growing by at least 1.5x so that repeated growth stays cheap.
    void resize(size_t n, bool keep = true) {
        if (n > capacity) reserve(std::max(n, capacity + capacity / 2), keep);
        size = n;
    }
    void zero() {
        if (size) SPLAT_CUDA_CHECK(cudaMemset(ptr, 0, size * sizeof(T)));
    }
    void upload(const T* src, size_t n) {
        resize(n, false);
        if (n) SPLAT_CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& v) { upload(v.data(), v.size()); }
    std::vector<T> download() const {
        std::vector<T> v(size);
        if (size) SPLAT_CUDA_CHECK(cudaMemcpy(v.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

inline size_t device_memory_used() {
    size_t free_b = 0, total = 0;
    cudaMemGetInfo(&free_b, &total);
    return total - free_b;
}

}  // namespace splat

#include <cstdlib>
#include <map>

namespace splat {

// GPU timing of named stages (CUDA events), enabled by the environment variable SPLAT_PROFILE=1.
// `begin`/`end` bracket a stage; `report` prints the average milliseconds per call.
class Profiler {
public:
    static Profiler& get() {
        static Profiler p;
        return p;
    }
    bool enabled() const { return enabled_; }
    void begin(const char* name) {
        if (!enabled_) return;
        Stage& s = stages_[name];
        if (!s.a) {
            cudaEventCreate(&s.a);
            cudaEventCreate(&s.b);
            order_.push_back(name);
        }
        cudaEventRecord(s.a);
    }
    void end(const char* name) {
        if (!enabled_) return;
        Stage& s = stages_[name];
        cudaEventRecord(s.b);
        cudaEventSynchronize(s.b);
        float ms = 0;
        cudaEventElapsedTime(&ms, s.a, s.b);
        s.total += ms;
        s.calls++;
    }
    void report() const {
        if (!enabled_) return;
        double sum = 0;
        for (const std::string& n : order_) sum += stages_.at(n).total;
        std::printf("\nGPU time per stage (average over calls):\n");
        for (const std::string& n : order_) {
            const Stage& s = stages_.at(n);
            std::printf("  %-22s %8.3f ms  %5.1f%%  (%d calls)\n", n.c_str(), s.total / std::max(1, s.calls), 100.0 * s.total / std::max(sum, 1e-9), s.calls);
        }
    }

private:
    Profiler() {
        const char* e = std::getenv("SPLAT_PROFILE");
        enabled_ = e && e[0] && e[0] != '0';
    }
    struct Stage {
        cudaEvent_t a = nullptr, b = nullptr;
        double total = 0;
        int calls = 0;
    };
    bool enabled_ = false;
    std::map<std::string, Stage> stages_;
    std::vector<std::string> order_;
};

}  // namespace splat
