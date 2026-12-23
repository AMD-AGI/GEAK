// kerncap_read_flush.hpp -- clean-cold read flush for kerncap replay.cpp.
//
// Problem: the device-restore path's KERNCAP_RESTORE_FLUSH_BYTES (default 512 MiB) is a *write* fill
// (hsa_amd_memory_fill). It evicts the restored regions but leaves L2/MALL full of dirty lines; the timed
// kernel then pays their write-back on its own misses. Kernels whose loads stream (nt) pay less, which
// inflated AsmEvo PA speedups ~1.5-1.9x relative to a clean-cold (1 GiB read) flush.
//
// Fix: after the restore + write fill, read KERNCAP_RESTORE_READ_FLUSH_BYTES (default 1 GiB in device
// mode, 0 = legacy behaviour) from a separate VRAM buffer with a load-only kernel (no stores). Every dirty
// line is written back by the evictions, and the cache is left holding clean lines of an unrelated buffer.
// Runs strictly before the timed launch's start event (like the fill); its GPU time is reported separately.
//
// The kernel is a separately assembled code object (flush_read.s, gfx9 family, no stores), located by
// KERNCAP_RESTORE_READ_FLUSH_CO or <replay binary dir>/kerncap_flush_read.co. A requested read flush that
// cannot be set up is a hard error (the measurement contract would otherwise change silently).
#pragma once

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace kerncap {

static constexpr uint64_t kDeviceDefaultReadFlushBytes = 1ull << 30;
static constexpr uint64_t kReadFlushChunk = 4ull << 20;   // = 1024 WG x 256 threads x 16 B per iteration
static constexpr uint64_t kReadFlushMax = 4ull << 30;     // 32-bit voffset in the kernel
static constexpr uint32_t kReadFlushWorkgroups = 1024;

// KERNCAP_RESTORE_READ_FLUSH_BYTES: unset/empty -> default_bytes; "0" disables; otherwise a positive multiple of
// 4 MiB <= 4 GiB. Returns false (with *error) on malformed or out-of-range values.
inline bool parse_read_flush_bytes(uint64_t* bytes, std::string* error, uint64_t default_bytes, const char* raw_override = nullptr,
                                   bool use_override = false) {
    const char* raw = use_override ? raw_override : std::getenv("KERNCAP_RESTORE_READ_FLUSH_BYTES");
    std::string value = raw ? std::string(raw) : std::string();
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.pop_back();
    size_t start = value.find_first_not_of(" \t");
    value = start == std::string::npos ? std::string() : value.substr(start);
    if (value.empty()) {
        *bytes = default_bytes;
        return true;
    }
    for (char c : value) {
        if (c < '0' || c > '9') {
            *error = "KERNCAP_RESTORE_READ_FLUSH_BYTES must be a non-negative integer (got '" + value + "')";
            return false;
        }
    }
    if (value.size() > 19) {
        *error = "KERNCAP_RESTORE_READ_FLUSH_BYTES overflows";
        return false;
    }
    uint64_t v = std::strtoull(value.c_str(), nullptr, 10);
    if (v != 0 && (v % kReadFlushChunk != 0 || v > kReadFlushMax)) {
        *error = "KERNCAP_RESTORE_READ_FLUSH_BYTES must be 0 or a multiple of 4194304 (4 MiB) <= 4 GiB (got " + value + ")";
        return false;
    }
    *bytes = v;
    return true;
}

// Kernarg of cdna_flush_read: u64 src | u32 iters | u32 stride. Every thread reads iters x 16 B.
inline void pack_read_flush_kernarg(uint8_t out[16], uint64_t src, uint64_t bytes) {
    const uint32_t threads = kReadFlushWorkgroups * 256u;
    const uint32_t stride = threads * 16u;
    const uint32_t iters = static_cast<uint32_t>(bytes / stride);
    std::memcpy(out, &src, 8);
    std::memcpy(out + 8, &iters, 4);
    std::memcpy(out + 12, &stride, 4);
}

inline std::string default_read_flush_co_path(const std::string& argv0) {
    if (const char* p = std::getenv("KERNCAP_RESTORE_READ_FLUSH_CO")) {
        if (*p) return p;
    }
    size_t slash = argv0.find_last_of('/');
    return (slash == std::string::npos ? std::string(".") : argv0.substr(0, slash)) + "/kerncap_flush_read.co";
}

class ReadFlush {
  public:
    bool active() const { return bytes_ != 0; }
    uint64_t bytes() const { return bytes_; }
    double last_gpu_us() const { return last_gpu_us_; }

    // Allocates the source buffer in `pool`, loads the kernel, creates a private queue. On failure returns false
    // with *reason; the caller must refuse to run (contract would change silently otherwise).
    bool init(hsa_agent_t agent, hsa_amd_memory_pool_t pool, hsa_amd_memory_pool_t kernarg_pool, uint64_t bytes,
              const std::string& co_path, std::string* reason) {
        if (bytes == 0) return true;
        std::ifstream f(co_path, std::ios::binary);
        if (!f) return fail(reason, "read-flush code object not found: " + co_path);
        std::vector<char> co((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        hsa_code_object_reader_t rd{};
        if (hsa_code_object_reader_create_from_memory(co.data(), co.size(), &rd) != HSA_STATUS_SUCCESS ||
            hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe_) != HSA_STATUS_SUCCESS ||
            hsa_executable_load_agent_code_object(exe_, agent, rd, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
            hsa_executable_freeze(exe_, nullptr) != HSA_STATUS_SUCCESS)
            return fail(reason, "read-flush code object does not load on this agent: " + co_path);
        hsa_executable_symbol_t sym{};
        uint32_t ksize = 0, group = 0, priv = 0;
        if (hsa_executable_get_symbol_by_name(exe_, "cdna_flush_read.kd", &agent, &sym) != HSA_STATUS_SUCCESS ||
            hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &object_) != HSA_STATUS_SUCCESS ||
            hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ksize) != HSA_STATUS_SUCCESS ||
            hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group) != HSA_STATUS_SUCCESS ||
            hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv) != HSA_STATUS_SUCCESS ||
            ksize != 16 || group != 0 || priv != 0)
            return fail(reason, "cdna_flush_read.kd missing or unexpected descriptor");
        if (hsa_amd_memory_pool_allocate(pool, bytes, 0, &src_) != HSA_STATUS_SUCCESS || !src_)
            return fail(reason, "read-flush buffer allocation failed");
        if (hsa_amd_memory_pool_allocate(kernarg_pool, 64, 0, &karg_) != HSA_STATUS_SUCCESS || !karg_)
            return fail(reason, "read-flush kernarg allocation failed");
        hsa_amd_agents_allow_access(1, &agent, nullptr, karg_);
        if (hsa_queue_create(agent, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &queue_) != HSA_STATUS_SUCCESS ||
            hsa_signal_create(1, 0, nullptr, &signal_) != HSA_STATUS_SUCCESS)
            return fail(reason, "read-flush queue/signal creation failed");
        hsa_amd_profiling_set_profiler_enabled(queue_, 1);
        hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq_);
        agent_ = agent;
        bytes_ = bytes;
        return true;
    }

    // Synchronous: returns after the flush kernel completed. Never inside a timed window (caller's contract).
    bool run(uint64_t timeout_ms = 10000) {
        if (!bytes_) return true;
        uint8_t ka[16];
        pack_read_flush_kernarg(ka, reinterpret_cast<uint64_t>(src_), bytes_);
        std::memcpy(karg_, ka, 16);
        hsa_signal_store_relaxed(signal_, 1);
        uint64_t idx = hsa_queue_load_write_index_relaxed(queue_);
        auto* pk = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(queue_->base_address) + (idx % queue_->size);
        std::memset(reinterpret_cast<uint8_t*>(pk) + 4, 0, sizeof(*pk) - 4);
        pk->setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        pk->workgroup_size_x = 256; pk->workgroup_size_y = 1; pk->workgroup_size_z = 1;
        pk->grid_size_x = kReadFlushWorkgroups * 256u; pk->grid_size_y = 1; pk->grid_size_z = 1;
        pk->kernel_object = object_;
        pk->kernarg_address = karg_;
        pk->completion_signal = signal_;
        uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
                          (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                          (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        __atomic_store_n(reinterpret_cast<uint32_t*>(pk), header | (static_cast<uint32_t>(pk->setup) << 16), __ATOMIC_RELEASE);
        hsa_queue_store_write_index_relaxed(queue_, idx + 1);
        hsa_signal_store_relaxed(queue_->doorbell_signal, idx);
        auto t0 = std::chrono::steady_clock::now();
        while (hsa_signal_wait_scacquire(signal_, HSA_SIGNAL_CONDITION_LT, 1, 100000000ull, HSA_WAIT_STATE_BLOCKED) != 0) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) return false;
        }
        hsa_amd_profiling_dispatch_time_t dt{};
        if (hsa_amd_profiling_get_dispatch_time(agent_, signal_, &dt) == HSA_STATUS_SUCCESS && freq_)
            last_gpu_us_ = static_cast<double>(dt.end - dt.start) * 1e6 / static_cast<double>(freq_);
        return true;
    }

    void release() {
        if (queue_) hsa_queue_destroy(queue_);
        if (signal_.handle) hsa_signal_destroy(signal_);
        if (src_) hsa_amd_memory_pool_free(src_);
        if (karg_) hsa_amd_memory_pool_free(karg_);
        queue_ = nullptr; signal_.handle = 0; src_ = karg_ = nullptr; bytes_ = 0;
    }

  private:
    static bool fail(std::string* reason, const std::string& r) { *reason = r; return false; }
    hsa_agent_t agent_{};
    hsa_executable_t exe_{};
    uint64_t object_ = 0, freq_ = 0, bytes_ = 0;
    void* src_ = nullptr;
    void* karg_ = nullptr;
    hsa_queue_t* queue_ = nullptr;
    hsa_signal_t signal_{};
    double last_gpu_us_ = 0.0;
};

}  // namespace kerncap
