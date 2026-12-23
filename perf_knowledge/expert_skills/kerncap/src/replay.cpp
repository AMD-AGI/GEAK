// kerncap-replay — VA-faithful HSA kernel replay binary
//
// Loads a captured kernel dispatch (dispatch.json, kernarg.bin, kernel.hsaco,
// memory_regions.json, memory/*.bin) and replays it using HSA direct dispatch
// with virtual-address-faithful memory mapping (hsa_amd_vmem).
//
// Vendored from rocm-perf-lab/rocm_perf_lab/replay/replay_full_vm.cpp
// with additions for --dump-output post-execution memory dump.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hip/hip_runtime.h>

#include <nlohmann/json.hpp>

#include "kernarg_metadata.hpp"
#include "kerncap_read_flush.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <cctype>
#include <cstdint>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <thread>

static std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto fsize = f.tellg();
    if (fsize < 0) return {};
    f.seekg(0);
    std::vector<char> buf(static_cast<size_t>(fsize));
    if (fsize > 0 && !f.read(buf.data(), fsize)) return {};
    return buf;
}

static hsa_agent_t g_gpu_agent{};
static hsa_agent_t g_cpu_agent{};

struct GpuSelection {
    size_t target_ordinal{0};
    size_t seen{0};
    bool found{false};
};

static hsa_status_t find_gpu(hsa_agent_t agent, void* data) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU) {
        auto* selection = static_cast<GpuSelection*>(data);
        if (selection->seen++ == selection->target_ordinal) {
            g_gpu_agent = agent;
            selection->found = true;
            return HSA_STATUS_INFO_BREAK;
        }
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu(hsa_agent_t agent, void*) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_CPU) {
        g_cpu_agent = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

struct ReplayMetadata {
    std::string gpu_arch;
    std::string rocm_version;
    std::string hsa_version;
    pid_t pid;
};

struct ReplayResult {
    ReplayMetadata metadata;
    size_t iterations;
    bool recopy;
    std::string launch_backend;

    std::string kernel_name;
    std::string hsaco_path;

    std::vector<uint64_t> raw_ns;

    double avg_us;
    double min_us;
    double max_us;
    nlohmann::json paired;

    // Captured-state restore contract (see KERNCAP_RESTORE_MODE below).
    std::string restore_requested_mode;
    std::string restore_mode;
    std::string restore_fallback_reason;
    uint64_t restore_flush_bytes = 0;
    uint64_t restore_flush_requested_bytes = 0;
    std::string restore_flush_fallback_reason;
    uint64_t restore_idle_us = 0;
    double restore_idle_ratio = 0.0;
    double restore_idle_applied_us_total = 0.0;
    double restore_idle_applied_us_max = 0.0;
    uint64_t restore_idle_count = 0;
    // Clean-cold read flush (KERNCAP_RESTORE_READ_FLUSH_BYTES): bytes read after the write fill.
    uint64_t restore_read_flush_requested_bytes = 0;
    uint64_t restore_read_flush_bytes = 0;
    double restore_read_flush_gpu_us_total = 0.0;
    uint64_t restore_read_flush_count = 0;
};

struct SampleSummary {
    double average_us = 0.0;
    double trimmed_mean_us = 0.0;
    double median_us = 0.0;
    double p95_us = 0.0;
    double max_us = 0.0;
    double max_to_median = 1.0;
    double p95_to_median = 1.0;
    double trimmed_mean_to_median = 1.0;
    bool contaminated = false;
};

static SampleSummary summarize_samples(const std::vector<uint64_t>& samples) {
    SampleSummary summary{};
    if (samples.empty()) return summary;

    std::vector<uint64_t> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    long double total_ns = 0.0;
    for (uint64_t ns : sorted) total_ns += ns;
    summary.average_us = static_cast<double>(
        total_ns / sorted.size() / 1000.0L);

    const size_t n = sorted.size();
    const size_t middle = n / 2;
    const long double median_ns = n % 2
        ? static_cast<long double>(sorted[middle])
        : (static_cast<long double>(sorted[middle - 1]) +
           static_cast<long double>(sorted[middle])) / 2.0L;
    summary.median_us = static_cast<double>(median_ns / 1000.0L);

    const size_t p95_index = static_cast<size_t>(
        std::ceil(0.95 * static_cast<double>(n))) - 1;
    summary.p95_us = static_cast<double>(sorted[p95_index]) / 1000.0;
    summary.max_us = static_cast<double>(sorted.back()) / 1000.0;

    // Trim 5% from each tail. For short screening observations, trim one
    // sample once at least five samples are available so one transient cannot
    // dominate the point estimate.
    size_t trim = n >= 5 ? std::max<size_t>(1, n / 20) : 0;
    if (2 * trim >= n) trim = 0;
    long double trimmed_total_ns = 0.0;
    for (size_t index = trim; index < n - trim; ++index) {
        trimmed_total_ns += sorted[index];
    }
    summary.trimmed_mean_us = static_cast<double>(
        trimmed_total_ns / (n - 2 * trim) / 1000.0L);

    if (summary.median_us > 0.0) {
        summary.max_to_median = summary.max_us / summary.median_us;
        summary.p95_to_median = summary.p95_us / summary.median_us;
        summary.trimmed_mean_to_median =
            summary.trimmed_mean_us / summary.median_us;
    }
    // Isolated extremes are handled by trimming. Also reject moderate tails
    // when they materially shift the actual point estimator.
    summary.contaminated =
        summary.p95_to_median > 3.0
        || summary.trimmed_mean_to_median > 1.10
        || summary.trimmed_mean_to_median < 0.90;
    return summary;
}

static void print_json_output(const ReplayResult& r) {
    nlohmann::json j = {
        {"kernel", {
            {"name",       r.kernel_name},
            {"hsaco_path", r.hsaco_path}
        }},
        {"execution", {
            {"iterations", r.iterations},
            {"mode",       r.recopy ? "stateless" : "stateful"},
            {"launch_backend", r.launch_backend},
            {"restore_requested_mode", r.restore_requested_mode},
            {"restore_mode", r.restore_mode},
            {"restore_fallback_reason",
             r.restore_fallback_reason.empty()
                 ? nlohmann::json(nullptr)
                 : nlohmann::json(r.restore_fallback_reason)},
            {"restore_flush_bytes", r.restore_flush_bytes},
            {"restore_flush_requested_bytes", r.restore_flush_requested_bytes},
            {"restore_idle_us", r.restore_idle_us},
            {"restore_idle_ratio", r.restore_idle_ratio},
            {"restore_idle_applied_us_mean",
             r.restore_idle_count
                 ? r.restore_idle_applied_us_total / r.restore_idle_count
                 : 0.0},
            {"restore_idle_applied_us_max", r.restore_idle_applied_us_max},
            {"restore_flush_fallback_reason",
             r.restore_flush_fallback_reason.empty()
                 ? nlohmann::json(nullptr)
                 : nlohmann::json(r.restore_flush_fallback_reason)},
            {"restore_read_flush_requested_bytes", r.restore_read_flush_requested_bytes},
            {"restore_read_flush_bytes", r.restore_read_flush_bytes},
            {"restore_read_flush_gpu_us_mean",
             r.restore_read_flush_count
                 ? r.restore_read_flush_gpu_us_total / r.restore_read_flush_count
                 : 0.0}
        }},
        {"environment", {
            {"gpu_arch",      r.metadata.gpu_arch},
            {"rocm_version",  r.metadata.rocm_version},
            {"hsa_version",   r.metadata.hsa_version},
            {"pid",           r.metadata.pid}
        }}
    };
    if (!r.raw_ns.empty()) {
        j["timing"] = {
            {"unit",    "microseconds"},
            {"average", r.avg_us},
            {"min",     r.min_us},
            {"max",     r.max_us}
        };
    }
    if (!r.paired.is_null()) {
        j["paired"] = r.paired;
    }
    std::cout << j.dump(2) << "\n";
}

static ReplayMetadata collect_metadata(hsa_agent_t agent) {
    ReplayMetadata meta{};

    char name[64] = {};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) == HSA_STATUS_SUCCESS) {
        meta.gpu_arch = name;
    } else {
        meta.gpu_arch = "unknown";
    }

    uint16_t hsa_major = 0, hsa_minor = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &hsa_major) == HSA_STATUS_SUCCESS &&
        hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MINOR, &hsa_minor) == HSA_STATUS_SUCCESS) {
        meta.hsa_version = std::to_string(hsa_major) + "." + std::to_string(hsa_minor);
    } else {
        meta.hsa_version = "unknown";
    }

    auto read_rocm_version = []() -> std::string {
        const char* rocm_path = std::getenv("ROCM_PATH");
        std::vector<std::string> candidates;
        if (rocm_path)
            candidates.push_back(std::string(rocm_path) + "/.info/version");
        candidates.push_back("/opt/rocm/.info/version");
        for (const auto& path : candidates) {
            std::ifstream f(path);
            std::string ver;
            if (f.is_open() && std::getline(f, ver) && !ver.empty())
                return ver;
        }
        return "unknown";
    };
    meta.rocm_version = read_rocm_version();

    meta.pid = getpid();

    return meta;
}

struct RegionMeta {
    uint64_t base;
    size_t size;
    uint64_t aligned_base;
    size_t aligned_size;
    size_t offset;
};

struct RegionRuntime {
    void* reserved;
    size_t size;
    size_t offset;
    uint64_t original_base;
    std::vector<char> blob;
    // KERNCAP_RESTORE_MODE=device: pristine copy of ``blob`` in backing_pool,
    // used as the source of a device-to-device restore before every launch.
    void* pristine = nullptr;
};

// Restore-mode policy.
//
// Every timed launch starts from the captured device state. ``host`` restores
// each region from its pageable host blob (hsa_memory_copy H2D, ~4-8 GB/s), so
// per-launch overhead scales with the capture size. ``device`` (default) keeps
// one pristine copy of every region in the same device pool and restores
// device-to-device. Both modes restore every byte of every region before
// every launch, so the replayed input state is identical.
//
// Restoring device-to-device changes two launch conditions relative to the
// legacy host path, and both shift measured speedups (measured on MI300X):
//   * cache residency: the D2D blit leaves the restored regions warm in
//     L2/MALL, while the H2D DMA does not. Memory-efficient candidates gain
//     more from warm caches (a real 1.20x candidate read 1.23x).
//     KERNCAP_RESTORE_FLUSH_BYTES=N writes N bytes into an unrelated device
//     scratch buffer after the restore, evicting the restored lines.
//   * duty cycle: the host path idles the GPU for tens of milliseconds per
//     launch; back-to-back D2D launches ramp the GPU into a different
//     power/clock state within ~1 s, which hides part of a candidate's cost
//     (an s_nop-slowed 0.977x candidate read 0.982-0.996x).
//     The host sleeps after the restore, before the flush and the timed
//     launch, for max(KERNCAP_RESTORE_IDLE_US, KERNCAP_RESTORE_IDLE_RATIO x
//     (previous launch's kernel time + this restore's time)), keeping the
//     GPU's busy fraction low for long kernels too (a 4.2 ms kernel needed
//     ~10 ms of idle; 2 ms was enough for 0.4 ms kernels).
// Both run strictly before the start event of the timed launch is recorded.
// Defaults apply per requested mode; host mode keeps the legacy behavior.
static constexpr uint64_t kDeviceDefaultRestoreFlushBytes = 512ull << 20;
static constexpr uint64_t kDeviceDefaultRestoreIdleUs = 2000;
static constexpr double kDeviceDefaultRestoreIdleRatio = 2.0;
static constexpr uint64_t kMaxRestoreIdleUs = 10'000'000;
static constexpr double kMaxRestoreIdleRatio = 100.0;

static bool parse_restore_mode(std::string* mode, std::string* error) {
    const char* raw = std::getenv("KERNCAP_RESTORE_MODE");
    std::string value = raw ? raw : "";
    if (value.empty()) value = "device";
    for (auto& c : value) c = static_cast<char>(std::tolower(c));
    if (value != "device" && value != "host") {
        *error = "KERNCAP_RESTORE_MODE must be 'device' or 'host' (got '"
            + std::string(raw ? raw : "") + "')";
        return false;
    }
    *mode = value;
    return true;
}

// Accepts a decimal byte count with an optional binary suffix K/M/G (KiB,
// MiB, GiB). Rejects anything else so a typo cannot silently disable a
// requested flush.
static bool parse_flush_bytes(uint64_t* bytes, std::string* error,
                              uint64_t default_bytes) {
    const char* raw = std::getenv("KERNCAP_RESTORE_FLUSH_BYTES");
    if (!raw || !*raw) {
        *bytes = default_bytes;
        return true;
    }
    std::string value(raw);
    uint64_t scale = 1;
    char last = value.back();
    if (last == 'k' || last == 'K') scale = 1ull << 10;
    else if (last == 'm' || last == 'M') scale = 1ull << 20;
    else if (last == 'g' || last == 'G') scale = 1ull << 30;
    if (scale != 1) value.pop_back();
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        *error = "KERNCAP_RESTORE_FLUSH_BYTES must be a non-negative integer "
                 "byte count with optional K/M/G suffix (got '"
            + std::string(raw) + "')";
        return false;
    }
    errno = 0;
    unsigned long long parsed = std::strtoull(value.c_str(), nullptr, 10);
    if (errno == ERANGE || (scale != 1 && parsed > UINT64_MAX / scale)) {
        *error = "KERNCAP_RESTORE_FLUSH_BYTES overflows";
        return false;
    }
    // hsa_amd_memory_fill writes whole uint32_t words.
    *bytes = (static_cast<uint64_t>(parsed) * scale) & ~uint64_t{3};
    return true;
}

static bool parse_idle_ratio(double* ratio, std::string* error,
                             double default_ratio) {
    const char* raw = std::getenv("KERNCAP_RESTORE_IDLE_RATIO");
    if (!raw || !*raw) {
        *ratio = default_ratio;
        return true;
    }
    std::string value(raw);
    char* end = nullptr;
    errno = 0;
    double parsed = std::strtod(value.c_str(), &end);
    if (errno != 0 || end == value.c_str() || *end != '\0'
        || !std::isfinite(parsed) || parsed < 0.0
        || parsed > kMaxRestoreIdleRatio
        || value.find_first_not_of("0123456789.") != std::string::npos) {
        *error = "KERNCAP_RESTORE_IDLE_RATIO must be a decimal number in "
                 "[0, 100] (got '" + value + "')";
        return false;
    }
    *ratio = parsed;
    return true;
}

static bool parse_idle_us(uint64_t* idle_us, std::string* error,
                          uint64_t default_us) {
    const char* raw = std::getenv("KERNCAP_RESTORE_IDLE_US");
    if (!raw || !*raw) {
        *idle_us = default_us;
        return true;
    }
    std::string value(raw);
    if (value.find_first_not_of("0123456789") != std::string::npos
        || value.size() > 9
        || std::strtoull(value.c_str(), nullptr, 10) > kMaxRestoreIdleUs) {
        *error = "KERNCAP_RESTORE_IDLE_US must be an integer number of "
                 "microseconds in [0, 10000000] (got '" + value + "')";
        return false;
    }
    *idle_us = std::strtoull(value.c_str(), nullptr, 10);
    return true;
}

// Fail closed: a region that is not dumped is simply absent from BOTH the
// baseline and the candidate snapshot, so the comparison silently excludes it
// and still reports pass. The same applies to a short write on a full disk.
static bool dump_output_regions(
    const std::string& output_dir,
    const std::vector<RegionRuntime>& runtime_regions)
{
    if (mkdir(output_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        std::cerr << "Error: cannot create output dir " << output_dir
                  << ": " << std::strerror(errno) << "\n";
        return false;
    }

    for (const auto& rr : runtime_regions) {
        std::vector<char> host_buf(rr.size);
        void* src = static_cast<void*>(
            static_cast<uint8_t*>(rr.reserved) + rr.offset);
        hsa_status_t st = hsa_memory_copy(host_buf.data(), src, rr.size);
        if (st != HSA_STATUS_SUCCESS) {
            std::cerr << "Error: hsa_memory_copy failed for region 0x"
                      << std::hex << rr.original_base << std::dec << "\n";
            return false;
        }

        std::stringstream fname;
        fname << output_dir << "/region_"
              << std::hex << rr.original_base << std::dec << ".bin";
        std::ofstream out(fname.str(), std::ios::binary);
        if (!out) {
            std::cerr << "Error: cannot open " << fname.str() << "\n";
            return false;
        }
        out.write(host_buf.data(), static_cast<std::streamsize>(host_buf.size()));
        out.close();
        if (!out) {
            std::cerr << "Error: short write for " << fname.str() << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {

    if (argc < 2) {
        std::cerr << "Usage: kerncap-replay <capture_dir> "
                     "[--iterations N] [--no-recopy] [--json] "
                     "[--hsaco FILE] [--dump-output] [--hip-launch] "
                     "[--paired-hsaco FILE --paired-blocks N]\n";
        return 1;
    }

    std::string capture_dir = argv[1];

    size_t iterations = 1;
    bool recopy = true;
    bool json_output = false;
    bool dump_output = false;
    bool use_hip = false;
    std::string override_hsaco_path;
    std::string paired_hsaco_path;
    size_t paired_blocks = 0;
    size_t paired_warmup = 20;
    size_t paired_start_index = 0;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--iterations" && i + 1 < argc) {
            try {
                iterations = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "--iterations requires a non-negative integer\n";
                return 1;
            }
        } else if (arg == "--no-recopy") {
            recopy = false;
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg == "--hsaco" && i + 1 < argc) {
            override_hsaco_path = argv[++i];
        } else if (arg == "--dump-output") {
            dump_output = true;
        } else if (arg == "--hip-launch") {
            use_hip = true;
        } else if (arg == "--paired-hsaco" && i + 1 < argc) {
            paired_hsaco_path = argv[++i];
            use_hip = true;
        } else if (arg == "--paired-blocks" && i + 1 < argc) {
            try {
                paired_blocks = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "--paired-blocks requires a non-negative integer\n";
                return 1;
            }
        } else if (arg == "--paired-warmup" && i + 1 < argc) {
            try {
                paired_warmup = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "--paired-warmup requires a non-negative integer\n";
                return 1;
            }
        } else if (arg == "--paired-start-index" && i + 1 < argc) {
            try {
                paired_start_index = std::stoull(argv[++i]);
            } catch (const std::exception&) {
                std::cerr << "--paired-start-index requires a non-negative integer\n";
                return 1;
            }
        }
    }
    if (iterations == 0) {
        std::cerr << "--iterations must be greater than zero\n";
        return 1;
    }
    if (!paired_hsaco_path.empty() && paired_blocks == 0) {
        paired_blocks = 1;
    }
    std::string restore_requested_mode;
    uint64_t restore_flush_requested_bytes = 0;
    uint64_t restore_idle_us = 0;
    double restore_idle_ratio = 0.0;
    uint64_t restore_read_flush_requested_bytes = 0;
    {
        std::string env_error;
        bool mode_ok = parse_restore_mode(&restore_requested_mode, &env_error);
        const bool device_defaults = restore_requested_mode == "device";
        if (!mode_ok ||
            !parse_flush_bytes(&restore_flush_requested_bytes, &env_error,
                               device_defaults ? kDeviceDefaultRestoreFlushBytes : 0) ||
            !parse_idle_us(&restore_idle_us, &env_error,
                           device_defaults ? kDeviceDefaultRestoreIdleUs : 0) ||
            !parse_idle_ratio(&restore_idle_ratio, &env_error,
                              device_defaults ? kDeviceDefaultRestoreIdleRatio : 0.0) ||
            !kerncap::parse_read_flush_bytes(&restore_read_flush_requested_bytes, &env_error,
                                             device_defaults ? kerncap::kDeviceDefaultReadFlushBytes : 0)) {
            std::cerr << env_error << "\n";
            return 1;
        }
    }
    if (paired_hsaco_path.empty() && paired_blocks != 0) {
        std::cerr << "--paired-blocks requires --paired-hsaco\n";
        return 1;
    }

    // ==========================================================
    // STAGE 0: PARSE REGION METADATA (BEFORE hsa_init)
    // ==========================================================

    auto meta_blob = read_file(capture_dir + "/memory_regions.json");
    if (meta_blob.empty()) {
        std::cerr << "memory_regions.json not found in " << capture_dir << "\n";
        return 1;
    }

    std::string contents(meta_blob.begin(), meta_blob.end());

    std::vector<RegionMeta> regions;

    nlohmann::json regions_json = nlohmann::json::parse(contents, nullptr, /*exceptions=*/false);
    if (regions_json.is_discarded()) {
        std::cerr << "Failed to parse memory_regions.json\n";
        return 1;
    }

    auto regions_array = regions_json.find("regions");
    if (regions_array == regions_json.end() || !regions_array->is_array()) {
        std::cerr << "memory_regions.json missing \"regions\" array\n";
        return 1;
    }

    for (const auto& entry : *regions_array) {
        if (!entry.is_object() || !entry.contains("base")
            || !entry["base"].is_number_unsigned()
            || !entry.contains("size")
            || !entry["size"].is_number_unsigned()) {
            std::cerr << "memory_regions.json contains an invalid region entry\n";
            return 1;
        }
        uint64_t region_base = entry["base"].get<uint64_t>();
        size_t   size        = entry["size"].get<size_t>();
        if (size == 0 || region_base > UINT64_MAX - size) {
            std::cerr << "memory_regions.json contains an empty or overflowing region\n";
            return 1;
        }

        const size_t page = 4096;
        uint64_t aligned_base = region_base & ~(page - 1);
        uint64_t end_addr     = region_base + size;
        uint64_t aligned_end  = (end_addr + page - 1) & ~(page - 1);
        size_t   aligned_size = aligned_end - aligned_base;
        size_t   offset       = region_base - aligned_base;

        regions.push_back({region_base, size, aligned_base, aligned_size, offset});
    }

    if (regions.empty()) {
        std::cerr << "No memory regions found in memory_regions.json\n";
        return 1;
    }

    std::cerr << "Stage 0: parsed " << regions.size() << " regions\n";
    std::cerr.flush();

    // ==========================================================
    // STAGE 0.5: PRE-MMAP TO STEER ROCr SVM APERTURE
    // ==========================================================

    // Each placeholder is held until immediately before its own Stage 3
    // reserve. Releasing all of them right after hsa_init let ROCr's own
    // agent/pool/metadata allocations land in the freed capture ranges, and
    // the later fixed-address reserve then failed on every GPU.
    struct PreMap { void* addr = nullptr; size_t size = 0; };
    std::vector<PreMap> premaps(regions.size());
    size_t premapped = 0;

    for (size_t ri = 0; ri < regions.size(); ++ri) {
        const auto& r = regions[ri];
        void* addr = mmap(reinterpret_cast<void*>(r.aligned_base),
                          r.aligned_size,
                          PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                          -1,
                          0);
        if (addr == MAP_FAILED || addr != reinterpret_cast<void*>(r.aligned_base)) {
            if (addr != MAP_FAILED) munmap(addr, r.aligned_size);
            std::cerr << "Stage 0.5: capture range already occupied before "
                         "hsa_init at 0x" << std::hex << r.aligned_base
                      << std::dec << " size=" << r.aligned_size << "\n";
            continue;
        }
        premaps[ri] = {addr, r.aligned_size};
        ++premapped;
    }
    auto release_premap = [&premaps](size_t ri) {
        if (premaps[ri].addr) {
            munmap(premaps[ri].addr, premaps[ri].size);
            premaps[ri] = {};
        }
    };

    // ==========================================================
    // STAGE 1: INIT HSA
    // ==========================================================

    std::cerr << "Stage 0.5: pre-mmap done (" << premapped << " premaps)\n";
    std::cerr.flush();

    if (hsa_init() != HSA_STATUS_SUCCESS) {
        std::cerr << "hsa_init failed\n";
        return 1;
    }

    std::cerr << "Stage 1: hsa_init done\n";
    std::cerr.flush();

    // HIP_VISIBLE_DEVICES does not filter hsa_iterate_agents. When ROCR has not
    // already filtered the agent list, select the matching physical HSA ordinal
    // so HIP Module API launches and VA-faithful allocations target one GPU.
    GpuSelection gpu_selection{};
    if (!std::getenv("ROCR_VISIBLE_DEVICES")) {
        const char* hip_visible = std::getenv("HIP_VISIBLE_DEVICES");
        if (hip_visible && *hip_visible) {
            std::string first_visible(hip_visible);
            if (auto comma = first_visible.find(',');
                comma != std::string::npos) {
                first_visible.resize(comma);
            }
            char* end = nullptr;
            unsigned long ordinal = std::strtoul(
                first_visible.c_str(), &end, 10);
            if (end && *end == '\0') {
                gpu_selection.target_ordinal = static_cast<size_t>(ordinal);
            } else {
                std::cerr << "HIP_VISIBLE_DEVICES first entry must be a numeric "
                             "physical ordinal when ROCR_VISIBLE_DEVICES is unset: "
                          << first_visible << "\n";
                return 1;
            }
        }
    }
    hsa_iterate_agents(find_gpu, &gpu_selection);
    if (!gpu_selection.found) {
        std::cerr << "No HSA GPU agent matched requested ordinal "
                  << gpu_selection.target_ordinal << "\n";
        return 1;
    }
    hsa_iterate_agents(find_cpu, nullptr);

    std::cerr << "Stage 1: GPU agent found\n";
    std::cerr.flush();

    ReplayResult result{};
    result.metadata = collect_metadata(g_gpu_agent);
    result.iterations = iterations;
    result.recopy = recopy;
    result.launch_backend = !paired_hsaco_path.empty()
        ? "hip-abi-paired"
        : (use_hip ? "hip-abi" : "hsa");

    // ==========================================================
    // STAGE 2: SELECT BACKING POOL
    // ==========================================================

    hsa_amd_memory_pool_t backing_pool{};
    bool found_pool = false;

    auto pool_cb = [](hsa_amd_memory_pool_t pool, void* data) {
        auto* ctx = reinterpret_cast<std::pair<hsa_amd_memory_pool_t*, bool*>*>(data);
        hsa_amd_segment_t segment;
        hsa_amd_memory_pool_get_info(pool,
            HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
            &segment);
        bool alloc_allowed = false;
        hsa_amd_memory_pool_get_info(pool,
            HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
            &alloc_allowed);

        if (segment == HSA_AMD_SEGMENT_GLOBAL && alloc_allowed) {
            *ctx->first = pool;
            *ctx->second = true;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    };

    std::pair<hsa_amd_memory_pool_t*, bool*> pool_ctx{&backing_pool, &found_pool};
    hsa_amd_agent_iterate_memory_pools(g_gpu_agent, pool_cb, &pool_ctx);

    if (!found_pool) {
        std::cerr << "No suitable memory pool found\n";
        return 1;
    }

    std::cerr << "Stage 2: backing pool found\n";
    std::cerr.flush();

    // Kernarg pool placement preference (matches HIP/CLR convention on
    // production discrete GPUs):
    //
    //   Tier 1: GPU-agent KERNARG_INIT pool       -- device-local, CPU-writable,
    //                                                dispatch-readable. Present on
    //                                                AIE agents today; ROCr is
    //                                                expected to expose this for
    //                                                GPU agents going forward.
    //   Tier 2: GPU-agent coarse-grain pool       -- HIP's path on current
    //                                                discrete GPUs. Keeps kernargs
    //                                                on-device for low dispatch
    //                                                latency. NOT CPU-writable via
    //                                                plain memcpy on RDNA dGPUs --
    //                                                must be populated via
    //                                                hsa_memory_copy (DMA), like
    //                                                the backing_pool regions.
    //   Tier 3: CPU-agent KERNARG_INIT pool       -- historical / safe fallback.
    //                                                Kernargs live in host-pinned
    //                                                memory; GPU reads them across
    //                                                PCIe per dispatch.
    //
    // Tier 2 reuses backing_pool: it is the GPU agent's first runtime-allocable
    // global pool, which on AMD platforms is coarse-grained. Allocation from
    // backing_pool was already validated above (RUNTIME_ALLOC_ALLOWED), so
    // tier 2 is essentially always available; tier 3 is reached only if both
    // GPU paths fail at allocation time.
    enum class KernargPoolTier {
        GPU_KERNARG,
        GPU_COARSE_GRAIN,
        CPU_KERNARG,
    };

    auto kernarg_init_cb = [](hsa_amd_memory_pool_t pool, void* data) {
        auto* ctx = reinterpret_cast<std::pair<hsa_amd_memory_pool_t*, bool*>*>(data);
        hsa_amd_segment_t segment;
        hsa_amd_memory_pool_get_info(pool,
            HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
        if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

        uint32_t flags = 0;
        hsa_amd_memory_pool_get_info(pool,
            HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
        if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) {
            *ctx->first = pool;
            *ctx->second = true;
            return HSA_STATUS_INFO_BREAK;
        }
        return HSA_STATUS_SUCCESS;
    };

    hsa_amd_memory_pool_t gpu_kernarg_pool{};
    bool has_gpu_kernarg = false;
    std::pair<hsa_amd_memory_pool_t*, bool*> gpu_kctx{&gpu_kernarg_pool, &has_gpu_kernarg};
    hsa_amd_agent_iterate_memory_pools(g_gpu_agent, kernarg_init_cb, &gpu_kctx);

    // Look up CPU-agent KERNARG_INIT preemptively so we can fall back at
    // allocation time without re-iterating.
    hsa_amd_memory_pool_t cpu_kernarg_pool{};
    bool has_cpu_kernarg = false;
    std::pair<hsa_amd_memory_pool_t*, bool*> cpu_kctx{&cpu_kernarg_pool, &has_cpu_kernarg};
    hsa_amd_agent_iterate_memory_pools(g_cpu_agent, kernarg_init_cb, &cpu_kctx);

    // Pick the initial tier: prefer GPU-kernarg if available, otherwise
    // GPU-coarse-grain (== backing_pool). CPU-kernarg is reserved as an
    // allocation-time fallback below.
    hsa_amd_memory_pool_t kernarg_pool;
    KernargPoolTier kernarg_tier;
    if (has_gpu_kernarg) {
        kernarg_pool = gpu_kernarg_pool;
        kernarg_tier = KernargPoolTier::GPU_KERNARG;
    } else {
        kernarg_pool = backing_pool;
        kernarg_tier = KernargPoolTier::GPU_COARSE_GRAIN;
    }

    auto kernarg_tier_name = [](KernargPoolTier t) -> const char* {
        switch (t) {
            case KernargPoolTier::GPU_KERNARG:      return "GPU-kernarg";
            case KernargPoolTier::GPU_COARSE_GRAIN: return "GPU-coarse-grain";
            case KernargPoolTier::CPU_KERNARG:      return "CPU-kernarg";
        }
        return "unknown";
    };

    std::cerr << "Stage 2: kernarg pool selected (tier: "
              << kernarg_tier_name(kernarg_tier) << ")\n";
    std::cerr.flush();

    // ==========================================================
    // STAGE 3: STRICT RESERVE + MAP (NO COPY YET)
    // ==========================================================

    std::vector<RegionRuntime> runtime_regions;

    for (size_t ri = 0; ri < regions.size(); ++ri) {
        const auto& r = regions[ri];

        std::cerr << "Stage 3: region " << ri + 1 << "/" << regions.size()
                  << " base=0x" << std::hex << r.base << std::dec
                  << " size=" << r.size << "\n";
        std::cerr.flush();

        void* reserved = nullptr;
        release_premap(ri);

        if (hsa_amd_vmem_address_reserve(&reserved,
                                         r.aligned_size,
                                         r.aligned_base,
                                         0) != HSA_STATUS_SUCCESS ||
            reinterpret_cast<uint64_t>(reserved) != r.aligned_base) {

            std::cerr << "Relocation detected or reserve failed at 0x"
                      << std::hex << r.base << std::dec << "\n";
            return 1;
        }

        hsa_amd_vmem_alloc_handle_t handle{};
        if (hsa_amd_vmem_handle_create(backing_pool,
                                       r.aligned_size,
                                       (hsa_amd_memory_type_t)0,
                                       0,
                                       &handle) != HSA_STATUS_SUCCESS) {
            std::cerr << "vmem_handle_create failed for region 0x"
                      << std::hex << r.base << std::dec << "\n";
            return 1;
        }

        if (hsa_amd_vmem_map(reserved,
                             r.aligned_size,
                             0,
                             handle,
                             0) != HSA_STATUS_SUCCESS) {
            std::cerr << "vmem_map failed for region 0x"
                      << std::hex << r.base << std::dec << "\n";
            return 1;
        }

        hsa_amd_memory_access_desc_t access[2]{};
        access[0].agent_handle = g_gpu_agent;
        access[0].permissions = HSA_ACCESS_PERMISSION_RW;
        access[1].agent_handle = g_cpu_agent;
        access[1].permissions = HSA_ACCESS_PERMISSION_RW;
        hsa_status_t set_access_status =
            hsa_amd_vmem_set_access(reserved, r.aligned_size, access, 2);
        if (set_access_status != HSA_STATUS_SUCCESS) {
            std::cerr << "vmem_set_access failed for region 0x"
                      << std::hex << r.base << std::dec
                      << " while enabling GPU+CPU RW access (status="
                      << static_cast<int>(set_access_status)
                      << "). Ensure a valid CPU agent is available for host-side "
                      << "access to mapped replay memory.\n";
            return 1;
        }

        std::stringstream fname;
        fname << capture_dir << "/memory/region_"
              << std::hex << r.base << ".bin";

        std::vector<char> blob = read_file(fname.str());

        if (blob.size() != r.size) {
            std::cerr << "Error: memory blob size mismatch for " << fname.str()
                      << ": expected " << r.size << ", got " << blob.size()
                      << "\n";
            return 1;
        }

        runtime_regions.push_back({
            reserved,
            r.size,
            r.offset,
            r.base,
            std::move(blob)
        });
    }

    // ==========================================================
    // STAGE 4: LOAD EXECUTABLE
    // ==========================================================

    // In paired mode --hsaco optionally overrides module A. This permits a
    // reciprocal role-swap measurement (ref->candidate and candidate->ref)
    // that cancels stable module-load/code-cache slot bias.
    std::string hsaco_path = override_hsaco_path.empty()
        ? (capture_dir + "/kernel.hsaco")
        : override_hsaco_path;

    result.hsaco_path = hsaco_path;

    // Parse dispatch metadata FIRST so we have the mangled name for HIP
    auto dispatch_blob = read_file(capture_dir + "/dispatch.json");
    std::string dcontents(dispatch_blob.begin(), dispatch_blob.end());

    nlohmann::json dispatch = nlohmann::json::parse(dcontents, nullptr, /*exceptions=*/false);
    if (dispatch.is_discarded()) {
        std::cerr << "Failed to parse dispatch.json\n";
        return 1;
    }

    auto get_str = [&](const char* key) -> std::string {
        auto it = dispatch.find(key);
        if (it == dispatch.end() || !it->is_string()) return "unknown";
        return it->get<std::string>();
    };

    auto get_uint = [&](const char* key) -> uint32_t {
        auto it = dispatch.find(key);
        if (it == dispatch.end() || !it->is_number()) return 0;
        return it->get<uint32_t>();
    };

    std::string demangled = get_str("demangled_name");
    std::string mangled   = get_str("mangled_name");

    hipModule_t hip_module = nullptr;
    hipFunction_t hip_function = nullptr;
    hipModule_t paired_hip_module = nullptr;
    hipFunction_t paired_hip_function = nullptr;
    hsa_executable_t executable;
    hsa_executable_symbol_t kernel_symbol{};

    if (use_hip) {
        hipError_t hip_init_status = hipInit(0);
        if (hip_init_status != hipSuccess) {
             std::cerr << "hipInit failed: "
                       << hipGetErrorString(hip_init_status) << "\n";
             return 1;
        }
        hipDevice_t device;
        if (hipDeviceGet(&device, 0) != hipSuccess) {
             std::cerr << "hipDeviceGet failed\n";
             return 1;
        }
        if (hipSetDevice(0) != hipSuccess) {
             std::cerr << "hipSetDevice failed\n";
             return 1;
        }
        auto load_hip_kernel = [&](const std::string& path,
                                   hipModule_t* module,
                                   hipFunction_t* function) -> bool {
            std::vector<char> hsaco = read_file(path);
            if (hsaco.empty()) {
                std::cerr << "Failed to open HSACO: " << path << "\n";
                return false;
            }
            hipError_t st = hipModuleLoadData(module, hsaco.data());
            if (st != hipSuccess) {
                std::cerr << "Failed to load module via HIP: " << path << "\n";
                std::cerr << "Error: " << hipGetErrorString(st) << "\n";
                return false;
            }
            auto try_hip_name = [&](const std::string& name) -> hipError_t {
                if (!kerncap::is_hip_kernel_name(name)) {
                    return hipErrorNotFound;
                }
                return hipModuleGetFunction(function, *module, name.c_str());
            };
            std::string resolved;
            st = hipErrorNotFound;
            for (const auto& name : kerncap::symbol_lookup_names(mangled)) {
                st = try_hip_name(name);
                if (st == hipSuccess) {
                    resolved = kerncap::strip_kd_suffix(name);
                    break;
                }
            }
            if (st != hipSuccess) {
                auto kinfos = kerncap::parse_kernarg_metadata(
                    hsaco.data(), hsaco.size());
                for (const auto& info : kinfos) {
                    if (!kerncap::symbols_related(info.name, mangled) &&
                        !kerncap::symbols_related(info.symbol, mangled)) {
                        continue;
                    }
                    st = try_hip_name(kerncap::strip_kd_suffix(info.name));
                    if (st != hipSuccess) {
                        st = try_hip_name(kerncap::strip_kd_suffix(info.symbol));
                    }
                    if (st == hipSuccess) {
                        resolved = kerncap::strip_kd_suffix(
                            info.name.empty() ? info.symbol : info.name);
                        break;
                    }
                }
            }
            if (st != hipSuccess) {
                std::cerr << "Failed to get function via HIP: " << mangled
                          << " from " << path << "\n";
                std::cerr << "Error: " << hipGetErrorString(st) << "\n";
                return false;
            }
            if (resolved != mangled) {
                std::cerr << "Resolved HIP kernel '" << mangled << "' -> '"
                          << resolved << "' in " << path << "\n";
            } else {
                std::cerr << "Loaded kernel via HIP: " << mangled
                          << " from " << path << "\n";
            }
            return true;
        };

        if (!load_hip_kernel(hsaco_path, &hip_module, &hip_function)) {
            return 1;
        }
        if (!paired_hsaco_path.empty() &&
            !load_hip_kernel(paired_hsaco_path,
                             &paired_hip_module,
                             &paired_hip_function)) {
            return 1;
        }
    } else {
        std::vector<char> hsaco = read_file(hsaco_path);
        if (hsaco.empty()) {
            std::cerr << "Failed to open HSACO: " << hsaco_path << "\n";
            return 1;
        }

        hsa_code_object_reader_t reader{};
        hsa_status_t code_status = hsa_code_object_reader_create_from_memory(
            hsaco.data(), hsaco.size(), &reader);
        if (code_status != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to create HSA code object reader (status="
                      << code_status << ")\n";
            return 1;
        }

        code_status = hsa_executable_create(
            HSA_PROFILE_FULL, HSA_EXECUTABLE_STATE_UNFROZEN,
            nullptr, &executable);
        if (code_status != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to create HSA executable (status="
                      << code_status << ")\n";
            return 1;
        }

        code_status = hsa_executable_load_agent_code_object(
            executable, g_gpu_agent, reader, nullptr, nullptr);
        if (code_status != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to load HSA code object (status="
                      << code_status << ")\n";
            return 1;
        }

        code_status = hsa_executable_freeze(executable, nullptr);
        if (code_status != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to freeze HSA executable (status="
                      << code_status << ")\n";
            return 1;
        }

        // Resolve the kernel symbol by mangled name from dispatch.json.
        // The HSACO may contain many kernel variants (e.g., template
        // instantiations); we must select the exact one that was dispatched.
        bool symbol_found = false;

        if (mangled != "unknown" && !mangled.empty()) {
            for (const auto& name : kerncap::symbol_lookup_names(mangled)) {
                const std::string kd_name =
                    kerncap::strip_kd_suffix(name) + ".kd";
                hsa_status_t sym_st = hsa_executable_get_symbol_by_name(
                    executable, kd_name.c_str(), &g_gpu_agent, &kernel_symbol);
                if (sym_st == HSA_STATUS_SUCCESS) {
                    symbol_found = true;
                    std::cerr << "Resolved kernel by name: " << kd_name << "\n";
                    break;
                }
            }
            if (!symbol_found) {
                std::cerr << "Warning: could not resolve '" << mangled
                          << "' (including Triton _impl aliases), "
                             "falling back to symbol iteration\n";
            }
        }

        if (!symbol_found) {
            hsa_executable_iterate_symbols(executable,
                [](hsa_executable_t,
                   hsa_executable_symbol_t sym,
                   void* data) -> hsa_status_t {
                    uint32_t type;
                    hsa_executable_symbol_get_info(sym,
                        HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
                        &type);
                    if (type == HSA_SYMBOL_KIND_KERNEL) {
                        *reinterpret_cast<hsa_executable_symbol_t*>(data) = sym;
                        return HSA_STATUS_INFO_BREAK;
                    }
                    return HSA_STATUS_SUCCESS;
                },
                &kernel_symbol);
            std::cerr << "Warning: using first kernel symbol (HSACO has multiple kernels)\n";
        }
    }

    uint64_t kernel_object = 0;
    uint32_t kernarg_size = 0;
    uint32_t group_segment = 0;
    uint32_t private_segment = 0;

    if (use_hip) {
        // HIP's module API does not expose kernarg size. Prefer the
        // authoritative AMDGPU-note value captured in metadata.json because
        // older dispatch.json files may contain a guessed 4096-byte value.
        auto meta_blob_for_kernarg = read_file(capture_dir + "/metadata.json");
        if (!meta_blob_for_kernarg.empty()) {
            nlohmann::json mj = nlohmann::json::parse(
                std::string(meta_blob_for_kernarg.begin(),
                            meta_blob_for_kernarg.end()),
                nullptr, /*exceptions=*/false);
            if (!mj.is_discarded()) {
                auto it = mj.find("kernarg_segment_size_meta");
                if (it != mj.end() && it->is_number()) {
                    kernarg_size = it->get<uint32_t>();
                }
            }
        }
        if (kernarg_size == 0) {
            kernarg_size = get_uint("kernarg_size");
        }
        if (kernarg_size == 0) {
            std::cerr << "Fatal: HIP replay cannot determine kernarg_size from "
                         "metadata.json or dispatch.json\n";
            return 1;
        }
        group_segment = get_uint("group_segment_size");
        private_segment = get_uint("private_segment_size");

        // HIP's module API does not expose the kernarg segment size. Verify
        // every non-captured module against its own AMDGPU metadata before
        // passing captured argument bytes to it.
        auto verify_hip_abi = [&](const std::string& path) -> bool {
            if (path.empty()) return true;
            std::vector<char> blob = read_file(path);
            auto kinfos = kerncap::parse_kernarg_metadata(
                blob.data(), blob.size());
            auto ki = kerncap::find_kernarg_metadata(kinfos, mangled);
            uint32_t variant_size =
                ki.has_value() ? ki->kernarg_segment_size : 0;
            if (variant_size == 0 || variant_size != kernarg_size) {
                std::cerr << "Fatal: HIP ABI module " << path
                          << " declares kernarg_size=" << variant_size
                          << ", captured dispatch requires " << kernarg_size
                          << "; refusing an ABI-unsafe launch\n";
                return false;
            }
            return true;
        };
        if (!verify_hip_abi(hsaco_path) ||
            !verify_hip_abi(paired_hsaco_path)) {
            return 1;
        }
    } else {
        hsa_executable_symbol_get_info(kernel_symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
            &kernel_object);
        hsa_status_t kernarg_query_st = hsa_executable_symbol_get_info(
            kernel_symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
            &kernarg_size);
        hsa_executable_symbol_get_info(kernel_symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
            &group_segment);
        hsa_executable_symbol_get_info(kernel_symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
            &private_segment);

        // kernarg_size may be 0 for assembly-origin kernels whose .kd
        // doesn't expose the standard symbol attribute (notably Tensile-
        // generated rocBLAS GEMMs). Fall back to the AMDGPU-note value
        // from metadata.json first (strictly authoritative -- read from
        // the same code object's .kernarg_segment_size note), then to
        // dispatch.json's kernarg_size as a last resort.
        //
        // metadata.json is preferred over dispatch.json because old
        // captures from pre-fix kerncap versions wrote a guessed 4096
        // into dispatch.json, while metadata.json's value has always
        // been parsed authoritatively. Trusting dispatch.json first
        // would silently propagate that historical bug.
        //
        // Special case: if the user supplied --hsaco for a recompiled
        // variant, falling back silently to the captured kernarg size
        // would substitute possibly-wrong-ABI bytes into the variant's
        // launch. Escalate to a hard error in that case.
        bool kernarg_query_failed =
            (kernarg_query_st != HSA_STATUS_SUCCESS) || (kernarg_size == 0);
        if (kernarg_query_failed) {
            uint32_t fallback_size = 0;
            std::string fallback_source;

            auto meta_blob_for_kernarg = read_file(capture_dir + "/metadata.json");
            if (!meta_blob_for_kernarg.empty()) {
                nlohmann::json mj = nlohmann::json::parse(
                    std::string(meta_blob_for_kernarg.begin(),
                                meta_blob_for_kernarg.end()),
                    nullptr, /*exceptions=*/false);
                if (!mj.is_discarded()) {
                    auto it = mj.find("kernarg_segment_size_meta");
                    if (it != mj.end() && it->is_number()) {
                        fallback_size = it->get<uint32_t>();
                        fallback_source = "metadata.json (AMDGPU note)";
                    }
                }
            }

            if (fallback_size == 0) {
                uint32_t dispatch_kernarg = get_uint("kernarg_size");
                if (dispatch_kernarg > 0) {
                    fallback_size = dispatch_kernarg;
                    fallback_source = "dispatch.json";
                }
            }

            if (fallback_size == 0) {
                std::cerr << "Fatal: cannot determine kernarg_size from HSACO "
                             "(symbol query unavailable), dispatch.json, or "
                             "metadata.json. Capture is unusable; re-capture "
                             "with a kerncap version that records "
                             "kernarg_segment_size_meta.\n";
                return 1;
            }

            if (!override_hsaco_path.empty()) {
                // The variant may itself be an assembly-origin kernel whose
                // .kd doesn't expose the HSA kernarg symbol attribute either
                // (e.g. aiter hand-written asm kernels) -- yet its AMDGPU note
                // declares a .kernarg_segment_size. The co2s patch route
                // splices optimized .text into the original .co and preserves
                // KD/metadata/.args verbatim, so an ABI-identical variant is
                // the norm. Parse the variant's OWN note and accept the
                // captured size only when the variant independently agrees on
                // it; a disagreement (or a missing note) is a genuine ABI
                // hazard and still hard-errors.
                uint32_t variant_note_size = 0;
                std::vector<char> variant_hsaco = read_file(hsaco_path);
                if (!variant_hsaco.empty()) {
                    auto kinfos = kerncap::parse_kernarg_metadata(
                        variant_hsaco.data(), variant_hsaco.size());
                    auto ki = kerncap::find_kernarg_metadata(kinfos, mangled);
                    if (ki.has_value())
                        variant_note_size = ki->kernarg_segment_size;
                }

                if (variant_note_size == 0 ||
                    variant_note_size != fallback_size) {
                    std::cerr << "Fatal: --hsaco variant ("
                              << override_hsaco_path
                              << ") exposes no kernarg_size via HSA symbol "
                                 "query";
                    if (variant_note_size == 0) {
                        std::cerr << " and its AMDGPU note declares no "
                                     ".kernarg_segment_size for '" << mangled
                                  << "' either";
                    } else {
                        std::cerr << " and its AMDGPU note .kernarg_segment_size"
                                     " (" << variant_note_size
                                  << ") disagrees with the captured "
                                  << fallback_size << " bytes from "
                                  << fallback_source;
                    }
                    std::cerr << " -- the variant may have a different ABI. "
                                 "Re-assemble the variant with proper AMDGPU "
                                 "metadata (.kernarg_segment_size), e.g. via "
                                 "the co2s patch route.\n";
                    return 1;
                }

                std::cerr << "Note: --hsaco variant kernarg_size unavailable "
                             "via HSA symbol query; variant AMDGPU note agrees "
                             "with captured " << fallback_size << " bytes from "
                          << fallback_source << " -- accepting (ABI-identical "
                             "assembly-origin kernel).\n";
                kernarg_size = fallback_size;
            } else {
                std::cerr << "Note: HSACO kernarg_size unavailable; using "
                          << fallback_size << " bytes from " << fallback_source
                          << " (assembly-origin kernel).\n";
                kernarg_size = fallback_size;
            }
        }
    }

    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {1, 1, 1};
    if (auto it = dispatch.find("grid"); it != dispatch.end() && it->is_array()) {
        for (int i = 0; i < 3 && i < static_cast<int>(it->size()); ++i)
            grid[i] = (*it)[i].get<uint32_t>();
    }
    if (auto it = dispatch.find("block"); it != dispatch.end() && it->is_array()) {
        for (int i = 0; i < 3 && i < static_cast<int>(it->size()); ++i)
            block[i] = (*it)[i].get<uint32_t>();
    }

    uint32_t dispatch_group_seg   = get_uint("group_segment_size");
    uint32_t dispatch_private_seg = get_uint("private_segment_size");
    if (dispatch_group_seg > group_segment)
        group_segment = dispatch_group_seg;
    if (dispatch_private_seg > private_segment)
        private_segment = dispatch_private_seg;

    if (demangled != "unknown") {
        auto pos = demangled.find(" [");
        if (pos != std::string::npos) {
            result.kernel_name = demangled.substr(0, pos);
        } else {
            result.kernel_name = demangled;
        }
    } else if (mangled != "unknown") {
        result.kernel_name = mangled;
    } else {
        result.kernel_name = "unknown";
    }

    // ==========================================================
    // STAGE 4.5: RESTORE MODULE-SCOPE VARIABLES
    // ==========================================================
    //
    // Kokkos's hip_parallel_launch_constant_memory<...> launchers (LAMMPS
    // TagPairEAMKernelC, SPARTA, ExaMPM) carry their View pointers and
    // scalars in the HSACO module variable
    // ``kokkos_impl_hip_constant_memory_buffer``, populated at runtime by
    // hipMemcpyToSymbol. Without restoring these bytes the kernel reads
    // NULL ``View::m_data`` and faults at (nil).
    //
    // module_variables.json is optional: older captures (or captures with
    // ``KERNCAP_DISABLE_VARIABLE_SNAPSHOT=1``) won't have it, in which
    // case we silently no-op for back-compat.
    struct ModuleVarRestore {
        std::string name;
        uint64_t addr;        // baseline-module / HSA executable address
        uint64_t paired_addr; // candidate-module address in paired HIP mode
        size_t   captured;    // bytes in the on-disk blob
        size_t   current;     // bytes the loaded variable actually has
        size_t   paired_current;
        std::vector<char> blob;
    };
    std::vector<ModuleVarRestore> module_var_restores;

    {
        // Identify the captured kernel's executable so we can filter the
        // module-variable manifest to entries from THAT executable. Without
        // this, a capture that observed many Kokkos kernels (LAMMPS,
        // SPARTA, etc.) writes one ``kokkos_impl_hip_constant_memory_buffer``
        // entry per executable, all with the SAME symbol name but DIFFERENT
        // blob contents. Since only one HSACO is loaded at replay time,
        // ``hsa_executable_get_symbol_by_name`` resolves them all to the
        // SAME address; the last entry in JSON order silently stomps the
        // correct blob, leaving the kernel's __constant__ View pointers
        // pointing into the wrong kernel's data and faulting at (nil).
        //
        // The captured kernel's executable sha256 is recorded in
        // metadata.json (``hsaco_sha256``). It is required only when a
        // module-variable manifest contains entries; captures without module
        // variables retain backward-compatible no-op behavior.
        std::string captured_exec_sha;
        {
            auto meta_blob = read_file(capture_dir + "/metadata.json");
            if (!meta_blob.empty()) {
                std::string mtext(meta_blob.begin(), meta_blob.end());
                nlohmann::json mjson = nlohmann::json::parse(
                    mtext, nullptr, /*exceptions=*/false);
                if (!mjson.is_discarded()) {
                    auto sit = mjson.find("hsaco_sha256");
                    if (sit != mjson.end() && sit->is_string()) {
                        captured_exec_sha = sit->get<std::string>();
                    }
                }
            }
        }

        std::vector<char> mvbuf = read_file(capture_dir + "/module_variables.json");
        if (!mvbuf.empty()) {
            std::string mvtext(mvbuf.begin(), mvbuf.end());
            nlohmann::json mvjson = nlohmann::json::parse(
                mvtext, nullptr, /*exceptions=*/false);
            if (mvjson.is_discarded()) {
                std::cerr << "Stage 4.5: module_variables.json is malformed; "
                             "refusing incomplete state restore\n";
                return 1;
            } else {
                if (mvjson.value("schema_version", 1) >= 2
                    && !mvjson.value("complete", true)) {
                    std::cerr << "Stage 4.5: module-variable capture is marked "
                                 "incomplete: "
                              << mvjson.value(
                                     "capture_error",
                                     std::string{"unspecified capture error"})
                              << "\n";
                    return 1;
                }
                auto entries_it = mvjson.find("variables");
                if (entries_it != mvjson.end() && entries_it->is_array()) {
                    size_t total = entries_it->size();
                    size_t restored = 0;
                    size_t filtered_out = 0;
                    size_t skipped_anchor = 0;
                    bool has_exec_index = mvjson.contains("executables");
                    bool captured_exec_listed = false;
                    if (has_exec_index) {
                        const auto& executables = mvjson["executables"];
                        if (!executables.is_array()) {
                            std::cerr << "Stage 4.5: module-variable executable "
                                         "index is not an array\n";
                            return 1;
                        }
                        for (const auto& executable_sha : executables) {
                            if (!executable_sha.is_string()) {
                                std::cerr << "Stage 4.5: module-variable executable "
                                             "index contains a non-string entry\n";
                                return 1;
                            }
                            if (executable_sha.get<std::string>()
                                == captured_exec_sha) {
                                captured_exec_listed = true;
                            }
                        }
                    }
                    if ((total > 0 || has_exec_index)
                        && captured_exec_sha.empty()) {
                        std::cerr
                            << "Stage 4.5: module_variables.json has indexed state but "
                               "metadata.json is missing 'hsaco_sha256'; cannot "
                               "safely select restores\n";
                        return 1;
                    }
                    if (has_exec_index && !captured_exec_listed) {
                        std::cerr
                            << "Stage 4.5: captured executable "
                            << captured_exec_sha
                            << " is absent from module-variable executable index; "
                               "refusing inconsistent capture\n";
                        return 1;
                    }
                    for (const auto& entry : *entries_it) {
                        std::string name = entry.value("name", std::string{});
                        size_t captured_size = entry.value("size", size_t{0});
                        std::string blob_rel = entry.value("blob", std::string{});
                        std::string entry_exec_sha =
                            entry.value("executable_sha256", std::string{});
                        if (name.empty() || captured_size == 0 || blob_rel.empty()) {
                            std::cerr << "Stage 4.5: invalid module variable entry; "
                                         "refusing incomplete state restore\n";
                            return 1;
                        }
                        if (entry_exec_sha.empty()) {
                            std::cerr << "Stage 4.5: variable '" << name
                                      << "' has no executable_sha256; refusing "
                                         "ambiguous restore\n";
                            return 1;
                        }

                        // `__hip_cuid_<hash>` is a 1-byte per-translation-unit
                        // anchor hipcc emits for fat-binary registration; device
                        // code never reads it. A candidate assembled from `.s`
                        // has no translation unit and so legitimately lacks it —
                        // its absence carries no ABI information. Real
                        // `__device__` globals still fail closed below.
                        if (name.rfind("__hip_cuid_", 0) == 0) {
                            ++skipped_anchor;
                            continue;
                        }

                        // Only restore variables that belong to the captured
                        // kernel's executable. Other entries describe symbols
                        // from sibling Kokkos kernels and would alias onto the
                        // same loaded address with incorrect bytes.
                        if (!captured_exec_sha.empty() &&
                            !entry_exec_sha.empty() &&
                            entry_exec_sha != captured_exec_sha) {
                            ++filtered_out;
                            continue;
                        }

                        // Look up the symbol's current device address.
                        // HIP path uses hipModuleGetGlobal because the
                        // hsa_executable_t isn't directly exposed; HSA
                        // path goes through hsa_executable_get_symbol_by_name.
                        uint64_t addr = 0;
                        uint64_t paired_addr = 0;
                        size_t   current_size = 0;
                        size_t   paired_current_size = 0;
                        if (use_hip) {
                            hipDeviceptr_t dptr = nullptr;
                            size_t bytes = 0;
                            hipError_t st = hipModuleGetGlobal(
                                &dptr, &bytes, hip_module, name.c_str());
                            if (st != hipSuccess) {
                                std::cerr << "Stage 4.5: symbol '" << name
                                          << "' not found in loaded module ("
                                          << hipGetErrorString(st)
                                          << "); refusing incomplete restore\n";
                                return 1;
                            }
                            addr = reinterpret_cast<uint64_t>(dptr);
                            current_size = bytes;
                            if (!paired_hsaco_path.empty()) {
                                hipDeviceptr_t paired_dptr = nullptr;
                                size_t paired_bytes = 0;
                                st = hipModuleGetGlobal(
                                    &paired_dptr, &paired_bytes,
                                    paired_hip_module, name.c_str());
                                if (st != hipSuccess) {
                                    std::cerr
                                        << "Stage 4.5: paired candidate module "
                                           "is missing captured variable '"
                                        << name << "' (" << hipGetErrorString(st)
                                        << "); refusing ABI-incompatible launch\n";
                                    return 1;
                                }
                                paired_addr =
                                    reinterpret_cast<uint64_t>(paired_dptr);
                                paired_current_size = paired_bytes;
                            }
                        } else {
                            hsa_executable_symbol_t sym{};
                            hsa_status_t st = hsa_executable_get_symbol_by_name(
                                executable, name.c_str(), &g_gpu_agent, &sym);
                            if (st != HSA_STATUS_SUCCESS) {
                                std::cerr << "Stage 4.5: symbol '" << name
                                          << "' not found in loaded executable "
                                             "(status=" << st
                                          << "); refusing incomplete restore\n";
                                return 1;
                            }
                            if (hsa_executable_symbol_get_info(
                                    sym,
                                    HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_ADDRESS,
                                    &addr) != HSA_STATUS_SUCCESS ||
                                hsa_executable_symbol_get_info(
                                    sym,
                                    HSA_EXECUTABLE_SYMBOL_INFO_VARIABLE_SIZE,
                                    &current_size) != HSA_STATUS_SUCCESS) {
                                std::cerr << "Stage 4.5: failed to query "
                                             "address/size for '" << name
                                          << "'; refusing incomplete restore\n";
                                return 1;
                            }
                        }

                        if (addr == 0 || current_size == 0) {
                            std::cerr << "Stage 4.5: '" << name
                                      << "' resolved to addr=0 or size=0; "
                                         "refusing incomplete restore\n";
                            return 1;
                        }
                        if (!paired_hsaco_path.empty() &&
                            (paired_addr == 0 || paired_current_size == 0)) {
                            std::cerr << "Stage 4.5: paired variable '" << name
                                      << "' resolved to addr=0 or size=0; "
                                         "refusing launch\n";
                            return 1;
                        }

                        if (current_size != captured_size) {
                            std::cerr << "Stage 4.5: size mismatch for '"
                                      << name << "': captured=" << captured_size
                                      << " current=" << current_size
                                      << "; refusing ABI-incompatible launch\n";
                            return 1;
                        }
                        if (paired_current_size != 0 &&
                            paired_current_size != captured_size) {
                            std::cerr << "Stage 4.5: paired size mismatch "
                                         "for '" << name << "': captured="
                                      << captured_size << " current="
                                      << paired_current_size
                                      << "; refusing ABI-incompatible launch\n";
                            return 1;
                        }

                        std::vector<char> blob =
                            read_file(capture_dir + "/" + blob_rel);
                        if (blob.empty()) {
                            std::cerr << "Stage 4.5: blob '" << blob_rel
                                      << "' is missing or empty; refusing restore of '"
                                      << name << "'\n";
                            return 1;
                        }
                        if (blob.size() != captured_size) {
                            std::cerr << "Stage 4.5: blob '" << blob_rel
                                      << "' is " << blob.size() << " bytes but "
                                         "manifest says " << captured_size
                                      << "; refusing incomplete state restore\n";
                            return 1;
                        }

                        ModuleVarRestore mvr;
                        mvr.name = std::move(name);
                        mvr.addr = addr;
                        mvr.paired_addr = paired_addr;
                        mvr.captured = blob.size();
                        mvr.current = current_size;
                        mvr.paired_current = paired_current_size;
                        mvr.blob = std::move(blob);
                        module_var_restores.push_back(std::move(mvr));
                        ++restored;
                    }
                    std::cerr << "Stage 4.5: restored " << restored << "/" << total
                              << " module variable(s)";
                    if (filtered_out > 0) {
                        std::cerr << " (" << filtered_out
                                  << " filtered out: belong to other captured executables)";
                    }
                    if (skipped_anchor > 0) {
                        std::cerr << " (" << skipped_anchor
                                  << " skipped: hipcc translation-unit anchors)";
                    }
                    std::cerr << "\n";
                } else {
                    std::cerr << "Stage 4.5: module_variables.json has no 'variables' "
                                 "array; refusing incomplete state restore\n";
                    return 1;
                }
            }
        }
        // No file: silently no-op (back-compat with older captures).
    }

    auto restore_module_variables = [&]() -> bool {
        for (const auto& mvr : module_var_restores) {
            size_t copy_size = std::min(mvr.captured, mvr.current);
            hsa_status_t cst = hsa_memory_copy(
                reinterpret_cast<void*>(mvr.addr), mvr.blob.data(), copy_size);
            if (cst != HSA_STATUS_SUCCESS) {
                std::cerr << "Stage 4.5: hsa_memory_copy failed for '"
                          << mvr.name << "' (status=" << cst << ")\n";
                return false;
            }
            if (mvr.paired_addr != 0) {
                size_t paired_copy_size =
                    std::min(mvr.captured, mvr.paired_current);
                cst = hsa_memory_copy(
                    reinterpret_cast<void*>(mvr.paired_addr),
                    mvr.blob.data(), paired_copy_size);
                if (cst != HSA_STATUS_SUCCESS) {
                    std::cerr
                        << "Stage 4.5: hsa_memory_copy failed for paired '"
                        << mvr.name << "' (status=" << cst << ")\n";
                    return false;
                }
            }
        }
        return true;
    };

    // ==========================================================
    // STAGE 5: MULTI-ITERATION DISPATCH WITH PROFILING
    // ==========================================================

    result.restore_requested_mode = restore_requested_mode;
    result.restore_mode = restore_requested_mode;
    result.restore_flush_requested_bytes = restore_flush_requested_bytes;
    result.restore_idle_us = restore_idle_us;
    result.restore_idle_ratio = restore_idle_ratio;
    // Inputs of the proportional idle gap: wall time of the latest restore and
    // device time of the latest timed launch (either backend).
    double last_restore_us = 0.0;
    double last_kernel_us = 0.0;
    void* flush_scratch = nullptr;
    uint32_t flush_value = 0;
    kerncap::ReadFlush read_flush;
    bool restore_buffers_released = false;
    auto release_restore_buffers = [&]() {
        if (restore_buffers_released) return;
        restore_buffers_released = true;
        for (auto& rr : runtime_regions) {
            if (rr.pristine) {
                (void)hsa_amd_memory_pool_free(rr.pristine);
                rr.pristine = nullptr;
            }
        }
        if (flush_scratch) {
            (void)hsa_amd_memory_pool_free(flush_scratch);
            flush_scratch = nullptr;
        }
        read_flush.release();
    };
    // Error paths return early without hsa_shut_down; free the snapshots
    // there too. The success path releases explicitly before shutdown.
    struct RestoreBufferGuard {
        decltype(release_restore_buffers)& release;
        ~RestoreBufferGuard() { release(); }
    } restore_buffer_guard{release_restore_buffers};

    auto fall_back_to_host = [&](const std::string& reason) {
        for (auto& rr : runtime_regions) {
            if (rr.pristine) {
                (void)hsa_amd_memory_pool_free(rr.pristine);
                rr.pristine = nullptr;
            }
        }
        result.restore_mode = "host";
        result.restore_fallback_reason = reason;
        std::cerr << "WARNING: KERNCAP_RESTORE_MODE=device unavailable ("
                  << reason << "); falling back to host restore\n";
        std::cerr.flush();
    };

    if (restore_requested_mode == "device") {
        const char* force_fail = std::getenv("KERNCAP_RESTORE_TEST_FORCE_FALLBACK");
        size_t pristine_bytes = 0;
        if (force_fail && std::string(force_fail) == "1") {
            fall_back_to_host("forced by KERNCAP_RESTORE_TEST_FORCE_FALLBACK=1");
        }
        for (auto& rr : runtime_regions) {
            if (result.restore_mode != "device") break;
            void* pristine = nullptr;
            hsa_status_t ast = hsa_amd_memory_pool_allocate(
                backing_pool, rr.size, 0, &pristine);
            if (ast != HSA_STATUS_SUCCESS || pristine == nullptr) {
                std::stringstream reason;
                reason << "pristine allocation of " << rr.size
                       << " bytes for region 0x" << std::hex
                       << rr.original_base << std::dec
                       << " failed (status=" << ast << ")";
                fall_back_to_host(reason.str());
                break;
            }
            rr.pristine = pristine;
            hsa_agent_t agents[2] = {g_gpu_agent, g_cpu_agent};
            hsa_status_t acc = hsa_amd_agents_allow_access(
                2, agents, nullptr, pristine);
            if (acc != HSA_STATUS_SUCCESS) {
                std::stringstream reason;
                reason << "allow_access for pristine region 0x" << std::hex
                       << rr.original_base << std::dec
                       << " failed (status=" << acc << ")";
                fall_back_to_host(reason.str());
                break;
            }
            hsa_status_t ust = hsa_memory_copy(pristine, rr.blob.data(), rr.size);
            if (ust != HSA_STATUS_SUCCESS) {
                std::stringstream reason;
                reason << "pristine upload for region 0x" << std::hex
                       << rr.original_base << std::dec
                       << " failed (status=" << ust << ")";
                fall_back_to_host(reason.str());
                break;
            }
            pristine_bytes += rr.size;
        }
        if (result.restore_mode == "device") {
            std::cerr << "Stage 5: device restore snapshot ready ("
                      << runtime_regions.size() << " regions, "
                      << pristine_bytes << " bytes)\n";
        }
    } else {
        std::cerr << "Stage 5: host restore (KERNCAP_RESTORE_MODE=host)\n";
    }

    if (restore_flush_requested_bytes > 0) {
        hsa_status_t fst = hsa_amd_memory_pool_allocate(
            backing_pool, restore_flush_requested_bytes, 0, &flush_scratch);
        if (fst != HSA_STATUS_SUCCESS || flush_scratch == nullptr) {
            std::stringstream reason;
            reason << "flush scratch allocation of "
                   << restore_flush_requested_bytes
                   << " bytes failed (status=" << fst << ")";
            flush_scratch = nullptr;
            result.restore_flush_fallback_reason = reason.str();
            std::cerr << "WARNING: KERNCAP_RESTORE_FLUSH_BYTES ignored: "
                      << reason.str() << "\n";
        } else {
            result.restore_flush_bytes = restore_flush_requested_bytes;
            std::cerr << "Stage 5: restore flush enabled ("
                      << restore_flush_requested_bytes << " bytes)\n";
        }
    }
    result.restore_read_flush_requested_bytes = restore_read_flush_requested_bytes;
    if (restore_read_flush_requested_bytes > 0) {
        std::string reason;
        const std::string co_path = kerncap::default_read_flush_co_path(argv[0]);
        if (!read_flush.init(g_gpu_agent, backing_pool, kernarg_pool, restore_read_flush_requested_bytes, co_path, &reason)) {
            // A silent fallback would change the measurement contract (dirty vs clean cold): refuse.
            std::cerr << "Fatal: KERNCAP_RESTORE_READ_FLUSH_BYTES=" << restore_read_flush_requested_bytes
                      << " requested but the read flush cannot be set up: " << reason
                      << " (set KERNCAP_RESTORE_READ_FLUSH_BYTES=0 for the legacy write-only flush)\n";
            return 1;
        }
        result.restore_read_flush_bytes = restore_read_flush_requested_bytes;
        std::cerr << "Stage 5: clean-cold read flush enabled (" << restore_read_flush_requested_bytes
                  << " bytes, " << co_path << ")\n";
    }
    std::cerr << "Stage 5: restore_mode=" << result.restore_mode
              << " flush_bytes=" << result.restore_flush_bytes
              << " idle_us=" << result.restore_idle_us
              << " idle_ratio=" << result.restore_idle_ratio << "\n";
    std::cerr.flush();

    const bool device_restore = result.restore_mode == "device";
    // Restores every captured region (and, via the caller, module variables)
    // before a launch. Both copies are synchronous: hsa_memory_copy returns
    // only after the DMA/blit has completed, so the next timed launch always
    // observes the restored bytes.
    auto restore_memory = [&]() -> bool {
        const auto restore_start = std::chrono::steady_clock::now();
        struct RestoreClock {
            std::chrono::steady_clock::time_point start;
            double* out;
            ~RestoreClock() {
                *out = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start).count();
            }
        } restore_clock{restore_start, &last_restore_us};
        for (auto& rr : runtime_regions) {
            void* dst = static_cast<void*>(
                static_cast<uint8_t*>(rr.reserved) + rr.offset);
            const void* src = device_restore
                ? static_cast<const void*>(rr.pristine)
                : static_cast<const void*>(rr.blob.data());
            hsa_status_t cst = hsa_memory_copy(dst, src, rr.size);
            if (cst != HSA_STATUS_SUCCESS) {
                std::cerr << "hsa_memory_copy (" << result.restore_mode
                          << " restore) failed for region 0x"
                          << std::hex << rr.original_base << std::dec
                          << " (status=" << cst << ")\n";
                return false;
            }
        }
        return true;
    };
    // Idle gap and cache flush, issued after the full state restore and
    // before the start event of the timed launch is recorded, so neither is
    // ever timed. hsa_amd_memory_fill is a synchronous blit fill.
    auto settle_after_restore = [&]() -> bool {
        double idle = static_cast<double>(restore_idle_us);
        if (restore_idle_ratio > 0.0) {
            idle = std::max(idle, restore_idle_ratio
                                      * (last_kernel_us + last_restore_us));
        }
        idle = std::min(idle, static_cast<double>(kMaxRestoreIdleUs));
        if (idle >= 1.0) {
            std::this_thread::sleep_for(std::chrono::microseconds(
                static_cast<int64_t>(idle)));
            result.restore_idle_applied_us_total += idle;
            result.restore_idle_applied_us_max =
                std::max(result.restore_idle_applied_us_max, idle);
            ++result.restore_idle_count;
        }
        if (flush_scratch) {
            ++flush_value;
            hsa_status_t fst = hsa_amd_memory_fill(
                flush_scratch, flush_value, result.restore_flush_bytes / 4);
            if (fst != HSA_STATUS_SUCCESS) {
                std::cerr << "restore flush fill failed (status=" << fst << ")\n";
                return false;
            }
        }
        // Clean-cold: read after the fill so no dirty line (restore blit or fill) is left for the timed kernel.
        if (read_flush.active()) {
            if (!read_flush.run()) {
                std::cerr << "restore read flush failed or timed out\n";
                return false;
            }
            result.restore_read_flush_gpu_us_total += read_flush.last_gpu_us();
            ++result.restore_read_flush_count;
        }
        return true;
    };

    void* kernarg = nullptr;
    hsa_status_t kernarg_alloc_st = hsa_amd_memory_pool_allocate(
        kernarg_pool, kernarg_size, 0, &kernarg);

    // If the selected GPU tier fails to allocate, fall back to CPU-kernarg.
    // This is rare in practice (the GPU pool was already validated as
    // RUNTIME_ALLOC_ALLOWED) but covers exotic configurations such as
    // out-of-VRAM at replay time.
    if ((kernarg_alloc_st != HSA_STATUS_SUCCESS || kernarg == nullptr) &&
        kernarg_tier != KernargPoolTier::CPU_KERNARG &&
        has_cpu_kernarg) {
        std::cerr << "Note: kernarg allocation failed on "
                  << kernarg_tier_name(kernarg_tier)
                  << " (status=" << kernarg_alloc_st
                  << "); falling back to CPU-kernarg\n";
        kernarg = nullptr;
        kernarg_pool = cpu_kernarg_pool;
        kernarg_tier = KernargPoolTier::CPU_KERNARG;
        kernarg_alloc_st = hsa_amd_memory_pool_allocate(
            kernarg_pool, kernarg_size, 0, &kernarg);
    }

    if (kernarg_alloc_st != HSA_STATUS_SUCCESS || kernarg == nullptr) {
        std::cerr << "Failed to allocate kernarg buffer"
                  << " (size=" << kernarg_size
                  << ", status=" << kernarg_alloc_st
                  << ", tier=" << kernarg_tier_name(kernarg_tier) << ")\n";
        return 1;
    }

    // Belt-and-suspenders: ensure the GPU agent can read the kernarg buffer.
    // Kernarg-flagged pools are typically already accessible to all execution
    // agents, but on configurations where the pool lives on the CPU agent this
    // grant guarantees GPU visibility. For the GPU coarse-grain tier the GPU
    // already owns the pool so this is effectively a no-op. Failure here is
    // non-fatal -- most often it means access is already granted.
    hsa_status_t aa_st = hsa_amd_agents_allow_access(
        1, &g_gpu_agent, nullptr, kernarg);
    if (aa_st != HSA_STATUS_SUCCESS) {
        std::cerr << "Warning: hsa_amd_agents_allow_access for kernarg "
                     "returned status=" << aa_st << " (likely already accessible)\n";
    }

    std::vector<char> kblob = read_file(capture_dir + "/kernarg.bin");
    if (kblob.size() != kernarg_size) {
        std::cerr << "Fatal: kernarg.bin size (" << kblob.size()
                  << ") != HSACO kernarg_size (" << kernarg_size
                  << "); refusing an ABI-unsafe launch\n";
        return 1;
    }

    // Populate the kernarg buffer. KERNARG_INIT-flagged pools (tiers 1 and 3)
    // are guaranteed CPU-writable, so a plain memcpy is correct. Tier 2
    // (GPU coarse-grain) is device VRAM that ROCr does not pre-map into the
    // host process on RDNA discrete GPUs -- a CPU memcpy there faults. Use
    // hsa_memory_copy (DMA) for that tier, matching the path that backing_pool
    // regions already use to populate captured memory.
    const size_t kernarg_copy_bytes = kblob.size();
    if (kernarg_tier == KernargPoolTier::GPU_COARSE_GRAIN) {
        hsa_status_t kcp_st = hsa_memory_copy(kernarg, kblob.data(),
                                              kernarg_copy_bytes);
        if (kcp_st != HSA_STATUS_SUCCESS) {
            std::cerr << "hsa_memory_copy for kernarg (tier="
                      << kernarg_tier_name(kernarg_tier)
                      << ") failed (status=" << kcp_st << ")\n";
            return 1;
        }
    } else {
        memcpy(kernarg, kblob.data(), kernarg_copy_bytes);
    }

    result.raw_ns.clear();
    result.raw_ns.reserve(iterations);

    if (use_hip) {
        auto dynamic_shared_for = [&](hipFunction_t function,
                                      int* dynamic_shared) -> bool {
            int static_shared = 0;
            if (hipFuncGetAttribute(
                    &static_shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                    function) != hipSuccess) {
                std::cerr << "Failed to query HIP static shared-memory size\n";
                return false;
            }
            *dynamic_shared = (int)group_segment - static_shared;
            if (*dynamic_shared < 0) *dynamic_shared = 0;
            return true;
        };
        int baseline_dynamic_shared = 0;
        int candidate_dynamic_shared = 0;
        if (!dynamic_shared_for(hip_function, &baseline_dynamic_shared) ||
            (!paired_hsaco_path.empty() &&
             !dynamic_shared_for(paired_hip_function,
                                 &candidate_dynamic_shared))) {
            return 1;
        }

        size_t kernarg_size_st = kernarg_size;
        void* extra[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER,
            kernarg,
            HIP_LAUNCH_PARAM_BUFFER_SIZE,
            &kernarg_size_st,
            HIP_LAUNCH_PARAM_END
        };

        for (size_t dim = 0; dim < 3; ++dim) {
            if (block[dim] == 0 || grid[dim] == 0
                || grid[dim] % block[dim] != 0) {
                std::cerr << "HIP replay requires non-zero grid/block dimensions "
                             "and grid dimensions divisible by block dimensions; "
                             "dimension " << dim << " has grid=" << grid[dim]
                          << ", block=" << block[dim] << "\n";
                return 1;
            }
        }
        // HSA grid sizes are total work-items; HIP expects block counts.
        uint32_t blocks[3] = {
            grid[0] / block[0],
            grid[1] / block[1],
            grid[2] / block[2],
        };

        std::cerr << "Dispatch config (HIP):\n"
                  << "  grid: " << grid[0] << " x " << grid[1] << " x " << grid[2]
                  << " (" << blocks[0] << " x " << blocks[1] << " x " << blocks[2] << " blocks)\n"
                  << "  block: " << block[0] << " x " << block[1] << " x " << block[2] << "\n"
                  << "  group_segment: " << group_segment << "\n"
                  << "  dynamic_shared: " << baseline_dynamic_shared << "\n"
                  << "  kernarg_size: " << kernarg_size << "\n"
                  << "  regions: " << runtime_regions.size() << "\n";

        hipEvent_t start_event = nullptr;
        hipEvent_t end_event = nullptr;
        auto destroy_events = [&]() {
            if (start_event) {
                (void)hipEventDestroy(start_event);
                start_event = nullptr;
            }
            if (end_event) {
                (void)hipEventDestroy(end_event);
                end_event = nullptr;
            }
        };
        if (hipEventCreate(&start_event) != hipSuccess ||
            hipEventCreate(&end_event) != hipSuccess) {
            std::cerr << "Failed to create HIP timing events\n";
            destroy_events();
            return 1;
        }

        auto time_function = [&](hipFunction_t function,
                                 int dynamic_shared,
                                 std::vector<uint64_t>* samples) -> bool {
            samples->clear();
            samples->reserve(iterations);
            for (size_t iter = 0; iter < iterations; ++iter) {
                // Paired observations must begin from identical captured
                // state. Single mode preserves the historical --no-recopy
                // behavior after the first launch.
                if (!paired_hsaco_path.empty() || iter == 0 || recopy) {
                    if (!restore_memory() || !restore_module_variables() ||
                        !settle_after_restore()) {
                        std::cerr << "State restore failed; refusing to time "
                                     "a kernel with incomplete captured state\n";
                        return false;
                    }
                }

                if (hipEventRecord(start_event, 0) != hipSuccess) {
                    std::cerr << "Failed to record HIP start event\n";
                    return false;
                }

                hipError_t launch_status = hipModuleLaunchKernel(
                    function,
                    blocks[0], blocks[1], blocks[2],
                    block[0], block[1], block[2],
                    dynamic_shared,
                    0, // stream
                    nullptr, // kernelParams
                    extra
                );
                if (launch_status != hipSuccess) {
                    std::cerr << "HIP kernel launch failed: "
                              << hipGetErrorString(launch_status) << "\n";
                    return false;
                }

                if (hipEventRecord(end_event, 0) != hipSuccess ||
                    hipEventSynchronize(end_event) != hipSuccess) {
                    std::cerr << "Failed to complete HIP timing event\n";
                    return false;
                }

                float elapsed_ms = 0.0f;
                if (hipEventElapsedTime(
                        &elapsed_ms, start_event, end_event) != hipSuccess) {
                    std::cerr << "Failed to read HIP event elapsed time\n";
                    return false;
                }
                last_kernel_us = static_cast<double>(elapsed_ms) * 1000.0;
                samples->push_back(
                    static_cast<uint64_t>(elapsed_ms * 1000000.0f));
            }
            return true;
        };

        if (!paired_hsaco_path.empty()) {
            nlohmann::json blocks_json = nlohmann::json::array();
            long double baseline_total_us = 0.0;
            long double candidate_total_us = 0.0;
            size_t observation_count = 0;
            size_t contaminated_observations = 0;
            std::vector<uint64_t> samples;
            if (paired_warmup > 0) {
                const size_t saved_iterations = iterations;
                iterations = 1;
                bool warmup_ok = true;
                // Interleave modules so both enter the measured phase with
                // comparable code-cache, clock, and memory-mapping state.
                for (size_t warmup = 0;
                     warmup < paired_warmup && warmup_ok;
                     ++warmup) {
                    warmup_ok =
                        time_function(hip_function,
                                      baseline_dynamic_shared, &samples) &&
                        time_function(paired_hip_function,
                                      candidate_dynamic_shared, &samples);
                }
                iterations = saved_iterations;
                if (!warmup_ok) {
                    destroy_events();
                    return 1;
                }
            }
            for (size_t paired_block = 0;
                 paired_block < paired_blocks;
                 ++paired_block) {
                const size_t global_block = paired_start_index + paired_block;
                const bool abba = (global_block % 2 == 0);
                const char order[4] = {
                    abba ? 'A' : 'B', abba ? 'B' : 'A',
                    abba ? 'B' : 'A', abba ? 'A' : 'B'};
                nlohmann::json observations = nlohmann::json::array();
                double block_a_total = 0.0;
                double block_b_total = 0.0;
                size_t block_a_count = 0;
                size_t block_b_count = 0;
                for (char label : order) {
                    hipFunction_t function =
                        label == 'A' ? hip_function : paired_hip_function;
                    int dynamic_shared =
                        label == 'A' ? baseline_dynamic_shared
                                     : candidate_dynamic_shared;
                    if (!time_function(function, dynamic_shared, &samples)) {
                        destroy_events();
                        return 1;
                    }
                    const SampleSummary sample_summary =
                        summarize_samples(samples);
                    double point_us = sample_summary.trimmed_mean_us;
                    if (sample_summary.contaminated) {
                        ++contaminated_observations;
                    }
                    result.raw_ns.insert(
                        result.raw_ns.end(), samples.begin(), samples.end());
                    observations.push_back({
                        {"label", std::string(1, label)},
                        {"estimator", "trimmed_mean_5pct"},
                        {"point_us", point_us},
                        {"average_us", sample_summary.average_us},
                        {"trimmed_mean_us", sample_summary.trimmed_mean_us},
                        {"median_us", sample_summary.median_us},
                        {"p95_us", sample_summary.p95_us},
                        {"max_us", sample_summary.max_us},
                        {"max_to_median", sample_summary.max_to_median},
                        {"p95_to_median", sample_summary.p95_to_median},
                        {"trimmed_mean_to_median",
                         sample_summary.trimmed_mean_to_median},
                        {"contaminated", sample_summary.contaminated},
                        {"raw_ns", samples},
                    });
                    if (label == 'A') {
                        block_a_total += point_us;
                        ++block_a_count;
                        baseline_total_us += point_us;
                    } else {
                        block_b_total += point_us;
                        ++block_b_count;
                        candidate_total_us += point_us;
                    }
                    ++observation_count;
                }
                double block_a = block_a_total / block_a_count;
                double block_b = block_b_total / block_b_count;
                if (!std::isfinite(block_a) || !std::isfinite(block_b)
                    || block_a <= 0.0 || block_b <= 0.0) {
                    std::cerr << "Invalid paired timing sample; refusing to emit "
                                 "non-finite speedup evidence\n";
                    destroy_events();
                    return 1;
                }
                blocks_json.push_back({
                    {"index", global_block},
                    {"order", abba ? "ABBA" : "BAAB"},
                    {"baseline_us", block_a},
                    {"candidate_us", block_b},
                    {"speedup", block_a / block_b},
                    {"observations", observations},
                });
            }
            const size_t points_per_side = observation_count / 2;
            if (points_per_side == 0) {
                std::cerr << "Paired timing produced no observations\n";
                destroy_events();
                return 1;
            }
            double baseline_us = static_cast<double>(
                baseline_total_us / points_per_side);
            double candidate_us = static_cast<double>(
                candidate_total_us / points_per_side);
            if (!std::isfinite(baseline_us)
                || !std::isfinite(candidate_us)
                || baseline_us <= 0.0 || candidate_us <= 0.0) {
                std::cerr << "Invalid aggregate paired timing; refusing JSON output\n";
                destroy_events();
                return 1;
            }
            result.paired = {
                {"protocol", "hip_abi_persistent_abba"},
                {"baseline_hsaco", hsaco_path},
                {"candidate_hsaco", paired_hsaco_path},
                {"blocks", blocks_json},
                {"iterations_per_observation", iterations},
                {"warmup_iterations_per_module", paired_warmup},
                {"estimator", "trimmed_mean_5pct"},
                {"contaminated_observations", contaminated_observations},
                {"contaminated", contaminated_observations != 0},
                {"baseline_us", baseline_us},
                {"candidate_us", candidate_us},
                {"speedup", baseline_us / candidate_us},
            };
        } else {
            std::vector<uint64_t> samples;
            if (!time_function(
                    hip_function, baseline_dynamic_shared, &samples)) {
                destroy_events();
                return 1;
            }
            result.raw_ns = std::move(samples);
        }

        destroy_events();

    } else {
        hsa_queue_t* queue = nullptr;
        hsa_status_t queue_status = hsa_queue_create(
            g_gpu_agent, 128, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr,
            private_segment, group_segment, &queue);
        if (queue_status != HSA_STATUS_SUCCESS || queue == nullptr) {
            std::cerr << "Failed to create HSA queue (status="
                      << queue_status << ")\n";
            return 1;
        }

        hsa_status_t pst = hsa_amd_profiling_set_profiler_enabled(queue, 1);
        if (pst != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to enable profiling\n";
            return 1;
        }

        hsa_signal_t completion_signal;
        hsa_status_t ss = hsa_signal_create(1, 0, nullptr, &completion_signal);

        if (ss != HSA_STATUS_SUCCESS) {
            std::cerr << "Failed to create completion signal\n";
            return 1;
        }

        std::cerr << "Dispatch config:\n"
                  << "  grid: " << grid[0] << " x " << grid[1] << " x " << grid[2] << "\n"
                  << "  block: " << block[0] << " x " << block[1] << " x " << block[2] << "\n"
                  << "  dimensions: " << (grid[2] > 1 ? 3 : (grid[1] > 1 ? 2 : 1)) << "\n"
                  << "  group_segment: " << group_segment << "\n"
                  << "  private_segment: " << private_segment << "\n"
                  << "  kernarg_size: " << kernarg_size << "\n"
                  << "  kernel_object: 0x" << std::hex << kernel_object << std::dec << "\n"
                  << "  kernarg blob: " << kblob.size() << " bytes\n"
                  << "  regions: " << runtime_regions.size() << "\n";

        if (!restore_memory() || !restore_module_variables() ||
                        !settle_after_restore()) {
            std::cerr << "Initial state restore failed; refusing dispatch\n";
            return 1;
        }

        for (size_t iter = 0; iter < iterations; ++iter) {

            if (iter > 0 && recopy) {
                if (!restore_memory() || !restore_module_variables() ||
                        !settle_after_restore()) {
                    std::cerr << "State restore failed; refusing dispatch\n";
                    return 1;
                }
            }

            uint64_t index = hsa_queue_load_write_index_relaxed(queue);
            auto* packet = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
                queue->base_address) + (index % queue->size);

            memset(packet, 0, sizeof(*packet));

            uint32_t dims = 1;
            if (grid[2] > 1 || block[2] > 1) dims = 3;
            else if (grid[1] > 1 || block[1] > 1) dims = 2;

            packet->setup = dims << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
            packet->workgroup_size_x = block[0];
            packet->workgroup_size_y = block[1];
            packet->workgroup_size_z = block[2];
            packet->grid_size_x = grid[0];
            packet->grid_size_y = grid[1];
            packet->grid_size_z = grid[2];
            packet->kernel_object = kernel_object;
            packet->kernarg_address = kernarg;
            packet->private_segment_size = private_segment;
            packet->group_segment_size = group_segment;
            packet->completion_signal = completion_signal;

            uint16_t header =
                (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                (1 << HSA_PACKET_HEADER_BARRIER);
            packet->header = header;

            hsa_queue_store_write_index_relaxed(queue, index + 1);
            hsa_signal_store_relaxed(queue->doorbell_signal, index);

            while (hsa_signal_wait_relaxed(
                       completion_signal,
                       HSA_SIGNAL_CONDITION_EQ,
                       0,
                       UINT64_MAX,
                       HSA_WAIT_STATE_ACTIVE) != 0) {}

            hsa_amd_profiling_dispatch_time_t time{};
            hsa_status_t dt = hsa_amd_profiling_get_dispatch_time(
                g_gpu_agent,
                completion_signal,
                &time);

            if (dt != HSA_STATUS_SUCCESS) {
                std::cerr << "Failed to get dispatch time\n";
                return 1;
            }

            result.raw_ns.push_back(time.end - time.start);
            last_kernel_us = static_cast<double>(time.end - time.start) / 1000.0;

            hsa_signal_store_relaxed(completion_signal, 1);
        }
    }

    // ==========================================================
    // STAGE 6: DUMP OUTPUT AND REPORT
    // ==========================================================

    if (dump_output) {
        std::string output_dir = capture_dir + "/output";
        if (!dump_output_regions(output_dir, runtime_regions)) {
            std::cerr << "Error: output dump incomplete; refusing to report a "
                         "correctness result\n";
            return 1;
        }
        if (!json_output) {
            std::cerr << "Dumped " << runtime_regions.size()
                      << " output regions to " << output_dir << "\n";
        }
    }

    if (!result.raw_ns.empty()) {
        uint64_t min = result.raw_ns[0];
        uint64_t max = result.raw_ns[0];
        uint64_t sum = 0;

        for (auto d : result.raw_ns) {
            if (d < min) min = d;
            if (d > max) max = d;
            sum += d;
        }

        double avg_ns = double(sum) / result.raw_ns.size();

        result.avg_us = avg_ns / 1000.0;
        result.min_us = min / 1000.0;
        result.max_us = max / 1000.0;
    }

    if (json_output) {
        print_json_output(result);
    } else {
        std::cout << "Kernel:     " << result.kernel_name << "\n";
        std::cout << "Grid:       " << grid[0] << " x " << grid[1] << " x " << grid[2] << "\n";
        std::cout << "Block:      " << block[0] << " x " << block[1] << " x " << block[2] << "\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Mode:       " << (recopy ? "stateless" : "stateful") << "\n";
        std::cout << "Backend:    " << result.launch_backend << "\n";
        if (!result.paired.is_null()) {
            std::cout << "Baseline paired time: "
                      << result.paired["baseline_us"].get<double>()
                      << " us\n";
            std::cout << "Candidate paired time: "
                      << result.paired["candidate_us"].get<double>()
                      << " us\n";
            std::cout << "Paired speedup: "
                      << result.paired["speedup"].get<double>() << "x\n";
        }
        if (!result.raw_ns.empty()) {
            std::cout << "Average GPU time: " << result.avg_us << " us\n";
            std::cout << "Min: " << result.min_us << " us\n";
            std::cout << "Max: " << result.max_us << " us\n";
        }
    }

    release_restore_buffers();
    hsa_shut_down();
    return 0;
}
