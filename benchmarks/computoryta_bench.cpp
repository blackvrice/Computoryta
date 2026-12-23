// Computoryta 벤치마크 — 실행 정책 (Scalar · Parallel · SIMD · Parallel+SIMD · GPU) 별 시간을 데이터 크기를 바꾸며 잰다.
//
//   computoryta_bench [--quick] [--csv out.csv] [--max 10000000] [--filter name] [--software]
//
// 측정: 예열 1회 뒤 최소 시간 예산 (기본 0.25 s, --quick 0.05 s) 을 채울 때까지 반복하고 중앙값을 보고한다.
// GPU 는 두 가지를 따로 기록한다.
//   gpu-total   호스트 데이터 → 업로드 → 커널 → 다운로드 → 호스트 (ComputeOps, 벽시계)
//   gpu-kernel  데이터가 이미 장치에 있을 때 커널만 (GPU 타임스탬프, 장치 시간)
// 한 번 실행이 너무 오래 걸릴 것으로 예상되는 조합 (예: 10M 원소 행렬 곱의 스칼라) 은 "skipped" 로 표시하고 이유를 쓴다.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    bool quick = false;
    bool software = false;
    u64 maxElements = 10'000'000;
    std::string csv;
    std::string filter;
    double budgetSec = 0.25;
    double skipAboveSec = 20.0; // 한 번 실행 예상 시간이 이보다 길면 건너뛴다
};

struct Row {
    std::string bench;
    std::string variant;
    u64 elements = 0;
    std::optional<double> ms; // 중앙값
    std::optional<double> gpuMs;
    double bytes = 0.0;       // 한 번 실행이 다루는 메모리 바이트 (대역폭)
    double flops = 0.0;
    std::string note;

    Row(std::string b, std::string v, u64 n) : bench(std::move(b)), variant(std::move(v)), elements(n) {}
    Row(std::string b, std::string v, u64 n, std::string why) : bench(std::move(b)), variant(std::move(v)), elements(n), note(std::move(why)) {}
};

Options g_opt;
std::vector<Row> g_rows;
f32 g_sink = 0.0f; // 최적화 방지

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// fn 을 반복 측정해 중앙값 (ms). fn 이 실패하면 nullopt 와 오류 메시지.
std::optional<double> measure(const std::function<Status()>& fn, std::string& error, std::vector<double>* gpuSamples = nullptr,
    const std::function<std::optional<double>()>& gpuTime = {}) {
    if (auto s = fn(); !s) { // 예열
        error = s.error().message;
        return std::nullopt;
    }
    std::vector<double> samples;
    const auto start = Clock::now();
    const int maxReps = g_opt.quick ? 20 : 200;
    while (static_cast<int>(samples.size()) < maxReps) {
        const auto t0 = Clock::now();
        if (auto s = fn(); !s) {
            error = s.error().message;
            return std::nullopt;
        }
        samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (gpuSamples != nullptr && gpuTime) {
            if (auto g = gpuTime()) {
                gpuSamples->push_back(*g);
            }
        }
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        if (samples.size() >= 3 && elapsed >= g_opt.budgetSec) {
            break;
        }
        if (samples.size() >= 1 && elapsed >= 2.0 * g_opt.budgetSec + samples.back() / 1000.0 && samples.back() > 1000.0) {
            break; // 아주 느린 조합: 1회로 충분
        }
    }
    return median(samples);
}

std::string fmtTime(std::optional<double> ms) {
    if (!ms) {
        return "-";
    }
    if (*ms < 0.01) {
        return std::format("{:.2f} us", *ms * 1000.0);
    }
    if (*ms < 1.0) {
        return std::format("{:.1f} us", *ms * 1000.0);
    }
    return std::format("{:.2f} ms", *ms);
}

void add(Row r) {
    std::string extra;
    if (r.ms && r.bytes > 0) {
        extra += std::format("  {:7.2f} GB/s", r.bytes / (*r.ms * 1e6));
    }
    if (r.ms && r.flops > 0) {
        extra += std::format("  {:8.2f} GFLOP/s", r.flops / (*r.ms * 1e6));
    }
    if (r.gpuMs) {
        extra += std::format("  [kernel {}]", fmtTime(r.gpuMs));
    }
    std::printf("  %-22s %-14s %10llu  %12s%s%s%s\n", r.bench.c_str(), r.variant.c_str(), static_cast<unsigned long long>(r.elements), fmtTime(r.ms).c_str(),
        extra.c_str(), r.note.empty() ? "" : "  ", r.note.c_str());
    std::fflush(stdout);
    g_rows.push_back(std::move(r));
}

bool enabled(const char* bench) { return g_opt.filter.empty() || std::string_view(bench).find(g_opt.filter) != std::string_view::npos; }

std::vector<u64> sizes() {
    std::vector<u64> s;
    for (u64 n : {1'000ull, 10'000ull, 100'000ull, 1'000'000ull, 10'000'000ull}) {
        if (n <= g_opt.maxElements) {
            s.push_back(n);
        }
    }
    return s;
}

const ExecutionPolicy kCpuPolicies[] = {ExecutionPolicy::Sequential, ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd};

std::string variantName(ExecutionPolicy p) {
    switch (p) {
    case ExecutionPolicy::Sequential: return "cpu-scalar";
    case ExecutionPolicy::Parallel: return "cpu-parallel";
    case ExecutionPolicy::Simd: return "cpu-simd";
    case ExecutionPolicy::ParallelSimd: return "cpu-par+simd";
    case ExecutionPolicy::Gpu: return "gpu-total";
    case ExecutionPolicy::Auto: return "auto";
    }
    return "?";
}

// 이전 크기의 시간으로 다음 크기의 시간을 추정해 너무 길면 건너뛴다
struct SkipGuard {
    std::optional<double> lastMs;
    u64 lastElements = 0;
    double exponent = 1.0; // 시간 ∝ elements^exponent
    std::optional<std::string> check(u64 elements) const {
        if (!lastMs || lastElements == 0) {
            return std::nullopt;
        }
        const double est = *lastMs * std::pow(static_cast<double>(elements) / static_cast<double>(lastElements), exponent) / 1000.0;
        if (est > g_opt.skipAboveSec) {
            return std::format("skipped: one run estimated at {:.0f} s (> {:.0f} s budget)", est, g_opt.skipAboveSec);
        }
        return std::nullopt;
    }
    void update(u64 elements, std::optional<double> ms) {
        if (ms) {
            lastMs = ms;
            lastElements = elements;
        }
    }
};

struct GpuEnv {
    ComputeDevice device;
    bool builtins = false;
    explicit operator bool() const { return device.valid(); }
};

// 데이터가 장치에 있을 때 커널만 실행: submit → wait, GPU 타임스탬프
struct KernelOnly {
    ComputeDevice dev;
    ComputeCommandList cl;
    std::optional<double> lastGpuMs;
    Status run() {
        ComputeEvent ev = dev.defaultQueue().submit(cl);
        COMPUTORYTA_TRY(ev.wait());
        lastGpuMs.reset();
        if (auto t = ev.timings(); t && t->deviceNs) {
            lastGpuMs = static_cast<double>(*t->deviceNs) / 1e6;
        }
        return ok();
    }
};

ComputeResult<ComputeBuffer> devBuf(ComputeDevice& d, u64 bytes, ComputeMemoryUsage m = ComputeMemoryUsage::DeviceLocal) {
    return d.createBuffer({std::max<u64>(bytes, 4), m, ComputeBufferUsage::Default, 0, "bench"});
}

void gpuKernelRow(const char* bench, u64 elements, GpuEnv& gpu, double bytes, double flops,
    const std::function<Status(ComputeDevice&, ComputeCommandList&, std::vector<ComputeBuffer>&)>& record) {
    if (!gpu || !gpu.builtins) {
        return;
    }
    std::vector<ComputeBuffer> keep;
    KernelOnly k{gpu.device, gpu.device.createCommandList(), std::nullopt};
    Row r{bench, "gpu-kernel", elements};
    if (auto s = record(gpu.device, k.cl, keep); !s) {
        r.note = "error: " + s.error().message;
        add(std::move(r));
        return;
    }
    std::string err;
    std::vector<double> gpuSamples;
    r.ms = measure([&] { return k.run(); }, err, &gpuSamples, [&] { return k.lastGpuMs; });
    if (!gpuSamples.empty()) {
        r.gpuMs = median(gpuSamples);
    }
    r.bytes = bytes;
    r.flops = flops;
    r.note = r.ms ? "host time = submit+wait round trip; [kernel] = GPU timestamps" : "error: " + err;
    add(std::move(r));
}

// ------------------------------------------------------------------------------------------------ 벤치마크
void benchElementwise(ComputeOps& ops, GpuEnv& gpu, const char* bench, bool isAdd) {
    if (!enabled(bench)) {
        return;
    }
    std::printf("\n%s (out = a %s b, f32)\n", bench, isAdd ? "+" : "*");
    for (u64 n : sizes()) {
        std::vector<f32> a(n, 1.25f), b(n, 0.5f), out(n);
        for (auto p : kCpuPolicies) {
            std::string err;
            Row r{bench, variantName(p), n};
            r.ms = measure([&] { return isAdd ? ops.add(p, a, b, out) : ops.mul(p, a, b, out); }, err);
            r.bytes = 12.0 * static_cast<double>(n);
            if (!r.ms) {
                r.note = "error: " + err;
            }
            add(std::move(r));
        }
        if (gpu) {
            std::string err;
            Row r{bench, "gpu-total", n};
            r.ms = measure([&] { return isAdd ? ops.add(ExecutionPolicy::Gpu, a, b, out) : ops.mul(ExecutionPolicy::Gpu, a, b, out); }, err);
            r.bytes = 12.0 * static_cast<double>(n);
            r.note = r.ms ? "incl. upload 8n B + download 4n B" : "error: " + err;
            add(std::move(r));
        }
        {
            std::string err;
            Row r{bench, "auto", n};
            r.ms = measure([&] { return isAdd ? ops.add(ExecutionPolicy::Auto, a, b, out) : ops.mul(ExecutionPolicy::Auto, a, b, out); }, err);
            r.bytes = 12.0 * static_cast<double>(n);
            r.note = r.ms ? "-> " + std::string(toString(ops.lastDecision().policy)) : "error: " + err;
            add(std::move(r));
        }
        if (gpu) {
            gpuKernelRow(bench, n, gpu, 12.0 * static_cast<double>(n), 0.0, [&](ComputeDevice& d, ComputeCommandList& cl, std::vector<ComputeBuffer>& keep) -> Status {
                auto k = d.createBuiltinKernel(isAdd ? BuiltinKernel::VectorAddF32 : BuiltinKernel::VectorMulF32);
                if (!k) {
                    return std::unexpected(k.error());
                }
                for (int i = 0; i < 3; ++i) {
                    auto bb = devBuf(d, n * 4);
                    if (!bb) {
                        return std::unexpected(bb.error());
                    }
                    keep.push_back(std::move(*bb));
                }
                const u64 chunk = 65535ull * 256ull;
                for (u64 base = 0; base < n; base += chunk) {
                    const u64 cnt = std::min(chunk, n - base);
                    COMPUTORYTA_TRY(cl.dispatch(*k, {keep[0].view(base * 4, cnt * 4), keep[1].view(base * 4, cnt * 4), keep[2].view(base * 4, cnt * 4)},
                        constantsOf(static_cast<u32>(cnt)), DispatchSize::linear(cnt, 256)));
                }
                return ok();
            });
        }
    }
}

void benchDot(ComputeOps& ops, GpuEnv& gpu) {
    if (!enabled("dot_product")) {
        return;
    }
    std::printf("\ndot_product (f32, Default numeric mode)\n");
    for (u64 n : sizes()) {
        std::vector<f32> a(n, 0.5f), b(n, 2.0f);
        auto policies = std::vector<ExecutionPolicy>(std::begin(kCpuPolicies), std::end(kCpuPolicies));
        if (gpu) {
            policies.push_back(ExecutionPolicy::Gpu);
        }
        for (auto p : policies) {
            std::string err;
            Row r{"dot_product", variantName(p), n};
            r.ms = measure(
                [&]() -> Status {
                    auto v = ops.dot(p, a, b);
                    if (!v) {
                        return std::unexpected(v.error());
                    }
                    g_sink += *v;
                    return ok();
                },
                err);
            r.bytes = 8.0 * static_cast<double>(n);
            r.flops = 2.0 * static_cast<double>(n);
            if (!r.ms) {
                r.note = "error: " + err;
            } else if (p == ExecutionPolicy::Gpu) {
                r.note = "incl. upload 8n B; mul + reduce kernels";
            }
            add(std::move(r));
        }
    }
}

void benchReduce(ComputeOps& ops, GpuEnv& gpu) {
    if (!enabled("parallel_reduction")) {
        return;
    }
    std::printf("\nparallel_reduction (sum f32)\n");
    for (u64 n : sizes()) {
        std::vector<f32> a(n, 1.0f);
        auto policies = std::vector<ExecutionPolicy>(std::begin(kCpuPolicies), std::end(kCpuPolicies));
        if (gpu) {
            policies.push_back(ExecutionPolicy::Gpu);
        }
        for (auto p : policies) {
            std::string err;
            Row r{"parallel_reduction", variantName(p), n};
            r.ms = measure(
                [&]() -> Status {
                    auto v = ops.sum(p, a);
                    if (!v) {
                        return std::unexpected(v.error());
                    }
                    g_sink += *v;
                    return ok();
                },
                err);
            r.bytes = 4.0 * static_cast<double>(n);
            if (!r.ms) {
                r.note = "error: " + err;
            }
            add(std::move(r));
        }
        gpuKernelRow("parallel_reduction", n, gpu, 4.0 * static_cast<double>(n), 0.0, [&](ComputeDevice& d, ComputeCommandList& cl, std::vector<ComputeBuffer>& keep) -> Status {
            auto k = d.createBuiltinKernel(BuiltinKernel::ReduceSumF32);
            if (!k) {
                return std::unexpected(k.error());
            }
            const u64 groups = (n + 511) / 512;
            auto in = devBuf(d, n * 4);
            auto part = devBuf(d, groups * 4);
            if (!in || !part) {
                return makeError(ErrorCode::OutOfMemory, "buffer");
            }
            keep.push_back(*in);
            keep.push_back(*part);
            const u64 chunk = 512ull * 65535ull;
            for (u64 base = 0, g = 0; base < n; base += chunk) {
                const u64 cnt = std::min(chunk, n - base);
                const u64 gc = (cnt + 511) / 512;
                COMPUTORYTA_TRY(cl.dispatch(*k, {in->view(base * 4, cnt * 4), part->view(g * 4, gc * 4)}, constantsOf(static_cast<u32>(cnt)),
                    DispatchSize{static_cast<u32>(gc), 1, 1}));
                g += gc;
            }
            return ok();
        });
    }
}

void benchScan(ComputeOps& ops, GpuEnv& gpu) {
    if (!enabled("prefix_sum")) {
        return;
    }
    std::printf("\nprefix_sum (inclusive, f32)\n");
    for (u64 n : sizes()) {
        std::vector<f32> a(n, 1.0f), out(n);
        for (auto p : {ExecutionPolicy::Sequential, ExecutionPolicy::Parallel}) {
            std::string err;
            Row r{"prefix_sum", variantName(p), n};
            r.ms = measure([&] { return ops.prefixSum(p, a, out); }, err);
            r.bytes = 8.0 * static_cast<double>(n);
            if (!r.ms) {
                r.note = "error: " + err;
            }
            add(std::move(r));
        }
        if (gpu && n == sizes().front()) {
            add(Row{"prefix_sum", "gpu-total", n, "n/a: no GPU scan kernel in 0.1.0 (returns Unsupported)"});
        }
    }
}

void benchMatmul(ComputeOps& ops, GpuEnv& gpu) {
    if (!enabled("matrix_multiplication")) {
        return;
    }
    std::printf("\nmatrix_multiplication (square N x N, elements = N*N outputs, f32)\n");
    std::vector<ExecutionPolicy> policies(std::begin(kCpuPolicies), std::end(kCpuPolicies));
    if (gpu) {
        policies.push_back(ExecutionPolicy::Gpu);
    }
    policies.push_back(ExecutionPolicy::Auto);
    std::vector<SkipGuard> guards(policies.size());
    for (auto& gd : guards) {
        gd.exponent = 1.5; // N^3 = elements^1.5
    }
    for (u64 target : sizes()) {
        const u32 N = static_cast<u32>(std::lround(std::sqrt(static_cast<double>(target))));
        const u64 n = u64{N} * N;
        std::vector<f32> A(n), B(n), C(n);
        for (u64 i = 0; i < n; ++i) {
            A[i] = static_cast<f32>(i % 17) * 0.01f;
            B[i] = static_cast<f32>(i % 13) * 0.02f;
        }
        const double flops = 2.0 * N * N * static_cast<double>(N);
        for (usize pi = 0; pi < policies.size(); ++pi) {
            const auto p = policies[pi];
            Row r{"matrix_multiplication", variantName(p), n};
            r.flops = flops;
            if (auto skip = guards[pi].check(n)) {
                r.note = *skip;
                add(std::move(r));
                continue;
            }
            std::string err;
            r.ms = measure([&] { return ops.matmul(p, N, N, N, A, B, C); }, err);
            guards[pi].update(n, r.ms);
            r.note = r.ms ? std::format("N={}", N) : "error: " + err;
            if (r.ms && p == ExecutionPolicy::Auto) {
                r.note += " -> " + std::string(toString(ops.lastDecision().policy));
            }
            add(std::move(r));
        }
        gpuKernelRow("matrix_multiplication", n, gpu, 0.0, flops, [&](ComputeDevice& d, ComputeCommandList& cl, std::vector<ComputeBuffer>& keep) -> Status {
            auto k = d.createBuiltinKernel(BuiltinKernel::MatMulF32);
            if (!k) {
                return std::unexpected(k.error());
            }
            for (int i = 0; i < 3; ++i) {
                auto bb = devBuf(d, n * 4);
                if (!bb) {
                    return std::unexpected(bb.error());
                }
                keep.push_back(std::move(*bb));
            }
            return cl.dispatch(*k, {keep[0], keep[1], keep[2]}, constantsOf(N, N, N), DispatchSize{(N + 15) / 16, (N + 15) / 16, 1});
        });
    }
}

void benchConv(ComputeOps& ops, GpuEnv& gpu) {
    if (!enabled("image_convolution")) {
        return;
    }
    std::printf("\nimage_convolution (3x3, clamp edges, f32; elements = pixels)\n");
    const std::array<f32, 9> k{0.0625f, 0.125f, 0.0625f, 0.125f, 0.25f, 0.125f, 0.0625f, 0.125f, 0.0625f};
    for (u64 target : sizes()) {
        const u32 W = static_cast<u32>(std::lround(std::sqrt(static_cast<double>(target))));
        const u32 H = W;
        const u64 n = u64{W} * H;
        std::vector<f32> img(n), out(n);
        for (u64 i = 0; i < n; ++i) {
            img[i] = static_cast<f32>(i % 255);
        }
        auto policies = std::vector<ExecutionPolicy>(std::begin(kCpuPolicies), std::end(kCpuPolicies));
        if (gpu) {
            policies.push_back(ExecutionPolicy::Gpu);
        }
        policies.push_back(ExecutionPolicy::Auto);
        for (auto p : policies) {
            std::string err;
            Row r{"image_convolution", variantName(p), n};
            r.ms = measure([&] { return ops.conv3x3(p, W, H, img, k, out); }, err);
            r.flops = 18.0 * static_cast<double>(n);
            r.bytes = 8.0 * static_cast<double>(n);
            r.note = r.ms ? std::format("{}x{}", W, H) : "error: " + err;
            if (r.ms && p == ExecutionPolicy::Auto) {
                r.note += " -> " + std::string(toString(ops.lastDecision().policy));
            }
            add(std::move(r));
        }
        gpuKernelRow("image_convolution", n, gpu, 8.0 * static_cast<double>(n), 18.0 * static_cast<double>(n),
            [&](ComputeDevice& d, ComputeCommandList& cl, std::vector<ComputeBuffer>& keep) -> Status {
                auto kk = d.createBuiltinKernel(BuiltinKernel::Conv3x3F32);
                if (!kk) {
                    return std::unexpected(kk.error());
                }
                auto bi = devBuf(d, n * 4), bk = devBuf(d, 36), bo = devBuf(d, n * 4);
                if (!bi || !bk || !bo) {
                    return makeError(ErrorCode::OutOfMemory, "buffer");
                }
                keep = {*bi, *bk, *bo};
                return cl.dispatch(*kk, {*bi, *bk, *bo}, constantsOf(W, H), DispatchSize{(W + 15) / 16, (H + 15) / 16, 1});
            });
    }
}

void benchCopy(CpuExecutor& ex) {
    if (!enabled("memory_copy")) {
        return;
    }
    std::printf("\nmemory_copy (elements = f32; bytes = 4n read + 4n write)\n");
    for (u64 n : sizes()) {
        std::vector<f32> src(n, 3.0f), dst(n);
        const auto s = std::as_bytes(std::span(src));
        const auto d = std::as_writable_bytes(std::span(dst));
        struct V {
            const char* name;
            std::function<Status()> fn;
        };
        const V variants[] = {
            {"std::memcpy",
                [&] {
                    std::memcpy(d.data(), s.data(), s.size());
                    return ok();
                }},
            {"simd::copy", [&] { return simd::copy(s, d); }},
            {"cpu-par+simd",
                [&] {
                    parallel_for_range(ex, s.size(), [&](usize b, usize e) { (void)simd::copy(s.subspan(b, e - b), d.subspan(b, e - b)); },
                        PartitionPolicy{0, 64 * 1024, 0, 0});
                    return ok();
                }},
        };
        for (const auto& v : variants) {
            std::string err;
            Row r{"memory_copy", v.name, n};
            r.ms = measure(v.fn, err);
            r.bytes = 8.0 * static_cast<double>(n);
            add(std::move(r));
        }
    }
}

void benchTransfer(GpuEnv& gpu) {
    if (!enabled("cpu_gpu_transfer") || !gpu) {
        return;
    }
    std::printf("\ncpu_gpu_transfer (host <-> device-local buffer; elements = f32)\n");
    for (u64 n : sizes()) {
        auto b = devBuf(gpu.device, n * 4);
        if (!b) {
            add(Row{"cpu_gpu_transfer", "upload", n, "error: " + b.error().message});
            continue;
        }
        std::vector<f32> host(n, 1.0f);
        for (bool upload : {true, false}) {
            KernelOnly k{gpu.device, gpu.device.createCommandList(), std::nullopt};
            if (upload) {
                (void)k.cl.writeBuffer(*b, 0, std::as_bytes(std::span(host)));
            } else {
                (void)k.cl.readBuffer(*b, 0, std::as_writable_bytes(std::span(host)));
            }
            std::string err;
            std::vector<double> gs;
            Row r{"cpu_gpu_transfer", upload ? "upload" : "download", n};
            r.ms = measure([&] { return k.run(); }, err, &gs, [&] { return k.lastGpuMs; });
            if (!gs.empty()) {
                r.gpuMs = median(gs);
            }
            r.bytes = 4.0 * static_cast<double>(n);
            r.note = r.ms ? "host time incl. staging memcpy; [kernel] = GPU copy time" : "error: " + err;
            add(std::move(r));
        }
    }
}

void benchDispatchOverhead(ComputeContext& ctx, GpuEnv& gpu) {
    if (!enabled("dispatch_overhead")) {
        return;
    }
    std::printf("\ndispatch_overhead (FillU32, 1 group of 256 threads)\n");
    std::vector<std::pair<std::string, ComputeDevice>> devs{{"cpu-device", ctx.cpuDevice()}};
    if (gpu && gpu.builtins) {
        devs.emplace_back("gpu", gpu.device);
    }
    for (auto& [name, dev] : devs) {
        auto k = dev.createBuiltinKernel(BuiltinKernel::FillU32);
        auto b = devBuf(dev, 1024);
        if (!k || !b) {
            continue;
        }
        for (u32 count : {1u, 100u}) {
            KernelOnly ko{dev, dev.createCommandList(), std::nullopt};
            for (u32 i = 0; i < count; ++i) {
                (void)ko.cl.dispatch(*k, {*b}, constantsOf(256u, i), DispatchSize{1, 1, 1});
            }
            std::string err;
            std::vector<double> gs;
            Row r{"dispatch_overhead", std::format("{} x{}", name, count), count};
            r.ms = measure([&] { return ko.run(); }, err, &gs, [&] { return ko.lastGpuMs; });
            if (!gs.empty()) {
                r.gpuMs = median(gs);
            }
            if (r.ms) {
                r.note = std::format("{} per dispatch (host round trip / count)", fmtTime(*r.ms / count));
            } else {
                r.note = "error: " + err;
            }
            add(std::move(r));
        }
    }
}

void benchGraph(CpuExecutor& ex) {
    if (!enabled("compute_graph")) {
        return;
    }
    std::printf("\ncompute_graph (CPU nodes in 4 layers; each node sums its slice)\n");
    for (u32 width : {4u, 16u, 64u}) {
        const u64 n = 1'000'000;
        std::vector<f32> data(n, 1.0f);
        std::vector<f64> partial(width * 4, 0.0);
        ComputeGraph g;
        std::vector<NodeId> prev;
        for (u32 layer = 0; layer < 4; ++layer) {
            std::vector<NodeId> cur;
            for (u32 w = 0; w < width; ++w) {
                const u64 lo = n * w / width;
                const u64 hi = n * (w + 1) / width;
                const usize slot = layer * width + w;
                cur.push_back(g.addCpuNode("n", [&, lo, hi, slot] {
                    f64 s = 0.0;
                    for (u64 i = lo; i < hi; ++i) {
                        s += data[i];
                    }
                    partial[slot] = s;
                    return ok();
                }));
                for (NodeId p : prev) {
                    if (g.nodeCount() > 0 && (p % width) == w) {
                        (void)g.addDependency(p, cur.back());
                    }
                }
            }
            prev = cur;
        }
        std::string err;
        u32 peak = 0;
        Row r{"compute_graph", std::format("{} nodes", width * 4), n * 4};
        r.ms = measure(
            [&]() -> Status {
                auto res = g.run(ex);
                peak = std::max(peak, res.peakConcurrency);
                return res.status;
            },
            err);
        r.bytes = 16.0 * static_cast<double>(n);
        r.note = r.ms ? std::format("peak concurrency {}; {} per node", peak, fmtTime(*r.ms / (width * 4))) : "error: " + err;
        add(std::move(r));
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--quick") {
            g_opt.quick = true;
            g_opt.budgetSec = 0.05;
            g_opt.skipAboveSec = 5.0;
        } else if (a == "--software") {
            g_opt.software = true;
        } else if (a == "--csv" && i + 1 < argc) {
            g_opt.csv = argv[++i];
        } else if (a == "--max" && i + 1 < argc) {
            g_opt.maxElements = std::stoull(argv[++i]);
        } else if (a == "--filter" && i + 1 < argc) {
            g_opt.filter = argv[++i];
        } else {
            std::printf("usage: computoryta_bench [--quick] [--csv file] [--max elements] [--filter name] [--software]\n");
            return 2;
        }
    }
    ComputeContextDesc d;
    d.enableProfiling = true;
    d.includeSoftwareAdapters = g_opt.software;
    auto ctx = ComputeContext::create(d);
    if (!ctx) {
        std::printf("context: %s\n", ctx.error().message.c_str());
        return 1;
    }
    GpuEnv gpu;
    auto sel = ctx->selectDevice({g_opt.software ? DevicePreference::SoftwareGpu : DevicePreference::HighPerformanceGpu, std::nullopt, false});
    if (sel) {
        gpu.device = *sel;
        gpu.builtins = builtinGpuKernelsAvailable(gpu.device.backend());
    }
    const auto& cpu = ctx->devices()[0];
    std::printf("Computoryta %s benchmark%s\n", libraryVersion().string, g_opt.quick ? " (quick)" : "");
    std::printf("CPU : %s, %u hardware threads (%u workers + caller), SIMD %s\n", cpu.name.c_str(), CpuExecutor::hardwareThreads(), ctx->cpuExecutor().workerCount(),
        std::string(toString(activeSimdBackend())).c_str());
    std::printf("GPU : %s\n", gpu ? std::format("{} ({}){}", gpu.device.info().name, toString(gpu.device.backend()), gpu.builtins ? "" : " — built-in kernels unavailable").c_str()
                                 : "none (GPU rows omitted)");
    std::printf("timing: median of repeated runs, budget %.2f s per row\n", g_opt.budgetSec);
    std::printf("\n  %-22s %-14s %10s  %12s\n", "benchmark", "variant", "elements", "time");

    auto opsPtr = gpu ? std::make_unique<ComputeOps>(ctx->cpuExecutor(), gpu.device) : std::make_unique<ComputeOps>(ctx->cpuExecutor());
    ComputeOps& ops = *opsPtr;
    benchElementwise(ops, gpu, "vector_addition", true);
    benchElementwise(ops, gpu, "vector_multiplication", false);
    benchDot(ops, gpu);
    benchMatmul(ops, gpu);
    benchReduce(ops, gpu);
    benchScan(ops, gpu);
    benchCopy(ctx->cpuExecutor());
    benchConv(ops, gpu);
    benchTransfer(gpu);
    benchDispatchOverhead(*ctx, gpu);
    benchGraph(ctx->cpuExecutor());

    if (!g_opt.csv.empty()) {
        std::ofstream f(g_opt.csv);
        f << "benchmark,variant,elements,median_ms,gpu_kernel_ms,gbps,gflops,note\n";
        for (const auto& r : g_rows) {
            f << r.bench << ',' << r.variant << ',' << r.elements << ',' << (r.ms ? std::format("{:.6f}", *r.ms) : "") << ','
              << (r.gpuMs ? std::format("{:.6f}", *r.gpuMs) : "") << ',' << (r.ms && r.bytes > 0 ? std::format("{:.3f}", r.bytes / (*r.ms * 1e6)) : "") << ','
              << (r.ms && r.flops > 0 ? std::format("{:.3f}", r.flops / (*r.ms * 1e6)) : "") << ",\"" << r.note << "\"\n";
        }
        std::printf("\nCSV written to %s\n", g_opt.csv.c_str());
    }
    return g_sink == 12345.678f ? 3 : 0;
}
