// 샘플: GPU 행렬 곱 — ComputeOps (GPU 정책) 와 CPU 결과 비교, 장치 시간 측정
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    ComputeContextDesc d;
    d.enableProfiling = true;
    auto ctx = ComputeContext::create(d);
    if (!ctx) {
        std::printf("context: %s\n", ctx.error().message.c_str());
        return 1;
    }
    auto gpu = ctx->selectDevice({DevicePreference::HighPerformanceGpu, std::nullopt, false});
    if (!gpu) {
        std::printf("SKIPPED: no GPU device available (%s)\n", gpu.error().message.c_str());
        return 77;
    }
    if (!builtinGpuKernelsAvailable(gpu->backend())) {
        std::printf("SKIPPED: built-in GPU kernels not compiled into this build\n");
        return 77;
    }
    const u32 M = 1024, N = 1024, K = 1024;
    std::vector<f32> A(usize{M} * K), B(usize{K} * N), Cg(usize{M} * N), Cc(usize{M} * N);
    for (usize i = 0; i < A.size(); ++i) {
        A[i] = static_cast<f32>(i % 13) * 0.1f;
    }
    for (usize i = 0; i < B.size(); ++i) {
        B[i] = static_cast<f32>(i % 7) * 0.2f - 0.5f;
    }
    ComputeProfiler profiler;
    ComputeOps ops(ctx->cpuExecutor(), *gpu);
    ops.setProfiler(&profiler);
    std::printf("device: %s, %ux%u * %ux%u\n", gpu->info().name.c_str(), M, K, K, N);

    for (auto [policy, out] : {std::pair{ExecutionPolicy::Gpu, &Cg}, std::pair{ExecutionPolicy::ParallelSimd, &Cc}}) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto s = ops.matmul(policy, M, N, K, A, B, *out); !s) {
            std::printf("%s failed: %s\n", std::string(toString(policy)).c_str(), s.error().message.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  %-13s %8.2f ms total (%.1f GFLOP/s incl. transfers)\n", std::string(toString(policy)).c_str(), ms, 2.0 * M * N * K / (ms * 1e6));
    }
    for (const auto& r : profiler.records()) {
        if (r.gpuNs) {
            std::printf("  GPU kernel time (timestamps): %.2f ms of %.2f ms total\n", static_cast<double>(*r.gpuNs) / 1e6, static_cast<double>(r.totalNs) / 1e6);
        }
    }
    double maxRel = 0.0;
    for (usize i = 0; i < Cg.size(); ++i) {
        const double denom = std::max(1e-6, static_cast<double>(std::fabs(Cc[i])));
        maxRel = std::max(maxRel, std::fabs(static_cast<double>(Cg[i]) - Cc[i]) / denom);
    }
    std::printf("max relative difference GPU vs CPU: %.2e (not bit-identical by design — see docs/NUMERICS.md)\n", maxRel);
    return maxRel < 1e-3 ? 0 : 1;
}
