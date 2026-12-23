// 샘플: CPU/GPU 백엔드 비교 — 같은 연산을 모든 실행 정책으로 실행하고 시간 · Auto 결정을 보여 준다
#include <chrono>
#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    auto ctx = ComputeContext::create();
    if (!ctx) {
        return 1;
    }
    ComputeOps ops(*ctx); // 가장 좋은 GPU 를 자동으로 붙인다 (없으면 CPU 만)
    std::printf("GPU: %s\n", ops.hasGpu() ? ops.gpuDevice().info().name.c_str() : "none");
    for (usize n : {usize{1'000}, usize{100'000}, usize{10'000'000}}) {
        std::vector<f32> a(n, 1.5f), b(n, 2.0f), out(n);
        std::printf("\nvector add, %zu elements\n", n);
        for (auto p : {ExecutionPolicy::Sequential, ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd, ExecutionPolicy::Gpu,
                 ExecutionPolicy::Auto}) {
            (void)ops.add(p, a, b, out); // 예열
            const auto t0 = std::chrono::steady_clock::now();
            auto s = ops.add(p, a, b, out);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (!s) {
                std::printf("  %-13s unavailable: %s\n", std::string(toString(p)).c_str(), s.error().message.c_str());
                continue;
            }
            std::printf("  %-13s %10.1f us", std::string(toString(p)).c_str(), us);
            if (p == ExecutionPolicy::Auto) {
                std::printf("  -> %s (%s)", std::string(toString(ops.lastDecision().policy)).c_str(), ops.lastDecision().reason.c_str());
            }
            std::printf("\n");
        }
    }
    std::printf("\nNote: one-shot timings on this machine only; see benchmarks/ for repeated measurements.\n");
    return 0;
}
