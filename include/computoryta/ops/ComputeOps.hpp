#pragma once
// 정책 기반 고수준 연산 (ops) — 같은 호출을 Sequential · Parallel · SIMD · ParallelSIMD · GPU · Auto 로 실행.
//
//   ComputeOps ops(context);                         // CPU 실행기 + (있으면) 하드웨어 GPU
//   COMPUTORYTA_TRY(ops.add(ExecutionPolicy::Auto, a, b, out));
//   ComputeResult<f32> d = ops.dot(ExecutionPolicy::ParallelSimd, a, b);
//   COMPUTORYTA_TRY(ops.matmul(ExecutionPolicy::Gpu, M, N, K, A, B, C));   // GPU 가 없으면 Unsupported
//   PolicyDecision last = ops.lastDecision();        // Auto 가 고른 정책과 이유
//
// GPU 정책은 호스트 데이터를 장치로 올리고, 내장 커널을 실행하고, 결과를 내려받은 뒤 반환한다 (동기).
// 장치 Buffer 는 내부 ComputeMemoryPool 로 재사용한다. 결과의 수치 차이는 docs/NUMERICS.md.
// 스레드 안전: 한 ComputeOps 는 한 스레드에서 쓴다 (lastDecision · 풀 상태). 스레드마다 하나씩 만들면 된다.

#include <memory>
#include <optional>
#include <span>

#include <computoryta/core/Error.hpp>
#include <computoryta/cpu/CpuExecutor.hpp>
#include <computoryta/device/ComputeContext.hpp>
#include <computoryta/ops/ExecutionPolicy.hpp>
#include <computoryta/profiling/ComputeProfiler.hpp>
#include <computoryta/simd/SimdOps.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

class ComputeOps {
public:
    // GPU 없이 CPU 정책만
    explicit ComputeOps(CpuExecutor& executor);
    // 컨텍스트의 실행기 + selectDevice(Default, allowCpuFallback = false) 로 고른 GPU (없으면 CPU 정책만)
    explicit ComputeOps(ComputeContext& context);
    ComputeOps(CpuExecutor& executor, ComputeDevice gpu);
    ~ComputeOps();
    ComputeOps(const ComputeOps&) = delete;
    ComputeOps& operator=(const ComputeOps&) = delete;

    [[nodiscard]] bool hasGpu() const noexcept;
    [[nodiscard]] const ComputeDevice& gpuDevice() const noexcept;
    [[nodiscard]] PolicyEnvironment environment() const;
    [[nodiscard]] const PolicyDecision& lastDecision() const noexcept;
    void setProfiler(ComputeProfiler* profiler) noexcept;
    void setNumericMode(NumericMode mode) noexcept;

    Status add(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b, std::span<f32> out);
    Status mul(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b, std::span<f32> out);
    // y = alpha * x + y
    Status saxpy(ExecutionPolicy policy, f32 alpha, std::span<const f32> x, std::span<f32> y);
    ComputeResult<f32> dot(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b);
    ComputeResult<f32> sum(ExecutionPolicy policy, std::span<const f32> a);
    // C[MxN] = A[MxK] * B[KxN], 행 우선
    Status matmul(ExecutionPolicy policy, u32 m, u32 n, u32 k, std::span<const f32> a, std::span<const f32> b, std::span<f32> c);
    // 3x3 합성곱 (가장자리 clamp). in · out 은 W*H, kernel 은 9개 (행 우선)
    Status conv3x3(ExecutionPolicy policy, u32 width, u32 height, std::span<const f32> in, std::span<const f32, 9> kernel,
        std::span<f32> out);
    // 포함 접두 합 (CPU 정책만 — GPU 는 0.1.0 에서 Unsupported)
    Status prefixSum(ExecutionPolicy policy, std::span<const f32> in, std::span<f32> out);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
