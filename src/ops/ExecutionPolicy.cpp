// Auto 실행 정책 휴리스틱 — docs/ARCHITECTURE.md 7장
#include <algorithm>
#include <format>

#include <computoryta/ops/ExecutionPolicy.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

PolicyDecision choosePolicy(const OperationProfile& op, const PolicyEnvironment& env) {
    PolicyDecision d;
    const f64 n = static_cast<f64>(op.elements);
    if (op.elements == 0) {
        d.policy = ExecutionPolicy::Sequential;
        d.reason = "empty input";
        return d;
    }
    const f64 flops = n * std::max(0.0, op.flopsPerElement);
    const f64 bytes = n * std::max(0.0, op.bytesPerElement);
    const f64 simdGain = (env.simdAvailable && op.simdFriendly) ? std::max<f64>(1.0, env.simdWidthFloats * 0.5) : 1.0;
    const f64 threads = std::max<f64>(1.0, env.cpuThreads * std::clamp(env.parallelEfficiency, 0.01, 1.0)); // 실효 스레드 수
    const f64 bwSingle = env.cpuMemoryGBps / 3.0;                 // GB/s = bytes/ns
    const f64 bwAll = env.cpuMemoryGBps;

    // 마이크로초 단위 추정
    const f64 scalarUs = std::max(flops / (env.cpuScalarGflopsPerThread * 1e3), bytes / (bwSingle * 1e3));
    const f64 simdUs = std::max(flops / (env.cpuScalarGflopsPerThread * simdGain * 1e3), bytes / (bwSingle * 1e3));
    const f64 parallelSimdUs = env.parallelOverheadUs +
                               std::max(flops / (env.cpuScalarGflopsPerThread * simdGain * threads * 1e3), bytes / (bwAll * 1e3));

    ExecutionPolicy cpuPolicy = ExecutionPolicy::Sequential;
    f64 cpuUs = scalarUs;
    if (env.simdAvailable && op.simdFriendly && simdUs <= cpuUs) { // 같으면 (메모리 대역 한계) SIMD — 실측에서 캐시 안 크기는 SIMD 가 빠르다
        cpuPolicy = ExecutionPolicy::Simd;
        cpuUs = simdUs;
    }
    if (env.cpuThreads > 1 && parallelSimdUs < cpuUs) {
        cpuPolicy = (env.simdAvailable && op.simdFriendly) ? ExecutionPolicy::ParallelSimd : ExecutionPolicy::Parallel;
        cpuUs = parallelSimdUs;
    }
    d.policy = cpuPolicy;
    d.estimatedCpuUs = cpuUs;

    if (!env.gpuAvailable || !op.gpuKernelAvailable) {
        d.reason = std::format("{} (est. {:.1f} us); GPU not considered: {}", toString(cpuPolicy), cpuUs,
            !env.gpuAvailable ? "no GPU device" : "no GPU kernel for this operation");
        return d;
    }
    const f64 transferPerElem = op.transferBytesPerElement >= 0.0 ? op.transferBytesPerElement : op.bytesPerElement;
    const f64 transferBytes = op.location == DataLocation::Host ? n * transferPerElem : 0.0;
    if (env.gpuMemoryBytes != 0 && transferBytes > 0.8 * static_cast<f64>(env.gpuMemoryBytes)) {
        d.reason = std::format("{} (est. {:.1f} us); GPU rejected: working set exceeds 80% of GPU memory", toString(cpuPolicy), cpuUs);
        return d;
    }
    const f64 gpuUs = env.gpuDispatchOverheadUs + transferBytes / (env.transferGBps * 1e3) + flops / (env.gpuGflops * 1e3);
    d.estimatedGpuUs = gpuUs;
    if (gpuUs < cpuUs * 0.8) { // 20% 이상 이득일 때만 (추정 오차 여유)
        d.policy = ExecutionPolicy::Gpu;
        d.reason = std::format("GPU est. {:.1f} us (transfer {:.1f} us) < {} est. {:.1f} us", gpuUs,
            transferBytes / (env.transferGBps * 1e3), toString(cpuPolicy), cpuUs);
    } else {
        d.reason = std::format("{} est. {:.1f} us <= GPU est. {:.1f} us (dispatch {:.0f} us + transfer {:.1f} us)", toString(cpuPolicy), cpuUs,
            gpuUs, env.gpuDispatchOverheadUs, transferBytes / (env.transferGBps * 1e3));
    }
    return d;
}

COMPUTORYTA_NAMESPACE_END
