#pragma once
// 실행 정책 · Auto 휴리스틱 (ops).
//
//   PolicyDecision d = choosePolicy({.elements = n, .flopsPerElement = 1, .bytesPerElement = 12}, env);
//   std::println("{}: {}", toString(d.policy), d.reason);
//
// Auto 는 단순한 비용 모델로 CPU (순차 · SIMD · 병렬 SIMD) 와 GPU 의 예상 시간을 비교한다.
//   CPU 시간 = 고정 비용 + max(연산량 / CPU 처리율, 바이트 / 메모리 대역)
//   GPU 시간 = Dispatch 비용 + (데이터가 호스트에 있으면) 전송 바이트 / 전송 대역 + 연산량 / GPU 처리율
// GPU 가 항상 빠르다고 가정하지 않는다 — 호스트에 있는 메모리 대역 제한 연산 (vector add 등) 은 전송 비용 때문에
// 대부분 CPU 가 선택된다. 상수 (PolicyEnvironment 기본값) 는 개발 기계 한 대의 실측 (docs/BENCHMARKS.md §4) 으로 맞춘 대략값이며,
// 0.4.0 에서 실측 기반 자동 보정으로 바꿀 계획이다. 사용자는 언제든 정책을 직접 지정할 수 있다.

#include <string>
#include <string_view>

#include <computoryta/core/Types.hpp>
#include <computoryta/device/DeviceInfo.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

enum class ExecutionPolicy : u32 {
    Sequential = 0,   // 호출 스레드, 스칼라
    Parallel = 1,     // CpuExecutor, 스칼라
    Simd = 2,         // 호출 스레드, SIMD
    ParallelSimd = 3, // CpuExecutor + SIMD
    Gpu = 4,          // GPU 장치 (내장 커널)
    Auto = 5,
};

[[nodiscard]] constexpr std::string_view toString(ExecutionPolicy p) noexcept {
    switch (p) {
    case ExecutionPolicy::Sequential: return "Sequential";
    case ExecutionPolicy::Parallel: return "Parallel";
    case ExecutionPolicy::Simd: return "SIMD";
    case ExecutionPolicy::ParallelSimd: return "ParallelSIMD";
    case ExecutionPolicy::Gpu: return "GPU";
    case ExecutionPolicy::Auto: return "Auto";
    }
    return "Unknown";
}

enum class DataLocation : u32 { Host = 0, Device = 1 };

struct OperationProfile {
    u64 elements = 0;
    f64 flopsPerElement = 1.0;   // 원소당 부동소수점 연산 수 (matmul 은 2K)
    f64 bytesPerElement = 12.0;  // 원소당 호스트 메모리 트래픽 (읽기 + 쓰기)
    f64 transferBytesPerElement = -1.0; // GPU 로 옮길 바이트 (음수 = bytesPerElement)
    DataLocation location = DataLocation::Host;
    bool gpuKernelAvailable = true;
    bool simdFriendly = true;
};

struct PolicyEnvironment {
    u32 cpuThreads = 1;
    bool simdAvailable = false;
    u32 simdWidthFloats = 1;        // 4 (SSE/NEON) · 8 (AVX) · 16 (AVX-512)
    bool gpuAvailable = false;
    DeviceType gpuType = DeviceType::Unknown;
    u64 gpuMemoryBytes = 0;
    // 기본값: 개발 기계 (i7-14700K · GTX 1660 SUPER, PCIe 3.0) 의 Release 실측으로 맞춘 값 (docs/BENCHMARKS.md §4). 다른 기계에서는 다르다.
    f64 cpuScalarGflopsPerThread = 3.5; // 스칼라 matmul 실측 3.5 GFLOP/s
    f64 parallelEfficiency = 0.35;      // 실효 병렬 배율 / 하드웨어 스레드 (하이브리드 코어 · 메모리 한계). 실측 matmul 115 GFLOP/s
    f64 cpuMemoryGBps = 20.0;       // 호스트 메모리 대역 (단일 스레드는 이의 1/3 로 본다). 10M add 병렬 실측 18 GB/s
    f64 parallelOverheadUs = 15.0;  // 작업자 깨우기 · 합류
    f64 gpuGflops = 450.0;          // 내장 matmul 커널 실측 (GPU 타임스탬프)
    f64 transferGBps = 3.5;         // 호스트↔장치 실효 대역 (스테이징 memcpy 포함). 실측 3.2 – 5.1 GB/s
    f64 gpuDispatchOverheadUs = 140.0; // 제출 · 펜스 대기 왕복 실측
};

struct PolicyDecision {
    ExecutionPolicy policy = ExecutionPolicy::Sequential;
    std::string reason;
    f64 estimatedCpuUs = 0.0;
    f64 estimatedGpuUs = -1.0; // GPU 를 고려하지 않았으면 음수
};

[[nodiscard]] PolicyDecision choosePolicy(const OperationProfile& op, const PolicyEnvironment& env);

COMPUTORYTA_NAMESPACE_END
