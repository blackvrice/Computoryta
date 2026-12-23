#pragma once
// CPU SIMD 기능 탐지 · 백엔드 선택 (simd).
//
//   const CpuFeatures& f = cpuFeatures();          // 한 번 탐지해 캐시
//   SimdBackend b = activeSimdBackend();            // 자동 선택 (지원 + 컴파일된 것 중 가장 넓은 것)
//   setSimdBackend(SimdBackend::Sse2);              // 수동 지정 — 지원하지 않으면 Unsupported (선택 바뀌지 않음)
//   resetSimdBackend();                              // 자동으로 되돌림
//
// 안전성: AVX 계열은 CPUID 비트뿐 아니라 OSXSAVE + XGETBV(XCR0) 로 운영체제가 YMM/ZMM 상태를 저장하는지까지
//         확인한다. 지원되지 않는 명령을 실행하는 경로는 선택될 수 없다 (Illegal Instruction 방지).
// 환경 변수 COMPUTORYTA_SIMD=scalar|sse2|sse4.1|avx|avx2|avx512|neon 로 처음 선택을 낮출 수 있다 (지원 범위 안에서만).
// SSE4.2 · SVE · SVE2 는 탐지 · 보고만 한다 — 0.1.0 에 전용 커널이 없으므로 백엔드로 선택할 수 없다.
// 스레드 안전: 모든 함수는 동시에 호출해도 된다 (선택 값은 원자 변수).

#include <string_view>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

enum class SimdBackend : u32 {
    Scalar = 0,
    Sse2 = 1,
    Sse41 = 2,
    Avx = 3,
    Avx2 = 4,   // AVX2 + FMA + F16C
    Avx512 = 5, // AVX-512F (+ OS ZMM 상태)
    Neon = 6,
    Sse42 = 7,  // 탐지만 (커널 없음)
    Sve = 8,    // 탐지만
    Sve2 = 9,   // 탐지만
};
inline constexpr u32 kSimdBackendCount = 10;

[[nodiscard]] constexpr std::string_view toString(SimdBackend b) noexcept {
    switch (b) {
    case SimdBackend::Scalar: return "Scalar";
    case SimdBackend::Sse2: return "SSE2";
    case SimdBackend::Sse41: return "SSE4.1";
    case SimdBackend::Avx: return "AVX";
    case SimdBackend::Avx2: return "AVX2+FMA";
    case SimdBackend::Avx512: return "AVX-512F";
    case SimdBackend::Neon: return "NEON";
    case SimdBackend::Sse42: return "SSE4.2";
    case SimdBackend::Sve: return "SVE";
    case SimdBackend::Sve2: return "SVE2";
    }
    return "Unknown";
}

struct CpuFeatures {
    std::string_view architecture; // "x86-64" · "arm64" · "unknown"
    // x86
    bool sse2 = false, sse3 = false, ssse3 = false, sse41 = false, sse42 = false, popcnt = false;
    bool avx = false, avx2 = false, fma = false, f16c = false, bmi2 = false;
    bool avx512f = false, avx512dq = false, avx512bw = false, avx512vl = false;
    bool osxsave = false;      // OS 가 XSAVE 를 켰다
    bool osYmmState = false;   // XCR0: SSE + AVX 상태 저장 (AVX 실행 가능)
    bool osZmmState = false;   // XCR0: opmask + ZMM 상태 저장 (AVX-512 실행 가능)
    // ARM
    bool neon = false, armFp16 = false, sve = false, sve2 = false;
};

[[nodiscard]] const CpuFeatures& cpuFeatures() noexcept;

// 이 바이너리에 그 백엔드의 커널이 컴파일되어 있는가
[[nodiscard]] bool isSimdBackendCompiled(SimdBackend backend) noexcept;
// 이 CPU · OS 에서 실행할 수 있는가 (하드웨어 기능 기준 — 커널 유무와 무관)
[[nodiscard]] bool isSimdBackendSupportedByCpu(SimdBackend backend) noexcept;
// 컴파일됨 && CPU 지원 — 선택 가능
[[nodiscard]] bool isSimdBackendAvailable(SimdBackend backend) noexcept;

[[nodiscard]] SimdBackend bestSimdBackend() noexcept;
[[nodiscard]] SimdBackend activeSimdBackend() noexcept;
Status setSimdBackend(SimdBackend backend);
void resetSimdBackend() noexcept;

COMPUTORYTA_NAMESPACE_END
