// CPU 기능 탐지 (CPUID · XGETBV · HWCAP) 와 SIMD 백엔드 선택. 기본 ISA 로 컴파일한다.
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include <computoryta/simd/SimdFeatures.hpp>

#include "SimdTable.hpp"

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#define CPTY_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(_M_ARM64) || defined(__aarch64__)
#define CPTY_ARM64 1
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#endif

COMPUTORYTA_NAMESPACE_BEGIN

namespace simd_detail {
// 컴파일되지 않은 ISA 의 대체 정의 (CMake 가 COMPUTORYTA_SIMD_<ISA>=1 을 준다)
#if !COMPUTORYTA_SIMD_SSE2
const SimdKernelTable* sse2Table() noexcept { return nullptr; }
#endif
#if !COMPUTORYTA_SIMD_SSE41
const SimdKernelTable* sse41Table() noexcept { return nullptr; }
#endif
#if !COMPUTORYTA_SIMD_AVX
const SimdKernelTable* avxTable() noexcept { return nullptr; }
#endif
#if !COMPUTORYTA_SIMD_AVX2
const SimdKernelTable* avx2Table() noexcept { return nullptr; }
#endif
#if !COMPUTORYTA_SIMD_AVX512
const SimdKernelTable* avx512Table() noexcept { return nullptr; }
#endif
#if !COMPUTORYTA_SIMD_NEON
const SimdKernelTable* neonTable() noexcept { return nullptr; }
#endif
} // namespace simd_detail

namespace {

#if CPTY_X86
void cpuid(u32 leaf, u32 sub, u32 out[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<u32>(r[i]);
    }
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, sub, a, b, c, d);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
#endif
}

u64 xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    u32 lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (u64{hi} << 32) | lo;
#endif
}
#endif

CpuFeatures detect() {
    CpuFeatures f;
#if CPTY_X86
    f.architecture = "x86-64";
    u32 r[4];
    cpuid(0, 0, r);
    const u32 maxLeaf = r[0];
    if (maxLeaf >= 1) {
        cpuid(1, 0, r);
        const u32 ecx = r[2];
        const u32 edx = r[3];
        f.sse2 = (edx >> 26) & 1;
        f.sse3 = ecx & 1;
        f.ssse3 = (ecx >> 9) & 1;
        f.fma = (ecx >> 12) & 1;
        f.sse41 = (ecx >> 19) & 1;
        f.sse42 = (ecx >> 20) & 1;
        f.popcnt = (ecx >> 23) & 1;
        f.osxsave = (ecx >> 27) & 1;
        f.avx = (ecx >> 28) & 1;
        f.f16c = (ecx >> 29) & 1;
    }
    if (f.osxsave) {
        const u64 xcr0 = xgetbv0();
        f.osYmmState = (xcr0 & 0x6) == 0x6;           // SSE(1) + AVX(2)
        f.osZmmState = f.osYmmState && (xcr0 & 0xE0) == 0xE0; // opmask(5) + ZMM_Hi256(6) + Hi16_ZMM(7)
    }
    if (maxLeaf >= 7) {
        cpuid(7, 0, r);
        const u32 ebx = r[1];
        f.avx2 = (ebx >> 5) & 1;
        f.bmi2 = (ebx >> 8) & 1;
        f.avx512f = (ebx >> 16) & 1;
        f.avx512dq = (ebx >> 17) & 1;
        f.avx512bw = (ebx >> 30) & 1;
        f.avx512vl = (ebx >> 31) & 1;
    }
#elif CPTY_ARM64
    f.architecture = "arm64";
    f.neon = true; // AArch64 에서 Advanced SIMD 는 필수
#if defined(__linux__)
    const unsigned long hw = getauxval(AT_HWCAP);
    const unsigned long hw2 = getauxval(AT_HWCAP2);
    f.armFp16 = (hw & (1ul << 9)) != 0;  // HWCAP_FPHP
    f.sve = (hw & (1ul << 22)) != 0;     // HWCAP_SVE
    f.sve2 = (hw2 & (1ul << 1)) != 0;    // HWCAP2_SVE2
#elif defined(__APPLE__)
    int v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_FP16", &v, &len, nullptr, 0) == 0) {
        f.armFp16 = v != 0;
    }
    f.sve = false; // Apple Silicon 은 SVE 를 제공하지 않는다
#elif defined(_WIN32)
#ifdef PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
    f.sve = IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
    f.sve2 = IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#endif
#else
    f.architecture = "unknown";
#endif
    return f;
}

const simd_detail::SimdKernelTable* tableOf(SimdBackend b) noexcept {
    using namespace simd_detail;
    switch (b) {
    case SimdBackend::Scalar: return scalarTable();
    case SimdBackend::Sse2: return sse2Table();
    case SimdBackend::Sse41: return sse41Table();
    case SimdBackend::Avx: return avxTable();
    case SimdBackend::Avx2: return avx2Table();
    case SimdBackend::Avx512: return avx512Table();
    case SimdBackend::Neon: return neonTable();
    default: return nullptr; // SSE4.2 · SVE · SVE2: 탐지 전용
    }
}

constexpr std::array<SimdBackend, 7> kPreference{SimdBackend::Avx512, SimdBackend::Avx2, SimdBackend::Avx, SimdBackend::Sse41,
    SimdBackend::Sse2, SimdBackend::Neon, SimdBackend::Scalar};

std::atomic<u32> g_active{~u32{0}}; // ~0 = 아직 선택 안 함

SimdBackend parseEnv(SimdBackend best) {
    std::string v;
#if defined(_MSC_VER)
    char* raw = nullptr;
    usize rawLen = 0;
    if (_dupenv_s(&raw, &rawLen, "COMPUTORYTA_SIMD") != 0 || raw == nullptr) {
        return best;
    }
    v = raw;
    std::free(raw);
#else
    const char* env = std::getenv("COMPUTORYTA_SIMD"); // NOLINT(concurrency-mt-unsafe) — 처음 한 번
    if (env == nullptr) {
        return best;
    }
    v = env;
#endif
    for (auto& ch : v) {
        ch = static_cast<char>(ch >= 'A' && ch <= 'Z' ? ch - 'A' + 'a' : ch);
    }
    SimdBackend want = best;
    if (v == "scalar") want = SimdBackend::Scalar;
    else if (v == "sse2") want = SimdBackend::Sse2;
    else if (v == "sse4.1" || v == "sse41") want = SimdBackend::Sse41;
    else if (v == "avx") want = SimdBackend::Avx;
    else if (v == "avx2") want = SimdBackend::Avx2;
    else if (v == "avx512") want = SimdBackend::Avx512;
    else if (v == "neon") want = SimdBackend::Neon;
    return isSimdBackendAvailable(want) ? want : best;
}

} // namespace

const CpuFeatures& cpuFeatures() noexcept {
    static const CpuFeatures f = detect();
    return f;
}

bool isSimdBackendCompiled(SimdBackend backend) noexcept { return tableOf(backend) != nullptr; }

bool isSimdBackendSupportedByCpu(SimdBackend backend) noexcept {
    const CpuFeatures& f = cpuFeatures();
    switch (backend) {
    case SimdBackend::Scalar: return true;
    case SimdBackend::Sse2: return f.sse2;
    case SimdBackend::Sse41: return f.sse2 && f.sse41;
    case SimdBackend::Sse42: return f.sse2 && f.sse41 && f.sse42;
    case SimdBackend::Avx: return f.avx && f.osYmmState && f.sse41;
    case SimdBackend::Avx2: return f.avx && f.avx2 && f.fma && f.f16c && f.osYmmState;
    case SimdBackend::Avx512: return f.avx512f && f.osZmmState && f.fma && f.f16c;
    case SimdBackend::Neon: return f.neon;
    case SimdBackend::Sve: return f.sve;
    case SimdBackend::Sve2: return f.sve2;
    }
    return false;
}

bool isSimdBackendAvailable(SimdBackend backend) noexcept { return isSimdBackendCompiled(backend) && isSimdBackendSupportedByCpu(backend); }

SimdBackend bestSimdBackend() noexcept {
    for (SimdBackend b : kPreference) {
        if (isSimdBackendAvailable(b)) {
            return b;
        }
    }
    return SimdBackend::Scalar;
}

SimdBackend activeSimdBackend() noexcept {
    u32 v = g_active.load(std::memory_order_acquire);
    if (v == ~u32{0}) {
        const SimdBackend chosen = parseEnv(bestSimdBackend());
        u32 expected = ~u32{0};
        g_active.compare_exchange_strong(expected, static_cast<u32>(chosen), std::memory_order_acq_rel);
        v = g_active.load(std::memory_order_acquire);
    }
    return static_cast<SimdBackend>(v);
}

Status setSimdBackend(SimdBackend backend) {
    if (!isSimdBackendCompiled(backend)) {
        return makeError(ErrorCode::Unsupported, std::string("setSimdBackend: ") + std::string(toString(backend)) + " kernels are not compiled into this build");
    }
    if (!isSimdBackendSupportedByCpu(backend)) {
        return makeError(ErrorCode::Unsupported,
            std::string("setSimdBackend: ") + std::string(toString(backend)) + " is not supported by this CPU/OS");
    }
    g_active.store(static_cast<u32>(backend), std::memory_order_release);
    return ok();
}

void resetSimdBackend() noexcept { g_active.store(static_cast<u32>(bestSimdBackend()), std::memory_order_release); }

namespace simd_detail {
// SimdOps.cpp 가 쓰는 선택 도우미
const SimdKernelTable* resolveTable(const SimdBackend* requested, Status* error) {
    const SimdBackend b = requested != nullptr ? *requested : activeSimdBackend();
    if (requested != nullptr && !isSimdBackendAvailable(b)) {
        if (error != nullptr) {
            *error = makeError(ErrorCode::Unsupported, std::string("SIMD backend ") + std::string(toString(b)) + " is not available");
        }
        return nullptr;
    }
    return tableOf(b);
}
} // namespace simd_detail

COMPUTORYTA_NAMESPACE_END
