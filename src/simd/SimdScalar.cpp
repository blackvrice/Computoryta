// 스칼라 참조 커널 (모든 플랫폼). 다른 백엔드의 정확도 비교 기준.
#include <cmath>
#include <cstdint>
#include <cstring>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
struct V {
    using R = f32;
    static constexpr usize W = 1;
    static constexpr usize kAlign = 4;
    static constexpr bool kHasFma = true; // std::fma 는 정의상 융합 (하드웨어 없으면 소프트웨어 — 느리지만 정확)
    static constexpr bool kHasF16 = false;
    static constexpr u32 kBackend = 0;

    static R loadu(const f32* p) { return *p; }
    static R loada(const f32* p) { return *p; }
    static void storeu(f32* p, R v) { *p = v; }
    static void storea(f32* p, R v) { *p = v; }
    static R set1(f32 v) { return v; }
    static R add(R a, R b) { return a + b; }
    static R sub(R a, R b) { return a - b; }
    static R mul(R a, R b) { return a * b; }
    static R div(R a, R b) { return a / b; }
    static R min(R a, R b) { return a < b ? a : b; }
    static R max(R a, R b) { return a > b ? a : b; }
    static R sqrt(R a) { return std::sqrt(a); }
    static R abs(R a) {
        u32 x;
        std::memcpy(&x, &a, 4);
        x &= 0x7FFFFFFFu;
        std::memcpy(&a, &x, 4);
        return a;
    }
    static R fmadd(R a, R b, R c) { return std::fma(a, b, c); }
    static u32 cmp(R a, R b, u32 op) {
        bool r = false;
        switch (op) {
        case 0: r = a < b; break;
        case 1: r = a <= b; break;
        case 2: r = a > b; break;
        case 3: r = a >= b; break;
        case 4: r = a == b; break;
        default: r = a != b; break;
        }
        return r ? 0xFFFFFFFFu : 0u;
    }
    static void storeMask(u32* p, u32 m) { *p = m; }
    static u32 loadMask(const u32* p) { return *p; }
    static bool maskNonZero(u32 m) { return m != 0; }
    static R blend(bool m, R a, R b) { return m ? a : b; }
    static f32 hsum(R v) { return v; }
    static f32 hmin(R v) { return v; }
    static f32 hmax(R v) { return v; }
    static R loadI32AsF32(const i32* p) { return static_cast<f32>(*p); }
    static void storeF32AsI32(i32* out, R x, bool round) {
        if (x != x) {
            *out = 0;
        } else if (x >= 2147483648.0f) {
            *out = INT32_MAX;
        } else if (x < -2147483648.0f) {
            *out = INT32_MIN;
        } else {
            *out = static_cast<i32>(round ? std::nearbyint(x) : x); // nearbyint: 현재 반올림 모드 (기본 = 짝수) — SIMD cvtps 와 같다
        }
    }
    static R loadU8AsF32(const u8* p) { return static_cast<f32>(*p); }
    static void f32ToF16(u16*, R) {}
    static R f16ToF32(const u16*) { return 0.0f; }
    static R dupColumn(const f32* p) { return *p; } // W < 4 에서는 쓰이지 않는다 (if constexpr 비템플릿 문맥 때문에 필요)
    template <int I>
    static R splat(R v) { return v; }
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* scalarTable() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
