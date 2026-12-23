// NEON 커널 (ARM64 기준 명령 — 추가 플래그 없음). ★ 이 환경 (Windows x64) 에서는 컴파일 · 실행 검증하지 못했다.
#include <cstdint>
#include <cstring>
#include <arm_neon.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
struct V {
    using R = float32x4_t;
    static constexpr usize W = 4;
    static constexpr usize kAlign = 16;
    static constexpr bool kHasFma = true;
#if defined(_MSC_VER) && !defined(__clang__)
    static constexpr bool kHasF16 = false; // MSVC ARM64 의 float16x4_t 지원을 검증하지 못했다 — 소프트웨어 변환
#else
    static constexpr bool kHasF16 = true;
#endif
    static constexpr u32 kBackend = 6;

    static R loadu(const f32* p) { return vld1q_f32(p); }
    static R loada(const f32* p) { return vld1q_f32(p); }
    static void storeu(f32* p, R v) { vst1q_f32(p, v); }
    static void storea(f32* p, R v) { vst1q_f32(p, v); }
    static R set1(f32 v) { return vdupq_n_f32(v); }
    static R add(R a, R b) { return vaddq_f32(a, b); }
    static R sub(R a, R b) { return vsubq_f32(a, b); }
    static R mul(R a, R b) { return vmulq_f32(a, b); }
    static R div(R a, R b) { return vdivq_f32(a, b); }
    static R min(R a, R b) { return vbslq_f32(vcltq_f32(a, b), a, b); } // x86 minps 의미와 같게
    static R max(R a, R b) { return vbslq_f32(vcgtq_f32(a, b), a, b); }
    static R sqrt(R a) { return vsqrtq_f32(a); }
    static R abs(R a) { return vabsq_f32(a); }
    static R fmadd(R a, R b, R c) { return vfmaq_f32(c, a, b); }
    static uint32x4_t cmp(R a, R b, u32 op) {
        switch (op) {
        case 0: return vcltq_f32(a, b);
        case 1: return vcleq_f32(a, b);
        case 2: return vcgtq_f32(a, b);
        case 3: return vcgeq_f32(a, b);
        case 4: return vceqq_f32(a, b);
        default: return vmvnq_u32(vceqq_f32(a, b));
        }
    }
    static void storeMask(u32* p, uint32x4_t m) { vst1q_u32(p, m); }
    static uint32x4_t loadMask(const u32* p) { return vld1q_u32(p); }
    static uint32x4_t maskNonZero(uint32x4_t m) { return vtstq_u32(m, m); }
    static R blend(uint32x4_t m, R a, R b) { return vbslq_f32(m, a, b); }
    static f32 hsum(R v) { return vaddvq_f32(v); }
    static f32 pick(f32 a, f32 b, bool isMin) { return isMin ? (a < b ? a : b) : (a > b ? a : b); }
    static f32 hmin(R v) {
        return pick(pick(vgetq_lane_f32(v, 0), vgetq_lane_f32(v, 2), true), pick(vgetq_lane_f32(v, 1), vgetq_lane_f32(v, 3), true), true);
    }
    static f32 hmax(R v) {
        return pick(pick(vgetq_lane_f32(v, 0), vgetq_lane_f32(v, 2), false), pick(vgetq_lane_f32(v, 1), vgetq_lane_f32(v, 3), false), false);
    }
    static R loadI32AsF32(const i32* p) { return vcvtq_f32_s32(vld1q_s32(p)); }
    static void storeF32AsI32(i32* out, R x, bool round) {
        vst1q_s32(out, round ? vcvtnq_s32_f32(x) : vcvtq_s32_f32(x)); // 포화 · NaN → 0 (정의된 의미와 같다)
    }
    static R loadU8AsF32(const u8* p) {
        u32 v;
        std::memcpy(&v, p, 4);
        const uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(v));
        return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(b))));
    }
#if defined(_MSC_VER) && !defined(__clang__)
    static void f32ToF16(u16*, R) {}
    static R f16ToF32(const u16*) { return vdupq_n_f32(0.0f); }
#else
    static void f32ToF16(u16* out, R x) { vst1_u16(out, vreinterpret_u16_f16(vcvt_f16_f32(x))); }
    static R f16ToF32(const u16* p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
#endif
    static R dupColumn(const f32* p) { return vld1q_f32(p); }
    template <int I>
    static R splat(R v) { return vdupq_laneq_f32(v, I); }
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* neonTable() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
