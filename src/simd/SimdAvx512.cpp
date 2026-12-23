// AVX-512F 커널 (512비트, 마스크 레지스터). /arch:AVX512 · -mavx512f -mfma -mf16c 로 컴파일한다.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
struct V {
    using R = __m512;
    static constexpr usize W = 16;
    static constexpr usize kAlign = 64;
    static constexpr bool kHasFma = true;
    static constexpr bool kHasF16 = true;
    static constexpr u32 kBackend = 5;

    static R loadu(const f32* p) { return _mm512_loadu_ps(p); }
    static R loada(const f32* p) { return _mm512_load_ps(p); }
    static void storeu(f32* p, R v) { _mm512_storeu_ps(p, v); }
    static void storea(f32* p, R v) { _mm512_store_ps(p, v); }
    static R set1(f32 v) { return _mm512_set1_ps(v); }
    static R add(R a, R b) { return _mm512_add_ps(a, b); }
    static R sub(R a, R b) { return _mm512_sub_ps(a, b); }
    static R mul(R a, R b) { return _mm512_mul_ps(a, b); }
    static R div(R a, R b) { return _mm512_div_ps(a, b); }
    static R min(R a, R b) { return _mm512_min_ps(a, b); }
    static R max(R a, R b) { return _mm512_max_ps(a, b); }
    static R sqrt(R a) { return _mm512_sqrt_ps(a); }
    static R abs(R a) { return _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(a), _mm512_set1_epi32(0x7FFFFFFF))); }
    static R fmadd(R a, R b, R c) { return _mm512_fmadd_ps(a, b, c); }
    static __mmask16 cmp(R a, R b, u32 op) {
        switch (op) {
        case 0: return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ);
        case 1: return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ);
        case 2: return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ);
        case 3: return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ);
        case 4: return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ);
        default: return _mm512_cmp_ps_mask(a, b, _CMP_NEQ_UQ);
        }
    }
    static void storeMask(u32* p, __mmask16 m) { _mm512_storeu_si512(p, _mm512_maskz_mov_epi32(m, _mm512_set1_epi32(-1))); }
    static __m512i loadMask(const u32* p) { return _mm512_loadu_si512(p); }
    static __mmask16 maskNonZero(__m512i m) { return _mm512_test_epi32_mask(m, m); }
    static R blend(__mmask16 m, R a, R b) { return _mm512_mask_blend_ps(m, b, a); }
    static f32 hsum(R v) {
        const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmin(R v) {
        const __m256 h = _mm256_min_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        __m128 s = _mm_min_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        s = _mm_min_ps(s, _mm_movehl_ps(s, s));
        s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static f32 hmax(R v) {
        const __m256 h = _mm256_max_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
        __m128 s = _mm_max_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
    static R loadI32AsF32(const i32* p) { return _mm512_cvtepi32_ps(_mm512_loadu_si512(p)); }
    static void storeF32AsI32(i32* out, R x, bool round) {
        __m512i r = round ? _mm512_cvtps_epi32(x) : _mm512_cvttps_epi32(x);
        r = _mm512_mask_mov_epi32(r, _mm512_cmp_ps_mask(x, _mm512_set1_ps(2147483648.0f), _CMP_GE_OQ), _mm512_set1_epi32(0x7FFFFFFF));
        r = _mm512_mask_mov_epi32(r, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), _mm512_setzero_si512());
        _mm512_storeu_si512(out, r);
    }
    static R loadU8AsF32(const u8* p) { return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion" // GCC 의 _mm512_cvtps_ph 매크로 (비최적화 빌드) 가 (__mmask16)-1 을 쓴다
#endif
    static void f32ToF16(u16* out, R x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm512_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    static R f16ToF32(const u16* p) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }
    static R dupColumn(const f32* p) { return _mm512_broadcast_f32x4(_mm_loadu_ps(p)); }
    template <int I>
    static R splat(R v) { return _mm512_permute_ps(v, _MM_SHUFFLE(I, I, I, I)); }
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* avx512Table() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
