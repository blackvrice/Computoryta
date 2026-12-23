// AVX2 + FMA + F16C 커널. /arch:AVX2 · -mavx2 -mfma -mf16c 로 컴파일한다.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
#include "SimdAvxCommon.inl"
struct V : AvxBase {
    static constexpr u32 kBackend = 4;
    static constexpr bool kHasFma = true;
    static constexpr bool kHasF16 = true;
    static R fmadd(R a, R b, R c) { return _mm256_fmadd_ps(a, b, c); }
    static R maskNonZero(R m) {
        const __m256i z = _mm256_cmpeq_epi32(_mm256_castps_si256(m), _mm256_setzero_si256());
        return _mm256_castsi256_ps(_mm256_xor_si256(z, _mm256_set1_epi32(-1)));
    }
    static R loadU8AsF32(const u8* p) {
        return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
    }
    static void f32ToF16(u16* out, R x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT));
    }
    static R f16ToF32(const u16* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* avx2Table() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
