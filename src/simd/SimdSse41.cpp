// SSE4.1 커널 (blendv · pmovzx). GCC/Clang 은 -msse4.1 로 컴파일한다.
#include <cstdint>
#include <cstring>
#include <smmintrin.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
#include "SimdSseCommon.inl"
struct V : SseBase {
    static constexpr u32 kBackend = 2;
    static R blend(R m, R a, R b) { return _mm_blendv_ps(b, a, m); }
    static R loadU8AsF32(const u8* p) {
        int v;
        std::memcpy(&v, p, 4);
        return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(v)));
    }
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* sse41Table() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
