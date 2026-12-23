// SSE2 커널 (x86-64 기준 명령 — 추가 컴파일 플래그 없음)
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
#include "SimdSseCommon.inl"
struct V : SseBase {
    static constexpr u32 kBackend = 1;
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* sse2Table() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
