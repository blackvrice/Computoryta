// AVX 커널 (256비트 float, FMA · F16C 없음). /arch:AVX · -mavx 로 컴파일한다.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {
#include "SimdAvxCommon.inl"
struct V : AvxBase {
    static constexpr u32 kBackend = 3;
};
} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END

#include "SimdKernels.inl"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* avxTable() noexcept { return &kTable; }
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
