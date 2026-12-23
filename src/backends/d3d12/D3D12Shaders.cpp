// 빌드 시 컴파일된 내장 커널 바이트코드 (src/backends/d3d12/shaders/*.hlsl → build/generated/shaders/*.h)
#include <windows.h> // fxc 가 생성한 헤더는 BYTE 를 쓴다

#include <span>

#include "D3D12Shaders.hpp"

#if COMPUTORYTA_D3D12_BUILTIN_FORMAT != 0
#include "conv3x3_f32.h"
#include "fill_u32.h"
#include "matmul_f32.h"
#include "reduce_sum_f32.h"
#include "saxpy_f32.h"
#include "vector_add_f32.h"
#include "vector_mul_f32.h"
#endif

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

ShaderFormat builtinD3D12ShaderFormat() noexcept {
#if COMPUTORYTA_D3D12_BUILTIN_FORMAT == 1
    return ShaderFormat::Dxil;
#elif COMPUTORYTA_D3D12_BUILTIN_FORMAT == 2
    return ShaderFormat::Dxbc;
#else
    return ShaderFormat::None;
#endif
}

std::span<const std::byte> builtinD3D12Shader([[maybe_unused]] BuiltinKernel kernel) noexcept {
#if COMPUTORYTA_D3D12_BUILTIN_FORMAT != 0
    const auto bytes = [](const auto& arr) { return std::as_bytes(std::span(arr)); };
    switch (kernel) {
    case BuiltinKernel::FillU32: return bytes(g_fill_u32);
    case BuiltinKernel::VectorAddF32: return bytes(g_vector_add_f32);
    case BuiltinKernel::VectorMulF32: return bytes(g_vector_mul_f32);
    case BuiltinKernel::SaxpyF32: return bytes(g_saxpy_f32);
    case BuiltinKernel::MatMulF32: return bytes(g_matmul_f32);
    case BuiltinKernel::ReduceSumF32: return bytes(g_reduce_sum_f32);
    case BuiltinKernel::Conv3x3F32: return bytes(g_conv3x3_f32);
    }
#endif
    return {};
}

} // namespace detail
COMPUTORYTA_NAMESPACE_END
