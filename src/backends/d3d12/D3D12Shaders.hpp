#pragma once
#include <span>

#include <computoryta/kernel/ComputeKernel.hpp>

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

// 이 빌드에 들어 있는 내장 셰이더 형식 (None = 빌드 시 셰이더 컴파일러가 없었음)
[[nodiscard]] ShaderFormat builtinD3D12ShaderFormat() noexcept;
// 내장 커널 바이트코드 (없으면 빈 span)
[[nodiscard]] std::span<const std::byte> builtinD3D12Shader(BuiltinKernel kernel) noexcept;

} // namespace detail
COMPUTORYTA_NAMESPACE_END
