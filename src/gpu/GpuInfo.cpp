// GPU 백엔드 공통 조회
#include <array>

#include <computoryta/core/Config.hpp>
#include <computoryta/gpu/GpuInfo.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

std::span<const ShaderFormat> acceptedShaderFormats(ComputeBackend backend) noexcept {
#if COMPUTORYTA_HAS_D3D12
    if (backend == ComputeBackend::D3D12) {
#if COMPUTORYTA_RUNTIME_SHADER_COMPILER
        static constexpr std::array<ShaderFormat, 3> f{ShaderFormat::Dxil, ShaderFormat::Dxbc, ShaderFormat::Hlsl};
#else
        static constexpr std::array<ShaderFormat, 2> f{ShaderFormat::Dxil, ShaderFormat::Dxbc};
#endif
        return f;
    }
#endif
    (void)backend;
    return {};
}

bool builtinGpuKernelsAvailable(ComputeBackend backend) noexcept {
#if COMPUTORYTA_HAS_D3D12 && COMPUTORYTA_D3D12_BUILTIN_FORMAT != 0
    return backend == ComputeBackend::D3D12;
#else
    (void)backend;
    return false;
#endif
}

bool runtimeShaderCompilerCompiled() noexcept {
#if COMPUTORYTA_HAS_D3D12 && COMPUTORYTA_RUNTIME_SHADER_COMPILER
    return true;
#else
    return false;
#endif
}

COMPUTORYTA_NAMESPACE_END
