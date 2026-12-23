#pragma once
// GPU 백엔드 공통 조회 (gpu).
//
//   if (gpuBackendCompiled(ComputeBackend::D3D12)) ...
//   std::span<const ShaderFormat> f = acceptedShaderFormats(ComputeBackend::D3D12);   // {Dxil, Dxbc, Hlsl*}
//   bool b = builtinGpuKernelsAvailable(ComputeBackend::D3D12);                        // 빌드 시 셰이더 컴파일 성공 여부
//
// (*) Hlsl 은 COMPUTORYTA_ENABLE_RUNTIME_SHADER_COMPILER=ON 빌드 + 런타임에 d3dcompiler_47.dll 이 있을 때만.
// GPU 장치 · 큐 · Buffer 자체는 ComputeContext / ComputeDevice 로 다룬다 (CPU 와 같은 인터페이스).

#include <span>

#include <computoryta/device/DeviceInfo.hpp>
#include <computoryta/kernel/ComputeKernel.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

[[nodiscard]] bool gpuBackendCompiled(ComputeBackend backend) noexcept;
[[nodiscard]] std::span<const ShaderFormat> acceptedShaderFormats(ComputeBackend backend) noexcept;
[[nodiscard]] bool builtinGpuKernelsAvailable(ComputeBackend backend) noexcept;
[[nodiscard]] bool runtimeShaderCompilerCompiled() noexcept;

COMPUTORYTA_NAMESPACE_END
