#pragma once
// 백엔드 네이티브 객체 내보내기 (interop) — Graphoryta 등 다른 GPU SDK 와 장치 · 큐를 공유할 때.
//
//   NativeHandles h = device.nativeHandles();
//   if (h.backend == ComputeBackend::D3D12) {
//       auto* d3dDevice = static_cast<ID3D12Device*>(h.device);   // 소유권 없음 (AddRef 하지 않았다)
//   }
//
// 반대 방향 (외부 장치로 Computoryta 장치 만들기): ComputeContextDesc::externalD3D12Device.
// 포인터는 소유권이 없다. ComputeDevice 가 살아 있는 동안만 유효하다. 공개 헤더는 백엔드 헤더를 포함하지 않으므로 void*.

#include <computoryta/device/DeviceInfo.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

struct NativeHandles {
    ComputeBackend backend = ComputeBackend::Cpu;
    void* device = nullptr;       // D3D12: ID3D12Device* · Vulkan: VkDevice · Metal: id<MTLDevice>
    void* queue = nullptr;        // D3D12: ID3D12CommandQueue* (COMPUTE) — 기본 큐
    void* adapter = nullptr;      // D3D12: IDXGIAdapter1*
};

struct NativeBufferHandle {
    ComputeBackend backend = ComputeBackend::Cpu;
    void* resource = nullptr;     // D3D12: ID3D12Resource* · CPU: 호스트 포인터
    u64 offsetBytes = 0;
    u64 sizeBytes = 0;
};

COMPUTORYTA_NAMESPACE_END
