#pragma once
// 연산 장치 (device). CPU · GPU 모두 같은 인터페이스.
//
//   ComputeDevice dev = *context.selectDevice({.preference = DevicePreference::HighPerformanceGpu});
//   ComputeBuffer buf = *dev.createBuffer({.sizeBytes = 4096});
//   ComputeKernel add = *dev.createBuiltinKernel(BuiltinKernel::VectorAddF32);
//   ComputeCommandList cmd = dev.createCommandList();
//   dev.defaultQueue().submit(cmd).wait();
//
// 수명: ComputeDevice 는 참조 계수 핸들이다. 장치에서 만든 객체 (Buffer · Kernel · Queue) 가 장치를 붙잡으므로
//       어떤 순서로 해제해도 안전하다.
// 스레드 안전: 모든 함수는 여러 스레드에서 동시에 호출해도 된다.

#include <memory>
#include <string_view>

#include <computoryta/buffer/ComputeBuffer.hpp>
#include <computoryta/core/Error.hpp>
#include <computoryta/device/DeviceInfo.hpp>
#include <computoryta/interop/NativeHandles.hpp>
#include <computoryta/kernel/ComputeKernel.hpp>
#include <computoryta/queue/ComputeCommandList.hpp>
#include <computoryta/queue/ComputeQueue.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct DeviceImpl;
}

struct DeviceMemoryStats {
    u64 allocatedBytes = 0;  // 이 SDK 가 이 장치에 할당해 아직 해제하지 않은 Buffer 바이트
    u64 peakAllocatedBytes = 0;
    u64 bufferCount = 0;
    u64 totalAllocations = 0;
    u64 budgetBytes = 0;     // 운영체제가 알려 준 예산 (0 = 알 수 없음)
    u64 osUsageBytes = 0;    // 운영체제가 알려 준 프로세스 사용량 (0 = 알 수 없음)
};

class ComputeDevice {
public:
    ComputeDevice() = default;
    explicit ComputeDevice(std::shared_ptr<detail::DeviceImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] const ComputeDeviceInfo& info() const noexcept;
    [[nodiscard]] ComputeBackend backend() const noexcept { return info().backend; }
    [[nodiscard]] bool isCpu() const noexcept { return backend() == ComputeBackend::Cpu; }

    [[nodiscard]] ComputeResult<ComputeBuffer> createBuffer(const ComputeBufferDesc& desc);
    [[nodiscard]] ComputeResult<ComputeKernel> createKernel(const ComputeKernelDesc& desc);
    [[nodiscard]] ComputeResult<ComputeKernel> createBuiltinKernel(BuiltinKernel kernel);
    [[nodiscard]] ComputeCommandList createCommandList();
    [[nodiscard]] ComputeQueue defaultQueue();
    [[nodiscard]] ComputeResult<ComputeQueue> createQueue();

    // 이름으로 등록 · 조회 (장치별 레지스트리). 같은 이름을 다시 등록하면 AlreadyExists 대신 InvalidArgument.
    ComputeResult<ComputeKernel> registerKernel(const ComputeKernelDesc& desc);
    [[nodiscard]] ComputeResult<ComputeKernel> findKernel(std::string_view name) const;
    Status unregisterKernel(std::string_view name);

    [[nodiscard]] DeviceMemoryStats memoryStats() const;
    // 모든 큐의 제출이 끝날 때까지
    Status waitIdle();
    [[nodiscard]] bool isLost() const noexcept;
    [[nodiscard]] NativeHandles nativeHandles() const noexcept;
    [[nodiscard]] ComputeResult<NativeBufferHandle> nativeBuffer(const ComputeBuffer& buffer) const;

    [[nodiscard]] const std::shared_ptr<detail::DeviceImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::DeviceImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
