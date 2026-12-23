#pragma once
// 연산 Buffer · Buffer View (buffer).
//
//   ComputeBufferDesc desc{.sizeBytes = n * sizeof(float), .memory = ComputeMemoryUsage::DeviceLocal};
//   ComputeResult<ComputeBuffer> buf = device.createBuffer(desc);
//   cmd.writeBuffer(*buf, 0, std::as_bytes(std::span(host)));       // 업로드는 CommandList 로
//
//   // 호스트에서 보이는 메모리 (Upload · Readback · Shared, CPU 장치의 모든 Buffer) 는 직접 매핑할 수 있다
//   auto ptr = buf->map();  ...  buf->unmap();
//
// 수명: ComputeBuffer 는 참조 계수 핸들이다. 기록된 CommandList 와 실행 중인 제출이 Buffer 를 붙잡으므로
//       사용자가 핸들을 놓아도 GPU 가 다 쓸 때까지 메모리는 해제되지 않는다.
// 스레드 안전: 서로 다른 Buffer 는 동시에 써도 된다. 같은 Buffer 의 map/unmap 은 내부 잠금으로 직렬화된다.
//              매핑한 메모리에 대한 동시 접근 · 실행 중 제출과의 경쟁은 호출자가 Event 로 막는다.

#include <memory>
#include <span>
#include <string>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct BufferImpl;
}

enum class ComputeMemoryUsage : u32 {
    DeviceLocal = 0, // 장치 전용 (GPU: VRAM / DEFAULT 힙). 호스트 매핑 불가
    Upload = 1,      // 호스트 쓰기 → 장치 읽기 (GPU: UPLOAD 힙)
    Readback = 2,    // 장치 쓰기 → 호스트 읽기 (GPU: READBACK 힙)
    Shared = 3,      // 호스트 · 장치 모두 읽기 쓰기 (UMA 장치 또는 CPU 장치에서만, caps.hostVisibleDeviceMemory)
};

[[nodiscard]] constexpr bool isHostVisible(ComputeMemoryUsage m) noexcept { return m != ComputeMemoryUsage::DeviceLocal; }

enum class ComputeBufferUsage : u32 {
    None = 0,
    Storage = 1u << 0,  // 커널이 읽고 쓰는 Buffer (UAV)
    CopySrc = 1u << 1,
    CopyDst = 1u << 2,
    Indirect = 1u << 3, // dispatchIndirect 인자
    Default = Storage | CopySrc | CopyDst,
};
COMPUTORYTA_FLAGS(ComputeBufferUsage)

struct ComputeBufferDesc {
    u64 sizeBytes = 0;
    ComputeMemoryUsage memory = ComputeMemoryUsage::DeviceLocal;
    ComputeBufferUsage usage = ComputeBufferUsage::Default;
    u32 alignment = 0; // 호스트 메모리 정렬 (0 = 64바이트). GPU 백엔드는 API 정렬을 따른다
    std::string debugName;
};

class ComputeBuffer;

// Buffer 의 연속 구간. 바인딩 · 복사의 단위. sizeBytes == kWholeSize 면 offset 부터 끝까지.
struct ComputeBufferView {
    static constexpr u64 kWholeSize = ~u64{0};
    std::shared_ptr<detail::BufferImpl> impl;
    u64 offsetBytes = 0;
    u64 sizeBytes = kWholeSize;

    [[nodiscard]] bool valid() const noexcept { return impl != nullptr; }
};

class ComputeBuffer {
public:
    ComputeBuffer() = default;
    explicit ComputeBuffer(std::shared_ptr<detail::BufferImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] u64 size() const noexcept;
    [[nodiscard]] ComputeMemoryUsage memory() const noexcept;
    [[nodiscard]] ComputeBufferUsage usage() const noexcept;
    [[nodiscard]] const std::string& debugName() const noexcept;

    // 호스트에서 보이는 Buffer 만. 매핑은 중첩할 수 없다 (InvalidState).
    [[nodiscard]] ComputeResult<std::span<std::byte>> map();
    Status unmap();

    // 호스트에서 보이는 Buffer 의 편의 함수 (map → memcpy → unmap). 장치 전용 Buffer 는 CommandList 를 쓴다.
    Status write(u64 offsetBytes, std::span<const std::byte> data);
    Status read(u64 offsetBytes, std::span<std::byte> out);

    [[nodiscard]] ComputeBufferView view(u64 offsetBytes = 0, u64 sizeBytes = ComputeBufferView::kWholeSize) const {
        return ComputeBufferView{m_impl, offsetBytes, sizeBytes};
    }
    operator ComputeBufferView() const { return view(); } // NOLINT(google-explicit-constructor)

    [[nodiscard]] const std::shared_ptr<detail::BufferImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::BufferImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
