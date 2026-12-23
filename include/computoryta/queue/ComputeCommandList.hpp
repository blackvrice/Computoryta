#pragma once
// 백엔드 중립 명령 기록 (queue).
//
//   ComputeCommandList cmd = device.createCommandList();
//   COMPUTORYTA_TRY(cmd.writeBuffer(a, 0, std::as_bytes(std::span(hostA))));   // 데이터는 기록 시 복사된다
//   COMPUTORYTA_TRY(cmd.dispatch(kernel, {a, b, out}, constantsOf(n), DispatchSize::linear(n, 256)));
//   COMPUTORYTA_TRY(cmd.readBuffer(out, 0, std::as_writable_bytes(std::span(hostOut))));  // 완료 시 복사
//   ComputeEvent ev = queue.submit(cmd);
//
// 검증 (기록 시점): Buffer · Kernel 이 이 장치 것인지, 범위 · 오버플로, Buffer 사용 플래그, 바인딩 수,
//                   상수 크기, Dispatch 크기 (0 · 장치 한도), 같은 Buffer 의 겹치는 복사.
// 배리어: 백엔드가 명령 사이에 필요한 배리어 · 상태 전이를 자동으로 넣는다. barrier() 는 전체 메모리 배리어.
// 재사용: 같은 CommandList 를 여러 번 제출해도 된다 (submit 은 기록 내용의 스냅샷을 잡는다). reset() 으로 비운다.
// readBuffer 의 대상 메모리는 해당 Event 가 끝날 때까지 살아 있어야 한다.
// 스레드 안전: 한 CommandList 는 한 스레드에서 기록한다. 서로 다른 CommandList 는 동시에 기록해도 된다.

#include <array>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

#include <computoryta/buffer/ComputeBuffer.hpp>
#include <computoryta/core/Error.hpp>
#include <computoryta/kernel/ComputeKernel.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct CommandListImpl;
}

struct DispatchSize {
    u32 x = 1;
    u32 y = 1;
    u32 z = 1;

    // n 개 원소를 groupSize 스레드 그룹으로 덮는 1차원 크기
    [[nodiscard]] static constexpr DispatchSize linear(u64 elements, u32 groupSize) noexcept {
        const u64 g = groupSize == 0 ? 0 : (elements + groupSize - 1) / groupSize;
        return {static_cast<u32>(g > 0xFFFFFFFFull ? 0xFFFFFFFFull : g), 1, 1};
    }
    [[nodiscard]] constexpr u64 total() const noexcept { return u64{x} * y * z; }
};

// 상수 블록 도우미: constantsOf(n, 2.0f) → 리틀 엔디언 바이트 (각 값은 4바이트 정렬 위치에)
template <class... Ts>
[[nodiscard]] std::vector<std::byte> constantsOf(const Ts&... values) {
    static_assert(((sizeof(Ts) % 4 == 0) && ...), "constants must be 4-byte multiples");
    std::vector<std::byte> out;
    out.reserve((sizeof(Ts) + ... + 0));
    (
        [&] {
            const auto* p = reinterpret_cast<const std::byte*>(&values);
            out.insert(out.end(), p, p + sizeof(Ts));
        }(),
        ...);
    return out;
}

enum class CommandType : u32 {
    CopyBuffer,
    FillBuffer,
    WriteBuffer,
    ReadBuffer,
    Dispatch,
    DispatchIndirect,
    Barrier,
};

class ComputeCommandList {
public:
    ComputeCommandList() = default;
    explicit ComputeCommandList(std::shared_ptr<detail::CommandListImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    Status copyBuffer(const ComputeBufferView& src, const ComputeBufferView& dst, u64 sizeBytes);
    Status copyBuffer(const ComputeBuffer& src, u64 srcOffset, const ComputeBuffer& dst, u64 dstOffset, u64 sizeBytes);
    // u32 값으로 채운다. 범위는 4바이트 정렬.
    Status fillBuffer(const ComputeBufferView& dst, u32 value);
    // 호스트 → Buffer. data 는 지금 복사된다.
    Status writeBuffer(const ComputeBufferView& dst, u64 offsetBytes, std::span<const std::byte> data);
    // Buffer → 호스트. out 은 Event 완료 시 채워진다 (그때까지 살아 있어야 한다).
    Status readBuffer(const ComputeBufferView& src, u64 offsetBytes, std::span<std::byte> out);

    Status dispatch(const ComputeKernel& kernel, std::span<const ComputeBufferView> buffers,
        std::span<const std::byte> constants, DispatchSize groups);
    Status dispatch(const ComputeKernel& kernel, std::initializer_list<ComputeBufferView> buffers,
        std::span<const std::byte> constants, DispatchSize groups) {
        return dispatch(kernel, std::span<const ComputeBufferView>(buffers.begin(), buffers.size()), constants, groups);
    }
    // args 위치에 u32 x, y, z (12바이트). Buffer 에 ComputeBufferUsage::Indirect 가 있어야 한다.
    Status dispatchIndirect(const ComputeKernel& kernel, std::span<const ComputeBufferView> buffers,
        std::span<const std::byte> constants, const ComputeBufferView& args);

    Status barrier();
    void reset();

    [[nodiscard]] usize commandCount() const noexcept;
    [[nodiscard]] const std::shared_ptr<detail::CommandListImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::CommandListImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
