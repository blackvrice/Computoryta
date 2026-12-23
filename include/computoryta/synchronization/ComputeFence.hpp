#pragma once
// 단조 증가 타임라인 Fence (synchronization).
//
//   ComputeFence fence = ComputeFence::create();
//   queueA.signal(fence, 1);           // queueA 의 앞선 작업이 모두 끝나면 값이 1 이 된다
//   queueB.wait(fence, 1);             // queueB 의 이후 제출은 값이 1 이상이 될 때까지 시작하지 않는다
//   fence.waitFor(1, 100ms);           // 호스트 대기
//
// 0.1.0 의 Fence 는 호스트 타임라인이다 — 서로 다른 장치 · 백엔드의 큐 사이에서도 동작한다. 같은 큐 안의
// GPU 동기화는 백엔드의 네이티브 Fence (D3D12 ID3D12Fence) 가 맡는다. 값은 줄어들지 않는다 (작은 값의 signal 은 무시).
// 스레드 안전: 모든 함수는 동시에 호출해도 된다.

#include <chrono>
#include <memory>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct FenceState;
}

class ComputeFence {
public:
    ComputeFence() = default;
    explicit ComputeFence(std::shared_ptr<detail::FenceState> state) noexcept : m_state(std::move(state)) {}

    [[nodiscard]] static ComputeFence create(u64 initialValue = 0);

    [[nodiscard]] bool valid() const noexcept { return m_state != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] u64 value() const noexcept;
    void signal(u64 value) const;          // 호스트에서 값을 올린다
    Status wait(u64 value) const;
    Status waitFor(u64 value, std::chrono::nanoseconds timeout) const;

    [[nodiscard]] const std::shared_ptr<detail::FenceState>& state() const noexcept { return m_state; }

private:
    std::shared_ptr<detail::FenceState> m_state;
};

COMPUTORYTA_NAMESPACE_END
