#pragma once
// 연산 큐 (queue). 장치마다 기본 큐가 하나 있고, createQueue 로 더 만들 수 있다.
//
//   ComputeQueue queue = device.defaultQueue();
//   ComputeEvent ev = queue.submit(cmd);                        // 비동기
//   COMPUTORYTA_TRY(queue.submitAndWait(cmd));                   // 동기
//
//   SubmitInfo info; info.waitEvents = {otherEvent};            // 다른 큐 · 장치의 Event 를 기다린 뒤 시작
//   queue.submit(cmd, info);
//
// 순서: 한 큐의 제출은 제출 순서대로 시작 · 완료된다. 서로 다른 큐 사이에는 순서가 없다 (Event · Fence 로 맞춘다).
// 오류: 검증 실패 · 장치 손실은 반환된 Event 가 Failed 가 된다 (submit 자체는 항상 Event 를 돌려준다).
// 스레드 안전: submit · signal · wait 는 여러 스레드에서 동시에 호출해도 된다.

#include <memory>
#include <span>
#include <vector>

#include <computoryta/core/Error.hpp>
#include <computoryta/queue/ComputeCommandList.hpp>
#include <computoryta/synchronization/ComputeEvent.hpp>
#include <computoryta/synchronization/ComputeFence.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct QueueImpl;
}

struct SubmitInfo {
    std::vector<ComputeEvent> waitEvents; // 모두 Completed 가 된 뒤 시작. 하나라도 실패하면 이 제출은 DependencyFailed
    const char* label = nullptr;          // 프로파일링 · 디버그 표시 (정적 문자열)
};

class ComputeQueue {
public:
    ComputeQueue() = default;
    explicit ComputeQueue(std::shared_ptr<detail::QueueImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    ComputeEvent submit(const ComputeCommandList& commands, const SubmitInfo& info = {});
    Status submitAndWait(const ComputeCommandList& commands, const SubmitInfo& info = {});

    // 앞선 제출이 모두 끝나면 fence 를 value 로 올린다.
    ComputeEvent signal(const ComputeFence& fence, u64 value);
    // 이후 제출은 fence 가 value 이상이 될 때까지 시작하지 않는다.
    Status wait(const ComputeFence& fence, u64 value);

    // 지금까지 제출한 작업이 모두 끝날 때까지 (실패한 제출이 있어도 기다리기만 한다).
    Status waitIdle();

    [[nodiscard]] const std::shared_ptr<detail::QueueImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::QueueImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
