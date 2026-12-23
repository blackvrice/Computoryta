// ComputeEvent · ComputeFence · waitAll · waitAny
#include <algorithm>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

void EventState::setRunning() {
    std::lock_guard lock(mutex);
    if (status == EventStatus::Pending) {
        status = EventStatus::Running;
    }
}

namespace {
thread_local const EventState* t_runningCallbacksOf = nullptr;
}

bool EventState::waitSatisfied() const noexcept {
    return settled || (isFinished(status) && t_runningCallbacksOf == this);
}

void EventState::finish(EventStatus final, ComputeError err, std::optional<SubmissionTimings> t) {
    std::vector<ComputeEvent::Callback> cbs;
    Status result;
    {
        std::lock_guard lock(mutex);
        if (isFinished(status)) {
            return;
        }
        status = final;
        error = std::move(err);
        timings = std::move(t);
        cancelHook = nullptr;
        cbs.swap(callbacks);
        result = this->result();
        cv.notify_all(); // 내부 대기 (큐 순서 · 의존) 는 끝남만 본다
    }
    // 콜백은 잠금 밖에서 부른다. ComputeEvent::wait 는 콜백이 모두 끝난 뒤 돌아온다 (settled).
    const EventState* previous = t_runningCallbacksOf;
    t_runningCallbacksOf = this;
    for (auto& cb : cbs) {
        try {
            cb(result);
        } catch (...) {
            // 콜백의 예외는 삼킨다 — 완료 스레드를 멈추거나 wait 를 영원히 막지 않게
        }
    }
    t_runningCallbacksOf = previous;
    {
        std::lock_guard lock(mutex);
        settled = true;
        cv.notify_all();
    }
}

Status EventState::result() const {
    switch (status) {
    case EventStatus::Completed: return ok();
    case EventStatus::Failed: return std::unexpected(error);
    case EventStatus::Cancelled: return makeError(ErrorCode::Cancelled, "submission was cancelled");
    default: return makeError(ErrorCode::InvalidState, "event is not finished");
    }
}

void FenceState::signal(u64 v) {
    std::lock_guard lock(mutex);
    if (v > value) {
        value = v;
        cv.notify_all();
    }
}

bool FenceState::waitUntil(u64 v, std::optional<Clock::time_point> deadline) {
    std::unique_lock lock(mutex);
    auto pred = [&] { return value >= v; };
    if (!deadline) {
        cv.wait(lock, pred);
        return true;
    }
    return cv.wait_until(lock, *deadline, pred);
}

} // namespace detail

// ---------------------------------------------------------------------------------------------- ComputeEvent
ComputeEvent ComputeEvent::completed() {
    auto s = std::make_shared<detail::EventState>();
    s->status = EventStatus::Completed;
    s->settled = true; // 콜백이 없으므로 바로 정착
    return ComputeEvent(std::move(s));
}

ComputeEvent ComputeEvent::failed(ComputeError error) {
    auto s = std::make_shared<detail::EventState>();
    s->status = EventStatus::Failed;
    s->settled = true;
    s->error = std::move(error);
    return ComputeEvent(std::move(s));
}

EventStatus ComputeEvent::poll() const noexcept {
    if (!m_state) {
        return EventStatus::Failed;
    }
    std::lock_guard lock(m_state->mutex);
    return m_state->status;
}

Status ComputeEvent::wait() const {
    if (!m_state) {
        return makeError(ErrorCode::InvalidHandle, "ComputeEvent: empty handle");
    }
    std::unique_lock lock(m_state->mutex);
    m_state->cv.wait(lock, [&] { return m_state->waitSatisfied(); });
    return m_state->result();
}

Status ComputeEvent::waitUntil(Clock::time_point deadline) const {
    if (!m_state) {
        return makeError(ErrorCode::InvalidHandle, "ComputeEvent: empty handle");
    }
    std::unique_lock lock(m_state->mutex);
    if (!m_state->cv.wait_until(lock, deadline, [&] { return m_state->waitSatisfied(); })) {
        return makeError(ErrorCode::Timeout, "ComputeEvent: wait timed out");
    }
    return m_state->result();
}

Status ComputeEvent::waitFor(std::chrono::nanoseconds timeout) const {
    return waitUntil(Clock::now() + std::chrono::duration_cast<Clock::duration>(timeout));
}

void ComputeEvent::onComplete(Callback callback) const {
    if (!m_state || !callback) {
        return;
    }
    Status result;
    {
        std::lock_guard lock(m_state->mutex);
        if (!isFinished(m_state->status)) {
            m_state->callbacks.push_back(std::move(callback));
            return;
        }
        result = m_state->result();
    }
    callback(result);
}

Status ComputeEvent::cancel() const {
    if (!m_state) {
        return makeError(ErrorCode::InvalidHandle, "ComputeEvent: empty handle");
    }
    std::function<bool()> hook;
    {
        std::lock_guard lock(m_state->mutex);
        if (isFinished(m_state->status)) {
            return makeError(ErrorCode::InvalidState, "ComputeEvent: already finished");
        }
        if (m_state->status == EventStatus::Running || !m_state->cancelHook) {
            return makeError(ErrorCode::Unsupported, "ComputeEvent: cancelling a running or device-submitted submission is not supported");
        }
        hook = m_state->cancelHook;
    }
    if (!hook()) {
        return makeError(ErrorCode::Unsupported, "ComputeEvent: submission already started");
    }
    m_state->finish(EventStatus::Cancelled, ComputeError{ErrorCode::Cancelled, "cancelled"});
    return ok();
}

std::optional<SubmissionTimings> ComputeEvent::timings() const {
    if (!m_state) {
        return std::nullopt;
    }
    std::lock_guard lock(m_state->mutex);
    return m_state->timings;
}

Status waitAll(std::span<const ComputeEvent> events, std::optional<std::chrono::nanoseconds> timeout) {
    const auto deadline = timeout ? std::optional(detail::Clock::now() + std::chrono::duration_cast<detail::Clock::duration>(*timeout))
                                  : std::nullopt;
    Status first;
    for (const auto& e : events) {
        Status s = deadline ? e.waitUntil(*deadline) : e.wait();
        if (!s) {
            if (s.error().code == ErrorCode::Timeout) {
                return s;
            }
            if (first) {
                first = std::move(s);
            }
        }
    }
    return first;
}

ComputeResult<usize> waitAny(std::span<const ComputeEvent> events, std::optional<std::chrono::nanoseconds> timeout) {
    if (events.empty()) {
        return makeError(ErrorCode::InvalidArgument, "waitAny: empty event list");
    }
    for (const auto& e : events) {
        if (!e.valid()) {
            return makeError(ErrorCode::InvalidHandle, "waitAny: empty event handle");
        }
    }
    // 공유 알림 객체를 각 Event 의 완료 콜백에 걸고 기다린다
    struct Shared {
        std::mutex m;
        std::condition_variable cv;
        std::optional<usize> index;
    };
    auto shared = std::make_shared<Shared>();
    for (usize i = 0; i < events.size(); ++i) {
        events[i].onComplete([shared, i](const Status&) {
            std::lock_guard lock(shared->m);
            if (!shared->index) {
                shared->index = i;
            }
            shared->cv.notify_all();
        });
    }
    std::unique_lock lock(shared->m);
    auto pred = [&] { return shared->index.has_value(); };
    if (timeout) {
        if (!shared->cv.wait_for(lock, *timeout, pred)) {
            return makeError(ErrorCode::Timeout, "waitAny: timed out");
        }
    } else {
        shared->cv.wait(lock, pred);
    }
    return *shared->index;
}

// ---------------------------------------------------------------------------------------------- ComputeFence
ComputeFence ComputeFence::create(u64 initialValue) {
    auto s = std::make_shared<detail::FenceState>();
    s->value = initialValue;
    return ComputeFence(std::move(s));
}

u64 ComputeFence::value() const noexcept {
    if (!m_state) {
        return 0;
    }
    std::lock_guard lock(m_state->mutex);
    return m_state->value;
}

void ComputeFence::signal(u64 v) const {
    if (m_state) {
        m_state->signal(v);
    }
}

Status ComputeFence::wait(u64 v) const {
    if (!m_state) {
        return makeError(ErrorCode::InvalidHandle, "ComputeFence: empty handle");
    }
    m_state->waitUntil(v, std::nullopt);
    return ok();
}

Status ComputeFence::waitFor(u64 v, std::chrono::nanoseconds timeout) const {
    if (!m_state) {
        return makeError(ErrorCode::InvalidHandle, "ComputeFence: empty handle");
    }
    if (!m_state->waitUntil(v, detail::Clock::now() + std::chrono::duration_cast<detail::Clock::duration>(timeout))) {
        return makeError(ErrorCode::Timeout, "ComputeFence: wait timed out");
    }
    return ok();
}

COMPUTORYTA_NAMESPACE_END
