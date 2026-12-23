// QueueImpl 공통 부분 (제출 대기열 · 제출 스레드) 과 ComputeQueue
#include <algorithm>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

QueueImpl::QueueImpl(std::shared_ptr<DeviceCore> dev) : device(std::move(dev)) {
    profiling.store(device && device->profiling, std::memory_order_relaxed);
}

QueueImpl::~QueueImpl() {
    // 파생 소멸자가 shutdown 을 불렀어야 한다 (execute 가 순수 가상이므로). 안전망.
    if (m_thread.joinable()) {
        {
            std::lock_guard lock(m_mutex);
            m_stopping = true;
        }
        m_cv.notify_all();
        m_thread.join();
    }
}

void QueueImpl::start() {
    std::lock_guard lock(m_mutex);
    if (!m_started) {
        m_started = true;
        m_thread = std::thread([this] { loop(); });
    }
}

void QueueImpl::shutdown() {
    {
        std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_cv.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
    // 실행 중인 GPU 제출이 있으면 끝날 때까지 (리소스는 제출 기록이 붙잡고 있다)
    (void)waitIdle();
}

std::shared_ptr<Submission> QueueImpl::enqueue(std::shared_ptr<Submission> sub) {
    sub->submitTime = Clock::now();
    if (supportsCancelQueued()) {
        std::weak_ptr<QueueImpl> weakSelf = weak_from_this();
        std::weak_ptr<Submission> weakSub = sub;
        sub->event->cancelHook = [weakSelf, weakSub]() -> bool {
            auto self = weakSelf.lock();
            auto s = weakSub.lock();
            if (!self || !s) {
                return false;
            }
            std::lock_guard lock(self->m_mutex);
            auto it = std::find(self->m_pending.begin(), self->m_pending.end(), s);
            if (it == self->m_pending.end()) {
                return false;
            }
            self->m_pending.erase(it);
            s->cancelled.store(true);
            return true;
        };
    }
    {
        std::lock_guard lock(m_mutex);
        if (m_stopping) {
            sub->event->cancelHook = nullptr;
            sub->event->finish(EventStatus::Failed, ComputeError{ErrorCode::InvalidState, "queue is shutting down"});
            return sub;
        }
        m_pending.push_back(sub);
        m_inflight.push_back(sub->event);
    }
    m_cv.notify_all();
    return sub;
}

ComputeEvent QueueImpl::submit(const ComputeCommandList& commands, const SubmitInfo& info) {
    if (!commands.valid()) {
        return ComputeEvent::failed({ErrorCode::InvalidHandle, "submit: empty command list"});
    }
    if (commands.impl()->device != device) {
        return ComputeEvent::failed({ErrorCode::InvalidArgument, "submit: command list was recorded for a different device"});
    }
    for (const auto& w : info.waitEvents) {
        if (!w.valid()) {
            return ComputeEvent::failed({ErrorCode::InvalidHandle, "submit: empty wait event"});
        }
    }
    auto sub = std::make_shared<Submission>();
    sub->kind = Submission::Kind::Commands;
    sub->commands = commands.impl()->commands; // 스냅샷 (이후 기록은 COW 로 복사된다)
    sub->event = std::make_shared<EventState>();
    sub->waits = info.waitEvents;
    sub->label = info.label;
    enqueue(sub);
    return ComputeEvent(sub->event);
}

ComputeEvent QueueImpl::signal(const ComputeFence& fence, u64 value) {
    if (!fence.valid()) {
        return ComputeEvent::failed({ErrorCode::InvalidHandle, "signal: empty fence"});
    }
    auto sub = std::make_shared<Submission>();
    sub->kind = Submission::Kind::SignalFence;
    sub->event = std::make_shared<EventState>();
    sub->fence = fence.state();
    sub->fenceValue = value;
    enqueue(sub);
    return ComputeEvent(sub->event);
}

Status QueueImpl::wait(const ComputeFence& fence, u64 value) {
    if (!fence.valid()) {
        return makeError(ErrorCode::InvalidHandle, "wait: empty fence");
    }
    auto sub = std::make_shared<Submission>();
    sub->kind = Submission::Kind::WaitFence;
    sub->event = std::make_shared<EventState>();
    sub->fence = fence.state();
    sub->fenceValue = value;
    enqueue(sub);
    return ok();
}

Status QueueImpl::waitIdle() {
    std::vector<std::shared_ptr<EventState>> events;
    {
        std::lock_guard lock(m_mutex);
        events = m_inflight;
    }
    for (auto& e : events) {
        std::unique_lock lock(e->mutex);
        e->cv.wait(lock, [&] { return isFinished(e->status); });
    }
    std::lock_guard lock(m_mutex);
    std::erase_if(m_inflight, [](const std::shared_ptr<EventState>& e) {
        std::lock_guard l(e->mutex);
        return isFinished(e->status);
    });
    return ok();
}

void QueueImpl::loop() {
    for (;;) {
        std::shared_ptr<Submission> sub;
        {
            std::unique_lock lock(m_mutex);
            m_cv.wait(lock, [&] { return m_stopping || !m_pending.empty(); });
            if (m_pending.empty()) {
                return; // 멈춤 요청 + 남은 일 없음
            }
            sub = m_pending.front();
            m_pending.pop_front();
            // 끝난 Event 정리 (메모리가 계속 늘지 않게)
            if (m_inflight.size() > 64) {
                std::erase_if(m_inflight, [](const std::shared_ptr<EventState>& e) {
                    std::lock_guard l(e->mutex);
                    return isFinished(e->status);
                });
            }
        }
        {   // 여기부터 취소 불가
            std::lock_guard l(sub->event->mutex);
            sub->event->cancelHook = nullptr;
        }
        if (sub->cancelled.load()) {
            continue;
        }

        // 1) 의존 Event (다른 큐 · 장치)
        bool depFailed = false;
        ComputeError depError;
        for (const auto& w : sub->waits) {
            Status s = w.wait();
            if (!s) {
                depFailed = true;
                depError = s.error();
                break;
            }
        }
        if (depFailed) {
            sub->event->finish(EventStatus::Failed,
                ComputeError{ErrorCode::DependencyFailed, "dependency failed: " + depError.message});
            continue;
        }

        switch (sub->kind) {
        case Submission::Kind::WaitFence:
            sub->fence->waitUntil(sub->fenceValue, std::nullopt);
            sub->event->finish(EventStatus::Completed);
            break;
        case Submission::Kind::SignalFence:
            // 앞선 제출이 장치에서 끝난 뒤에 올린다 (GPU 는 execute 가 완료 전에 반환하므로)
            if (m_lastEvent) {
                std::unique_lock l(m_lastEvent->mutex);
                m_lastEvent->cv.wait(l, [&] { return isFinished(m_lastEvent->status); });
            }
            sub->fence->signal(sub->fenceValue);
            sub->event->finish(EventStatus::Completed);
            break;
        case Submission::Kind::Commands:
            sub->event->setRunning();
            m_lastEvent = sub->event;
            execute(sub);
            break;
        }
    }
}

} // namespace detail

// ---------------------------------------------------------------------------------------------- ComputeQueue
ComputeEvent ComputeQueue::submit(const ComputeCommandList& commands, const SubmitInfo& info) {
    if (!m_impl) {
        return ComputeEvent::failed({ErrorCode::InvalidHandle, "ComputeQueue: empty handle"});
    }
    return m_impl->submit(commands, info);
}

Status ComputeQueue::submitAndWait(const ComputeCommandList& commands, const SubmitInfo& info) {
    return submit(commands, info).wait();
}

ComputeEvent ComputeQueue::signal(const ComputeFence& fence, u64 value) {
    if (!m_impl) {
        return ComputeEvent::failed({ErrorCode::InvalidHandle, "ComputeQueue: empty handle"});
    }
    return m_impl->signal(fence, value);
}

Status ComputeQueue::wait(const ComputeFence& fence, u64 value) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeQueue: empty handle");
    }
    return m_impl->wait(fence, value);
}

Status ComputeQueue::waitIdle() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeQueue: empty handle");
    }
    return m_impl->waitIdle();
}

COMPUTORYTA_NAMESPACE_END
