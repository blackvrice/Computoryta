// 샘플: 비동기 연산 — 여러 큐 · Event 의존 · 완료 콜백 · 펜스 · 시작 전 취소 · 시간 제한 대기
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;
using namespace std::chrono_literals;

int main() {
    auto ctx = ComputeContext::create();
    if (!ctx) {
        return 1;
    }
    // GPU 가 있으면 GPU, 없으면 CPU 장치 (같은 코드)
    auto dev = ctx->selectDevice();
    if (!dev) {
        return 1;
    }
    std::printf("device: %s\n", dev->info().name.c_str());
    auto q1 = dev->defaultQueue();
    auto q2 = dev->createQueue();
    if (!q2) {
        return 1;
    }
    constexpr u32 n = 1 << 18;
    const ComputeBufferDesc desc{n * 4, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "async"};
    auto a = dev->createBuffer(desc);
    auto b = dev->createBuffer(desc);
    if (!a || !b) {
        return 1;
    }
    std::vector<u32> result(n);

    // q1: a 를 채운다 → q2: a 를 b 로 복사하고 읽는다 (q1 의 Event 를 기다린다)
    auto c1 = dev->createCommandList();
    (void)c1.fillBuffer(*a, 0xC0FFEEu);
    ComputeEvent produced = q1.submit(c1);
    auto c2 = dev->createCommandList();
    (void)c2.copyBuffer(*a, 0, *b, 0, n * 4);
    (void)c2.readBuffer(*b, 0, std::as_writable_bytes(std::span(result)));
    SubmitInfo info;
    info.waitEvents.push_back(produced);
    ComputeEvent consumed = q2->submit(c2, info);
    std::atomic<bool> called{false};
    consumed.onComplete([&](const Status& s) {
        std::printf("  callback: consumer finished (%s)\n", s ? "ok" : s.error().message.c_str());
        called = true;
    });
    if (auto s = consumed.waitFor(5s); !s) {
        std::printf("wait failed: %s\n", s.error().message.c_str());
        return 1;
    }
    std::printf("  result[0] = 0x%X\n", result[0]);

    // 펜스: q2 는 호스트가 신호할 때까지 기다린다
    auto fence = ComputeFence::create();
    (void)q2->wait(fence, 1);
    auto c3 = dev->createCommandList();
    (void)c3.fillBuffer(*b, 1);
    ComputeEvent gated = q2->submit(c3);
    std::this_thread::sleep_for(10ms);
    std::printf("  gated submission before signal: %s\n", isFinished(gated.poll()) ? "finished" : "waiting");
    // 아직 시작하지 않은 제출은 취소할 수 있다 (실행 중 취소는 지원하지 않는다)
    auto c4 = dev->createCommandList();
    (void)c4.fillBuffer(*b, 2);
    ComputeEvent queued = q2->submit(c4);
    auto cancel = queued.cancel();
    std::printf("  cancel queued submission: %s\n", cancel ? "cancelled" : cancel.error().message.c_str());
    fence.signal(1);
    (void)gated.wait();
    std::printf("  gated submission after signal: %s\n", gated.poll() == EventStatus::Completed ? "completed" : "not completed");
    (void)dev->waitIdle();
    return called ? 0 : 1;
}
