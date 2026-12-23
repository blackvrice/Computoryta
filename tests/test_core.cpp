// 공통 Compute API — 장치 열거 · 백엔드 선택 · Buffer · 명령 · 커널 실행 (CPU 장치) · 비동기 · 동기화 ·
// 오류 처리 · 자원 정리 · 스레드 안전 · CPU Fallback
#include <atomic>
#include <numeric>
#include <thread>

#include <computoryta/Computoryta.hpp>

#include "TestFramework.hpp"

using namespace computoryta;
using namespace std::chrono_literals;

namespace {

ComputeContext makeContext(BackendMask backends = BackendMask::Cpu, bool profiling = false) {
    ComputeContextDesc d;
    d.backends = backends;
    d.enableProfiling = profiling;
    auto c = ComputeContext::create(d);
    if (!c) {
        throw std::runtime_error(c.error().message);
    }
    return std::move(*c);
}

ComputeBuffer makeBuffer(ComputeDevice& dev, u64 bytes, ComputeMemoryUsage mem = ComputeMemoryUsage::DeviceLocal,
    ComputeBufferUsage usage = ComputeBufferUsage::Default) {
    auto b = dev.createBuffer(ComputeBufferDesc{bytes, mem, usage, 0, "test"});
    if (!b) {
        throw std::runtime_error(b.error().message);
    }
    return std::move(*b);
}

// 플래그가 풀릴 때까지 막는 CPU 커널 (취소 · 대기 테스트용)
ComputeKernelDesc blockingKernel(std::atomic<bool>* release) {
    ComputeKernelDesc d;
    d.name = "block";
    d.workgroupSize = {1, 1, 1};
    d.cpuFunction = [release](const CpuKernelArgs&, u64, u64) {
        while (!release->load()) {
            std::this_thread::sleep_for(1ms);
        }
    };
    return d;
}

} // namespace

TEST_CASE("version: header and library agree") {
    const VersionInfo lib = libraryVersion();
    CHECK(lib.major == kHeaderVersion.major);
    CHECK(lib.minor == kHeaderVersion.minor);
    CHECK(lib.patch == kHeaderVersion.patch);
    CHECK(std::string_view(lib.string) == "0.1.0");
}

TEST_CASE("device enumeration: CPU device is always present") {
    auto ctx = makeContext(BackendMask::None);
    REQUIRE(!ctx.devices().empty());
    const auto& cpu = ctx.devices()[0];
    CHECK(cpu.backend == ComputeBackend::Cpu);
    CHECK(cpu.type == DeviceType::Cpu);
    CHECK(cpu.index == 0);
    CHECK(cpu.computeUnits >= 1);
    CHECK(!cpu.name.empty());
    CHECK(cpu.caps.asyncExecution);
    CHECK(!cpu.caps.cancelRunning); // 실행 중 취소는 지원한다고 하지 않는다
    for (u32 i = 0; i < ctx.devices().size(); ++i) {
        CHECK(ctx.devices()[i].index == i);
    }
}

TEST_CASE("backend status: every backend is reported honestly") {
    auto ctx = makeContext(BackendMask::All);
    const auto st = ctx.backendStatus();
    REQUIRE(st.size() == kComputeBackendCount);
    for (const auto& s : st) {
        std::printf("    %-6s compiled=%d available=%d devices=%u  %s\n", std::string(toString(s.backend)).c_str(), s.compiled, s.available,
            s.deviceCount, s.reason.c_str());
        if (!s.available) {
            CHECK(!s.reason.empty());
            CHECK(s.deviceCount == 0);
        }
        CHECK(s.compiled == hasFlag(ComputeContext::compiledBackends(), toMask(s.backend)));
    }
    CHECK(st[0].available); // CPU
    // Vulkan · Metal 은 0.1.0 에 구현이 없다 — 사용 가능하다고 보고하면 안 된다
    CHECK(!st[static_cast<u32>(ComputeBackend::Vulkan)].available);
    CHECK(!st[static_cast<u32>(ComputeBackend::Metal)].available);
    CHECK(!st[static_cast<u32>(ComputeBackend::Vulkan)].compiled);
}

TEST_CASE("backend selection: CPU preference and CPU fallback") {
    auto ctx = makeContext(BackendMask::Cpu);
    auto cpu = ctx.selectDevice({DevicePreference::Cpu, std::nullopt, true});
    REQUIRE_OK(cpu);
    CHECK(cpu->backend() == ComputeBackend::Cpu);
    // GPU 백엔드를 끈 컨텍스트에서 GPU 를 원하면: fallback 허용 → CPU, 불허 → NotFound
    auto fb = ctx.selectDevice({DevicePreference::HighPerformanceGpu, std::nullopt, true});
    REQUIRE_OK(fb);
    CHECK(fb->backend() == ComputeBackend::Cpu);
    CHECK_ERR(ctx.selectDevice({DevicePreference::HighPerformanceGpu, std::nullopt, false}), ErrorCode::NotFound);
    CHECK_ERR(ctx.selectDevice({DevicePreference::Default, ComputeBackend::Vulkan, false}), ErrorCode::NotFound);
    CHECK_ERR(ctx.device(9999), ErrorCode::OutOfRange);
}

TEST_CASE("device handles: same index returns the same device") {
    auto ctx = makeContext();
    auto a = ctx.device(0);
    auto b = ctx.device(0);
    REQUIRE_OK(a);
    REQUIRE_OK(b);
    CHECK(a->impl() == b->impl());
    CHECK(ctx.cpuDevice().impl() == a->impl());
}

TEST_CASE("buffer: allocation, zero init, write/read, map/unmap") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto buf = makeBuffer(dev, 1024);
    CHECK(buf.size() == 1024);
    std::vector<u8> back(1024, 0xFF);
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(back))));
    CHECK(std::all_of(back.begin(), back.end(), [](u8 v) { return v == 0; }));
    std::vector<u32> data(256);
    std::iota(data.begin(), data.end(), 1u);
    CHECK_OK(buf.write(0, std::as_bytes(std::span(data))));
    std::vector<u32> out(256);
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(out))));
    CHECK(out == data);
    auto m = buf.map();
    REQUIRE_OK(m);
    CHECK(m->size() == 1024);
    CHECK_ERR(buf.map(), ErrorCode::InvalidState); // 이미 매핑됨
    CHECK_OK(buf.unmap());
    CHECK_ERR(buf.unmap(), ErrorCode::InvalidState);
}

TEST_CASE("buffer: bounds, overflow and invalid arguments") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto buf = makeBuffer(dev, 64);
    std::array<std::byte, 16> tmp{};
    CHECK_ERR(buf.write(56, tmp), ErrorCode::OutOfRange);
    CHECK_ERR(buf.read(~u64{0} - 4, tmp), ErrorCode::Overflow);
    CHECK_ERR(dev.createBuffer(ComputeBufferDesc{0, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""}), ErrorCode::InvalidArgument);
    CHECK_ERR(dev.createBuffer(ComputeBufferDesc{64, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 3, ""}), ErrorCode::InvalidArgument);
    CHECK_ERR(dev.createBuffer(ComputeBufferDesc{64, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::None, 0, ""}), ErrorCode::InvalidArgument);
    CHECK(!dev.createBuffer(ComputeBufferDesc{~u64{0} / 2, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""}));
    ComputeBuffer empty;
    CHECK_ERR(empty.map(), ErrorCode::InvalidHandle);
    CHECK_ERR(empty.write(0, tmp), ErrorCode::InvalidHandle);
}

TEST_CASE("command list: validation at record time") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto a = makeBuffer(dev, 256);
    auto b = makeBuffer(dev, 256);
    auto noCopy = makeBuffer(dev, 256, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Storage);
    auto cl = dev.createCommandList();
    CHECK_OK(cl.copyBuffer(a, 0, b, 0, 256));
    CHECK_ERR(cl.copyBuffer(a, 128, b, 0, 256), ErrorCode::OutOfRange);
    CHECK_ERR(cl.copyBuffer(a, 0, a, 64, 128), ErrorCode::InvalidArgument); // 같은 Buffer 겹침
    CHECK_OK(cl.copyBuffer(a, 0, a, 128, 128));                             // 겹치지 않음
    CHECK_ERR(cl.copyBuffer(noCopy, 0, b, 0, 16), ErrorCode::InvalidArgument); // CopySrc 없음
    CHECK_ERR(cl.fillBuffer(a.view(2, 8), 0), ErrorCode::InvalidArgument);      // 4바이트 정렬
    auto fill = dev.createBuiltinKernel(BuiltinKernel::FillU32);
    REQUIRE_OK(fill);
    CHECK_ERR(cl.dispatch(*fill, {a, b}, constantsOf(1u, 2u), DispatchSize{1, 1, 1}), ErrorCode::InvalidArgument); // 바인딩 수
    CHECK_ERR(cl.dispatch(*fill, {a}, constantsOf(1u), DispatchSize{1, 1, 1}), ErrorCode::InvalidArgument);        // 상수 크기
    CHECK_ERR(cl.dispatch(*fill, {a}, constantsOf(1u, 2u), DispatchSize{0, 1, 1}), ErrorCode::InvalidArgument);    // 0 그룹
    ComputeKernel none;
    CHECK_ERR(cl.dispatch(none, {a}, constantsOf(1u, 2u), DispatchSize{1, 1, 1}), ErrorCode::InvalidHandle);
    // 다른 장치의 Buffer
    auto ctx2 = makeContext();
    auto other = ctx2.cpuDevice();
    auto foreign = makeBuffer(other, 64);
    CHECK_ERR(cl.copyBuffer(foreign, 0, b, 0, 64), ErrorCode::InvalidArgument);
    const usize before = cl.commandCount();
    cl.reset();
    CHECK(cl.commandCount() == 0);
    CHECK(before > 0);
}

TEST_CASE("kernel execution: built-in kernels on the CPU device") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    constexpr u32 n = 10000;
    std::vector<f32> x(n), y(n);
    for (u32 i = 0; i < n; ++i) {
        x[i] = static_cast<f32>(i) * 0.5f;
        y[i] = 3.0f - static_cast<f32>(i % 7);
    }
    auto bx = makeBuffer(dev, n * 4);
    auto by = makeBuffer(dev, n * 4);
    auto bz = makeBuffer(dev, n * 4);
    auto add = dev.createBuiltinKernel(BuiltinKernel::VectorAddF32);
    auto saxpy = dev.createBuiltinKernel(BuiltinKernel::SaxpyF32);
    REQUIRE_OK(add);
    REQUIRE_OK(saxpy);
    std::vector<f32> sum(n), ax(n);
    auto cl = dev.createCommandList();
    CHECK_OK(cl.writeBuffer(bx, 0, std::as_bytes(std::span(x))));
    CHECK_OK(cl.writeBuffer(by, 0, std::as_bytes(std::span(y))));
    CHECK_OK(cl.dispatch(*add, {bx, by, bz}, constantsOf(n), DispatchSize::linear(n, 256)));
    CHECK_OK(cl.readBuffer(bz, 0, std::as_writable_bytes(std::span(sum))));
    CHECK_OK(cl.dispatch(*saxpy, {bx, by}, constantsOf(n, 2.0f), DispatchSize::linear(n, 256)));
    CHECK_OK(cl.readBuffer(by, 0, std::as_writable_bytes(std::span(ax))));
    REQUIRE_OK(dev.defaultQueue().submitAndWait(cl));
    bool okSum = true;
    bool okAx = true;
    for (u32 i = 0; i < n; ++i) {
        okSum &= sum[i] == x[i] + y[i];
        okAx &= ax[i] == 2.0f * x[i] + y[i];
    }
    CHECK(okSum);
    CHECK(okAx);
}

TEST_CASE("kernel execution: custom CPU kernel, constants, groupId and indirect dispatch") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    ComputeKernelDesc d;
    d.name = "iota2d";
    d.bufferCount = 1;
    d.constantBytes = 8;
    d.workgroupSize = {1, 1, 1};
    d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
        auto out = a.buffers[0].as<u32>();
        const u32 base = a.constant<u32>(0);
        const u32 stride = a.constant<u32>(4);
        for (u64 g = g0; g < g1; ++g) {
            const auto id = a.groupId(g);
            out[id[1] * stride + id[0]] = base + id[1] * 1000 + id[0];
        }
    };
    auto k = dev.createKernel(d);
    REQUIRE_OK(k);
    CHECK(k->name() == "iota2d");
    CHECK(k->bufferCount() == 1);
    auto buf = makeBuffer(dev, 16 * 8 * 4);
    auto args = makeBuffer(dev, 12, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default | ComputeBufferUsage::Indirect);
    const u32 groups[3] = {16, 8, 1};
    CHECK_OK(args.write(0, std::as_bytes(std::span(groups))));
    auto cl = dev.createCommandList();
    CHECK_OK(cl.dispatchIndirect(*k, std::array<ComputeBufferView, 1>{buf.view()}, constantsOf(7u, 16u), args.view()));
    REQUIRE_OK(dev.defaultQueue().submitAndWait(cl));
    std::vector<u32> out(16 * 8);
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(out))));
    bool good = true;
    for (u32 y = 0; y < 8; ++y) {
        for (u32 x = 0; x < 16; ++x) {
            good &= out[y * 16 + x] == 7 + y * 1000 + x;
        }
    }
    CHECK(good);
    // Indirect 사용 플래그가 없으면 거부
    auto plain = makeBuffer(dev, 12);
    CHECK_ERR(cl.dispatchIndirect(*k, std::array<ComputeBufferView, 1>{buf.view()}, constantsOf(7u, 16u), plain.view()), ErrorCode::InvalidArgument);
}

TEST_CASE("kernel: CPU device rejects shader-only kernels and kernel registry works") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    ComputeKernelDesc d;
    d.name = "gpu_only";
    d.shaderFormat = ShaderFormat::Dxil;
    const std::byte fake[4]{};
    d.shaderCode = fake;
    CHECK_ERR(dev.createKernel(d), ErrorCode::Unsupported);

    ComputeKernelDesc r;
    r.name = "noop";
    r.cpuFunction = [](const CpuKernelArgs&, u64, u64) {};
    CHECK_OK(dev.registerKernel(r));
    CHECK_ERR(dev.registerKernel(r), ErrorCode::InvalidArgument); // 같은 이름
    CHECK_OK(dev.findKernel("noop"));
    CHECK_ERR(dev.findKernel("missing"), ErrorCode::NotFound);
    CHECK_OK(dev.unregisterKernel("noop"));
    CHECK_ERR(dev.findKernel("noop"), ErrorCode::NotFound);
    // 내장 커널은 캐시된다
    auto f1 = dev.createBuiltinKernel(BuiltinKernel::FillU32);
    auto f2 = dev.createBuiltinKernel(BuiltinKernel::FillU32);
    REQUIRE_OK(f1);
    REQUIRE_OK(f2);
    CHECK(f1->impl() == f2->impl());
}

TEST_CASE("kernel exception becomes a failed event (no crash)") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    ComputeKernelDesc d;
    d.name = "throws";
    d.cpuFunction = [](const CpuKernelArgs&, u64, u64) { throw std::runtime_error("boom"); };
    auto k = dev.createKernel(d);
    REQUIRE_OK(k);
    auto cl = dev.createCommandList();
    CHECK_OK(cl.dispatch(*k, std::span<const ComputeBufferView>{}, {}, DispatchSize{4, 1, 1}));
    auto ev = dev.defaultQueue().submit(cl);
    CHECK_ERR(ev.wait(), ErrorCode::Internal);
    CHECK(ev.poll() == EventStatus::Failed);
}

TEST_CASE("async: wait returns only after completion callbacks ran; waiting inside a callback does not deadlock") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto buf = makeBuffer(dev, 4096);
    for (int round = 0; round < 50; ++round) {
        auto cl = dev.createCommandList();
        CHECK_OK(cl.fillBuffer(buf, 1u));
        auto ev = dev.defaultQueue().submit(cl);
        std::atomic<bool> done{false};
        Status inner = makeError(ErrorCode::InvalidState, "callback did not run");
        ev.onComplete([&, ev](const Status&) {
            inner = ev.wait(); // 같은 Event 를 콜백 안에서 기다려도 바로 돌아온다
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            done = true;
        });
        CHECK_OK(ev.wait());
        CHECK(done.load()); // wait 가 콜백보다 먼저 돌아오면 실패
        CHECK_OK(inner);
    }
}

TEST_CASE("async: events, callbacks, waitAll, waitAny, dependencies") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto queue = dev.defaultQueue();
    auto buf = makeBuffer(dev, 4096);
    std::vector<ComputeEvent> evs;
    std::atomic<int> callbacks{0};
    for (int i = 0; i < 8; ++i) {
        auto cl = dev.createCommandList();
        CHECK_OK(cl.fillBuffer(buf, static_cast<u32>(i)));
        auto ev = queue.submit(cl);
        ev.onComplete([&](const Status& s) {
            if (s) {
                callbacks.fetch_add(1);
            }
        });
        evs.push_back(ev);
    }
    CHECK_OK(waitAll(evs));
    CHECK(callbacks.load() == 8);
    auto any = waitAny(evs);
    REQUIRE_OK(any);
    CHECK(*any < evs.size());
    CHECK_ERR(waitAny(std::span<const ComputeEvent>{}), ErrorCode::InvalidArgument);
    // 이미 끝난 Event 에 콜백을 달면 즉시 불린다
    bool immediate = false;
    evs[0].onComplete([&](const Status&) { immediate = true; });
    CHECK(immediate);

    // 다른 큐의 Event 에 의존
    auto q2 = dev.createQueue();
    REQUIRE_OK(q2);
    std::atomic<bool> release{false};
    auto blocker = dev.createKernel(blockingKernel(&release));
    REQUIRE_OK(blocker);
    auto c1 = dev.createCommandList();
    CHECK_OK(c1.dispatch(*blocker, std::span<const ComputeBufferView>{}, {}, DispatchSize{1, 1, 1}));
    auto first = queue.submit(c1);
    auto c2 = dev.createCommandList();
    CHECK_OK(c2.fillBuffer(buf, 42));
    SubmitInfo info;
    info.waitEvents.push_back(first);
    auto second = q2->submit(c2, info);
    std::this_thread::sleep_for(20ms);
    CHECK(!isFinished(second.poll())); // 앞 제출이 막혀 있다
    release = true;
    CHECK_OK(second.wait());
    u32 v = 0;
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(&v, 1))));
    CHECK(v == 42);

    // 실패한 Event 에 의존하면 DependencyFailed
    auto failedEv = ComputeEvent::failed(ComputeError{ErrorCode::Internal, "x"});
    SubmitInfo bad;
    bad.waitEvents.push_back(failedEv);
    auto c3 = dev.createCommandList();
    CHECK_OK(c3.fillBuffer(buf, 1));
    CHECK_ERR(queue.submit(c3, bad).wait(), ErrorCode::DependencyFailed);
}

TEST_CASE("async: timeout, cancellation of queued work") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto queue = dev.defaultQueue();
    std::atomic<bool> release{false};
    auto blocker = dev.createKernel(blockingKernel(&release));
    REQUIRE_OK(blocker);
    auto c1 = dev.createCommandList();
    CHECK_OK(c1.dispatch(*blocker, std::span<const ComputeBufferView>{}, {}, DispatchSize{1, 1, 1}));
    auto running = queue.submit(c1);
    CHECK_ERR(running.waitFor(10ms), ErrorCode::Timeout);
    auto buf = makeBuffer(dev, 64);
    auto c2 = dev.createCommandList();
    CHECK_OK(c2.fillBuffer(buf, 9));
    auto queued = queue.submit(c2);
    // 실행 시작 전이므로 취소된다
    CHECK_OK(queued.cancel());
    CHECK(queued.poll() == EventStatus::Cancelled);
    CHECK_ERR(queued.wait(), ErrorCode::Cancelled);
    // 실행 중인 작업은 취소할 수 없다 (cancelRunning = false). 고정 시간 대신 실제로 시작할 때까지 기다린다 (느린 러너 · ASan)
    for (int i = 0; i < 10000 && running.poll() != EventStatus::Running; ++i) {
        std::this_thread::sleep_for(1ms);
    }
    CHECK(running.poll() == EventStatus::Running);
    CHECK(!running.cancel());
    release = true;
    CHECK_OK(running.wait());
    u32 v = 1234;
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(&v, 1))));
    CHECK(v == 0); // 취소된 fill 은 실행되지 않았다
}

TEST_CASE("synchronization: fences between queues and the host") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto q1 = dev.defaultQueue();
    auto q2 = dev.createQueue();
    REQUIRE_OK(q2);
    auto fence = ComputeFence::create(0);
    CHECK(fence.value() == 0);
    auto buf = makeBuffer(dev, 64);
    // q2 는 펜스 1 을 기다린 뒤 fill 한다
    CHECK_OK(q2->wait(fence, 1));
    auto cl = dev.createCommandList();
    CHECK_OK(cl.fillBuffer(buf, 77));
    auto ev = q2->submit(cl);
    std::this_thread::sleep_for(20ms);
    CHECK(!isFinished(ev.poll()));
    auto sig = q1.signal(fence, 1);
    CHECK_OK(sig.wait());
    CHECK_OK(ev.wait());
    CHECK(fence.value() >= 1);
    CHECK_ERR(fence.waitFor(5, 5ms), ErrorCode::Timeout);
    fence.signal(5);
    CHECK_OK(fence.wait(5));
    CHECK_OK(dev.waitIdle());
}

TEST_CASE("resource cleanup: memory statistics and buffers released while in flight") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    const u64 base = dev.memoryStats().allocatedBytes;
    {
        auto a = makeBuffer(dev, 1 << 20);
        auto b = makeBuffer(dev, 1 << 20);
        CHECK(dev.memoryStats().allocatedBytes == base + (2u << 20));
        CHECK(dev.memoryStats().bufferCount >= 2);
    }
    CHECK(dev.memoryStats().allocatedBytes == base);
    CHECK(dev.memoryStats().peakAllocatedBytes >= base + (2u << 20));

    // 제출이 끝나기 전에 핸들을 모두 놓아도 안전하다 (스냅샷이 Buffer 를 붙잡는다)
    std::atomic<bool> release{false};
    auto blocker = dev.createKernel(blockingKernel(&release));
    REQUIRE_OK(blocker);
    ComputeEvent ev;
    std::vector<u32> out(64, 0);
    {
        auto cl = dev.createCommandList();
        CHECK_OK(cl.dispatch(*blocker, std::span<const ComputeBufferView>{}, {}, DispatchSize{1, 1, 1}));
        auto tmp = makeBuffer(dev, 256);
        CHECK_OK(cl.fillBuffer(tmp, 5));
        CHECK_OK(cl.readBuffer(tmp, 0, std::as_writable_bytes(std::span(out))));
        ev = dev.defaultQueue().submit(cl);
    }
    CHECK(dev.memoryStats().allocatedBytes == base + 256);
    release = true;
    CHECK_OK(ev.wait());
    CHECK(std::all_of(out.begin(), out.end(), [](u32 v) { return v == 5; }));
    CHECK_OK(dev.waitIdle());
    CHECK(dev.memoryStats().allocatedBytes == base);
}

TEST_CASE("command list reuse: submit snapshots, later edits do not affect earlier submissions") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto buf = makeBuffer(dev, 16);
    auto cl = dev.createCommandList();
    CHECK_OK(cl.fillBuffer(buf, 1));
    auto e1 = dev.defaultQueue().submit(cl);
    CHECK_OK(cl.fillBuffer(buf, 2)); // 스냅샷 뒤 기록
    CHECK_OK(e1.wait());
    auto e2 = dev.defaultQueue().submit(cl);
    CHECK_OK(e2.wait());
    u32 v = 0;
    CHECK_OK(buf.read(0, std::as_writable_bytes(std::span(&v, 1))));
    CHECK(v == 2);
}

TEST_CASE("thread safety: many threads record and submit concurrently") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto queue = dev.defaultQueue();
    auto add = dev.createBuiltinKernel(BuiltinKernel::VectorAddF32);
    REQUIRE_OK(add);
    constexpr int kThreads = 8;
    constexpr int kIters = 50;
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            auto qr = (t % 2 == 0) ? ComputeResult<ComputeQueue>(queue) : dev.createQueue();
            if (!qr) {
                ++errors;
                return;
            }
            for (int i = 0; i < kIters; ++i) {
                const u32 n = 1000 + static_cast<u32>(t * 10 + i);
                std::vector<f32> a(n, static_cast<f32>(t)), b(n, static_cast<f32>(i)), c(n);
                auto ba = dev.createBuffer({n * 4u, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""});
                auto bb = dev.createBuffer({n * 4u, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""});
                auto bc = dev.createBuffer({n * 4u, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""});
                if (!ba || !bb || !bc) {
                    ++errors;
                    continue;
                }
                auto cl = dev.createCommandList();
                bool okRec = cl.writeBuffer(*ba, 0, std::as_bytes(std::span(a))).has_value() && cl.writeBuffer(*bb, 0, std::as_bytes(std::span(b))).has_value() &&
                             cl.dispatch(*add, {*ba, *bb, *bc}, constantsOf(n), DispatchSize::linear(n, 256)).has_value() &&
                             cl.readBuffer(*bc, 0, std::as_writable_bytes(std::span(c))).has_value();
                if (!okRec || !qr->submit(cl).wait()) {
                    ++errors;
                    continue;
                }
                for (u32 j = 0; j < n; ++j) {
                    if (c[j] != static_cast<f32>(t + i)) {
                        ++errors;
                        break;
                    }
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);
}

TEST_CASE("profiling: submission timings only when enabled") {
    auto off = makeContext(BackendMask::Cpu, false);
    auto dev = off.cpuDevice();
    auto buf = makeBuffer(dev, 1024);
    auto cl = dev.createCommandList();
    CHECK_OK(cl.fillBuffer(buf, 3));
    auto e = dev.defaultQueue().submit(cl);
    CHECK_OK(e.wait());
    CHECK(!e.timings().has_value());

    auto on = makeContext(BackendMask::Cpu, true);
    if (!on.profilingEnabled()) {
        SKIP("library built with COMPUTORYTA_ENABLE_PROFILING=OFF");
    }
    auto dev2 = on.cpuDevice();
    auto buf2 = makeBuffer(dev2, 1024);
    auto cl2 = dev2.createCommandList();
    std::vector<u32> out(256);
    CHECK_OK(cl2.fillBuffer(buf2, 3));
    CHECK_OK(cl2.readBuffer(buf2, 0, std::as_writable_bytes(std::span(out))));
    auto e2 = dev2.defaultQueue().submit(cl2);
    CHECK_OK(e2.wait());
    auto t = e2.timings();
    REQUIRE(t.has_value());
    CHECK(t->totalNs >= t->executionNs);
    CHECK(t->bytesDownloaded == 1024);
    CHECK(!t->deviceNs.has_value()); // CPU 장치에는 장치 타임스탬프가 없다
}

TEST_CASE("error handling: toString and error codes are stable") {
    static_assert(static_cast<int>(ErrorCode::Ok) == 0);
    static_assert(static_cast<int>(ErrorCode::Internal) == 15);
    CHECK(toString(ErrorCode::DeviceLost) == "DeviceLost");
    Status s = makeError(ErrorCode::Timeout, "t");
    CHECK(!s);
    CHECK(s.error().code == ErrorCode::Timeout);
    u64 r = 0;
    CHECK(!checkedMul(~u64{0}, 2, r));
    CHECK(checkedAdd(1, 2, r) && r == 3);
}

CPTY_TEST_MAIN
