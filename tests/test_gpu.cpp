// GPU Compute (D3D12) — 실제 장치에서만 실행한다. 장치가 없으면 케이스마다 SKIPPED 로 보고한다 (성공으로 세지 않는다).
//   test_gpu            하드웨어 GPU (Discrete · Integrated) 모두
//   test_gpu --software WARP (Microsoft Basic Render Driver) 만 — GPU 가 없는 CI 에서 D3D12 경로를 검증할 때
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <thread>

#include <computoryta/Computoryta.hpp>

#include "TestFramework.hpp"

using namespace computoryta;
using namespace std::chrono_literals;

namespace {

bool softwareMode() { return cpty_test::hasArgument("--software"); }

ComputeContext& context() {
    static ComputeContext ctx = [] {
        ComputeContextDesc d;
        d.backends = BackendMask::All;
        d.includeSoftwareAdapters = softwareMode();
        d.enableProfiling = true;
        auto c = ComputeContext::create(d);
        if (!c) {
            std::printf("context creation failed: %s\n", c.error().message.c_str());
            std::exit(1);
        }
        return std::move(*c);
    }();
    return ctx;
}

std::vector<ComputeDevice> gpus() {
    std::vector<ComputeDevice> out;
    for (const auto& info : context().devices()) {
        if (info.backend == ComputeBackend::Cpu) {
            continue;
        }
        const bool software = info.type == DeviceType::SoftwareGpu;
        if (software != softwareMode()) {
            continue;
        }
        auto d = context().device(info.index);
        if (d) {
            out.push_back(std::move(*d));
        }
    }
    return out;
}

std::vector<ComputeDevice> requireGpus() {
    if (!gpuBackendCompiled(ComputeBackend::D3D12)) {
        SKIP("D3D12 backend not compiled into this build (non-Windows or COMPUTORYTA_ENABLE_D3D12=OFF)");
    }
    auto g = gpus();
    if (g.empty()) {
        std::string reason;
        for (const auto& s : context().backendStatus()) {
            if (s.backend == ComputeBackend::D3D12) {
                reason = s.reason;
            }
        }
        SKIP(std::format("no {} D3D12 device ({})", softwareMode() ? "software (WARP)" : "hardware", reason));
    }
    return g;
}

ComputeBuffer buffer(ComputeDevice& d, u64 bytes, ComputeMemoryUsage m = ComputeMemoryUsage::DeviceLocal,
    ComputeBufferUsage u = ComputeBufferUsage::Default) {
    auto b = d.createBuffer({bytes, m, u, 0, "gpu-test"});
    if (!b) {
        throw std::runtime_error(b.error().message);
    }
    return std::move(*b);
}

void requireBuiltins(ComputeDevice& d) {
    if (!builtinGpuKernelsAvailable(d.backend())) {
        SKIP("built-in GPU kernels were not compiled (no dxc/fxc at build time)");
    }
}

const char* kScaleHlsl = R"(
cbuffer C : register(b0) { uint n; float k; };
RWStructuredBuffer<float> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { if (id.x < n) data[id.x] = data[id.x] * k; }
)";

} // namespace

TEST_CASE("gpu: device information and capabilities") {
    for (auto& d : requireGpus()) {
        const auto& i = d.info();
        std::printf("    [%u] %s (%s) vendor=0x%04X dedicated=%llu MiB shared=%llu MiB type=%s ts=%llu Hz fp64=%d wave=%u-%u shared-mem=%d\n", i.index,
            i.name.c_str(), std::string(toString(i.backend)).c_str(), i.vendorId, static_cast<unsigned long long>(i.dedicatedMemoryBytes >> 20),
            static_cast<unsigned long long>(i.sharedMemoryBytes >> 20), std::string(toString(i.type)).c_str(),
            static_cast<unsigned long long>(i.caps.timestampFrequencyHz), i.caps.fp64, i.caps.waveLaneCountMin, i.caps.waveLaneCountMax,
            i.caps.hostVisibleDeviceMemory);
        CHECK(i.backend == ComputeBackend::D3D12);
        CHECK(!i.name.empty());
        CHECK(i.luid != 0);
        CHECK(i.caps.maxDispatchGroups[0] == 65535);
        CHECK(i.caps.maxBoundBuffers == 16);
        CHECK(i.caps.maxConstantBytes == 128);
        CHECK(!i.caps.cancelRunning);
        CHECK(!d.isLost());
        const auto h = d.nativeHandles();
        CHECK(h.backend == ComputeBackend::D3D12);
        CHECK(h.device != nullptr);
        CHECK(h.adapter != nullptr);
        (void)d.defaultQueue();
        CHECK(d.nativeHandles().queue != nullptr);
    }
}

TEST_CASE("gpu: host-device transfers, fill, copy (incl. same buffer) and memory types") {
    for (auto& d : requireGpus()) {
        constexpr u32 n = 100000;
        std::vector<u32> src(n);
        std::iota(src.begin(), src.end(), 0u);
        auto dl = buffer(d, n * 4);
        auto dl2 = buffer(d, n * 4);
        std::vector<u32> back(n, 0), back2(n, 0), filled(n, 0);
        auto cl = d.createCommandList();
        CHECK_OK(cl.writeBuffer(dl, 0, std::as_bytes(std::span(src))));
        CHECK_OK(cl.copyBuffer(dl, 0, dl2, 0, n * 4));
        CHECK_OK(cl.readBuffer(dl2, 0, std::as_writable_bytes(std::span(back))));
        CHECK_OK(cl.copyBuffer(dl, 0, dl, n * 2, n * 2)); // 같은 Buffer 안 — 앞 절반 → 뒤 절반
        CHECK_OK(cl.readBuffer(dl, 0, std::as_writable_bytes(std::span(back2))));
        CHECK_OK(cl.fillBuffer(dl2.view(4, (n - 2) * 4), 0xABCD1234u));
        CHECK_OK(cl.readBuffer(dl2, 0, std::as_writable_bytes(std::span(filled))));
        REQUIRE_OK(d.defaultQueue().submitAndWait(cl));
        CHECK(back == src);
        bool half = true;
        for (u32 i = 0; i < n / 2; ++i) {
            half &= back2[i] == i && back2[n / 2 + i] == i;
        }
        CHECK(half);
        CHECK(filled[0] == 0);
        CHECK(filled[1] == 0xABCD1234u);
        CHECK(filled[n - 2] == 0xABCD1234u);
        CHECK(filled[n - 1] == n - 1);

        // 직접 map/write 는 DeviceLocal 에서 거부된다
        CHECK_ERR(dl.map(), ErrorCode::Unsupported);
        // Upload → DeviceLocal → Readback
        auto up = buffer(d, 4096, ComputeMemoryUsage::Upload);
        auto rb = buffer(d, 4096, ComputeMemoryUsage::Readback);
        std::vector<u8> bytes(4096);
        for (usize i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<u8>(i * 13);
        }
        CHECK_OK(up.write(0, std::as_bytes(std::span(bytes))));
        auto c2 = d.createCommandList();
        CHECK_OK(c2.copyBuffer(up, 0, dl, 0, 4096));
        CHECK_OK(c2.copyBuffer(dl, 0, rb, 0, 4096));
        REQUIRE_OK(d.defaultQueue().submitAndWait(c2));
        std::vector<u8> got(4096);
        CHECK_OK(rb.read(0, std::as_writable_bytes(std::span(got))));
        CHECK(got == bytes);
        // 힙 역할 위반은 제출 시 명확한 오류
        auto c3 = d.createCommandList();
        CHECK_OK(c3.fillBuffer(up, 0));
        CHECK_ERR(d.defaultQueue().submitAndWait(c3), ErrorCode::InvalidArgument);
        // Shared: 지원하는 장치에서만 (UMA · CacheCoherent)
        auto shared = d.createBuffer({256, ComputeMemoryUsage::Shared, ComputeBufferUsage::Default, 0, ""});
        if (d.info().caps.hostVisibleDeviceMemory) {
            REQUIRE_OK(shared);
            auto fill = d.createBuiltinKernel(BuiltinKernel::FillU32);
            if (fill) {
                auto c4 = d.createCommandList();
                CHECK_OK(c4.dispatch(*fill, {*shared}, constantsOf(64u, 5u), DispatchSize{1, 1, 1}));
                REQUIRE_OK(d.defaultQueue().submitAndWait(c4));
                auto m = shared->map();
                REQUIRE_OK(m);
                CHECK(reinterpret_cast<const u32*>(m->data())[63] == 5u);
                CHECK_OK(shared->unmap());
            }
        } else {
            CHECK_ERR(shared, ErrorCode::Unsupported);
        }
    }
}

TEST_CASE("gpu: built-in kernels match the CPU implementation") {
    for (auto& d : requireGpus()) {
        requireBuiltins(d);
        auto cpu = context().cpuDevice();
        constexpr u32 n = 70001;
        std::vector<f32> x(n), y(n);
        std::mt19937 rng(3);
        std::uniform_real_distribution<f32> dist(-10.0f, 10.0f);
        for (u32 i = 0; i < n; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
        }
        auto run = [&](ComputeDevice& dev, BuiltinKernel k, std::vector<std::vector<f32>> inputs, std::vector<std::byte> consts, DispatchSize groups,
                       usize outIndex, usize outCount) {
            auto kernel = dev.createBuiltinKernel(k);
            if (!kernel) {
                throw std::runtime_error(kernel.error().message);
            }
            std::vector<ComputeBuffer> bufs;
            auto cl = dev.createCommandList();
            for (auto& in : inputs) {
                bufs.push_back(buffer(dev, std::max<usize>(in.size(), 1) * 4));
                if (!cl.writeBuffer(bufs.back(), 0, std::as_bytes(std::span(in)))) {
                    throw std::runtime_error("write");
                }
            }
            std::vector<ComputeBufferView> views(bufs.begin(), bufs.end());
            std::vector<f32> out(outCount);
            if (!cl.dispatch(*kernel, views, consts, groups) || !cl.readBuffer(bufs[outIndex], 0, std::as_writable_bytes(std::span(out)))) {
                throw std::runtime_error("record");
            }
            if (auto s = dev.defaultQueue().submitAndWait(cl); !s) {
                throw std::runtime_error(s.error().message);
            }
            return out;
        };
        const auto lin = DispatchSize::linear(n, 256);
        std::vector<f32> zeros(n, 0.0f);
        // 원소별: 비트 단위로 같아야 한다 (IEEE 덧셈 · 곱셈, saxpy 는 precise 로 융합 금지)
        for (auto k : {BuiltinKernel::VectorAddF32, BuiltinKernel::VectorMulF32}) {
            auto g = run(d, k, {x, y, zeros}, constantsOf(n), lin, 2, n);
            auto c = run(cpu, k, {x, y, zeros}, constantsOf(n), lin, 2, n);
            CHECK_MSG(g == c, "{}", toString(k));
        }
        {
            auto g = run(d, BuiltinKernel::SaxpyF32, {x, y}, constantsOf(n, 1.75f), lin, 1, n);
            auto c = run(cpu, BuiltinKernel::SaxpyF32, {x, y}, constantsOf(n, 1.75f), lin, 1, n);
            // HLSL precise 를 요청했지만 드라이버가 mad/fma 로 융합할 수 있다 (NVIDIA 에서 관찰) — 한 번의 반올림 차이까지 허용
            usize diff = 0;
            usize bitDiff = 0;
            for (u32 i = 0; i < n; ++i) {
                const double tol = 2.0 * 1.1920929e-7 * (std::fabs(1.75 * x[i]) + std::fabs(static_cast<double>(y[i]))) + 1e-37;
                diff += std::fabs(static_cast<double>(g[i]) - c[i]) > tol;
                bitDiff += g[i] != c[i];
            }
            std::printf("    %s saxpy: %zu of %u elements not bit-identical to CPU (within tolerance)\n", d.info().name.c_str(), bitDiff, n);
            CHECK_MSG(diff == 0, "saxpy: {} elements outside tolerance", diff);
        }
        {
            const u32 groups = (n + 511) / 512;
            auto g = run(d, BuiltinKernel::ReduceSumF32, {x, std::vector<f32>(groups)}, constantsOf(n), DispatchSize{groups, 1, 1}, 1, groups);
            auto c = run(cpu, BuiltinKernel::ReduceSumF32, {x, std::vector<f32>(groups)}, constantsOf(n), DispatchSize{groups, 1, 1}, 1, groups);
            bool okR = true;
            for (u32 i = 0; i < groups; ++i) {
                okR &= cpty_test::near(g[i], c[i], 1e-4, 1e-3); // 합산 순서가 다르다 (트리 vs 순차)
            }
            CHECK(okR);
        }
        {
            const u32 M = 130, N = 70, K = 129;
            std::vector<f32> A(x.begin(), x.begin() + M * K), B(y.begin(), y.begin() + K * N);
            const DispatchSize grid{(N + 15) / 16, (M + 15) / 16, 1};
            auto g = run(d, BuiltinKernel::MatMulF32, {A, B, std::vector<f32>(M * N)}, constantsOf(M, N, K), grid, 2, M * N);
            auto c = run(cpu, BuiltinKernel::MatMulF32, {A, B, std::vector<f32>(M * N)}, constantsOf(M, N, K), grid, 2, M * N);
            usize bad = 0;
            for (usize i = 0; i < g.size(); ++i) {
                bad += !cpty_test::near(g[i], c[i], 1e-4, 1e-3); // GPU 는 mad 로 융합할 수 있다
            }
            CHECK_MSG(bad == 0, "matmul: {} elements outside tolerance", bad);
        }
        {
            const u32 W = 301, H = 157;
            std::vector<f32> img(x.begin(), x.begin() + W * H);
            std::vector<f32> k9{0.1f, 0.2f, 0.1f, 0.2f, -1.2f, 0.2f, 0.1f, 0.2f, 0.1f};
            const DispatchSize grid{(W + 15) / 16, (H + 15) / 16, 1};
            auto g = run(d, BuiltinKernel::Conv3x3F32, {img, k9, std::vector<f32>(W * H)}, constantsOf(W, H), grid, 2, W * H);
            auto c = run(cpu, BuiltinKernel::Conv3x3F32, {img, k9, std::vector<f32>(W * H)}, constantsOf(W, H), grid, 2, W * H);
            usize bad = 0;
            for (usize i = 0; i < g.size(); ++i) {
                bad += !cpty_test::near(g[i], c[i], 1e-5, 1e-5);
            }
            CHECK_MSG(bad == 0, "conv3x3: {} elements outside tolerance", bad);
        }
        {
            auto kernel = d.createBuiltinKernel(BuiltinKernel::FillU32);
            REQUIRE_OK(kernel);
            auto b = buffer(d, n * 4);
            std::vector<u32> out(n);
            auto cl = d.createCommandList();
            CHECK_OK(cl.dispatch(*kernel, {b}, constantsOf(n - 1, 99u), lin));
            CHECK_OK(cl.readBuffer(b, 0, std::as_writable_bytes(std::span(out))));
            REQUIRE_OK(d.defaultQueue().submitAndWait(cl));
            CHECK(out[0] == 99u && out[n - 2] == 99u && out[n - 1] == 0u);
        }
    }
}

TEST_CASE("gpu: custom kernel (runtime HLSL), consecutive dispatches, barrier, indirect dispatch") {
    for (auto& d : requireGpus()) {
        if (!runtimeShaderCompilerCompiled()) {
            SKIP("runtime HLSL compiler disabled in this build");
        }
        ComputeKernelDesc kd;
        kd.name = "scale";
        kd.bufferCount = 1;
        kd.constantBytes = 8;
        kd.workgroupSize = {64, 1, 1};
        kd.shaderFormat = ShaderFormat::Hlsl;
        kd.shaderCode = std::as_bytes(std::span(kScaleHlsl, std::strlen(kScaleHlsl)));
        auto k = d.createKernel(kd);
        REQUIRE_OK(k);
        CHECK(k->shaderFormat() == ShaderFormat::Dxbc);
        constexpr u32 n = 1000;
        std::vector<f32> v(n, 1.0f), out(n);
        auto b = buffer(d, n * 4);
        auto args = buffer(d, 12, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default | ComputeBufferUsage::Indirect);
        const u32 groups[3] = {(n + 63) / 64, 1, 1};
        auto cl = d.createCommandList();
        CHECK_OK(cl.writeBuffer(b, 0, std::as_bytes(std::span(v))));
        CHECK_OK(cl.writeBuffer(args, 0, std::as_bytes(std::span(groups))));
        CHECK_OK(cl.dispatch(*k, {b}, constantsOf(n, 2.0f), DispatchSize::linear(n, 64))); // ×2
        CHECK_OK(cl.dispatch(*k, {b}, constantsOf(n, 3.0f), DispatchSize::linear(n, 64))); // ×3 (UAV 배리어 필요)
        CHECK_OK(cl.barrier());
        CHECK_OK(cl.dispatchIndirect(*k, std::array<ComputeBufferView, 1>{b.view()}, constantsOf(n, 0.5f), args.view())); // ×0.5
        CHECK_OK(cl.readBuffer(b, 0, std::as_writable_bytes(std::span(out))));
        REQUIRE_OK(d.defaultQueue().submitAndWait(cl));
        CHECK(std::all_of(out.begin(), out.end(), [](f32 x) { return x == 3.0f; }));
        // 잘못된 셰이더 · 형식
        ComputeKernelDesc bad = kd;
        const char* broken = "this is not hlsl";
        bad.shaderCode = std::as_bytes(std::span(broken, std::strlen(broken)));
        CHECK_ERR(d.createKernel(bad), ErrorCode::InvalidArgument);
        ComputeKernelDesc spirv = kd;
        spirv.shaderFormat = ShaderFormat::SpirV;
        CHECK_ERR(d.createKernel(spirv), ErrorCode::Unsupported);
        ComputeKernelDesc cpuOnly;
        cpuOnly.name = "cpu";
        cpuOnly.cpuFunction = [](const CpuKernelArgs&, u64, u64) {};
        CHECK_ERR(d.createKernel(cpuOnly), ErrorCode::Unsupported);
        // 레이아웃 불일치: 셰이더는 u0 을 쓰는데 bufferCount 0
        ComputeKernelDesc mismatch = kd;
        mismatch.bufferCount = 0;
        CHECK_ERR(d.createKernel(mismatch), ErrorCode::InvalidArgument);
    }
}

TEST_CASE("gpu: async submissions, callbacks, cross-queue dependencies, fences") {
    for (auto& d : requireGpus()) {
        requireBuiltins(d);
        auto q1 = d.defaultQueue();
        auto q2 = d.createQueue();
        REQUIRE_OK(q2);
        auto fill = d.createBuiltinKernel(BuiltinKernel::FillU32);
        REQUIRE_OK(fill);
        constexpr u32 n = 1 << 16;
        std::vector<ComputeBuffer> bufs;
        std::vector<ComputeEvent> evs;
        std::vector<std::vector<u32>> outs(16, std::vector<u32>(n));
        std::atomic<int> callbacks{0};
        for (u32 i = 0; i < 16; ++i) {
            bufs.push_back(buffer(d, n * 4));
            auto cl = d.createCommandList();
            CHECK_OK(cl.dispatch(*fill, {bufs.back()}, constantsOf(n, i + 1), DispatchSize::linear(n, 256)));
            CHECK_OK(cl.readBuffer(bufs.back(), 0, std::as_writable_bytes(std::span(outs[i]))));
            auto ev = (i % 2 == 0 ? q1 : *q2).submit(cl);
            ev.onComplete([&](const Status& s) { callbacks += s ? 1 : 0; });
            evs.push_back(ev);
        }
        CHECK_OK(waitAll(evs));
        CHECK(callbacks.load() == 16);
        for (u32 i = 0; i < 16; ++i) {
            CHECK(outs[i][n - 1] == i + 1);
        }
        // q2 가 q1 의 결과에 의존: q1 fill(7) → q2 copy → 읽기
        auto a = buffer(d, n * 4);
        auto b = buffer(d, n * 4);
        auto c1 = d.createCommandList();
        CHECK_OK(c1.dispatch(*fill, {a}, constantsOf(n, 7u), DispatchSize::linear(n, 256)));
        auto e1 = q1.submit(c1);
        std::vector<u32> got(n);
        auto c2 = d.createCommandList();
        CHECK_OK(c2.copyBuffer(a, 0, b, 0, n * 4));
        CHECK_OK(c2.readBuffer(b, 0, std::as_writable_bytes(std::span(got))));
        SubmitInfo info;
        info.waitEvents.push_back(e1);
        CHECK_OK(q2->submit(c2, info).wait());
        CHECK(std::all_of(got.begin(), got.end(), [](u32 v) { return v == 7; }));
        // 펜스: 호스트가 1 을 신호할 때까지 q2 가 기다린다
        auto fence = ComputeFence::create();
        CHECK_OK(q2->wait(fence, 1));
        auto c3 = d.createCommandList();
        CHECK_OK(c3.fillBuffer(a, 1));
        auto e3 = q2->submit(c3);
        std::this_thread::sleep_for(20ms);
        CHECK(!isFinished(e3.poll()));
        fence.signal(1);
        CHECK_OK(e3.wait());
        auto sig = q1.signal(fence, 2);
        CHECK_OK(sig.wait());
        CHECK(fence.value() == 2);
        CHECK_OK(d.waitIdle());
    }
}

TEST_CASE("gpu: profiling timestamps and kernel-only vs total time") {
    for (auto& d : requireGpus()) {
        requireBuiltins(d);
        if (!context().profilingEnabled()) {
            SKIP("profiling disabled in this build");
        }
        auto add = d.createBuiltinKernel(BuiltinKernel::VectorAddF32);
        REQUIRE_OK(add);
        constexpr u32 n = 1 << 20;
        auto a = buffer(d, n * 4), b = buffer(d, n * 4), c = buffer(d, n * 4);
        std::vector<f32> host(n, 1.0f), out(n);
        auto cl = d.createCommandList();
        CHECK_OK(cl.writeBuffer(a, 0, std::as_bytes(std::span(host))));
        CHECK_OK(cl.writeBuffer(b, 0, std::as_bytes(std::span(host))));
        for (u32 base = 0; base < n; base += 65535u * 256u) {
            const u32 cnt = std::min(n - base, 65535u * 256u);
            CHECK_OK(cl.dispatch(*add, {a.view(base * 4, cnt * 4), b.view(base * 4, cnt * 4), c.view(base * 4, cnt * 4)}, constantsOf(cnt),
                DispatchSize::linear(cnt, 256)));
        }
        CHECK_OK(cl.readBuffer(c, 0, std::as_writable_bytes(std::span(out))));
        auto ev = d.defaultQueue().submit(cl);
        CHECK_OK(ev.wait());
        auto t = ev.timings();
        REQUIRE(t.has_value());
        CHECK(t->bytesUploaded == 2ull * n * 4);
        CHECK(t->bytesDownloaded == 1ull * n * 4);
        CHECK(t->dispatchCount >= 1);
        if (d.info().caps.timestampQueries) {
            REQUIRE(t->deviceNs.has_value());
            CHECK(*t->deviceNs > 0);
            std::printf("    %s: device %.3f ms, host execution %.3f ms, total %.3f ms\n", d.info().name.c_str(), static_cast<double>(*t->deviceNs) / 1e6, static_cast<double>(t->executionNs) / 1e6,
                static_cast<double>(t->totalNs) / 1e6);
        }
        CHECK(out[n - 1] == 2.0f);
    }
}

TEST_CASE("gpu: ComputeOps GPU policy agrees with CPU (incl. >65535 groups chunking)") {
    for (auto& d : requireGpus()) {
        requireBuiltins(d);
        ComputeOps ops(context().cpuExecutor(), d);
        CHECK(ops.hasGpu());
        const usize n = softwareMode() ? 2'000'000 : 17'000'000; // 하드웨어: 65535*256 를 넘겨 분할 경로 검증
        std::vector<f32> a(n), b(n), g(n), c(n);
        for (usize i = 0; i < n; ++i) {
            a[i] = static_cast<f32>(i % 1000) * 0.001f;
            b[i] = 1.0f - static_cast<f32>(i % 77) * 0.01f;
        }
        CHECK_OK(ops.add(ExecutionPolicy::Gpu, a, b, g));
        CHECK(ops.lastDecision().policy == ExecutionPolicy::Gpu);
        CHECK_OK(ops.add(ExecutionPolicy::Sequential, a, b, c));
        CHECK(g == c);
        auto gs = ops.sum(ExecutionPolicy::Gpu, a);
        auto cs = ops.sum(ExecutionPolicy::Sequential, a);
        REQUIRE_OK(gs);
        REQUIRE_OK(cs);
        double exact = 0.0;
        for (f32 v : a) {
            exact += v;
        }
        CHECK_MSG(std::fabs(*gs - exact) <= 1e-4 * exact, "gpu sum {} vs exact {}", *gs, exact);
        auto gd = ops.dot(ExecutionPolicy::Gpu, a, b);
        REQUIRE_OK(gd);
        auto cd = ops.dot(ExecutionPolicy::ParallelSimd, a, b);
        CHECK(cpty_test::near(*gd, *cd, 1e-4));
        const u32 M = 256, N = 192, K = 300;
        std::vector<f32> A(a.begin(), a.begin() + M * K), B(b.begin(), b.begin() + K * N), C1(M * N), C2(M * N);
        CHECK_OK(ops.matmul(ExecutionPolicy::Gpu, M, N, K, A, B, C1));
        CHECK_OK(ops.matmul(ExecutionPolicy::Parallel, M, N, K, A, B, C2));
        usize bad = 0;
        for (usize i = 0; i < C1.size(); ++i) {
            bad += !cpty_test::near(C1[i], C2[i], 1e-4, 1e-3);
        }
        CHECK(bad == 0);
        std::vector<f32> ps(16);
        CHECK_ERR(ops.prefixSum(ExecutionPolicy::Gpu, std::span<const f32>(a.data(), 16), ps), ErrorCode::Unsupported); // GPU 스캔 커널은 0.1.0 에 없다
    }
}

TEST_CASE("gpu: resource lifetime — handles released while work is in flight") {
    for (auto& d : requireGpus()) {
        requireBuiltins(d);
        const u64 base = d.memoryStats().allocatedBytes;
        std::vector<u32> out(1 << 20);
        ComputeEvent ev;
        {
            auto fill = d.createBuiltinKernel(BuiltinKernel::FillU32);
            REQUIRE_OK(fill);
            auto b = buffer(d, out.size() * 4);
            auto cl = d.createCommandList();
            for (int i = 0; i < 20; ++i) {
                CHECK_OK(cl.dispatch(*fill, {b}, constantsOf(static_cast<u32>(out.size()), static_cast<u32>(i)), DispatchSize::linear(out.size(), 256)));
            }
            CHECK_OK(cl.readBuffer(b, 0, std::as_writable_bytes(std::span(out))));
            ev = d.defaultQueue().submit(cl);
        } // Buffer · 커널 · 명령 목록 핸들을 놓는다 — GPU 가 아직 쓰는 중일 수 있다
        CHECK_OK(ev.wait());
        CHECK(out[12345] == 19u);
        CHECK_OK(d.waitIdle());
        CHECK(d.memoryStats().allocatedBytes == base);
        auto stats = d.memoryStats();
        std::printf("    budget %llu MiB, OS usage %llu MiB\n", static_cast<unsigned long long>(stats.budgetBytes >> 20),
            static_cast<unsigned long long>(stats.osUsageBytes >> 20));
    }
}

TEST_CASE("gpu: multiple devices are used independently") {
    auto g = requireGpus();
    if (g.size() < 2) {
        SKIP(std::format("only {} device(s) of this kind — multi-device test needs 2", g.size()));
    }
    std::vector<ComputeEvent> evs;
    std::vector<std::vector<u32>> outs(g.size(), std::vector<u32>(4096));
    std::vector<ComputeBuffer> keep;
    for (usize i = 0; i < g.size(); ++i) {
        keep.push_back(buffer(g[i], 4096 * 4));
        auto cl = g[i].createCommandList();
        CHECK_OK(cl.fillBuffer(keep.back(), static_cast<u32>(100 + i)));
        CHECK_OK(cl.readBuffer(keep.back(), 0, std::as_writable_bytes(std::span(outs[i]))));
        evs.push_back(g[i].defaultQueue().submit(cl));
    }
    CHECK_OK(waitAll(evs));
    for (usize i = 0; i < g.size(); ++i) {
        CHECK(outs[i][4095] == 100 + i);
    }
    // 한 장치의 Buffer 를 다른 장치 명령에 쓰면 거부
    auto cl = g[0].createCommandList();
    CHECK_ERR(cl.fillBuffer(keep[1], 0), ErrorCode::InvalidArgument);
}

CPTY_TEST_MAIN
