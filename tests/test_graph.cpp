// Compute Graph · 메모리 (할당기 · 풀) · 실행 정책 · ComputeOps · 프로파일러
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
ComputeContext makeContext() {
    ComputeContextDesc d;
    d.backends = BackendMask::Cpu;
    auto c = ComputeContext::create(d);
    if (!c) {
        throw std::runtime_error(c.error().message);
    }
    return std::move(*c);
}
} // namespace

// ------------------------------------------------------------------------------------------------ 메모리
TEST_CASE("memory: aligned host allocation and statistics") {
    auto& alloc = ComputeAllocator::host();
    const auto before = alloc.stats();
    for (u64 align : {16u, 64u, 256u, 4096u}) {
        auto p = alloc.allocate(1000, align);
        REQUIRE_OK(p);
        CHECK(reinterpret_cast<uintptr_t>(*p) % align == 0);
        alloc.deallocate(*p, 1000, align);
    }
    CHECK_ERR(alloc.allocate(16, 3), ErrorCode::InvalidArgument);
    const auto after = alloc.stats();
    CHECK(after.currentBytes == before.currentBytes);
    CHECK(after.allocations == before.allocations + 4);
    CHECK(after.deallocations == before.deallocations + 4);
    auto arr = AlignedArray<f32>::create(1000, 64);
    REQUIRE_OK(arr);
    CHECK(arr->size() == 1000);
    CHECK(reinterpret_cast<uintptr_t>(arr->data()) % 64 == 0);
    CHECK((*arr)[999] == 0.0f);
    CHECK_ERR(AlignedArray<f64>::create(~usize{0} / 4), ErrorCode::Overflow);
}

TEST_CASE("memory pool: reuse, size classes, trim") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    ComputeMemoryPool pool(dev);
    const ComputeBufferDesc d{1000, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "pool"};
    {
        auto a = pool.acquire(d);
        REQUIRE_OK(a);
        CHECK(a->size() >= 1000);
    }
    CHECK(pool.stats().pooledBuffers == 1);
    {
        auto b = pool.acquire(d);
        REQUIRE_OK(b);
        CHECK(pool.stats().hits == 1);
        auto c = pool.acquire(d); // 쉬는 것이 없다 → 새로
        REQUIRE_OK(c);
        CHECK(pool.stats().misses == 2);
    }
    CHECK(pool.stats().pooledBuffers == 2);
    const u64 held = dev.memoryStats().allocatedBytes;
    CHECK(held > 0);
    pool.trim();
    CHECK(pool.stats().pooledBuffers == 0);
    CHECK(dev.memoryStats().allocatedBytes < held);
}

// ------------------------------------------------------------------------------------------------ 그래프
TEST_CASE("graph: topological order, cycle detection, validation") {
    ComputeGraph g;
    const NodeId a = g.addCpuNode("a", [] { return ok(); });
    const NodeId b = g.addCpuNode("b", [] { return ok(); });
    const NodeId c = g.addCpuNode("c", [] { return ok(); });
    CHECK_OK(g.addDependency(a, b));
    CHECK_OK(g.addDependency(b, c));
    auto order = g.topologicalOrder();
    REQUIRE_OK(order);
    CHECK((*order == std::vector<NodeId>{a, b, c}));
    CHECK_ERR(g.addDependency(a, 99), ErrorCode::InvalidArgument);
    CHECK_ERR(g.addDependency(a, a), ErrorCode::CycleDetected);
    CHECK_OK(g.addDependency(c, a)); // 순환은 validate / run 에서 검출
    CHECK_ERR(g.validate(), ErrorCode::CycleDetected);
    CpuExecutor ex(CpuExecutorDesc{2});
    auto r = g.run(ex);
    CHECK(!r.succeeded());
    CHECK(r.status.error().code == ErrorCode::CycleDetected);
}

TEST_CASE("graph: independent nodes run in parallel, dependencies are respected") {
    CpuExecutor ex(CpuExecutorDesc{4});
    ComputeGraph g;
    std::atomic<int> stage{0};
    std::atomic<int> violations{0};
    std::vector<NodeId> mids;
    const NodeId start = g.addCpuNode("start", [&] {
        stage = 1;
        return ok();
    });
    for (int i = 0; i < 4; ++i) {
        mids.push_back(g.addCpuNode("mid" + std::to_string(i), [&] {
            if (stage.load() != 1) {
                ++violations;
            }
            std::this_thread::sleep_for(30ms);
            return ok();
        }));
        CHECK_OK(g.addDependency(start, mids.back()));
    }
    const NodeId join = g.addBarrierNode("join");
    const NodeId end = g.addCpuNode("end", [&] {
        stage = 2;
        return ok();
    });
    for (NodeId m : mids) {
        CHECK_OK(g.addDependency(m, join));
    }
    CHECK_OK(g.addDependency(join, end));
    auto r = g.run(ex);
    CHECK_OK(r.status);
    CHECK(violations == 0);
    CHECK(stage == 2);
    CHECK(r.peakConcurrency >= 2);
    for (const auto& n : r.nodes) {
        CHECK(n.status == NodeStatus::Completed);
    }
    CHECK(r.nodes[end].startNs >= r.nodes[mids[0]].endNs);
    // 재사용: 같은 그래프를 다시 실행
    stage = 0;
    auto r2 = g.run(ex);
    CHECK_OK(r2.status);
    CHECK(stage == 2);
}

TEST_CASE("graph: failure propagation skips dependents only") {
    CpuExecutor ex(CpuExecutorDesc{2});
    ComputeGraph g;
    std::atomic<bool> dependentRan{false}, independentRan{false};
    const NodeId bad = g.addCpuNode("bad", [] { return Status(makeError(ErrorCode::Internal, "node failed")); });
    const NodeId dep = g.addCpuNode("dep", [&] {
        dependentRan = true;
        return ok();
    });
    const NodeId ind = g.addCpuNode("ind", [&] {
        independentRan = true;
        return ok();
    });
    const NodeId thrower = g.addCpuNode("thrower", []() -> Status { throw std::runtime_error("oops"); });
    CHECK_OK(g.addDependency(bad, dep));
    auto r = g.run(ex);
    CHECK(!r.succeeded());
    CHECK(r.nodes[bad].status == NodeStatus::Failed);
    CHECK(r.nodes[dep].status == NodeStatus::Skipped);
    CHECK(r.nodes[ind].status == NodeStatus::Completed);
    CHECK(r.nodes[thrower].status == NodeStatus::Failed);
    CHECK(!dependentRan);
    CHECK(independentRan);
}

TEST_CASE("graph: compute, copy and sync nodes with resource-derived dependencies") {
    auto ctx = makeContext();
    auto dev = ctx.cpuDevice();
    auto q = dev.defaultQueue();
    constexpr u32 n = 4096;
    auto a = dev.createBuffer({n * 4, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "a"});
    auto b = dev.createBuffer({n * 4, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "b"});
    REQUIRE_OK(a);
    REQUIRE_OK(b);
    auto fill = dev.createBuiltinKernel(BuiltinKernel::FillU32);
    REQUIRE_OK(fill);
    ComputeGraph g;
    auto cl = dev.createCommandList();
    CHECK_OK(cl.dispatch(*fill, {*a}, constantsOf(n, 7u), DispatchSize::linear(n, 256)));
    const NodeId produce = g.addComputeNode("produce", q, cl);
    auto copy = g.addCopyNode("copy", q, dev, a->view(), b->view(), n * 4);
    REQUIRE_OK(copy);
    std::vector<u32> host(n);
    const NodeId consume = g.addCpuNode("consume", [&] { return b->read(0, std::as_writable_bytes(std::span(host))); });
    auto fence = ComputeFence::create(0);
    const NodeId gate = g.addSyncNode("gate", fence, 1, 2s);
    const NodeId opener = g.addCpuNode("opener", [&] {
        fence.signal(1);
        return ok();
    });
    CHECK_OK(g.addDependency(gate, produce));
    CHECK_OK(g.declareAccess(produce, a->view(), ResourceAccess::Write));
    CHECK_OK(g.declareAccess(*copy, a->view(), ResourceAccess::Read));
    CHECK_OK(g.declareAccess(*copy, b->view(), ResourceAccess::Write));
    CHECK_OK(g.declareAccess(consume, b->view(), ResourceAccess::Read));
    const usize edgesBefore = g.edgeCount();
    CHECK_OK(g.deriveResourceDependencies());
    CHECK(g.edgeCount() >= edgesBefore + 2);
    CpuExecutor ex(CpuExecutorDesc{2});
    auto r = g.run(ex);
    CHECK_OK(r.status);
    CHECK(std::all_of(host.begin(), host.end(), [](u32 v) { return v == 7; }));
    CHECK(r.nodes[opener].status == NodeStatus::Completed);
}

TEST_CASE("graph: timeout skips nodes that did not start") {
    CpuExecutor ex(CpuExecutorDesc{1});
    ComputeGraph g;
    const NodeId slow = g.addCpuNode("slow", [] {
        std::this_thread::sleep_for(100ms);
        return ok();
    });
    const NodeId after = g.addCpuNode("after", [] { return ok(); });
    CHECK_OK(g.addDependency(slow, after));
    GraphRunOptions o;
    o.timeout = 20ms;
    auto r = g.run(ex, o);
    CHECK(!r.succeeded());
    CHECK(r.status.error().code == ErrorCode::Timeout);
    CHECK(r.nodes[after].status == NodeStatus::Skipped);
}

// ------------------------------------------------------------------------------------------------ 실행 정책 · ComputeOps
TEST_CASE("policy: heuristics never assume the GPU is always faster") {
    PolicyEnvironment env;
    env.cpuThreads = 8;
    env.simdAvailable = true;
    env.simdWidthFloats = 8;
    env.gpuAvailable = true;
    env.gpuType = DeviceType::DiscreteGpu;
    OperationProfile tiny;
    tiny.elements = 1000;
    auto d = choosePolicy(tiny, env);
    CHECK(d.policy != ExecutionPolicy::Gpu); // 전송 · 디스패치 비용이 지배
    CHECK(!d.reason.empty());
    OperationProfile big;
    big.elements = 1u << 20;
    big.flopsPerElement = 2.0 * 1024; // matmul 같은 높은 연산 밀도
    big.bytesPerElement = 4.0;
    big.transferBytesPerElement = 0.01;
    auto g = choosePolicy(big, env);
    CHECK(g.policy == ExecutionPolicy::Gpu);
    CHECK(g.estimatedGpuUs >= 0.0);
    big.gpuKernelAvailable = false;
    CHECK(choosePolicy(big, env).policy != ExecutionPolicy::Gpu);
    env.gpuAvailable = false;
    CHECK(choosePolicy(big, env).policy != ExecutionPolicy::Gpu);
    OperationProfile mid;
    mid.elements = 1u << 22;
    CHECK(choosePolicy(mid, env).policy == ExecutionPolicy::ParallelSimd);
    env.simdAvailable = false;
    CHECK(choosePolicy(mid, env).policy == ExecutionPolicy::Parallel);
}

TEST_CASE("ComputeOps: CPU policies agree with the sequential reference") {
    CpuExecutor ex(CpuExecutorDesc{4});
    ComputeOps ops(ex);
    CHECK(!ops.hasGpu());
    const usize n = 300'001;
    std::vector<f32> a(n), b(n), out(n), ref(n);
    std::mt19937 rng(1);
    std::uniform_real_distribution<f32> d(-1.0f, 1.0f);
    for (usize i = 0; i < n; ++i) {
        a[i] = d(rng);
        b[i] = d(rng);
    }
    CHECK_OK(ops.add(ExecutionPolicy::Sequential, a, b, ref));
    for (auto p : {ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd, ExecutionPolicy::Auto}) {
        CHECK_OK(ops.add(p, a, b, out));
        CHECK_MSG(out == ref, "add {}", toString(p));
    }
    CHECK_ERR(ops.add(ExecutionPolicy::Gpu, a, b, out), ErrorCode::Unsupported); // GPU 가 없다 — 조용히 CPU 로 바꾸지 않는다
    CHECK(ops.lastDecision().policy != ExecutionPolicy::Gpu);

    auto refDot = ops.dot(ExecutionPolicy::Sequential, a, b);
    REQUIRE_OK(refDot);
    double exact = 0.0, absSum = 0.0;
    for (usize i = 0; i < n; ++i) {
        exact += static_cast<double>(a[i]) * b[i];
        absSum += std::fabs(static_cast<double>(a[i]) * b[i]);
    }
    for (auto p : {ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd}) {
        auto r = ops.dot(p, a, b);
        REQUIRE_OK(r);
        CHECK_MSG(std::fabs(*r - exact) <= 1e-6 * absSum + 1e-6, "dot {} {} vs {}", toString(p), *r, exact);
    }
    // 병렬 리덕션은 스레드 수와 무관하게 결정론적
    CpuExecutor ex2(CpuExecutorDesc{1});
    ComputeOps ops2(ex2);
    CHECK(*ops.sum(ExecutionPolicy::ParallelSimd, a) == *ops2.sum(ExecutionPolicy::ParallelSimd, a));

    std::vector<f32> y1 = b, y2 = b;
    CHECK_OK(ops.saxpy(ExecutionPolicy::Sequential, 0.5f, a, y1));
    CHECK_OK(ops.saxpy(ExecutionPolicy::ParallelSimd, 0.5f, a, y2));
    CHECK(y1 == y2); // Default 모드: 융합하지 않음

    std::vector<f32> ps(n), ps2(n);
    CHECK_OK(ops.prefixSum(ExecutionPolicy::Sequential, a, ps));
    CHECK_OK(ops.prefixSum(ExecutionPolicy::Parallel, a, ps2));
    CHECK(cpty_test::near(ps.back(), ps2.back(), 1e-3, 1e-3));
    CHECK_ERR(ops.add(ExecutionPolicy::Sequential, a, std::span<const f32>(b).subspan(1), out), ErrorCode::InvalidArgument);
}

TEST_CASE("ComputeOps: matmul and conv3x3 are identical across CPU policies") {
    CpuExecutor ex(CpuExecutorDesc{4});
    ComputeOps ops(ex);
    const u32 M = 67, N = 45, K = 33;
    std::vector<f32> A(M * K), B(K * N), C1(M * N), C2(M * N);
    for (usize i = 0; i < A.size(); ++i) {
        A[i] = static_cast<f32>((i * 7) % 11) - 5.0f;
    }
    for (usize i = 0; i < B.size(); ++i) {
        B[i] = static_cast<f32>((i * 3) % 13) * 0.25f;
    }
    CHECK_OK(ops.matmul(ExecutionPolicy::Sequential, M, N, K, A, B, C1));
    double c00 = 0.0;
    for (u32 k = 0; k < K; ++k) {
        c00 += static_cast<double>(A[k]) * B[k * N];
    }
    CHECK(cpty_test::near(C1[0], c00, 1e-5, 1e-5));
    for (auto p : {ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd}) {
        CHECK_OK(ops.matmul(p, M, N, K, A, B, C2));
        CHECK_MSG(C1 == C2, "matmul {}", toString(p));
    }
    CHECK_ERR(ops.matmul(ExecutionPolicy::Sequential, M, N, K + 1, A, B, C1), ErrorCode::InvalidArgument);
    const u32 W = 77, H = 31;
    std::vector<f32> img(W * H), o1(W * H), o2(W * H);
    for (usize i = 0; i < img.size(); ++i) {
        img[i] = static_cast<f32>(i % 17);
    }
    const std::array<f32, 9> k{0.0f, -1.0f, 0.0f, -1.0f, 5.0f, -1.0f, 0.0f, -1.0f, 0.0f};
    CHECK_OK(ops.conv3x3(ExecutionPolicy::Sequential, W, H, img, k, o1));
    for (auto p : {ExecutionPolicy::Parallel, ExecutionPolicy::Simd, ExecutionPolicy::ParallelSimd}) {
        CHECK_OK(ops.conv3x3(p, W, H, img, k, o2));
        CHECK_MSG(o1 == o2, "conv {}", toString(p));
    }
    // 가장자리 clamp: 상수 이미지는 커널 합 * 값
    std::vector<f32> flat(W * H, 2.0f), of(W * H);
    CHECK_OK(ops.conv3x3(ExecutionPolicy::Sequential, W, H, flat, k, of));
    CHECK(std::all_of(of.begin(), of.end(), [](f32 v) { return v == 2.0f; }));
}

TEST_CASE("profiler: records, summary, CSV") {
    ComputeProfiler prof;
#if COMPUTORYTA_PROFILING_ENABLED
    {
        ScopedProfile sp(&prof, "work", ProfileTags{1000, 4000, ComputeBackend::Cpu, SimdBackend::Scalar});
        std::this_thread::sleep_for(2ms);
    }
    CpuExecutor ex(CpuExecutorDesc{2});
    ComputeOps ops(ex);
    ops.setProfiler(&prof);
    std::vector<f32> a(10000, 1.0f), out(10000);
    CHECK_OK(ops.add(ExecutionPolicy::Parallel, a, a, out));
    const auto recs = prof.records();
    REQUIRE(recs.size() >= 2);
    CHECK(recs[0].name == "work");
    CHECK(recs[0].totalNs >= 1'000'000);
    const auto sum = prof.summary();
    CHECK(!sum.empty());
    CHECK(sum[0].count >= 1);
    CHECK(sum[0].elementsPerSecond > 0.0);
    const std::string csv = prof.toCsv();
    CHECK(csv.find("name") != std::string::npos);
    CHECK(csv.find("work") != std::string::npos);
    prof.clear();
    CHECK(prof.records().empty());
#else
    { ScopedProfile sp(&prof, "work"); }
    CHECK(prof.records().empty()); // 비활성 빌드: 기록하지 않는다
    SKIP("library built with COMPUTORYTA_ENABLE_PROFILING=OFF");
#endif
}

CPTY_TEST_MAIN
