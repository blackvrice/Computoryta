// 샘플: Compute Graph — CPU 노드 · 연산 노드 · 복사 노드 · 자원 접근 선언으로 의존 자동 생성 · 병렬 실행
#include <cstdio>
#include <vector>

#include <computoryta/Computoryta.hpp>

using namespace computoryta;

int main() {
    auto ctx = ComputeContext::create();
    if (!ctx) {
        return 1;
    }
    auto dev = ctx->selectDevice(); // GPU 우선, 없으면 CPU
    if (!dev) {
        return 1;
    }
    auto fill = dev->createBuiltinKernel(BuiltinKernel::FillU32);
    if (!fill) {
        std::printf("SKIPPED: %s\n", fill.error().message.c_str());
        return 77;
    }
    constexpr u32 n = 1 << 16;
    const ComputeBufferDesc desc{n * 4, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, ""};
    auto a = dev->createBuffer(desc);
    auto b = dev->createBuffer(desc);
    if (!a || !b) {
        return 1;
    }
    std::vector<u32> host(n);
    std::vector<f64> stats(4, 0.0);

    ComputeGraph g;
    auto cl = dev->createCommandList();
    (void)cl.dispatch(*fill, {*a}, constantsOf(n, 3u), DispatchSize::linear(n, 256));
    const NodeId produce = g.addComputeNode("produce", dev->defaultQueue(), cl);
    auto copy = g.addCopyNode("copy", dev->defaultQueue(), *dev, a->view(), b->view(), n * 4);
    // DeviceLocal (GPU) Buffer 는 호스트에서 직접 읽을 수 없다 — 읽기 명령을 담은 연산 노드로 내려받는다
    auto readCl = dev->createCommandList();
    (void)readCl.readBuffer(*b, 0, std::as_writable_bytes(std::span(host)));
    const NodeId download = g.addComputeNode("download", dev->defaultQueue(), readCl);
    // 독립적인 CPU 노드 4개 (병렬 실행)
    std::vector<NodeId> workers;
    for (int i = 0; i < 4; ++i) {
        workers.push_back(g.addCpuNode("stat" + std::to_string(i), [&, i] {
            for (u32 j = static_cast<u32>(i); j < n; j += 4) {
                stats[static_cast<usize>(i)] += host[j];
            }
            return ok();
        }));
        (void)g.addDependency(download, workers.back());
    }
    const NodeId done = g.addBarrierNode("done");
    for (NodeId w : workers) {
        (void)g.addDependency(w, done);
    }
    if (!copy) {
        return 1;
    }
    (void)g.declareAccess(produce, a->view(), ResourceAccess::Write);
    (void)g.declareAccess(*copy, a->view(), ResourceAccess::Read);
    (void)g.declareAccess(*copy, b->view(), ResourceAccess::Write);
    (void)g.declareAccess(download, b->view(), ResourceAccess::Read);
    (void)g.deriveResourceDependencies();
    auto order = g.topologicalOrder();
    std::printf("graph: %zu nodes, %zu edges; topological order:", g.nodeCount(), g.edgeCount());
    for (NodeId id : *order) {
        std::printf(" %u", id);
    }
    std::printf("\n");
    for (int run = 0; run < 2; ++run) { // 그래프 재사용
        stats.assign(4, 0.0);
        GraphRunResult r = g.run(ctx->cpuExecutor());
        std::printf("run %d: %s in %.2f ms, peak concurrency %u, total = %.0f (expected %.0f)\n", run, r.succeeded() ? "ok" : r.status.error().message.c_str(),
            static_cast<double>(r.totalNs) / 1e6, r.peakConcurrency, stats[0] + stats[1] + stats[2] + stats[3], 3.0 * n);
        if (!r.succeeded()) {
            return 1;
        }
    }
    return 0;
}
