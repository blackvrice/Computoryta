#pragma once
// 연산 그래프 (graph) — DAG 로 묶은 CPU · GPU · 복사 · 동기화 작업.
//
//   ComputeGraph g;
//   NodeId up   = g.addComputeNode("upload", queue, uploadCmd);       // GPU (또는 CPU 장치) 명령 제출
//   NodeId prep = g.addCpuNode("prepare", [&]() -> Status { ...; return ok(); });
//   NodeId run  = g.addComputeNode("kernel", queue, kernelCmd);
//   g.addDependency(up, run);
//   g.addDependency(prep, run);
//   GraphRunResult r = g.run(executor);                                // 독립 노드는 병렬로
//   if (!r.status) { for (auto& n : r.nodes) ... }                    // 실패한 노드 · 건너뛴 노드
//
// - 위상 정렬 · 순환 검출 (CycleDetected, 메시지에 순환에 걸린 노드 이름).
// - 실패 전파: 실패한 노드에 의존하는 노드는 실행하지 않고 Skipped (DependencyFailed). 독립 가지는 계속 실행한다.
// - 리소스 기반 의존: declareAccess 로 노드의 읽기 · 쓰기 Buffer 구간을 적고 deriveResourceDependencies() 를 부르면
//   추가 순서 기준으로 RAW · WAR · WAW 충돌마다 간선을 만든다.
// - 재사용: 같은 그래프를 여러 번 run 해도 된다 (노드 함수가 재실행을 허용해야 한다).
// - Compute 노드는 완료 콜백으로 다음 노드를 깨우므로 GPU 대기 중에 CPU 작업자를 붙잡지 않는다.
// 스레드 안전: 그래프 구성 함수는 한 스레드에서. run 은 동시에 한 번만 (InvalidState).

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <computoryta/buffer/ComputeBuffer.hpp>
#include <computoryta/core/Error.hpp>
#include <computoryta/cpu/CpuExecutor.hpp>
#include <computoryta/device/ComputeDevice.hpp>
#include <computoryta/queue/ComputeQueue.hpp>
#include <computoryta/synchronization/ComputeFence.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

using NodeId = u32;

enum class NodeKind : u32 { Cpu = 0, Compute = 1, Copy = 2, Sync = 3, Barrier = 4 };
enum class NodeStatus : u32 { NotRun = 0, Completed = 1, Failed = 2, Skipped = 3 };
enum class ResourceAccess : u32 { Read = 0, Write = 1, ReadWrite = 2 };

struct GraphRunState; // 내부 (실행 상태)

struct NodeResult {
    NodeId id = 0;
    std::string name;
    NodeKind kind = NodeKind::Cpu;
    NodeStatus status = NodeStatus::NotRun;
    std::optional<ComputeError> error;
    u64 startNs = 0; // 그래프 시작 기준
    u64 endNs = 0;
};

struct GraphRunResult {
    Status status;                 // 첫 번째 실패 (없으면 성공)
    std::vector<NodeResult> nodes; // NodeId 순
    u64 totalNs = 0;
    u32 peakConcurrency = 0;       // 동시에 실행 중이던 노드 수의 최댓값
    [[nodiscard]] bool succeeded() const noexcept { return status.has_value(); }
};

struct GraphRunOptions {
    std::optional<std::chrono::nanoseconds> timeout; // 전체 제한 (넘으면 남은 노드 Skipped, status = Timeout)
};

class ComputeGraph {
public:
    ComputeGraph();
    ~ComputeGraph();
    ComputeGraph(ComputeGraph&&) noexcept;
    ComputeGraph& operator=(ComputeGraph&&) noexcept;
    ComputeGraph(const ComputeGraph&) = delete;
    ComputeGraph& operator=(const ComputeGraph&) = delete;

    NodeId addCpuNode(std::string name, std::function<Status()> fn);
    NodeId addComputeNode(std::string name, ComputeQueue queue, ComputeCommandList commands);
    // 큐의 장치에서 src → dst 복사 명령을 만들어 제출하는 노드
    ComputeResult<NodeId> addCopyNode(std::string name, ComputeQueue queue, const ComputeDevice& device,
        const ComputeBufferView& src, const ComputeBufferView& dst, u64 sizeBytes);
    // fence 가 value 이상이 될 때까지 기다리는 노드
    NodeId addSyncNode(std::string name, ComputeFence fence, u64 value,
        std::optional<std::chrono::nanoseconds> timeout = std::nullopt);
    // 아무 일도 하지 않는 합류점
    NodeId addBarrierNode(std::string name);

    Status addDependency(NodeId before, NodeId after);
    Status declareAccess(NodeId node, const ComputeBufferView& view, ResourceAccess access);
    Status deriveResourceDependencies();

    [[nodiscard]] usize nodeCount() const noexcept;
    [[nodiscard]] usize edgeCount() const noexcept;
    [[nodiscard]] ComputeResult<std::vector<NodeId>> topologicalOrder() const;
    Status validate() const;

    GraphRunResult run(CpuExecutor& executor, const GraphRunOptions& options = {});

private:
    static void launchNode(const std::shared_ptr<GraphRunState>& state, NodeId id);
    static void finishNode(const std::shared_ptr<GraphRunState>& state, NodeId id, const Status& status);
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};


COMPUTORYTA_NAMESPACE_END
