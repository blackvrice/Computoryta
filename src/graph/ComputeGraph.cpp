// ComputeGraph — DAG 실행기
#include <algorithm>
#include <format>
#include <set>

#include <computoryta/graph/ComputeGraph.hpp>

#include "../core/Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN

struct ComputeGraph::Impl {
    struct Access {
        std::shared_ptr<detail::BufferImpl> buffer;
        u64 begin = 0;
        u64 end = 0;
        ResourceAccess mode = ResourceAccess::Read;
    };
    struct Node {
        NodeId id = 0;
        std::string name;
        NodeKind kind = NodeKind::Cpu;
        std::function<Status()> cpu;
        ComputeQueue queue;
        ComputeCommandList commands;
        ComputeFence fence;
        u64 fenceValue = 0;
        std::optional<std::chrono::nanoseconds> timeout;
        std::vector<NodeId> successors;
        u32 predecessors = 0;
        std::vector<Access> accesses;
    };
    std::vector<Node> nodes;
    std::set<std::pair<NodeId, NodeId>> edges;
    std::atomic<bool> running{false};

    NodeId add(Node n) {
        n.id = static_cast<NodeId>(nodes.size());
        nodes.push_back(std::move(n));
        return nodes.back().id;
    }
};

ComputeGraph::ComputeGraph() : m_impl(std::make_unique<Impl>()) {}
ComputeGraph::~ComputeGraph() = default;
ComputeGraph::ComputeGraph(ComputeGraph&&) noexcept = default;
ComputeGraph& ComputeGraph::operator=(ComputeGraph&&) noexcept = default;

NodeId ComputeGraph::addCpuNode(std::string name, std::function<Status()> fn) {
    Impl::Node n;
    n.name = std::move(name);
    n.kind = NodeKind::Cpu;
    n.cpu = std::move(fn);
    return m_impl->add(std::move(n));
}

NodeId ComputeGraph::addComputeNode(std::string name, ComputeQueue queue, ComputeCommandList commands) {
    Impl::Node n;
    n.name = std::move(name);
    n.kind = NodeKind::Compute;
    n.queue = std::move(queue);
    n.commands = std::move(commands);
    return m_impl->add(std::move(n));
}

ComputeResult<NodeId> ComputeGraph::addCopyNode(std::string name, ComputeQueue queue, const ComputeDevice& device,
    const ComputeBufferView& src, const ComputeBufferView& dst, u64 sizeBytes) {
    if (!device.valid()) {
        return makeError(ErrorCode::InvalidHandle, "addCopyNode: empty device");
    }
    ComputeCommandList cmd = const_cast<ComputeDevice&>(device).createCommandList();
    COMPUTORYTA_TRY(cmd.copyBuffer(src, dst, sizeBytes));
    Impl::Node n;
    n.name = std::move(name);
    n.kind = NodeKind::Copy;
    n.queue = std::move(queue);
    n.commands = std::move(cmd);
    return m_impl->add(std::move(n));
}

NodeId ComputeGraph::addSyncNode(std::string name, ComputeFence fence, u64 value, std::optional<std::chrono::nanoseconds> timeout) {
    Impl::Node n;
    n.name = std::move(name);
    n.kind = NodeKind::Sync;
    n.fence = std::move(fence);
    n.fenceValue = value;
    n.timeout = timeout;
    return m_impl->add(std::move(n));
}

NodeId ComputeGraph::addBarrierNode(std::string name) {
    Impl::Node n;
    n.name = std::move(name);
    n.kind = NodeKind::Barrier;
    return m_impl->add(std::move(n));
}

Status ComputeGraph::addDependency(NodeId before, NodeId after) {
    const auto count = m_impl->nodes.size();
    if (before >= count || after >= count) {
        return makeError(ErrorCode::InvalidArgument, "addDependency: unknown node id");
    }
    if (before == after) {
        return makeError(ErrorCode::CycleDetected, std::format("addDependency: node '{}' cannot depend on itself", m_impl->nodes[before].name));
    }
    if (!m_impl->edges.emplace(before, after).second) {
        return ok(); // 이미 있음
    }
    m_impl->nodes[before].successors.push_back(after);
    ++m_impl->nodes[after].predecessors;
    return ok();
}

Status ComputeGraph::declareAccess(NodeId node, const ComputeBufferView& view, ResourceAccess access) {
    if (node >= m_impl->nodes.size()) {
        return makeError(ErrorCode::InvalidArgument, "declareAccess: unknown node id");
    }
    if (!view.impl) {
        return makeError(ErrorCode::InvalidHandle, "declareAccess: empty buffer");
    }
    const u64 size = view.impl->desc.sizeBytes;
    if (view.offsetBytes > size) {
        return makeError(ErrorCode::OutOfRange, "declareAccess: offset beyond buffer");
    }
    const u64 len = view.sizeBytes == ComputeBufferView::kWholeSize ? size - view.offsetBytes : view.sizeBytes;
    u64 end = 0;
    if (!checkedAdd(view.offsetBytes, len, end) || end > size) {
        return makeError(ErrorCode::OutOfRange, "declareAccess: range beyond buffer");
    }
    m_impl->nodes[node].accesses.push_back({view.impl, view.offsetBytes, end, access});
    return ok();
}

Status ComputeGraph::deriveResourceDependencies() {
    auto& ns = m_impl->nodes;
    for (usize later = 0; later < ns.size(); ++later) {
        for (usize earlier = 0; earlier < later; ++earlier) {
            bool conflict = false;
            for (const auto& a : ns[earlier].accesses) {
                for (const auto& b : ns[later].accesses) {
                    if (a.buffer != b.buffer || a.end <= b.begin || b.end <= a.begin) {
                        continue;
                    }
                    if (a.mode != ResourceAccess::Read || b.mode != ResourceAccess::Read) {
                        conflict = true; // RAW · WAR · WAW
                    }
                }
            }
            if (conflict) {
                COMPUTORYTA_TRY(addDependency(static_cast<NodeId>(earlier), static_cast<NodeId>(later)));
            }
        }
    }
    return ok();
}

usize ComputeGraph::nodeCount() const noexcept { return m_impl->nodes.size(); }
usize ComputeGraph::edgeCount() const noexcept { return m_impl->edges.size(); }

ComputeResult<std::vector<NodeId>> ComputeGraph::topologicalOrder() const {
    const auto& ns = m_impl->nodes;
    std::vector<u32> indeg(ns.size());
    for (const auto& n : ns) {
        indeg[n.id] = n.predecessors;
    }
    std::vector<NodeId> ready;
    for (const auto& n : ns) {
        if (indeg[n.id] == 0) {
            ready.push_back(n.id);
        }
    }
    std::vector<NodeId> order;
    order.reserve(ns.size());
    usize head = 0;
    while (head < ready.size()) {
        const NodeId id = ready[head++];
        order.push_back(id);
        for (NodeId s : ns[id].successors) {
            if (--indeg[s] == 0) {
                ready.push_back(s);
            }
        }
    }
    if (order.size() != ns.size()) {
        std::string names;
        usize listed = 0;
        for (const auto& n : ns) {
            if (indeg[n.id] > 0 && listed < 8) {
                names += (listed ? ", '" : "'") + n.name + "'";
                ++listed;
            }
        }
        return makeError(ErrorCode::CycleDetected, std::format("ComputeGraph: dependency cycle among {}", names));
    }
    return order;
}

Status ComputeGraph::validate() const {
    for (const auto& n : m_impl->nodes) {
        if ((n.kind == NodeKind::Compute || n.kind == NodeKind::Copy) && (!n.queue.valid() || !n.commands.valid())) {
            return makeError(ErrorCode::InvalidHandle, std::format("ComputeGraph: node '{}' has no queue or command list", n.name));
        }
        if (n.kind == NodeKind::Cpu && !n.cpu) {
            return makeError(ErrorCode::InvalidArgument, std::format("ComputeGraph: node '{}' has no function", n.name));
        }
        if (n.kind == NodeKind::Sync && !n.fence.valid()) {
            return makeError(ErrorCode::InvalidHandle, std::format("ComputeGraph: node '{}' has no fence", n.name));
        }
    }
    auto order = topologicalOrder();
    if (!order) {
        return std::unexpected(order.error());
    }
    return ok();
}

// 실행 하나의 공유 상태 (힙). 완료 콜백 · 작업자 작업이 shared_ptr 로 붙잡는다 — run() 의 스택에 의존하지 않는다.
struct GraphNodeView {
    NodeKind kind;
    const std::function<Status()>* cpu;
    const ComputeQueue* queue;
    const ComputeCommandList* commands;
    const ComputeFence* fence;
    u64 fenceValue;
    std::optional<std::chrono::nanoseconds> timeout;
    const std::vector<NodeId>* successors;
};

struct GraphRunState {
    std::vector<GraphNodeView> nodes;
    CpuExecutor* executor = nullptr;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<u32> remaining;
    std::vector<bool> poisoned;
    std::vector<NodeResult> results;
    usize finished = 0;
    u32 runningNow = 0;
    u32 peak = 0;
    bool aborted = false;
    std::optional<ComputeError> firstError;
    detail::Clock::time_point t0;
};

void ComputeGraph::finishNode(const std::shared_ptr<GraphRunState>& st, NodeId id, const Status& s) {
    std::vector<NodeId> ready;
    {
        std::lock_guard lock(st->mutex);
        auto& r = st->results[id];
        r.endNs = detail::nanosSince(st->t0);
        --st->runningNow;
        if (s) {
            r.status = NodeStatus::Completed;
        } else {
            r.status = NodeStatus::Failed;
            r.error = s.error();
            if (!st->firstError) {
                st->firstError = ComputeError{s.error().code, std::format("node '{}': {}", r.name, s.error().message)};
            }
        }
        ++st->finished;
        // 후속 노드: 실패면 독을 퍼뜨린다 (건너뛴 노드도 차례로 '끝남' 처리해 그 후속을 푼다)
        std::vector<std::pair<NodeId, bool>> stack{{id, !s.has_value()}};
        while (!stack.empty()) {
            auto [cur, bad] = stack.back();
            stack.pop_back();
            for (NodeId succ : *st->nodes[cur].successors) {
                if (bad) {
                    st->poisoned[succ] = true;
                }
                if (--st->remaining[succ] == 0) {
                    if (st->poisoned[succ] || st->aborted) {
                        auto& sr = st->results[succ];
                        sr.status = NodeStatus::Skipped;
                        sr.error = st->aborted ? ComputeError{ErrorCode::Timeout, "skipped: graph run timed out"}
                                               : ComputeError{ErrorCode::DependencyFailed, "skipped: a dependency failed"};
                        ++st->finished;
                        stack.emplace_back(succ, true);
                    } else {
                        ready.push_back(succ);
                        ++st->runningNow; // 시작 예정 — run() 이 끝을 기다리게
                    }
                }
            }
        }
        st->cv.notify_all();
    }
    for (NodeId r : ready) {
        launchNode(st, r);
    }
}

void ComputeGraph::launchNode(const std::shared_ptr<GraphRunState>& st, NodeId id) {
    {
        std::lock_guard lock(st->mutex);
        st->results[id].startNs = detail::nanosSince(st->t0);
        st->peak = std::max(st->peak, st->runningNow);
    }
    const GraphNodeView& n = st->nodes[id];
    switch (n.kind) {
    case NodeKind::Cpu:
        st->executor->spawn([st, id] { finishNode(st, id, detail::guarded([&] { return (*st->nodes[id].cpu)(); })); });
        break;
    case NodeKind::Compute:
    case NodeKind::Copy: {
        ComputeQueue q = *n.queue;
        ComputeEvent ev = q.submit(*n.commands);
        ev.onComplete([st, id](const Status& s) { finishNode(st, id, s); });
        break;
    }
    case NodeKind::Sync:
        st->executor->spawn([st, id] {
            const GraphNodeView& v = st->nodes[id];
            Status s = v.timeout ? v.fence->waitFor(v.fenceValue, *v.timeout) : v.fence->wait(v.fenceValue);
            finishNode(st, id, s);
        });
        break;
    case NodeKind::Barrier:
        finishNode(st, id, ok());
        break;
    }
}

GraphRunResult ComputeGraph::run(CpuExecutor& executor, const GraphRunOptions& options) {
    GraphRunResult result;
    auto& ns = m_impl->nodes;
    result.nodes.resize(ns.size());
    for (const auto& n : ns) {
        result.nodes[n.id] = NodeResult{n.id, n.name, n.kind, NodeStatus::NotRun, std::nullopt, 0, 0};
    }
    if (m_impl->running.exchange(true)) {
        result.status = makeError(ErrorCode::InvalidState, "ComputeGraph::run: the graph is already running");
        return result;
    }
    struct RunningReset {
        std::atomic<bool>& flag;
        ~RunningReset() { flag.store(false); }
    } reset{m_impl->running};

    if (Status v = validate(); !v) {
        result.status = std::move(v);
        return result;
    }
    if (ns.empty()) {
        return result;
    }

    auto st = std::make_shared<GraphRunState>();
    st->executor = &executor;
    st->remaining.resize(ns.size());
    st->poisoned.assign(ns.size(), false);
    st->results = result.nodes;
    for (const auto& n : ns) {
        st->remaining[n.id] = n.predecessors;
        st->nodes.push_back(GraphNodeView{n.kind, &n.cpu, &n.queue, &n.commands, &n.fence, n.fenceValue, n.timeout, &n.successors});
    }
    std::vector<NodeId> roots;
    for (const auto& n : ns) {
        if (n.predecessors == 0) {
            roots.push_back(n.id);
        }
    }
    st->t0 = detail::Clock::now();
    {
        std::lock_guard lock(st->mutex);
        st->runningNow = static_cast<u32>(roots.size());
    }
    for (NodeId r : roots) {
        launchNode(st, r);
    }

    std::unique_lock lock(st->mutex);
    // 끝 조건: 모든 노드가 끝났고, 시작했거나 시작 예정인 노드가 없다 (콜백이 노드 데이터를 더 읽지 않는다)
    auto allDone = [&] { return st->finished == ns.size() && st->runningNow == 0; };
    if (options.timeout) {
        const auto deadline = st->t0 + std::chrono::duration_cast<detail::Clock::duration>(*options.timeout);
        if (!st->cv.wait_until(lock, deadline, allDone)) {
            // 시간 초과: 아직 시작하지 않은 노드는 시작하지 않는다. 실행 중인 노드는 취소할 수 없으므로 끝날 때까지 기다린다
            st->aborted = true;
            if (!st->firstError) {
                st->firstError = ComputeError{ErrorCode::Timeout, "ComputeGraph::run timed out"};
            }
            st->cv.wait(lock, [&] { return st->runningNow == 0; });
            for (auto& r : st->results) {
                if (r.status == NodeStatus::NotRun) {
                    r.status = NodeStatus::Skipped;
                    r.error = ComputeError{ErrorCode::Timeout, "skipped: graph run timed out"};
                }
            }
        }
    } else {
        st->cv.wait(lock, allDone);
    }
    result.nodes = st->results;
    result.peakConcurrency = st->peak;
    result.totalNs = detail::nanosSince(st->t0);
    if (st->firstError) {
        result.status = std::unexpected(*st->firstError);
    }
    return result;
}

COMPUTORYTA_NAMESPACE_END
