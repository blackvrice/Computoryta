// ComputeOps — 정책별 실행 (Sequential · Parallel · SIMD · ParallelSIMD · GPU · Auto)
#include <algorithm>
#include <format>

#include <computoryta/cpu/Parallel.hpp>
#include <computoryta/memory/ComputeMemory.hpp>
#include <computoryta/ops/ComputeOps.hpp>

#include "../core/Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN

namespace {
constexpr u64 kLinearGroup = 256;
constexpr u64 kMaxGroupsPerDim = 65535; // D3D12 한 차원 Dispatch 한도 — 큰 입력은 여러 Dispatch 로 나눈다
constexpr u64 kLinearChunk = kLinearGroup * kMaxGroupsPerDim;
constexpr u64 kReducePerGroup = 512;

u32 simdWidth(SimdBackend b) {
    switch (b) {
    case SimdBackend::Sse2:
    case SimdBackend::Sse41:
    case SimdBackend::Sse42:
    case SimdBackend::Neon: return 4;
    case SimdBackend::Avx:
    case SimdBackend::Avx2: return 8;
    case SimdBackend::Avx512: return 16;
    default: return 1;
    }
}

PartitionPolicy floatPolicy() {
    PartitionPolicy p;
    p.minChunkSize = 16 * 1024; // 메모리 대역 제한 연산: 너무 잘게 나누면 손해
    return p;
}
} // namespace

struct ComputeOps::Impl {
    CpuExecutor* executor = nullptr;
    ComputeDevice gpu;
    ComputeQueue queue;
    std::unique_ptr<ComputeMemoryPool> pool;
    ComputeProfiler* profiler = nullptr;
    NumericMode mode = NumericMode::Default;
    PolicyDecision last;

    void attachGpu(ComputeDevice d) {
        if (d.valid() && !d.isCpu()) {
            gpu = std::move(d);
            queue = gpu.defaultQueue();
            pool = std::make_unique<ComputeMemoryPool>(gpu);
        }
    }

    simd::SimdOptions simdOptions() const { return simd::SimdOptions{std::nullopt, mode}; }

    PolicyEnvironment environment() const {
        PolicyEnvironment e;
        e.cpuThreads = executor->concurrency();
        const SimdBackend sb = activeSimdBackend();
        e.simdAvailable = sb != SimdBackend::Scalar;
        e.simdWidthFloats = simdWidth(sb);
        if (gpu.valid()) {
            const auto& info = gpu.info();
            e.gpuAvailable = true;
            e.gpuType = info.type;
            e.gpuMemoryBytes = info.dedicatedMemoryBytes != 0 ? info.dedicatedMemoryBytes : info.sharedMemoryBytes;
            if (info.type == DeviceType::SoftwareGpu) {
                e.gpuGflops = 20.0; // WARP — CPU 에서 에뮬레이션
            } else if (info.type == DeviceType::IntegratedGpu) {
                e.gpuGflops = 400.0;
                e.transferGBps = 10.0;
            }
        }
        return e;
    }

    ComputeResult<ExecutionPolicy> resolve(ExecutionPolicy requested, const OperationProfile& op, bool gpuKernel) {
        if (requested == ExecutionPolicy::Gpu) {
            if (!gpu.valid()) {
                return makeError(ErrorCode::Unsupported, "ExecutionPolicy::Gpu: no GPU device attached to ComputeOps");
            }
            if (!gpuKernel) {
                return makeError(ErrorCode::Unsupported, "ExecutionPolicy::Gpu: no GPU implementation for this operation in 0.1.0");
            }
            last = PolicyDecision{ExecutionPolicy::Gpu, "requested", 0.0, -1.0};
            return ExecutionPolicy::Gpu;
        }
        if (requested != ExecutionPolicy::Auto) {
            last = PolicyDecision{requested, "requested", 0.0, -1.0};
            return requested;
        }
        OperationProfile p = op;
        p.gpuKernelAvailable = gpuKernel && gpu.valid();
        last = choosePolicy(p, environment());
        return last.policy;
    }

    ComputeResult<ComputeBuffer> deviceBuffer(u64 bytes) {
        return pool->acquire(ComputeBufferDesc{bytes, ComputeMemoryUsage::DeviceLocal, ComputeBufferUsage::Default, 0, "ops"});
    }

    Status submit(ComputeCommandList& cmd, const char* name, u64 elements, u64 bytes) {
        ComputeEvent ev = queue.submit(cmd);
        profileSubmission(profiler, name, ev, ProfileTags{elements, bytes, gpu.backend(), std::nullopt});
        return ev.wait();
    }

    // 원소별 내장 커널 (출력이 마지막 Buffer) — 큰 입력은 여러 Dispatch
    Status gpuElementwise(BuiltinKernel k, std::span<const std::span<const f32>> inputs, std::span<f32> out, std::span<const std::byte> extra,
        const char* name, bool outputIsInput) {
        const u64 n = out.size();
        auto kernel = gpu.createBuiltinKernel(k);
        if (!kernel) {
            return std::unexpected(kernel.error());
        }
        std::vector<ComputeBuffer> bufs;
        for (usize i = 0; i < inputs.size(); ++i) {
            auto b = deviceBuffer(n * sizeof(f32));
            if (!b) {
                return std::unexpected(b.error());
            }
            bufs.push_back(std::move(*b));
        }
        if (!outputIsInput) {
            auto b = deviceBuffer(n * sizeof(f32));
            if (!b) {
                return std::unexpected(b.error());
            }
            bufs.push_back(std::move(*b));
        }
        ComputeCommandList cmd = gpu.createCommandList();
        for (usize i = 0; i < inputs.size(); ++i) {
            COMPUTORYTA_TRY(cmd.writeBuffer(bufs[i], 0, std::as_bytes(inputs[i])));
        }
        for (u64 base = 0; base < n; base += kLinearChunk) {
            const u64 cnt = std::min(kLinearChunk, n - base);
            std::vector<ComputeBufferView> views;
            for (auto& b : bufs) {
                views.push_back(b.view(base * sizeof(f32), cnt * sizeof(f32)));
            }
            std::vector<std::byte> consts = constantsOf(static_cast<u32>(cnt));
            consts.insert(consts.end(), extra.begin(), extra.end());
            COMPUTORYTA_TRY(cmd.dispatch(*kernel, views, consts, DispatchSize::linear(cnt, static_cast<u32>(kLinearGroup))));
        }
        COMPUTORYTA_TRY(cmd.readBuffer(bufs.back(), 0, std::as_writable_bytes(out)));
        return submit(cmd, name, n, n * sizeof(f32) * (inputs.size() + 1));
    }

    // 원소 n 개의 합 (장치 Buffer 위). 그룹당 부분합 → 호스트에서 결합
    ComputeResult<f32> gpuReduce(ComputeCommandList& cmd, const ComputeBuffer& data, u64 n, const char* name) {
        auto kernel = gpu.createBuiltinKernel(BuiltinKernel::ReduceSumF32);
        if (!kernel) {
            return std::unexpected(kernel.error());
        }
        const u64 groups = (n + kReducePerGroup - 1) / kReducePerGroup;
        auto partial = deviceBuffer(groups * sizeof(f32));
        if (!partial) {
            return std::unexpected(partial.error());
        }
        const u64 chunk = kReducePerGroup * kMaxGroupsPerDim;
        for (u64 base = 0, g = 0; base < n; base += chunk) {
            const u64 cnt = std::min(chunk, n - base);
            const u64 gc = (cnt + kReducePerGroup - 1) / kReducePerGroup;
            COMPUTORYTA_TRY(cmd.dispatch(*kernel, {data.view(base * sizeof(f32), cnt * sizeof(f32)), partial->view(g * sizeof(f32), gc * sizeof(f32))},
                constantsOf(static_cast<u32>(cnt)), DispatchSize{static_cast<u32>(gc), 1, 1}));
            g += gc;
        }
        std::vector<f32> host(static_cast<usize>(groups));
        COMPUTORYTA_TRY(cmd.readBuffer(*partial, 0, std::as_writable_bytes(std::span(host))));
        COMPUTORYTA_TRY(submit(cmd, name, n, n * sizeof(f32)));
        f32 s = 0.0f;
        for (f32 v : host) {
            s += v;
        }
        return s;
    }
};

ComputeOps::ComputeOps(CpuExecutor& executor) : m_impl(std::make_unique<Impl>()) { m_impl->executor = &executor; }

ComputeOps::ComputeOps(ComputeContext& context) : m_impl(std::make_unique<Impl>()) {
    m_impl->executor = &context.cpuExecutor();
    auto d = context.selectDevice(DeviceSelector{DevicePreference::Default, std::nullopt, false});
    if (d) {
        m_impl->attachGpu(*d);
    }
}

ComputeOps::ComputeOps(CpuExecutor& executor, ComputeDevice gpu) : m_impl(std::make_unique<Impl>()) {
    m_impl->executor = &executor;
    m_impl->attachGpu(std::move(gpu));
}

ComputeOps::~ComputeOps() = default;

bool ComputeOps::hasGpu() const noexcept { return m_impl->gpu.valid(); }
const ComputeDevice& ComputeOps::gpuDevice() const noexcept { return m_impl->gpu; }
PolicyEnvironment ComputeOps::environment() const { return m_impl->environment(); }
const PolicyDecision& ComputeOps::lastDecision() const noexcept { return m_impl->last; }
void ComputeOps::setProfiler(ComputeProfiler* profiler) noexcept { m_impl->profiler = profiler; }
void ComputeOps::setNumericMode(NumericMode mode) noexcept { m_impl->mode = mode; }

namespace {
Status checkSizes(const char* op, usize a, usize b, usize out) {
    if (a != b || a != out) {
        return makeError(ErrorCode::InvalidArgument, std::format("ops::{}: size mismatch", op));
    }
    return ok();
}
} // namespace

// ---------------------------------------------------------------------------------------------- add · mul
Status ComputeOps::add(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b, std::span<f32> out) {
    COMPUTORYTA_TRY(checkSizes("add", a.size(), b.size(), out.size()));
    auto p = m_impl->resolve(policy, OperationProfile{a.size(), 1.0, 12.0, 12.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    ScopedProfile prof(I.profiler, "ops.add", ProfileTags{a.size(), a.size() * 12, ComputeBackend::Cpu, activeSimdBackend()});
    switch (*p) {
    case ExecutionPolicy::Sequential:
        for (usize i = 0; i < a.size(); ++i) {
            out[i] = a[i] + b[i];
        }
        return ok();
    case ExecutionPolicy::Parallel:
        parallel_for_range(*I.executor, a.size(), [&](usize lo, usize hi) {
            for (usize i = lo; i < hi; ++i) {
                out[i] = a[i] + b[i];
            }
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Simd: return simd::add(a, b, out, I.simdOptions());
    case ExecutionPolicy::ParallelSimd:
        parallel_for_range(*I.executor, a.size(), [&](usize lo, usize hi) {
            (void)simd::add(a.subspan(lo, hi - lo), b.subspan(lo, hi - lo), out.subspan(lo, hi - lo), I.simdOptions());
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Gpu: {
        const std::span<const f32> in[] = {a, b};
        return I.gpuElementwise(BuiltinKernel::VectorAddF32, in, out, {}, "ops.add.gpu", false);
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::add: invalid policy");
    }
}

Status ComputeOps::mul(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b, std::span<f32> out) {
    COMPUTORYTA_TRY(checkSizes("mul", a.size(), b.size(), out.size()));
    auto p = m_impl->resolve(policy, OperationProfile{a.size(), 1.0, 12.0, 12.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    switch (*p) {
    case ExecutionPolicy::Sequential:
        for (usize i = 0; i < a.size(); ++i) {
            out[i] = a[i] * b[i];
        }
        return ok();
    case ExecutionPolicy::Parallel:
        parallel_for_range(*I.executor, a.size(), [&](usize lo, usize hi) {
            for (usize i = lo; i < hi; ++i) {
                out[i] = a[i] * b[i];
            }
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Simd: return simd::mul(a, b, out, I.simdOptions());
    case ExecutionPolicy::ParallelSimd:
        parallel_for_range(*I.executor, a.size(), [&](usize lo, usize hi) {
            (void)simd::mul(a.subspan(lo, hi - lo), b.subspan(lo, hi - lo), out.subspan(lo, hi - lo), I.simdOptions());
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Gpu: {
        const std::span<const f32> in[] = {a, b};
        return I.gpuElementwise(BuiltinKernel::VectorMulF32, in, out, {}, "ops.mul.gpu", false);
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::mul: invalid policy");
    }
}

Status ComputeOps::saxpy(ExecutionPolicy policy, f32 alpha, std::span<const f32> x, std::span<f32> y) {
    COMPUTORYTA_TRY(checkSizes("saxpy", x.size(), y.size(), y.size()));
    auto p = m_impl->resolve(policy, OperationProfile{x.size(), 2.0, 12.0, 12.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    switch (*p) {
    case ExecutionPolicy::Sequential:
        for (usize i = 0; i < x.size(); ++i) {
            y[i] = alpha * x[i] + y[i];
        }
        return ok();
    case ExecutionPolicy::Parallel:
        parallel_for_range(*I.executor, x.size(), [&](usize lo, usize hi) {
            for (usize i = lo; i < hi; ++i) {
                y[i] = alpha * x[i] + y[i];
            }
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Simd: return simd::axpy(alpha, x, y, I.simdOptions());
    case ExecutionPolicy::ParallelSimd:
        parallel_for_range(*I.executor, x.size(), [&](usize lo, usize hi) {
            (void)simd::axpy(alpha, x.subspan(lo, hi - lo), y.subspan(lo, hi - lo), I.simdOptions());
        }, floatPolicy());
        return ok();
    case ExecutionPolicy::Gpu: {
        const std::span<const f32> in[] = {x, std::span<const f32>(y)};
        const auto extra = constantsOf(alpha);
        return I.gpuElementwise(BuiltinKernel::SaxpyF32, in, y, extra, "ops.saxpy.gpu", true);
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::saxpy: invalid policy");
    }
}

// ---------------------------------------------------------------------------------------------- dot · sum
ComputeResult<f32> ComputeOps::dot(ExecutionPolicy policy, std::span<const f32> a, std::span<const f32> b) {
    COMPUTORYTA_TRY(checkSizes("dot", a.size(), b.size(), b.size()));
    auto p = m_impl->resolve(policy, OperationProfile{a.size(), 2.0, 8.0, 8.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    switch (*p) {
    case ExecutionPolicy::Sequential: {
        f32 s = 0.0f;
        for (usize i = 0; i < a.size(); ++i) {
            s += a[i] * b[i];
        }
        return s;
    }
    case ExecutionPolicy::Parallel:
        return parallel_reduce(*I.executor, a.size(), 0.0f, [&](usize lo, usize hi) {
            f32 s = 0.0f;
            for (usize i = lo; i < hi; ++i) {
                s += a[i] * b[i];
            }
            return s;
        }, std::plus<>{}, floatPolicy());
    case ExecutionPolicy::Simd: return simd::dot(a, b, I.simdOptions());
    case ExecutionPolicy::ParallelSimd:
        return parallel_reduce(*I.executor, a.size(), 0.0f, [&](usize lo, usize hi) {
            return simd::dot(a.subspan(lo, hi - lo), b.subspan(lo, hi - lo), I.simdOptions()).value_or(0.0f);
        }, std::plus<>{}, floatPolicy());
    case ExecutionPolicy::Gpu: {
        const u64 n = a.size();
        if (n == 0) {
            return 0.0f;
        }
        auto ba = I.deviceBuffer(n * 4);
        auto bb = I.deviceBuffer(n * 4);
        auto bp = I.deviceBuffer(n * 4);
        if (!ba || !bb || !bp) {
            return makeError(ErrorCode::OutOfMemory, "ops::dot: GPU buffer allocation failed");
        }
        auto mulK = I.gpu.createBuiltinKernel(BuiltinKernel::VectorMulF32);
        if (!mulK) {
            return std::unexpected(mulK.error());
        }
        ComputeCommandList cmd = I.gpu.createCommandList();
        COMPUTORYTA_TRY(cmd.writeBuffer(*ba, 0, std::as_bytes(a)));
        COMPUTORYTA_TRY(cmd.writeBuffer(*bb, 0, std::as_bytes(b)));
        for (u64 base = 0; base < n; base += kLinearChunk) {
            const u64 cnt = std::min(kLinearChunk, n - base);
            COMPUTORYTA_TRY(cmd.dispatch(*mulK, {ba->view(base * 4, cnt * 4), bb->view(base * 4, cnt * 4), bp->view(base * 4, cnt * 4)},
                constantsOf(static_cast<u32>(cnt)), DispatchSize::linear(cnt, static_cast<u32>(kLinearGroup))));
        }
        return I.gpuReduce(cmd, *bp, n, "ops.dot.gpu");
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::dot: invalid policy");
    }
}

ComputeResult<f32> ComputeOps::sum(ExecutionPolicy policy, std::span<const f32> a) {
    auto p = m_impl->resolve(policy, OperationProfile{a.size(), 1.0, 4.0, 4.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    switch (*p) {
    case ExecutionPolicy::Sequential: {
        f32 s = 0.0f;
        for (f32 v : a) {
            s += v;
        }
        return s;
    }
    case ExecutionPolicy::Parallel:
        return parallel_reduce(*I.executor, a.size(), 0.0f, [&](usize lo, usize hi) {
            f32 s = 0.0f;
            for (usize i = lo; i < hi; ++i) {
                s += a[i];
            }
            return s;
        }, std::plus<>{}, floatPolicy());
    case ExecutionPolicy::Simd: return simd::sum(a, I.simdOptions());
    case ExecutionPolicy::ParallelSimd:
        return parallel_reduce(*I.executor, a.size(), 0.0f,
            [&](usize lo, usize hi) { return simd::sum(a.subspan(lo, hi - lo), I.simdOptions()).value_or(0.0f); }, std::plus<>{}, floatPolicy());
    case ExecutionPolicy::Gpu: {
        if (a.empty()) {
            return 0.0f;
        }
        auto buf = I.deviceBuffer(a.size() * 4);
        if (!buf) {
            return std::unexpected(buf.error());
        }
        ComputeCommandList cmd = I.gpu.createCommandList();
        COMPUTORYTA_TRY(cmd.writeBuffer(*buf, 0, std::as_bytes(a)));
        return I.gpuReduce(cmd, *buf, a.size(), "ops.sum.gpu");
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::sum: invalid policy");
    }
}

// ---------------------------------------------------------------------------------------------- matmul
Status ComputeOps::matmul(ExecutionPolicy policy, u32 m, u32 n, u32 k, std::span<const f32> a, std::span<const f32> b, std::span<f32> c) {
    if (u64{m} * k != a.size() || u64{k} * n != b.size() || u64{m} * n != c.size()) {
        return makeError(ErrorCode::InvalidArgument, "ops::matmul: matrix sizes do not match spans");
    }
    if (m == 0 || n == 0 || k == 0) {
        return makeError(ErrorCode::InvalidArgument, "ops::matmul: zero dimension");
    }
    const u64 outElems = u64{m} * n;
    auto p = m_impl->resolve(policy,
        OperationProfile{outElems, 2.0 * k, 4.0 * (1.0 + 2.0 * k / std::max<f64>(1.0, std::min<f64>(m, n))),
            4.0 * (static_cast<f64>(a.size() + b.size()) / static_cast<f64>(outElems) + 1.0), DataLocation::Host, true, true},
        true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    // C 의 행 r: C[r,:] = Σ_k A[r,k] * B[k,:]  (k 순서로 비융합 누적 — 모든 CPU 정책이 비트 단위로 같다)
    auto rowScalar = [&](u32 r) {
        f32* crow = c.data() + usize{r} * n;
        std::fill(crow, crow + n, 0.0f);
        for (u32 kk = 0; kk < k; ++kk) {
            const f32 av = a[usize{r} * k + kk];
            const f32* brow = b.data() + usize{kk} * n;
            for (u32 j = 0; j < n; ++j) {
                crow[j] = av * brow[j] + crow[j];
            }
        }
    };
    const simd::SimdOptions so{std::nullopt, I.mode == NumericMode::Fast ? NumericMode::Fast : NumericMode::Default};
    auto rowSimd = [&](u32 r) {
        std::span<f32> crow = c.subspan(usize{r} * n, n);
        std::fill(crow.begin(), crow.end(), 0.0f);
        for (u32 kk = 0; kk < k; ++kk) {
            (void)simd::axpy(a[usize{r} * k + kk], b.subspan(usize{kk} * n, n), crow, so);
        }
    };
    PartitionPolicy rows;
    rows.minChunkSize = std::max<usize>(1, 4096 / std::max<u32>(1, n));
    rows.sequentialThreshold = 2;
    switch (*p) {
    case ExecutionPolicy::Sequential:
        for (u32 r = 0; r < m; ++r) {
            rowScalar(r);
        }
        return ok();
    case ExecutionPolicy::Simd:
        for (u32 r = 0; r < m; ++r) {
            rowSimd(r);
        }
        return ok();
    case ExecutionPolicy::Parallel:
        parallel_for(*I.executor, 0, m, [&](usize r) { rowScalar(static_cast<u32>(r)); }, rows);
        return ok();
    case ExecutionPolicy::ParallelSimd:
        parallel_for(*I.executor, 0, m, [&](usize r) { rowSimd(static_cast<u32>(r)); }, rows);
        return ok();
    case ExecutionPolicy::Gpu: {
        if ((n + 15) / 16 > kMaxGroupsPerDim || (m + 15) / 16 > kMaxGroupsPerDim) {
            return makeError(ErrorCode::OutOfRange, "ops::matmul: matrix too large for one GPU dispatch");
        }
        auto kernel = I.gpu.createBuiltinKernel(BuiltinKernel::MatMulF32);
        if (!kernel) {
            return std::unexpected(kernel.error());
        }
        auto ba = I.deviceBuffer(a.size() * 4);
        auto bb = I.deviceBuffer(b.size() * 4);
        auto bc = I.deviceBuffer(c.size() * 4);
        if (!ba || !bb || !bc) {
            return makeError(ErrorCode::OutOfMemory, "ops::matmul: GPU buffer allocation failed");
        }
        ComputeCommandList cmd = I.gpu.createCommandList();
        COMPUTORYTA_TRY(cmd.writeBuffer(*ba, 0, std::as_bytes(a)));
        COMPUTORYTA_TRY(cmd.writeBuffer(*bb, 0, std::as_bytes(b)));
        COMPUTORYTA_TRY(cmd.dispatch(*kernel, {ba->view(0, a.size() * 4), bb->view(0, b.size() * 4), bc->view(0, c.size() * 4)},
            constantsOf(m, n, k), DispatchSize{(n + 15) / 16, (m + 15) / 16, 1}));
        COMPUTORYTA_TRY(cmd.readBuffer(*bc, 0, std::as_writable_bytes(c)));
        return I.submit(cmd, "ops.matmul.gpu", outElems, (a.size() + b.size() + c.size()) * 4);
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::matmul: invalid policy");
    }
}

// ---------------------------------------------------------------------------------------------- conv3x3
Status ComputeOps::conv3x3(ExecutionPolicy policy, u32 width, u32 height, std::span<const f32> in, std::span<const f32, 9> kernel,
    std::span<f32> out) {
    const u64 px = u64{width} * height;
    if (width == 0 || height == 0 || in.size() != px || out.size() != px) {
        return makeError(ErrorCode::InvalidArgument, "ops::conv3x3: image size does not match spans");
    }
    if (in.data() == out.data()) {
        return makeError(ErrorCode::InvalidArgument, "ops::conv3x3: in-place convolution is not supported");
    }
    auto p = m_impl->resolve(policy, OperationProfile{px, 18.0, 8.0, 8.0, DataLocation::Host, true, true}, true);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    const u32 W = width;
    const u32 H = height;
    // 탭 순서 (dy, dx) 로 비융합 누적 — 스칼라 · SIMD 결과가 같다
    auto pixel = [&](u32 x, u32 y) {
        f32 acc = 0.0f;
        for (i32 dy = -1; dy <= 1; ++dy) {
            const u32 yy = static_cast<u32>(std::clamp<i64>(i64{y} + dy, 0, i64{H} - 1));
            for (i32 dx = -1; dx <= 1; ++dx) {
                const u32 xx = static_cast<u32>(std::clamp<i64>(i64{x} + dx, 0, i64{W} - 1));
                acc = in[usize{yy} * W + xx] * kernel[static_cast<usize>((dy + 1) * 3 + (dx + 1))] + acc;
            }
        }
        out[usize{y} * W + x] = acc;
    };
    auto rowScalar = [&](u32 y) {
        for (u32 x = 0; x < W; ++x) {
            pixel(x, y);
        }
    };
    const simd::SimdOptions so{std::nullopt, NumericMode::Default};
    auto rowSimd = [&](u32 y) {
        if (W < 3) {
            rowScalar(y);
            return;
        }
        // 안쪽 x ∈ [1, W-2]: 9 탭을 행 단위 axpy 로
        std::span<f32> orow = out.subspan(usize{y} * W + 1, W - 2);
        std::fill(orow.begin(), orow.end(), 0.0f);
        for (i32 dy = -1; dy <= 1; ++dy) {
            const u32 yy = static_cast<u32>(std::clamp<i64>(i64{y} + dy, 0, i64{H} - 1));
            for (i32 dx = -1; dx <= 1; ++dx) {
                (void)simd::axpy(kernel[static_cast<usize>((dy + 1) * 3 + (dx + 1))],
                    in.subspan(static_cast<usize>(i64{yy} * W + 1 + dx), W - 2), orow, so);
            }
        }
        pixel(0, y);
        pixel(W - 1, y);
    };
    switch (*p) {
    case ExecutionPolicy::Sequential:
        for (u32 y = 0; y < H; ++y) {
            rowScalar(y);
        }
        return ok();
    case ExecutionPolicy::Simd:
        for (u32 y = 0; y < H; ++y) {
            rowSimd(y);
        }
        return ok();
    case ExecutionPolicy::Parallel:
    case ExecutionPolicy::ParallelSimd: {
        PartitionPolicy rows;
        rows.minChunkSize = std::max<usize>(1, 8192 / W);
        rows.sequentialThreshold = 2;
        const bool useSimd = *p == ExecutionPolicy::ParallelSimd;
        parallel_for(*I.executor, 0, H, [&](usize y) { useSimd ? rowSimd(static_cast<u32>(y)) : rowScalar(static_cast<u32>(y)); }, rows);
        return ok();
    }
    case ExecutionPolicy::Gpu: {
        auto k = I.gpu.createBuiltinKernel(BuiltinKernel::Conv3x3F32);
        if (!k) {
            return std::unexpected(k.error());
        }
        auto bi = I.deviceBuffer(px * 4);
        auto bk = I.deviceBuffer(9 * 4);
        auto bo = I.deviceBuffer(px * 4);
        if (!bi || !bk || !bo) {
            return makeError(ErrorCode::OutOfMemory, "ops::conv3x3: GPU buffer allocation failed");
        }
        ComputeCommandList cmd = I.gpu.createCommandList();
        COMPUTORYTA_TRY(cmd.writeBuffer(*bi, 0, std::as_bytes(in)));
        COMPUTORYTA_TRY(cmd.writeBuffer(*bk, 0, std::as_bytes(std::span<const f32>(kernel))));
        COMPUTORYTA_TRY(cmd.dispatch(*k, {bi->view(0, px * 4), bk->view(0, 36), bo->view(0, px * 4)}, constantsOf(W, H),
            DispatchSize{(W + 15) / 16, (H + 15) / 16, 1}));
        COMPUTORYTA_TRY(cmd.readBuffer(*bo, 0, std::as_writable_bytes(out)));
        return I.submit(cmd, "ops.conv3x3.gpu", px, px * 8);
    }
    default: return makeError(ErrorCode::InvalidArgument, "ops::conv3x3: invalid policy");
    }
}

// ---------------------------------------------------------------------------------------------- prefix sum
Status ComputeOps::prefixSum(ExecutionPolicy policy, std::span<const f32> in, std::span<f32> out) {
    if (in.size() != out.size()) {
        return makeError(ErrorCode::InvalidArgument, "ops::prefixSum: size mismatch");
    }
    auto p = m_impl->resolve(policy, OperationProfile{in.size(), 1.0, 8.0, 8.0, DataLocation::Host, false, false}, false);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto& I = *m_impl;
    switch (*p) {
    case ExecutionPolicy::Sequential:
    case ExecutionPolicy::Simd: { // 스캔은 순차 의존 — SIMD 전용 경로 없음 (0.1.0)
        f32 s = 0.0f;
        for (usize i = 0; i < in.size(); ++i) {
            s += in[i];
            out[i] = s;
        }
        return ok();
    }
    case ExecutionPolicy::Parallel:
    case ExecutionPolicy::ParallelSimd:
        return parallel_scan(*I.executor, in, out, 0.0f, std::plus<>{}, ScanType::Inclusive, floatPolicy());
    default: return makeError(ErrorCode::InvalidArgument, "ops::prefixSum: invalid policy");
    }
}

COMPUTORYTA_NAMESPACE_END
