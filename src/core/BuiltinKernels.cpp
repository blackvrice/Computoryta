// 내장 커널의 CPU 구현 — GPU 셰이더 (src/backends/d3d12/shaders/*.hlsl) 와 같은 의미 · 같은 상수 배치.
#include <algorithm>
#include <cstring>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

namespace {
constexpr u32 kLinearGroup = 256;
constexpr u32 kTile = 16;
constexpr u32 kReducePerGroup = 512;

u64 linearEnd(u64 groupEnd, u32 n) { return std::min<u64>(groupEnd * kLinearGroup, n); }
} // namespace

ComputeKernelDesc builtinCpuKernelDesc(BuiltinKernel kernel) {
    ComputeKernelDesc d;
    d.name = std::string(toString(kernel));
    switch (kernel) {
    case BuiltinKernel::FillU32:
        d.bufferCount = 1;
        d.constantBytes = 8;
        d.workgroupSize = {kLinearGroup, 1, 1};
        d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto out = a.buffers[0].as<u32>();
            const u32 n = std::min<u32>(a.constant<u32>(0), static_cast<u32>(out.size()));
            const u32 v = a.constant<u32>(4);
            for (u64 i = g0 * kLinearGroup; i < linearEnd(g1, n); ++i) {
                out[i] = v;
            }
        };
        break;
    case BuiltinKernel::VectorAddF32:
    case BuiltinKernel::VectorMulF32: {
        const bool isAdd = kernel == BuiltinKernel::VectorAddF32;
        d.bufferCount = 3;
        d.constantBytes = 4;
        d.workgroupSize = {kLinearGroup, 1, 1};
        d.cpuFunction = [isAdd](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto x = a.buffers[0].as<const f32>();
            auto y = a.buffers[1].as<const f32>();
            auto out = a.buffers[2].as<f32>();
            const u32 n = static_cast<u32>(std::min<usize>({a.constant<u32>(0), x.size(), y.size(), out.size()}));
            const u64 end = linearEnd(g1, n);
            for (u64 i = g0 * kLinearGroup; i < end; ++i) {
                out[i] = isAdd ? x[i] + y[i] : x[i] * y[i];
            }
        };
        break;
    }
    case BuiltinKernel::SaxpyF32:
        d.bufferCount = 2;
        d.constantBytes = 8;
        d.workgroupSize = {kLinearGroup, 1, 1};
        d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto x = a.buffers[0].as<const f32>();
            auto y = a.buffers[1].as<f32>();
            const u32 n = static_cast<u32>(std::min<usize>({a.constant<u32>(0), x.size(), y.size()}));
            const f32 alpha = a.constant<f32>(4);
            for (u64 i = g0 * kLinearGroup; i < linearEnd(g1, n); ++i) {
                y[i] = alpha * x[i] + y[i];
            }
        };
        break;
    case BuiltinKernel::MatMulF32:
        d.bufferCount = 3;
        d.constantBytes = 12;
        d.workgroupSize = {kTile, kTile, 1};
        d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto A = a.buffers[0].as<const f32>();
            auto B = a.buffers[1].as<const f32>();
            auto C = a.buffers[2].as<f32>();
            const u32 M = a.constant<u32>(0);
            const u32 N = a.constant<u32>(4);
            const u32 K = a.constant<u32>(8);
            if (u64{M} * K > A.size() || u64{K} * N > B.size() || u64{M} * N > C.size()) {
                return; // 범위 밖 접근 방지 (GPU 셰이더도 경계 검사만 한다)
            }
            for (u64 g = g0; g < g1; ++g) {
                const auto id = a.groupId(g);
                const u32 r0 = id[1] * kTile;
                const u32 c0 = id[0] * kTile;
                for (u32 r = r0; r < std::min(M, r0 + kTile); ++r) {
                    for (u32 c = c0; c < std::min(N, c0 + kTile); ++c) {
                        f32 acc = 0.0f;
                        for (u32 k = 0; k < K; ++k) {
                            acc += A[usize{r} * K + k] * B[usize{k} * N + c];
                        }
                        C[usize{r} * N + c] = acc;
                    }
                }
            }
        };
        break;
    case BuiltinKernel::ReduceSumF32:
        d.bufferCount = 2;
        d.constantBytes = 4;
        d.workgroupSize = {kLinearGroup, 1, 1};
        d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto in = a.buffers[0].as<const f32>();
            auto out = a.buffers[1].as<f32>();
            const u32 n = static_cast<u32>(std::min<usize>(a.constant<u32>(0), in.size()));
            for (u64 g = g0; g < g1 && g < out.size(); ++g) {
                const u64 b = g * kReducePerGroup;
                const u64 e = std::min<u64>(b + kReducePerGroup, n);
                f32 s = 0.0f;
                for (u64 i = b; i < e; ++i) {
                    s += in[i];
                }
                out[g] = s;
            }
        };
        break;
    case BuiltinKernel::Conv3x3F32:
        d.bufferCount = 3;
        d.constantBytes = 8;
        d.workgroupSize = {kTile, kTile, 1};
        d.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
            auto in = a.buffers[0].as<const f32>();
            auto k = a.buffers[1].as<const f32>();
            auto out = a.buffers[2].as<f32>();
            const u32 W = a.constant<u32>(0);
            const u32 H = a.constant<u32>(4);
            if (W == 0 || H == 0 || u64{W} * H > in.size() || u64{W} * H > out.size() || k.size() < 9) {
                return;
            }
            for (u64 g = g0; g < g1; ++g) {
                const auto id = a.groupId(g);
                for (u32 y = id[1] * kTile; y < std::min(H, id[1] * kTile + kTile); ++y) {
                    for (u32 x = id[0] * kTile; x < std::min(W, id[0] * kTile + kTile); ++x) {
                        f32 acc = 0.0f;
                        for (i32 dy = -1; dy <= 1; ++dy) {
                            const u32 yy = static_cast<u32>(std::clamp<i64>(i64{y} + dy, 0, i64{H} - 1));
                            for (i32 dx = -1; dx <= 1; ++dx) {
                                const u32 xx = static_cast<u32>(std::clamp<i64>(i64{x} + dx, 0, i64{W} - 1));
                                acc += in[usize{yy} * W + xx] * k[static_cast<usize>((dy + 1) * 3 + (dx + 1))];
                            }
                        }
                        out[usize{y} * W + x] = acc;
                    }
                }
            }
        };
        break;
    }
    return d;
}

} // namespace detail
COMPUTORYTA_NAMESPACE_END
