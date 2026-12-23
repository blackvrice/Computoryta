#pragma once
// 연산 커널 (kernel).
//
// CPU 커널과 GPU 커널은 따로 구현한다 (CPU 함수를 GPU 코드로 자동 변환하지 않는다). 호출 인터페이스
// (ComputeCommandList::dispatch) 는 같다 — 같은 desc 에 두 구현을 함께 넣으면 어느 장치에서도 실행된다.
//
//   ComputeKernelDesc desc;
//   desc.name = "scale";
//   desc.bufferCount = 1;
//   desc.constantBytes = sizeof(float) + sizeof(u32);
//   desc.workgroupSize = {64, 1, 1};
//   desc.cpuFunction = [](const CpuKernelArgs& a, u64 g0, u64 g1) {
//       auto data = a.buffers[0].as<float>();
//       const float k = a.constant<float>(0);
//       const u32 n = a.constant<u32>(4);
//       for (u64 i = g0 * 64; i < std::min<u64>(g1 * 64, n); ++i) data[i] *= k;
//   };
//   desc.shaderFormat = ShaderFormat::Dxil;            // GPU (D3D12) 구현: 사전 컴파일된 DXIL
//   desc.shaderCode = std::as_bytes(std::span(scaleDxil));
//   auto kernel = device.createKernel(desc);
//
// GPU 바인딩 규약은 docs/ARCHITECTURE.md 6장 (D3D12: Buffer i = u<i>, 상수 = b0 root constants).
// 스레드 안전: ComputeKernel 은 불변 · 참조 계수 핸들이다. 여러 스레드 · 큐에서 동시에 써도 된다.

#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

namespace detail {
struct KernelImpl;
}

enum class ShaderFormat : u32 {
    None = 0,
    Dxil = 1,         // D3D12 (Shader Model 6.x) — 사전 컴파일
    Dxbc = 2,         // D3D12 (Shader Model 5.1) — 사전 컴파일
    SpirV = 3,        // Vulkan (0.2.0 계획)
    MetalLibrary = 4, // Metal .metallib (0.2.0 계획)
    Hlsl = 5,         // HLSL 소스 — 선택 기능: 런타임 컴파일 (Windows d3dcompiler_47, cs_5_1)
};

[[nodiscard]] constexpr std::string_view toString(ShaderFormat f) noexcept {
    switch (f) {
    case ShaderFormat::None: return "None";
    case ShaderFormat::Dxil: return "DXIL";
    case ShaderFormat::Dxbc: return "DXBC";
    case ShaderFormat::SpirV: return "SPIR-V";
    case ShaderFormat::MetalLibrary: return "MetalLib";
    case ShaderFormat::Hlsl: return "HLSL";
    }
    return "Unknown";
}

// CPU 커널에 넘어가는 Buffer (호스트 포인터).
struct CpuBufferBinding {
    std::byte* data = nullptr;
    u64 sizeBytes = 0;

    template <class T>
    [[nodiscard]] std::span<T> as() const noexcept {
        return {reinterpret_cast<T*>(data), static_cast<usize>(sizeBytes / sizeof(T))};
    }
};

struct CpuKernelArgs {
    std::span<const CpuBufferBinding> buffers;
    std::span<const std::byte> constants;
    std::array<u32, 3> groupCount{1, 1, 1};
    std::array<u32, 3> workgroupSize{1, 1, 1};

    // constants 의 byteOffset 위치 값 (memcpy — 정렬 무관). 범위를 넘으면 T{}.
    template <class T>
    [[nodiscard]] T constant(usize byteOffset) const noexcept {
        T v{};
        if (byteOffset + sizeof(T) <= constants.size()) {
            std::memcpy(&v, constants.data() + byteOffset, sizeof(T));
        }
        return v;
    }
    // 선형 그룹 번호 → (x, y, z)
    [[nodiscard]] std::array<u32, 3> groupId(u64 linear) const noexcept {
        const u64 x = groupCount[0];
        const u64 xy = x * groupCount[1];
        return {static_cast<u32>(linear % x), static_cast<u32>((linear % xy) / x), static_cast<u32>(linear / xy)};
    }
};

// [groupBegin, groupEnd) 의 선형 그룹을 처리한다. 여러 작업자가 서로 다른 구간을 동시에 호출한다.
// 예외를 던지지 않는다 (던지면 제출이 Internal 오류로 실패한다).
using CpuKernelFunction = std::function<void(const CpuKernelArgs& args, u64 groupBegin, u64 groupEnd)>;

struct ComputeKernelDesc {
    std::string name;
    u32 bufferCount = 0;    // 바인딩할 Buffer 수 (dispatch 에서 정확히 이만큼)
    u32 constantBytes = 0;  // 상수 바이트 수 (4의 배수)
    std::array<u32, 3> workgroupSize{64, 1, 1}; // GPU 셰이더의 numthreads 와 같아야 한다

    CpuKernelFunction cpuFunction;               // CPU 장치용 (없으면 CPU 장치에서 Unsupported)

    ShaderFormat shaderFormat = ShaderFormat::None; // GPU 장치용
    std::span<const std::byte> shaderCode;          // createKernel 안에서 복사된다
    std::string entryPoint = "main";                // Hlsl 런타임 컴파일 때만 사용
};

// SDK 가 CPU · GPU 구현을 모두 제공하는 내장 커널. 상수 배치는 각 항목의 주석 (리틀 엔디언 u32/f32).
enum class BuiltinKernel : u32 {
    FillU32 = 0,      // b0[n u32] ← value            consts {u32 n, u32 value}                       group 256
    VectorAddF32 = 1, // b2 = b0 + b1                  consts {u32 n}                                  group 256
    VectorMulF32 = 2, // b2 = b0 * b1                  consts {u32 n}                                  group 256
    SaxpyF32 = 3,     // b1 = a * b0 + b1              consts {u32 n, f32 a}                           group 256
    MatMulF32 = 4,    // b2[MxN] = b0[MxK] * b1[KxN]   consts {u32 M, u32 N, u32 K}  dispatch (ceil(N/16), ceil(M/16))  group 16x16
    ReduceSumF32 = 5, // b1[g] = sum(b0[g*512..])      consts {u32 n}  그룹당 512 원소 → 부분합 1개              group 256
    Conv3x3F32 = 6,   // b2 = conv(b0[HxW], b1[9])     consts {u32 W, u32 H}  dispatch (ceil(W/16), ceil(H/16)), 가장자리 clamp  group 16x16
};
inline constexpr u32 kBuiltinKernelCount = 7;

[[nodiscard]] constexpr std::string_view toString(BuiltinKernel k) noexcept {
    switch (k) {
    case BuiltinKernel::FillU32: return "fill_u32";
    case BuiltinKernel::VectorAddF32: return "vector_add_f32";
    case BuiltinKernel::VectorMulF32: return "vector_mul_f32";
    case BuiltinKernel::SaxpyF32: return "saxpy_f32";
    case BuiltinKernel::MatMulF32: return "matmul_f32";
    case BuiltinKernel::ReduceSumF32: return "reduce_sum_f32";
    case BuiltinKernel::Conv3x3F32: return "conv3x3_f32";
    }
    return "unknown";
}

class ComputeKernel {
public:
    ComputeKernel() = default;
    explicit ComputeKernel(std::shared_ptr<detail::KernelImpl> impl) noexcept : m_impl(std::move(impl)) {}

    [[nodiscard]] bool valid() const noexcept { return m_impl != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] const std::string& name() const noexcept;
    [[nodiscard]] u32 bufferCount() const noexcept;
    [[nodiscard]] u32 constantBytes() const noexcept;
    [[nodiscard]] std::array<u32, 3> workgroupSize() const noexcept;
    [[nodiscard]] ShaderFormat shaderFormat() const noexcept;

    [[nodiscard]] const std::shared_ptr<detail::KernelImpl>& impl() const noexcept { return m_impl; }

private:
    std::shared_ptr<detail::KernelImpl> m_impl;
};

COMPUTORYTA_NAMESPACE_END
