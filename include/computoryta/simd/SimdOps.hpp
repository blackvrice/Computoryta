#pragma once
// SIMD 벡터 연산 (simd). 런타임에 선택된 백엔드 (activeSimdBackend) 로 실행한다.
//
//   COMPUTORYTA_TRY(simd::add(a, b, out));
//   ComputeResult<float> d = simd::dot(a, b);
//   simd::SimdOptions strict{.mode = NumericMode::Strict};
//   float s = *simd::sum(a, strict);                    // 스칼라와 같은 순서로 누적
//   simd::SimdOptions forced{.backend = SimdBackend::Scalar};  // 이 호출만 다른 백엔드 (지원해야 함)
//
// 정렬: 정렬되지 않은 포인터도 된다. 모든 포인터가 벡터 폭에 정렬되면 aligned load/store 경로를 쓴다.
// 꼬리 원소 (n % 폭) 는 같은 벡터 명령으로 처리한다 (임시 레지스터 폭 버퍼) — 꼬리만 다른 결과가 나오지 않는다.
// 크기 불일치 · 빈 입력 (min/max) 은 InvalidArgument. 출력이 입력과 같은 메모리여도 된다 (완전히 겹칠 때만).
//
// 수치 모드 (docs/NUMERICS.md)
//   - 원소별 연산 (add · sub · mul · div · min · max · clamp · abs · sqrt · scale · axpy · transform · 변환) 은
//     Strict · Default 에서 스칼라 참조와 비트 단위로 같다. Fast 는 axpy · transform 에 FMA 축약을 허용한다.
//   - fma 는 정의상 융합 연산이다. FMA 하드웨어가 없는 백엔드는 Default/Fast 에서 mul+add (1 ulp 이내 차이),
//     Strict 에서 스칼라 std::fma 로 실행한다.
//   - 축약 (sum · dot) 은 Strict 에서 순차 누적 (스칼라와 같음), Default/Fast 에서 레인별 부분합 (순서가 달라
//     상대 오차 범위 안에서 차이). NaN 이 섞인 min/max 축약의 결과는 순서에 따라 다를 수 있다.
//   - min(a, b) = a < b ? a : b, max(a, b) = a > b ? a : b (x86 minps/maxps 의미, 모든 백엔드 동일).
//   - f32→i32 변환: NaN → 0, 범위 밖은 포화 (INT32_MIN/MAX). round = 가장 가까운 짝수, 아니면 0 방향 절삭.
// 스레드 안전: 모든 함수는 재진입 가능 (전역 상태는 백엔드 선택뿐).

#include <optional>
#include <span>

#include <computoryta/core/Error.hpp>
#include <computoryta/simd/SimdFeatures.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

enum class NumericMode : u32 {
    Strict = 0,
    Default = 1,
    Fast = 2,
};

enum class CompareOp : u32 { Less = 0, LessEqual = 1, Greater = 2, GreaterEqual = 3, Equal = 4, NotEqual = 5 };

namespace simd {

struct SimdOptions {
    std::optional<SimdBackend> backend; // 없으면 activeSimdBackend()
    NumericMode mode = NumericMode::Default;
};

Status add(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status sub(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status mul(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status div(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status min(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status max(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});
Status clamp(std::span<const f32> a, f32 lo, f32 hi, std::span<f32> out, const SimdOptions& o = {});
Status abs(std::span<const f32> a, std::span<f32> out, const SimdOptions& o = {});
Status sqrt(std::span<const f32> a, std::span<f32> out, const SimdOptions& o = {});
Status scale(std::span<const f32> a, f32 s, std::span<f32> out, const SimdOptions& o = {});
// out = a * b + c
Status fma(std::span<const f32> a, std::span<const f32> b, std::span<const f32> c, std::span<f32> out, const SimdOptions& o = {});
// y = alpha * x + y
Status axpy(f32 alpha, std::span<const f32> x, std::span<f32> y, const SimdOptions& o = {});

ComputeResult<f32> dot(std::span<const f32> a, std::span<const f32> b, const SimdOptions& o = {});
ComputeResult<f32> sum(std::span<const f32> a, const SimdOptions& o = {});
ComputeResult<f32> minValue(std::span<const f32> a, const SimdOptions& o = {});
ComputeResult<f32> maxValue(std::span<const f32> a, const SimdOptions& o = {});

// mask[i] = (a[i] op b[i]) ? 0xFFFFFFFF : 0
Status compare(std::span<const f32> a, std::span<const f32> b, CompareOp op, std::span<u32> mask, const SimdOptions& o = {});
// out[i] = mask[i] != 0 ? a[i] : b[i]   (mask 는 compare 의 결과처럼 0 또는 0xFFFFFFFF)
Status select(std::span<const u32> mask, std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o = {});

// 4x4 열 우선 (column-major) 행렬로 vec4 배열 변환: out[i] = M * in[i]. in · out 은 4의 배수 길이.
Status transform4(std::span<const f32, 16> matrix, std::span<const f32> in, std::span<f32> out, const SimdOptions& o = {});

Status copy(std::span<const std::byte> src, std::span<std::byte> dst, const SimdOptions& o = {});

Status convertI32ToF32(std::span<const i32> in, std::span<f32> out, const SimdOptions& o = {});
Status convertF32ToI32(std::span<const f32> in, std::span<i32> out, bool roundNearest, const SimdOptions& o = {});
Status convertF32ToF16(std::span<const f32> in, std::span<u16> out, const SimdOptions& o = {}); // 가장 가까운 짝수 반올림
Status convertF16ToF32(std::span<const u16> in, std::span<f32> out, const SimdOptions& o = {});
// out = in * scale (예: scale = 1/255 로 이미지 정규화)
Status convertU8ToF32(std::span<const u8> in, std::span<f32> out, f32 scale, const SimdOptions& o = {});

} // namespace simd

COMPUTORYTA_NAMESPACE_END
