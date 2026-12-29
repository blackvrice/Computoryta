#pragma once
// 고수준 배치 벡터/수치 연산 헬퍼 (Ops 모듈, v0.2.0).
//
// - BLAS L1 스타일 연산(SAXPY, Dot, MinMax, L2 Norm, Normalize)을 span 기반으로 제공한다.

#include <algorithm>
#include <cmath>
#include <span>

#include <computoryta/core/Error.hpp>
#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

struct MinMaxResult {
    f32 minValue = 0.0f;
    f32 maxValue = 0.0f;
    usize minIndex = 0;
    usize maxIndex = 0;
};

// out[i] = alpha * x[i] + y[i]
[[nodiscard]] inline Status batchSaxpy(f32 alpha, std::span<const f32> x, std::span<const f32> y,
                                       std::span<f32> out) noexcept {
    if (x.size() != y.size() || x.size() != out.size()) {
        return makeError(ErrorCode::InvalidArgument, "batchSaxpy: span sizes must match");
    }
    for (usize i = 0; i < x.size(); ++i) {
        out[i] = alpha * x[i] + y[i];
    }
    return ok();
}

// 내적 (f64 누적 정밀도 유지)
[[nodiscard]] inline ComputeResult<f64> batchDot(std::span<const f32> a, std::span<const f32> b) noexcept {
    if (a.size() != b.size()) {
        return makeError(ErrorCode::InvalidArgument, "batchDot: span sizes must match");
    }
    f64 sum = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        sum += static_cast<f64>(a[i]) * static_cast<f64>(b[i]);
    }
    return sum;
}

[[nodiscard]] inline ComputeResult<MinMaxResult> batchReduceMinMax(std::span<const f32> data) noexcept {
    if (data.empty()) {
        return makeError(ErrorCode::InvalidArgument, "batchReduceMinMax: empty span");
    }
    MinMaxResult r{data[0], data[0], 0u, 0u};
    for (usize i = 1; i < data.size(); ++i) {
        if (data[i] < r.minValue) {
            r.minValue = data[i];
            r.minIndex = i;
        }
        if (data[i] > r.maxValue) {
            r.maxValue = data[i];
            r.maxIndex = i;
        }
    }
    return r;
}

// L2 정규화: out[i] = data[i] / ||data||_2
[[nodiscard]] inline ComputeResult<f64> batchNormalize(std::span<const f32> data, std::span<f32> out) noexcept {
    if (data.size() != out.size() || data.empty()) {
        return makeError(ErrorCode::InvalidArgument, "batchNormalize: invalid span sizes");
    }
    f64 sq = 0.0;
    for (f32 v : data) sq += static_cast<f64>(v) * static_cast<f64>(v);
    const f64 norm = std::sqrt(sq);
    if (norm <= 0.0) {
        std::fill(out.begin(), out.end(), 0.0f);
        return 0.0;
    }
    const f32 inv = static_cast<f32>(1.0 / norm);
    for (usize i = 0; i < data.size(); ++i) out[i] = data[i] * inv;
    return norm;
}

COMPUTORYTA_NAMESPACE_END
