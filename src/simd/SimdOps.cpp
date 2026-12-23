// 공개 SIMD 연산 — 크기 검증 · 수치 모드 · 백엔드 테이블 호출
#include <cmath>
#include <format>

#include <computoryta/simd/SimdOps.hpp>

#include "SimdTable.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
const SimdKernelTable* resolveTable(const SimdBackend* requested, Status* error);
}

namespace simd {
namespace {
using simd_detail::SimdKernelTable;

ComputeResult<const SimdKernelTable*> table(const SimdOptions& o) {
    Status err;
    const SimdBackend* req = o.backend ? &*o.backend : nullptr;
    const SimdKernelTable* t = simd_detail::resolveTable(req, &err);
    if (t == nullptr) {
        if (!err) {
            return std::unexpected(err.error());
        }
        return makeError(ErrorCode::Unsupported, "no SIMD kernel table available");
    }
    return t;
}

Status sameSize(const char* op, usize a, usize b) {
    if (a != b) {
        return makeError(ErrorCode::InvalidArgument, std::format("simd::{}: size mismatch ({} vs {})", op, a, b));
    }
    return ok();
}

// 출력이 입력과 부분적으로 겹치면 (완전히 같은 위치가 아니면) 거부 — 벡터 순서에 따라 결과가 달라진다
template <class A, class B>
Status noPartialOverlap(const char* op, std::span<A> in, std::span<B> out) {
    const auto* ib = reinterpret_cast<const std::byte*>(in.data());
    const auto* ie = ib + in.size_bytes();
    const auto* ob = reinterpret_cast<const std::byte*>(out.data());
    const auto* oe = ob + out.size_bytes();
    if (ib == ob || in.empty() || out.empty()) {
        return ok();
    }
    if (ib < oe && ob < ie) {
        return makeError(ErrorCode::InvalidArgument, std::format("simd::{}: input and output partially overlap", op));
    }
    return ok();
}

using BinFn = void (*)(const f32*, const f32*, f32*, usize);

Status binary(const char* name, std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o,
    BinFn SimdKernelTable::*fn) {
    COMPUTORYTA_TRY(sameSize(name, a.size(), b.size()));
    COMPUTORYTA_TRY(sameSize(name, a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap(name, a, out));
    COMPUTORYTA_TRY(noPartialOverlap(name, b, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    ((*t)->*fn)(a.data(), b.data(), out.data(), a.size());
    return ok();
}
} // namespace

Status add(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("add", a, b, out, o, &SimdKernelTable::add);
}
Status sub(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("sub", a, b, out, o, &SimdKernelTable::sub);
}
Status mul(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("mul", a, b, out, o, &SimdKernelTable::mul);
}
Status div(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("div", a, b, out, o, &SimdKernelTable::div);
}
Status min(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("min", a, b, out, o, &SimdKernelTable::min);
}
Status max(std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    return binary("max", a, b, out, o, &SimdKernelTable::max);
}

Status clamp(std::span<const f32> a, f32 lo, f32 hi, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("clamp", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("clamp", a, out));
    if (!(lo <= hi)) {
        return makeError(ErrorCode::InvalidArgument, "simd::clamp: lo must be <= hi (and not NaN)");
    }
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->clamp(a.data(), lo, hi, out.data(), a.size());
    return ok();
}

Status abs(std::span<const f32> a, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("abs", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("abs", a, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->abs(a.data(), out.data(), a.size());
    return ok();
}

Status sqrt(std::span<const f32> a, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("sqrt", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("sqrt", a, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->sqrt(a.data(), out.data(), a.size());
    return ok();
}

Status scale(std::span<const f32> a, f32 s, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("scale", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("scale", a, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->scale(a.data(), s, out.data(), a.size());
    return ok();
}

Status fma(std::span<const f32> a, std::span<const f32> b, std::span<const f32> c, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("fma", a.size(), b.size()));
    COMPUTORYTA_TRY(sameSize("fma", a.size(), c.size()));
    COMPUTORYTA_TRY(sameSize("fma", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("fma", a, out));
    COMPUTORYTA_TRY(noPartialOverlap("fma", b, out));
    COMPUTORYTA_TRY(noPartialOverlap("fma", c, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    if ((*t)->hasFusedFma) {
        (*t)->fma(a.data(), b.data(), c.data(), out.data(), a.size());
    } else if (o.mode == NumericMode::Strict) {
        simd_detail::scalarTable()->fma(a.data(), b.data(), c.data(), out.data(), a.size()); // std::fma (정확한 융합)
    } else {
        (*t)->mulAdd(a.data(), b.data(), c.data(), out.data(), a.size());
    }
    return ok();
}

Status axpy(f32 alpha, std::span<const f32> x, std::span<f32> y, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("axpy", x.size(), y.size()));
    COMPUTORYTA_TRY(noPartialOverlap("axpy", x, y));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->axpy(alpha, x.data(), y.data(), x.size(), o.mode == NumericMode::Fast);
    return ok();
}

ComputeResult<f32> dot(std::span<const f32> a, std::span<const f32> b, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("dot", a.size(), b.size()));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    if (o.mode == NumericMode::Strict) {
        f32 s = 0.0f; // 순차 누적 (스칼라 참조와 같은 순서)
        for (usize i = 0; i < a.size(); ++i) {
            s += a[i] * b[i];
        }
        return s;
    }
    return (*t)->dot(a.data(), b.data(), a.size(), o.mode == NumericMode::Fast);
}

ComputeResult<f32> sum(std::span<const f32> a, const SimdOptions& o) {
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    if (o.mode == NumericMode::Strict) {
        f32 s = 0.0f;
        for (f32 v : a) {
            s += v;
        }
        return s;
    }
    return (*t)->sum(a.data(), a.size());
}

ComputeResult<f32> minValue(std::span<const f32> a, const SimdOptions& o) {
    if (a.empty()) {
        return makeError(ErrorCode::InvalidArgument, "simd::minValue: empty input");
    }
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    return (*t)->minValue(a.data(), a.size());
}

ComputeResult<f32> maxValue(std::span<const f32> a, const SimdOptions& o) {
    if (a.empty()) {
        return makeError(ErrorCode::InvalidArgument, "simd::maxValue: empty input");
    }
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    return (*t)->maxValue(a.data(), a.size());
}

Status compare(std::span<const f32> a, std::span<const f32> b, CompareOp op, std::span<u32> mask, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("compare", a.size(), b.size()));
    COMPUTORYTA_TRY(sameSize("compare", a.size(), mask.size()));
    if (static_cast<u32>(op) > static_cast<u32>(CompareOp::NotEqual)) {
        return makeError(ErrorCode::InvalidArgument, "simd::compare: invalid CompareOp");
    }
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->compare(a.data(), b.data(), static_cast<u32>(op), mask.data(), a.size());
    return ok();
}

Status select(std::span<const u32> mask, std::span<const f32> a, std::span<const f32> b, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("select", mask.size(), a.size()));
    COMPUTORYTA_TRY(sameSize("select", a.size(), b.size()));
    COMPUTORYTA_TRY(sameSize("select", a.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("select", a, out));
    COMPUTORYTA_TRY(noPartialOverlap("select", b, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->select(mask.data(), a.data(), b.data(), out.data(), a.size());
    return ok();
}

Status transform4(std::span<const f32, 16> matrix, std::span<const f32> in, std::span<f32> out, const SimdOptions& o) {
    if (in.size() % 4 != 0) {
        return makeError(ErrorCode::InvalidArgument, "simd::transform4: input length must be a multiple of 4");
    }
    COMPUTORYTA_TRY(sameSize("transform4", in.size(), out.size()));
    if (in.data() == out.data() && !in.empty()) {
        return makeError(ErrorCode::InvalidArgument, "simd::transform4: in-place transform is not supported");
    }
    COMPUTORYTA_TRY(noPartialOverlap("transform4", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->transform4(matrix.data(), in.data(), out.data(), in.size() / 4, o.mode == NumericMode::Fast);
    return ok();
}

Status copy(std::span<const std::byte> src, std::span<std::byte> dst, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("copy", src.size(), dst.size()));
    if (src.data() == dst.data()) {
        return ok();
    }
    COMPUTORYTA_TRY(noPartialOverlap("copy", src, dst));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->copy(src.data(), dst.data(), src.size());
    return ok();
}

Status convertI32ToF32(std::span<const i32> in, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("convertI32ToF32", in.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("convertI32ToF32", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->i32ToF32(in.data(), out.data(), in.size());
    return ok();
}

Status convertF32ToI32(std::span<const f32> in, std::span<i32> out, bool roundNearest, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("convertF32ToI32", in.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("convertF32ToI32", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->f32ToI32(in.data(), out.data(), in.size(), roundNearest);
    return ok();
}

Status convertF32ToF16(std::span<const f32> in, std::span<u16> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("convertF32ToF16", in.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("convertF32ToF16", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->f32ToF16(in.data(), out.data(), in.size());
    return ok();
}

Status convertF16ToF32(std::span<const u16> in, std::span<f32> out, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("convertF16ToF32", in.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("convertF16ToF32", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->f16ToF32(in.data(), out.data(), in.size());
    return ok();
}

Status convertU8ToF32(std::span<const u8> in, std::span<f32> out, f32 scaleFactor, const SimdOptions& o) {
    COMPUTORYTA_TRY(sameSize("convertU8ToF32", in.size(), out.size()));
    COMPUTORYTA_TRY(noPartialOverlap("convertU8ToF32", in, out));
    auto t = table(o);
    if (!t) {
        return std::unexpected(t.error());
    }
    (*t)->u8ToF32(in.data(), out.data(), in.size(), scaleFactor);
    return ok();
}

} // namespace simd
COMPUTORYTA_NAMESPACE_END
