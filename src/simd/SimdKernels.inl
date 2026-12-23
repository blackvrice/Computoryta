// 공통 SIMD 커널 템플릿 — ISA 번역 단위가 `struct V` (벡터 특성) 를 정의한 뒤 include 한다.
//
// V 가 제공해야 하는 것 (모두 static):
//   W (원소 수) · kAlign (바이트) · kHasFma · kHasF16 · kBackend
//   R loadu(const f32*) · loada · storeu(f32*, R) · storea · set1(f32)
//   add sub mul div min max sqrt abs · fmadd(a, b, c) (kHasFma 면 융합, 아니면 mul+add)
//   cmp(a, b, op) → 마스크 레지스터 · storeMask(u32*, R) · loadMask(const u32*) · maskNonZero(R) · blend(m, a, b)
//   hsum(R) · hmin(R) · hmax(R)
//   loadI32AsF32(const i32*) · storeF32AsI32(i32*, R, bool round)  (NaN → 0, 포화)
//   loadU8AsF32(const u8*)
//   f32ToF16(u16*, R) · f16ToF32(const u16*) → R   (kHasF16 일 때만 쓰인다)
//   dupColumn(const f32* col4) → R · splat<I>(R) → 4원소 묶음마다 I 번째 원소 복제   (W >= 4 일 때만)
//
// ★ 이 파일 안의 모든 것은 익명 네임스페이스 (내부 연결) — SimdTable.hpp 의 ISA 규칙 참고.

#include <cstring>

COMPUTORYTA_NAMESPACE_BEGIN
namespace simd_detail {
namespace {

constexpr usize kMaxW = 16;

inline bool isAligned(const void* p, usize a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; }

// ------------------------------------------------------------------------------------------ 소프트웨어 f16 변환
inline u16 softF32ToF16(f32 f) {
    u32 x;
    std::memcpy(&x, &f, 4);
    const u32 sign = (x >> 16) & 0x8000u;
    const u32 absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) { // Inf · NaN
        return static_cast<u16>(sign | 0x7C00u | (absx > 0x7F800000u ? (0x200u | ((absx >> 13) & 0x3FFu)) : 0u));
    }
    if (absx >= 0x477FF000u) { // 반올림하면 65520 이상 → Inf
        return static_cast<u16>(sign | 0x7C00u);
    }
    if (absx < 0x38800000u) { // 비정규 또는 0
        if (absx < 0x33000000u) {
            return static_cast<u16>(sign); // 2^-25 미만 → 0 (짝수 반올림)
        }
        const u32 e = absx >> 23;
        const u32 m = (absx & 0x7FFFFFu) | 0x800000u;
        const u32 shift = 126u - e; // 14..24
        u32 h = m >> shift;
        const u32 rem = m & ((1u << shift) - 1u);
        const u32 half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) {
            ++h;
        }
        return static_cast<u16>(sign | h);
    }
    u32 h = ((absx - 0x38000000u) >> 13); // 지수 재편향 + 가수 상위 10비트
    const u32 rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
    }
    return static_cast<u16>(sign | h);
}

inline f32 softF16ToF32(u16 h) {
    const u32 sign = (u32{h} & 0x8000u) << 16;
    const u32 e = (h >> 10) & 0x1Fu;
    u32 m = h & 0x3FFu;
    u32 x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else { // 비정규 → 정규화
            u32 ee = 113;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --ee;
            }
            x = sign | (ee << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        x = sign | 0x7F800000u | (m << 13);
    } else {
        x = sign | ((e + 112u) << 23) | (m << 13);
    }
    f32 f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ------------------------------------------------------------------------------------------ 원소별 연산 틀
// 꼬리: W 폭 임시 버퍼에 복사해 같은 벡터 명령으로 처리 (꼬리만 다른 결과가 나오지 않게)
template <class Op>
inline void unaryLoop(const f32* a, f32* o, usize n, Op op) {
    constexpr usize W = V::W;
    usize i = 0;
    if (isAligned(a, V::kAlign) && isAligned(o, V::kAlign)) {
        for (; i + W <= n; i += W) {
            V::storea(o + i, op(V::loada(a + i)));
        }
    } else {
        for (; i + W <= n; i += W) {
            V::storeu(o + i, op(V::loadu(a + i)));
        }
    }
    if (i < n) {
        f32 ta[kMaxW] = {};
        f32 to[kMaxW];
        const usize r = n - i;
        for (usize k = 0; k < r; ++k) {
            ta[k] = a[i + k];
        }
        V::storeu(to, op(V::loadu(ta)));
        for (usize k = 0; k < r; ++k) {
            o[i + k] = to[k];
        }
    }
}

template <class Op>
inline void binaryLoop(const f32* a, const f32* b, f32* o, usize n, Op op) {
    constexpr usize W = V::W;
    usize i = 0;
    if (isAligned(a, V::kAlign) && isAligned(b, V::kAlign) && isAligned(o, V::kAlign)) {
        for (; i + W <= n; i += W) {
            V::storea(o + i, op(V::loada(a + i), V::loada(b + i)));
        }
    } else {
        for (; i + W <= n; i += W) {
            V::storeu(o + i, op(V::loadu(a + i), V::loadu(b + i)));
        }
    }
    if (i < n) {
        f32 ta[kMaxW] = {};
        f32 tb[kMaxW] = {};
        f32 to[kMaxW];
        const usize r = n - i;
        for (usize k = 0; k < r; ++k) {
            ta[k] = a[i + k];
            tb[k] = b[i + k];
        }
        V::storeu(to, op(V::loadu(ta), V::loadu(tb)));
        for (usize k = 0; k < r; ++k) {
            o[i + k] = to[k];
        }
    }
}

template <class Op>
inline void ternaryLoop(const f32* a, const f32* b, const f32* c, f32* o, usize n, Op op) {
    constexpr usize W = V::W;
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeu(o + i, op(V::loadu(a + i), V::loadu(b + i), V::loadu(c + i)));
    }
    if (i < n) {
        f32 ta[kMaxW] = {};
        f32 tb[kMaxW] = {};
        f32 tc[kMaxW] = {};
        f32 to[kMaxW];
        const usize r = n - i;
        for (usize k = 0; k < r; ++k) {
            ta[k] = a[i + k];
            tb[k] = b[i + k];
            tc[k] = c[i + k];
        }
        V::storeu(to, op(V::loadu(ta), V::loadu(tb), V::loadu(tc)));
        for (usize k = 0; k < r; ++k) {
            o[i + k] = to[k];
        }
    }
}

void kAdd(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::add(x, y); }); }
void kSub(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::sub(x, y); }); }
void kMul(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::mul(x, y); }); }
void kDiv(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::div(x, y); }); }
void kMin(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::min(x, y); }); }
void kMax(const f32* a, const f32* b, f32* o, usize n) { binaryLoop(a, b, o, n, [](auto x, auto y) { return V::max(x, y); }); }

void kClamp(const f32* a, f32 lo, f32 hi, f32* o, usize n) {
    const auto vlo = V::set1(lo);
    const auto vhi = V::set1(hi);
    unaryLoop(a, o, n, [&](auto x) { return V::min(V::max(x, vlo), vhi); });
}
void kAbs(const f32* a, f32* o, usize n) { unaryLoop(a, o, n, [](auto x) { return V::abs(x); }); }
void kSqrt(const f32* a, f32* o, usize n) { unaryLoop(a, o, n, [](auto x) { return V::sqrt(x); }); }
void kScale(const f32* a, f32 s, f32* o, usize n) {
    const auto vs = V::set1(s);
    unaryLoop(a, o, n, [&](auto x) { return V::mul(x, vs); });
}
void kFma(const f32* a, const f32* b, const f32* c, f32* o, usize n) {
    ternaryLoop(a, b, c, o, n, [](auto x, auto y, auto z) { return V::fmadd(x, y, z); });
}
void kMulAdd(const f32* a, const f32* b, const f32* c, f32* o, usize n) {
    ternaryLoop(a, b, c, o, n, [](auto x, auto y, auto z) { return V::add(V::mul(x, y), z); });
}
void kAxpy(f32 alpha, const f32* x, f32* y, usize n, bool fused) {
    const auto va = V::set1(alpha);
    if (fused && V::kHasFma) {
        binaryLoop(x, y, y, n, [&](auto xv, auto yv) { return V::fmadd(va, xv, yv); });
    } else {
        binaryLoop(x, y, y, n, [&](auto xv, auto yv) { return V::add(V::mul(va, xv), yv); });
    }
}

// ------------------------------------------------------------------------------------------ 축약 (4 누산기)
f32 kSum(const f32* a, usize n) {
    constexpr usize W = V::W;
    auto s0 = V::set1(0.0f);
    auto s1 = s0;
    auto s2 = s0;
    auto s3 = s0;
    usize i = 0;
    for (; i + 4 * W <= n; i += 4 * W) {
        s0 = V::add(s0, V::loadu(a + i));
        s1 = V::add(s1, V::loadu(a + i + W));
        s2 = V::add(s2, V::loadu(a + i + 2 * W));
        s3 = V::add(s3, V::loadu(a + i + 3 * W));
    }
    for (; i + W <= n; i += W) {
        s0 = V::add(s0, V::loadu(a + i));
    }
    if (i < n) {
        f32 t[kMaxW] = {};
        for (usize k = 0; k < n - i; ++k) {
            t[k] = a[i + k];
        }
        s1 = V::add(s1, V::loadu(t));
    }
    return V::hsum(V::add(V::add(s0, s1), V::add(s2, s3)));
}

f32 kDot(const f32* a, const f32* b, usize n, bool fused) {
    constexpr usize W = V::W;
    const bool useFma = fused && V::kHasFma;
    auto s0 = V::set1(0.0f);
    auto s1 = s0;
    auto s2 = s0;
    auto s3 = s0;
    auto step = [&](auto acc, const f32* x, const f32* y) {
        return useFma ? V::fmadd(V::loadu(x), V::loadu(y), acc) : V::add(acc, V::mul(V::loadu(x), V::loadu(y)));
    };
    usize i = 0;
    for (; i + 4 * W <= n; i += 4 * W) {
        s0 = step(s0, a + i, b + i);
        s1 = step(s1, a + i + W, b + i + W);
        s2 = step(s2, a + i + 2 * W, b + i + 2 * W);
        s3 = step(s3, a + i + 3 * W, b + i + 3 * W);
    }
    for (; i + W <= n; i += W) {
        s0 = step(s0, a + i, b + i);
    }
    if (i < n) {
        f32 ta[kMaxW] = {};
        f32 tb[kMaxW] = {};
        for (usize k = 0; k < n - i; ++k) {
            ta[k] = a[i + k];
            tb[k] = b[i + k];
        }
        s1 = step(s1, ta, tb);
    }
    return V::hsum(V::add(V::add(s0, s1), V::add(s2, s3)));
}

template <bool IsMin>
f32 kMinMax(const f32* a, usize n) {
    constexpr usize W = V::W;
    auto pick = [](auto x, auto y) { return IsMin ? V::min(x, y) : V::max(x, y); };
    auto acc = V::set1(a[0]);
    usize i = 0;
    for (; i + W <= n; i += W) {
        acc = pick(acc, V::loadu(a + i));
    }
    if (i < n) {
        f32 t[kMaxW];
        for (usize k = 0; k < W; ++k) {
            t[k] = (i + k < n) ? a[i + k] : a[0];
        }
        acc = pick(acc, V::loadu(t));
    }
    return IsMin ? V::hmin(acc) : V::hmax(acc);
}
f32 kMinValue(const f32* a, usize n) { return kMinMax<true>(a, n); }
f32 kMaxValue(const f32* a, usize n) { return kMinMax<false>(a, n); }

// ------------------------------------------------------------------------------------------ 비교 · 선택
void kCompare(const f32* a, const f32* b, u32 op, u32* mask, usize n) {
    constexpr usize W = V::W;
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeMask(mask + i, V::cmp(V::loadu(a + i), V::loadu(b + i), op));
    }
    if (i < n) {
        f32 ta[kMaxW] = {};
        f32 tb[kMaxW] = {};
        u32 tm[kMaxW];
        const usize r = n - i;
        for (usize k = 0; k < r; ++k) {
            ta[k] = a[i + k];
            tb[k] = b[i + k];
        }
        V::storeMask(tm, V::cmp(V::loadu(ta), V::loadu(tb), op));
        for (usize k = 0; k < r; ++k) {
            mask[i + k] = tm[k];
        }
    }
}

void kSelect(const u32* mask, const f32* a, const f32* b, f32* o, usize n) {
    constexpr usize W = V::W;
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeu(o + i, V::blend(V::maskNonZero(V::loadMask(mask + i)), V::loadu(a + i), V::loadu(b + i)));
    }
    if (i < n) {
        u32 tm[kMaxW] = {};
        f32 ta[kMaxW] = {};
        f32 tb[kMaxW] = {};
        f32 to[kMaxW];
        const usize r = n - i;
        for (usize k = 0; k < r; ++k) {
            tm[k] = mask[i + k];
            ta[k] = a[i + k];
            tb[k] = b[i + k];
        }
        V::storeu(to, V::blend(V::maskNonZero(V::loadMask(tm)), V::loadu(ta), V::loadu(tb)));
        for (usize k = 0; k < r; ++k) {
            o[i + k] = to[k];
        }
    }
}

// ------------------------------------------------------------------------------------------ 4x4 변환
// out = ((c0*x + c1*y) + c2*z) + c3*w  — 스칼라 참조와 같은 순서 (fused 면 fmadd 사슬)
void kTransform4(const f32* m, const f32* in, f32* out, usize count, bool fused) {
    const bool useFma = fused && V::kHasFma;
    if constexpr (V::W < 4) {
        for (usize v = 0; v < count; ++v) {
            const f32* p = in + 4 * v;
            f32 tmp[4];
            for (usize r = 0; r < 4; ++r) {
                auto acc = V::mul(V::set1(m[r]), V::set1(p[0]));
                acc = useFma ? V::fmadd(V::set1(m[4 + r]), V::set1(p[1]), acc) : V::add(acc, V::mul(V::set1(m[4 + r]), V::set1(p[1])));
                acc = useFma ? V::fmadd(V::set1(m[8 + r]), V::set1(p[2]), acc) : V::add(acc, V::mul(V::set1(m[8 + r]), V::set1(p[2])));
                acc = useFma ? V::fmadd(V::set1(m[12 + r]), V::set1(p[3]), acc) : V::add(acc, V::mul(V::set1(m[12 + r]), V::set1(p[3])));
                f32 s[kMaxW];
                V::storeu(s, acc);
                tmp[r] = s[0];
            }
            for (usize r = 0; r < 4; ++r) {
                out[4 * v + r] = tmp[r];
            }
        }
    } else {
        constexpr usize W = V::W;
        constexpr usize PerReg = W / 4; // 레지스터 하나에 vec4 몇 개
        const auto c0 = V::dupColumn(m);
        const auto c1 = V::dupColumn(m + 4);
        const auto c2 = V::dupColumn(m + 8);
        const auto c3 = V::dupColumn(m + 12);
        auto one = [&](auto v) {
            auto acc = V::mul(c0, V::template splat<0>(v));
            if (useFma) {
                acc = V::fmadd(c1, V::template splat<1>(v), acc);
                acc = V::fmadd(c2, V::template splat<2>(v), acc);
                acc = V::fmadd(c3, V::template splat<3>(v), acc);
            } else {
                acc = V::add(acc, V::mul(c1, V::template splat<1>(v)));
                acc = V::add(acc, V::mul(c2, V::template splat<2>(v)));
                acc = V::add(acc, V::mul(c3, V::template splat<3>(v)));
            }
            return acc;
        };
        usize v = 0;
        for (; v + PerReg <= count; v += PerReg) {
            V::storeu(out + 4 * v, one(V::loadu(in + 4 * v)));
        }
        if (v < count) {
            f32 ti[kMaxW] = {};
            f32 to[kMaxW];
            const usize r = (count - v) * 4;
            for (usize k = 0; k < r; ++k) {
                ti[k] = in[4 * v + k];
            }
            V::storeu(to, one(V::loadu(ti)));
            for (usize k = 0; k < r; ++k) {
                out[4 * v + k] = to[k];
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ 복사 · 변환
void kCopy(const void* src, void* dst, usize bytes) {
    constexpr usize W = V::W;
    const auto* s = static_cast<const std::byte*>(src);
    auto* d = static_cast<std::byte*>(dst);
    usize i = 0;
    if constexpr (W > 1) {
        constexpr usize B = W * 4;
        for (; i + 4 * B <= bytes; i += 4 * B) {
            const auto r0 = V::loadu(reinterpret_cast<const f32*>(s + i));
            const auto r1 = V::loadu(reinterpret_cast<const f32*>(s + i + B));
            const auto r2 = V::loadu(reinterpret_cast<const f32*>(s + i + 2 * B));
            const auto r3 = V::loadu(reinterpret_cast<const f32*>(s + i + 3 * B));
            V::storeu(reinterpret_cast<f32*>(d + i), r0);
            V::storeu(reinterpret_cast<f32*>(d + i + B), r1);
            V::storeu(reinterpret_cast<f32*>(d + i + 2 * B), r2);
            V::storeu(reinterpret_cast<f32*>(d + i + 3 * B), r3);
        }
        for (; i + B <= bytes; i += B) {
            V::storeu(reinterpret_cast<f32*>(d + i), V::loadu(reinterpret_cast<const f32*>(s + i)));
        }
    }
    if (i < bytes) {
        std::memcpy(d + i, s + i, bytes - i);
    }
}

void kI32ToF32(const i32* in, f32* out, usize n) {
    constexpr usize W = V::W;
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeu(out + i, V::loadI32AsF32(in + i));
    }
    if (i < n) {
        i32 t[kMaxW] = {};
        f32 o[kMaxW];
        for (usize k = 0; k < n - i; ++k) {
            t[k] = in[i + k];
        }
        V::storeu(o, V::loadI32AsF32(t));
        for (usize k = 0; k < n - i; ++k) {
            out[i + k] = o[k];
        }
    }
}

void kF32ToI32(const f32* in, i32* out, usize n, bool round) {
    constexpr usize W = V::W;
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeF32AsI32(out + i, V::loadu(in + i), round);
    }
    if (i < n) {
        f32 t[kMaxW] = {};
        i32 o[kMaxW];
        for (usize k = 0; k < n - i; ++k) {
            t[k] = in[i + k];
        }
        V::storeF32AsI32(o, V::loadu(t), round);
        for (usize k = 0; k < n - i; ++k) {
            out[i + k] = o[k];
        }
    }
}

void kF32ToF16(const f32* in, u16* out, usize n) {
    usize i = 0;
    if constexpr (V::kHasF16) {
        constexpr usize W = V::W;
        for (; i + W <= n; i += W) {
            V::f32ToF16(out + i, V::loadu(in + i));
        }
    }
    for (; i < n; ++i) {
        out[i] = softF32ToF16(in[i]);
    }
}

void kF16ToF32(const u16* in, f32* out, usize n) {
    usize i = 0;
    if constexpr (V::kHasF16) {
        constexpr usize W = V::W;
        for (; i + W <= n; i += W) {
            V::storeu(out + i, V::f16ToF32(in + i));
        }
    }
    for (; i < n; ++i) {
        out[i] = softF16ToF32(in[i]);
    }
}

void kU8ToF32(const u8* in, f32* out, usize n, f32 scale) {
    constexpr usize W = V::W;
    const auto vs = V::set1(scale);
    usize i = 0;
    for (; i + W <= n; i += W) {
        V::storeu(out + i, V::mul(V::loadU8AsF32(in + i), vs));
    }
    if (i < n) {
        u8 t[kMaxW] = {};
        f32 o[kMaxW];
        for (usize k = 0; k < n - i; ++k) {
            t[k] = in[i + k];
        }
        V::storeu(o, V::mul(V::loadU8AsF32(t), vs));
        for (usize k = 0; k < n - i; ++k) {
            out[i + k] = o[k];
        }
    }
}

constexpr SimdKernelTable kTable{
    V::kBackend, static_cast<u32>(V::W), V::kHasFma,
    kAdd, kSub, kMul, kDiv, kMin, kMax, kClamp, kAbs, kSqrt, kScale, kFma, kMulAdd, kAxpy,
    kDot, kSum, kMinValue, kMaxValue, kCompare, kSelect, kTransform4, kCopy,
    kI32ToF32, kF32ToI32, kF32ToF16, kF16ToF32, kU8ToF32,
};

} // namespace
} // namespace simd_detail
COMPUTORYTA_NAMESPACE_END
