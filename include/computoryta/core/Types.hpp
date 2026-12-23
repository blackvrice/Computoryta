#pragma once
// 기본 정수 별칭 · 네임스페이스 매크로 · 비트 플래그 도우미 (core).
//
// 모든 공개 선언은 `namespace computoryta::inline abi_v0_1` 안에 있다 (COMPUTORYTA_NAMESPACE_BEGIN).
// 서로 다른 0.x 마이너 버전의 바이너리가 한 프로세스에서 섞이면 링크 오류가 나도록 하기 위한 ABI 태그다.
// 사용자는 `computoryta::` 로만 쓴다.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#define COMPUTORYTA_ABI_NAMESPACE abi_v0_1
#define COMPUTORYTA_NAMESPACE_BEGIN namespace computoryta::inline COMPUTORYTA_ABI_NAMESPACE {
#define COMPUTORYTA_NAMESPACE_END }

COMPUTORYTA_NAMESPACE_BEGIN

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;
using usize = std::size_t;

// 열거형 비트 플래그: `enum class X : u32 {...}; COMPUTORYTA_FLAGS(X)` 로 | & ~ 를 쓴다.
template <class E>
constexpr bool hasFlag(E value, E flag) noexcept {
    using U = std::underlying_type_t<E>;
    return (static_cast<U>(value) & static_cast<U>(flag)) == static_cast<U>(flag);
}

#define COMPUTORYTA_FLAGS(E)                                                                                  \
    constexpr E operator|(E a, E b) noexcept {                                                                \
        using U = std::underlying_type_t<E>;                                                                  \
        return static_cast<E>(static_cast<U>(a) | static_cast<U>(b));                                         \
    }                                                                                                         \
    constexpr E operator&(E a, E b) noexcept {                                                                \
        using U = std::underlying_type_t<E>;                                                                  \
        return static_cast<E>(static_cast<U>(a) & static_cast<U>(b));                                         \
    }                                                                                                         \
    constexpr E operator~(E a) noexcept {                                                                     \
        using U = std::underlying_type_t<E>;                                                                  \
        return static_cast<E>(~static_cast<U>(a));                                                            \
    }                                                                                                         \
    constexpr E& operator|=(E& a, E b) noexcept { return a = a | b; }

// 오버플로를 검사하는 덧셈 · 곱셈 (크기 계산용). 넘치면 false.
[[nodiscard]] constexpr bool checkedAdd(u64 a, u64 b, u64& out) noexcept {
    if (a > ~u64{0} - b) {
        return false;
    }
    out = a + b;
    return true;
}
[[nodiscard]] constexpr bool checkedMul(u64 a, u64 b, u64& out) noexcept {
    if (a != 0 && b > ~u64{0} / a) {
        return false;
    }
    out = a * b;
    return true;
}

COMPUTORYTA_NAMESPACE_END
