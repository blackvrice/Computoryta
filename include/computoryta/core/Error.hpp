#pragma once
// 명시적 오류 처리 (core).
//
//   computoryta::ComputeResult<ComputeBuffer> buffer = device.createBuffer(desc);
//   if (!buffer) { std::println("{}", buffer.error().message); return; }
//
// 규칙
//   - 실패할 수 있는 공개 함수는 ComputeResult<T> (= std::expected<T, ComputeError>) 또는 Status 를 돌려준다.
//   - SDK 는 예외를 밖으로 던지지 않는다. 내부의 표준 라이브러리 예외 (bad_alloc 등) 는 경계에서 오류로 바꾼다.
//   - 지원하지 않는 기능은 ErrorCode::Unsupported 를 돌려준다. 성공처럼 처리하지 않는다.
// 스레드 안전: 값 타입.

#include <expected>
#include <string>
#include <string_view>

#include <computoryta/core/Types.hpp>

COMPUTORYTA_NAMESPACE_BEGIN

// ★ 값은 C ABI (cpty_result) 와 같다. 바꾸거나 재사용하지 않고 끝에 추가만 한다.
enum class ErrorCode : i32 {
    Ok = 0,
    InvalidArgument = 1,
    InvalidHandle = 2,
    OutOfRange = 3,      // Buffer 범위 밖 접근
    Overflow = 4,        // 크기 계산의 정수 오버플로
    Unsupported = 5,     // 이 빌드 · 장치 · 백엔드가 지원하지 않음
    NotFound = 6,
    OutOfMemory = 7,     // 호스트 또는 장치 메모리 부족
    DeviceLost = 8,      // GPU 장치 손실 · 제거 (TDR 등)
    Timeout = 9,
    InvalidState = 10,   // 예: 매핑 중인 Buffer 를 다시 매핑
    BackendError = 11,   // 백엔드 API 가 실패를 보고 (메시지에 원인 코드)
    CycleDetected = 12,  // ComputeGraph 순환 의존
    Cancelled = 13,
    DependencyFailed = 14,
    Internal = 15,
};

[[nodiscard]] constexpr std::string_view toString(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::Ok: return "Ok";
    case ErrorCode::InvalidArgument: return "InvalidArgument";
    case ErrorCode::InvalidHandle: return "InvalidHandle";
    case ErrorCode::OutOfRange: return "OutOfRange";
    case ErrorCode::Overflow: return "Overflow";
    case ErrorCode::Unsupported: return "Unsupported";
    case ErrorCode::NotFound: return "NotFound";
    case ErrorCode::OutOfMemory: return "OutOfMemory";
    case ErrorCode::DeviceLost: return "DeviceLost";
    case ErrorCode::Timeout: return "Timeout";
    case ErrorCode::InvalidState: return "InvalidState";
    case ErrorCode::BackendError: return "BackendError";
    case ErrorCode::CycleDetected: return "CycleDetected";
    case ErrorCode::Cancelled: return "Cancelled";
    case ErrorCode::DependencyFailed: return "DependencyFailed";
    case ErrorCode::Internal: return "Internal";
    }
    return "Unknown";
}

struct ComputeError {
    ErrorCode code = ErrorCode::Internal;
    std::string message;
};

template <class T>
using ComputeResult = std::expected<T, ComputeError>;
using Status = std::expected<void, ComputeError>;

[[nodiscard]] inline std::unexpected<ComputeError> makeError(ErrorCode code, std::string message) {
    return std::unexpected(ComputeError{code, std::move(message)});
}

[[nodiscard]] inline Status ok() { return {}; }

COMPUTORYTA_NAMESPACE_END

// 내부 · 사용자 공통: 실패한 Status/Result 를 그대로 돌려준다.
#define COMPUTORYTA_TRY(expr)                                                                                 \
    do {                                                                                                      \
        auto&& _cpty_status = (expr);                                                                         \
        if (!_cpty_status) {                                                                                  \
            return std::unexpected(std::move(_cpty_status).error());                                          \
        }                                                                                                     \
    } while (false)
