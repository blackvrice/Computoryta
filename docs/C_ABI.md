# C ABI (`computoryta_c`)

헤더 `<computoryta/c_api/computoryta.h>` (C99) · 라이브러리 `computoryta_c` (공유: `computoryta_c.dll` / `libcomputoryta_c.so.0` / `.dylib`) ·
CMake 타깃 `Computoryta::C`. C++ 라이브러리와 별개로 **안정 ABI** 를 목표로 한다 — Nova · C# · Python 등에서 FFI 로 부른다.
헤더 맨 앞의 주석이 규칙의 원문이고, 이 문서는 그 요약과 FFI 바인딩 작성자를 위한 메모다.

## 1. 규칙

| 항목 | 규칙 |
|---|---|
| 객체 | 불투명 핸들 (`cpty_context` · `cpty_device` · `cpty_buffer` · `cpty_kernel` · `cpty_command_list` · `cpty_event`). 내부에 형식 태그가 있어 다른 종류 · 이미 놓은 핸들을 넘기면 `CPTY_ERROR_INVALID_HANDLE` (해제된 메모리를 다시 쓴 경우까지 잡는다고 보장하지는 않는다) |
| 소유권 | `cpty_create_*` / `cpty_get_device` · `cpty_select_device` / `cpty_submit` 로 얻은 핸들은 호출자 소유 — 대응하는 `cpty_destroy_*` 로 놓는다. 핸들끼리는 참조 계수로 서로를 살려 두므로 **어떤 순서로 놓아도 안전**하다 (실행 중인 제출이 쓰는 Buffer 를 놓아도 제출이 끝난 뒤 해제) |
| 오류 | 모든 함수가 `cpty_result` (`CPTY_OK` = 0) 를 돌려준다. 값은 C++ `ErrorCode` 와 같다. 자세한 메시지는 같은 스레드에서 `cpty_get_last_error_message` (스레드 로컬, 호출자 버퍼에 복사) |
| 예외 | C++ 예외 · `std::bad_alloc` 은 경계에서 잡아 `CPTY_ERROR_INTERNAL` / `CPTY_ERROR_OUT_OF_MEMORY` 로 바꾼다 |
| 타입 | `<stdint.h>` 고정 크기 정수 · `float` · `void*` · `char` 배열만. STL 타입 없음 |
| 구조체 버전 | 입력 · 출력 구조체의 첫 필드 `struct_size` 에 `sizeof(구조체)` 를 넣는다. 라이브러리는 그 크기까지만 읽고 쓴다 — 뒤에 필드가 추가되어도 옛 호출자는 그대로 동작한다. 너무 작은 크기는 `CPTY_ERROR_INVALID_ARGUMENT` |
| ABI 버전 | `CPTY_ABI_VERSION` (헤더) 과 `cpty_get_abi_version()` (라이브러리) 을 비교한다. 호환되지 않는 변경 때만 올린다. 0.1.0 = 1 |
| 호출 규약 | `CPTY_CALL` = Windows `__cdecl` (x64 · ARM64 에서는 플랫폼 기본 규약과 같다), 그 외 기본 C 규약 |
| 문자열 | UTF-8, NUL 종료. 출력 문자열은 고정 크기 배열 필드 또는 호출자 버퍼 |
| 스레드 | 서로 다른 핸들은 동시에 사용 가능. **같은 command list 에 동시에 기록하지 않는다.** context · device · buffer · kernel · event 는 동시 사용 가능 |
| 심볼 | Windows 는 `__declspec(dllexport)`, 그 외 `visibility("default")` — 나머지 심볼은 숨긴다 |

## 2. 함수 목록

| 분류 | 함수 |
|---|---|
| 버전 · 오류 | `cpty_get_abi_version` · `cpty_get_version` · `cpty_result_string` · `cpty_get_last_error_message` |
| 백엔드 | `cpty_get_backend_count` · `cpty_get_compiled_backends` · `cpty_get_backend_status` |
| 컨텍스트 | `cpty_create_context` · `cpty_destroy_context` |
| 장치 | `cpty_enumerate_devices` · `cpty_get_device` · `cpty_select_device` · `cpty_destroy_device` · `cpty_get_device_info` · `cpty_device_wait_idle` |
| Buffer | `cpty_create_buffer` · `cpty_destroy_buffer` · `cpty_get_buffer_size` · `cpty_write_buffer` · `cpty_read_buffer` (동기) · `cpty_map_buffer` · `cpty_unmap_buffer` |
| 커널 | `cpty_create_kernel` (DXIL · DXBC · HLSL 소스 · CPU 함수 포인터) · `cpty_create_builtin_kernel` · `cpty_destroy_kernel` |
| 명령 목록 | `cpty_create_command_list` · `cpty_destroy_command_list` · `cpty_cmd_reset` · `cpty_cmd_copy_buffer` · `cpty_cmd_fill_buffer` · `cpty_cmd_write_buffer` · `cpty_cmd_read_buffer` · `cpty_cmd_dispatch` · `cpty_cmd_dispatch_indirect` · `cpty_cmd_barrier` |
| 제출 · 동기화 | `cpty_submit` · `cpty_wait` · `cpty_wait_all` · `cpty_wait_any` · `cpty_event_status` · `cpty_event_cancel` · `cpty_event_set_callback` · `cpty_event_get_timings` · `cpty_destroy_event` |

`cpty_cmd_read_buffer` 의 대상 호스트 메모리는 해당 제출의 Event 가 끝날 때까지 살아 있어야 한다 (`cpty_wait` 후 읽는다).
`cpty_event_set_callback` 의 콜백은 라이브러리의 완료 스레드에서 불린다 (이미 끝난 Event 면 호출 스레드에서 즉시). `cpty_wait` 는 콜백이
모두 끝난 뒤 돌아온다. 콜백 안에서 같은 Event 를 기다려도 바로 돌아오지만, 콜백은 짧게 유지한다 (완료 스레드를 막으면 같은 장치의
다음 완료가 늦어진다).

## 3. FFI 메모

- **C#**: `[DllImport("computoryta_c", CallingConvention = CallingConvention.Cdecl)]`. 핸들은 `IntPtr` (또는 `SafeHandle` 파생으로 `cpty_destroy_*` 호출). 구조체는 `[StructLayout(LayoutKind.Sequential)]` 로 같은 순서, `struct_size = Marshal.SizeOf<T>()`.
- **Python (ctypes)**: `ctypes.CDLL("computoryta_c")`, 핸들은 `c_void_p`, `restype = c_int32`. 콜백은 `CFUNCTYPE` 객체를 Event 가 끝날 때까지 살려 둔다.
- **Nova**: C 함수 선언을 그대로 옮긴다 (opaque pointer · 고정 크기 정수만 쓰므로 변환이 필요 없다).
- 공유 라이브러리 하나에 C++ 런타임이 정적으로 들어가지는 않는다 (Windows: `/MD` — VC++ 재배포 패키지 필요).

## 4. 시험

`tests/test_c_api.c` (C99 로 컴파일) 가 버전 · 오류 경로 (NULL 인자 · NULL/다른 종류 핸들 · 범위 초과 · 작은 struct_size) · 장치 열거 ·
Buffer 왕복 · 내장 커널 · CPU 함수 커널 · 비동기 제출 · `cpty_wait_all` · `cpty_wait_any` · 완료 콜백 · 측정값 · 장치 · 컨텍스트보다 늦은 Buffer 해제를 확인한다. `examples/c_api_example.c` 와 `tests/package_consumer/main.c`
(설치된 패키지만으로 빌드) 도 CI 의 C ABI 스모크 시험이다.
