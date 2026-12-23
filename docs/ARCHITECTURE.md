# Computoryta 아키텍처 (0.1.0)

Computoryta 는 C++23 크로스 플랫폼 범용 연산 SDK 이다. CPU 멀티스레드 · SIMD · GPU Compute · 비동기 실행을
하나의 인터페이스로 묶는다. 게임 엔진 · Sandbox 에 종속되지 않는다.

- 네임스페이스 `computoryta` · 패키지 `Computoryta` · 타깃 `Computoryta::Computoryta` (`::Static` · `::Shared` · `::C`)
- include `<computoryta/<영역>/File.hpp>` · C 헤더 `<computoryta/c_api/computoryta.h>`

## 1. 계층

```
 응용 ─────────────────────────────────────────────────────────────────────────────
   │  C++ API (computoryta::*)                 C ABI (cpty_*, computoryta_c 공유 라이브러리)
   ▼                                              │
 ┌ ops ───────────── 실행 정책 (Sequential · Parallel · Simd · ParallelSimd · Gpu · Auto) ┐
 │  vector add/mul/fma/dot/sum · matmul · conv3x3 · 정책 휴리스틱 (ExecutionPolicy.hpp)    │
 └───────────────────────────────────────────────────────────────────────────────────────┘
 ┌ graph ─ ComputeGraph (DAG · 위상 정렬 · 순환 검출 · 실패 전파 · 재사용) ─────────────────┐
 ┌ core ── ComputeContext · ComputeDevice · ComputeQueue · ComputeCommandList ·             ┐
 │         ComputeEvent · ComputeFence · ComputeBuffer · ComputeKernel · ComputeMemoryPool   │
 └──────────────┬──────────────────────────────┬──────────────────────────────────────────┘
                │ backend 인터페이스 (src/core/Backend.hpp, 비공개)
       ┌────────┴────────┐          ┌──────────┴──────────┐   ┌────────────┐ ┌───────────┐
       │ CPU backend     │          │ D3D12 backend       │   │ Vulkan     │ │ Metal     │
       │ (항상 존재)       │          │ (Windows, 0.1.0)    │   │ 0.2.0 계획  │ │ 0.2.0 계획 │
       └────────┬────────┘          └─────────────────────┘   └────────────┘ └───────────┘
   ┌ cpu ───────┴─ CpuExecutor (Axiontela JobSystem 위) · parallel_* 알고리즘 ┐
   ┌ simd ──────── 런타임 탐지 · 디스패치 테이블 (Scalar/SSE2/SSE4.1/AVX/AVX2/AVX-512/NEON) ┐
   ┌ memory ────── 정렬 할당 · 사용량 추적 ┐  ┌ profiling ── 측정 기록 · 요약 ┐
```

공개 헤더는 운영체제 · GPU API 헤더를 포함하지 않는다. 백엔드 타입 (`ID3D12Device*` 등) 은 공개 API 에
나타나지 않고, 상호운용이 필요한 곳은 `NativeHandles` 의 `void*` 로만 꺼낸다.

## 2. 핵심 설계 결정

| 결정 | 이유 |
|---|---|
| CPU 도 하나의 `ComputeDevice` | 같은 Buffer · Kernel · CommandList · Event 코드로 CPU · GPU 를 바꿔 실행 (CPU Fallback). |
| CommandList 는 백엔드 중립 기록 | 기록 시점에 범위 · 사용 플래그 · 장치 일치를 검증하고, 제출 시 백엔드가 번역한다. |
| 모든 Queue 는 제출 스레드 + 완료 처리 | `submit` 은 즉시 반환 (Async). Event 대기 · 콜백 · 리소스 해제를 일관되게 처리한다. |
| 리소스 수명 = 참조 계수 | CommandList 와 제출 기록이 Buffer · Kernel 을 붙잡는다 — 사용 중 해제 불가. |
| GPU Kernel 은 사전 컴파일 바이너리 | DXIL/DXBC 를 받는다. HLSL 런타임 컴파일은 선택 기능 (d3dcompiler 동적 로드). |
| CPU Kernel 과 GPU Kernel 은 별도 구현 | CPU 함수를 GPU 코드로 자동 변환하지 않는다. 호출 인터페이스 (`dispatch`) 만 공통. |
| Fence 는 호스트 타임라인 (0.1.0) | 백엔드 중립. 큐 안의 GPU 동기화는 각 백엔드의 네이티브 Fence 로 한다. |
| 미지원은 오류 | `ErrorCode::Unsupported` 와 `BackendStatus::reason`. 성공처럼 처리하지 않는다. |

## 3. 기존 SDK 와의 관계

| SDK | 관계 | 0.1.0 |
|---|---|---|
| Axiontela | **필수 의존** (비공개 링크). `Task::JobSystem` = CPU 작업자 풀, `System::cpuInfo` = 코어 수 · 캐시 라인. | 0.1.0 패키지 (lock 파일, PACKAGE/SYSTEM/SOURCE) |
| Mathoryta | 역할 분리: Mathoryta = 알고리즘 · 타입, Computoryta = 병렬 실행 · 하드웨어 가속. Computoryta 는 원시 `std::span<float>` 위에서 동작하므로 Mathoryta 타입을 그대로 넘길 수 있다. | 링크 의존 없음 |
| Graphoryta | 선택적 상호운용: `ComputeContextDesc::externalD3D12Device` 로 Graphoryta 가 만든 장치를 공유하고, `ComputeDevice::nativeHandles()` 로 Computoryta 장치를 내보낸다. | 링크 의존 없음 (설계 · 훅만) |
| Dynamoryta · Navoryta · Cognoryta · Cytoryta · Sonoryta · … | 소비자. Computoryta 는 이들을 include 하지 않는다 (순환 금지). | — |

Axiontela 를 공개 헤더에 노출하지 않는다 — `CpuExecutor` 가 pimpl 로 `axiontela::JobSystem` 을 감싼다.
따라서 C++ 소비자는 Axiontela 헤더가 필요 없고, 정적 라이브러리 소비자만 링크 시 Axiontela 라이브러리가 필요하다
(패키지의 `deps/Axiontela` 또는 Config 의 `find_dependency`).

## 4. 실행 모델

```
 ComputeQueue::submit(cmdList)            (호출 스레드, 즉시 반환)
   └→ 제출 대기열 → 제출 스레드 ─┬─ CPU: 명령을 차례로 실행 (dispatch 는 CpuExecutor 로 병렬)
                                 └─ D3D12: 명령 번역 → ExecuteCommandLists → Signal(fence)
                                            └→ 완료 스레드: fence 대기 → readback 복사 → 스냅샷 · 스테이징 해제 → Event 완료 → 콜백
```

- `ComputeEvent`: `poll` · `wait` · `waitFor(timeout)` · `onComplete` · `cancel` · `timings`, 자유 함수 `waitAll` · `waitAny`.
- 순서 보장: Event 가 끝났을 때 그 제출이 붙잡던 Buffer · Kernel 참조와 스테이징은 이미 놓여 있다. `wait()` · `waitFor()` 는
  완료 콜백이 모두 끝난 뒤 돌아온다 (`poll()` 은 콜백 실행 중에도 끝남을 보고할 수 있다).
- 취소: 두 백엔드 모두 제출 스레드가 아직 집어 가지 않은 제출만 취소한다 (`cancelQueued = true`). 실행 중이거나 GPU 에 넘긴
  제출은 취소할 수 없다 (`cancelRunning = false`, `Unsupported`).
- 장치 손실: D3D12 `GetDeviceRemovedReason` 을 확인해 `DeviceLost` 로 Event 를 실패시킨다.

## 5. 자동 배리어 (D3D12)

명령 목록 하나 안에서 Buffer 상태를 추적한다. 기본 힙 Buffer 는 명령 목록 시작 시 `COMMON` (D3D12 의 Buffer
상태 소멸 규칙) 이고, 복사 · Dispatch 앞에서 필요한 전이를 넣는다. 같은 Buffer 를 연속 Dispatch 가 쓰면
UAV 배리어를 넣는다. 사용자가 `barrier()` 를 기록하면 전역 UAV 배리어가 들어간다.

## 6. 바인딩 규약

| 백엔드 | Buffer i | 상수 (pushConstants) |
|---|---|---|
| CPU | `CpuKernelArgs::buffers[i]` (호스트 포인터 + 크기) | `CpuKernelArgs::constants` |
| D3D12 | root UAV `u<i>` (space0, `RWByteAddressBuffer`/`RWStructuredBuffer`) | root 32-bit constants `b0` |
| Vulkan (0.2.0) | set 0 binding i storage buffer | push constants |
| Metal (0.2.0) | `[[buffer(i)]]` | `[[buffer(N)]]` set bytes |

D3D12 루트 시그니처 한도 (64 DWORD) 때문에 Buffer 는 최대 16개, 상수는 최대 128바이트다.

## 7. 실행 정책 (Auto)

`choosePolicy(OperationProfile, PolicyEnvironment)` 이 결정과 그 이유 문자열을 돌려준다. 고려 요소: 원소 수 ·
원소당 연산량 (flops) · 원소당 바이트 · 데이터 위치 (Host/Device) · CPU 작업자 수 · GPU 존재 · 전송 대역폭 추정 ·
Dispatch 고정 비용. GPU 가 항상 빠르다고 가정하지 않는다 — 호스트에 있는 메모리 대역 제한 연산은 전송 비용이
연산 이득보다 커서 CPU 를 고른다. 0.1.0 의 기본 상수는 개발 기계 한 대 (i7-14700K · GTX 1660 SUPER) 의 실측으로 맞췄고,
벤치마크의 `auto` 행이 실제 결정과 시간을 기록한다 (docs/BENCHMARKS.md §4). 다른 기계에서는 상수가 맞지 않을 수 있다.

## 8. 수치 모드

`NumericMode::Strict` — 스칼라와 같은 순서로 누적 (축약 연산은 순차), FMA 는 `std::fma` 또는 하드웨어 FMA 만.
`Default` — 레인별 부분합 후 결합 (순서가 달라 마지막 몇 ulp 차이). FMA 없는 ISA 는 mul+add.
`Fast` — Default 와 같고 축약에 FMA 축약을 허용. CPU 와 GPU 결과의 비트 단위 동일성은 보장하지 않는다
(docs/NUMERICS.md).

## 9. 소스 배치

```
include/computoryta/{core,device,cpu,simd,gpu,memory,buffer,kernel,queue,graph,synchronization,profiling,interop,ops,c_api}
src/core            Context · Device · Queue · CommandList · Event · Fence · Pool (백엔드 중립)
src/backends/cpu    CPU 백엔드
src/backends/d3d12  D3D12 백엔드 + HLSL 내장 커널 (빌드 시 dxc/fxc 로 컴파일해 바이트 배열로 포함)
src/backends/{vulkan,metal}  0.1.0 에서는 "컴파일되지 않음" 상태만 보고
src/cpu · src/simd · src/ops · src/graph · src/profiling · src/c_api
```
