# Changelog

형식: [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) · 버전: [SemVer](https://semver.org/lang/ko/) (0.x 는 마이너 간 API · ABI 변경 가능).

## [0.1.0] — 2026-12-18 — Compute Foundation

첫 공개 버전. 검증 범위는 [docs/VERIFICATION.md](docs/VERIFICATION.md) — Windows x86-64 (MSVC) 에서만 실행 검증했다.

### 추가
- **Core Compute API**: `ComputeContext` (백엔드 탐색 · 상태 보고 · 장치 선택 · 복수 장치) · `ComputeDevice` · `ComputeDeviceInfo` ·
  `ComputeCapabilities` · `ComputeBuffer`/`ComputeBufferView` · `ComputeKernel` · `ComputeQueue` · `ComputeCommandList` · `ComputeEvent` ·
  `ComputeFence` · `ComputeResult<T>`/`Status`/`ComputeError` (예외 없음). ABI 인라인 네임스페이스 `computoryta::abi_v0_1`.
- **CPU 백엔드**: CPU 를 하나의 장치로 노출 — GPU 와 같은 Buffer · Kernel · CommandList · Event 코드로 실행 (CPU Fallback).
  CPU 커널 함수 등록, 내장 커널의 CPU 구현.
- **CPU 병렬 알고리즘**: `parallel_for` · `parallel_for_range` · `parallel_for_each` · `parallel_transform` · `parallel_reduce` ·
  `parallel_scan` (포함 · 제외) · `parallel_sort` · `parallel_invoke` · `parallel_batch`, `PartitionPolicy` (청크 자동/수동 · 작은 작업 순차),
  `CpuExecutor` (Axiontela JobSystem 위, 하드웨어 스레드 · 물리 코어 · 캐시 라인 탐지, False Sharing 방지 패딩).
- **SIMD**: CPUID + XGETBV (OS 의 YMM/ZMM 상태) 런타임 탐지, 백엔드별 번역 단위 (Scalar · SSE2 · SSE4.1 · AVX · AVX2+FMA ·
  AVX-512F · NEON), 자동 선택 · 수동 지정 · `COMPUTORYTA_SIMD` 환경 변수, 정렬/비정렬 · 꼬리 원소 · 마스크 (compare/select) ·
  add/sub/mul/div/min/max/clamp/abs/sqrt/fma · dot/sum/min/max 축약 · 4×4 변환 · copy/fill · i32/f16/u8 변환. 수치 모드 Strict/Default/Fast.
- **Direct3D 12 백엔드**: 어댑터 열거 (선택적 WARP) · 기능 · 한도 · 메모리 예산 조회, 루트 상수 + 루트 UAV 바인딩, PSO 캐시,
  DXIL · DXBC · 실행 시 HLSL (d3dcompiler_47) 커널, Dispatch · ExecuteIndirect, 업로드/다운로드 스테이징 풀 · 장치 간 복사 · Fill,
  자동 자원 상태 전이 · UAV 배리어, Fence 기반 완료 스레드, GPU 타임스탬프, 장치 손실 감지, Debug Layer, 외부 `ID3D12Device` 채택
  (Graphoryta 상호운용 훅), UMA 장치의 `Shared` 메모리. 내장 커널을 빌드 시 dxc 로 DXIL 로 컴파일해 라이브러리에 넣는다.
- **내장 커널** (CPU · GPU): fill_u32 · vector_add_f32 · vector_mul_f32 · saxpy_f32 · matmul_f32 (16×16 타일) · reduce_sum_f32 · conv3x3_f32.
- **실행 정책**: Sequential · Parallel · SIMD · ParallelSIMD · GPU · Auto — `choosePolicy` 비용 모델과 결정 이유 문자열,
  `ComputeOps` (add · mul · fma · dot · sum · prefixSum · matmul · conv3x3).
- **비동기**: submit · poll · wait · waitFor · `waitAll` · `waitAny` · 완료 콜백 · 큐 간 Event 의존 · Fence signal/wait ·
  시작 전 제출 취소 (실행 중 취소는 지원하지 않는다고 기능 플래그로 보고) · 자원 수명 (제출이 Buffer · Kernel 을 붙잡는다).
- **Compute Graph**: CPU · 연산 · 복사 · 동기화 · 배리어 노드, DAG 위상 정렬 · 순환 검출 · 독립 노드 병렬 실행 · 자원 접근 선언으로
  의존 자동 생성 · 실패 전파 (후속 노드 Skipped) · 재사용 · 노드별 결과/시간.
- **메모리**: `ComputeMemoryUsage` (DeviceLocal · Upload · Readback · Shared) · `ComputeBufferUsage` · 정렬 할당 · Map/Unmap ·
  `ComputeMemoryPool` (크기 등급별 재사용) · 장치별 사용량 통계.
- **프로파일링**: 제출별 큐 대기 · 실행 · 장치 시간 · 복사 바이트 · Dispatch 수, `ComputeProfiler` 요약.
  `COMPUTORYTA_ENABLE_PROFILING=OFF` 면 측정 코드가 빌드에서 빠진다.
- **C ABI** (`computoryta_c`): 불투명 핸들 · `struct_size` 버전 · `CPTY_ABI_VERSION` 1 · 오류 코드 + 스레드별 메시지 · 예외 차단.
- **시험**: core · cpu · simd (+ 강제 스칼라) · graph · gpu (하드웨어) · gpu (WARP) · C ABI, GPU 가 없으면 Skipped (종료 코드 77).
- **샘플 9개 · 벤치마크** (`computoryta_bench`, 1K – 10M, CPU 정책별 · GPU 커널 전용 vs 전송 포함 · Auto 결정).
- **빌드 · 패키지**: CMake 프리셋 (Windows MSVC/clang-cl/ASan · Linux GCC/Clang/ASan/TSan · macOS), `find_package(Computoryta)`,
  `tools/package.cmake` (Debug + Release · Axiontela 동봉 · 체크섬), `tools/test_consumer.cmake`, GitHub Actions 워크플로.

### 수정 (개발 중 발견)
- 이벤트 완료 직후 제출이 Buffer 참조를 잠시 쥐고 있던 경쟁 상태 — Event 를 끝내기 전에 명령 스냅샷 · 스테이징을 놓는다.
- `ComputeEvent::wait()` 가 완료 콜백보다 먼저 돌아올 수 있던 문제 — 이제 콜백이 모두 끝난 뒤 돌아온다.
- Auto 정책이 메모리 대역 한계 연산의 작은 크기에서 SIMD 대신 Sequential 을 고르던 문제.
- MSVC 소비자 (시스템 코드 페이지 949) 에서 공개 헤더의 UTF-8 주석이 줄을 깨뜨리던 문제 — `/utf-8` 을 INTERFACE 로 전파.
- 설치 패키지가 실제로 연결한 Axiontela 버전 대신 잠금 파일 버전을 요구하던 문제 (SOURCE 모드 빌드의 소비자 `find_package` 실패).
- CMake 3.28 에서 configure 가 실패하던 문제 (`$<CXX_COMPILER_FRONTEND_VARIANT>` 는 3.30+).
- 시험 매크로 `CHECK_ERR` 가 MSVC 에서 오류 코드를 제대로 비교하지 않던 문제. GCC 14 `-Werror` 경고 정리.

### 알려진 제한
- Vulkan · Metal 백엔드 없음 (0.2.0). Linux · macOS 에서는 CPU 장치만 있다.
- GPU prefix sum (scan) 커널 없음 — `ComputeOps::prefixSum(Gpu)` 는 `Unsupported`.
- 호스트↔장치 전송 경로가 최적화되지 않았다 (실측 3.2 – 5.1 GB/s, PCIe 3.0 x16 이론치보다 낮다). BENCHMARKS.md §5.
- `simd::copy` 는 큰 크기에서 `std::memcpy` 보다 느리다 (비시간적 저장 미사용).
- Auto 비용 모델 상수는 개발 기계 한 대의 실측으로 맞췄다.
