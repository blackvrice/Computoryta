# Roadmap

각 항목은 구현 · 시험 · 실측 결과가 있을 때 완료로 표시한다. "미검증" 플랫폼은 [docs/VERIFICATION.md](docs/VERIFICATION.md) 에서 관리한다.

## 0.1.0 — Compute Foundation (현재)

| 항목 | 상태 |
|---|---|
| 공통 Compute API · 장치 / 백엔드 추상화 | 완료 |
| CPU Scalar · CPU Parallel Compute | 완료 |
| 기본 SIMD Compute (x86 실행 검증, NEON · AVX-512 미실행) | 완료 (부분 검증) |
| CPU Memory · Buffer | 완료 |
| GPU Compute 백엔드 최소 1개 — Direct3D 12 | 완료 (NVIDIA · Intel · WARP) |
| 기본 Async Compute | 완료 |
| C ABI 초기 구현 | 완료 |
| Compute Graph (0.3.0 항목을 앞당겨 기본 구현) | 완료 |
| 시험 · 샘플 · 벤치마크 | 완료 |
| 바이너리 패키지 (windows-x64-msvc) | 완료 · 나머지 플랫폼 패키지는 CI 첫 실행 후 |

## 다음 우선순위 (0.1.x)

1. **CI 첫 실행** — Linux (GCC · Clang) · macOS · Windows ARM64 빌드 · 시험 결과 확인 및 수정. 이 환경에서 빌드하지 못한 코드 경로
   (비 Windows 플랫폼 탐지 코드 · NEON · GCC/Clang/Apple Clang 의 C++23 라이브러리 지원) 의 실제 검증.
2. AVX-512 · NEON 실기 검증 (AVX-512 CPU, ARM64 러너).
3. 호스트↔장치 전송 최적화 — 스테이징 크기 · 재사용, 큰 전송의 분할 · 겹치기 (실측 3.2 – 5.1 GB/s → 목표는 측정 후 설정).
4. MSVC ASan · Clang ASan/UBSan/TSan 실행.

## 0.2.0 — Cross-platform GPU Compute

- Vulkan Compute 백엔드 (Windows · Linux) — SPIR-V 내장 커널, 같은 바인딩 규약 (set 0 storage buffer · push constants)
- Metal Compute 백엔드 (macOS) — metallib 내장 커널
- GPU Memory Pool (장치 메모리 부분 할당), GPU Shader Cache (디스크)
- Queue · 동기화 개선 (복사 전용 큐, 타임라인 세마포)
- Graphoryta 선택적 상호운용 계층 완성 (공유 자원 · 큐 간 동기화)
- GPU scan 커널

## 0.3.0 — Advanced Compute

- Compute Graph 확장: GPU 노드 간 자동 배리어 병합 · Buffer 재사용 · 메모리 수명 분석
- 자동 백엔드 선택 개선 · CPU 와 GPU 동시 실행 · 전송과 연산 겹치기 · 불필요한 복사 제거

## 0.4.0 — Compute Optimization

- 고급 SIMD (SVE / SVE2 커널, AVX-512 전용 경로 확대, Gather/Scatter)
- NUMA 인식 작업 배치 · 하이브리드 코어 (P/E) 인식 분할
- Kernel Fusion · 복수 GPU 지원 개선
- 실행 시 짧은 실측으로 Auto 비용 모델 상수를 보정 (현재는 고정 기본값)

## 0.5.0 — Extensible Compute Platform

- 백엔드 등록 인터페이스 공개 · CUDA · HIP 선택적 지원 검토 · OpenCL · WebGPU 검토
- 머신러닝 · 과학 연산 SDK 연동

## 1.0.0 — Production Release

- 공개 C++ API · C ABI 동결 및 장기 버전 정책 · 크로스 플랫폼 실기 검증 · 메모리 / 스레드 안전성 검증 · 완전한 API 문서
