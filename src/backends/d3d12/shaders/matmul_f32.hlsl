// BuiltinKernel::MatMulF32 — u2[MxN] = u0[MxK] * u1[KxN] (row-major). consts {u32 M, u32 N, u32 K}.
// dispatch (ceil(N/16), ceil(M/16)), group 16x16, groupshared 타일.
cbuffer Constants : register(b0) { uint M; uint N; uint K; };
RWStructuredBuffer<float> A : register(u0);
RWStructuredBuffer<float> B : register(u1);
RWStructuredBuffer<float> C : register(u2);

#define TILE 16
groupshared float sA[TILE][TILE];
groupshared float sB[TILE][TILE];

[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    const uint row = gid.y * TILE + tid.y;
    const uint col = gid.x * TILE + tid.x;
    float acc = 0.0f;
    for (uint t = 0; t < K; t += TILE) {
        const uint ak = t + tid.x;
        const uint bk = t + tid.y;
        sA[tid.y][tid.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        sB[tid.y][tid.x] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0; k < TILE; ++k) {
            acc += sA[tid.y][k] * sB[k][tid.x];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
