// BuiltinKernel::ReduceSumF32 — u1[g] = sum(u0[g*512 .. g*512+511] ∩ [0, n)). consts {u32 n}, group 256.
// 합산 순서가 CPU 구현 (순차) 과 다르다 — 결과는 부동소수점 반올림만큼 다를 수 있다 (docs/NUMERICS.md).
cbuffer Constants : register(b0) { uint n; };
RWStructuredBuffer<float> src : register(u0);
RWStructuredBuffer<float> partial : register(u1);

groupshared float s[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    const uint base = gid.x * 512 + tid.x;
    float v = 0.0f;
    if (base < n) {
        v = src[base];
    }
    if (base + 256 < n) {
        v += src[base + 256];
    }
    s[tid.x] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid.x < stride) {
            s[tid.x] += s[tid.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0) {
        partial[gid.x] = s[0];
    }
}
