// BuiltinKernel::VectorMulF32 — u2 = u0 * u1. consts {u32 n}, group 256.
cbuffer Constants : register(b0) { uint n; };
RWStructuredBuffer<float> a : register(u0);
RWStructuredBuffer<float> b : register(u1);
RWStructuredBuffer<float> c : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < n) {
        c[id.x] = a[id.x] * b[id.x];
    }
}
