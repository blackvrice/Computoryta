// BuiltinKernel::FillU32 — u0[i] = value (i < n). consts {u32 n, u32 value}, group 256.
cbuffer Constants : register(b0) { uint n; uint value; };
RWStructuredBuffer<uint> dst : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < n) {
        dst[id.x] = value;
    }
}
