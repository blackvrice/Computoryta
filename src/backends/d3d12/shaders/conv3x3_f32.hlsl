// BuiltinKernel::Conv3x3F32 — u2 = conv(u0[HxW], u1[9]), 가장자리 clamp. consts {u32 W, u32 H}.
// dispatch (ceil(W/16), ceil(H/16)), group 16x16. 누적 순서는 CPU 구현과 같다 (dy, dx 순).
cbuffer Constants : register(b0) { uint W; uint H; };
RWStructuredBuffer<float> img : register(u0);
RWStructuredBuffer<float> kern : register(u1);
RWStructuredBuffer<float> outImg : register(u2);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= W || id.y >= H) {
        return;
    }
    precise float acc = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        const uint yy = (uint)clamp((int)id.y + dy, 0, (int)H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const uint xx = (uint)clamp((int)id.x + dx, 0, (int)W - 1);
            precise float p = img[yy * W + xx] * kern[(dy + 1) * 3 + (dx + 1)];
            acc = acc + p;
        }
    }
    outImg[id.y * W + id.x] = acc;
}
