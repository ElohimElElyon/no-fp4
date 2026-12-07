# no-fp4

Single-header CUDA primitives decoding `FP4` (`E2M1`) onto `HFMA2` or `dp4a`, with `NVFP4` (`UE4M3`) and `MXFP4` (`E8M0`) block scales for GPUs without native `FP4`.

## Usage

```cuda
#include "no_fp4.cuh"

__device__ float dot_nvfp4_block(
    uint32_t w_fp4x8, half2 a01, half2 a23, half2 a45, half2 a67, uint8_t d_ue4m3
) {
    // Pre-scale activations by 2^8 so raw weights (* 2^-14) avoid FP16 subnormal underflow.
    const half2 pre = __float2half2_rn(256.0f);
    half2 lo01, lo23, hi01, hi23;
    no_fp4_e2m1x8_to_half2x4_raw(w_fp4x8, lo01, lo23, hi01, hi23);

    half2 acc = __hmul2(lo01, __hmul2(a01, pre));
    acc = __hfma2(lo23, __hmul2(a23, pre), acc);
    acc = __hfma2(hi01, __hmul2(a45, pre), acc);
    acc = __hfma2(hi23, __hmul2(a67, pre), acc);

    // Undo 2^-14 * 2^8 = 2^-6 alongside the block scale.
    const float2 f = __half22float2(acc);
    return (f.x + f.y) * (64.0f * no_fp4_ue4m3_to_float(d_ue4m3));
}
```

## API

| Function | Output / Behavior |
| :--- | :--- |
| `no_fp4_e2m1x8_to_half2x4_eo_raw(u, lo_e, lo_o, hi_e, hi_o)` | 13-ALU zero-PRMT even/odd unpack (`half2 * 2^-14`) |
| `no_fp4_e2m1x8_to_half2x4_raw(u, lo01, lo23, hi01, hi23)` | 11-ALU in-order unpack (`half2 * 2^-14`) |
| `no_fp4_e2m1x8_to_half2x4(u, lo01, lo23, hi01, hi23)` | Exact in-order `4x half2` (`sm_61`-safe) |
| `no_fp4_e2m1x4_to_s8x4_x2(u16)` | 6-ALU PRMT-LUT to `4x int8` (`2 * E2M1`, zero FP16 ops) |
| `no_fp4_dp4a_e2m1x8(w_fp4x8, a0, a1, acc = 0)` | `sm_61+` `dp4a` dot (`2x` scaled; multiply sum by `0.5f`) |
| `no_fp4_ue4m3_to_float(x)` | NVFP4 unsigned `E4M3` scale to `float` |
| `no_fp4_ue4m3x4_to_half2x2_eo_raw(d4, even, odd)` | 4-ALU packed `4x UE4M3` scales to `2x half2 * 2^-8` |
| `no_fp4_e8m0_to_float(e)` | MXFP4 `E8M0` scale to `float` (exact subnormal) |
| `no_fp4_e8m0_to_float_ftz(e)` | 1-SHL `E8M0` scale to `float` (`e == 0 -> 0.0f`) |

Header: [include/no_fp4.cuh](include/no_fp4.cuh)
