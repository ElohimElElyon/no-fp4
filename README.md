<div align="center">

# `no-fp4`

Single-header CUDA primitives for `FP4` (`E2M1`) bit-level decoding onto dual-`FP16` (`HFMA2`) and `NVFP4` / `MXFP4` block scales on pre-Blackwell GPUs (`sm_60`, `sm_75`).

<img src="assets/banner.png" width="420" alt="no-fp4">

</div>

## How It Works

- Shifting each `E2M1` nibble `[s:e1:e0:m0]` into `FP16` bits `[15, 11..9]` decodes 8 values into `4x half2 * 2^-14` with zero LUTs, zero branches, and zero `NaN`/`Inf`.
- Subnormal `+-0.5 * 2^-14` runs at full throughput on `sm_60` / `sm_75` `HFMA2`, letting kernels fold `2^14` (`16384`) into block scales.
- The even/odd path (`_eo_raw`) uses zero `PRMT` instructions for dual-issue overlap with `HFMA2`.

## Usage

```cuda
#include "no_fp4.cuh"

// Zero-PRMT even/odd unpack: (b0, b2) and (b1, b3) pairs * 2^-14
half2 lo_e, lo_o, hi_e, hi_o;
no_fp4_e2m1x8_to_half2x4_eo_raw(u32, lo_e, lo_o, hi_e, hi_o);

// In-order unpack: (b0, b1) and (b2, b3) pairs, scaled to exact FP16
half2 lo01, lo23, hi01, hi23;
no_fp4_e2m1x8_to_half2x4(u32, lo01, lo23, hi01, hi23);

// Microscaling block scales
float s_nv = no_fp4_ue4m3_to_float(scale_u8); // NVFP4 UE4M3
float s_mx = no_fp4_e8m0_to_float(exp_u8);    // MXFP4 E8M0
```

## API

| Function | Description |
| --- | --- |
| `no_fp4_e2m1x8_to_half2x4_eo_raw` | Zero-`PRMT` even/odd unpack of 8 `E2M1` nibbles to `4x half2 * 2^-14` |
| `no_fp4_e2m1x8_to_half2x4_raw` | In-order unpack of 8 `E2M1` nibbles to `4x half2 * 2^-14` |
| `no_fp4_e2m1x8_to_half2x4` | Exact in-order unpack of 8 `E2M1` nibbles to `4x half2` (`* 16384`) |
| `no_fp4_ue4m3_to_float` | `NVFP4` unsigned `E4M3` block scale to `float` (`0x7F`/`0xFF` -> `0.0f`) |
| `no_fp4_e8m0_to_float` | `MXFP4` `E8M0` exponent-only block scale to `float` (`0` -> `2^-127`) |

Header: [include/no_fp4.cuh](include/no_fp4.cuh) | License: [MIT](LICENSE)
