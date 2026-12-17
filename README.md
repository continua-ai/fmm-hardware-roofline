# Fast Matrix Multiplication Hardware Roofline (CUDA & Cloud TPU v5e)

A compact, reproducible cross-hardware roofline benchmark measuring exact integer-coefficient fast matrix multiplication schemes (`<4,4,5>` rank 61, `<4,5,5>` rank 76, `<5,5,5>` rank 93) fused into single-pass CUDA linear-combination kernels against NVIDIA `cuBLAS` (L4, L40S) and Google Cloud TPU v5e XLA MXUs.

**Scope & Prior Work:** Beating vendor GEMM on GPUs with Strassen-family schemes is well established in prior systems work (e.g., *Strassen's Algorithm Reloaded*, *FalconGEMM* [`arXiv:2605.06057`], and recent calibrated multi-scheme planners [`arXiv:2611.38484`]). This repo provides a minimal standalone comparison across **FP64, FP32, TF32, and Cloud TPU v5e BF16** showing both where exact `<5,5,5>` rank-93 wins today (dense FP64 and large FP32 HPC workloads) and where it **loses** (Tensor Core TF32 and TPU v5e BF16, where HBM traffic for intermediate block linear combinations outweighs the 25.6% FLOP savings unless fused into on-chip SRAM epilogues, and BF16 loses ~1.5% relative accuracy to cancellation).

## Measured Results (`<5,5,5>` Rank 93 — 93 vs. 125 Block Multiplies)

| Hardware | Precision | Shape | Baseline (`cuBLAS` / XLA) | Fused `<5,5,5>` R=93 | Speedup | Rel. Frobenius Error |
|---|---|---|---:|---:|---:|---:|
| NVIDIA L4 | FP64 | `10240 × 10240` | `5184.4 ms` | `4113.5 ms` | **1.26×** | `8.44e-15` |
| NVIDIA L4 | FP32 | `15360 × 15360` | `711.6 ms` | `625.8 ms` | **1.14×** | `5.54e-06` |
| NVIDIA L40S (2-stream) | FP32 | `20480 × 20480` | `461.0 ms` | `399.5 ms` | **1.15×** | `4.26e-06` |
| NVIDIA L40S (2-stream) | TF32 | `20480 × 20480` | `186.8 ms` | `230.2 ms` | 0.81× | `1.50e-03` |
| Cloud TPU v5e | FP32 (`HIGHEST`) | `10240 × 10240` | `69.2 ms` | `91.0 ms` | 0.76× | `1.04e-06` |
| Cloud TPU v5e | BF16 | `15360 × 15360` | `38.7 ms` | `70.2 ms` | 0.55× | `1.47e-02` |

`<4,4,5>` rank 61 on NVIDIA L4 FP64 (`8192 × 8192` × `8192 × 10240`): `3321.9 ms` (`cuBLAS`) → **`2686.8 ms` (`1.24×`, rel. error `7.42e-15`)**.

## Build (CUDA 13.5+)

```bash
nvcc -O3 -std=c++20 -arch=sm_89 cuda/fused_fmm_gemm_vs_cublas.cu -lcublas -o fused_fmm_fp64
nvcc -O3 -std=c++20 -arch=sm_89 cuda/l40s_l2_tf32_fp16_bench.cu -lcublas -o fused_fmm_l40s
```

Exact integer schemes (`N M P R` followed by `R` flattened integer `U`, `V`, `W` triples) are loaded from public exact-$\mathbb{Z}$ factorizations (`sedoglavic/FastMatrixMultiplication-perminov`).
