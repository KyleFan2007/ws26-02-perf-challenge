# KyleFan2007 — Operation LegacyFlow

## Stack
- `pytorch/2.6-cu124`
- `cuda/12.4`
- Tesla V100 PCIe 32 GB (sm_70), 4 vCPUs

## Approach
- Replace the scalar four-loop score calculation with two FP64 GEMMs. Compute row-wise stable softmax, weighted features, and squared L2 energy with CUDA PyTorch.
- Use `index_add_` on flattened grid indices so that duplicate particle coordinates accumulate.
- Fuse one periodic five-point reaction-diffusion step into a native FP64 CUDA kernel, with one thread per cell and two device buffers. Launch successive steps in the current PyTorch CUDA stream, without per-step explicit host synchronization.
- Keep intermediates on the device and return both required NumPy float64 arrays. No hardcoded workload shapes, output caching, or external downloads.

## Public results

Independent validation on one Tesla V100 PCIe 32 GB, using the four supplied public references and the repository's `spec.check_accuracy`:

| Case | Status | Max abs. error | Max rel. error | Median wall time |
|---|---|---:|---:|---:|
| smoke | PASS | 7.11e-15 | 8.65e-16 | 0.372 ms |
| public_small | PASS | 2.84e-14 | 1.53e-13 | 0.462 ms |
| public_medium | PASS | 1.14e-13 | 5.82e-13 | 0.602 ms |
| public_bench | PASS | 1.14e-13 | 3.08e-12 | 3.164 ms |

Timings are medians of seven fresh-seeded runs per workload (after warmup), including host-device transfers and CUDA synchronization, from a separate comparison harness. The corresponding PyTorch-only public_bench median was 5.932 ms (1.88x overall speedup). This is a public-suite experiment, not the official leaderboard score or an `eval.py --suite public --trials 5` result for the fused build.

Additional reference checks passed for duplicate coordinates, zero/odd/even steps, 2x2 periodic grids, non-square grids, and single-particle/single-feature inputs.

## Reproduction

On a compute node, load the modules listed in `modules.txt`. From the repository root:

```bash
python3 eval.py --solution submissions/KyleFan2007/solution.py --suite public --trials 5
```

The evaluator runs the included `build.sh` to compile the shared library. No binaries are committed.

## AI usage

ChatGPT assisted with algorithm explanations, code implementation, debugging, and independent V100 benchmarking during the training exercise.
