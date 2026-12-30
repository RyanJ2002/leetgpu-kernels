# LeetGPU Kernels

CUDA solutions to [LeetGPU](https://leetgpu.com) problems, each with a written performance analysis: an upper-bound estimate before any code, one change per version, and a calculation that explains every measured difference — including the ones where the optimization did nothing.

All measurements are on a single **NVIDIA GeForce RTX 4090** (sm_89). Raw benchmark output for every number is kept in each problem's `results/` folder.

## Results

| # | Problem | Category | Best version | Result (RTX 4090) | Key finding |
|---|---|---|---|---|---|
| 01 | [Vector Addition](leetgpu/01-vector-add) | Element-wise | — | pending | — |
| 02 | [ReLU](leetgpu/02-relu) | Element-wise | v1 | 220.9 µs · 98.8% of copy ceiling | float4 gives no gain: the naive kernel already has enough bytes in flight (Little's law). Few long-lived blocks cost 2.3% via the tail effect. |
| 03 | [Matrix Transpose](leetgpu/03-matrix-transpose) | Data movement | v2 / v3 | 400.4 µs · 91.0% of copy ceiling | Shared-memory tiling is 3.0× faster than naive. Padding removes a real 32-way bank conflict but gives 0% — the shared-memory pipeline is only ~33% busy. |
| 04 | [Reduction](leetgpu/04-reduction) | Reduction | v3 | 28.4 µs kernel (cold) · 64.5% of DRAM ceiling | Same-address atomic serialization (~1.5 ns each) dominates; coarsening is 2.9× faster when L2-resident. The cold number is likely inflated by the benchmark's own L2 flush (pending). |

"Copy ceiling" is the bandwidth of a plain copy kernel measured on the same GPU (917–923 GB/s, ~91% of spec), used instead of the spec sheet value.

## Method

1. **Estimate the bound first** — bytes moved, FLOPs, arithmetic intensity vs. the ridge point, and t_min — and write down a prediction.
2. **One change per version**, same block shape and work per thread wherever possible, so each difference has a single cause.
3. **Explain every difference with arithmetic**: list candidate causes, rule them in or out with numbers (in-flight bytes, sector counts, instruction occupancy, waves, bank-conflict ways), state the conclusion and how to verify it.
4. **Keep predictions that turned out wrong** and say what corrected them.

Details: [docs/methodology.md](docs/methodology.md) · Hardware constants and measured baselines: [docs/hardware.md](docs/hardware.md)

## Layout

```
leetgpu/<nn>-<problem>/
├── README.md      analysis
├── v1.cu v2.cu …  one file per version (LeetGPU solve() signature)
├── bench.cu       local correctness + timing harness
├── variants.txt   optional: extra build variants (e.g. -DTHREADS=512)
└── results/       raw output: <gpu>_<date>_<commit>.txt
```

## Run

```bash
./scripts/run.sh leetgpu/02-relu          # default -arch=sm_89
./scripts/run.sh leetgpu/02-relu sm_90    # another GPU
```

Each run compiles every version, runs the harness, and writes the output plus GPU, driver, CUDA version and commit hash to `results/`.

## Notes

Developed with AI assistance (Claude) as a study partner; all benchmarks were run on a lab RTX 4090.
<!-- 上面這句請改成實際的分工方式 -->

Solutions to weekly challenges are published only after the challenge week ends.
