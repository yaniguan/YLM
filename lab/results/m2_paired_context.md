# M2 Paired Evaluation: OCSR `molecule_context/v1` + WignerFlow `[physics]` Context (`#65`)

- **Date**: `2026-11-28` | **Git commit**: `63ecd71` | **GPU**: `NVIDIA L40S`
- **Items**: `129` chemical-naming protocol items (`122` with `status=ok` OCSR `ouroboros.molecule_context/v1` SMILES blocks from [`ocsr_molecule_context_v1.jsonl`](m2/ocsr_molecule_context_v1.jsonl); `4` argon items receiving real `WignerFlow` `argon_flow_v0.pt` `[physics]` rollout lines; non-argon systems cleanly refused/omitted).
- **Decoding**: identical greedy decoding (`temperature = 0.0`, `do_sample = False`) on both arms.

| Model | N | Without Block (95% CI) | With OCSR + `[physics]` Block (95% CI) | Paired Delta (95% CI) | Win / Lose | McNemar p (2-sided) | Order Pairwise (No -> With) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | 129 | 30.2% [22.5%, 38.8%] | 29.5% [21.7%, 37.2%] | -0.8% [-7.0%, +5.4%] | +8 / -9 | 1.0000 | 67.8% -> 67.4% |
| `Qwen/Qwen3-8B` | 129 | 51.9% [43.4%, 60.5%] | 41.1% [32.6%, 49.6%] | -10.9% [-17.8%, -3.9%] | +5 / -19 | 0.0066 | 82.7% -> 83.0% |

### Per-Task Paired Breakdown

| Model | Task | N | Without Block | With Block | Delta (95% CI) | McNemar p |
|---|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | `mcq` | 52 | 40.4% | 38.5% | -1.9% [-13.5%, +9.7%] | 1.0000 |
| `Qwen/Qwen3-1.7B` | `order` | 50 | 12.0% | 14.0% | +2.0% [-6.0%, +12.0%] | 1.0000 |
| `Qwen/Qwen3-1.7B` | `exact` | 27 | 44.4% | 40.7% | -3.7% [-11.1%, +0.0%] | 1.0000 |
| `Qwen/Qwen3-8B` | `mcq` | 52 | 67.3% | 40.4% | -26.9% [-40.4%, -11.5%] | 0.0013 |
| `Qwen/Qwen3-8B` | `order` | 50 | 36.0% | 34.0% | -2.0% [-8.0%, +4.0%] | 1.0000 |
| `Qwen/Qwen3-8B` | `exact` | 27 | 51.9% | 55.6% | +3.7% [-7.4%, +18.5%] | 1.0000 |
