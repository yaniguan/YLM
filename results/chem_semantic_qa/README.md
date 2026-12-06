# ChemSemanticQA: Functional-Group & Chemical-Role TensorQA (`scripts/67_chem_semantic_benchmark.py`)

Molecule-disjoint QM9 GFN2-xTB splits (`3` data seeds x `3` model seeds = `9` runs/arm), evaluated under `K=32` random O(3) rotations + improper reflections (`text_encoder=matscibert`).
Queries refer to atoms purely by organic functional-group chemistry (*carbonyl*, *hydroxyl*, *epoxide*, *acyclic ether*, *nitrile*, *amine*) and unseen held-out chemical terminology (*acyl*, *oxirane*, *carbinol -OH*, *cyano*, *dialkyl alkoxy*) plus compositional bond differences/projections — without rigid `the <element> atom bonded to ...` syntax.

## Supervision: `matched`

| Interface | `chem_id_single` cos [95% CI] | `chem_ood_single` cos [95% CI] | `chem_ood_comp` cos [95% CI] | `chem_ood_single` MAE | O(3) eq err | Parse rate |
|---|---:|---:|---:|---:|---:|---:|
| Zero vector (`pred = [0, 0, 0]`) | `undefined` (MAE `0.0432`) | `undefined` (MAE `0.0432`) | `undefined` (MAE `0.0600`) | `0.0432` | `0` | n/a |
| Rule parser v0 (`src/parse_question.py`) | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0432 | 0.00e+00 | 0.000 |
| Rule parser + OOD synonyms (`rule_exec+syn`) | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0432 | 0.00e+00 | 0.000 |
| Scalar invariants + MatSciBERT (rot-aug MLP) | 0.0002 [-0.0009, 0.0014] | 0.0002 [-0.0009, 0.0014] | -0.0002 [-0.0013, 0.0009] | 0.0432 | 1.32e+00 | learned |
| EquiLLM-style invariant bridge + `1o` (single ptr) | 0.7210 [0.7134, 0.7283] | 0.4798 [0.4705, 0.4895] | 0.3537 [0.3427, 0.3640] | 0.0323 | 5.07e-06 | learned |
| Contextual `ProgModel` + exact O(3) executor | 0.8511 [0.8461, 0.8553] | 0.7073 [0.6996, 0.7160] | 0.6272 [0.6179, 0.6365] | 0.0246 | 4.34e-06 | learned |
| **Contextual YLM Option C (`channelwise`)** | 0.9701 [0.9683, 0.9719] | 0.8305 [0.8246, 0.8369] | 0.6574 [0.6479, 0.6668] | 0.0146 | 4.63e-06 | learned |

## Supervision: `output_only`

| Interface | `chem_id_single` cos [95% CI] | `chem_ood_single` cos [95% CI] | `chem_ood_comp` cos [95% CI] | `chem_ood_single` MAE | O(3) eq err | Parse rate |
|---|---:|---:|---:|---:|---:|---:|
| Zero vector (`pred = [0, 0, 0]`) | `undefined` (MAE `0.0432`) | `undefined` (MAE `0.0432`) | `undefined` (MAE `0.0600`) | `0.0432` | `0` | n/a |
| Rule parser v0 (`src/parse_question.py`) | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0432 | 0.00e+00 | 0.000 |
| Rule parser + OOD synonyms (`rule_exec+syn`) | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0432 | 0.00e+00 | 0.000 |
| Scalar invariants + MatSciBERT (rot-aug MLP) | 0.0002 [-0.0009, 0.0013] | 0.0002 [-0.0009, 0.0013] | 0.0007 [-0.0004, 0.0018] | 0.0432 | 1.33e+00 | learned |
| EquiLLM-style invariant bridge + `1o` (single ptr) | 0.2813 [0.2692, 0.2909] | 0.1895 [0.1775, 0.1998] | 0.3575 [0.3474, 0.3668] | 0.0414 | 5.16e-06 | learned |
| Contextual `ProgModel` + exact O(3) executor | 0.1623 [0.1541, 0.1706] | 0.1218 [0.1142, 0.1300] | 0.1429 [0.1342, 0.1503] | 0.0970 | 3.34e-05 | learned |
| **Contextual YLM Option C (`channelwise`)** | 0.7012 [0.6939, 0.7084] | 0.4337 [0.4234, 0.4439] | 0.5104 [0.5006, 0.5196] | 0.0336 | 1.90e-05 | learned |
