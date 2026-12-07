# Repository Guide

## Files and Directories

| Directory | Files and contents |
|---|---|
| `activation_extraction/` | `extract_full_v1.py` computes multilingual neuron activation statistics; `full_v1.sbatch` configures a GPU job; `submit_full_v1.sh` submits the language-specific extraction jobs. |
| `activation_extraction/result/<language>/` | `activation_stats.pt` stores activation counts, sums, probabilities, and means; `input_inventory.json` records input coverage and token counts; `summary.json` records extraction settings and validation results. Each language has its own directory. |
| `lape_identification/` | `compute_lape_v1.py` computes LAPE and selects language-specific neurons; `lape_v1.sbatch` submits the calculation job. |
| `lape_identification/result/` | `neurons/<language>.json` lists selected neuron indices by layer for each of the 20 languages; `target_neurons.json` collects the 10 target-language sets; `overlap.json` records pairwise intersection counts; `summary.json` records thresholds and selection counts; `reference_check.json` records checks against the reference calculation. |
| `v3/`, `v4/`, `v5/` | Each contains its corresponding `steering_smoke_vN.py` implementation and `.sbatch` submission script, plus the generation files described below. |
| `v6/` | `steering_v6.py` and `steering_v6.sbatch` implement and submit the ten-question experiment, alongside its generation files. |
| `v6-evaluate/` | `evaluate_v6.py` checks the generated data, calls the upstream official evaluator for each condition, and aggregates scores; `evaluate_v6.sbatch` configures and submits evaluation. |
| `v6-evaluate/result/` | `comparison_scores.json` stores the five-condition metric comparison and evaluation checks; `comparison_scores.txt` presents the score table; `manifest.json` records evaluation inputs, model versions, and settings. |
| Each evaluation condition directory | `scores.json` and `scores.md` contain official aggregate LFS, OR, LQ, and LSS scores; `command.json` records the executed command; `evaluate.log` records execution messages. These are not per-question judge reports. |


In `v3/`–`v6/`, `config.json` records the model, inputs, and generation/intervention settings; `summary.json` records engineering checks and generation completion statistics. An engineering `PASS` does not establish successful language steering.

V3–V6 aim to test the effectiveness of the four LAPE intervention methods on Tiny Aya Global using English-to-Swahili language steering, progressively increasing the generation limit from 128 to 1024 tokens and the number of questions from 3 to 10.

V7 extends the experiment to all 100 language pairs using the same 10 questions (in their corresponding source languages) and the same experimental settings as V6. Generation is still in progress, and V7 results are not yet included.

**The same `comparison` filename has different contents in each version:**

| Files | Contents |
|---|---|
| `v3/comparison.json` and `.txt` | Three questions: control versus replacement, with a 128-token generation cap. |
| `v4/comparison.json` and `.txt` | The same three questions across five conditions, with a 128-token cap. Controls are regenerated and checked against V3; replacement outputs are reused from V3; the other three interventions are newly generated. |
| `v5/comparison.json` and `.txt` | Three questions across five freshly generated conditions, with a 1024-token cap. |
| `v6/comparison.json` and `.txt` | Ten questions across five freshly generated conditions: 50 answers, with a 1024-token cap. |

JSON provides structured data; TXT provides a readable presentation. `comparison.json` contains answers, whereas `comparison_scores.json` contains aggregate evaluation metrics. The generation JSON schema also differs between V3 and later versions.

**Additional files required by the original scripts:** V4 reads V3's `control/en_to_sw.json` and `replacement_alpha1/en_to_sw.json`. V6 evaluation reads `input_manifest.json` and `<condition>/en_to_sw.json` for all five conditions from the V6 generation directory. These files are not shown in the current archive screenshots and should be added for direct script reuse. Comparison summaries do not replace them; archived execution paths also require adaptation.

## LAPE Calculation

For all calculation formulas, refer to the [CLaS-Bench paper](https://aclanthology.org/2026.findings-acl.1086/) and its reference implementations for [LAPE identification](https://github.com/d-gurgurov/CLaS-Bench/blob/main/CLaS-Bench/identification/lape_identify.py) and [neuron intervention](https://github.com/d-gurgurov/CLaS-Bench/blob/main/CLaS-Bench/3-lape_generate.py).

## Four Intervention Methods

- Additive (`additive_alpha1`)
- Replacement (`replacement_alpha1`)
- Source Zero + Additive (`additive_source_zero_alpha1`)
- Source Zero + Replacement (`replacement_source_zero_alpha1`)
