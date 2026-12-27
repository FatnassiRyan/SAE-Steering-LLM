# Unveiling Language-Specific Features in Large Language Models via Sparse Autoencoders

[![arXiv](https://img.shields.io/badge/arXiv-2505.05111-b31b1b.svg)](https://arxiv.org/abs/2505.05111)
[![Conference](https://img.shields.io/badge/ACL-2025-4b44ce.svg)](https://www.2025.aclweb.org/)

This project is based on the official implementation of
**"Unveiling Language-Specific Features in Large Language Models via Sparse Autoencoders" (ACL 2025)**.

We reuse and extend the original repository available at:
https://github.com/Aatrox103/multilingual-llm-features

Our work builds upon this implementation to:

* reproduce experiments from **Section 6 of the paper**,
* implement additional evaluation pipelines,
* and explore the behavior of SAE-based language features under modified settings.

---

## Installation

```bash
git clone https://github.com/FatnassiRyan/nlp_SAE_Steering_LLM.git
cd your_repo
pip install -r requirements.txt
```

---

## Downloading Pre-trained SAEs

In our experiments, we only use the smallest available SAE model:

- gemma-scope-2b-pt-res

To reduce storage and computation, we specifically download the 16k-width version of the SAE:

```bash
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/gemma-scope-2b-pt-res",
    local_dir=download_path,
    allow_patterns="layer_*/width_16k/*",
    max_workers=4,
    resume_download=True
)
```
This significantly reduces disk usage while keeping the necessary components for our experiments.
---

## Original Pipeline

### 1. Latent Computation

```bash
python latent_computation.py \
  --model_name "gemma-2-2b" \
  --model_path YOUR_MODEL_PATH
```

---

### 2. Latent Analysis

```bash
python latent_analysis.py \
  --model_name "gemma-2-2b" \
  --model_path YOUR_MODEL_PATH
```

---

### 3. Code-Switching Analysis (Section 4)

Run functions inside `inference.py`:

* `code_switch_analysis()`
* `code_switch_analysis2()`

---

### 4. Feature Ablation (Section 5)

Run:

```bash
change_activation_print_ce_corpus_gen()
```

Then visualize using `plot.py`.

---

# Additions and Improvements

To improve clarity and reproducibility, we organized our additional experiments into dedicated folders according to the task, method, and configuration.

## 1. Section 6 Steering Experiments

All experiments related to our reproduction and extensions of **Section 6** are grouped under:

```bash
improvement_steering_vector/
```

This directory contains two main subfolders.

#### 1.1 Full Reproduction of Adversarial Language Identification

```bash
improvement_steering_vector/1_section6_full_reproduction_comparison/
```

Each subfolder corresponds to one experimental configuration, including:

- the model,
- the source and target languages,
- the selected layers,
- the number of prompts used to build the steering vector,
- the evaluation size,
- the top-k SAE features used for gating.

Example:

```bash
gemma-2-2b_fr_to_ar_L20_21_22_np30_ev20_topk2_pool-both/
```

Each experiment folder contains:

- `results.json`: raw numerical results,
- `tradeoff_plot.png` / `tradeoff_plot.pdf`: plots showing the trade-off between target-language steering performance and collateral damage on other languages.

This folder structure makes it easy to compare results across language pairs and layer choices.

#### 1.2 Soft-Gating / Soft-Mean Experiments

```bash
improvement_steering_vector/2_section6_soft_mean_overlay/
```

This part contains our experiments on the **soft-gating** idea, introduced as an extension of the binary SAE gating mechanism. Instead of applying steering only when the gate is strictly active, we scale the intervention strength continuously based on feature activation.

Each configuration stores:

- `soft_results.json`,
- `soft_mean_overlay_plot.png` / `soft_mean_overlay_plot.pdf`,
- `soft_results_mean_soft_only.png`.

These files allow direct comparison between:

- the original steering vector,
- the SAE-gated version,
- and several soft-gating parameter settings.

## 2. Dataset Files Used for Extended Experiments

The repository also contains the datasets used in our additional experiments:

```bash
data/
```

Important files include:

- `multilingual_data.jsonl`
- `multilingual_data_test.jsonl`
- `code_data.jsonl`
- `code_data_test.jsonl`
- `forced_code_switch.jsonl`

We also store structured language-pair evaluation files in:

```bash
data/multilingual_data_test_pairs/csv_data_files/
```

Examples:

```bash
fr_ar_100_TK_mixed9_filled.csv
vi_ar_100_TK_mixed9_filled.csv
```

These files are used for controlled multilingual and mixed-language evaluations.

## 3. Mixed-Language Token Detection Experiments

Our additional experiment on **local language switch detection** is organized under:

```bash
mixed_language_token_detection/
```

The main script is:

```bash
mixed_language_token_detection/mixed_lang_token_detection_binary.py
```

Results are stored in:

```bash
mixed_language_token_detection/results/
```

This folder is divided into three parts.

#### 3.1 Binary Detection Results

```bash
mixed_language_token_detection/results/binary_lang_detection/
```

Each subfolder corresponds to one configuration defined by:

- the language pair,
- the selected layer,
- the top-k number of SAE features.

Examples:

```bash
fr_ar_L20_top1/
fr_ar_L20_top2/
fr_ar_L20_top3/
vi_ar_L20_top2/
```

Each folder contains:

- `results.json`: overall results,
- `token_predictions.csv`: token-level predictions,
- `variant_metrics.csv`: aggregated metrics across variants,
- `variant_scores.png` / `variant_scores.pdf`: visual summaries.

#### 3.2 Heatmaps

```bash
mixed_language_token_detection/results/heatmaps/
```

This folder contains heatmaps summarizing performance across:

- inserted span size,
- inserted span position,
- top-k feature setting.

Examples:

- `arabic_inserted_heatmap.jpeg`
- `french_host_heatmap.jpeg`

#### 3.3 Token-Level Activation Curves

```bash
mixed_language_token_detection/results/token_level_activations/
```

These files show the activation curves of the selected SAE features across tokens for representative examples. They are useful for visualizing whether feature activation peaks around the inserted foreign-language span.

Examples:

- `row0_mix_3_middle_fr_to_ar.png`
- `row28_mix_1_early_fr_to_ar.png`
- `row7_mix_3_middle_fr_to_ar.png`

---

## 4. Cross-Lingual Continuation

```bash
python section6_continuation.py \
  --model gemma-2-2b \
  --model_path google/gemma-2-2b \
  --source_lan en \
  --target_lan fr \
  --layer 20 \
  --num_prompts 50 \
  --eval_size 30 \
  --max_new_tokens 50 \
  --lid_backend lingua \
  --save_dir ./results/section6_continuation
```

This script corresponds to the **Cross-Lingual Continuation task**,
where the model is steered to generate text in a different target language.

---

### Help

```bash
python section6_continuation.py --help
```

---

## 5. Plot Improvements

We added three functions in `plot.py`:

```python
plot_feature_activation_for_language
plot_monolinguality_across_layers
plot_monolinguality_top_features
```

The first two functions allow reproducing **Figure 1 and Figure 2** of the paper.
The third function provides additional analysis of top language-specific features.

---

### Across-Layer Analysis

`plot_monolinguality_across_layers` is an added function that:

* computes the average activation per language across layers
* extracts top-k language-specific features
* measures their strength (ν)
* and visualizes how these features evolve across layers

This provides a global view of how **monolingual representations are distributed throughout the network**.

---

We also added a main function in `plot.py`, allowing direct execution.

Example:

```bash
python plot.py \
  --model "gemma-2-2b" \
  --model_path google/gemma-2-2b \
  --target_lan 10
```

---

## 6. Exploring Limitations with Custom Dataset Extensions

To explore the limits of SAE-based language features, we introduce:

```bash
build_dataset.py
```

This script allows us to:

* add new languages (including lower-resource ones such as Swahili),
* remove some languages from the original dataset,
* and introduce controlled noise.

Removing languages enables us to study the effect of **changing the original language distribution** of the dataset.

---

### Adding Languages (FLORES+)

We use FLORES+:

https://huggingface.co/datasets/openlanguagedata/flores_plus

This allows us to extend the dataset with additional languages, including lower-resource ones (e.g. Swahili).

By introducing such languages, we can test the limitations of SAE-based language features, in particular their ability to generalize beyond well-represented languages.

Example:

```bash
python build_dataset.py \
  --add_langs sw
```

---

### Noisy French (fr_noisy)

```bash
python build_dataset.py \
  --add_noisy_fr
```

This creates a noisy version of French including:

* SMS shortcuts
* typographical errors
* accent removal
* OCR-like noise


This setup is used to evaluate the robustness of language-specific features when the input 

---

### Output Files

The script generates new datasets based on the original JSON files provided (`multilingual_data.jsonl` and `multilingual_data_test.jsonl`).

Example:

```bash
./data/multilingual_data_plus_it.jsonl
./data/multilingual_data_test_plus_it.jsonl
```

---

## 7. Example of Full Pipeline with Custom Dataset

Below are the steps to reproduce the experiments using a custom dataset generated with `build_dataset.py`.

When using a modified dataset, additional arguments must be specified (such as `--input`, `--input_test`, and `--sae_acts_path`) to ensure consistency across all steps of the pipeline.

---

### Step 1 — Generate dataset

```bash
python build_dataset.py \
  --add_langs it
```

---

### Step 2 — Latent computation

```bash
python latent_computation.py \
  --model "gemma-2-2b" \
  --model_path google/gemma-2-2b \
  --input ./data/multilingual_data_plus_it.jsonl \
  --sae_acts_path ./sae_acts_plus_it
```

---

### Step 3 — Latent analysis

```bash
python latent_analysis.py \
  --model "gemma-2-2b" \
  --model_path google/gemma-2-2b \
  --sae_acts_path ./sae_acts_plus_it
```

---

### Step 4 — Inference

```bash
python inference.py \
  --model "gemma-2-2b" \
  --model_path google/gemma-2-2b \
  --start_idx 0 \
  --topk_feature_num 2 \
  --target_lan 2 \
  --input_test ./data/multilingual_data_test_plus_it.jsonl \
  --sae_acts_path ./sae_acts_plus_it
```

---

### Step 5 — Plot

```bash
python plot.py \
  --model "gemma-2-2b" \
  --model_path google/gemma-2-2b \
  --target_lan 10 \
  --input_test ./data/multilingual_data_test_plus_it.jsonl \
  --sae_acts_path ./sae_acts_plus_it
```

---

## 8. Extending to Programming Languages

Beyond natural languages, we explore whether SAE-based features can isolate representations specific to formal programming languages. We focus on three distinct paradigms to capture syntactic variety: Python (indentation-based), Java (strictly typed, brace-delimited), and PHP (brace-delimited scripting).

---

### Step 1 — Generate Code Datasets
We use a custom pipeline to build balanced datasets from the CodeSearchNet corpus. The script generate_code_files.py filters for high-quality, documented functions and creates training/test files in the ./data directory.

```bash
python generate_code_files.py
```

Output Files:
* ./data/code_data.jsonl (Training set of 300 samples for latent mining)
* ./data/code_data_test.jsonl (Test set of 1,500 samples for causal validation)

---

### Step 2 — Code Feature Pipeline
To analyze code features, run the pipeline specifying the code-specific input and activation paths. This keeps the code latent representations isolated from natural language data.

```bash
# Record activations for code languages
python latent_computation.py \
  --model "gemma-2-2b" \
  --input ./data/code_data.jsonl \
  --sae_acts_path ./sae_acts_code
```

```bash
# Identify language-specific code features
python latent_analysis.py \
  --model "gemma-2-2b" \
  --sae_acts_path ./sae_acts_code
```

```bash
python inference.py \
  --model "gemma-2-2b" \
  --input_test ./data/code_data_test.jsonl \
  --sae_acts_path ./sae_acts_code
```

---

### Step 3 — Visualizing Results
```bash
python plot.py \
  --input_test ./data/code_data_test.jsonl \
  --sae_acts_path ./sae_acts_code
```

---

## Citation

```bibtex
@article{deng2025unveiling,
  title={Unveiling Language-Specific Features in Large Language Models via Sparse Autoencoders},
  author={Deng, Boyi and Wan, Yu and Zhang, Yidan and Yang, Baosong and Feng, Fuli},
  journal={arXiv preprint arXiv:2505.05111},
  year={2025}
}

@article{husain2019codesearchnet,
  title={{CodeSearchNet} Challenge: Evaluating the State of Semantic Code Search},
  author={Husain, Hamel and Wu, Ho-Hsiang and Gazit, Tiferet and Allamanis, Miltiadis and Brockschmidt, Marc},
  journal={arXiv preprint arXiv:1909.09436},
  year={2019}
}
```
