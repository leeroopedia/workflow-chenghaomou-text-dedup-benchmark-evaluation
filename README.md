# Text Deduplication Benchmark Evaluation

> Evaluate MinHash and SimHash deduplication algorithms on standardized benchmark datasets with precision, recall, F1, and Adjusted Rand Index metrics.

## Overview

### What is this?

This workflow evaluates the quality of text deduplication algorithms by running them on established benchmark datasets and computing standard evaluation metrics. It answers the question: "How well does my deduplication algorithm identify true duplicates?"

### Why use this?

Deduplication algorithms involve tunable hyperparameters (similarity thresholds, hash permutations, bit tolerances) that directly affect quality. Without a standardized evaluation pipeline, it is difficult to know whether a configuration change improves or degrades duplicate detection. This workflow provides a reproducible, end-to-end benchmark that loads ground-truth-labeled datasets, runs deduplication, and computes metrics — replacing ad-hoc evaluation with a consistent process.

### When to use this?

Use this workflow when you want to:

- **Compare algorithms**: Evaluate MinHash vs. SimHash on the same data under controlled conditions.
- **Tune hyperparameters**: Measure the effect of changing thresholds, permutation counts, or bit-difference tolerances.
- **Reproduce baselines**: Match or compare against published benchmark results from the `text-dedup` project.
- **Validate changes**: Confirm that code modifications to the deduplication pipeline do not regress quality.

**Example use cases:**
- Benchmarking a new MinHash threshold against the CORE academic paper dataset
- Measuring SimHash clustering quality on the NEWS-COPY news article dataset
- Generating a comparison table of algorithm performance for a report

---

## Quick Start

### Prerequisites

- Python 3.10+
- The [`text-dedup`](https://github.com/ChenghaoMou/text-dedup) library installed
- Internet access (to download benchmark datasets from HuggingFace Hub)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-chenghaomou-text-dedup-benchmark-evaluation.git
cd workflow-chenghaomou-text-dedup-benchmark-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run all benchmarks (both datasets, both algorithms)
python scripts/run_benchmark.py

# Run only the CORE dataset benchmark with MinHash
python scripts/run_benchmark.py --dataset core --algorithms minhash

# Run only the NEWS-COPY dataset benchmark with SimHash
python scripts/run_benchmark.py --dataset news --algorithms simhash

# Run both algorithms on CORE only
python scripts/run_benchmark.py --dataset core --algorithms minhash,simhash
```

---

## Project Structure

```
workflow-chenghaomou-text-dedup-benchmark-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                        # Benchmark TOML configuration files
│   ├── core_minhash.toml           # MinHash params for CORE dataset
│   ├── core_simhash.toml           # SimHash params for CORE dataset
│   ├── news_minhash.toml           # MinHash params for NEWS-COPY dataset
│   └── news_simhash.toml           # SimHash params for NEWS-COPY dataset
├── src/                            # Source modules
│   ├── __init__.py
│   ├── data/                       # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── loading.py              # HuggingFace dataset loading + ground truth
│   │   └── preprocessing.py        # Text normalization and cleaning
│   ├── evaluation/                 # Benchmark runners and metrics
│   │   ├── __init__.py
│   │   ├── metrics.py              # Precision, recall, F1, ARI computation
│   │   ├── core_benchmark.py       # CORE dataset benchmark runner
│   │   └── news_benchmark.py       # NEWS-COPY dataset benchmark runner
│   └── utils/                      # Shared utilities
│       ├── __init__.py
│       ├── cluster_utils.py        # Cluster-to-prediction conversion
│       ├── timer.py                # Execution timing with Rich spinner
│       └── display.py              # Rich table result formatting
└── scripts/
    └── run_benchmark.py            # CLI entry point
```

**Why this structure?** The code is organized by responsibility: `data/` handles loading and preprocessing, `evaluation/` contains the benchmark logic and metrics, and `utils/` provides shared infrastructure. This separation makes it straightforward to add new datasets, algorithms, or metrics independently.

---

## Configuration

Each benchmark combination (dataset x algorithm) has a dedicated TOML configuration file in `configs/`. These files use the same configuration schema as the `text-dedup` library.

### Key Parameters

#### MinHash Configuration

| Parameter | Description | CORE Default | NEWS Default |
|-----------|-------------|:------------:|:------------:|
| `num_perm` | Number of hash permutations | `200` | `256` |
| `ngram_size` | N-gram size for tokenization | `2` | `2` |
| `threshold` | Jaccard similarity threshold | `0.5` | `0.45` |
| `bands` | LSH band count | `50` | (auto) |
| `rows` | LSH rows per band | `4` | (auto) |
| `hash_func_name` | Hash function | `xxh3` | `xxh3` |

#### SimHash Configuration

| Parameter | Description | CORE Default | NEWS Default |
|-----------|-------------|:------------:|:------------:|
| `f` | Fingerprint bit length | `64` | `64` |
| `bit_diff` | Allowed Hamming distance | `7` | `12` |
| `num_bucket` | Number of permutation buckets | `8` | `13` |
| `ngram_size` | N-gram size for tokenization | `1` | `1` |
| `jaccard_threshold` | Jaccard threshold for FP check | `0.5` | `0.45` |
| `check_false_positive` | Enable FP verification | `false` | `true` |

### Custom Configurations

To experiment with different parameters, copy a config file and modify it:

```bash
cp configs/core_minhash.toml configs/core_minhash_custom.toml
# Edit configs/core_minhash_custom.toml with your parameters
python scripts/run_benchmark.py --dataset core --algorithms minhash \
    --config-dir configs/
```

---

## Detailed Usage

### Benchmark Datasets

**CORE** (`pinecone/core-2020-05-10-deduplication`):
- Academic papers with labeled duplicate pairs
- Text is formed by concatenating `processed_title` and `processed_abstract` (lowercased)
- Evaluated with pairwise metrics: precision, recall, macro F1, accuracy
- Classification: each document is TP, TN, FP, or FN based on its predicted vs. actual duplicates

**NEWS-COPY** (`chenghao/NEWS-COPY-eval`):
- News articles with ground truth cluster assignments
- Text is preprocessed to remove special characters and non-ASCII
- Evaluated with Adjusted Rand Index (ARI), which measures clustering agreement independent of label permutation

### Step-by-Step Guide

1. **Configure**: Choose or modify TOML config files in `configs/`
2. **Run**: Execute `python scripts/run_benchmark.py` with desired options
3. **Review**: Read the Rich-formatted results table printed to console

The benchmark runner will:
- Download datasets from HuggingFace Hub (cached after first download)
- Prepare ground truth labels
- Execute the selected deduplication algorithm(s)
- Load cluster results and compute evaluation metrics
- Display formatted results

### CLI Options

```
python scripts/run_benchmark.py --help

Options:
  --dataset TEXT       Which dataset to benchmark: core, news, or all [default: all]
  --algorithms TEXT    Which algorithms to run: minhash, simhash, or all [default: all]
  --config-dir TEXT    Path to directory containing benchmark TOML configs [default: configs/]
```

---

## Evaluation Metrics

### CORE Dataset Metrics

| Metric | Description |
|--------|-------------|
| Precision (Duplicates) | TP / (TP + FP) — correctness of duplicate predictions |
| Recall (Duplicates) | TP / (TP + FN) — coverage of true duplicates |
| Precision (Non-Duplicates) | TN / (TN + FN) — correctness of non-duplicate predictions |
| Recall (Non-Duplicates) | TN / (TN + FP) — coverage of true non-duplicates |
| Macro F1 Score | Average of duplicate and non-duplicate precision |
| Accuracy | Fraction of exact matches between predicted and true duplicate sets |

### NEWS-COPY Metric

| Metric | Description |
|--------|-------------|
| ARI (Adjusted Rand Index) | Measures clustering agreement, adjusted for chance. Range: -1 to 1 (1 = perfect match) |

---

## References

- [text-dedup](https://github.com/ChenghaoMou/text-dedup) — Source deduplication library
- [text-dedup documentation](https://chenghaomou.github.io/text-dedup/) — API reference
- [CORE dataset](https://huggingface.co/datasets/pinecone/core-2020-05-10-deduplication) — Academic paper deduplication benchmark
- [NEWS-COPY dataset](https://huggingface.co/datasets/chenghao/NEWS-COPY-eval) — News article clustering benchmark

---

## License

MIT
