# Tissue-Gated Diffusion

This code predicts how a drug changes gene expression in a tissue the model has never seen. It starts from the average response of that drug in other tissues, then spreads that signal through a gene network with a diffusion step that each tissue gates in its own way. The test is strict leave-one-organ-out across nine organs, so every organ in the results was held out while the model was trained.

## What it does

The code fits eight models on the same folds and scores them on the same metrics. The models run from a plain ridge baseline up through gated diffusion and stacked combinations of both. The champion is Equinox, a bounded stacker that mixes ridge, gated diffusion and two diffusion timescales.

## Requirements

MATLAB, any recent release. Python 3 is needed only for the real-data builder, with numpy, pandas, requests and h5py.

## Quick start

Clone the repo, then open MATLAB in the folder and run setup_project_paths once per session. That puts every subfolder on the path, so the scripts can call the core functions by name.

    git clone https://github.com/sssanjith-rgb/tissue-gated-diffusion.git

Then get the data and run the benchmark, as described below.

## Data

The real data comes from three free public sources, and the builder script fetches them for you. Run it from the repo root and it writes four CSV files into a data_real folder, with the same layout the code expects.

    python3 data/prepare_real_data.py

The four files are the gene network, the baseline expression per cell line, the drug response matrix and the experiment metadata. The network comes from STRING v12.0 and the baselines from DepMap CCLE. The responses come from LINCS L1000.

If you want to test the pipeline without any downloads, generate a small synthetic dataset instead. Run this in MATLAB from the data folder.

    generate_synthetic_lincs

That writes a matching set of files into a data_synthetic folder. To run the benchmark on it, change the dataDir line in run_nine_organ_benchmark.m to '../data_synthetic'.

## Folder layout

- core holds the functions the scripts call by name, including the data loader, the diffusion predictor, the parameter trainer and the metric functions.
- benchmark holds the nine-organ run and the step that collects its results.
- figures holds the script that draws the benchmark figures.
- diagnostics holds the driver scripts for each model and each check, so each one can be run on its own.
- data holds the two data builders.
- setup_project_paths.m adds every folder to the MATLAB path.

## How to run the benchmark

Run the benchmark from the benchmark folder. It leaves one organ out at a time, fits every model on the other eight and scores them on the held-out organ, then saves the results to a results folder next to the code. The run takes a while, so it writes a checkpoint as it goes.

    run_nine_organ_benchmark

When it finishes, collect the results into tables and CSV files.

    finalize_nine_organ_benchmark

That writes the per-organ and per-experiment tables, plus the headline numbers used in the paper.

## Headline results

Mean across the nine organs. rdeg50 is the correlation on the top 50 differentially expressed genes, rall is the correlation across all genes, and prec20 is the share of the true top 20 genes found in the predicted top 20.

| Model | MSE | rall | rdeg50 | prec20 | spread | composite |
| --- | --- | --- | --- | --- | --- | --- |
| Equinox | 0.9624 | 0.2604 | 0.6156 | 0.0969 | 0.3734 | -0.1178 |
| Refined Gate | 0.9872 | 0.2603 | 0.6410 | 0.0963 | 0.4798 | -0.1181 |
| Dual-Scale Explorer B3 | 0.9881 | 0.2608 | 0.6398 | 0.0965 | 0.4842 | -0.1198 |
| Diffused Prior | 0.9573 | 0.2629 | 0.6042 | 0.0935 | 0.3408 | -0.1215 |
| Fused Stacker | 0.9587 | 0.2616 | 0.6020 | 0.0929 | 0.3455 | -0.1263 |
| Baseline Ridge | 0.9684 | 0.2473 | 0.5468 | 0.0899 | 0.3713 | -0.2059 |
| Dual-Scale Explorer Path B | 1.2327 | 0.2417 | 0.6505 | 0.0898 | 0.8277 | -0.3807 |
| Gated Core | 0.9973 | 0.2000 | 0.4051 | 0.0765 | 0.2144 | -0.4247 |

The best mean rdeg50 is Path B at 0.6505. The target of 0.70 was not reached, and the paper says so plainly.

## License

MIT License. See LICENSE for the full text.

## How to cite

If you use this code, please cite the paper.

Sanjith Subramani. Context-Conditioned Spectral Graph Diffusion Rescues Zero-Shot Cross-Tissue Perturbation Prediction Beyond Foundation Models. 2026.

A CITATION.cff file is included, so GitHub shows a Cite this repository button.
