# A Survey of Vision-Language Models Across General, Fine-Grained, and Compositional Benchmarks

This repository contains the evaluation code used for a zero-shot comparison of 14 pretrained vision-language model (VLM) checkpoints. The experiments cover image-text retrieval, standard and fine-grained image classification, exploratory RefCOCOg localization, and compositional/spatial benchmarks.

The evaluation does **not** fine-tune model weights. Image and text representations are extracted from pretrained checkpoints, L2-normalized, and compared using cosine similarity. Classification uses prompt ensembling as implemented in the evaluator.

---

### Course Assignment

| Item | Information |
|---|---|
| **Course** | Machine Learning (CO3117) |
| **Class** | TN01 |
| **Instructor** | Duc Dung Nguyen, PhD. |

### Student Team

| Student ID | Full Name |
|---|---|
| 2413631 | Tri Lai Tran |

---

## Repository Structure

```text
VLM-Benchmark-Survey/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_general_retrieval_finegrained.ipynb
│   └── 02_compositional_spatial.ipynb
└── src/
    ├── evaluate_general_finegrained.py
    └── evaluate_compositional.py
```

- `01_general_retrieval_finegrained.ipynb`: runs COCO/Flickr retrieval, RefCOCOg patch-token localization diagnostics, ImageNet-1K/Caltech-101/CIFAR classification, and six fine-grained classification datasets.
- `02_compositional_spatial.ipynb`: runs SC++, ARO, Winoground, CV-Bench, MMVP, and BLINK.
- `src/`: Python evaluator implementations embedded in the notebooks and also runnable as standalone scripts.

## Evaluated Checkpoints

Both evaluators are configured for the same 14 checkpoints:

| Family | Checkpoint | Hugging Face Model ID | Reference |
|---|---|---|---|
| CLIP | CLIP-B/16 | `openai/clip-vit-base-patch16` | [Hugging Face](https://huggingface.co/openai/clip-vit-base-patch16) |
| CLIP | CLIP-L/14 | `openai/clip-vit-large-patch14` | [Hugging Face](https://huggingface.co/openai/clip-vit-large-patch14) |
| SigLIP | SigLIP-B/16 | `google/siglip-base-patch16-224` | [Hugging Face](https://huggingface.co/google/siglip-base-patch16-224) |
| SigLIP | SigLIP-L/16 | `google/siglip-large-patch16-256` | [Hugging Face](https://huggingface.co/google/siglip-large-patch16-256) |
| SigLIP | SigLIP-So400m/14 | `google/siglip-so400m-patch14-384` | [Hugging Face](https://huggingface.co/google/siglip-so400m-patch14-384) |
| SigLIP 2 | SigLIP2-B/16 | `google/siglip2-base-patch16-224` | [Hugging Face](https://huggingface.co/google/siglip2-base-patch16-224) |
| SigLIP 2 | SigLIP2-L/16 | `google/siglip2-large-patch16-256` | [Hugging Face](https://huggingface.co/google/siglip2-large-patch16-256) |
| SigLIP 2 | SigLIP2-So400m/14 | `google/siglip2-so400m-patch14-384` | [Hugging Face](https://huggingface.co/google/siglip2-so400m-patch14-384) |
| OpenCLIP | OpenCLIP-L/14 | `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` | [Hugging Face](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K) |
| MetaCLIP | MetaCLIP-B/16 | `facebook/metaclip-b16-400m` | [Hugging Face](https://huggingface.co/facebook/metaclip-b16-400m) |
| MetaCLIP | MetaCLIP-L/14 | `facebook/metaclip-l14-400m` | [Hugging Face](https://huggingface.co/facebook/metaclip-l14-400m) |
| MetaCLIP 2 | MetaCLIP2-B/16 | `facebook/metaclip-2-worldwide-b16` | [Hugging Face](https://huggingface.co/facebook/metaclip-2-worldwide-b16) |
| MetaCLIP 2 | MetaCLIP2-L/14 | `facebook/metaclip-2-worldwide-l14` | [Hugging Face](https://huggingface.co/facebook/metaclip-2-worldwide-l14) |
| DFN | DFN5B-H/14 | `apple/DFN5B-CLIP-ViT-H-14-378` | [Hugging Face](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378) |

## Evaluation Coverage

### General Retrieval and Classification

- **Image-text retrieval:** MS COCO 5K and Flickr30K 1K; reports image-to-text and text-to-image recall at ranks 1, 5, and 10, plus the evaluator's mean-recall aggregate.
- **Standard classification:** ImageNet-1K, Caltech-101, CIFAR-10, and CIFAR-100.
- **Fine-grained classification:** Food-101, CUB-200-2011, Stanford Cars, FGVC-Aircraft, Oxford-IIIT Pet, and Oxford Flowers-102.
- **RefCOCOg:** patch-token similarity-map-based pointing accuracy and mIoU. This is an exploratory zero-shot readout, not a trained object detector or a dedicated grounding model.

### Compositional and Spatial Evaluation

- **SC++ (SUGARCREPE++):** image-text matching (ITT) and text-text matching (TTT) across five subsets.
- **ARO:** Visual Genome attribute, Visual Genome relation, COCO order, and Flickr order subsets.
- **Winoground:** text accuracy, image accuracy, and group accuracy.
- **CV-Bench:** ADE20K, COCO, Omni3D, and aggregate 2D/3D/overall accuracy.
- **MMVP:** paired visual-perception questions and category-level scores.
- **BLINK:** 14 visual reasoning subsets and their unweighted mean as implemented in the evaluator.

Benchmark metrics have different definitions and chance levels. Do not compare raw percentages across different benchmarks as if they shared a common scale.

## Environment and Execution Platform

The experiments are designed to run on **Kaggle Notebooks** using GPU acceleration.

The recommended configuration is:

- Platform: Kaggle Notebooks
- Accelerator: GPU T4 x2
- Runtime: Python environment provided by Kaggle
- Model and dataset downloads: Hugging Face
- Experiment tracking: Weights & Biases (W&B)

The repository provides two Jupyter notebooks. Each notebook handles a separate group of experiments, allowing the evaluation workload to be organized into smaller execution batches.

## Running Experiments on Kaggle

The recommended execution method is to upload the two notebooks directly to Kaggle and run them using Kaggle's GPU environment.

### Step 1: Upload the Notebooks

1. Download or clone this repository.
2. Navigate to the `notebooks/` directory.
3. Upload the following two files to Kaggle as separate notebooks:
   - `01_general_retrieval_finegrained.ipynb`
   - `02_compositional_spatial.ipynb`
4. Open each uploaded notebook in Kaggle.

The `src/` directory contains the corresponding evaluator implementations and is already represented in the notebook code. Therefore, the two notebooks can be executed independently without manually running the Python scripts.

### Step 2: Configure API Tokens

Before running the experiments, configure the required authentication tokens.

**Weights & Biases (W&B)**

- Obtain an API key from [Weights & Biases](https://wandb.ai/authorize).
- Enter the API key in the corresponding W&B authentication cell in the notebook.

The experiments use the W&B project `CR-VLM` to track evaluation results, including metrics, tables, and plots.

**Hugging Face**

- Obtain an access token from [Hugging Face Settings](https://huggingface.co/settings/tokens).
- Enter the token in the corresponding Hugging Face authentication cell.

The token is used to authenticate Hugging Face requests when downloading pretrained checkpoints and benchmark datasets that require authentication.

Keep both tokens private. Do not commit personal API keys to the repository or publish notebooks containing exposed credentials.

### Step 3: Configure GPU Acceleration

For each notebook:

1. Open the notebook in Kaggle.
2. Navigate to **Settings**.
3. Under **Accelerator**, select **GPU T4 x2**.
4. Save the settings.

Using two T4 GPUs provides additional computational resources for the evaluation workload. The actual speedup depends on how the notebook distributes computation across available devices.

### Step 4: Execute the Notebook

After configuring the tokens and accelerator:

1. Review the notebook to ensure that the authentication and configuration cells are correctly set.
2. Select **Save Version**.
3. Choose **Save & Run All** to execute the notebook.
4. Monitor the execution progress and check the output cells for errors.

Repeat this procedure for the second notebook when running its corresponding benchmark group.

### Step 5: Organize Experiments into Multiple Runs

**Important: Kaggle imposes a maximum execution duration of approximately 12 hours per notebook session.**

The complete evaluation covers 14 checkpoints and multiple datasets, so executing every experiment in a single uninterrupted session is not recommended.

Some models, particularly larger checkpoints, require substantial time for downloading, loading, and inference. Dataset preparation and benchmark evaluation also contribute to the total execution time.

To reduce the risk of interrupted experiments:

- Run the two notebooks separately rather than attempting to execute the entire evaluation workload together.
- Divide long-running experiments into multiple execution batches when necessary.
- Prioritize completing a manageable subset of models or benchmarks within each session.
- Monitor the elapsed execution time and avoid starting additional lengthy experiments when approaching the session limit.
- Save and preserve intermediate results before ending a session.

If an experiment exceeds the available session duration, reorganize the remaining workload into subsequent runs rather than relying on a single long-running session.

**Note:** A Kaggle session ending does not guarantee that all intermediate Python variables or temporary runtime files will be preserved. If experiments are split across sessions, ensure that completed results are exported or logged to W&B before the session terminates. Check the notebook's result-saving and logging behavior before relying on it for resuming an experiment.

## Additional Data Required by SC++

The SC++ routine obtains captions and metadata from the Hugging Face dataset `Aman-J/SugarCrepe_pp`, but the current implementation loads the corresponding COCO 2017 validation image files from a local directory.

The default path is the original Kaggle path used by the supplied code.

If the directory is missing, the current implementation skips SC++ items whose image files cannot be found. In that situation, SC++ scores are incomplete and must not be reported as valid benchmark results.

Ensure that the COCO validation images are available at the expected path before executing the SC++ evaluation.

## Outputs and Experiment Tracking

The evaluators print per-model summaries and log tables/plots to the W&B project `CR-VLM` when W&B is configured.

W&B is used to track experiment results across notebook execution sessions, making it easier to inspect completed evaluations and compare different checkpoints.

The scripts do not currently write a standalone CSV/JSON results file. Export the W&B tables or add a results-serialization step if reproducible standalone result artifacts are required.

Because Kaggle sessions have a limited execution duration, verify that the corresponding W&B logs have been successfully uploaded before a session ends.

## Reproducibility Notes and Limitations

1. **No fine-tuning:** all reported evaluations are zero-shot probes of pretrained checkpoints.
2. **Prompt templates matter:** classification uses dataset-specific prompt-template collections defined in the general/fine-grained evaluator. Changing templates changes the evaluation protocol.
3. **Model support differs:** the RefCOCOg path depends on extracting patch tokens. Models that do not expose a compatible patch-token representation are skipped for this diagnostic.
4. **SC++ depends on local images:** see the additional data requirements above.
5. **Compute requirements:** batch sizes and memory use can vary substantially by checkpoint. Out-of-memory errors may require reducing evaluator batch sizes; keep such changes consistent and document them because they can affect throughput and numerical execution.
6. **Kaggle execution limits:** each notebook session has a maximum execution duration of approximately 12 hours. The full evaluation should be organized into multiple runs when necessary.
7. **Dataset versions and access:** Hugging Face dataset repositories, split definitions, and access requirements can change. Record the package versions, dataset revisions, and checkpoint revisions for a formal reproduction.
8. **Validation status:** the Python files were syntax-checked when this package was assembled. Full end-to-end benchmark execution requires external dataset downloads and suitable accelerator hardware.

## Citation

If you use this code or reproduce the experiments, cite the corresponding model and benchmark papers listed in the accompanying survey report. This repository is an implementation artifact for that survey, not a replacement for the original benchmark documentation.