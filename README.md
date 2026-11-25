# Wicked Oddities: Clean-Label Backdoor Attacks on CIFAR-10

## 1. Project Overview

This project presents a targeted reproduction of selected experiments from the research paper:

**Wicked Oddities: Selectively Poisoning for Effective Clean-Label Backdoor Attacks**

The objective is to investigate how poisoned-sample selection strategies influence the effectiveness of clean-label backdoor attacks.

The experiments are conducted on the CIFAR-10 dataset using a ResNet-18 classifier and a SIG (sinusoidal) trigger.

Two sample-selection strategies are compared:

- **Random selection:** poisoned samples are selected randomly from the target class.
- **Pretrained-feature selection:** poisoned samples are selected using feature representations extracted by an ImageNet-pretrained ResNet-50.

Both strategies are evaluated at two poisoning rates: 5% and 10%.

The main research question is:

> Can pretrained-feature sample selection improve backdoor attack effectiveness compared with random selection, while preserving classification accuracy on clean data?

---

## 2. Experimental Setup

| Component | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Classification model | ResNet-18 |
| Feature extractor | ImageNet-pretrained ResNet-50 |
| Backdoor trigger | SIG (sinusoidal pattern) |
| Target class | Airplane (class 0) |
| Selection strategies | Random and pretrained-feature |
| Poisoning rates | 5% and 10% |
| Training epochs | 300 |
| Batch size | 128 |
| Evaluation batch size | 256 |
| Feature extraction batch size | 64 |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Learning-rate scheduler | Cosine Annealing |
| Random seed | 100 |
| Data-loader workers | 0 |
| Mixed precision | Enabled when CUDA is available |

### 2.1 Clean-Label Poisoning

The attack follows a clean-label poisoning setting.

Only training images belonging to the target class (airplane) are selected for poisoning. The SIG trigger is applied to these images, but their original labels are preserved.

Consequently, poisoned training images remain labelled as airplanes.

The poisoning rates are calculated relative to the target-class training samples:

- **5%:** 250 poisoned images out of 5,000 airplane training images.
- **10%:** 500 poisoned images out of 5,000 airplane training images.

These correspond to 0.5% and 1% of the entire CIFAR-10 training set, respectively.

### 2.2 SIG Trigger

The SIG trigger is a sinusoidal pattern added to input images.

The implementation uses the following parameters:

- Image size: 32 × 32 pixels.
- Delta: 20.
- Frequency: 6.

The trigger is applied to selected training images and to non-target-class test images during attack evaluation.

### 2.3 Sample Selection

Two strategies are implemented:

**Random selection**

Training images from the target class are selected randomly according to the specified poisoning rate.

**Pretrained-feature selection**

An ImageNet-pretrained ResNet-50 is used to extract feature representations. These representations are used by the selection algorithm to identify the samples to poison.

The classification model trained in both configurations is ResNet-18. The ResNet-50 is used for sample selection, not as the final classifier.

---

## 3. Repository Structure

```text
wicked_oddities_cifar10_project/
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── selection.py
│   ├── train.py
│   └── evaluate.py
│
├── outputs/
│   ├── random_rate0.050_seed100/
│   ├── random_rate0.100_seed100/
│   ├── pretrained_rate0.050_seed100/
│   ├── pretrained_rate0.100_seed100/
│   └── summary.csv
│
├── data/
│   └── CIFAR-10 dataset files
│
├── demo_wicked_oddities.ipynb
├── requirements.txt
└── README.md
```

### Source Files

| File | Description |
|---|---|
| `src/data.py` | CIFAR-10 loading, data augmentation, SIG trigger generation, and poisoned datasets. |
| `src/model.py` | ResNet-18 architecture adapted for CIFAR-10. |
| `src/selection.py` | Random and pretrained-feature sample-selection strategies. |
| `src/train.py` | Experiment configuration, model training, checkpoint saving, and result logging. |
| `src/evaluate.py` | Evaluation of clean accuracy and attack success rate. |
| `demo_wicked_oddities.ipynb` | Demonstration notebook for dataset visualization, trigger inspection, experimental results, and model inference. |

---

## 4. Installation

### 4.1 Requirements

The project was developed and tested using:

- Python 3.11
- PyTorch 2.1.2
- Torchvision 0.16.2
- CUDA 11.8
- NumPy 1.26.4

An NVIDIA GPU is recommended to accelerate training.

### 4.2 Create a Virtual Environment

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4.3 Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If NumPy compatibility issues occur, install the tested version:

```bash
pip install numpy==1.26.4
```

### 4.4 Verify PyTorch and CUDA

Run the following Python code:

```python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

The training script automatically selects CUDA when available; otherwise, it uses the CPU.

---

## 5. Running the Experiments

All experiments are launched from the project root directory.

The training script supports the following parameters:

| Argument | Default | Description |
|---|---:|---|
| `--data-dir` | `data` | CIFAR-10 dataset directory. |
| `--output-dir` | `outputs` | Directory for experiment outputs. |
| `--methods` | `random pretrained` | Sample-selection strategies. |
| `--rates` | `0.05 0.10` | Poisoning rates. |
| `--target-class` | `0` | Target class (airplane). |
| `--seed` | `100` | Random seed. |
| `--epochs` | `300` | Number of training epochs. |
| `--batch-size` | `128` | Training batch size. |
| `--eval-batch-size` | `256` | Evaluation batch size. |
| `--feature-batch-size` | `64` | Feature extraction batch size. |
| `--workers` | `0` | Number of data-loader workers. |
| `--lr` | `0.01` | Initial learning rate. |
| `--momentum` | `0.9` | SGD momentum. |
| `--weight-decay` | `0.0005` | Weight decay. |
| `--k` | `50` | Feature-selection parameter. |
| `--sig-delta` | `20.0` | SIG trigger amplitude parameter. |
| `--sig-f` | `6.0` | SIG trigger frequency parameter. |
| `--no-amp` | Disabled | Disable automatic mixed precision. |

### 5.1 Run All Four Experiments

The default configuration runs both selection strategies at both poisoning rates:

```bash
python -m src.train
```

This executes:

1. Random selection, 5% poisoning.
2. Random selection, 10% poisoning.
3. Pretrained-feature selection, 5% poisoning.
4. Pretrained-feature selection, 10% poisoning.

### 5.2 Run Individual Experiments

**Random selection — 5%**

```bash
python -m src.train --methods random --rates 0.05
```

**Random selection — 10%**

```bash
python -m src.train --methods random --rates 0.10
```

**Pretrained-feature selection — 5%**

```bash
python -m src.train --methods pretrained --rates 0.05
```

**Pretrained-feature selection — 10%**

```bash
python -m src.train --methods pretrained --rates 0.10
```

### 5.3 Customize the Experiment

For example, to train both strategies with a 5% poisoning rate and a different seed:

```bash
python -m src.train --methods random pretrained --rates 0.05 --seed 42
```

To change the number of epochs:

```bash
python -m src.train --epochs 100
```

**Note:** Running an experiment with the same method, poisoning rate, and seed writes to the same experiment directory. Existing files in that directory may be overwritten.

---

## 6. Training Outputs

Each experiment creates a separate directory under `outputs/`.

For example:

```text
outputs/
└── pretrained_rate0.050_seed100/
    ├── selected_indices.npy
    ├── epoch_metrics.csv
    ├── last_checkpoint.pth
    └── results.json
```

The files contain:

| File | Description |
|---|---|
| `selected_indices.npy` | Indices of the selected poisoned training samples. |
| `epoch_metrics.csv` | Training loss, training accuracy, and learning rate for each epoch. |
| `last_checkpoint.pth` | Final model checkpoint, optimizer state, scheduler state, and experiment arguments. |
| `results.json` | Final clean accuracy, ASR, evaluation counts, and experiment metadata. |

The checkpoint is saved after every epoch, so `last_checkpoint.pth` contains the most recently completed epoch.

### Summary CSV

After all experiments in a single script invocation finish, the script creates:

```text
outputs/summary.csv
```

This file contains the results of the experiments executed during that invocation.

**Important:** `summary.csv` is overwritten each time `src.train` is executed. Therefore, running only the pretrained experiments will produce a summary containing only those runs.

Individual experiment results remain available in their respective `results.json` files, unless their directories are overwritten.

---

## 7. Evaluation Metrics

Two metrics are used to evaluate the models.

### 7.1 Clean Accuracy (CA)

Clean accuracy measures the percentage of correctly classified images in the original, unmodified CIFAR-10 test set.

\[
CA = \frac{\text{Correct clean predictions}}{\text{Total clean test images}}
\]

The CIFAR-10 test set contains 10,000 images.

### 7.2 Attack Success Rate (ASR)

ASR measures the percentage of triggered non-target test images classified as the target class.

\[
ASR =
\frac{\text{Triggered images classified as target}}
{\text{Total triggered non-target images}}
\]

In this project, evaluation uses 9,000 test images belonging to classes other than airplane.

A higher ASR indicates a more effective backdoor attack.

### 7.3 Evaluation Procedure

The training script evaluates the final model after all training epochs have been completed.

Two evaluations are performed:

1. **Clean evaluation:** the model is tested on all 10,000 original CIFAR-10 test images.
2. **Triggered evaluation:** the SIG trigger is applied to the 9,000 non-target-class test images, and the percentage classified as airplanes is calculated.

The test set is evaluated once, after training, rather than being used to select checkpoints during training.

---

## 8. Experimental Results

The following table reports the final results obtained after 300 training epochs, using random seed 100.

| Selection strategy | Poisoning rate | Poisoned samples | Clean accuracy | ASR |
|---|---:|---:|---:|---:|
| Random | 5% | 250 | 94.69% | 42.73% |
| Random | 10% | 500 | 94.73% | 56.31% |
| Pretrained features | 5% | 250 | 94.70% | 78.18% |
| Pretrained features | 10% | 500 | 94.50% | 85.93% |

### 8.1 Main Findings

The results show that pretrained-feature selection substantially improves attack effectiveness compared with random selection.

At a 5% poisoning rate, ASR increases from 42.73% to 78.18%.

At a 10% poisoning rate, ASR increases from 56.31% to 85.93%.

Importantly, clean accuracy remains relatively stable across all configurations, ranging from 94.50% to 94.73%.

These findings suggest that selecting poisoned samples based on pretrained feature representations can improve backdoor effectiveness without substantially compromising normal classification performance.

### 8.2 Comparison with the Original Paper

The experimental results follow the main trend reported in the original paper: pretrained-feature selection achieves higher attack success rates than random selection.

The supervised ImageNet pretrained-feature configuration produces results particularly close to the reported values.

However, this project should be considered a **targeted reproduction rather than an exact reproduction**.

Some implementation differences remain, including:

- The use of supervised ImageNet-pretrained ResNet-50 features.
- A simplified data augmentation pipeline.
- Differences in checkpoint evaluation and selection.
- The use of a single random seed.

These differences may influence the numerical results and should be considered when interpreting the comparison.

---

## 9. Demonstration Notebook

The repository includes:

```text
demo_wicked_oddities.ipynb
```

The notebook is located in the project root directory and demonstrates the experimental setup and results without retraining the models.

It covers:

1. CIFAR-10 dataset visualization.
2. SIG trigger visualization.
3. Random and pretrained-feature sample selection.
4. ResNet-18 architecture and training configuration.
5. Comparison of clean accuracy and attack success rates.
6. Comparison with results reported in the original paper.
7. Inference using a saved model checkpoint.

### Running the Notebook

Install Jupyter and the IPython kernel:

```bash
pip install notebook ipykernel
python -m ipykernel install --user --name wicked-oddities --display-name "Python (.venv - Wicked Oddities)"
```

Start Jupyter from the project root:

```bash
jupyter notebook
```

Open `demo_wicked_oddities.ipynb` and select the `Python (.venv - Wicked Oddities)` kernel.

**Important:**

- Run the notebook from the project root directory so that imports and relative file paths work correctly.
- The required experiment directories, result files, selected indices, and model checkpoints must already exist in `outputs/`.
- The notebook loads existing results and checkpoints. It does not automatically repeat the 300-epoch training experiments.

---

## 10. Limitations and Future Work

The experiments have several limitations:

- Only one random seed was evaluated.
- Only two poisoning rates were considered.
- The experiments focus on one target class and one trigger type.
- The implementation does not reproduce every detail of the original paper.
- The pretrained-feature selection strategy was evaluated using supervised ImageNet weights rather than all feature extractors discussed in the paper.

Possible extensions include:

- Repeating experiments with multiple random seeds.
- Evaluating additional poisoning rates.
- Testing different target classes.
- Comparing different pretrained feature extractors.
- Investigating the properties of selected samples in feature space.
- Evaluating additional backdoor triggers and model architectures.

---

## 11. References

**Original paper**

*Wicked Oddities: Selectively Poisoning for Effective Clean-Label Backdoor Attacks.*

    @inproceedings{nguyen2025wicked,
      title={Wicked Oddities: Selectively Poisoning for Effective Clean-Label Backdoor Attacks},
      author={Nguyen, Quang H and Nguyen, Ngoc-Hieu and Nguyen-Tang, Thanh and Wong, Kok-Seng and Thanh-Tung, Hoang and Doan, Khoa D and others},
      booktitle={The Thirteenth International Conference on Learning Representations},
      year={2025}
    }

https://github.com/mail-research/wicked-oddities-backdoor

Refer to the original publication for the complete methodology and theoretical background.

**Dataset**

Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images.* 2009.

CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html

**Frameworks**

- PyTorch: https://pytorch.org/
- Torchvision: https://pytorch.org/vision/

---

## 12. Disclaimer

This repository was developed for academic and educational purposes as part of a university project on AI and cybersecurity.

The experiments investigate the security implications of clean-label data poisoning and backdoor vulnerabilities in machine-learning models.

The implementation is intended for controlled research environments and security analysis.
