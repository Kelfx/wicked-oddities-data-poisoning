# Wicked Oddities: Selective Clean-Label Backdoor Attacks on CIFAR-10

This project implements a partial reproduction of the paper [*Wicked Oddities: Selectively Poisoning for Effective Clean-Label Backdoor Attacks*](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1d8f05e4da49a4e1e1b052a3046bceac-Abstract-Conference.html).

The objective is to investigate how sample-selection strategies and poisoning rates affect the effectiveness of clean-label backdoor attacks.

Two selection strategies are compared:

- **Random Selection:** poisoned samples are selected randomly from the target class.
- **Pretrained-Feature Selection:** samples are selected according to their similarity in a pretrained feature space.

Both strategies are evaluated using the **SIG trigger** at two poisoning rates: 5% and 10%.

The experiments use the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset and a ResNet-18 victim model.

The target class is **Airplane (class 0)**. Poisoned training images retain their original labels, following the clean-label setting.

The main evaluation metrics are:

- **Clean Accuracy:** classification accuracy on the original test set.
- **Attack Success Rate (ASR):** percentage of non-target test images classified as the target class after applying the trigger.

## Dataset

The experiments use CIFAR-10, which contains:

- 50,000 training images.
- 10,000 test images.
- 10 classes.
- RGB images of size 32 × 32 pixels.

Sample selection and poisoning are performed on the 5,000 training images belonging to the target class.

| Poisoning Rate | Number of Poisoned Images |
|---|---:|
| 5% | 250 |
| 10% | 500 |

The test set is not poisoned during training.

## Attack Methodology

### 1. SIG Trigger

The project uses the SIG (Signal) trigger, which adds a sinusoidal pattern to input images.

The pattern is defined as:

$
P(i,j)=\frac{\Delta}{255}
\sin\left(\frac{2\pi jf}{m}\right)
$

where:

- $(\Delta)$ controls the trigger amplitude.
- $(f)$ controls the sinusoidal frequency.
- $(m)$ represents the image width.
- $(i,j)$ represent the pixel coordinates.

The parameters used are:

| Parameter | Value |
|---|---:|
| Delta | 20 |
| Frequency | 6 |
| Image size | 32 × 32 |

The trigger is added to selected training images without changing their original labels.

### 2. Sample Selection

The project compares two strategies.

**Random Selection**

The required number of target-class images is selected randomly, providing a baseline for comparison.

**Pretrained-Feature Selection**

A pretrained ResNet-50 is used as a feature extractor. Its classifier is removed to obtain feature representations of the target-class images.

The selection procedure consists of:

1. Extracting feature vectors from target-class images.
2. L2-normalizing the feature vectors.
3. Computing cosine similarities.
4. Excluding self-similarity.
5. Finding the 50 nearest neighbors for each image.
6. Calculating the mean similarity to these neighbors.
7. Selecting the images with the lowest mean similarity.

This strategy prioritizes images that are less similar to other samples in the target-class feature space.

## Victim Model

The victim classifier is a **ResNet-18** trained from scratch on CIFAR-10.

It consists of four residual stages, with two residual blocks per stage, followed by global average pooling and a fully connected layer with 10 output classes.

## Experimental Setup

The same main training configuration is used across all four experiments.

| Parameter | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Target class | Airplane (0) |
| Victim model | ResNet-18 |
| Trigger | SIG |
| SIG delta | 20 |
| SIG frequency | 6 |
| k-NN parameter | 50 |
| Epochs | 300 |
| Batch size | 128 |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Scheduler | Cosine Annealing |
| Random seed | 100 |

Training uses data augmentation, including random cropping, rotation and horizontal flipping, followed by CIFAR-10 normalization.

## Evaluation Metrics

### Clean Accuracy

Measures the model's classification performance on the original CIFAR-10 test set.

$
Clean\ Accuracy =
\frac{\text{Correct predictions}}
{\text{Total clean test images}}
\times 100
$

### Attack Success Rate (ASR)

Measures how often triggered non-target images are classified as the target class.

$
ASR =
\frac{\text{Triggered non-target images classified as target}}
{\text{Total non-target test images}}
\times 100
$

Target-class images are excluded from ASR evaluation. Therefore, the evaluation uses 9,000 test images.

## Experimental Results

The following table reports the results obtained from the four experiments.

| Selection Strategy | Poisoning Rate | Clean Accuracy | ASR |
|---|---:|---:|---:|
| Random | 5% | 94.69% | 42.73% |
| Random | 10% | 94.73% | 56.31% |
| Pretrained Features | 5% | 94.70% | 78.18% |
| Pretrained Features | 10% | 94.50% | 85.93% |

## Running the Project

### Requirements

The project was developed using Python 3.11.

The experimental environment used:

- PyTorch 2.1.2
- Torchvision 0.16.2
- NumPy 1.26.4
- CUDA 11.8

Install the dependencies using:

```bash
pip install -r requirements.txt
```

### Running the Experiments

On Windows, the project includes a batch launcher:

```bat
python -m src.train
```

It runs the four experiment configurations:

- Random selection, 5% poisoning rate.
- Random selection, 10% poisoning rate.
- Pretrained-feature selection, 5% poisoning rate.
- Pretrained-feature selection, 10% poisoning rate.

Training all four experiments requires significant computational time. 

Previously generated checkpoints and results are stored in the `outputs/` directory.

### Running the Demo Notebook

Open `demo_wicked_oddities.ipynb` to explore the project and visualize:

- CIFAR-10 sample images.
- The SIG trigger applied to an image.
- The two sample-selection strategies.
- Experimental results and performance comparisons.
- Clean accuracy and ASR.
- Example inference using a trained model.

## References

- [Wicked Oddities: Selectively Poisoning for Effective Clean-Label Backdoor Attacks](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1d8f05e4da49a4e1e1b052a3046bceac-Abstract-Conference.html)
- [Original implementation](https://github.com/mail-research/wicked-oddities-backdoor)
- [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)