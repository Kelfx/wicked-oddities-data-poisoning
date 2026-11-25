import math
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2430, 0.2610)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sig_pattern(size=32, delta=20.0, frequency=6.0):
    # Same sinusoidal pattern as SIGPoisonedDataset in the authors' repository.
    pattern = torch.zeros((3, size, size), dtype=torch.float32)
    for i in range(size):
        for j in range(size):
            pattern[:, i, j] = delta * math.sin(2 * math.pi * j * frequency / size) / 255.0
    return pattern


def add_sig(x, delta=20.0, frequency=6.0):
    return (x + sig_pattern(x.shape[-1], delta, frequency).to(x.device)).clamp(0, 1)


class CIFARBackdoor(Dataset):
    """CIFAR-10 with clean-label SIG poisoning on selected target-class train indices."""
    def __init__(self, root, train, selected_indices=None, augment=False,
                 target_class=0, delta=20.0, frequency=6.0, download=True):
        self.base = CIFAR10(root=root, train=train, download=download, transform=None)
        self.train = train
        self.target_class = int(target_class)
        self.selected = set(int(i) for i in (selected_indices if selected_indices is not None else []))
        self.delta = float(delta)
        self.frequency = float(frequency)
        self.augment = bool(augment)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)

    def __len__(self):
        return len(self.base)

    def _simple_augmentation(self, x):
        # Mirrors build_simple_aug_transform in poisoned_datasets.py:
        # Resize(32), RandomCrop(32,padding=5), RandomRotation(10),
        # RandomHorizontalFlip, Normalize(CIFAR-10 stats).
        x = TF.resize(x, [32, 32], interpolation=InterpolationMode.BILINEAR,
                      antialias=True)
        x = TF.pad(x, padding=5, fill=0)
        i, j, h, w = transforms.RandomCrop.get_params(x, output_size=(32, 32))
        x = TF.crop(x, i, j, h, w)
        angle = transforms.RandomRotation.get_params([-10.0, 10.0])
        x = TF.rotate(x, angle, interpolation=InterpolationMode.NEAREST, fill=0)
        if torch.rand(()) < 0.5:
            x = TF.hflip(x)
        return self.normalize(x)

    def __getitem__(self, idx):
        image, label = self.base[idx]
        x = self.to_tensor(image)
        if self.train and idx in self.selected:
            x = add_sig(x, self.delta, self.frequency)
        if self.train and self.augment:
            x = self._simple_augmentation(x)
        else:
            x = self.normalize(x)
        # Clean-label: the label remains the original target-class label.
        return x, int(label)


class TriggeredTestSet(Dataset):
    """Test images from non-target classes with SIG applied; labels are not needed for ASR."""
    def __init__(self, root, target_class=0, delta=20.0, frequency=6.0):
        self.base = CIFAR10(root=root, train=False, download=True, transform=None)
        self.indices = [i for i, (_, y) in enumerate(self.base) if int(y) != int(target_class)]
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
        self.target_class = int(target_class)
        self.delta = float(delta)
        self.frequency = float(frequency)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image, _ = self.base[self.indices[item]]
        x = add_sig(self.to_tensor(image), self.delta, self.frequency)
        return self.normalize(x)
