import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm
from .data import IMAGENET_MEAN, IMAGENET_STD


@torch.inference_mode()
def pretrained_knn_scores(dataset, target_class, device, k=50, batch_size=64,
                          num_workers=0):
    """Compute mean cosine similarity to k nearest same-class samples.

    The repository's select_data.py stores the mean of the k largest cosine
    similarities. Its training script negates these scores and chooses the
    largest values, which is equivalent to selecting the lowest mean similarity.
    """
    weights = ResNet50_Weights.DEFAULT
    encoder = resnet50(weights=weights)
    encoder.fc = torch.nn.Identity()
    encoder.eval().to(device)

    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    class FeatureDataset(torch.utils.data.Dataset):
        def __init__(self, base, indices):
            self.base, self.indices = base, indices
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, i):
            image, _ = self.base[self.indices[i]]
            return transform(image)

    target_indices = [i for i, y in enumerate(dataset.targets) if int(y) == int(target_class)]
    loader = DataLoader(FeatureDataset(dataset, target_indices),
                        batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device.type == "cuda"))
    feats = []
    for batch in tqdm(loader, desc="Feature estraction ResNet-50"):
        batch = batch.to(device, non_blocking=True)
        # Global average pooling gives one 2048-D embedding per image.
        feats.append(encoder(batch).flatten(1).cpu())
    feats = F.normalize(torch.cat(feats, dim=0), dim=1)
    similarities = feats @ feats.T
    similarities.fill_diagonal_(-1.0)
    k_eff = min(int(k), len(target_indices) - 1)
    if k_eff < 1:
        raise ValueError("At least two images of the target class are needed.")
    mean_knn = torch.topk(similarities, k=k_eff, dim=1).values.mean(dim=1)
    return np.asarray(target_indices, dtype=np.int64), mean_knn.numpy()


def select_indices(dataset, target_class, rate, method, device, seed=100,
                   k=50, batch_size=64, num_workers=0):
    targets = np.asarray(dataset.targets)
    target_indices = np.flatnonzero(targets == int(target_class))
    n_poison = int(rate * len(target_indices))
    if n_poison < 1:
        raise ValueError("Poisoning rate is too low: no sample selected.")
    if method == "random":
        rng = np.random.default_rng(seed)
        selected = rng.choice(target_indices, size=n_poison, replace=False)
        return np.sort(selected).astype(np.int64), None
    if method != "pretrained":
        raise ValueError("method must be 'random' or 'pretrained'.")
    indices, scores = pretrained_knn_scores(
        dataset, target_class, device, k, batch_size, num_workers
    )
    # Hard examples = lowest average cosine similarity to their k nearest neighbours.
    hard_local = np.argsort(scores)[:n_poison]
    selected = indices[hard_local]
    return np.sort(selected).astype(np.int64), scores
