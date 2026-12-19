
import torch
from pathlib import Path


def test_cache(cache_dir, shots, num_classes=102, feature_dim=1024):
    cache_dir = Path(cache_dir)

    keys = torch.load(
        cache_dir / f"keys_{shots}shots.pt",
        map_location="cpu",
        weights_only=True
    )

    values = torch.load(
        cache_dir / f"values_{shots}shots.pt",
        map_location="cpu",
        weights_only=True
    )

    expected = shots * num_classes

    assert keys.shape == (feature_dim, expected)
    assert values.shape == (expected, num_classes)

    norms = keys.norm(dim=0).float()

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-3
    )

    assert torch.all(values.sum(dim=1) == 1)

    print(f"PASS: {shots}-shot cache verified!")


if __name__ == "__main__":
    for shots in [1, 16]:
        test_cache(
            "caches/oxford_flowers/RN50",
            shots
        )
