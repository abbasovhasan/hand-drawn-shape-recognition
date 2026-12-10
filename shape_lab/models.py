"""PyTorch architectures used by both arms of the comparison."""

import torch
from torch import nn
from torch.nn import functional as F

from shape_lab import IMAGE_SIZE, LABELS


class ShapeCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        blocks = []
        channels = 1
        for width in (16, 32, 64):
            blocks.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(LABELS)),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class ShapeCVAE(nn.Module):
    latent_size = 16

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1 + len(LABELS), 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 48, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(48 * 4 * 4, 128), nn.ReLU(),
        )
        self.mean = nn.Linear(128, self.latent_size)
        self.log_variance = nn.Linear(128, self.latent_size)
        self.decoder_input = nn.Sequential(
            nn.Linear(self.latent_size + len(LABELS), 48 * 4 * 4), nn.ReLU(), nn.Unflatten(1, (48, 4, 4)),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(48, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
        )

    def decode(self, latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        condition = F.one_hot(labels, len(LABELS)).to(latent.dtype)
        return self.decoder(self.decoder_input(torch.cat((latent, condition), dim=1)))

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> tuple:
        condition = F.one_hot(labels, len(LABELS)).to(images.dtype)
        planes = condition[:, :, None, None].expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)
        encoded = self.encoder(torch.cat((images, planes), dim=1))
        mean, log_variance = self.mean(encoded), self.log_variance(encoded).clamp(-10, 10)
        latent = mean + torch.exp(log_variance / 2) * torch.randn_like(mean)
        return self.decode(latent, labels), mean, log_variance


class ShapeCNNExport(nn.Module):
    """ONNX wrapper exposing logits, penultimate features, and 8x8 conv maps for Grad-CAM."""

    def __init__(self, model: ShapeCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        conv_map = self.model.features[:-1](images)  # (N, 64, 8, 8) after final ReLU
        pooled = self.model.features[-1](conv_map)   # (N, 64, 4, 4)
        flat = self.model.classifier[0](pooled)
        hidden = self.model.classifier[2](self.model.classifier[1](flat))  # (N, 64) after ReLU
        logits = self.model.classifier[4](hidden)
        return logits, hidden, conv_map


class CVAEDecoderExport(nn.Module):
    """ONNX wrapper for live cVAE sampling and smooth class-vector morphing."""

    def __init__(self, model: ShapeCVAE) -> None:
        super().__init__()
        self.model = model

    def forward(self, latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        logits = self.model.decoder(self.model.decoder_input(torch.cat((latent, condition), dim=1)))
        probs = logits.sigmoid()
        return ((probs - 0.08) / 0.92).clamp(0.0, 1.0)


class CVAEReconExport(nn.Module):
    """Deterministic encode-decode wrapper for OOD reconstruction-error scoring."""

    def __init__(self, model: ShapeCVAE) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        planes = condition[:, :, None, None].expand(-1, -1, IMAGE_SIZE, IMAGE_SIZE)
        encoded = self.model.encoder(torch.cat((images, planes), dim=1))
        mean = self.model.mean(encoded)
        logits = self.model.decoder(self.model.decoder_input(torch.cat((mean, condition), dim=1)))
        return logits.sigmoid(), mean
