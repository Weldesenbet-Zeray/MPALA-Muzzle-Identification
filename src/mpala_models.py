"""Backbones, heads and losses for muzzle identification."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def make_backbone(arch, pretrained=True):
    if arch == "vgg16_bn":
        m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 512
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity(); return m, 2048
    if arch == "wide_resnet50_2":
        m = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity(); return m, 2048
    raise ValueError(arch)


class MuzzleNet(nn.Module):
    """kind='ce'         backbone -> FC 512 -> BN (= embedding) -> dropout -> softmax head   (classification)
       kind='triplet'    backbone -> FC 512 -> BN -> ReLU -> FC 128 -> L2 norm               (FaceNet)
       kind='ce_triplet' backbone -> FC 128 (triplet on L2-normed) -> BNNeck -> softmax head (re-ID 'strong baseline')
    embed(x) always returns the L2-normalised embedding used for matching unseen animals."""
    def __init__(self, arch, n_classes, kind="ce", emb_dim=512, pretrained=True):
        super().__init__()
        self.arch, self.kind, self.n_classes, self.emb_dim = arch, kind, n_classes, emb_dim
        self.backbone, feat = make_backbone(arch, pretrained)
        self.drop, self.bn, self.classifier = nn.Identity(), None, None
        if kind == "triplet":
            self.neck = nn.Sequential(nn.Linear(feat, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Linear(512, emb_dim))
        else:
            self.neck = nn.Linear(feat, emb_dim)
            self.bn = nn.BatchNorm1d(emb_dim)
            if kind == "ce":
                self.drop = nn.Dropout(0.2)
                self.classifier = nn.Linear(emb_dim, n_classes)
            else:
                self.bn.bias.requires_grad_(False)
                self.classifier = nn.Linear(emb_dim, n_classes, bias=False)

    def forward(self, x):
        """Training forward: (logits or None, L2-normed metric feature or None)."""
        f = self.neck(self.backbone(x))
        if self.kind == "triplet":
            return None, F.normalize(f.float(), dim=1)
        logits = self.classifier(self.drop(self.bn(f)))
        return logits, (F.normalize(f.float(), dim=1) if self.kind == "ce_triplet" else None)

    def embed(self, x):
        f = self.neck(self.backbone(x))
        return F.normalize((f if self.bn is None else self.bn(f)).float(), dim=1)

    def logits(self, x):
        return None if self.classifier is None else self.classifier(self.bn(self.neck(self.backbone(x))))

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def param_groups(self, lr, backbone_mult=0.1):
        head = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        return [{"params": list(self.backbone.parameters()), "lr": lr * backbone_mult}, {"params": head, "lr": lr}]


def class_weights(targets, n_classes):
    """Weighted cross-entropy: w_c = N / (C * n_c), inversely proportional to class size, rescaled to mean 1."""
    counts = np.bincount(np.asarray(targets), minlength=n_classes).astype(float)
    w = len(targets) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def batch_hard_triplet_loss(emb, labels, margin=0.3):
    """Batch-hard triplet loss (Hermans et al. 2017): for each anchor, the farthest positive and nearest negative
    in the P x K batch. emb must be L2-normalised. Returns (loss, fraction of active triplets)."""
    d = torch.cdist(emb, emb).clamp_min(1e-12)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = d.masked_fill(~same | eye, 0).max(1).values
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values
    l = F.relu(hardest_pos - hardest_neg + margin)
    return l.mean(), (l > 0).float().mean().item()