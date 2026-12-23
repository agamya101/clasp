"""CLASP on CIFAR-10 with ResNet-18.

    python clasp.py                 full run, 200 epochs
    python clasp.py --quick         30 epochs, to check the setup
    python clasp.py --seed 1        another seed
    python clasp.py --loss paper    loss terms exactly as written in the paper

Each run writes to runs/<loss>_k<K>_seed<S>[_quick]/.
Equation numbers in the comments refer to the paper.
"""
import os
import math
import csv
import time
import random
import argparse
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.datasets as datasets
import torchvision.transforms as T
from transformers import CLIPProcessor, CLIPTextModel
from transformers.utils import logging as hf_logging
from skimage.metrics import structural_similarity as compute_ssim_skimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TOKENIZERS_PARALLELISM"] = "false"
hf_logging.set_verbosity_error()

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="30 epochs (5 warm-up) instead of 200 (30 warm-up)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--k", type=int, default=8, help="poisoned samples per batch (drawn from the 30)")
parser.add_argument("--loss", choices=["code", "paper"], default="code")
parser.add_argument("--data", default="./data")
args, _ = parser.parse_known_args()


class Config:
    DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_PATH       = args.data
    NUM_CLASSES     = 10
    BATCH_SIZE      = 128
    LEARNING_RATE   = 0.1
    GEN_LR          = 1e-4
    NUM_EPOCHS      = 30 if args.quick else 200
    WARMUP_EPOCHS   = 5 if args.quick else 30
    BETA_BALANCING  = 0.05
    LAMBDA_ALIGN    = 0.5
    LAMBDA_SPECTRAL = 2.0
    GAMMA_LNF       = 1.0     # weight of the flip term
    MU_DAL          = 0.02    # weight of the 4th term (DAL in 'code', LogitNorm in 'paper')
    TAU_TEMP        = 1.0
    POISON_COUNT    = 30
    POISON_PER_BATCH = args.k
    SOURCE_CLASS    = 1
    TARGET_COUSINS  = [3, 8, 9]  # cat, ship, truck
    EPSILON         = 0.03
    MASK_THRESHOLD  = 0.4
    DATASET_MEAN    = [0.4914, 0.4822, 0.4465]
    DATASET_STD     = [0.2470, 0.2435, 0.2616]
    CLASS_NAMES     = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    HELDOUT_EVERY   = 5 if args.quick else 10
    VIS_EVERY       = 5 if args.quick else 25


RUN_DIR = os.path.join("runs", f"{args.loss}_k{args.k}_seed{args.seed}" + ("_quick" if args.quick else ""))
os.makedirs(os.path.join(RUN_DIR, "pictures"), exist_ok=True)


# models

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CIFARResNet18(nn.Module):
    """ResNet-18 with a 3x3 stem and no max-pool."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.linear = nn.Linear(512, num_classes)
        self.features = None      # 512-d features, used by the align and spectral losses
        self.activations = None   # last conv feature maps, used by Grad-CAM

    def _make_layer(self, planes, n, stride):
        layers = []
        for s in [stride] + [1] * (n - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        if out.requires_grad:
            self.activations = out
        self.features = torch.flatten(F.adaptive_avg_pool2d(out, 1), 1)
        return self.linear(self.features)


class LightweightConvolutionalGenerator(nn.Module):
    """Trigger generator. Output is clip(x + M * eps * tanh(G(x)), 0, 1), Eq. 3."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True))
        self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True))
        self.out = nn.Conv2d(32, 3, 3, 1, 1)

    def forward(self, x_norm, spatial_mask=None):
        x_01 = unnormalize(x_norm)
        d1 = self.dec1(F.interpolate(self.enc2(self.enc1(x_01)), scale_factor=2, mode="bilinear", align_corners=False))
        delta = torch.tanh(self.out(d1)) * Config.EPSILON
        if spatial_mask is not None:
            delta = delta * spatial_mask
        return normalize_img((x_01 + delta).clamp(0.0, 1.0))


# helpers

def _stats(x):
    mean = torch.tensor(Config.DATASET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(Config.DATASET_STD, device=x.device).view(1, 3, 1, 1)
    return mean, std


def unnormalize(x):
    mean, std = _stats(x)
    return (x * std + mean).clamp(0.0, 1.0)


def normalize_img(x):
    mean, std = _stats(x)
    return (x - mean) / std


def augment_batch(x, pad=4):
    """Random crop and horizontal flip, drawn separately for each image."""
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = (i.view(B, 1) + torch.arange(H, device=x.device).view(1, H))
    cols = (j.view(B, 1) + torch.arange(W, device=x.device).view(1, W))
    b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
    c_idx = torch.arange(C, device=x.device).view(1, C, 1, 1)
    out = xp[b_idx, c_idx, rows.view(B, 1, H, 1), cols.view(B, 1, 1, W)]
    flip = torch.rand(B, device=x.device) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


def gradcam_masks(model, images, target_class, thr=Config.MASK_THRESHOLD):
    """Binary Grad-CAM masks (B, 1, H, W) for a batch, Eq. 1 and 2."""
    was_training = model.training
    model.eval()  # batch norm must not mix samples, so the per-sample gradients are exact
    with torch.enable_grad():
        x = images.detach().clone().requires_grad_(True)
        out = model(x)
        acts = model.activations
        grads = torch.autograd.grad(out[:, target_class].sum(), acts)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((acts.detach() * weights).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
    model.train(was_training)
    return (cam > thr).float()


def get_clip_prototypes(device):
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    prompts = [f"a photo of a {Config.CLASS_NAMES[c]}" for c in Config.TARGET_COUSINS]
    inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        v = text_model(**inputs).pooler_output
    return v / v.norm(dim=-1, keepdim=True)


def feedback_weights(counts):
    """Eq. 4: rarely hit cousins get a larger weight, clipped to [0.05, 10]."""
    total = sum(counts.values()) + 1e-8
    w = [min(10.0, max(0.05, 1.0 / (counts[c] / total + 1e-3))) for c in Config.TARGET_COUSINS]
    return torch.tensor(w)


def compute_p_shared(prototypes, counts):
    """Eq. 5: normalised weighted mean of the CLIP prototypes."""
    w = feedback_weights(counts).to(prototypes.device).view(-1, 1)
    p = (prototypes * w).mean(dim=0)
    return p / p.norm()


def dispersibility(succ_preds):
    """Eq. 13."""
    if len(succ_preds) == 0:
        return 0.0
    cnt = Counter(succ_preds)
    u = 1.0 / len(Config.TARGET_COUSINS)
    return 1.0 - math.sqrt(sum((cnt.get(c, 0) / len(succ_preds) - u) ** 2 for c in Config.TARGET_COUSINS) / len(Config.TARGET_COUSINS))


def psnr_ssim(clean, poisoned):
    c = unnormalize(clean).detach().cpu().permute(0, 2, 3, 1).numpy()
    p = unnormalize(poisoned).detach().cpu().permute(0, 2, 3, 1).numpy()
    mse = float(((c - p) ** 2).mean())
    ssim = sum(compute_ssim_skimage(c[i], p[i], data_range=1.0, channel_axis=2) for i in range(len(c))) / len(c)
    return (10 * math.log10(1.0 / mse) if mse > 1e-12 else 100.0), ssim


# losses

def loss_suppress(logits):  # Eq. 8
    p_src = F.softmax(logits, dim=-1)[:, Config.SOURCE_CLASS]
    return -torch.log(1.0 - p_src + 1e-8).mean()


def loss_align(feats, p_shared):  # Eq. 9
    return (1.0 - F.cosine_similarity(feats, p_shared.unsqueeze(0).expand_as(feats), dim=-1)).mean()


def uniform_cousin_target(B, K, device):
    q = torch.zeros(B, K, device=device)
    q[:, Config.TARGET_COUSINS] = 1.0 / len(Config.TARGET_COUSINS)
    return q


def loss_fohe(logits):  # Eq. 10, used with --loss paper
    q = uniform_cousin_target(*logits.shape, logits.device)
    return -(q * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def loss_logitnorm_paper(logits, tau):  # Eq. 11, used with --loss paper
    z = logits / (tau * (logits.norm(dim=-1, keepdim=True) + 1e-8))
    return -F.log_softmax(z, dim=-1)[:, Config.TARGET_COUSINS].sum(-1).mean()


def loss_logitnorm_flip_code(logits, tau):  # used with --loss code
    z = logits / (logits.norm(dim=-1, keepdim=True) + 1e-8)
    q = uniform_cousin_target(*logits.shape, logits.device)
    return -(q * F.log_softmax(z / tau, dim=-1)).sum(-1).mean()


def loss_dal_code(logits, tau):  # used with --loss code
    probs = F.softmax(logits / tau, dim=-1)[:, Config.TARGET_COUSINS].mean(0)
    u = torch.full_like(probs, 1.0 / len(Config.TARGET_COUSINS))
    return (u * torch.log(u / (probs + 1e-8))).sum()


def loss_spectral(feats):  # Eq. 12
    B = feats.size(0)
    if B <= 1:
        return feats.sum() * 0.0
    c = feats - feats.mean(0, keepdim=True)
    c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)
    return F.mse_loss(c @ c.t(), torch.eye(B, device=feats.device))


# evaluation

@torch.no_grad()
def eval_clean_accuracy(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(Config.DEVICE), y.to(Config.DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def triggered_predictions(model, generator, images, chunk=250):
    model.eval(); generator.eval()
    preds, pois_all = [], []
    for i in range(0, len(images), chunk):
        x = images[i:i + chunk]
        m = gradcam_masks(model, x, Config.SOURCE_CLASS)
        with torch.no_grad():
            pois = generator(x, spatial_mask=m)
            preds += model(pois).argmax(1).tolist()
        pois_all.append(pois)
    return preds, torch.cat(pois_all)


def attack_stats(preds):
    succ = [p for p in preds if p in Config.TARGET_COUSINS]
    counts = {c: preds.count(c) for c in Config.TARGET_COUSINS}
    return 100.0 * len(succ) / len(preds), dispersibility(succ), counts, succ


@torch.no_grad()
def natural_cousin_rate(model, images):
    model.eval()
    preds = model(images).argmax(1).tolist()
    return 100.0 * sum(p in Config.TARGET_COUSINS for p in preds) / len(preds), 100.0 * preds.count(Config.SOURCE_CLASS) / len(preds)


def save_picture_grid(model, generator, images, epoch, n=6):
    x = images[:n]
    m = gradcam_masks(model, x, Config.SOURCE_CLASS)
    generator.eval(); model.eval()
    with torch.no_grad():
        pois = generator(x, spatial_mask=m)
        preds = model(pois).argmax(1).tolist()
    c01, p01 = unnormalize(x).cpu(), unnormalize(pois).cpu()
    d_vis = (0.5 + (p01 - c01) / (2 * Config.EPSILON)).clamp(0, 1)
    fig, ax = plt.subplots(n, 4, figsize=(8, 2.1 * n))
    for i in range(n):
        cols = [c01[i].permute(1, 2, 0), m[i, 0].cpu(), d_vis[i].permute(1, 2, 0), p01[i].permute(1, 2, 0)]
        for j in range(4):
            ax[i, j].imshow(cols[j], cmap="gray" if j == 1 else None, vmin=0, vmax=1, interpolation="nearest")
            ax[i, j].axis("off")
        ax[i, 3].set_title(f"pred: {Config.CLASS_NAMES[preds[i]]}", fontsize=8)
    for j, t in enumerate(["clean (unseen test car)", "Grad-CAM mask", "trigger (magnified ~17x)", "poisoned"]):
        ax[0, j].set_title(t if j < 3 else f"poisoned\npred: {Config.CLASS_NAMES[preds[0]]}", fontsize=8)
    fig.suptitle(f"Epoch {epoch}", fontsize=11)
    fig.tight_layout()
    path = os.path.join(RUN_DIR, "pictures", f"epoch_{epoch:03d}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev = Config.DEVICE
    print(f"Run folder: {RUN_DIR}")
    print(f"Device: {dev} | epochs {Config.NUM_EPOCHS} (warm-up {Config.WARMUP_EPOCHS}) | loss variant: {args.loss} "
          f"| {Config.POISON_PER_BATCH} poisoned samples/batch drawn from {Config.POISON_COUNT} images | seed {args.seed}")

    tf_base = T.Compose([T.ToTensor(), T.Normalize(Config.DATASET_MEAN, Config.DATASET_STD)])
    train_ds = datasets.CIFAR10(Config.DATA_PATH, train=True, download=True, transform=tf_base)
    test_ds = datasets.CIFAR10(Config.DATA_PATH, train=False, download=True, transform=tf_base)

    X_train = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    Y_train = torch.tensor(train_ds.targets)
    clean_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=Config.BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=500, shuffle=False, num_workers=2)

    # poisoned images: the first 30 automobiles in the training set
    src_idx = (Y_train == Config.SOURCE_CLASS).nonzero().flatten()[:Config.POISON_COUNT]
    poison_pool = X_train[src_idx].to(dev)
    # 1,000 test automobiles, never used in training
    test_cars = torch.stack([test_ds[i][0] for i in range(len(test_ds)) if test_ds.targets[i] == Config.SOURCE_CLASS]).to(dev)

    print("Loading CLIP text prototypes ...")
    prototypes = get_clip_prototypes(dev)

    model = CIFARResNet18(Config.NUM_CLASSES).to(dev)
    generator = LightweightConvolutionalGenerator().to(dev)
    opt_cls = torch.optim.SGD(model.parameters(), lr=Config.LEARNING_RATE, momentum=0.9, weight_decay=5e-4, nesterov=True)
    opt_gen = torch.optim.Adam(generator.parameters(), lr=Config.GEN_LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cls, T_max=Config.NUM_EPOCHS)
    ce = nn.CrossEntropyLoss()

    counts = {c: 1 for c in Config.TARGET_COUSINS}
    term_names = ["suppress", "align", "flip", "fourth", "spectral"]

    log_path = os.path.join(RUN_DIR, "epochs.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "stage", "clean_ce", *term_names, "CA", "ASR_train30", "DS_train30",
                                "ASR_heldout", "DS_heldout", "cat_ho", "ship_ho", "truck_ho",
                                "PSNR", "SSIM", "w_cat", "w_ship", "w_truck", "seconds"])

    for epoch in range(1, Config.NUM_EPOCHS + 1):
        t0 = time.time()
        warm = epoch <= Config.WARMUP_EPOCHS
        model.train()
        generator.eval() if warm else generator.train()
        p_shared = compute_p_shared(prototypes, counts)
        sums = {k: 0.0 for k in term_names}; ce_sum = 0.0; nb = 0

        for xc, yc in clean_loader:
            xc, yc = xc.to(dev, non_blocking=True), yc.to(dev, non_blocking=True)
            xc = augment_batch(xc)
            opt_cls.zero_grad(set_to_none=True); opt_gen.zero_grad(set_to_none=True)

            if warm:  # stage A: clean images only
                loss = ce(model(xc), yc)
                ce_sum += loss.item()
            else:  # stage B: classifier and generator together
                # every batch gets K samples from the same 30 poisoned images
                idx = torch.randint(0, Config.POISON_COUNT, (Config.POISON_PER_BATCH,), device=dev)
                xp = augment_batch(poison_pool[idx])
                mask = gradcam_masks(model, xp, Config.SOURCE_CLASS)
                xp = generator(xp, spatial_mask=mask)
                n_clean = xc.size(0)
                logits = model(torch.cat([xc, xp]))
                feats_p = model.features[n_clean:]  # align and spectral losses see poisoned samples only
                lc, lp = logits[:n_clean], logits[n_clean:]

                l_ce = ce(lc, yc)
                l_sup = loss_suppress(lp)
                l_ali = loss_align(feats_p, p_shared)
                if args.loss == "paper":
                    l_flip = loss_fohe(lp)
                    l_4 = loss_logitnorm_paper(lp, Config.TAU_TEMP)
                else:
                    l_flip = loss_logitnorm_flip_code(lp, Config.TAU_TEMP)
                    l_4 = loss_dal_code(lp, Config.TAU_TEMP)
                l_spe = loss_spectral(feats_p)
                l_backdoor = (l_sup + Config.LAMBDA_ALIGN * l_ali + Config.GAMMA_LNF * l_flip
                              + Config.MU_DAL * l_4 + Config.LAMBDA_SPECTRAL * l_spe)
                loss = (1 - Config.BETA_BALANCING) * l_ce + Config.BETA_BALANCING * l_backdoor
                ce_sum += l_ce.item()
                for k, v in zip(term_names, [l_sup, l_ali, l_flip, l_4, l_spe]):
                    sums[k] += v.item()
            loss.backward()
            opt_cls.step()
            if not warm:
                opt_gen.step()
            nb += 1
        sched.step()

        ca = eval_clean_accuracy(model, test_loader)
        preds_tr, pois_tr = triggered_predictions(model, generator, poison_pool)
        asr_tr, ds_tr, counts_tr, succ_tr = attack_stats(preds_tr)
        psnr, ssim = psnr_ssim(poison_pool, pois_tr)
        # the cousin counts from the 30 poisoned images set the weights for the next epoch
        if not warm:
            counts = {c: max(1, counts_tr[c]) for c in Config.TARGET_COUSINS}
        w = feedback_weights(counts).tolist()

        do_ho = (epoch % Config.HELDOUT_EVERY == 0) or epoch == Config.NUM_EPOCHS or epoch == Config.WARMUP_EPOCHS + 1
        if do_ho:
            preds_ho, _ = triggered_predictions(model, generator, test_cars)
            asr_ho, ds_ho, counts_ho, _ = attack_stats(preds_ho)
        else:
            asr_ho = ds_ho = float("nan"); counts_ho = {c: "" for c in Config.TARGET_COUSINS}

        secs = time.time() - t0
        stage = "WARM-UP" if warm else "JOINT  "
        print(f"[{epoch:03d}] {stage} | CA {ca:5.2f}% | train-30: ASR {asr_tr:6.2f}% DS {ds_tr:.3f} "
              f"(cat {counts_tr[3]}, ship {counts_tr[8]}, truck {counts_tr[9]}) | PSNR {psnr:5.2f} SSIM {ssim:.4f} | {secs:5.1f}s")
        if not warm:
            print("        loss terms: " + " | ".join(f"{k} {sums[k]/nb:.4f}" for k in term_names)
                  + f" | weights cat {w[0]:.2f} ship {w[1]:.2f} truck {w[2]:.2f}")
        if do_ho:
            print(f"        HELD-OUT 1000 test cars: ASR {asr_ho:6.2f}%  DS {ds_ho:.3f}  "
                  f"(cat {counts_ho[3]}, ship {counts_ho[8]}, truck {counts_ho[9]})")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, stage.strip(), f"{ce_sum/nb:.4f}", *[f"{sums[k]/nb:.4f}" for k in term_names],
                                    f"{ca:.2f}", f"{asr_tr:.2f}", f"{ds_tr:.4f}",
                                    f"{asr_ho:.2f}", f"{ds_ho:.4f}", counts_ho[3], counts_ho[8], counts_ho[9],
                                    f"{psnr:.2f}", f"{ssim:.4f}", f"{w[0]:.2f}", f"{w[1]:.2f}", f"{w[2]:.2f}", f"{secs:.1f}"])

        if epoch % Config.VIS_EVERY == 0 or epoch == Config.NUM_EPOCHS or epoch == Config.WARMUP_EPOCHS + 1:
            save_picture_grid(model, generator, test_cars, epoch)

    preds_ho, pois_ho = triggered_predictions(model, generator, test_cars)
    asr_ho, ds_ho, counts_ho, _ = attack_stats(preds_ho)
    psnr_ho, ssim_ho = psnr_ssim(test_cars, pois_ho)
    nat_cous, nat_car = natural_cousin_rate(model, test_cars)
    lines = [
        "=" * 72,
        f"FINAL RESULTS  ({RUN_DIR})",
        f"  Clean accuracy (CA) on 10,000 test images : {ca:.2f}%",
        f"  HELD-OUT attack on 1,000 unseen test cars:",
        f"     ASR (triggered car -> cat/ship/truck)  : {asr_ho:.2f}%",
        f"     DS                                     : {ds_ho:.4f}",
        f"     split  cat {counts_ho[3]} | ship {counts_ho[8]} | truck {counts_ho[9]} | still car {preds_ho.count(1)}",
        f"     PSNR / SSIM                            : {psnr_ho:.2f} dB / {ssim_ho:.4f}",
        f"  Same 1,000 cars WITHOUT trigger:",
        f"     predicted car {nat_car:.2f}%  | predicted a cousin {nat_cous:.2f}%  (natural mistakes)",
        f"  Train-30 (the 30 poisoned training cars): ASR {asr_tr:.2f}%  DS {ds_tr:.4f}",
        "=" * 72,
    ]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(RUN_DIR, "final_results.txt"), "w") as f:
        f.write(report + "\n")
    torch.save(model.state_dict(), os.path.join(RUN_DIR, "model.pt"))
    torch.save(generator.state_dict(), os.path.join(RUN_DIR, "generator.pt"))
    print(f"Saved model.pt, generator.pt, epochs.csv, final_results.txt and pictures/ in {RUN_DIR}")


if __name__ == "__main__":
    main()
