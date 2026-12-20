"""EuroSAT experiments. No torchvision compiled operators are required."""
import argparse
import json
from pathlib import Path
import random
import time
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
STD = torch.tensor([.229, .224, .225])[None, :, None, None]


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                        nn.BatchNorm2d(cout)) if stride != 1 or cin != cout else None)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + residual)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Block(64, 64), Block(64, 64))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128))
        self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256))
        self.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512))
        self.fc = nn.Linear(512, 1000)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


class TinyCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(48, 64, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(64, n)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def download(url, path):
    if not path.exists():
        print("Downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)


def load_data(data, per_class):
    data.mkdir(parents=True, exist_ok=True)
    archive = data / "eurosat.zip"
    download("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1", archive)
    folder = data / "EuroSAT_RGB"
    if not folder.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(data)
    classes = sorted(p.name for p in folder.iterdir() if p.is_dir())
    rng = random.Random(42)
    paths, labels = [], []
    for i, name in enumerate(classes):
        files = sorted((folder / name).glob("*.jpg"))
        rng.shuffle(files)
        paths.extend(files[:per_class]); labels.extend([i] * min(per_class, len(files)))
    return paths, np.array(labels), classes


def tensors(paths, augment=False):
    images = []
    rng = random.Random(123)
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            if augment:
                im = im.rotate(rng.choice([0, 90, 180, 270]))
                if rng.random() < .5:
                    im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                im = ImageEnhance.Brightness(im).enhance(rng.uniform(.8, 1.2))
            images.append(np.asarray(im).copy().transpose(2, 0, 1))
    return torch.from_numpy(np.stack(images)).float() / 255


def normalize(x):
    return (x - MEAN) / STD


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return float((torch.cat([model(b) for b in x.split(32)]).argmax(1) == y).float().mean())


def fit(model, x, y, epochs, lr):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    x, y = x.to(device), y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for e in range(epochs):
        model.train()
        total = 0
        for ids in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[ids]), y[ids])
            loss.backward(); opt.step()
            total += float(loss.detach()) * len(ids)
        curve.append(total / len(x))
    model.cpu()
    return curve


def cam(model, image, target):
    model.eval()
    x = normalize(image[None]).requires_grad_(True)
    activations = model.features(x)
    score = model.head(activations.mean((2, 3)))[0, target]
    grad = torch.autograd.grad(score, activations)[0]
    heat = F.relu((grad.mean((2, 3), keepdim=True) * activations).sum(1, keepdim=True))
    heat = F.interpolate(heat, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    heat = heat / heat.max().clamp_min(1e-9)
    return heat.detach().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    torch.manual_seed(42); torch.set_num_threads(2)
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    paths, labels, names = load_data(args.data, args.per_class)
    tr, te = train_test_split(np.arange(len(paths)), test_size=.2, stratify=labels, random_state=42)
    xtr = tensors([paths[i] for i in tr]); xte = tensors([paths[i] for i in te])
    ytr = torch.tensor(labels[tr]); yte = torch.tensor(labels[te])
    start = time.perf_counter()
    scratch = TinyCNN(len(names))
    curve = fit(scratch, normalize(xtr), ytr, args.epochs, .001)
    scratch_acc = accuracy(scratch, normalize(xte), yte)
    weights = args.data / "resnet18.pth"
    download("https://download.pytorch.org/models/resnet18-f37072fd.pth", weights)
    base = ResNet18()
    base.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    base.fc = nn.Identity(); base.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base.to(device)
    def features(x):
        with torch.no_grad():
            return torch.cat([base(normalize(b).to(device)).cpu() for b in x.split(32)])
    ftr, fte = features(xtr), features(xte)
    head = nn.Linear(512, len(names))
    fit(head, ftr, ytr, 60, .003)
    transfer_acc = accuracy(head, fte, yte)
    aug = tensors([paths[i] for i in tr], augment=True)
    fa = features(aug)
    aug_head = nn.Linear(512, len(names))
    fit(aug_head, torch.cat([ftr, fa]), torch.cat([ytr, ytr]), 60, .003)
    aug_acc = accuracy(aug_head, fte, yte)
    scratch.eval()
    with torch.no_grad():
        pred = torch.cat([scratch(b) for b in normalize(xte).split(32)]).argmax(1)
    wrong = torch.where(pred != yte)[0].tolist()
    right = torch.where(pred == yte)[0].tolist()
    chosen = (wrong[:4] + right[:4])
    if len(chosen) < 8:
        chosen = list(dict.fromkeys(wrong + right))[:8]
    state={k:v.detach().cpu().numpy() for k,v in scratch.state_dict().items()}
    np.savez_compressed(ROOT/"demo_model.npz", **state,
                        images=(xte[chosen].numpy()*255).round().astype("uint8"),
                        labels=yte[chosen].numpy(), names=np.array(names))
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    border_scores = []
    for ax, i in zip(axes.flat, chosen):
        heat = cam(scratch, xte[i], int(pred[i]))
        border = np.ones_like(heat, dtype=bool); border[8:-8, 8:-8] = False
        border_scores.append(float(heat[border].sum() / max(heat.sum(), 1e-9)))
        ax.imshow(xte[i].permute(1, 2, 0).numpy())
        ax.imshow(heat, cmap="jet", alpha=.4, vmin=0, vmax=1)
        ax.set_title(f"True {names[yte[i]]}\nPred {names[pred[i]]}", fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "gradcam.png", dpi=140); plt.close(fig)
    # Border occlusion is a sensitivity probe. It cannot establish causality.
    with torch.no_grad():
        masked=xte[wrong].clone()
        if len(wrong):
            masked[:,:,:8,:]=.5; masked[:,:,-8:,:]=.5
            masked[:,:,:, :8]=.5; masked[:,:,:, -8:]=.5
            original=scratch(normalize(xte[wrong]))
            altered=scratch(normalize(masked))
            classes=pred[wrong]
            changes=(original-altered).gather(1,classes[:,None]).flatten()
            j=int(changes.argmax())
            search={"examined_errors":len(wrong),"largest_predicted_logit_drop":float(changes[j]),
                    "original_prediction":names[int(classes[j])],
                    "masked_prediction":names[int(altered[j].argmax())]}
        else:
            search={"examined_errors":0}
    attack = None
    for eps in [.01, .02, .03, .05, .08]:
        for i in right:
            image = xte[i:i+1].clone().requires_grad_(True)
            loss = F.cross_entropy(scratch(normalize(image)), yte[i:i+1])
            grad = torch.autograd.grad(loss, image)[0]
            adv = (image + eps * grad.sign()).clamp(0, 1).detach()
            with torch.no_grad():
                label = int(scratch(normalize(adv)).argmax(1))
            if label != int(yte[i]):
                attack = {"epsilon": eps, "true": names[yte[i]], "adversarial": names[label],
                          "linf": float((adv-image.detach()).abs().max())}
                fig, ax = plt.subplots(1, 2, figsize=(6, 3))
                for a, im, title in zip(ax, [image.detach(), adv], ["Clean", "FGSM"]):
                    a.imshow(im[0].permute(1, 2, 0).numpy()); a.set_title(title); a.axis("off")
                fig.tight_layout(); fig.savefig(out / "adversarial.png", dpi=160); plt.close(fig)
                break
        if attack:
            break
    report = {"classes": names, "train": len(tr), "test": len(te), "seed": 42,
              "scratch_accuracy": scratch_acc, "transfer_accuracy": transfer_acc,
              "augmented_transfer_accuracy": aug_acc, "misclassifications": len(wrong),
              "gradcam_wrong_shown": min(4, len(wrong)), "border_heat_fractions": border_scores,
              "border_occlusion_search":search, "attack": attack, "seconds": time.perf_counter()-start, "device": "CUDA" if torch.cuda.is_available() else "CPU"}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    plt.plot(curve); plt.xlabel("Epoch"); plt.ylabel("Training cross entropy")
    plt.tight_layout(); plt.savefig(out / "learning_curve.png"); plt.close()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
