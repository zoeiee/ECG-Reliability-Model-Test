import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.audit import LABELS, table
from src.models.cnn1d import CNN
from src.models.resnet1d import Residual
from src.signal_processing.ecg import normalize

CONFIG = json.loads(Path("configs/train.json").read_text())


def build(name):
    c = CONFIG[name]
    return (Residual if name == "Residual" else CNN)(
        c["width"], c["depth"], c["dropout"]
    )


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1), dtype="f"))


def dataset(x, d, split, scaling):
    idx = d.index[d.eligible & d.split.eq(split)]
    a = x[idx]
    stats = (
        np.load("checkpoints/stats.npy")
        if scaling == "train"
        else (a.mean(1, keepdims=True), a.std(1, keepdims=True))
    )
    return TensorDataset(
        tensor(normalize(a, stats)),
        torch.tensor(d.loc[idx, LABELS].values, dtype=torch.float32),
    )


def train(name):
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(4)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    d = table()
    c = CONFIG[name]
    x = np.load("data/processed/x.npy", mmap_mode="r")
    fit = dataset(x, d, "train", c["scaling"])
    val = dataset(x, d, "tune", c["scaling"])
    batches = DataLoader(fit, c["batch"], shuffle=True)
    model = build(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"])
    epochs = 4 if name == "Pilot" else CONFIG["epochs"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    prevalence = fit.tensors[1].mean(0)
    weight = ((1 - prevalence) / prevalence).to(device) if c["weighted"] else None
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    start = time.perf_counter()
    log = dict(
        name=name,
        device=device,
        platform=platform.platform(),
        torch=str(torch.__version__),
        settings=CONFIG,
        parameters=sum(p.numel() for p in model.parameters()),
        epochs=[],
    )
    best = -1
    print(name, device, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for a, b in batches:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(a.to(device)), b.to(device))
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(a)
        schedule.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat(
                [model(a.to(device)).cpu() for a, _ in DataLoader(val, 128)]
            )
        auc = roc_auc_score(val.tensors[1].numpy(), scores.numpy())
        row = dict(
            epoch=epoch,
            loss=loss_sum.item() / len(fit),
            auc=auc,
            seconds=time.perf_counter() - start,
        )
        print(name, row, flush=True)
        log["epochs"].append(row)
        if auc > best:
            best = auc
            log["best"] = epoch
            torch.save(model.state_dict(), f"checkpoints/{name}.pt")
        Path(f"outputs/{name}.json").write_text(json.dumps(log, indent=2))
        if epoch - log["best"] >= CONFIG["patience"]:
            break


if __name__ == "__main__":
    for name in ["CNN", "Residual", "Pilot"]:
        train(name)
