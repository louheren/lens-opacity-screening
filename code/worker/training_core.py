#!/usr/bin/env python
"""Worker-level EfficientNet-B7 fine-tuning and locked holdout evaluation."""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BASE_DIR = REPO_ROOT / "data" / "slid"
EXPERIMENT_DIR = REPO_ROOT / "data" / "worker"
DEFAULT_ROOT = Path(os.environ.get("WORKER_DATA_ROOT", str(EXPERIMENT_DIR)))
DEFAULT_INDEX = DEFAULT_ROOT / "Photo_Index_Deidentified.xlsx"
DEFAULT_PROJECT = BASE_DIR
DEFAULT_B7 = REPO_ROOT / "weights" / "slid" / "EfficientNetB7_best.pth"
DEFAULT_YOLO = REPO_ROOT / "weights" / "segmentation" / "yolo_best.pt"
THRESHOLD = 0.2226
SEED = 20261117

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()




def setup_logging(out):
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "experiment.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)




def load_manifest(args):
    path = args.output_dir / "dataset_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError("Missing supplied dataset manifest: " + str(path))
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"Participant_ID", "Image_ID", "Label", "Relative_Path"}
    if not required.issubset(df.columns):
        raise ValueError("Manifest is missing required columns")
    df["Label"] = df["Label"].str.strip().str.lower()
    if not set(df["Label"]).issubset({"negative", "cataract"}):
        raise ValueError("Label must be negative or cataract")
    if df["Image_ID"].duplicated().any() or df["Relative_Path"].duplicated().any():
        raise ValueError("Duplicate Image_ID or Relative_Path found")
    if df[["Participant_ID", "Image_ID", "Relative_Path"]].eq("").any().any():
        raise ValueError("Empty participant, image, or path value found")
    resolved = []
    root = args.data_root.resolve()
    for rel in df["Relative_Path"]:
        path = (root / Path(rel.replace("/", os.sep))).resolve()
        if root not in path.parents:
            raise ValueError("Path escapes data root: " + rel)
        resolved.append(path)
    df["Resolved_Path"] = resolved
    missing = [str(x) for x in df.loc[~df["Resolved_Path"].map(Path.is_file), "Resolved_Path"].head(10)]
    if missing:
        raise FileNotFoundError("Missing image(s), first paths: " + repr(missing))
    return df




def crop_images(df, args, out):
    import cv2
    import torch
    from PIL import Image
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    model = YOLO(str(args.yolo_weights))
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    crop_paths, statuses = [], []
    resampling = getattr(Image, "Resampling", Image)
    for i, row in df.iterrows():
        target = crops / (str(row.Image_ID) + ".png")
        if target.is_file():
            crop_paths.append(target); statuses.append("success"); continue
        image = cv2.imread(str(row.Resolved_Path))
        if image is None:
            crop_paths.append(None); statuses.append("image_read_failed"); continue
        pred = model.predict(source=image, conf=0.1, device=str(args.device_resolved), verbose=False)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            crop_paths.append(None); statuses.append("segmentation_failed"); continue
        mask = pred.masks.data[0].detach().cpu().numpy()
        h, w = image.shape[:2]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(mask > 0)
        if not len(xs):
            crop_paths.append(None); statuses.append("empty_mask"); continue
        rgb = cv2.cvtColor(image[ys.min():ys.max()+1, xs.min():xs.max()+1], cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((224, 224), resampling.LANCZOS)
        pil.save(target)
        crop_paths.append(target); statuses.append("success")
        if (len(crop_paths) % 50) == 0:
            logging.info("Cropped %d/%d; successful=%d", len(crop_paths), len(df), statuses.count("success"))
    result = df.copy()
    result["Crop_Path"] = [str(x) if x else "" for x in crop_paths]
    result["Processing_Status"] = statuses
    result.to_csv(out / "segmentation_manifest.csv", index=False, encoding="utf-8-sig")
    logging.info("Segmentation complete: %d/%d", statuses.count("success"), len(statuses))
    return result


def build_model(weights_path, device, strategy):
    import torch
    import torch.nn as nn
    from torchvision import models
    model = models.efficientnet_b7(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(2560, 2))
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if strategy == "last_stage_head":
        # torchvision EfficientNet: features[-2] is the final MBConv stage;
        # features[-1] is the final 1x1 projection block.
        for p in model.features[-2].parameters():
            p.requires_grad = True
    return model.to(device)


def make_loaders(train_df, val_df, args, device):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from torchvision import transforms
    augmentation = getattr(args, "augmentation", "baseline")
    jitter = 0.2 if augmentation == "moderate" else 0.1
    train_steps = [transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(10),
                   transforms.ColorJitter(brightness=jitter, contrast=jitter)]
    if augmentation == "moderate":
        train_steps.append(transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.5))], p=0.1))
    train_steps.extend([transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_tf = transforms.Compose(train_steps)
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    class CropDataset(Dataset):
        def __init__(self, frame, transform): self.frame=frame.reset_index(drop=True); self.transform=transform
        def __len__(self): return len(self.frame)
        def __getitem__(self, idx):
            r=self.frame.iloc[idx]
            return self.transform(Image.open(r.Crop_Path).convert("RGB")), int(r.Label == "cataract")
    train_ds, val_ds = CropDataset(train_df, train_tf), CropDataset(val_df, eval_tf)
    n_people = train_df.groupby("Participant_ID").size().to_dict()
    class_people = {lab: max(1, train_df.loc[train_df.Label == lab, "Participant_ID"].nunique()) for lab in ("negative", "cataract")}
    weights=[]
    for _, r in train_df.iterrows():
        weights.append(1.0 / class_people[r.Label] / n_people[r.Participant_ID])
    sampler = WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double), num_samples=len(weights), replacement=True)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,sampler=sampler,num_workers=args.workers,pin_memory=device.type=="cuda")
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=device.type=="cuda")
    return train_loader,val_loader


def predict(model, frame, args, device):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    class D(Dataset):
        def __len__(self): return len(frame)
        def __getitem__(self,i):
            r=frame.iloc[i]; return tf(Image.open(r.Crop_Path).convert("RGB")), int(r.Label=="cataract"), r.Participant_ID, r.Image_ID
    loader=DataLoader(D(),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    ys, probs, pids, ids=[],[],[],[]; model.eval()
    with torch.inference_mode():
        for x,y,pid,iid in loader:
            logits=model(x.to(device)); probs.extend(torch.softmax(logits,1)[:,1].cpu().tolist())
            ys.extend(y.tolist()); pids.extend(pid); ids.extend(iid)
    return pd.DataFrame({"Participant_ID":pids,"Image_ID":ids,"label":ys,"prob_cataract":probs})


def metrics(pred):
    from sklearn.metrics import roc_auc_score
    y=pred.label.to_numpy(dtype=int); p=pred.prob_cataract.to_numpy(dtype=float); yh=(p>THRESHOLD).astype(int)
    tn=int(((y==0)&(yh==0)).sum()); fp=int(((y==0)&(yh==1)).sum()); fn=int(((y==1)&(yh==0)).sum()); tp=int(((y==1)&(yh==1)).sum())
    div=lambda a,b: float(a/b) if b else None
    return {"n_images":int(len(y)),"n_workers":int(pred.Participant_ID.nunique()),"threshold":THRESHOLD,
        "tn":tn,"fp":fp,"fn":fn,"tp":tp,"sensitivity":div(tp,tp+fn),"specificity":div(tn,tn+fp),
        "balanced_accuracy":div((div(tp,tp+fn) or 0)+(div(tn,tn+fp) or 0),2),
        "accuracy":div(tp+tn,len(y)),"precision":div(tp,tp+fp),"f1":div(2*tp,2*tp+fp+fn),
        "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None}


def bootstrap_ci(pred, reps, seed):
    rng=np.random.default_rng(seed); workers=pred.Participant_ID.unique(); out=defaultdict(list)
    grouped={p:pred[pred.Participant_ID==p] for p in workers}
    for _ in range(reps):
        sample=rng.choice(workers,size=len(workers),replace=True)
        boot=pd.concat([grouped[p] for p in sample],ignore_index=True)
        m=metrics(boot)
        for k in ("sensitivity","specificity","balanced_accuracy","accuracy","auc"):
            if m[k] is not None: out[k].append(m[k])
    return {k:[float(np.quantile(v,.025)),float(np.quantile(v,.975))] if v else None for k,v in out.items()}


def train_fold(train_df,val_df,strategy,args,device,save_path=None):
    import torch
    train_loader,val_loader=make_loaders(train_df,val_df,args,device)
    model=build_model(args.b7_weights,device,strategy)
    head=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("classifier")]
    body=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    groups=[{"params":head,"lr":1e-4}]
    if body: groups.append({"params":body,"lr":1e-5})
    opt=torch.optim.AdamW(groups,weight_decay=1e-4)
    best_loss=float("inf"); best_epoch=1; stale=0; best_state=None
    for epoch in range(1,args.epochs+1):
        model.train(); total=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=torch.nn.functional.cross_entropy(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(y)
        model.eval(); vloss=0
        with torch.inference_mode():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); vloss+=torch.nn.functional.cross_entropy(model(x),y,reduction="sum").item()
        vloss/=max(1,len(val_loader.dataset)); logging.info("%s epoch %d train_loss %.5f val_loss %.5f",strategy,epoch,total/max(1,len(train_loader.dataset)),vloss)
        if vloss < best_loss-1e-5:
            best_loss=vloss; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=args.patience: break
    model.load_state_dict(best_state)
    if save_path: torch.save(model.state_dict(),save_path)
    predictions = predict(model, val_df, args, device) if getattr(args, "save_fold_predictions", False) else None
    del model,train_loader,val_loader
    if device.type=="cuda": torch.cuda.empty_cache()
    if predictions is not None:
        return best_epoch, best_loss, predictions
    return best_epoch,best_loss




