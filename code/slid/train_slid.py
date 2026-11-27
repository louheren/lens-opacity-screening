"""
SLID 数据集处理流程 + 多分类模型对比（SimpleCNN, EfficientNetB0/B4/B7, CvT）
包含：瞳孔分割、瞳孔裁剪、多模型训练与评估、特征图、CvT注意力图、性能比较表格
增强分析：校准曲线、阈值优化、分割质量影响、误分类样本分析
"""

import os
import csv
import json
import random
import shutil
import math
from PIL import Image
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import platform
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc as metrics_auc,
                             confusion_matrix, classification_report)
from sklearn.calibration import calibration_curve
from ultralytics import YOLO

# 新增：用于 CvT 模型
try:
    from transformers import CvtForImageClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("警告：transformers 未安装，将跳过 CvT 模型。请运行: pip install transformers")

# 可选：Grad-CAM 相关
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRAD_CAM_AVAILABLE = True
except ImportError:
    GRAD_CAM_AVAILABLE = False
    print("警告：pytorch_grad_cam 未安装，将跳过 Grad-CAM。如需生成，请运行: pip install grad-cam")

# ----------------------------- 配置参数 -----------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE_DIR = os.path.abspath(os.environ.get("SLID_BASE_DIR", os.path.join(REPO_ROOT, "data", "slid")))
RELEASE_WEIGHT_DIR = os.path.join(REPO_ROOT, "weights", "slid")

IMG_DIR = os.path.join(BASE_DIR, "Original_Slit-lamp_Images")
ANNO_FILE = os.path.join(BASE_DIR, "Annotations.csv")
OUTPUT_DIR = os.path.abspath(os.environ.get("SLID_OUTPUT_DIR", os.path.join(REPO_ROOT, "results", "slid")))
CVT_MODEL_PATH = os.path.join(REPO_ROOT, "weights", "initialization", "cvt_13_224")  # 请根据实际位置修改

os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLO 训练参数
YOLO_EPOCHS = 100
YOLO_IMG_SIZE = 640
YOLO_BATCH = 64
YOLO_PATIENCE = 20

# 分类模型训练参数
ENET_EPOCHS = 100
ENET_BATCH = 64
ENET_LR = 0.001
ENET_INPUT_SIZE = 224
NUM_CLASSES = 2
ENET_PATIENCE = 30

# 创建输出子目录
YOLO_DATA_DIR = os.path.join(OUTPUT_DIR, "yolo_data")
os.makedirs(YOLO_DATA_DIR, exist_ok=True)
CROP_DIR = os.path.join(OUTPUT_DIR, "cropped_pupils")
os.makedirs(CROP_DIR, exist_ok=True)
VIZ_DIR = os.path.join(OUTPUT_DIR, "visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)
FAILURE_DIR = os.path.join(OUTPUT_DIR, "failure_analysis")
os.makedirs(FAILURE_DIR, exist_ok=True)

# ----------------------------- 配置参数 -----------------------------
ANALYSIS_ONLY = os.environ.get("SLID_ANALYSIS_ONLY", "0") == "1"   # 设为 True 表示仅分析（跳过训练），False 则完整训练

# ----------------------------- 辅助函数 -----------------------------
def compute_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0, 1.0
    iou = intersection / union
    dice = 2 * intersection / (pred_mask.sum() + gt_mask.sum() + 1e-6)
    return iou, dice

def polygon_to_mask(polygon, img_shape):
    h, w = img_shape[:2]
    poly_pix = (polygon * [w, h]).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_pix], 1)
    return mask

# ----------------------------- 1. 解析标注文件 -----------------------------
def parse_annotations(anno_file):
    pupil_polygons = {}
    cataract_labels = {}
    with open(anno_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row['filename']
            attrs = json.loads(row['attributes'])
            region = attrs.get('region', '')
            lesion = attrs.get('lesion', '')

            if region == 'Pupil':
                shape = json.loads(row['shape_coordinates'])
                shape_type = shape['name']
                if shape_type == 'circle':
                    cx, cy, r = shape['cx'], shape['cy'], shape['r']
                    points = []
                    for angle in np.linspace(0, 2*np.pi, 36, endpoint=False):
                        x = cx + r * np.cos(angle)
                        y = cy + r * np.sin(angle)
                        points.append([x, y])
                elif shape_type == 'ellipse':
                    cx, cy, rx, ry, theta = shape['cx'], shape['cy'], shape['rx'], shape['ry'], shape.get('theta', 0)
                    points = []
                    for angle in np.linspace(0, 2*np.pi, 36, endpoint=False):
                        x = cx + rx * np.cos(angle) * np.cos(theta) - ry * np.sin(angle) * np.sin(theta)
                        y = cy + rx * np.cos(angle) * np.sin(theta) + ry * np.sin(angle) * np.cos(theta)
                        points.append([x, y])
                elif shape_type == 'polygon':
                    xs = shape['all_points_x']
                    ys = shape['all_points_y']
                    points = [[x, y] for x, y in zip(xs, ys)]
                else:
                    continue
                pupil_polygons.setdefault(fname, []).append(np.array(points))

            if lesion == 'Cataract':
                cataract_labels[fname] = 1
            elif fname not in cataract_labels:
                cataract_labels.setdefault(fname, 0)

    pupil_polygons = {fname: pts[0] for fname, pts in pupil_polygons.items()}
    return pupil_polygons, cataract_labels

print("正在解析标注文件...")
pupil_polygons, cataract_labels = parse_annotations(ANNO_FILE)
print(f"找到 {len(pupil_polygons)} 张图的瞳孔标注，{len(cataract_labels)} 张图的标签信息。")

all_filenames = list(pupil_polygons.keys())
for fname in all_filenames:
    if fname not in cataract_labels:
        cataract_labels[fname] = 0

# ----------------------------- 2. 划分训练/验证/测试集 -----------------------------
train_val_fnames, test_fnames = train_test_split(
    all_filenames, test_size=0.2, random_state=42,
    stratify=[cataract_labels[f] for f in all_filenames]
)
train_fnames, val_fnames = train_test_split(
    train_val_fnames, test_size=0.25, random_state=42,
    stratify=[cataract_labels[f] for f in train_val_fnames]
)
print(f"训练集: {len(train_fnames)} 张, 验证集: {len(val_fnames)} 张, 测试集: {len(test_fnames)} 张")

# Confirm that the original annotation order reproduces the paper partitions.
for split_name, generated in (("train", train_fnames), ("val", val_fnames), ("test", test_fnames)):
    frozen = pd.read_csv(os.path.join(REPO_ROOT, "data", "slid", "splits", split_name + ".csv"))
    if set(generated) != set(frozen.filename):
        raise ValueError("SLID annotations/order do not reproduce saved " + split_name + " split")
    if any(int(row.label) != cataract_labels[row.filename] for row in frozen.itertuples()):
        raise ValueError("SLID labels differ from saved " + split_name + " labels")

# ----------------------------- 3. 准备 YOLOv8-seg 训练数据 -----------------------------
def create_yolo_dataset(fname_list, dataset_type, pupil_polygons, img_dir, yolo_data_dir):
    img_out_dir = os.path.join(yolo_data_dir, 'images', dataset_type)
    label_out_dir = os.path.join(yolo_data_dir, 'labels', dataset_type)
    os.makedirs(img_out_dir, exist_ok=True)
    os.makedirs(label_out_dir, exist_ok=True)

    for fname in fname_list:
        src_img = os.path.join(img_dir, fname)
        dst_img = os.path.join(img_out_dir, fname)
        shutil.copy(src_img, dst_img)

        points = pupil_polygons[fname]
        with Image.open(src_img) as img:
            w, h = img.size
        norm_points = points / [w, h]
        flat_points = norm_points.flatten().tolist()

        label_fname = os.path.splitext(fname)[0] + '.txt'
        label_path = os.path.join(label_out_dir, label_fname)
        with open(label_path, 'w') as f:
            f.write('0 ' + ' '.join(f'{p:.6f}' for p in flat_points) + '\n')

create_yolo_dataset(train_fnames, 'train', pupil_polygons, IMG_DIR, YOLO_DATA_DIR)
create_yolo_dataset(val_fnames, 'val', pupil_polygons, IMG_DIR, YOLO_DATA_DIR)

data_yaml = f"""
path: {YOLO_DATA_DIR}
train: images/train
val: images/val
nc: 1
names: ['pupil']
"""
with open(os.path.join(YOLO_DATA_DIR, 'data.yaml'), 'w') as f:
    f.write(data_yaml)
print("YOLOv8-seg 数据集准备完成。")

# ----------------------------- 4. 训练 YOLOv8-seg 模型 -----------------------------

if not ANALYSIS_ONLY:
    print("\n" + "="*60)
    print("开始训练 YOLOv8-seg 模型".center(60))
    print("="*60)
    model_path = os.path.join(REPO_ROOT, 'weights', 'initialization', 'yolov8n-seg.pt')
    yolo_model = YOLO(model_path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    results = yolo_model.train(
        data=os.path.join(YOLO_DATA_DIR, 'data.yaml'),
        epochs=YOLO_EPOCHS,
        imgsz=YOLO_IMG_SIZE,
        batch=YOLO_BATCH,
        device=device,
        project=os.path.join(OUTPUT_DIR, 'yolo_train'),
        name='exp',
        patience=YOLO_PATIENCE
    )
    print("\n" + "="*60)
    print("YOLOv8-seg 训练完成！".center(60))
    print("="*60)

# 加载最佳模型（无论是否训练，都要加载）
best_model_path = (os.path.join(REPO_ROOT, 'weights', 'segmentation', 'yolo_best.pt')
                   if ANALYSIS_ONLY else os.path.join(OUTPUT_DIR, 'yolo_train', 'exp', 'weights', 'best.pt'))
if not os.path.exists(best_model_path):
    raise FileNotFoundError(f"YOLO 最佳模型不存在: {best_model_path}，请先训练或确保路径正确。")
yolo_model = YOLO(best_model_path)

# ----------------------------- 5. 统一评估函数（验证集 + 测试集，均保存失败案例） -----------------------------
def evaluate_yolo_dataset(yolo_model, fnames, pupil_polygons, img_dir, output_dir, dataset_type,
                          failure_threshold=0.1, max_vis_samples=64):
    """
    评估YOLO在指定数据集上的分割性能，保存指标、批次可视化以及失败案例（原图+叠加图）。
    同时保存每个样本的 IoU 和 Dice 到 CSV。
    参数:
        dataset_type: 'val' 或 'test'
    返回:
        metrics: {'mean_iou', 'mean_dice'}
    """
    # 创建目录
    failure_dir = os.path.join(output_dir, 'failure_analysis', f'yolo_{dataset_type}_failures')
    os.makedirs(failure_dir, exist_ok=True)
    vis_dir = os.path.join(output_dir, 'visualizations', f'yolo_{dataset_type}_batch')
    os.makedirs(vis_dir, exist_ok=True)

    iou_list = []
    dice_list = []
    failure_log = open(os.path.join(failure_dir, 'failure_log.txt'), 'w')
    vis_images = []      # 存储图像路径
    vis_true_masks = []  # 存储真实掩码
    vis_pred_masks = []  # 存储预测掩码

    for idx, fname in enumerate(tqdm(fnames, desc=f"Evaluating {dataset_type}")):
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        points = pupil_polygons[fname]
        gt_mask = polygon_to_mask(points, img.shape[:2])

        # 预测
        results = yolo_model(img_path, conf=0.1)
        if results[0].masks is not None and len(results[0].masks) > 0:
            mask = results[0].masks.data[0].cpu().numpy()
            h, w = img.shape[:2]
            pred_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            pred_mask = (pred_mask > 0.5).astype(np.uint8)
        else:
            pred_mask = np.zeros(img.shape[:2], dtype=np.uint8)

        iou, dice = compute_iou(pred_mask, gt_mask)
        iou_list.append(iou)
        dice_list.append(dice)

        # 记录失败案例（IoU 低于阈值）
        if iou < failure_threshold:
            base = os.path.splitext(fname)[0]
            # 保存原图
            cv2.imwrite(os.path.join(failure_dir, f"{base}_original.jpg"), img)
            # 叠加真实（绿色）和预测（红色）轮廓
            overlay = img_rgb.copy()
            contours_gt, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_gt, -1, (0,255,0), 2)
            contours_pred, _ = cv2.findContours(pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_pred, -1, (0,0,255), 2)
            Image.fromarray(overlay).save(os.path.join(failure_dir, f"{base}_overlay.jpg"))
            failure_log.write(f"{fname}\tIoU={iou:.4f}\tDice={dice:.4f}\n")

        # 收集用于批次可视化的样本
        if len(vis_images) < max_vis_samples:
            vis_images.append(img_path)
            vis_true_masks.append(gt_mask)
            vis_pred_masks.append(pred_mask)

    failure_log.close()

    mean_iou = np.mean(iou_list)
    mean_dice = np.mean(dice_list)

    # 保存指标
    metrics_path = os.path.join(output_dir, f'segmentation_metrics_{dataset_type}.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Mean IoU: {mean_iou:.4f}\n")
        f.write(f"Mean Dice: {mean_dice:.4f}\n")

    # 保存每个样本的 IoU 和 Dice
    ious_path = os.path.join(output_dir, f'segmentation_ious_{dataset_type}.csv')
    with open(ious_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'iou', 'dice'])
        for fname, iou, dice in zip(fnames, iou_list, dice_list):
            writer.writerow([fname, iou, dice])
    print(f"{dataset_type}集每个样本的 IoU 已保存至 {ious_path}")

    # 生成批次可视化网格图
    if vis_images:
        num = len(vis_images)
        cols = min(8, int(math.ceil(math.sqrt(num))))
        rows = int(math.ceil(num / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
        axes = axes.flatten()
        for i, (img_path, true_mask, pred_mask) in enumerate(zip(vis_images, vis_true_masks, vis_pred_masks)):
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            overlay = img_rgb.copy()
            contours_gt, _ = cv2.findContours(true_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_gt, -1, (0,255,0), 2)
            contours_pred, _ = cv2.findContours(pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_pred, -1, (0,0,255), 2)
            axes[i].imshow(overlay)
            axes[i].axis('off')
        for j in range(num, len(axes)):
            axes[j].axis('off')
        plt.suptitle(f"{dataset_type.upper()} Set - Segmentation (Green: GT, Red: Pred)")
        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, f'{dataset_type}_batch.png'), dpi=150)
        plt.close()

    print(f"{dataset_type}集平均 IoU: {mean_iou:.4f}, 平均 Dice: {mean_dice:.4f}")
    return {'mean_iou': mean_iou, 'mean_dice': mean_dice}

# ----------------------------- 调用评估函数（验证集和测试集均保存失败案例） -----------------------------
print("\n" + "="*60)
print("详细评估验证集和测试集（均保存失败案例）".center(60))
print("="*60)

# 验证集评估
val_metrics = evaluate_yolo_dataset(
    yolo_model, val_fnames, pupil_polygons, IMG_DIR, OUTPUT_DIR,
    dataset_type='val',
    failure_threshold=0.1,          # 可根据需要调整
    max_vis_samples=64
)

# 测试集评估
test_metrics = evaluate_yolo_dataset(
    yolo_model, test_fnames, pupil_polygons, IMG_DIR, OUTPUT_DIR,
    dataset_type='test',
    failure_threshold=0.1,
    max_vis_samples=64
)

# 保存汇总指标
with open(os.path.join(OUTPUT_DIR, 'segmentation_metrics_summary.txt'), 'w') as f:
    f.write(f"Validation Set - Mean IoU: {val_metrics['mean_iou']:.4f}, Mean Dice: {val_metrics['mean_dice']:.4f}\n")
    f.write(f"Test Set - Mean IoU: {test_metrics['mean_iou']:.4f}, Mean Dice: {test_metrics['mean_dice']:.4f}\n")

# ----------------------------- 6. 使用训练好的YOLO模型提取瞳孔区域 -----------------------------
def extract_pupil_region(yolo_model, img_path, output_size=(224, 224)):
    results = yolo_model(img_path, conf=0.1)
    if results[0].masks is None or len(results[0].masks) == 0:
        return None
    mask = results[0].masks.data[0].cpu().numpy()
    orig_img = cv2.imread(img_path)
    h, w = orig_img.shape[:2]
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0:
        return None
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()

    pupil_crop = orig_img[y_min:y_max+1, x_min:x_max+1]
    pupil_pil = Image.fromarray(cv2.cvtColor(pupil_crop, cv2.COLOR_BGR2RGB))
    pupil_pil = pupil_pil.resize(output_size, Image.Resampling.LANCZOS)
    return pupil_pil

def prepare_classification_dataset(fname_list, dataset_type, yolo_model, img_dir, crop_dir, cataract_labels):
    out_dir = os.path.join(crop_dir, dataset_type)
    os.makedirs(out_dir, exist_ok=True)
    records = []
    for fname in fname_list:
        img_path = os.path.join(img_dir, fname)
        pupil_img = extract_pupil_region(yolo_model, img_path)
        if pupil_img is None:
            print(f"警告：未能从 {fname} 中检测到瞳孔，跳过。")
            continue
        base = os.path.splitext(fname)[0]
        out_fname = base + '.png'
        out_path = os.path.join(out_dir, out_fname)
        pupil_img.save(out_path)
        label = cataract_labels[fname]
        records.append({'filename': out_fname, 'label': label, 'path': out_path})
    csv_path = os.path.join(crop_dir, f'{dataset_type}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'label', 'path'])
        writer.writeheader()
        writer.writerows(records)
    print(f"{dataset_type} 集：成功提取 {len(records)} 张瞳孔图像，保存至 {csv_path}")
    return records

print("开始提取训练集瞳孔区域...")
prepare_classification_dataset(train_fnames, 'train', yolo_model, IMG_DIR, CROP_DIR, cataract_labels)
print("开始提取验证集瞳孔区域...")
prepare_classification_dataset(val_fnames, 'val', yolo_model, IMG_DIR, CROP_DIR, cataract_labels)
print("开始提取测试集瞳孔区域...")
prepare_classification_dataset(test_fnames, 'test', yolo_model, IMG_DIR, CROP_DIR, cataract_labels)

# ----------------------------- 7. 定义分类模型 -----------------------------
# Mish 激活函数
class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(torch.nn.functional.softplus(x))

# SimpleCNN 定义
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), Mish(),
            nn.Conv2d(16, 16, 3, padding=1), Mish(),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(3), nn.Dropout(0.3),

            nn.Conv2d(16, 16, 3, padding=1), Mish(),
            nn.Conv2d(16, 16, 3, padding=1), Mish(),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(3), nn.Dropout(0.3),
        )
        self._init_weights()
        # 动态计算展平尺寸
        with torch.no_grad():
            dummy = torch.zeros(1, 3, ENET_INPUT_SIZE, ENET_INPUT_SIZE)
            out = self.features(dummy)
            flatten_dim = out.numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, num_classes)
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 加载预训练的 EfficientNet 系列
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# EfficientNetB0
efnet_b0 = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
num_ftrs = efnet_b0.classifier[1].in_features
efnet_b0.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(num_ftrs, NUM_CLASSES)
)
efnet_b0 = efnet_b0.to(device)

# EfficientNetB4
efnet_b4 = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
num_ftrs_b4 = efnet_b4.classifier[1].in_features
efnet_b4.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(num_ftrs_b4, NUM_CLASSES)
)
efnet_b4 = efnet_b4.to(device)

# EfficientNetB7
efnet_b7 = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.IMAGENET1K_V1)
num_ftrs_b7 = efnet_b7.classifier[1].in_features
efnet_b7.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(num_ftrs_b7, NUM_CLASSES)
)
efnet_b7 = efnet_b7.to(device)

# CvT 模型（从本地加载）
cvt_model = None
if TRANSFORMERS_AVAILABLE and os.path.exists(CVT_MODEL_PATH):
    try:
        cvt_model = CvtForImageClassification.from_pretrained(CVT_MODEL_PATH)
        num_features = cvt_model.classifier.in_features
        cvt_model.classifier = torch.nn.Linear(num_features, NUM_CLASSES)
        cvt_model = cvt_model.to(device)
        print("CvT模型加载成功")
    except Exception as e:
        print(f"CvT模型加载失败: {e}")
        cvt_model = None
else:
    print("CvT模型路径不存在或transformers未安装，跳过CvT。")

# SimpleCNN
simple_cnn = SimpleCNN().to(device)

# 将所有模型放入字典以便管理（训练顺序：CvT, B7, B4, B0, SimpleCNN）
models_dict = {}
if cvt_model is not None:
    models_dict['CvT'] = cvt_model
models_dict['EfficientNetB7'] = efnet_b7
models_dict['EfficientNetB4'] = efnet_b4
models_dict['EfficientNetB0'] = efnet_b0
models_dict['SimpleCNN'] = simple_cnn

# ----------------------------- 8. 准备分类数据集和 DataLoader -----------------------------
class PupilDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.records = []
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append({'path': row['path'], 'label': int(row['label'])})
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec['path']).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, rec['label']

# 定义数据增强
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = PupilDataset(os.path.join(CROP_DIR, 'train.csv'), transform=train_transform)
val_dataset = PupilDataset(os.path.join(CROP_DIR, 'val.csv'), transform=val_transform)
test_dataset = PupilDataset(os.path.join(CROP_DIR, 'test.csv'), transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=ENET_BATCH, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=ENET_BATCH, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=ENET_BATCH, shuffle=False, num_workers=4, pin_memory=True)

# 计算类别权重（用于损失函数）
pos_count = sum(1 for rec in train_dataset.records if rec['label'] == 1)
neg_count = len(train_dataset.records) - pos_count

# 限制正类权重最大为 3.0（可根据实际不平衡程度调整，如 2.0、5.0）
max_weight = 3.0
weight_positive = min(neg_count / pos_count, max_weight)
class_weight = torch.tensor([1.0, weight_positive]).to(device)
print(f"正样本数: {pos_count}, 负样本数: {neg_count}")
print(f"调整后类别权重: 正常={class_weight[0]:.4f}, 白内障={class_weight[1]:.4f}")

# ----------------------------- 9. 定义 Focal Loss（带 alpha 权重） -----------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha[targets]
            else:
                alpha_t = self.alpha
            focal_loss = alpha_t * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ----------------------------- 10. 定义训练和评估函数（以召回率为监控指标） -----------------------------
def train_one_model(model, model_name, train_loader, val_loader, test_loader,
                    device, class_weight, lr=ENET_LR, epochs=ENET_EPOCHS, patience=ENET_PATIENCE):
    criterion = FocalLoss(alpha=class_weight, gamma=2.0, reduction='mean')
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_recall = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_recall': []}
    best_model_path = os.path.join(OUTPUT_DIR, f'{model_name}_best.pth')

    for epoch in range(epochs):
        # 训练
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)

        # 验证
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        all_val_labels = []
        all_val_preds = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                if hasattr(outputs, 'logits'):
                    outputs = outputs.logits
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_val_labels.extend(labels.cpu().numpy())
                all_val_preds.extend(predicted.cpu().numpy())
        val_acc = correct / total
        val_loss = val_loss / len(val_loader.dataset)
        val_recall = recall_score(all_val_labels, all_val_preds, pos_label=1, zero_division=0)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_recall'].append(val_recall)

        print(f"[{model_name}] Epoch {epoch+1}/{epochs} - Train Loss: {epoch_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val Recall: {val_recall:.4f}")

        # 基于召回率保存最佳模型
        if val_recall > best_recall:
            best_recall = val_recall
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            print(f"验证召回率提升至 {best_recall:.4f}，保存模型。")
        else:
            patience_counter += 1
            print(f"验证召回率未提升，早停计数器: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"连续 {patience} 个epoch验证召回率未提升，提前停止训练。")
            break

        scheduler.step()

    # 加载最佳模型并在测试集上评估
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    return history, np.array(all_labels), np.array(all_preds), np.array(all_probs)

# ----------------------------- 11. 训练所有模型 -----------------------------
histories = {}
test_results = {}
trained_models = {}

if not ANALYSIS_ONLY:
    # 原来的训练循环
    for name, model in models_dict.items():
        print("\n" + "="*60)
        print(f"开始训练分类模型：{name}".center(60))
        print("="*60)
        history, y_true, y_pred, y_prob = train_one_model(
            model, name, train_loader, val_loader, test_loader,
            device, class_weight, lr=ENET_LR if 'SimpleCNN' not in name else 1e-3
        )
        histories[name] = history
        test_results[name] = {'y_true': y_true, 'y_pred': y_pred, 'y_prob': y_prob}
        trained_models[name] = model
        # 计算指标
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        auc = roc_auc_score(y_true, y_prob)
        test_results[name]['accuracy'] = acc
        test_results[name]['precision'] = prec
        test_results[name]['recall'] = rec
        test_results[name]['f1'] = f1
        test_results[name]['auc'] = auc
        print("\n" + "="*60)
        print(f"{name} 训练完成".center(60))
        print("="*60)
else:
    # 仅分析模式：手动加载所有模型的 .pth 文件，并重新计算测试集结果
    print("\n" + "="*60)
    print("仅分析模式：加载已训练的分类模型".center(60))
    print("="*60)

    for name, model in models_dict.items():
        # 加载最佳模型权重
        model_path = os.path.join(RELEASE_WEIGHT_DIR, f'{name}_best.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型 {name} 的权重文件不存在: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        trained_models[name] = model

        # 在测试集上重新预测
        all_labels = []
        all_preds = []
        all_probs = []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits
                else:
                    logits = outputs
                probs = torch.softmax(logits, dim=1)
                _, predicted = torch.max(logits, 1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)
        test_results[name] = {'y_true': y_true, 'y_pred': y_pred, 'y_prob': y_prob}
        # 计算指标
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        auc = roc_auc_score(y_true, y_prob)
        test_results[name]['accuracy'] = acc
        test_results[name]['precision'] = prec
        test_results[name]['recall'] = rec
        test_results[name]['f1'] = f1
        test_results[name]['auc'] = auc

        # histories 不需要，因为分析部分只用 test_results 和 trained_models
        histories[name] = {}   # 占位，避免后面绘图时出错
        print(f"加载 {name} 完成，测试集指标: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

# ----------------------------- 12. 模型比较 -----------------------------
metrics_list = []
for name, res in test_results.items():
    metrics_list.append([name, res['accuracy'], res['precision'], res['recall'], res['f1'], res['auc']])

df_metrics = pd.DataFrame(metrics_list, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC'])
df_metrics.to_csv(os.path.join(OUTPUT_DIR, 'model_comparison.csv'), index=False)
print("\n模型对比结果：")
print(df_metrics.round(4))

# ----------------------------- 13. 绘制ROC曲线对比 -----------------------------
plt.figure(figsize=(8,6))
colors = ['blue', 'red', 'green', 'purple', 'orange', 'cyan']
for i, (name, color) in enumerate(zip(test_results.keys(), colors)):
    fpr, tpr, _ = roc_curve(test_results[name]['y_true'], test_results[name]['y_prob'])
    roc_auc = metrics_auc(fpr, tpr)  # 使用别名
    plt.plot(fpr, tpr, color=color, label=f'{name} (AUC={roc_auc:.3f})')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend()
plt.savefig(os.path.join(VIZ_DIR, 'roc_comparison.png'), dpi=300)
plt.show()

# ----------------------------- 14. 绘制每个模型的混淆矩阵 -----------------------------
for name, res in test_results.items():
    cm = confusion_matrix(res['y_true'], res['y_pred'])
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Cataract'],
                yticklabels=['Normal', 'Cataract'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'{name} Confusion Matrix (Acc: {res["accuracy"]:.3f})')
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, f'confusion_{name}.png'), dpi=300)
    plt.close()

# ----------------------------- 15. 绘制训练曲线对比（仅在非分析模式下且有历史数据时） -----------------------------
if not ANALYSIS_ONLY and any(hist for hist in histories.values()):
    plt.figure(figsize=(8,6))
    for name, hist in histories.items():
        if hist:  # 确保非空
            plt.plot(hist['val_acc'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy Comparison')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(VIZ_DIR, 'training_curves_accuracy.png'), dpi=300)
    plt.show()

    plt.figure(figsize=(8,6))
    for name, hist in histories.items():
        if hist:
            plt.plot(hist['val_recall'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Recall')
    plt.title('Validation Recall Comparison')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(VIZ_DIR, 'training_curves_recall.png'), dpi=300)
    plt.show()

    plt.figure(figsize=(8,6))
    for name, hist in histories.items():
        if hist:
            plt.plot(hist['train_loss'], '--', label=f'{name} train loss')
            plt.plot(hist['val_loss'], '-', label=f'{name} val loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(VIZ_DIR, 'training_curves_loss.png'), dpi=300)
    plt.show()
else:
    print("仅分析模式或无可用的训练历史，跳过训练曲线绘制。")

# ----------------------------- 16. 统计分类数据集样本数量 -----------------------------
train_count = len(pd.read_csv(os.path.join(CROP_DIR, 'train.csv')))
val_count = len(pd.read_csv(os.path.join(CROP_DIR, 'val.csv')))
test_count = len(pd.read_csv(os.path.join(CROP_DIR, 'test.csv')))
total_count = train_count + val_count + test_count
df_counts = pd.DataFrame({
    'Dataset': ['Train', 'Validation', 'Test', 'Total'],
    'Images': [train_count, val_count, test_count, total_count]
})
df_counts.to_csv(os.path.join(OUTPUT_DIR, 'dataset_counts.csv'), index=False)
print("\n分类数据集样本数量：")
print(df_counts)

# ==================== 新增：测试集深入分析 ====================
print("\n" + "="*60)
print("测试集深入分析（校准、阈值优化、分割质量影响、误分类分析）".center(60))
print("="*60)

# 1. 加载 YOLO 测试集 IoU 数据
test_iou_file = os.path.join(OUTPUT_DIR, 'segmentation_ious_test.csv')
if not os.path.exists(test_iou_file):
    raise FileNotFoundError(f"未找到 YOLO 测试集 IoU 文件: {test_iou_file}，请确保在 evaluate_yolo_dataset 中保存了该文件。")

test_iou_df = pd.read_csv(test_iou_file)  # 列: filename, iou, dice
iou_dict = dict(zip(test_iou_df['filename'], test_iou_df['iou']))

# 2. 获取测试集每个样本的原始文件名及分类结果（需与 YOLO 文件名对齐）
# 从 test.csv 中读取裁剪后图像与原始文件名的映射
test_csv = os.path.join(CROP_DIR, 'test.csv')
test_df = pd.read_csv(test_csv)
test_df['orig_filename'] = test_df['filename'].apply(lambda x: os.path.splitext(x)[0] + '.png')  # 原始文件名

# 创建带文件名的测试集加载器
class PupilDatasetWithName(PupilDataset):
    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec['path']).convert('RGB')
        if self.transform:
            img = self.transform(img)
        orig_name = os.path.splitext(os.path.basename(rec['path']))[0] + '.png'
        return img, rec['label'], orig_name

test_dataset_with_name = PupilDatasetWithName(os.path.join(CROP_DIR, 'test.csv'), transform=val_transform)
test_loader_with_name = DataLoader(test_dataset_with_name, batch_size=1, shuffle=False, num_workers=0)

# 对每个模型，收集预测结果
model_predictions = {}
for name, model in trained_models.items():
    model.eval()
    orig_filenames = []
    true_labels = []
    pred_labels = []
    pred_probs = []
    with torch.no_grad():
        for images, labels, orig_name in test_loader_with_name:
            images = images.to(device)
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)
            orig_filenames.append(orig_name[0])
            true_labels.append(labels.item())
            pred_labels.append(predicted.item())
            pred_probs.append(probs[:, 1].item())
    model_predictions[name] = {
        'orig_filenames': orig_filenames,
        'true': true_labels,
        'pred': pred_labels,
        'prob': pred_probs
    }

# 合并 IoU 与分类结果
results_df = pd.DataFrame({'orig_filename': test_iou_df['filename']})
results_df['iou'] = test_iou_df['iou']
for name, pred in model_predictions.items():
    pred_df = pd.DataFrame(pred)
    merged = results_df.merge(pred_df, left_on='orig_filename', right_on='orig_filenames', how='left')
    results_df[f'{name}_true'] = merged['true']
    results_df[f'{name}_pred'] = merged['pred']
    results_df[f'{name}_prob'] = merged['prob']

# 3. 选择综合性能最好的模型（基于 F1 分数）
best_model_name = None
best_f1 = -1
for name, res in test_results.items():
    if res['f1'] > best_f1:
        best_f1 = res['f1']
        best_model_name = name
print(f"\n综合性能最好的模型: {best_model_name} (F1={best_f1:.4f})")

# 4. 校准曲线与阈值优化（基于最佳模型）
y_true_best = results_df[f'{best_model_name}_true'].values
y_prob_best = results_df[f'{best_model_name}_prob'].values

# 可靠性图（改进版）
# 说明：最佳模型在本测试集上的预测概率高度双峰——绝大多数样本概率接近 0，
# 少数样本接近 1，因此 10 个等宽分箱中会有若干个中间箱只装着 1~6 张图。
# 这些箱的 fraction of positives 只能取 0、1/6、1/2、1 等离散值，折线因此
# 剧烈锯齿状穿过对角线。这是小样本分箱的量化伪影，而不是模型校准变差；
# 真正量化校准程度的是 Brier 分数与 ECE，随图一并打印。
# 改进点：
#   1) 每个分箱给出 Wilson 95% 置信区间（误差棒），显式表达不确定性
#   2) 散点面积按 sqrt(n) 缩放，稀疏分箱一眼可辨
#   3) 稀疏分箱（n <= 10）标注样本量
#   4) 下方子图绘制预测概率直方图（对数纵轴），展示造成中间箱稀疏的双峰分布
#   5) 图上直接给出 Brier 分数与 ECE
#   6) 额外导出分箱明细 CSV 与矢量 PDF，便于论文插图与复核
def _wilson_ci(k, n, z=1.96):
    """二项比例的 Wilson 得分区间。"""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

_reliability_n_bins = 10
_reliability_edges = np.linspace(0.0, 1.0, _reliability_n_bins + 1)
_reliability_rows = []
for _lo, _hi in zip(_reliability_edges[:-1], _reliability_edges[1:]):
    _closed_right = _hi >= 1.0
    _mask = (y_prob_best >= _lo) & ((y_prob_best <= _hi) if _closed_right else (y_prob_best < _hi))
    _n = int(_mask.sum())
    if _n == 0:
        continue
    _k = int(y_true_best[_mask].sum())
    _ci_lo, _ci_hi = _wilson_ci(_k, _n)
    _reliability_rows.append({
        'bin_lo': _lo, 'bin_hi': _hi, 'n': _n, 'positives': _k,
        'mean_pred': float(y_prob_best[_mask].mean()), 'obs_rate': _k / _n,
        'ci_lo': _ci_lo, 'ci_hi': _ci_hi,
    })

_xs = np.array([r['mean_pred'] for r in _reliability_rows])
_ys = np.array([r['obs_rate'] for r in _reliability_rows])
_ns = np.array([r['n'] for r in _reliability_rows])
_yerr = np.vstack([_ys - np.array([r['ci_lo'] for r in _reliability_rows]),
                   np.array([r['ci_hi'] for r in _reliability_rows]) - _ys])

_brier = float(np.mean((y_prob_best - y_true_best) ** 2))
_ece = float(sum(r['n'] / len(y_true_best) * abs(r['obs_rate'] - r['mean_pred'])
                 for r in _reliability_rows))
_auc_best = roc_auc_score(y_true_best, y_prob_best)
_acc_best = accuracy_score(y_true_best, (y_prob_best >= 0.5).astype(int))

_fig, (_ax, _axh) = plt.subplots(
        2, 1, figsize=(6.4, 5.6), sharex=True,
        gridspec_kw=dict(height_ratios=[3.2, 0.95], hspace=0.10))

_ax.plot([0, 1], [0, 1], ls='--', lw=1.2, c='0.35', zorder=1,
         label='Perfectly calibrated')
_ax.errorbar(_xs, _ys, yerr=_yerr, fmt='none', ecolor='C0', elinewidth=1.1,
             capsize=3.5, zorder=3)
_ax.scatter(_xs, _ys, s=22 + 340 * np.sqrt(_ns / _ns.max()), c='C0', zorder=4,
            label=f'{best_model_name} (markers scaled by sqrt(n); bars = Wilson 95% CI)')

# 稀疏分箱标注样本量，避免读者把离散跳变误读为校准不良
for _r in _reliability_rows:
    if _r['n'] <= 10:
        _xytext = (14, -2) if _r['obs_rate'] > 0.9 else (0, 10)
        _ha = 'left' if _r['obs_rate'] > 0.9 else 'center'
        _ax.annotate(f"n={_r['n']}", (_r['mean_pred'], _r['obs_rate']),
                     textcoords='offset points', xytext=_xytext,
                     ha=_ha, fontsize=7.5, color='0.25')

_summary = (f"n = {len(y_true_best)} images ({int(y_true_best.sum())} positive, "
            f"{100 * y_true_best.mean():.1f}%)\n"
            f"Positive rate = {y_true_best.mean():.3f}    Mean predicted = {y_prob_best.mean():.3f}\n"
            f"Brier = {_brier:.4f}    ECE ({_reliability_n_bins} bins) = {_ece:.4f}\n"
            f"AUROC = {_auc_best:.4f}    Accuracy = {_acc_best:.4f}")
_ax.text(0.99, 0.025, _summary, transform=_ax.transAxes, ha='right', va='bottom',
         fontsize=7.9, linespacing=1.40,
         bbox=dict(boxstyle='round,pad=0.40', fc='white', ec='0.7', alpha=0.95))

_ax.set_ylabel('Observed fraction of positives', fontsize=10)
_ax.set_ylim(-0.35, 1.45)
_ax.set_yticks(np.arange(0.0, 1.01, 0.2))
_ax.set_xlim(-0.02, 1.02)
_ax.set_title(f'Reliability diagram - {best_model_name}\nSLID internal comparison set',
              fontsize=11)
_ax.legend(loc='upper left', bbox_to_anchor=(0.012, 0.995), fontsize=8.0, framealpha=0.95, borderpad=0.45, labelspacing=0.5, handletextpad=0.7)
_ax.grid(alpha=0.3)

_count_bins, _ = np.histogram(y_prob_best, bins=_reliability_edges)
_axh.hist(y_prob_best, bins=_reliability_edges, color='C0', alpha=0.75, edgecolor='white')
_axh.set_yscale('log')
for _lo, _hi, _c in zip(_reliability_edges[:-1], _reliability_edges[1:], _count_bins):
    if _c > 0:
        _axh.annotate(str(_c), ((_lo + _hi) / 2.0, _c), textcoords='offset points',
                      xytext=(0, 3), ha='center', fontsize=7.2, color='0.25')
_axh.set_ylabel('Images\n(log scale)', fontsize=9)
_axh.set_xlabel('Predicted probability of class 1', fontsize=10)
_axh.set_ylim(0.7, max(_count_bins) * 4.0)
_axh.grid(alpha=0.3)

_reliability_png = os.path.join(VIZ_DIR, f'reliability_curve_{best_model_name}.png')
_reliability_pdf = os.path.join(VIZ_DIR, f'reliability_curve_{best_model_name}.pdf')
_fig.savefig(_reliability_png, dpi=300, bbox_inches='tight')
_fig.savefig(_reliability_pdf, bbox_inches='tight')
plt.show()

_reliability_csv = os.path.join(OUTPUT_DIR, f'reliability_bins_{best_model_name}.csv')
with open(_reliability_csv, 'w', newline='') as _rel_f:
    _rel_writer = csv.DictWriter(_rel_f, fieldnames=['bin_lo', 'bin_hi', 'n', 'positives',
                                                     'mean_pred', 'obs_rate', 'ci_lo', 'ci_hi'])
    _rel_writer.writeheader()
    for _r in _reliability_rows:
        _rel_writer.writerow({_rk: (round(_rv, 6) if isinstance(_rv, float) else _rv)
                              for _rk, _rv in _r.items()})

print(f"{best_model_name} 校准指标：Brier={_brier:.4f}, ECE={_ece:.4f} "
      f"(平均预测概率 {y_prob_best.mean():.3f} vs 实际阳性率 {y_true_best.mean():.3f})")
print(f"可靠性图已保存至 {_reliability_png} 与 {_reliability_pdf}")
print(f"分箱明细已保存至 {_reliability_csv}")

# 寻找最优阈值（约登指数）
fpr, tpr, thresholds = roc_curve(y_true_best, y_prob_best)
youden = tpr - fpr
best_idx = np.argmax(youden)
best_threshold = thresholds[best_idx]
print(f"{best_model_name} 最优阈值（约登指数）: {best_threshold:.4f}")

# 根据临床需求（例如召回率≥0.9）调整阈值
target_recall = 0.9
idx = np.argmin(np.abs(tpr - target_recall))
threshold_recall = thresholds[idx]
print(f"召回率 ≥ {target_recall} 时的阈值: {threshold_recall:.4f}")

# 保存阈值分析结果
with open(os.path.join(OUTPUT_DIR, f'threshold_analysis_{best_model_name}.txt'), 'w') as f:
    f.write(f"Best model: {best_model_name}\n")
    f.write(f"Optimal threshold (Youden): {best_threshold:.4f}\n")
    f.write(f"Threshold for recall >= {target_recall}: {threshold_recall:.4f}\n")

# 5. 分割质量对分类性能的影响（按 IoU 分组，使用最佳模型）
iou_median = results_df['iou'].median()
high_iou = results_df['iou'] >= iou_median
low_iou = results_df['iou'] < iou_median
print(f"\nIoU 中位数: {iou_median:.4f}")
print(f"较高IoU分层样本数: {high_iou.sum()}, 较低IoU分层样本数: {low_iou.sum()}")

# 对最佳模型分析
true_best = results_df[f'{best_model_name}_true'].values
pred_best = results_df[f'{best_model_name}_pred'].values
prob_best = results_df[f'{best_model_name}_prob'].values

high_acc = accuracy_score(true_best[high_iou], pred_best[high_iou])
high_rec = recall_score(true_best[high_iou], pred_best[high_iou], pos_label=1, zero_division=0)
high_auc = roc_auc_score(true_best[high_iou], prob_best[high_iou]) if len(np.unique(true_best[high_iou])) > 1 else np.nan

low_acc = accuracy_score(true_best[low_iou], pred_best[low_iou])
low_rec = recall_score(true_best[low_iou], pred_best[low_iou], pos_label=1, zero_division=0)
low_auc = roc_auc_score(true_best[low_iou], prob_best[low_iou]) if len(np.unique(true_best[low_iou])) > 1 else np.nan

# 保存分割质量影响分析
quality_impact = {
    'Metric': ['Accuracy', 'Recall', 'AUC'],
    'Higher-IoU stratum': [high_acc, high_rec, high_auc],
    'Lower-IoU stratum': [low_acc, low_rec, low_auc]
}
quality_df = pd.DataFrame(quality_impact)
quality_df.to_csv(os.path.join(OUTPUT_DIR, 'quality_impact.csv'), index=False)
print("\n分割质量对分类性能的影响（基于最佳模型）:")
print(quality_df.round(4))

# 6. 混淆矩阵深入分析：保存误分类样本（基于最佳模型）
misclass_dir = os.path.join(FAILURE_DIR, 'misclassifications')
os.makedirs(misclass_dir, exist_ok=True)

true_best = results_df[f'{best_model_name}_true'].values
pred_best = results_df[f'{best_model_name}_pred'].values
prob_best = results_df[f'{best_model_name}_prob'].values
filenames = results_df['orig_filename'].values

mis_idx = np.where(true_best != pred_best)[0]
print(f"\n{best_model_name} 误分类样本数: {len(mis_idx)}")

model_mis_dir = os.path.join(misclass_dir, best_model_name)
os.makedirs(model_mis_dir, exist_ok=True)

# 保存误分类信息 CSV
info_file = os.path.join(model_mis_dir, 'misclassified_info.csv')
with open(info_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['filename', 'true_label', 'pred_label', 'prob', 'iou'])
    for idx in mis_idx:
        fname = filenames[idx]
        true_lbl = true_best[idx]
        pred_lbl = pred_best[idx]
        prob_val = prob_best[idx]
        iou_val = iou_dict.get(fname, np.nan)
        writer.writerow([fname, true_lbl, pred_lbl, prob_val, iou_val])

        # 保存原图
        orig_img_path = os.path.join(IMG_DIR, fname)
        if os.path.exists(orig_img_path):
            img = cv2.imread(orig_img_path)
            cv2.imwrite(os.path.join(model_mis_dir, f"{os.path.splitext(fname)[0]}_original.jpg"), img)

        # 保存裁剪后的瞳孔图像
        crop_img_path = os.path.join(CROP_DIR, 'test', os.path.splitext(fname)[0] + '.png')
        if os.path.exists(crop_img_path):
            shutil.copy(crop_img_path, os.path.join(model_mis_dir, f"{os.path.splitext(fname)[0]}_crop.png"))

print(f"{best_model_name} 误分类样本已保存至 {model_mis_dir}")

# ----------------------------- 17. 特征图可视化（为每个CNN模型生成） -----------------------------
def extract_feature_maps(model, images, target_layers, layer_names):
    activation = {}
    handles = []
    for layer, name in zip(target_layers, layer_names):
        handle = layer.register_forward_hook(lambda mod, inp, out, n=name: activation.update({n: out.detach()}))
        handles.append(handle)

    with torch.no_grad():
        _ = model(images)

    for h in handles:
        h.remove()
    return activation

def save_feature_maps(activation_map, layer_name, img_idx, label, model_name, save_dir):
    act = activation_map[img_idx].cpu().numpy()
    num_filters = min(16, act.shape[0])
    cols = 4
    rows = (num_filters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    for i in range(num_filters):
        ax = axes.flat[i]
        ax.imshow(act[i, :, :], cmap='viridis')
        ax.axis('off')
    for j in range(num_filters, len(axes.flat)):
        axes.flat[j].axis('off')
    plt.suptitle(f'{model_name} - {layer_name} - {label}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_name}_{layer_name}_{label}_img{img_idx}.png'), dpi=150)
    plt.close()

# 选择测试样本（正常和白内障各一张）
normal_idx = next(i for i, lbl in enumerate(test_results[list(test_results.keys())[0]]['y_true']) if lbl == 0)
cataract_idx = next(i for i, lbl in enumerate(test_results[list(test_results.keys())[0]]['y_true']) if lbl == 1)
sample_indices = [normal_idx, cataract_idx]
sample_labels = ['normal', 'cataract']

sample_images = []
for idx in sample_indices:
    img, _ = test_dataset[idx]
    sample_images.append(img.unsqueeze(0))
sample_images = torch.cat(sample_images, dim=0).to(device)

feature_map_dir = os.path.join(VIZ_DIR, 'feature_maps')
os.makedirs(feature_map_dir, exist_ok=True)

for name, model in trained_models.items():
    if 'EfficientNet' in name:
        target_layers = [
            model.features[0],
            model.features[1],
            model.features[-2],
            model.features[-1]
        ]
        layer_names = ['_conv_stem', '_blocks[0]', '_blocks[-1]', '_conv_head']
    elif 'SimpleCNN' in name:
        target_layers = [model.features[0], model.features[4]]
        layer_names = ['features.0', 'features.4']
    else:
        continue

    model_save_dir = os.path.join(feature_map_dir, name)
    os.makedirs(model_save_dir, exist_ok=True)

    try:
        activation_dict = extract_feature_maps(model, sample_images, target_layers, layer_names)
        for layer_name, act_map in activation_dict.items():
            for i, label in enumerate(sample_labels):
                save_feature_maps(act_map, layer_name, i, label, name, model_save_dir)
    except Exception as e:
        print(f"提取 {name} 特征图时出错: {e}")

# ----------------------------- 18. CvT 注意力图可视化 -----------------------------
def visualize_cvt_attention_transformers(model, images, img_labels, save_dir):
    attention_weights = []

    def hook_fn(module, input, output):
        attention_weights.append(input[0].detach())

    try:
        target_layer = model.cvt.encoder.stages[-1].layers[-1].attention.attention.dropout
    except AttributeError:
        print("无法定位 CvT 注意力层，跳过注意力图可视化。")
        return

    handle = target_layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        _ = model(images)

    handle.remove()

    last_attn = attention_weights[-1]
    cls_attn = last_attn[:, :, 0, 1:]
    attn_map = cls_attn.mean(dim=1)

    num_patches = attn_map.size(1)
    grid_size = int(np.sqrt(num_patches))
    if grid_size * grid_size != num_patches:
        print(f"注意力图 patches 数量 {num_patches} 不是完全平方数，无法 reshape。")
        return
    h = w = grid_size
    attn_map_2d = attn_map.view(attn_map.size(0), h, w).cpu().numpy()

    for i, (img_tensor, label) in enumerate(zip(images, img_labels)):
        img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
        img_mean = np.array([0.485, 0.456, 0.406])   # 重命名
        img_std = np.array([0.229, 0.224, 0.225])    # 重命名
        img_np = img_np * img_std + img_mean
        img_np = np.clip(img_np, 0, 1)

        attn_resized = cv2.resize(attn_map_2d[i], (ENET_INPUT_SIZE, ENET_INPUT_SIZE),
                                   interpolation=cv2.INTER_LINEAR)
        attn_resized = (attn_resized - attn_resized.min()) / (attn_resized.max() - attn_resized.min() + 1e-8)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img_np)
        axes[0].set_title('Original')
        axes[0].axis('off')

        axes[1].imshow(attn_resized, cmap='jet')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')

        heatmap_colored = cv2.applyColorMap(np.uint8(255 * attn_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        superimposed = (0.6 * img_np * 255 + 0.4 * heatmap_colored).astype(np.uint8)
        axes[2].imshow(superimposed)
        axes[2].set_title('Overlay')
        axes[2].axis('off')

        plt.suptitle(f'CvT - Attention Map ({label})')
        plt.savefig(os.path.join(save_dir, f'CvT_attention_{label}.png'), dpi=300)
        plt.close()
    print("CvT 注意力图已保存")

if cvt_model is not None:
    cvt_attn_dir = os.path.join(VIZ_DIR, 'cvt_attention')
    os.makedirs(cvt_attn_dir, exist_ok=True)
    visualize_cvt_attention_transformers(cvt_model, sample_images, sample_labels, cvt_attn_dir)

# ----------------------------- 19. Grad-CAM（可选） -----------------------------
if GRAD_CAM_AVAILABLE:
    def get_last_conv_layer(model):
        for name, module in reversed(list(model.named_modules())):
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError("No Conv2d layer found")

    def grad_cam(model, images, target_layer, class_idx=None):
        gradients = []
        activations = []

        def forward_hook(module, input, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        handle_f = target_layer.register_forward_hook(forward_hook)
        handle_b = target_layer.register_full_backward_hook(backward_hook)

        outputs = model(images)
        if hasattr(outputs, 'logits'):
            output = outputs.logits
        else:
            output = outputs

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = cam.squeeze().cpu().numpy()

        handle_f.remove()
        handle_b.remove()
        return cam

    gradcam_dir = os.path.join(VIZ_DIR, 'gradcam')
    os.makedirs(gradcam_dir, exist_ok=True)

    for name, model in trained_models.items():
        if name == 'CvT':
            continue
        try:
            target_layer = get_last_conv_layer(model)
        except:
            print(f"跳过 {name} 的 Grad-CAM：未找到卷积层")
            continue

        for i, (img_tensor, label) in enumerate(zip(sample_images, sample_labels)):
            img_tensor_single = img_tensor.unsqueeze(0)
            heatmap = grad_cam(model, img_tensor_single, target_layer, class_idx=1)
            img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
            img_mean = np.array([0.485, 0.456, 0.406])   # 重命名
            img_std = np.array([0.229, 0.224, 0.225])    # 重命名
            img_np = img_np * img_std + img_mean
            img_np = np.clip(img_np, 0, 1)

            heatmap_resized = cv2.resize(heatmap, (ENET_INPUT_SIZE, ENET_INPUT_SIZE))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            superimposed = (0.6 * img_np * 255 + 0.4 * heatmap_colored).astype(np.uint8)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(img_np); axes[0].set_title('Original'); axes[0].axis('off')
            axes[1].imshow(heatmap, cmap='jet'); axes[1].set_title('Heatmap'); axes[1].axis('off')
            axes[2].imshow(superimposed); axes[2].set_title('Overlay'); axes[2].axis('off')
            plt.suptitle(f'{name} - Grad-CAM ({label})')
            plt.savefig(os.path.join(gradcam_dir, f'{name}_gradcam_{label}.png'), dpi=300)
            plt.close()
    print("Grad-CAM 热力图已保存")

# ----------------------------- 20. 输出结果汇总 -----------------------------
print("\n" + "="*50)
print("所有流程完成！生成的主要文件如下：")
print("="*50)

output_files = []
output_files.append(("分类数据集统计", os.path.join(OUTPUT_DIR, 'dataset_counts.csv')))
output_files.append(("模型对比表格", os.path.join(OUTPUT_DIR, 'model_comparison.csv')))
output_files.append(("分割性能指标 - 验证集", os.path.join(OUTPUT_DIR, 'segmentation_metrics_val.txt')))
output_files.append(("分割性能指标 - 测试集", os.path.join(OUTPUT_DIR, 'segmentation_metrics_test.txt')))
output_files.append(("分割性能指标汇总", os.path.join(OUTPUT_DIR, 'segmentation_metrics_summary.txt')))
output_files.append(("测试集每个样本的 IoU", os.path.join(OUTPUT_DIR, 'segmentation_ious_test.csv')))

output_files.append(("ROC曲线对比", os.path.join(VIZ_DIR, 'roc_comparison.png')))
output_files.append(("验证准确率曲线", os.path.join(VIZ_DIR, 'training_curves_accuracy.png')))
output_files.append(("验证召回率曲线", os.path.join(VIZ_DIR, 'training_curves_recall.png')))
output_files.append(("训练/验证损失曲线", os.path.join(VIZ_DIR, 'training_curves_loss.png')))
for name in test_results.keys():
    output_files.append((f"混淆矩阵 ({name})", os.path.join(VIZ_DIR, f'confusion_{name}.png')))

output_files.append(("YOLO 训练批次可视化", os.path.join(OUTPUT_DIR, 'yolo_train', 'exp', 'train_batch0.jpg')))
output_files.append(("YOLO 验证批次可视化（训练时生成）", os.path.join(OUTPUT_DIR, 'yolo_train', 'exp', 'val_batch0.jpg')))
output_files.append(("验证集批次可视化（自定义）", os.path.join(VIZ_DIR, 'yolo_val_batch', 'val_batch.png')))
output_files.append(("测试集批次可视化", os.path.join(VIZ_DIR, 'yolo_test_batch', 'test_batch.png')))

output_files.append((f"可靠性图 ({best_model_name})", os.path.join(VIZ_DIR, f'reliability_curve_{best_model_name}.png')))
output_files.append((f"阈值分析 ({best_model_name})", os.path.join(OUTPUT_DIR, f'threshold_analysis_{best_model_name}.txt')))
output_files.append(("分割质量影响分析", os.path.join(OUTPUT_DIR, 'quality_impact.csv')))

output_files.append(("EfficientNet/SimpleCNN 特征图", os.path.join(VIZ_DIR, 'feature_maps')))
if cvt_model is not None:
    output_files.append(("CvT 注意力图", os.path.join(VIZ_DIR, 'cvt_attention')))
if GRAD_CAM_AVAILABLE:
    output_files.append(("Grad-CAM 热力图", os.path.join(VIZ_DIR, 'gradcam')))

output_files.append(("YOLO分割失败案例 - 验证集", os.path.join(FAILURE_DIR, 'yolo_val_failures')))
output_files.append(("YOLO分割失败案例 - 测试集", os.path.join(FAILURE_DIR, 'yolo_test_failures')))
output_files.append((f"分类误判样本分析 ({best_model_name})", os.path.join(FAILURE_DIR, 'misclassifications', best_model_name)))
output_files.append(("裁剪后的瞳孔图像", CROP_DIR))

for desc, path in output_files:
    if os.path.exists(path):
        print(f"✓ {desc}: {path}")
    else:
        print(f"✗ {desc}: {path} (未生成或路径错误)")

print("\n所有结果已保存，请检查 output 目录。")
print(f"\n最佳模型: {best_model_name} (F1={best_f1:.4f})")

if cvt_model is not None:
    print(cvt_model.classifier)
print(f"正样本数: {pos_count}, 负样本数: {neg_count}")
print(f"类别权重: {class_weight}")
