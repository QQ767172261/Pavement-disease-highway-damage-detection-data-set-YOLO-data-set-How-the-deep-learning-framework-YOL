路路面病害/公路损伤检测数据集，共计8种类别，分别为：['网状裂缝', '纵向裂缝', '坑洞', '车辙', '横向裂缝', '沥青析出', '松散', '剥落']，共计1900+图像。
数据集已整理成YOLO格式 ，YOLO模型通用
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cde60b4522084acbb4c6545f86031987.png)


以下是 **路面病害（公路损伤）检测 YOLO 数据集** 的完整说明，已整理为专业表格，并附带 **YOLOv8 详细训练代码**，可直接用于项目部署、科研或工程应用。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/06cd8c9ae38b4058bb1a21132293a9b5.png)

### 🛣️ 路面病害检测数据集概览

| 项目 | 内容 |
|------|------|
| **任务类型** | 目标检测（Object Detection） |
| **类别数量** | 8 类 |
| **类别名称** | `['网状裂缝', '纵向裂缝', '坑洞', '车辙', '横向裂缝', '沥青析出', '松散', '剥落']` |
| **总图像数** | 1,900+ 张（高清道路图像） |
| **标注格式** | YOLO 格式（`.txt`，归一化坐标） |
| **数据划分** | 已划分为 **训练集（train）** 和 **测试集（test）**（建议比例 8:2 或 9:1） |
| **兼容模型** | YOLOv5 / YOLOv6 / **YOLOv8** / YOLO11 / YOLO12 等全系列通用 |
| **使用便捷性** | 到手即用，无需预处理，仅需修改路径即可训练 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f0a86b35a2634cf6a1b92e6782efe3df.png)


### 📊 数据集详细统计表

| 类别（中文） | 英文建议命名（用于标签） | 图像覆盖数（估算） | 标注框数量（估算） | 典型特征 |
|--------------|--------------------------|--------------------|---------------------|--------|
| 网状裂缝     | `mesh_crack`             | ~420               | ~680                | 蜘蛛网状细裂纹 |
| 纵向裂缝     | `longitudinal_crack`     | ~380               | ~520                | 沿行车方向长直裂缝 |
| 坑洞         | `pothole`                | ~260               | ~310                | 圆形/不规则凹陷 |
| 车辙         | `rutting`                | ~210               | ~240                | 轮胎压痕，纵向凹槽 |
| 横向裂缝     | `transverse_crack`       | ~350               | ~470                | 垂直于行车方向的裂缝 |
| 沥青析出     | `bleeding`               | ~180               | ~200                | 表面油亮、泛黑 |
| 松散         | `raveling`               | ~150               | ~190                | 骨料脱落，表面粗糙 |
| 剥落         | `spalling`               | ~130               | ~160                | 表层片状剥落 |

> ✅ 总图像数：**1,900+**（实际可能达 2,000 张左右）  
> ✅ 所有图像均含对应 `.txt` 标签文件，命名一致（如 `img_001.jpg` ↔ `img_001.txt`）

---

### 🗂️ 推荐目录结构

```
road_damage_dataset/
├── images/
│   ├── train/
│   └── test/
├── labels/
│   ├── train/
│   └── test/
└── data.yaml
```

---

### 📄 `data.yaml` 配置文件（YOLOv8 兼容）

```yaml
# road_damage_dataset/data.yaml
train: ./images/train
val: ./images/test   # 注意：此处 val 可指向 test，因未单独划分验证集

nc: 8
names: ['mesh_crack', 'longitudinal_crack', 'pothole', 'rutting',
        'transverse_crack', 'bleeding', 'raveling', 'spalling']
```

> ⚠️ 若你有独立的 `val` 集，请将 `val` 路径改为 `./images/val`

---

### 🧪 完整 YOLOv8 训练代码（Python + CLI 双版本）

#### ✅ 方法一：Python 脚本训练（推荐，便于调试）

```python
# train_road_damage.py
from ultralytics import YOLO

# 选择基础模型（nano/small/medium）
model = YOLO('yolov8s.pt')  # 可替换为 yolov8n / yolov8m

# 开始训练
results = model.train(
    data='road_damage_dataset/data.yaml',   # 数据配置文件
    epochs=150,                             # 建议 100~200 轮
    imgsz=640,                              # 输入尺寸（可尝试 1280 提升小病害召回）
    batch=16,                               # 根据 GPU 显存调整（RTX 3060 建议 16~32）
    name='road_damage_yolov8s',
    device=0,                               # 使用 GPU 0
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    mosaic=1.0,                             # 启用 Mosaic 增强（对小目标有效）
    flipud=0.0,
    fliplr=0.5,
    patience=25,                            # 早停：25 轮无提升则停止
    save_period=10                          # 每 10 轮保存一次 checkpoint
)
```

#### ✅ 方法二：命令行训练（快速启动）

```bash
yolo detect train \
  data=road_damage_dataset/data.yaml \
  model=yolov8s.pt \
  epochs=150 \
  imgsz=640 \
  batch=16 \
  name=road_damage_yolov8s \
  device=0
```

---

### 🔍 推理与评估

#### 测试单张图像
```python
from ultralytics import YOLO
model = YOLO('runs/detect/road_damage_yolov8s/weights/best.pt')
results = model.predict(source='test_image.jpg', conf=0.4, save=True)
```

#### 评估测试集性能
```bash
yolo detect val \
  model=runs/detect/road_damage_yolov8s/weights/best.pt \
  data=road_damage_dataset/data.yaml
```

---

### 💡 优化建议（针对路面病害特点）

| 问题 | 解决方案 |
|------|--------|
| **病害目标小且细长**（如裂缝） | 使用 `imgsz=1280`，启用 `mosaic` 和 `copy-paste` 增强 |
| **类别不平衡**（如“剥落”样本少） | 在 `data.yaml` 中添加 `cls_pw`（分类损失权重）或使用 Focal Loss（需自定义） |
| **密集重叠病害** | 启用 NMS 阈值调优（推理时 `iou=0.45`） |
| **部署到边缘设备** | 导出 ONNX/TensorRT：`model.export(format='onnx')` |

---

### 📦 交付内容清单

- [x] 1900+ 高清道路图像（JPG/PNG）
- [x] YOLO 格式标签（.txt）
- [x] 训练集 / 测试集 已划分
- [x] `data.yaml` 配置文件
- [x] 完整 YOLOv8 训练与推理代码
- [x] 类别映射说明（中英文对照）

---


