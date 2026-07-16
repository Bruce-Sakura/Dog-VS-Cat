# Cats vs Dogs Image Classification

这是一个使用 TensorFlow/Keras 实现的猫狗图片二分类项目。项目基于 `dogs-vs-cats` 数据集，通过卷积神经网络（CNN）学习图片特征，并提供训练评估和单张图片预测的 Jupyter Notebook。

## 项目内容

项目包含两个主要实验方向：

- 在 `cat_vs_dog.ipynb` 中完成数据读取、图片预处理、CNN 训练、验证与测试评估、混淆矩阵绘制和模型保存。
- 在 `use.ipynb` 中加载训练完成的模型，对单张测试图片进行分类和可视化展示。

训练过程中对比了三层卷积网络与四层卷积网络。Notebook 中记录的实验结果显示，增加第四个卷积层后，测试集准确率由 `81.48%` 提升到 `86.68%`。

## 技术栈

- Python
- Jupyter Notebook
- TensorFlow / Keras
- NumPy
- Pillow
- Matplotlib
- scikit-learn
- Seaborn

## 项目结构

```text
.
|-- cat_vs_dog.ipynb           # 数据处理、模型训练和评估
|-- use.ipynb                  # 加载模型并预测单张图片
|-- cat_vs_dog.keras           # 已训练模型文件（本地存在，Git 已忽略）
|-- cat_vs_dog_new.keras       # 四层 CNN 模型文件（本地存在，Git 已忽略）
|-- dogs-vs-cats/
|   |-- train/                 # 带标签训练图片（本地存在，Git 已忽略）
|   |-- test1/                 # 待预测测试图片（本地存在，Git 已忽略）
|   `-- sampleSubmission.csv   # 提交文件示例
`-- .gitignore
```

## 数据集

本项目使用的目录结构与 Kaggle Dogs vs. Cats 数据集一致。

| 数据目录 | 数量 | 说明 |
| --- | ---: | --- |
| `dogs-vs-cats/train/` | 25,000 | `cat.*.jpg` 和 `dog.*.jpg`，各 12,500 张 |
| `dogs-vs-cats/test1/` | 12,500 | 未标注测试图片 |

训练标签由文件名提取：

- `cat.*.jpg` -> `0`
- `dog.*.jpg` -> `1`

由于图片数据和 Keras 模型体积较大，项目已通过 `.gitignore` 排除 `train/`、`test1/` 和 `*.keras`。克隆仓库后需要自行放置数据和模型文件，或者重新运行训练 notebook 生成模型。

## 数据预处理

`cat_vs_dog.ipynb` 中的预处理流程如下：

1. 使用 Pillow 读取图片。
2. 将彩色图片转换为灰度图。
3. 将图片缩放为 `128 x 128`。
4. 将像素值除以 `255.0`，归一化至 `[0, 1]`。
5. 增加通道维度，使输入张量形状为 `(128, 128, 1)`。
6. 使用 `train_test_split` 按 `80% / 10% / 10%` 划分训练集、验证集和测试集，随机种子为 `42`。

## 模型结构

项目使用 `Adam` 优化器、`binary_crossentropy` 损失函数和 `accuracy` 指标，训练 `10` 个 epoch。

### 三层 CNN

```text
Input (128, 128, 1)
-> Conv2D(32, 3x3, relu) -> MaxPooling2D
-> Conv2D(64, 3x3, relu) -> MaxPooling2D
-> Conv2D(128, 3x3, relu) -> MaxPooling2D
-> Flatten -> Dense(128, relu) -> Dense(1, sigmoid)
```

### 四层 CNN

```text
Input (128, 128, 1)
-> Conv2D(32, 3x3, relu) -> MaxPooling2D
-> Conv2D(64, 3x3, relu) -> MaxPooling2D
-> Conv2D(128, 3x3, relu) -> MaxPooling2D
-> Conv2D(256, 3x3, relu) -> MaxPooling2D
-> Flatten -> Dense(128, relu) -> Dense(1, sigmoid)
```

## 实验结果

以下结果来自 `cat_vs_dog.ipynb` 中已保存的运行输出：

| 模型 | 验证准确率 | 验证损失 | 测试准确率 | 测试损失 |
| --- | ---: | ---: | ---: | ---: |
| 三层 CNN | 83.16% | 0.7750 | 81.48% | 0.9130 |
| 四层 CNN | 85.96% | 0.4728 | 86.68% | 0.4727 |

Notebook 还提供：

- 训练集与验证集准确率/损失曲线
- 测试集混淆矩阵
- 随机样本预测结果可视化

## 运行方式

### 1. 安装依赖

建议创建虚拟环境后安装依赖：

```bash
pip install jupyter tensorflow numpy pillow matplotlib scikit-learn seaborn
```

### 2. 准备数据

将数据集解压到以下结构：

```text
dogs-vs-cats/
|-- train/
|   |-- cat.0.jpg
|   |-- dog.0.jpg
|   `-- ...
|-- test1/
|   |-- 1.jpg
|   `-- ...
`-- sampleSubmission.csv
```

### 3. 修改 notebook 路径

当前 notebook 中保存的是作者本地绝对路径，例如：

```python
train_dir = "D:/Program/dogs-vs-cats/train"
test_dir = "D:/Program/dogs-vs-cats/test1"
```

在运行前，请将它们替换为你本机的数据集路径。`use.ipynb` 中的模型路径和待预测图片路径也需要同步修改。

### 4. 训练模型

启动 Jupyter：

```bash
jupyter notebook
```

打开 `cat_vs_dog.ipynb` 并按顺序运行单元格。完成后会得到模型训练结果、评估图表和保存的 `.keras` 模型。

### 5. 进行单张图片预测

在 `use.ipynb` 中设置模型路径和图片路径：

```python
loaded_model = load_model("path/to/cat_vs_dog_new.keras")
data = "path/to/image.jpg"
```

运行 notebook 后，将展示预处理后的灰度图和预测类别。模型输出为二分类 sigmoid 分数，训练代码中 `0` 表示猫、`1` 表示狗。

## 可改进方向

- 将 notebook 中的绝对路径替换为相对路径或配置参数。
- 加入数据增强、Dropout 或迁移学习以减轻后期 epoch 的过拟合现象。
- 提供独立的训练和预测脚本，便于命令行执行与部署。
- 输出 Kaggle 格式预测 CSV，形成完整的测试集推理流程。

