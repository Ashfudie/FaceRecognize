# FaceRecognize

基于dlib和OpenCV的人脸识别系统

## 项目简介

这是一个使用Python实现的人脸识别系统，可以进行人脸注册、特征提取和实时人脸识别。

## 主要功能

- 📷 **人脸采集** (get_face.py) - 从摄像头采集人脸图像并注册
- 🔍 **特征提取** (get_feature.py) - 提取已注册人脸的特征向量
- 👤 **人脸识别** (recognize.py) - 实时识别摄像头中的人脸
- ⚡ **性能优化** (OT_accelerate.py) - 优化识别性能

## 环境要求

- Python 3.x
- OpenCV
- dlib
- numpy
- pandas
- Pillow

## 安装依赖

```bash
pip install opencv-python
pip install dlib
pip install numpy
pip install pandas
pip install Pillow
```

## 使用方法

### 1. 人脸注册
运行 `get_face.py` 从摄像头采集人脸图像：
```bash
python get_face.py
```

### 2. 提取特征
运行 `get_feature.py` 提取注册人脸的特征：
```bash
python get_feature.py
```

### 3. 人脸识别
运行 `recognize.py` 进行实时人脸识别：
```bash
python recognize.py
```

## 数据说明

- `data/data_faces_from_camera/` - 存储采集的人脸图像
- `data/feature.csv` - 存储提取的人脸特征向量
- `data/data_dlib/` - 存储dlib预训练模型文件

## 注意事项

⚠️ 首次运行需要下载dlib的预训练模型文件：
- `shape_predictor_68_face_landmarks.dat`
- `dlib_face_recognition_resnet_model_v1.dat`

请将这些文件放置在 `data/data_dlib/` 目录下。

## 项目结构

```
FaceRecognize/
├── get_face.py          # 人脸采集模块
├── get_feature.py       # 特征提取模块
├── recognize.py         # 人脸识别模块
├── OT_accelerate.py     # 性能优化模块
├── test_tkinter.py      # GUI测试
└── data/
    ├── feature.csv      # 特征数据
    ├── data_dlib/       # dlib模型文件
    └── data_faces_from_camera/  # 人脸图像数据
```

## License

MIT License
