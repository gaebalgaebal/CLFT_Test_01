# CLFT 환경 설정 가이드

## 1. 환경 설정

### Conda 환경 생성 (권장)
```bash
conda env create -f clft_py39_torch21_env.yml
conda activate clft_py39_torch21
```

### 수동 설치
```bash
pip install numpy==1.26.0
pip install torch==2.1.0 torchvision==0.16.0
pip install tqdm==4.66.1
pip install tensorboard==2.15.0
pip install timm==0.9.8
pip install einops==0.7.0
pip install opencv-python pillow
```

## 2. 데이터셋 준비

### Waymo Open Dataset 구조
데이터셋은 다음 구조로 준비되어야 합니다:
```
waymo_dataset/
└── labeled/
    ├── day/
    │   ├── not_rain/
    │   │   ├── camera/      (RGB images)
    │   │   ├── annotation/   (Semantic labels)
    │   │   └── lidar/       (LiDAR point clouds as .pkl)
    │   └── rain/
    │       ├── camera/
    │       ├── annotation/
    │       └── lidar/
    └── night/
        ├── not_rain/
        │   ├── camera/
        │   ├── annotation/
        │   └── lidar/
        └── rain/
            ├── camera/
            ├── annotation/
            └── lidar/
```

### 데이터셋 Split 생성
```bash
cd waymo_dataset
python ../scripts/create_splits.py
```

이 스크립트는 다음 파일들을 생성합니다:
- `splits_clft/train_all.txt` (60% of dataset)
- `splits_clft/early_stop_valid.txt` (20% of dataset)
- `splits_clft/test_day_fair.txt` (20% of dataset, day fair subset)
- `splits_clft/test_day_rain.txt` (20% of dataset, day rain subset)
- `splits_clft/test_night_fair.txt` (20% of dataset, night fair subset)
- `splits_clft/test_night_rain.txt` (20% of dataset, night rain subset)

## 3. 설정 파일 확인

### config.json 주요 설정
- `batch_size`: 32 (CLFT-Base), 24 (CLFT-Large)
- `epochs`: 400
- `clft_lr`: 8e-5
- `lr_momentum`: 0.99
- `early_stop_patience`: 50

### CLFT Variant 설정
CLFT-Base (기본):
```json
"CLFT": {
    "emb_dim": 768,
    "model_timm": "vit_base_patch16_384",
    "hooks": [2, 5, 8, 11]
}
```

CLFT-Large:
```json
"CLFT": {
    "emb_dim": 1024,
    "model_timm": "vit_large_patch16_384",
    "hooks": [5, 11, 17, 23]
}
```

CLFT-Hybrid:
```json
"CLFT": {
    "emb_dim": 768,
    "model_timm": "vit_base_resnet50_384",
    "hooks": [2, 5, 8, 11]
}
```

## 4. 디렉토리 구조 확인

필요한 디렉토리들이 자동으로 생성되지만, 수동으로 생성할 수도 있습니다:
```bash
mkdir -p logs/rgb logs/lidar logs/fusion
mkdir -p model_path/clft model_path/clfcn
mkdir -p output
```

## 5. 확인

### 데이터셋 로딩 확인
```python
import json
from tools.dataset import Dataset

with open('config.json', 'r') as f:
    config = json.load(f)

dataset = Dataset(config, 'train', './waymo_dataset/splits_clft/train_all.txt')
print(f"Dataset size: {len(dataset)}")
sample = dataset[0]
print(f"RGB shape: {sample['rgb'].shape}")
print(f"LiDAR shape: {sample['lidar'].shape}")
print(f"Annotation shape: {sample['anno'].shape}")
```

### 모델 구조 확인
```python
import json
from clft.clft import CLFT

with open('config.json', 'r') as f:
    config = json.load(f)

model = CLFT(
    RGB_tensor_size=(3, 384, 384),
    XYZ_tensor_size=(3, 384, 384),
    patch_size=config['CLFT']['patch_size'],
    emb_dim=config['CLFT']['emb_dim'],
    resample_dim=config['CLFT']['resample_dim'],
    read=config['CLFT']['read'],
    hooks=config['CLFT']['hooks'],
    reassemble_s=config['CLFT']['reassembles'],
    nclasses=len(config['Dataset']['classes']),
    type=config['CLFT']['type'],
    model_timm=config['CLFT']['model_timm']
)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
```

## 6. 문제 해결

### CUDA 메모리 부족
- Batch size를 줄이세요 (32 → 24 → 16)
- Gradient accumulation 사용 고려

### 데이터셋 경로 오류
- `tools/dataset.py`의 `dataroot` 경로 확인
- 상대 경로가 올바른지 확인

### Import 오류
- Python 경로에 현재 디렉토리가 포함되어 있는지 확인
- `PYTHONPATH` 환경 변수 설정: `export PYTHONPATH=$PYTHONPATH:.`

## 7. 다음 단계

환경 설정이 완료되면:
1. `REPRODUCTION_README.md`를 참조하여 학습을 시작합니다
2. 학습된 모델로 평가를 수행합니다
3. 결과를 시각화합니다

