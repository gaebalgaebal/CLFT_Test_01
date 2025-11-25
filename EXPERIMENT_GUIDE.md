# 실험 진행 가이드

## 사전 준비 확인

### 1. 환경 설정 확인

Python 3.9 환경이 필요합니다. 현재 Python 버전을 확인하세요:
```bash
python --version
```

필요한 패키지 설치:
```bash
# Conda 환경 생성 (권장)
conda env create -f clft_py39_torch21_env.yml
conda activate clft_py39_torch21

# 또는 수동 설치
pip install numpy==1.26.0
pip install torch==2.1.0 torchvision==0.16.0
pip install tqdm==4.66.1
pip install tensorboard==2.15.0
pip install timm==0.9.8
pip install einops==0.7.0
pip install opencv-python pillow
```

### 2. 데이터셋 확인

데이터셋이 올바른 위치에 있는지 확인:
```bash
# 데이터셋 구조 확인
ls waymo_dataset/labeled/day/not_rain/camera/ | head -5
ls waymo_dataset/labeled/day/not_rain/annotation/ | head -5
ls waymo_dataset/labeled/day/not_rain/lidar/ | head -5
```

Split 파일이 생성되어 있는지 확인:
```bash
ls waymo_dataset/splits_clft/
```

### 3. GPU 확인

CUDA가 사용 가능한지 확인:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

## 실험 시작

### 단계 1: 데이터셋 로딩 확인

데이터셋이 올바르게 로드되는지 확인:
```python
import json
from tools.dataset import Dataset

with open('config.json', 'r') as f:
    config = json.load(f)

# Train 데이터셋 테스트
train_data = Dataset(config, 'train', './waymo_dataset/splits_clft/train_all.txt')
print(f"Train dataset size: {len(train_data)}")

# 샘플 로드 테스트
sample = train_data[0]
print(f"RGB shape: {sample['rgb'].shape}")
print(f"LiDAR shape: {sample['lidar'].shape}")
print(f"Annotation shape: {sample['anno'].shape}")
```

### 단계 2: 모델 구조 확인

모델이 올바르게 생성되는지 확인:
```python
import json
import torch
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
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Forward pass 테스트
model.eval()
with torch.no_grad():
    rgb = torch.randn(1, 3, 384, 384)
    lidar = torch.randn(1, 3, 384, 384)
    _, output = model(rgb, lidar, modal='cross_fusion')
    print(f"Output shape: {output.shape}")
```

### 단계 3: 학습 실행

#### CLFT-Base (Cross-fusion) 학습

기본 설정으로 학습 시작:
```bash
python train.py -m cross_fusion -bb clft
```

학습 중 확인 사항:
- TensorBoard로 학습 진행 상황 모니터링:
  ```bash
  tensorboard --logdir=./logs/fusion
  ```
- 로그 파일 확인: `./logs/fusion/` 디렉토리
- 모델 체크포인트: `./logs/fusion/progress_save/` 디렉토리

#### 단일 모달리티 학습 (비교 실험)

RGB only:
```bash
python train.py -m rgb -bb clft
```

LiDAR only:
```bash
python train.py -m lidar -bb clft
```

### 단계 4: 학습 재개 (Resume Training)

학습이 중단된 경우 재개:
1. `config.json` 수정:
   ```json
   "General": {
       "resume_training": true,
       "resume_training_model_path": "./logs/fusion/progress_save/checkpoint_XXX.pth",
       "reset_lr": false
   }
   ```
2. 학습 재개:
   ```bash
   python train.py -m cross_fusion -bb clft
   ```

### 단계 5: 평가 실행

학습된 모델로 평가:

1. `config.json`에서 모델 경로 설정:
   ```json
   "General": {
       "model_path": "./logs/fusion/progress_save/checkpoint_XXX.pth"
   }
   ```

2. 전체 테스트셋 평가:
   ```bash
   python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_all.txt
   ```

3. Subset별 평가:
   ```bash
   # Day fair
   python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_day_fair.txt

   # Day rain
   python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_day_rain.txt

   # Night fair
   python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_night_fair.txt

   # Night rain
   python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_night_rain.txt
   ```

### 단계 6: 결과 시각화

학습된 모델로 시각화:
```bash
python visual_run.py -m cross_fusion -bb clft -p ./waymo_dataset/visual_run_demo.txt
```

결과는 `output/` 디렉토리에 저장됩니다.

## 실험 설정 변경

### CLFT-Large 사용

`config.json` 수정:
```json
"General": {
    "batch_size": 24
},
"CLFT": {
    "emb_dim": 1024,
    "model_timm": "vit_large_patch16_384",
    "hooks": [5, 11, 17, 23]
}
```

### CLFT-Hybrid 사용

`config.json` 수정:
```json
"CLFT": {
    "emb_dim": 768,
    "model_timm": "vit_base_resnet50_384",
    "hooks": [2, 5, 8, 11]
}
```

## 문제 해결

### CUDA 메모리 부족

`config.json`에서 batch_size 줄이기:
```json
"General": {
    "batch_size": 16
}
```

### 데이터셋 경로 오류

`tools/dataset.py`의 `dataroot` 경로 확인:
```python
dataroot = './waymo_dataset/'
```

### Import 오류

Python 경로 설정:
```bash
export PYTHONPATH=$PYTHONPATH:.
# Windows PowerShell
$env:PYTHONPATH = "."
```

## 실험 모니터링

### TensorBoard

학습 진행 상황 모니터링:
```bash
tensorboard --logdir=./logs/fusion --port=6006
```

브라우저에서 `http://localhost:6006` 접속

### 로그 확인

학습 로그는 콘솔에 출력되며, TensorBoard에도 기록됩니다.

### 체크포인트 저장

- 매 20 epoch마다 저장 (config.json의 `save_epoch` 설정)
- Early stopping 시 자동 저장
- 최고 성능 모델 자동 저장

## 후속 작업

1. 학습 완료 후 최고 성능 모델 확인
2. 테스트셋으로 최종 평가
3. 결과 분석 및 논문과 비교
4. 필요시 하이퍼파라미터 조정

