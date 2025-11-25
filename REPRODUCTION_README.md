# CLFT 실험 가이드

## 요구사항

### 환경 설정
- Python 3.9
- CUDA 11.2 이상 (또는 CUDA 11.8)
- PyTorch 2.1.0
- 기타 패키지는 `clft_py39_torch21_env.yml` 참조

### 필수 패키지
```
numpy==1.26.0
pytorch==2.1.0
tqdm==4.66.1
tensorboard==2.15.0
torchvision==0.16.0
timm==0.9.8
einops==0.7.0
```

## 데이터셋 설정

### Waymo Open Dataset 준비
1. Waymo Open Dataset을 다운로드하고 전처리합니다.
2. 데이터셋 구조:
   ```
   waymo_dataset/
   ├── labeled/
   │   ├── day/
   │   │   ├── not_rain/
   │   │   │   ├── camera/
   │   │   │   ├── annotation/
   │   │   │   └── lidar/
   │   │   └── rain/
   │   │       ├── camera/
   │   │       ├── annotation/
   │   │       └── lidar/
   │   └── night/
   │       ├── not_rain/
   │       │   ├── camera/
   │       │   ├── annotation/
   │       │   └── lidar/
   │       └── rain/
   │           ├── camera/
   │           ├── annotation/
   │           └── lidar/
   └── splits_clft/
       ├── train_all.txt
       ├── early_stop_valid.txt
       ├── test_day_fair.txt
       ├── test_day_rain.txt
       ├── test_night_fair.txt
       └── test_night_rain.txt
   ```

### 데이터셋 Split 생성
```bash
cd waymo_dataset
python ../scripts/create_splits.py
```

이 스크립트는 논문의 60/20/20 (train/val/test) split을 생성합니다.

## 네트워크 구조

### CLFT 아키텍처
- **Backbone**: Vision Transformer (ViT) - ImageNet pretrained
- **Encoder**: ViT-Base/Large/Hybrid (config.json에서 설정)
- **Decoder**: Progressive-assemble + Cross-fusion strategy
- **Fusion**: Late fusion with Residual Conv Units (RCU)

### CLFT Variants
논문에서 제안한 세 가지 variant:

| Variant | emb_dim | model_timm | hooks |
|---------|---------|------------|-------|
| CLFT-Base | 768 | vit_base_patch16_384 | [2, 5, 8, 11] |
| CLFT-Hybrid | 768 | vit_base_resnet50_384 | [2, 5, 8, 11] |
| CLFT-Large | 1024 | vit_large_patch16_384 | [5, 11, 17, 23] |

## 학습

### 기본 설정
- **Input size**: 384x384
- **Patch size**: 16
- **Batch size**: 32 (CLFT-Base), 24 (CLFT-Large)
- **Learning rate**: 8e-5
- **LR decay**: exponential (momentum=0.99)
- **Optimizer**: Adam
- **Loss**: Weighted Cross-Entropy (weights: [1, 4, 10] for [background, vehicle, human])
- **Epochs**: 400
- **Early stopping**: patience=50

### 학습 실행

#### CLFT-Base (Cross-fusion)
```bash
python train.py -m cross_fusion -bb clft
```

config.json에서 CLFT-Base 설정 확인:
```json
"CLFT": {
    "emb_dim": 768,
    "model_timm": "vit_base_patch16_384",
    "hooks": [2, 5, 8, 11]
}
```

#### CLFT-Large (Cross-fusion)
config.json 수정:
```json
"CLFT": {
    "emb_dim": 1024,
    "model_timm": "vit_large_patch16_384",
    "hooks": [5, 11, 17, 23],
    "batch_size": 24
}
```

```bash
python train.py -m cross_fusion -bb clft
```

#### CLFT-Hybrid (Cross-fusion)
config.json 수정:
```json
"CLFT": {
    "emb_dim": 768,
    "model_timm": "vit_base_resnet50_384",
    "hooks": [2, 5, 8, 11]
}
```

```bash
python train.py -m cross_fusion -bb clft
```

### 단일 모달리티 학습 (비교 실험용)

#### RGB only
```bash
python train.py -m rgb -bb clft
```

#### LiDAR only
```bash
python train.py -m lidar -bb clft
```

## 평가

### 테스트 실행

#### 전체 테스트셋
```bash
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_all.txt
```

#### Subset별 테스트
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

### 평가 지표
- **IoU** (Intersection over Union)
- **Precision**
- **Recall**
- **Average Precision (AP)**

## 시각화

### 결과 시각화
```bash
python visual_run.py -m cross_fusion -bb clft -p ./waymo_dataset/visual_run_demo.txt
```

config.json에서 모델 경로 설정:
```json
"General": {
    "model_path": "./model_path/clft/clft_base_fusion_checkpoint_313.pth"
}
```

## 아키텍처 및 실험 세부사항

### 데이터 전처리
1. **LiDAR Projection**: 3D point cloud를 camera plane에 투영하여 XY, YZ, XZ 평면 이미지 생성
2. **Class Merging**: 
   - Cyclist + Pedestrian → Human
   - Traffic sign → Background (제외)
   - Background + Sign → Background
3. **Top Crop**: 상단 1/2 영역 제거
4. **Normalization**: 
   - RGB: ImageNet mean/std
   - LiDAR: Waymo dataset mean/std

### 네트워크 구조
1. **ViT Encoder**: ImageNet pretrained weights 사용
2. **Progressive Assemble**: 여러 transformer layer에서 feature 추출 (hooks)
3. **Reassemble**: Patch tokens를 spatial feature maps로 재구성
4. **Cross-fusion**: RGB와 LiDAR features를 decoder layer에서 융합
5. **Decoder Head**: Segmentation head (deconv + conv layers)

### 학습 전략
- **Encoder**: ImageNet pretrained (frozen 가능)
- **Decoder**: Random initialization
- **Data Augmentation**: 
  - Random horizontal flip (p=0.5)
  - Random crop (p=0.3)
  - Random rotation (p=0.4, range=±20°)

### 시드 및 하이퍼파라미터
- Python random seed: 0
- NumPy seed: 789 (dataset.py)
- PyTorch seed: 0
- 모든 하이퍼파라미터는 논문과 config.json에 명시된 값과 동일합니다.

## 문제 해결

### CUDA 메모리 부족
- Batch size를 줄이거나 (32 → 24 → 16)
- Mixed precision training 사용 고려

### 데이터셋 경로 오류
- `tools/dataset.py`의 `dataroot` 경로 확인
- 상대 경로가 올바른지 확인

## 참고 자료

- 논문: [arXiv:2404.17793](https://arxiv.org/abs/2404.17793)
- 공식 GitHub: [https://github.com/Claud1234/CLFT](https://github.com/Claud1234/CLFT)
- Waymo Open Dataset: [https://waymo.com/open/](https://waymo.com/open/)

## 라이선스

이 코드는 원본 CLFT 저장소의 라이선스를 따릅니다.

