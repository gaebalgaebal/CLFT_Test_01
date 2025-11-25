# CLFT: Camera-LiDAR Fusion Transformer

이 프로젝트는 "Camera-LiDAR Fusion Transformer for Semantic Segmentation in Autonomous Driving" (IEEE Transactions on Intelligent Vehicles, 2024) 논문의 실험 환경을 제공합니다.

## 프로젝트 개요

CLFT는 Vision Transformer 기반의 Camera-LiDAR 융합 네트워크로, 자율주행을 위한 시맨틱 세그멘테이션을 수행합니다. 논문의 모든 실험 설정과 하이퍼파라미터를 포함합니다.

## 빠른 시작

### 1. 환경 설정
```bash
# Conda 환경 생성
conda env create -f clft_py39_torch21_env.yml
conda activate clft_py39_torch21

# 또는 수동 설치
pip install -r requirements.txt  # (필요시 생성)
```

### 2. 데이터셋 준비
Waymo Open Dataset을 다음 구조로 준비:
```
waymo_dataset/
└── labeled/
    ├── day/not_rain/  (camera, annotation, lidar)
    ├── day/rain/
    ├── night/not_rain/
    └── night/rain/
```

### 3. 데이터셋 Split 생성
```bash
cd waymo_dataset
python ../scripts/create_splits.py
```

### 4. 학습 실행
```bash
# CLFT-Base (Cross-fusion)
python train.py -m cross_fusion -bb clft

# RGB only
python train.py -m rgb -bb clft

# LiDAR only
python train.py -m lidar -bb clft
```

### 5. 평가 실행
```bash
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_all.txt
```

## 프로젝트 구조

```
CLFT_03/
├── clft/                 # CLFT 네트워크
│   ├── clft.py          # 메인 네트워크
│   ├── fusion.py        # Fusion 블록
│   ├── reassemble.py    # Progressive-assemble
│   └── head.py          # Decoder head
├── clfcn/               # CLFCN 네트워크 (비교용)
├── tools/               # 학습/평가 도구
│   ├── dataset.py       # 데이터셋 로더
│   ├── trainer.py       # 학습 로직
│   └── tester.py       # 평가 로직
├── utils/               # 유틸리티 함수
│   ├── helpers.py       # 헬퍼 함수
│   ├── lidar_process.py # LiDAR 처리
│   ├── metrics.py       # 평가 지표
│   └── data_augment.py # 데이터 증강
├── scripts/             # 스크립트
│   └── create_splits.py # 데이터셋 split 생성
├── waymo_dataset/       # 데이터셋
│   ├── labeled/         # 레이블된 데이터
│   └── splits_clft/     # Split 파일들
├── config.json          # 설정 파일
├── train.py             # 학습 스크립트
├── test.py              # 평가 스크립트
├── visual_run.py        # 시각화 스크립트
├── REPRODUCTION_README.md  # 상세 가이드
└── SETUP.md             # 환경 설정 가이드
```

## 주요 설정

### 네트워크 아키텍처
- **Backbone**: Vision Transformer (ViT)
- **Input Size**: 384×384
- **Patch Size**: 16
- **Embedding Dimension**: 768 (Base) / 1024 (Large)
- **Fusion Strategy**: Progressive-assemble + Cross-fusion

### 학습 하이퍼파라미터
- **Batch Size**: 32 (Base) / 24 (Large)
- **Learning Rate**: 8e-5
- **LR Decay**: Exponential (momentum=0.99)
- **Optimizer**: Adam
- **Loss**: Weighted Cross-Entropy
- **Epochs**: 400
- **Early Stopping**: patience=50

### 데이터 전처리
- **LiDAR Projection**: 3D → 2D (XY, YZ, XZ planes)
- **Class Merging**: Cyclist+Pedestrian→Human, Sign→Background
- **Augmentation**: Flip (p=0.5), Crop (p=0.3), Rotation (p=0.4)

## 실험 결과

논문의 주요 결과:
- **Vehicle IoU**: ~85-90% (조건에 따라 다름)
- **Human IoU**: ~70-80%
- **Dark-Wet 조건**: 기존 방법 대비 최대 10% 향상

## 문서

- **[REPRODUCTION_README.md](REPRODUCTION_README.md)**: 상세 가이드
- **[SETUP.md](SETUP.md)**: 환경 설정 가이드
- **원본 논문**: [arXiv:2404.17793](https://arxiv.org/abs/2404.17793)
- **공식 GitHub**: [https://github.com/Claud1234/CLFT](https://github.com/Claud1234/CLFT)

## 실험 설정

- 모든 시드 고정 (Python, NumPy, PyTorch)
- 논문과 동일한 하이퍼파라미터
- 동일한 데이터 전처리 파이프라인
- 동일한 평가 지표 계산

## 주의사항

1. **데이터셋**: Waymo Open Dataset의 전처리된 버전이 필요합니다 (LiDAR projection 포함)
2. **GPU 메모리**: CLFT-Large는 최소 24GB GPU 메모리가 필요할 수 있습니다
3. **학습 시간**: 전체 학습은 GPU에 따라 수일이 소요될 수 있습니다

## 라이선스

이 코드는 원본 CLFT 저장소의 라이선스를 따릅니다.

## 인용

논문을 인용하실 경우:
```bibtex
@ARTICLE{gu2024clft,
  author={Gu, Junyi and Bellone, Mauro and Pivoňka, Tomáš and Sell, Raivo},
  journal={IEEE Transactions on Intelligent Vehicles}, 
  title={CLFT: Camera-LiDAR Fusion Transformer for Semantic Segmentation in Autonomous Driving}, 
  year={2024},
  volume={},
  number={},
  pages={1-12},
  doi={10.1109/TIV.2024.3454971}}
```

## 문의

문제가 발생하거나 질문이 있으시면 이슈를 등록해주세요.

