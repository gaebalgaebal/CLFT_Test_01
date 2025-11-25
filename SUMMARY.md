# CLFT 프로젝트 요약

## 완료된 작업

### 1. 코드 구조 설정
- CLFT 네트워크 파일 구성
- 학습/평가 스크립트 준비
- 유틸리티 함수 준비
- 데이터셋 로더 준비

### 2. 데이터셋 설정
- Waymo 데이터셋 구조 확인
- 데이터셋 split 생성 스크립트 작성
- 60/20/20 (train/val/test) split 생성 완료
- 4개 subset별 test 파일 생성 (day_fair, day_rain, night_fair, night_rain)

### 3. 설정 파일 수정
- config.json 경로 수정 (로그 디렉토리)
- batch_size 설정 (32 for Base, 24 for Large)
- dataset.py 버그 수정 (image_std, lidar_std)

### 4. 문서화
- README.md 작성
- REPRODUCTION_README.md 작성 (상세 가이드)
- SETUP.md 작성 (환경 설정 가이드)

### 5. 디렉토리 구조
- 필요한 디렉토리 생성 (logs, model_path, output)

## 데이터셋 통계

### 전체 데이터셋
- **Day fair**: 14,940 files
- **Day rain**: 4,520 files
- **Night fair**: 1,640 files
- **Night rain**: 900 files
- **Total**: ~22,000 files

### Split 통계
- **Train**: 60% (~13,200 files)
- **Validation**: 20% (~4,400 files)
- **Test**: 20% (~4,400 files)

### Subset별 Split
| Subset | Train | Val | Test |
|--------|-------|-----|------|
| Day fair | 8,964 | 2,988 | 2,988 |
| Day rain | 2,712 | 904 | 904 |
| Night fair | 984 | 328 | 328 |
| Night rain | 540 | 180 | 180 |

## 주요 설정 값

### 네트워크 설정 (CLFT-Base)
- `emb_dim`: 768
- `model_timm`: "vit_base_patch16_384"
- `hooks`: [2, 5, 8, 11]
- `reassembles`: [4, 8, 16, 32]
- `resample_dim`: 256
- `patch_size`: 16
- `read`: "projection"

### 학습 설정
- `batch_size`: 32
- `epochs`: 400
- `clft_lr`: 8e-5
- `lr_momentum`: 0.99
- `early_stop_patience`: 50
- `seed`: 0

### 데이터 전처리
- `resize`: 384
- `image_mean`: [0.485, 0.456, 0.406]
- `image_std`: [0.229, 0.224, 0.225]
- `lidar_mean_waymo`: [-0.17263354, 0.85321806, 24.5527253]
- `lidar_std_waymo`: [7.34546552, 1.17227659, 15.83745082]

## 다음 단계

### 학습 시작
```bash
# 환경 활성화
conda activate clft_py39_torch21

# 학습 실행
python train.py -m cross_fusion -bb clft
```

### 평가 실행
```bash
# 전체 테스트셋
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_all.txt

# Subset별 평가
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_day_fair.txt
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_day_rain.txt
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_night_fair.txt
python test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_night_rain.txt
```

### 시각화
```bash
python visual_run.py -m cross_fusion -bb clft -p ./waymo_dataset/visual_run_demo.txt
```

## 주의사항

1. **GPU 메모리**: CLFT-Large 사용 시 batch_size를 24로 줄이거나 GPU 메모리에 맞게 조정
2. **학습 시간**: 전체 학습은 GPU에 따라 수일 소요될 수 있음
3. **모델 체크포인트**: 학습 중 `logs/fusion/` 디렉토리에 저장됨
4. **TensorBoard**: 학습 진행 상황은 TensorBoard로 확인 가능

## 참고 문서

- `README.md`: 프로젝트 개요 및 빠른 시작
- `REPRODUCTION_README.md`: 상세 가이드
- `SETUP.md`: 환경 설정 가이드
- 원본 논문: [arXiv:2404.17793](https://arxiv.org/abs/2404.17793)
- 공식 GitHub: [https://github.com/Claud1234/CLFT](https://github.com/Claud1234/CLFT)

