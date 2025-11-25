#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
데이터셋 split 파일 생성 스크립트
논문의 60/20/20 (train/val/test) split을 생성합니다.
"""
import os
import random

# 시드 고정 (재현성을 위해)
random.seed(0)

# 데이터셋 경로 설정
day_fair_parent_path = 'labeled/day/not_rain/camera/'
day_rain_parent_path = 'labeled/day/rain/camera/'
night_fair_parent_path = 'labeled/night/not_rain/camera/'
night_rain_parent_path = 'labeled/night/rain/camera/'

# 실제 경로 확인
base_path = './waymo_dataset'
if not os.path.exists(base_path):
    base_path = '.'

day_fair_path = os.path.join(base_path, day_fair_parent_path)
day_rain_path = os.path.join(base_path, day_rain_parent_path)
night_fair_path = os.path.join(base_path, night_fair_parent_path)
night_rain_path = os.path.join(base_path, night_rain_parent_path)

# 파일 목록 가져오기
day_fair_files = [f for f in os.listdir(day_fair_path) if f.endswith('.png')] if os.path.exists(day_fair_path) else []
day_rain_files = [f for f in os.listdir(day_rain_path) if f.endswith('.png')] if os.path.exists(day_rain_path) else []
night_fair_files = [f for f in os.listdir(night_fair_path) if f.endswith('.png')] if os.path.exists(night_fair_path) else []
night_rain_files = [f for f in os.listdir(night_rain_path) if f.endswith('.png')] if os.path.exists(night_rain_path) else []

print(f"Day fair: {len(day_fair_files)} files")
print(f"Day rain: {len(day_rain_files)} files")
print(f"Night fair: {len(night_fair_files)} files")
print(f"Night rain: {len(night_rain_files)} files")

# 전체 데이터셋을 60/20/20으로 분할
# test: 20%, val: 20%, train: 60%

# Test set (20%)
day_fair_test = random.sample(day_fair_files, int(len(day_fair_files) * 0.2))
day_rain_test = random.sample(day_rain_files, int(len(day_rain_files) * 0.2))
night_fair_test = random.sample(night_fair_files, int(len(night_fair_files) * 0.2))
night_rain_test = random.sample(night_rain_files, int(len(night_rain_files) * 0.2))

# 나머지에서 validation set (20% of total, 즉 나머지의 25%)
remaining_day_fair = [a for a in day_fair_files if a not in day_fair_test]
remaining_day_rain = [b for b in day_rain_files if b not in day_rain_test]
remaining_night_fair = [c for c in night_fair_files if c not in night_fair_test]
remaining_night_rain = [d for d in night_rain_files if d not in night_rain_test]

day_fair_val = random.sample(remaining_day_fair, int(len(day_fair_files) * 0.2))
day_rain_val = random.sample(remaining_day_rain, int(len(day_rain_files) * 0.2))
night_fair_val = random.sample(remaining_night_fair, int(len(night_fair_files) * 0.2))
night_rain_val = random.sample(remaining_night_rain, int(len(night_rain_files) * 0.2))

# Train set (나머지 60%)
day_fair_train = [x for x in remaining_day_fair if x not in day_fair_val]
day_rain_train = [y for y in remaining_day_rain if y not in day_rain_val]
night_fair_train = [z for z in remaining_night_fair if z not in night_fair_val]
night_rain_train = [t for t in remaining_night_rain if t not in night_rain_val]

print(f"\nSplit statistics:")
print(f"Day fair - Train: {len(day_fair_train)}, Val: {len(day_fair_val)}, Test: {len(day_fair_test)}")
print(f"Day rain - Train: {len(day_rain_train)}, Val: {len(day_rain_val)}, Test: {len(day_rain_test)}")
print(f"Night fair - Train: {len(night_fair_train)}, Val: {len(night_fair_val)}, Test: {len(night_fair_test)}")
print(f"Night rain - Train: {len(night_rain_train)}, Val: {len(night_rain_val)}, Test: {len(night_rain_test)}")

# 출력 디렉토리 생성
output_dir = os.path.join(base_path, 'splits_clft')
os.makedirs(output_dir, exist_ok=True)

# Train 파일 작성
train_all_txt = open(os.path.join(output_dir, 'train_all.txt'), 'w')
for elem in day_fair_train:
    train_all_txt.write(day_fair_parent_path + elem + '\n')
for elem in day_rain_train:
    train_all_txt.write(day_rain_parent_path + elem + '\n')
for elem in night_fair_train:
    train_all_txt.write(night_fair_parent_path + elem + '\n')
for elem in night_rain_train:
    train_all_txt.write(night_rain_parent_path + elem + '\n')
train_all_txt.close()

# Validation 파일 작성
early_stop_valid_txt = open(os.path.join(output_dir, 'early_stop_valid.txt'), 'w')
for elem in day_fair_val:
    early_stop_valid_txt.write(day_fair_parent_path + elem + '\n')
for elem in day_rain_val:
    early_stop_valid_txt.write(day_rain_parent_path + elem + '\n')
for elem in night_fair_val:
    early_stop_valid_txt.write(night_fair_parent_path + elem + '\n')
for elem in night_rain_val:
    early_stop_valid_txt.write(night_rain_parent_path + elem + '\n')
early_stop_valid_txt.close()

# Test 파일 작성 (4개 subset별로)
test_day_fair_txt = open(os.path.join(output_dir, 'test_day_fair.txt'), 'w')
for elem in day_fair_test:
    test_day_fair_txt.write(day_fair_parent_path + elem + '\n')
test_day_fair_txt.close()

test_day_rain_txt = open(os.path.join(output_dir, 'test_day_rain.txt'), 'w')
for elem in day_rain_test:
    test_day_rain_txt.write(day_rain_parent_path + elem + '\n')
test_day_rain_txt.close()

test_night_fair_txt = open(os.path.join(output_dir, 'test_night_fair.txt'), 'w')
for elem in night_fair_test:
    test_night_fair_txt.write(night_fair_parent_path + elem + '\n')
test_night_fair_txt.close()

test_night_rain_txt = open(os.path.join(output_dir, 'test_night_rain.txt'), 'w')
for elem in night_rain_test:
    test_night_rain_txt.write(night_rain_parent_path + elem + '\n')
test_night_rain_txt.close()

# 전체 test 파일 (모든 subset 합침)
all_test_txt = open(os.path.join(output_dir, 'test_all.txt'), 'w')
for elem in day_fair_test:
    all_test_txt.write(day_fair_parent_path + elem + '\n')
for elem in day_rain_test:
    all_test_txt.write(day_rain_parent_path + elem + '\n')
for elem in night_fair_test:
    all_test_txt.write(night_fair_parent_path + elem + '\n')
for elem in night_rain_test:
    all_test_txt.write(night_rain_parent_path + elem + '\n')
all_test_txt.close()

# Shuffle
lines_0 = open(os.path.join(output_dir, 'early_stop_valid.txt')).readlines()
random.shuffle(lines_0)
open(os.path.join(output_dir, 'early_stop_valid.txt'), 'w').writelines(lines_0)

lines_1 = open(os.path.join(output_dir, 'train_all.txt')).readlines()
random.shuffle(lines_1)
open(os.path.join(output_dir, 'train_all.txt'), 'w').writelines(lines_1)

print(f"\nSplit files created in {output_dir}")

