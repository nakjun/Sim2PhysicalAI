# LiNE v0.14C 학습 설정

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

- [v0.18 적응형 중력 학습](line-v0.18.md)은 무작위 초기화에서 진행 중이다. 아래 채택된 v0.14C는 독립 평가 기준이다.
- 현재 가중치에서 RMSE와 로봇 접촉을 개선하는 후속 실험은 [v0.14C 개선 계획](line-v0.14c-refinement-plan.md)에 정리했다.
- 모든 후속 학습은 [NeDO 원본 + 자체 생성 데이터 정책](training-data-policy.md)을 따른다.
- [v0.17C 위치·접촉 균형 학습](line-v0.17c.md)은 3,012업데이트에서 중단했다. v0.17은 1,220업데이트, v0.17B는 사용자 재설계 요청으로 1,614업데이트에서 보존했고, 아래 채택 모델 설정과 구분한다.

- v0.14B의 350,000스텝 무증류 가중치에서 시작해 로봇 조작 안정화 학습을 진행했다. 최종 선택 가중치는 한 점 매달기 단계의 **AdamW 12업데이트** 체크포인트다. [v0.14B 원본 학습](line-v0.14b.md) · [v0.14C 후보 비교](line-v0.14c-stability.md) · [v0.13 학습 기록](line-v0.13-training.md)

## 환경과 라이브러리

- 후속 **v0.14C-refinement**의 재현성 수정과 A/B 미세조정은 [별도 기록](line-v0.14c-refinement.md)을 따른다. 아래 표는 메인에 채택한 기존 v0.14C 설정이다.

| 구성 | 확인한 환경 |
| --- | --- |
| 하드웨어 | NVIDIA RTX 3070 Laptop GPU 8 GiB, Intel Core i7-11800H, 시스템 RAM 15.7 GiB |
| 학습·추론 | Windows WSL2 Ubuntu 24.04.5, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0 |
| 물리·과학 계산 | Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1 |
| IPC·자산 | IPC Toolkit 1.6.1, Trimesh 5.1.1, fast-simplification 0.2.0 |
| 로봇 재생·렌더링 | Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1, VTK 9.6.0, FFmpeg 7.0.1 |

- 물리 연산은 NeDO `df8f894`를 사용한다. v0.14B는 공개 학습기 `5f9e94f`의 Muon/AdamW와 증분 포텐셜을 따른다. [NeDO 물리 코드](https://github.com/zhojyu/nedo/tree/df8f8945dabcc45cb35e5b664cddb71f00b40c61) · [공개 학습 설정](https://github.com/zhojyu/nedo/blob/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4/train.yaml) · [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)

## 데이터와 분할

- v0.14B 초기 가중치는 HOOD 7종, ContourCraft 8종, SMPL v1.1.0과 VTO 인체 모션 55개를 사용했다. v0.14C는 MuJoCo Panda의 조작 입력과 LiNE 자체 롤아웃에서 학습 창을 만든다. 두 단계 모두 무증류 학습이다. [원천 자산](line-v0.14b.md) · [로봇 조작 학습 가이드](line-v0.14c-training-guide.md)
- 선택된 v0.14C 학습의 매니페스트는 `outputs/line-v014c/stability/data-repaired/dataset.json`이며 SHA-256은 `2469bb6ceb83a7c9f467f251f845ff9a6d7b43816ec8d54a5f131e15d061e342`다. 한 점 매달기 학습 28개·검증 8개와 다음 단계 학습 8개가 들어 있다. 선택된 체크포인트의 학습 풀에서 실제 사용한 에피소드는 절차 생성 사각 천 `hang-release-train-02-01`과 `hang-release-train-03-02`다. 검증에는 `hang-release-validation-00-00`과 `hang-release-validation-01-03`을 사용했다.
- 112개 에피소드(학습 88개·검증 24개)의 후속 양팔 후보 탐색과 선택 가중치의 한 점 매달기 학습은 별도 기록이다. 보류 접기·의복·로봇 장면은 체크포인트 선택 이후 평가에 사용했다. [초기 IPC 선별과 후속 탐색](line-v0.14c-stability.md)

## 아키텍처와 학습 설정

| 항목 | LiNE v0.14C |
| --- | --- |
| 입력 | 현재 에너지 gradient, 직전 gradient, 직전 정점 변위의 XYZ 9채널. 고정 정점 마스킹 |
| 네트워크 | `9 → 48 → 48` SiLU 인코더, 엣지 이웃 평균·LayerNorm·잔차 연결을 쓰는 그래프 블록 1개, `48 → 192 → 48` GELU MLP |
| 출력 | 정점별 XYZ 변위 방향과 전체 노드 평균을 입력받는 XYZ 로그 스텝 크기 |
| 추론 | 29,142개 가중치 공유, 300 Hz 물리 스텝당 5회, 관성 혼합 1.0, 초기 스텝 크기 0.1 mm, 최대 스케일 1.5 mm |
| 선택 학습 | AdamW `1e-6`, weight decay `1e-6`, gradient norm 상한 `0.5`, 시드 `1137` |
| 롤아웃 | 8스텝 창 4개를 업데이트당 누적, 에피소드 풀 2개, 총 12업데이트 |
| 목적함수 | 증분 포텐셜, 로봇 접촉 `0.20`, 자기접촉 `0.12`, 과신장 `0.20`, 가속도 `0.025`, 끝 상태 일치 `0.02` |

- 다음 반복에 gradient·변위·로그 스케일 이력을 전달한다. 로봇 접촉은 현재 커밋 자세를 기준으로 질의하고, 지정 그립은 위치 경계 조건으로 적용한다. [그래프 최적화기](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/nedo/nn/network.py) · [LiNE 5회 추론](../scripts/nedo_compact.py)
- 시작부터 안정 구간을 찾고 에피소드별로 다시 샘플링한다. 학습 창 손실 50 초과, 물리 항 피크 5 초과, 비유한 값은 역전파에서 제외한다. 끝 상태 일치 항은 한 창에 표준편차 5 μm의 위치 교란을 적용해 평가한다. [학습·복구 코드](../scripts/train_line_v014c_stability.py) · [롤아웃 손실](../scripts/train_line_v014c.py)

## 체크포인트 선택

- AdamW `1e-6`·`3e-6`와 추가 학습 후보를 그립 추종, 자기교차, 로봇–천 교차, 반복 위치·방향 편차 순서로 비교했다. 선택 후보는 두 검증 재생에서 교차 경로 0건과 최대 그립 오차 0 mm를 기록했다. 반복 측정 장면의 최종 편차는 8.18 mm·1.06°였다. [선택 원자료](benchmarks/line-v0.14c-stability.json)
- `outputs/line-v014c/stability/multi/selected.pt`의 SHA-256은 `58848208dba6bc977c0a7995e9c2b724aa1819f6058fda5ed015fb3f0dc5303b`다. README의 현재 9개 장면은 이 가중치로 평가했다. [통합 계측 데이터](benchmarks/line-v0.14c-current.json) · [메인 결과](../readme.md)
