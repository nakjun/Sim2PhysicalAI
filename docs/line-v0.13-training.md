# LiNE v0.13 학습 설정

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

- 차기 로봇 조작 중심 모델의 단계별 실험 설계와 첫 비교 결과는 별도 기록에서 확인할 수 있다. [LiNE v0.14C 학습 가이드](line-v0.14c-training-guide.md) · [파일럿과 반복 평가](line-v0.14c.md)

## 환경과 라이브러리

| 구성 | 확인한 환경 |
| --- | --- |
| 학습 GPU | NVIDIA GeForce RTX 3070 Laptop GPU, VRAM 8 GiB |
| 학습 호스트 | Intel Core i7-11800H, 시스템 RAM 15.7 GiB, Windows WSL2 Ubuntu 24.04.5 |
| 학습 런타임 | Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0 |
| 물리 연산 | NVIDIA Warp `warp-lang` 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1. Warp 초기화 로그 기준 CUDA Toolkit 12.9, 드라이버 API 13.5 |
| 독립 교차 검사 | IPC Toolkit `ipctk` 1.6.1 |
| 의복 메시 전처리 | Trimesh 5.1.1, fast-simplification 0.2.0 |
| 로봇 재생·렌더링 환경 | Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1, VTK 9.6.0, NumPy 2.4.2, SciPy 1.17.1, Pillow 10.4.0, FFmpeg 7.0.1 |

- 물리 연산은 [NeDO `df8f894`](https://github.com/zhojyu/nedo/tree/df8f8945dabcc45cb35e5b664cddb71f00b40c61)를 참조했다. 증분 포텐셜과 Muon/AdamW 구성은 [NeDO 공개 학습 커밋 `5f9e94f`](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4)의 설정을 참고했다. [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)

## 데이터셋과 분할

| 구분 | 에피소드 | 구성 |
| --- | ---: | --- |
| 기존 학습 | 28 | 격자 천, 순차 접기, HOOD·ContourCraft·VTO 의복, DiffCloth·Codim·GarmentCode 접기 |
| 신규 학습 | 30 | NeDO 공개 설정의 HOOD 7종·ContourCraft 8종에 두 점 들어 올리기와 옆으로 이동하며 돌리기를 각각 적용 |
| 전체 학습 | **58** | **41,188프레임**, 300 Hz NeDO 10회 교사 궤적 |
| 체크포인트 선택 | 7 | 절차 접기 3개, 공개 시트 접기 4개 |
| 최종 성능 평가 | 8 | 보류 절차 조작 3개, 공개 접기 2개, MuJoCo 손끝 재생 3개 |

- 학습 항목은 초기형상, 삼각형 연결 관계, 시간별 위치, 고정점 및 그립 목표, 시간과 조작 단계를 사용한다. 자기접촉 손실에는 학습 분할의 정점–면·변–변 근접 후보를 추가로 읽는다. 후보는 기존 궤적 내 표본이다.
- `vto-dress`는 학습의 `hood-dress`와 원본 토폴로지가 같아 미학습 의복 검증에서 제외했다. 양팔 최종 평가는 사각 천 두 번 접기, 티셔츠 두 번 접기, 스커트 들기·정지를 포함한다. [자산 출처와 포함 조건](nedo15-mixed-dataset.md) · [보류 결과](nedo-v0.13-five-updates.md)
- 두 단계에서 사용한 로컬 매니페스트는 `outputs/nedo-endtoend/nedo15-mixed/dataset.json`이다. SHA-256은 `8d8d4e43a313f7437f1980162139a054cb0ec8a786db23a897eee0cfa0fafb05`다. 매니페스트의 `train_episodes`와 `validation_episodes`에 각 에피소드 이름을 기록한다.

## 모델 아키텍처

| 항목 | LiNE v0.13 |
| --- | --- |
| 노드 입력 | 현재 물리 에너지 gradient, 직전 gradient, 직전 정점 변위의 XYZ를 정규화한 9채널. 고정 정점의 입력은 마스킹 |
| 인코더 | `Linear(9, 48) → SiLU → Linear(48, 48)` |
| 메시 블록 | 깊이 1, LayerNorm, 메시 엣지 이웃 평균과 선형 투영, 잔차 연결, `48 → 192 → 48` GELU MLP |
| 출력 | LayerNorm 이후 정점별 XYZ 방향 헤드와 전체 노드 평균을 입력받는 XYZ 로그 스텝 크기 헤드 |
| 스텝 예산 | 동일한 29,142개 파라미터로 물리 스텝당 5회. 교사 NeDO는 폭 96, 113,574개, 10회 |
| 물리 설정 | `dt=1/300 s`, 감쇠율 4.0, 천 접촉 반경 3 mm, 관성 초기화 혼합 0.95, 업데이트 스케일 0.1–1.5 mm |

- 직전 gradient, 직전 변위, 로그 스텝 크기를 다음 반복에 넘긴다. 그립·고정점은 지정된 경계 조건으로 적용한다. 추론의 접촉 탐색과 에너지 gradient는 유지하며 DAT, XPBD, 폴백 호출은 0회다. [LiNE 솔버 래퍼](../scripts/nedo_compact.py) · [NeDO 그래프 네트워크](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/nedo/nn/network.py)

## 학습 단계와 하이퍼파라미터

| 항목 | 1단계 · 궤적 증류 | 2단계 · 물리 손실 미세조정 |
| --- | --- | --- |
| 초기 가중치 | `settling-stability/candidate.pt` | 1단계에서 선택한 `student.pt` |
| 실행 / 선택 epoch | 12 / 9 | 4 / 3 |
| 시드 | 95 | 121 |
| 옵티마이저 | AdamW | Muon `match_rms_adamw` + AdamW |
| 코사인 학습률 | `2e-5 → 2e-6` | `1e-4 → 1e-7` |
| Weight decay | 0 | `1e-6` |
| gradient 누적 | 1개 윈도 / 업데이트 | 8개 윈도 / 업데이트, 마지막 2개 |
| 업데이트 / epoch | 58 | 8 |
| 롤아웃 길이 | 8·12·16 스텝을 각각 4 epoch | 8·12·16 스텝을 각각 1·1·2 epoch |
| 증분 포텐셜 가중치 | 0 | 0.08 |

- 에피소드 순서를 매 epoch 섞고 각 에피소드에서 시작·조작·정착 구간에 따라 윈도 하나를 뽑는다. 첫 3분의 1 이후에는 윈도 직전에 최대 8스텝을 LiNE로 전개해 상태를 초기화한다. 두 단계 모두 gradient norm 상한은 0.5다. PyTorch 스레드는 1개, float32 matmul 정밀도 설정은 `high`를 사용했다.
- 1단계는 [정착 안정화 학습](../scripts/train_nedo_settling.py)에서 선택한 `candidate.pt`를 이어서 학습했다. 이 초기 체크포인트의 SHA-256은 `a497f01f4309c0fc6bd10f563049671ee5e882630a6a95f43b1a23035c21da50`이다.
- 증류 손실은 자유 정점 위치 1.0, 변 길이 0.65, 상위 2% 과신장 2.0, 가속도 0.35로 구성한다. 12스텝부터 근접 후보의 간격 손실을, 16스텝부터 구간별 고주파 떨림 손실(기본 가중치 0.65)과 장면별 지지면 침범 손실(0.3)을 더한다. 2단계에서는 5개 내부 제안 각각에 증분 포텐셜의 정규화한 물리 gradient를 역전파하고 최종 출력층을 제외한 2차원 행렬에 Muon을 적용한다. 나머지 파라미터는 AdamW로 학습한다. [롤아웃·손실 코드](../scripts/train_nedo_startup.py) · [정착 손실 코드](../scripts/train_nedo_settling.py)

## 체크포인트 선택과 코드 위치

- 각 단계는 3 epoch마다 그리고 마지막 epoch에 검증한다. 점수는 에피소드별 위험 경로 비율의 평균에 위치 RMSE 및 정착 떨림 초과분을 가중해 더한다. 허용 비율과 가중치는 각각 RMSE `1.05`, `0.35`, 정착 떨림 `1.10`, `0.08`이다.
- 두 단계의 최우수 후보를 1단계 시작 체크포인트 기준으로 다시 채점했다. 증류 9 epoch는 `0.06008731072022211`, 물리 손실 3 epoch는 `0.0598708605037719`로, 점수가 낮은 후자를 채택했다. 채택 `selected.pt`의 SHA-256은 `425990c3e23a763cc0695391159003f8005d65534d073dbb4219272700117fc1`이다.
- [학습 파이프라인](../scripts/train_line.py)은 증류 → 물리 손실 미세조정 → 공통 기준으로 최종 선택을 연결한다. [단계별 학습기](../scripts/train_nedo_five.py)는 데이터 로드, 구간 샘플링, 옵티마이저, 검증을 담당한다. 각 단계의 `training.json`과 최종 `selection.json`에 선택 근거를 남긴다.
- [통합 데이터 빌더](../scripts/build_nedo15_dataset.py)는 데이터 분할을, [보류 평가 코드](../scripts/benchmark_nedo_mixed.py)는 체크포인트 선택 이후의 속도·IPC 검사를 담당한다. 원본 자산과 체크포인트는 로컬 `nedo/`와 `outputs/`에 있고, 저장소에는 [평가 지표](benchmarks/nedo-v0.13-five-metrics.json)가 있다.
