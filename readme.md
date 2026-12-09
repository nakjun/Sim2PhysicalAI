# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

LiNE는 로봇 조작에서 천의 변형과 접촉을 시뮬레이션한다. **v0.13**은 물리 스텝마다 같은 신경망을 5회 실행해 천의 다음 상태를 확정한다. 추론 중 DAT, XPBD, 폴백 호출은 0회다.

[학습 설정](docs/line-training.md) · [v0.13 평가 리포트](docs/nedo-v0.13-five-updates.md) · [상세 릴리즈 노트](docs/releases.md) · [NeDO 원본 저장소](https://github.com/zhojyu/nedo)

## 현재 모델 · LiNE v0.13

- NeDO 교사 궤적 58개, 41,188프레임으로 학습했다. 증류 12 epoch와 물리 손실 학습 4 epoch를 수행했고, 검증 결과로 증류 9 epoch에 물리 손실 3 epoch를 더한 체크포인트를 선택했다. [통합 학습셋](docs/nedo15-mixed-dataset.md)
- **29,142개 파라미터**를 5회 업데이트에서 공유한다. NeDO 10회 모델의 113,574개보다 74.3% 적다.
- 다섯 솔버 비교의 7개 조건에서 프레임 p95가 NeDO 10회보다 **26.8–63.4% 낮았다**. LiNE의 표본 위험 경로가 0건인 조건은 **3/7**이었다. [비교 프로토콜](docs/cloth-benchmark.md)

### 다섯 솔버 비교

![MSS, XPBD, VBD, NeDO, LiNE의 출력 프레임 지연시간 p95. 사각 천 해상도 5종, 티셔츠 접기, 스커트 들기.](docs/assets/five-solvers-frame-latency.png)

*RTX 3070 Laptop GPU에서 300 Hz 물리 스텝 5개를 60 Hz 출력 프레임으로 묶었다. 각 점은 세 재생에서 얻은 프레임 p95의 중앙값이다.*

![MSS, XPBD, VBD, NeDO, LiNE의 IPC 위험 프레임 경로 표본 수. 각 장면에서 검사한 전체 경로 수를 축 아래에 표시했다.](docs/assets/five-solvers-unsafe-frame-paths.png)

*별도 재생에서 15번째 저장 포즈마다 직전 프레임과 이어지는 경로를 0 mm 기준 IPC로 검사했다. 세로축은 0건을 포함하는 `log10(1 + 경로 수)` 간격이다.* [다섯 솔버 계측 CSV](docs/benchmarks/line-v0.13-five-solvers.csv)

<details>
<summary>조건별 프레임 p95 (ms) / 위험 경로 수</summary>

| 조건 | 경로 표본 수 | MSS | XPBD | VBD | NeDO | LiNE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 사각 천 441정점 | 37 | 16.50 / 25 | 35.66 / 25 | 25.87 / 7 | 95.54 / 0 | 38.96 / 0 |
| 사각 천 1,681정점 | 37 | 52.72 / 25 | 92.88 / 25 | 38.12 / 6 | 145.98 / 0 | 54.99 / 0 |
| 사각 천 3,721정점 | 37 | 80.54 / 26 | 164.04 / 26 | 39.05 / 9 | 148.43 / 0 | 60.93 / 24 |
| 사각 천 6,561정점 | 37 | 128.74 / 28 | 189.92 / 27 | 41.78 / 3 | 138.49 / 0 | 84.87 / 18 |
| 사각 천 10,201정점 | 37 | 160.43 / 27 | 241.21 / 26 | 54.48 / 2 | 207.02 / 0 | 151.59 / 16 |
| 티셔츠 두 번 접기 | 120 | 166.03 / 120 | 269.37 / 120 | 55.82 / 120 | 125.55 / 0 | 61.59 / 77 |
| 스커트 들기·정지 | 80 | 62.32 / 7 | 112.78 / 15 | 67.04 / 68 | 169.35 / 0 | 62.05 / 0 |

</details>

### 사각 천 접기

![사각 천을 두 번 접는 NeDO 10회와 v0.13 Student 5회 비교 GIF](docs/assets/v0.13-robot-square.gif)

### 티셔츠 네 등분 접기

![티셔츠를 두 번 접는 NeDO 10회와 v0.13 Student 5회 비교 GIF](docs/assets/v0.13-robot-tshirt.gif)

### 스커트 들어 올리기·정지

![스커트를 들어 올리고 정지하는 NeDO 10회와 v0.13 Student 5회 비교 GIF](docs/assets/v0.13-robot-skirt.gif)

영상은 같은 물리 시각과 같은 누적 계산 시간에서 두 모델을 비교한다.

## 코드 구성

- **데이터셋** — [NeDO 의복 15종과 조작 데이터 통합](scripts/build_nedo15_dataset.py) · [공개 의복 두 번 접기](scripts/build_public_double_folds.py) · [자기충돌 사례 수집](scripts/build_cloth_collision_probes.py)
- **지식 증류** — [증류·물리 손실 학습·체크포인트 선택](scripts/train_line.py) · [5회 고정 추론](scripts/nedo_compact.py)
- **성능 평가** — [속도·떨림·IPC 평가](scripts/benchmark_nedo_mixed.py) · [다섯 솔버 비교 프로토콜](docs/cloth-benchmark.md) · [학습 대시보드](dashboard/server.py)
- **로봇팔 연동** — MuJoCo 손끝 위치를 천의 경계 조건에 전달한다. [사각 천](scripts/run_nedo_robot_four_layer.py) · [VTO 티셔츠](scripts/run_nedo_robot_tshirt.py) · [스커트](scripts/run_nedo_robot_skirt.py) · [비교 GIF 렌더링](scripts/render_nedo_robot_compact.py)

## 개발 환경과 원본

- GPU 학습·추론은 Windows WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0, Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1에서 검증했다.
- IPC Toolkit 1.6.1로 독립 CCD를 수행한다. 로봇과 시각화에는 Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1 / VTK 9.6.0, NumPy 2.4.2, SciPy 1.17.1, Pillow 10.4.0, FFmpeg 7.0.1을 사용했다. 의복 전처리에는 Trimesh와 fast-simplification을 사용한다.
- NeDO 물리 연산은 `df8f894`, 학습 방식은 공개 학습 코드 `5f9e94f`를 참조했다. 체크포인트와 의복 원본은 로컬에 둔다. [NeDO 원본 저장소](https://github.com/zhojyu/nedo) · [NeDO 학습 코드](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4) · [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)
- Franka Panda는 MuJoCo Menagerie의 [Apache License 2.0 자산](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE)을 사용한다. 기존 XPBD 연구는 [별도 문서](docs/xpbd-readme.md)에 있다.
