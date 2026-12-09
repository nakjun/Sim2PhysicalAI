# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

LiNE는 로봇 조작에서 천의 변형과 접촉을 시뮬레이션한다. **v0.13**은 물리 스텝마다 같은 신경망을 5회 실행해 천의 다음 상태를 확정한다. 추론 중 DAT, XPBD, 폴백 호출은 0회다.

[학습 설정](docs/line-training.md) · [v0.13 평가 리포트](docs/nedo-v0.13-five-updates.md) · [상세 릴리즈 노트](docs/releases.md) · [NeDO 원본 저장소](https://github.com/zhojyu/nedo)

## 현재 모델 · LiNE v0.13

- NeDO 교사 궤적 58개, 41,188프레임으로 학습했다. 증류 12 epoch와 물리 손실 학습 4 epoch를 수행했고, 검증 결과로 증류 9 epoch에 물리 손실 3 epoch를 더한 체크포인트를 선택했다. [통합 학습셋](docs/nedo15-mixed-dataset.md)
- **29,142개 파라미터**를 5회 업데이트에서 공유한다. NeDO 10회 모델의 113,574개보다 74.3% 적다.
- 공통 환경에서 LiNE의 프레임 p95는 NeDO 5회보다 **6/7개 조건에서 11.3–45.2% 낮았고**, 10,201정점에서는 26.3% 높았다. IPC 위험 표본이 0건인 조건은 LiNE 3/7, 통합 VBD 6/7, NeDO 7/7이었다. [비교 프로토콜](docs/cloth-benchmark.md)

### 다섯 솔버 비교

![MSS, XPBD, 통합 VBD, NeDO, LiNE의 출력 프레임 p95. 사각 천 해상도 5종, 티셔츠 접기, 스커트 들기.](docs/assets/shared-contact-frame-latency.png)

*다섯 방법을 같은 RTX 3070 Laptop GPU와 Warp 1.19 런타임에서 계측했다. VBD와 NeDO는 NeDO의 접촉 탐색과 DAT를 공유한다. 각 점은 60 Hz 출력 프레임 p95를 세 번 계측한 중앙값이다.*

![다섯 솔버의 IPC 위험 경로 표본 수. 검사한 전체 경로 수는 장면 이름 아래에 표시했다.](docs/assets/shared-contact-unsafe-frame-paths.png)

*별도 재생에서 15번째 저장 포즈마다 직전 프레임과 이어지는 경로를 0 mm 기준 IPC로 검사했다. 세로축은 0건을 포함하는 `log10(1 + 경로 수)` 간격이다.* [다섯 솔버 계측 CSV](docs/benchmarks/line-v0.13-shared-five-solvers.csv)

<details>
<summary>조건별 프레임 p95 (ms) / 위험 경로 수</summary>

| 조건 | 경로 표본 수 | MSS | XPBD | VBD 5 + DAT | NeDO 5 + DAT | LiNE 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 사각 천 441정점 | 37 | 17.69 / 25 | 33.29 / 25 | 84.60 / 0 | 79.56 / 0 | 60.81 / 0 |
| 사각 천 1,681정점 | 37 | 43.88 / 25 | 94.10 / 25 | 99.38 / 0 | 86.81 / 0 | 68.75 / 0 |
| 사각 천 3,721정점 | 37 | 79.09 / 26 | 132.82 / 26 | 101.52 / 0 | 78.72 / 0 | 65.91 / 24 |
| 사각 천 6,561정점 | 37 | 103.29 / 27 | 181.84 / 27 | 217.26 / 0 | 104.75 / 0 | 92.95 / 8 |
| 사각 천 10,201정점 | 37 | 123.68 / 27 | 228.20 / 27 | 559.68 / 0 | 137.90 / 0 | 174.22 / 15 |
| 티셔츠 두 번 접기 | 120 | 137.65 / 120 | 293.15 / 120 | 154.82 / 1 | 91.29 / 0 | 53.71 / 77 |
| 스커트 들기·정지 | 80 | 63.55 / 7 | 127.54 / 7 | 131.35 / 0 | 92.83 / 0 | 50.88 / 0 |

</details>

### 다섯 솔버 동시 재생

각 GIF에서 **MSS → XPBD → VBD + DAT → NeDO + DAT → LiNE** 순으로 재생한다. 전반부는 동일한 시뮬레이션 시각의 천 모양을, 후반부는 동일한 누적 솔버 계산 시간에서 각 방법이 얼마나 진행했는지를 보여준다.

#### 사각 천 접기

![두 로봇팔이 사각 천을 두 번 접는 다섯 솔버 동시 재생](docs/assets/v0.13-five-solvers-robot-square.gif)

#### 티셔츠 네 등분 접기

![두 로봇팔이 티셔츠를 접는 다섯 솔버 동시 재생](docs/assets/v0.13-five-solvers-robot-tshirt.gif)

#### 스커트 들어 올리기·정지

![두 로봇팔이 스커트를 들어 올리고 멈추는 다섯 솔버 동시 재생](docs/assets/v0.13-five-solvers-robot-skirt.gif)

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
