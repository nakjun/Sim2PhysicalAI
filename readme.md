# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

LiNE는 로봇 조작에서 천의 변형과 접촉을 시뮬레이션한다. **v0.13**은 물리 스텝마다 같은 신경망을 5회 실행해 천의 다음 상태를 확정한다. 추론 중 DAT, XPBD, 폴백 호출은 0회다.

[학습 설정](docs/line-training.md) · [v0.13 평가 리포트](docs/nedo-v0.13-five-updates.md) · [상세 릴리즈 노트](docs/releases.md) · [NeDO 원본 저장소](https://github.com/zhojyu/nedo)

## 현재 모델 · LiNE v0.13

- NeDO 교사 궤적 58개, 41,188프레임으로 학습했다. 증류 12 epoch와 물리 손실 학습 4 epoch를 수행했고, 검증 결과로 증류 9 epoch에 물리 손실 3 epoch를 더한 체크포인트를 선택했다. [통합 학습셋](docs/nedo15-mixed-dataset.md)
- **29,142개 파라미터**를 5회 업데이트에서 공유한다. NeDO 10회 모델의 113,574개보다 74.3% 적고, 같은 GPU에서 보류 8개 조작의 스텝 p95가 **52.7–64.3% 낮았다**.
- 보류 8개 중 **6개**는 저장 포즈, 프레임 사이 경로, 초기화, 내부 업데이트에서 모두 자기교차 0건을 기록했다. 티셔츠 접기와 깃발 비대칭 접기에는 교차가 남았다.

### 보류 장면 평가

![보류 장면 8개에서 NeDO의 스텝 p95는 21.54–26.55 ms, v0.13은 8.76–10.71 ms였다.](docs/assets/v0.13-step-latency.png)

*같은 메시와 그리퍼 명령으로 RTX 3070 Laptop GPU에서 각 모델을 두 번씩 실행했다. 각 점은 두 실행에서 얻은 스텝 p95의 중앙값이다.*

![IPC 위험 경로 꺾은선 비교. v0.13은 깃발 비대칭 접기에서 1건, 양팔 티셔츠 접기에서 1,150건을 기록했다.](docs/assets/v0.13-unsafe-frame-paths.png)

*별도로 저장한 재생 궤적에서 프레임 사이 위험 경로를 0 mm 기준 IPC로 집계했다. 세로축은 0건을 함께 표시하도록 `log10(1 + 경로 수)` 간격을 사용한다.* [계측 원자료](docs/benchmarks/nedo-v0.13-five-metrics.json)

<details>
<summary>장면별 계측 수치</summary>

| 조작 | NeDO p95 (ms) | v0.13 p95 (ms) | NeDO 교차 포즈 / 위험 경로 | v0.13 교차 포즈 / 위험 경로 |
| --- | ---: | ---: | ---: | ---: |
| 대각선 접기·밀기 | 26.55 | 10.71 | 0 / 0 | 0 / 0 |
| 두 점 시차 비틀기 | 26.42 | 10.50 | 0 / 0 | 0 / 0 |
| 펼쳤다 다시 접기 | 22.40 | 10.49 | 0 / 0 | 0 / 0 |
| 깃발 교차축 접기 | 23.82 | 9.87 | 0 / 0 | 0 / 0 |
| 깃발 비대칭 접기 | 25.33 | 10.09 | 0 / 0 | 0 / 1 |
| 양팔 사각 천 접기 | 22.55 | 10.67 | 0 / 0 | 0 / 0 |
| 양팔 티셔츠 접기 | 21.54 | 9.48 | 0 / 1 | 1,150 / 1,150 |
| 스커트 들기·정지 | 24.51 | 8.76 | 0 / 0 | 0 / 0 |

</details>

- 사각 천의 네 겹 적층은 두 모델 모두 **49/49**였다. 티셔츠는 NeDO **23/24**, v0.13 **22/24**였으며 v0.13에서 상판 침범이 106프레임에 기록됐다.
- 스커트의 정착 떨림 RMS는 NeDO **0.00028 mm**, v0.13 **0.04463 mm**였다. 같은 체크포인트와 명령을 재생했을 때 스커트의 최대 정점 위치 편차는 **234.18 mm**였다.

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
