# Sim2PhysicalAI

천 시뮬레이션에서 양팔 로봇 조작까지. 현재 비교는 NeDO 10회와 경량 **Ours 5회**를 사용하며, 두 모델 모두 네이티브 DAT를 적용한다.

[상세 릴리즈 노트](docs/releases.md) · [v0.10 속도·떨림 리포트](docs/nedo-v0.10-benchmark.md) · [NeDO 원본 저장소](https://github.com/zhojyu/nedo)

## 현재 모델 · v0.10

### 사각 천 접기

![사각 천을 두 번 접는 NeDO와 Ours 비교 GIF](docs/assets/nedo-v0.10-robot-fold.gif)

### 티셔츠 네 등분 접기

![앞판과 뒷판이 연결된 티셔츠를 두 번 접는 NeDO와 Ours 비교 GIF](docs/assets/nedo-v0.10-robot-tshirt-fold.gif)

- 팔 A가 반으로 접고 팔 B가 첫 주름과 직각으로 한 번 더 접는다. 앞판·뒷판·소매가 연결된 3D 티셔츠 메시를 단순화하고 납작하게 눕혔다. 네 구역이 겹치는 몸통의 기준점에서는 앞뒤 면을 합쳐 여덟 겹이다. [VTO 원본 티셔츠](https://github.com/isantesteban/vto-dataset/blob/2386902f7686599f01c31dbdd8377a8cfe4e04ca/tshirt/tshirt.obj)
- 파랑과 주황을 선명하게 표현하고 메시 선을 숨겼다. 천 표면에는 NeDO의 낮은 반사 Phong 셰이딩을 사용했다. [NeDO 원본 렌더러](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/render.py)

### 양팔 테스트 결과

- 두 영상 모두 동일 물리 시각 비교와 동일 솔버 누적 시간 비교를 보여준다. 각 장면에서 두 모델은 같은 6.00초 MuJoCo 손끝 궤적과 가상 가이드를 사용한다. 스텝 지연은 RTX 3070 Laptop GPU에서 3회 계측한 중앙값이다.

| 지표 | 사각 천 · NeDO 10회 | 사각 천 · Ours 5회 | 티셔츠 · NeDO 10회 | 티셔츠 · Ours 5회 |
| --- | ---: | ---: | ---: | ---: |
| 모델 파라미터 | 113,574 | **29,142** | 113,574 | **29,142** |
| 메시 정점 | 1,089 | 1,089 | 1,359 | 1,359 |
| 스텝 p50 / p95 (ms) | 12.91 / 25.03 | 7.75 / **13.42** | 12.20 / 20.86 | 7.32 / **13.07** |
| 6초 시뮬레이션 솔버 시간 (s) | 25.94 | **15.13** | 23.86 | **14.33** |
| Ours가 6초에 도달할 때 각 모델의 물리 시각 (s) | 3.55 | 6.00 | 3.57 | 6.00 |
| 최종 적층 기준점 일치 | 49/49 | 49/49 | 23/24 | 20/24 |
| IPC 자기교차 포즈 / 프레임 경로 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| IPC 교차가 검출된 솔버 내부 채택 경로 | — | — | 0 / 19,800 | 0 / 10,800 |
| 테이블 상판 침범 프레임 | 0 | 0 | 0 | 147 |
| 자유 정점 떨림 RMS (초기 / 조작 / 정착, mm) | 0.0709 / 0.0379 / 0.0039 | 0.0610 / 0.0449 / 0.1053 | 0.1696 / 0.0674 / 0.0665 | 0.0775 / 0.0657 / 0.0435 |

- 최종 적층 기준은 사각 천 네 겹, 티셔츠 몸통 여덟 겹이다. IPC·적층·떨림은 각 모델의 저장 궤적 1회에서 측정했다. 테이블 상판 침범은 상판 수평 범위 안에서 천 정점이 상판보다 0.01 mm 넘게 아래로 내려간 프레임을 뜻한다.
- 티셔츠에서 Ours는 전체 솔버 시간을 39.9%, 스텝 p95를 37.3% 줄였다. 최종 적층 일치는 NeDO보다 3개 적었고, 상판 아래로 가장 깊게 내려간 정점은 10.09 mm를 기록했다. [티셔츠 계측 원자료](docs/benchmarks/nedo-v0.10-robot-tshirt-metrics.json)
- 별도 보류 조작 5종에서 Ours의 스텝 p95는 NeDO 10회 대비 24.0–43.9% 낮았다. [구간별 계측 리포트](docs/nedo-v0.10-benchmark.md)

## 코드 구성

- **데이터셋** — [다중 해상도 천 접기](scripts/run_nedo_multires.py) · [공개 의복 두 번 접기](scripts/build_public_double_folds.py) · [자기충돌 사례 수집](scripts/build_cloth_collision_probes.py)
- **지식 증류** — [NeDO 반복 증류](scripts/distill_nedo_optimizer.py) · [5회 롤아웃 학습](scripts/train_nedo_startup.py) · [경량 실행기](scripts/nedo_compact.py)
- **성능 평가** — [속도·떨림 계측](scripts/benchmark_nedo_speed_jitter.py) · [양팔 동일 조건 비교](scripts/benchmark_nedo_robot_compact.py) · [IPC 자기교차 검사](scripts/check_nedo_fold.py)
- **로봇팔 연동** — [사각 천 작업 셀](scripts/run_nedo_robot_four_layer.py) · [VTO 티셔츠 작업 셀](scripts/run_nedo_robot_tshirt.py) · [비교 GIF 렌더링](scripts/render_nedo_robot_compact.py). MuJoCo 손끝 위치를 천의 경계 조건에 전달한다.

## 개발 환경과 원본

- GPU 학습·추론은 Windows WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0, Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1에서 검증했다.
- IPC Toolkit 1.6.1로 독립 CCD를 수행한다. 로봇과 시각화에는 Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1 / VTK 9.6.0, NumPy 2.4.2, SciPy 1.17.1, Pillow 10.4.0, FFmpeg 7.0.1을 사용했다. 의복 전처리에는 Trimesh와 fast-simplification을 사용한다.
- NeDO는 외부 의존성이며 기준 커밋은 `df8f8945dabcc45cb35e5b664cddb71f00b40c61`이다. 원본 소스·체크포인트와 의복 원본은 로컬에 둔다. [NeDO 원본 저장소](https://github.com/zhojyu/nedo) · [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)
- Franka Panda는 MuJoCo Menagerie의 [Apache License 2.0 자산](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE)을 사용한다. 기존 XPBD 연구는 [별도 문서](docs/xpbd-readme.md)에 있다.
