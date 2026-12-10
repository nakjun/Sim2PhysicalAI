# Sim2PhysicalAI

**LiNE: A Lightweight Neural Optimizer for Cloth Simulation in Robotic Manipulation**

LiNE는 로봇이 천을 집고, 들어 올리고, 접을 때 천의 변형과 접촉을 시뮬레이션한다. 최신 검증 모델 **v0.14C**는 무증류로 학습한 경량 GNN을 물리 스텝당 **5회** 실행한다.

[학습 설정](docs/line-training.md) · [통합 계측 데이터](docs/benchmarks/line-v0.14c-current.json) · [상세 릴리즈 노트](docs/releases.md) · [NeDO 원본](https://github.com/zhojyu/nedo)

![Panda 한 팔로 작업대의 티셔츠 목둘레를 15 cm 들어 올리고 4.5 cm 당기는 NeDO와 LiNE 비교](docs/assets/v0.14c-tshirt-neck-lift.gif)

## 정량 평가 · LiNE v0.14C

- **모델 크기** — LiNE **29,142개** 파라미터, NeDO **113,574개**. 파라미터 수는 **74.3% 감소**했다. 폭 48, 깊이 1인 GNN을 사용한다. [체크포인트와 아키텍처](docs/line-training.md)
- **속도** — 보류 9개 장면 모두 NeDO 10회 + DAT 대비 스텝 p95가 **41.9–62.5% 낮았다**. LiNE는 계산 시간 1초당 시뮬레이션 **0.34–0.50초**를 처리했다.
- **교차** — 깃발 비대칭 접기, 한 점 매달기, 티셔츠 목둘레 당기기의 **3/9개** 장면에서 저장 자세·경로와 LiNE 초기화·내부 업데이트의 교차가 0건이었다. 스커트는 로봇–천 교차가, 양팔 접기는 자기교차와 로봇–천 교차가 남았다.

### 속도와 교차 경로

![NeDO 10회와 LiNE 5회의 보류 9개 장면별 물리 스텝 지연시간 p95 꺾은선 그래프](docs/assets/v0.14c-step-p95.png)

![NeDO와 LiNE의 보류 장면별 IPC 위험 경로 비율 꺾은선 그래프](docs/assets/v0.14c-unsafe-paths.png)

| 장면 | 정점 | 스텝 p95 (ms) NeDO → LiNE | 경로 무관통률 NeDO → LiNE | LiNE 위험 경로 자기 / 로봇 / 작업대 | 재생 |
| --- | ---: | ---: | ---: | ---: | --- |
| 대각선 접기·밀기 | 289 | 30.49 → 11.42 | 100% → 46.7% | 296 / — / — | [GIF](docs/assets/v0.14c-suite-diagonal_slide.gif) |
| 두 점 시차 비틀기 | 625 | 34.66 → 13.62 | 100% → 62.7% | 207 / — / — | [GIF](docs/assets/v0.14c-suite-delayed_twist.gif) |
| 펼쳤다 다시 접기 | 441 | 31.09 → 12.51 | 100% → 36.2% | 354 / — / — | [GIF](docs/assets/v0.14c-suite-reopen_refold.gif) |
| 깃발 교차축 접기 | 723 | 33.46 → 12.79 | 100% → 80.2% | 141 / — / — | [GIF](docs/assets/v0.14c-suite-diffcloth-flag-cross.gif) |
| 깃발 비대칭 접기 | 949 | 31.45 → 13.53 | 100% → **100%** | 0 / — / — | [GIF](docs/assets/v0.14c-suite-diffcloth-flag-offset.gif) |
| 한 점 매달기 | 625 | 29.06 → 15.72 | 100% → **100%** | 0 / 0 / — | [GIF](docs/assets/v0.14c-stability-robot-dangle.gif) |
| 스커트 들기·정지 | 735 | 34.31 → 17.97 | 10.2% → 12.5% | 0 / 1,050 / — | [GIF](docs/assets/v0.14c-suite-robot-skirt.gif) |
| 양팔 사각 천 접기 | 1,089 | 29.41 → 17.07 | 22.0% → 0.0% | 1,140 / 1,347 / — | [GIF](docs/assets/v0.14c-stability-robot-square.gif) |
| 티셔츠 목둘레 들기·당기기 | 750 | 24.93 → 12.74 | 100% → **100%** | 0 / 0 / 0 | [GIF](docs/assets/v0.14c-tshirt-neck-lift.gif) |

- RTX 3070 Laptop GPU, 300 Hz 물리 스텝, 동일 메시·그립·공통 충돌체 기준이다. 접촉 탐색·모델 추론·상태 확정을 포함한 3회 계측의 p95 중앙값을 썼다. 교차와 영상은 별도 재생에서 검사했다.
- IPC 경로 간격은 0 mm다. 경로 무관통률은 해당 장면에서 검사한 자기·로봇·작업대 위험 경로의 합집합으로 구하고, 재생 중 가장 낮은 값을 썼다. 분류별 건수는 각 항목의 재생 최대값이다. 작업대 전체 경로 CCD는 티셔츠 목둘레 장면에 적용했다. [재생별 건수·분모·내부 업데이트](docs/benchmarks/line-v0.14c-current.json)

### 움직임과 떨림

| 장면 | 전체 계산 시간 (s) NeDO → LiNE | LiNE 자유 정점 RMSE (mm) 전체 / 최종 | 정착 변위 RMS (μm) NeDO → LiNE |
| --- | ---: | ---: | ---: |
| 대각선 접기·밀기 | 10.21 → 3.69 | 44.33 / 65.56 | 13.32 → 1.09 |
| 두 점 시차 비틀기 | 10.74 → 4.17 | 5.58 / 6.15 | 15.56 → 0.81 |
| 펼쳤다 다시 접기 | 11.06 → 3.94 | 31.94 / 36.13 | 110.60 → 19.85 |
| 깃발 교차축 접기 | 14.32 → 5.27 | 0.87 / 0.91 | 10.10 → 10.74 |
| 깃발 비대칭 접기 | 14.22 → 5.94 | 0.86 / 0.09 | 9.18 → 7.99 |
| 한 점 매달기 | 17.16 → 9.23 | 15.97 / 6.85 | 0.90 → 1.65 |
| 스커트 들기·정지 | 23.78 → 11.38 | 32.78 / 36.36 | 70.67 → 57.23 |
| 양팔 사각 천 접기 | 32.75 → 17.76 | 16.87 / 24.31 | 1,486.31 → 851.66 |
| 티셔츠 목둘레 들기·당기기 | 15.19 → 7.53 | 21.86 / 20.66 | 3.38 → 6.91 |

- 자유 정점 RMSE는 같은 시각 NeDO 대비이며, 정착 RMS는 20 Hz 고역통과 변위다. 양팔 사각 천의 최종 네 겹은 LiNE **39–42/49**, NeDO **47–49/49** 지점에서 확인했다. 이 장면의 최대 그립 오차는 **NeDO 2.354 mm → LiNE 0.004 mm**, LiNE의 상판 기준면 아래 정점이 생긴 자세는 첫 재생에서 **119개**였다. [사각 접기 반복 평가](docs/line-v0.14c-stability.md#보류-장면-nedo-비교)
- 한 점 매달기는 표준 세 재생에서 LiNE의 최종 위치·방향 최대 편차가 **7.28 mm·2.83°**였고, 별도 프로세스의 재생 하나에서 **103.27 mm·110.18°** 차이가 났다. 깃발 교차축 접기는 일반 재생에서 자기교차 0건, 내부 기록 재생에서 위험 경로 141개였다. [전체 재평가와 실패 분석](docs/line-v0.14c-full-suite.md)
- 스커트 밑단 상승은 **NeDO 188.0 mm / LiNE 184.1 mm**였다. 티셔츠 목둘레는 양쪽 솔버에서 **150.0 mm 상승 / 45.1 mm 당김**을 재현했고, 그립 최대 오차는 각각 **0.003 mm**였다. [티셔츠 동작과 작업대 검사](docs/line-v0.14c-tshirt-neck-lift.md)

<details>
<summary>사각 천 접기, 스커트 들기, 한 점 매달기 GIF</summary>

![두 팔로 사각 천을 접는 NeDO와 LiNE 비교](docs/assets/v0.14c-stability-robot-square.gif)

![양손으로 스커트를 들어 올리고 멈추는 NeDO와 LiNE 비교](docs/assets/v0.14c-suite-robot-skirt.gif)

![한 팔로 천 한 점을 들어 올리는 NeDO와 LiNE의 반복 재생](docs/assets/v0.14c-stability-robot-dangle.gif)

</details>

## 코드 구성

- **데이터셋** — [로봇 조작 생성](scripts/build_line_v014c_robot.py) · [메시·초기 교차 검사](scripts/prepare_line_v014c_stability.py) · [NeDO 공개 의복 통합](scripts/build_nedo15_dataset.py)
- **학습** — [무증류 안정화·체크포인트 선택](scripts/train_line_v014c_stability.py) · [물리·접촉 손실](scripts/train_line_v014c.py) · [공유 모델 5회 추론](scripts/nedo_compact.py)
- **성능 평가** — [속도·떨림·IPC 평가](scripts/benchmark_nedo_mixed.py) · [README 지표·그래프 집계](scripts/report_line_v014c.py) · [학습 대시보드](dashboard/server.py)
- **로봇팔 연동** — MuJoCo의 손끝과 충돌 형상을 천에 전달한다. [티셔츠 목둘레](scripts/run_nedo_robot_tshirt_lift.py) · [스커트](scripts/run_nedo_robot_skirt.py) · [충돌체와 독립 CCD](scripts/robot_cloth_contact.py)

## 개발 환경과 원본

- GPU 학습·추론은 Windows WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8, PyTorch 2.14.1+cu126, Triton 3.8.0, Warp 1.18.0+cu12에서 검증했다. [하드웨어·라이브러리 전체](docs/line-training.md#환경과-라이브러리)
- 독립 CCD는 IPC Toolkit 1.6.1을 사용한다. 로봇 재생과 렌더링은 Windows Python 3.13.12, MuJoCo 3.3.7, PyVista 0.47.1·VTK 9.6.0, FFmpeg 7.0.1을 사용한다.
- NeDO 물리 연산은 `df8f894`, 학습 방식은 `5f9e94f`를 참조했다. [NeDO 원본 저장소](https://github.com/zhojyu/nedo) · [공개 학습 코드](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4) · [NeDO Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)
- Franka Panda 모델은 MuJoCo Menagerie 자산을 사용한다. [Panda Apache License 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE) · [XPBD 연구](docs/xpbd-readme.md)
