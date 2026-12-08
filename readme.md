# Sim2PhysicalAI

**천 시뮬레이션에서 양팔 로봇 조작까지.**

![MuJoCo 양팔 로봇의 천 조작 데모. 왼쪽은 NeDO GT, 오른쪽은 Student 예측.](docs/assets/sim2physicalai-demo.gif)

- NeDO 지식 증류와 양팔 로봇 시뮬레이션을 연결한 천 조작 연구 프로젝트다. 현재 목표는 단일 모델이 물리 스텝마다 다음 천 상태를 직접 예측해 NeDO 대비 p95를 20% 줄이고, 자기교차 없이 조작을 완료하는 것이다.
- 상단의 **혼합 모델 양팔 데모**는 1,089정점에서 스텝 p95 33.8% 감소와 자기교차 0건을 기록했다.
- 기존 XPBD 프로젝트 설명은 [QoS-Aware CUDA XPBD 문서](docs/xpbd-readme.md)에 있다.

## 릴리즈 노트

- **v0.4 · 자기충돌 단계 학습** — 기본 천 변형, 비인접 접촉, 인접 엣지 접촉, 롤아웃 재학습 순으로 체크포인트를 이어간다. 같은 검증용 위험 변위 629개 중 교차 경로가 553개에서 169개로 줄었다.
- **v0.3 · 보정 없는 Student** — 추론을 스텝당 네트워크 1회로 줄였다. 33×33 순차 접기에서 네 겹을 만들고 스텝 p95 10.24 ms를 기록했으며, 709개 프레임에서 자기교차가 검출됐다.
- **v0.2 · 양팔 순차 네 겹 접기** — 팔 A가 반 접고 놓은 뒤 팔 B가 다른 방향으로 한 번 더 접는다. Student와 NeDO를 함께 사용한 조건에서 측정점 49곳 모두 네 겹, 자기교차 0건을 기록했다.
- **v0.1 · NeDO 증류와 양팔 데모** — 다중 해상도 접기 데이터, 접촉 증류, 스텝 지연·자기충돌·떨림 평가, MuJoCo 양팔 데모를 구축했다.

## 1. 데이터셋 생성

- [천 접기 생성](scripts/run_nedo_multires.py)에서 9×9·13×13·21×21 메시와 다섯 그리퍼 위치로 에피소드 15개를 생성한다. 정점 위치·속도 및 NeDO의 DAT 전후 변위를 기록한다.
- [접촉 라벨 생성](scripts/build_nedo_contact_dataset.py)에서 VT·EE 후보 77,082쌍의 3 mm 접근과 0 mm 교차를 구분한다. 학습·검증·테스트는 에피소드 단위로 분할한다.
- [단일 모델 학습 데이터](scripts/build_nedo_endtoend.py)는 공개 의복 자산과 NeDO 교사 궤적의 출처를 기록한다. 실험에서는 공개 번들의 일부 의복에 합성 그립 명령을 적용한다. NeDO 논문의 AMASS CMU 56개 모션과 의복 15개를 그대로 재현한 학습 세트와는 구성이 다르다. [NeDO 논문](https://zhoujingyu.com/nedo.pdf#page=16) · [HOOD](https://github.com/Dolorousrtur/HOOD) · [ContourCraft](https://github.com/Dolorousrtur/ContourCraft) · [VTO](https://github.com/isantesteban/vto-dataset)

## 2. 지식 증류(KD)

- [접촉 Student](scripts/train_nedo_contact_student.py)는 접촉 후보의 위험도와 NeDO가 DAT로 보정한 변위 축소율을 학습한다.
- [가속 Student](scripts/train_nedo_acceleration.py)는 NeDO 10회 반복의 중간 상태로 종료 MLP를, DAT가 승인한 교사 변위로 초기 변위 GNN을 학습한다. 초기 변위 모델은 Student 제안 1회와 NeDO 5회를 사용한다.
- [단일 모델 Student](scripts/train_nedo_endtoend.py)는 메시의 이웃과 공간상 가까운 비인접 정점을 함께 보고, 여러 스텝을 연속 예측하며 위치·속도·신장·접촉 간격을 학습한다. 추론은 스텝당 모델 1회이며 NeDO 반복, DAT, XPBD를 호출하지 않는다.
- [자기충돌 추가 학습](scripts/train_cloth_collision.py)은 [IPC로 교차를 확인한 VT·EE 접근 사례](scripts/build_cloth_collision_probes.py)와 기존 조작 궤적을 섞어 학습한다. 모델은 가까운 표면의 법선 방향 접근량과 국소 삼각형 압축·엣지 접근을 사용한다. IPC는 데이터 생성과 오프라인 평가에 사용한다.
- 학습은 기본 천 변형 → 비인접 접촉 → 인접 엣지 접촉 → 모델이 만든 롤아웃 상태에서의 재학습 순으로 이어진다. 단계별 체크포인트는 별도로 저장하며, 자기충돌과 조작 오차를 함께 검증한다.
- 같은 학습기는 XPBD로 만든 궤적도 읽을 수 있다. [교사 없는 학습 검증](scripts/train_cloth_physics_smoke.py)은 중력과 작은 경계 변위가 있는 9×9 천에서 물리 손실만으로 가중치를 학습한다.

## 3. 성능 평가

- [가속 벤치마크](scripts/benchmark_nedo_acceleration.py)에서 동일한 조작으로 NeDO 10회와 Student를 비교한다. 타이밍에서 궤적 기록과 오프라인 CCD를 분리하고 스텝 p95, 자기교차, 정점 RMSE를 보고한다.
- [고해상도 케이스](scripts/nedo_dense_cases.py)는 33×33·41×41 메시의 세 점 접기와 비대칭 재접기를 정의한다. [떨림 분석](scripts/analyze_nedo_jitter.py)은 300 Hz 궤적에서 조작 중 고주파 변위와 정지 후 잔류 진동을 비교한다.
- [학습·평가 설계와 합격 기준](docs/nedo-acceleration-design.md)
- [단일 모델 평가](scripts/evaluate_nedo_endtoend.py)는 보류한 천 조작의 전체 롤아웃에 대해 IPC 검사, 그립 추종, 목표 적층 및 스텝 p95를 측정한다.
- [단계별 비교](scripts/report_cloth_training_stages.py)는 같은 보류 위험 변위 629개에서 각 체크포인트의 IPC 경로 검사를 반복하고 전체 롤아웃 결과를 함께 저장한다.

### v0.4 보류 조작 검증

| 조작 | 1단계 기본 | 2단계 비인접 접촉 | 3단계 인접 엣지 | 4단계 롤아웃 | 4단계 / NeDO p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 대각선 접기·밀기 17×17 | 185 | 173 | 6 | 6 | 13.21 / 18.38 ms |
| 두 점 시차 비틀기 25×25 | 234 | 148 | 133 | 133 | 14.91 / 20.81 ms |
| 펼쳤다 다시 접기 21×21 | 0 | 37 | 0 | 0 | 19.25 / 19.79 ms |
| 양팔 네 겹 접기 33×33 | 709 | 681 | 654 | 654 | 15.62 / 28.23 ms |
| 시차 조작·밀기 41×41 | 449 | 449 | 0 | 0 | 14.88 / 20.76 ms |

- 건수는 IPC가 0 mm 기준으로 표시한 위험 프레임 이동 경로다. 같은 로봇 명령에서 4단계 모델은 49개 측정점 모두에서 네 겹을 만들었다.
- 41×41 조작은 교차 경로가 0건이었으나 최종 자유 정점 RMSE가 306.6 mm였다. 양팔 접기에는 654개 위험 경로가 남았다. 전체 조작의 충돌 없는 완수와 p95 20% 단축은 계속 검증한다.

## 4. 로봇팔 연결

- [두 로봇팔 동역학](scripts/run_nedo_robot_demo.py)에서 MuJoCo Franka Panda 두 팔의 역기구학과 관절 제어를 계산해 실제 시뮬레이션 손끝 위치를 저장한다.
- [로봇팔–천 연동](scripts/run_nedo_robot_cloth.py)은 동일한 손끝 위치를 NeDO와 Student의 천 부착점에 전달한다. [3D 데모](scripts/render_nedo_robot_demo.py)는 로봇과 천의 저장된 상태를 함께 재생한다.
- [순차 접기](scripts/run_nedo_robot_four_layer.py)는 팔마다 한 위치를 잡고 접는 33×33 보류 케이스다. [단일 모델 비교 영상](scripts/render_nedo_endtoend.py)은 동일한 시간축과 카메라로 NeDO와 Student를 재생한다.
- 1,089정점 데모는 GT와 Pred에서 자기교차 0건을 기록했다. 천 솔버의 스텝 p95는 30.67 ms에서 20.30 ms로 줄었다.
- MuJoCo 손끝 위치를 천의 경계 조건에 전달하는 단방향 시뮬레이션이다.

## 개발 환경과 라이브러리

- GPU 학습·추론은 Windows의 WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8에서 검증했다. PyTorch 2.14.1+cu126, CUDA 12.6 빌드, Triton 3.8.0, Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1을 사용했다.
- IPC Toolkit 1.6.1로 독립 CCD를 수행한다. Windows 쪽 로봇 시뮬레이션·시각화는 Python 3.13.12, MuJoCo 3.3.7, NumPy 2.4.2, SciPy 1.17.1, PyVista 0.47.1 / VTK 9.6.0, Matplotlib 3.10.8, Pillow 10.4.0, FFmpeg 7.0.1을 사용했다.
- 의존 소스는 로컬 `nedo/`, 체크포인트·데이터·영상 및 로봇 모델 다운로드는 Git 제외 경로에 둔다.
- 공개 의복 메시 전처리에는 Trimesh와 fast-simplification을 사용한다. 단일 Student의 추론에는 PyTorch를 사용한다.

## 원본과 라이선스

- [NeDO 원본 저장소](https://github.com/zhojyu/nedo)를 외부 의존성으로 사용한다. 실험 기준은 `df8f8945dabcc45cb35e5b664cddb71f00b40c61`이며, 원본 코드의 라이선스는 [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)이다. 원본 소스와 체크포인트는 이 저장소의 커밋에서 제외한다.
- Franka Panda 모델은 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)의 [Apache License 2.0 자산](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE)이다.
