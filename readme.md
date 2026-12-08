# Sim2PhysicalAI

**천 시뮬레이션에서 양팔 로봇 조작까지.**

![MuJoCo의 양팔 로봇이 천을 조작하는 Sim2PhysicalAI 데모. 왼쪽은 NeDO GT, 오른쪽은 Student 예측.](docs/assets/sim2physicalai-demo.webp)

- NeDO 지식 증류와 양팔 로봇 시뮬레이션을 연결한 천 조작 연구 프로젝트다. 자기충돌 보정을 유지하면서 스텝 지연시간 p95를 20% 줄이는 것이 목표다.
- **양팔 데모 실측** · 1,089정점 · 천 솔버 스텝 p95 33.8% 감소 · 자기교차 0건.
- 기존 XPBD 프로젝트 설명은 [QoS-Aware CUDA XPBD 문서](docs/xpbd-readme.md)에 있다.

## 1. 데이터셋 생성

- [천 접기 생성](scripts/run_nedo_multires.py)에서 9×9·13×13·21×21 메시와 다섯 그리퍼 위치로 에피소드 15개를 생성한다. 정점 위치·속도 및 NeDO의 DAT 전후 변위를 기록한다.
- [접촉 라벨 생성](scripts/build_nedo_contact_dataset.py)에서 VT·EE 후보 77,082쌍의 3 mm 접근과 0 mm 교차를 구분한다. 학습·검증·테스트는 에피소드 단위로 분할한다.

## 2. 지식 증류(KD)

- [접촉 Student](scripts/train_nedo_contact_student.py)는 접촉 후보의 위험도와 NeDO가 DAT로 보정한 변위 축소율을 학습한다.
- [가속 Student](scripts/train_nedo_acceleration.py)는 NeDO 10회 반복의 중간 상태로 종료 MLP를, DAT가 승인한 교사 변위로 초기 변위 GNN을 학습한다. 초기 변위 모델은 Student 제안 1회와 NeDO 5회를 사용한다.

## 3. 성능 평가

- [가속 벤치마크](scripts/benchmark_nedo_acceleration.py)에서 동일한 조작으로 NeDO 10회와 Student를 비교한다. 타이밍에서 궤적 기록과 오프라인 CCD를 분리하고 스텝 p95, 자기교차, 정점 RMSE를 보고한다.
- [고해상도 케이스](scripts/nedo_dense_cases.py)는 33×33·41×41 메시의 세 점 접기와 비대칭 재접기를 정의한다. [떨림 분석](scripts/analyze_nedo_jitter.py)은 300 Hz 궤적에서 조작 중 고주파 변위와 정지 후 잔류 진동을 비교한다.
- [학습·평가 설계와 합격 기준](docs/nedo-acceleration-design.md)

## 4. 로봇팔 연결

- [두 로봇팔 동역학](scripts/run_nedo_robot_demo.py)에서 MuJoCo Franka Panda 두 팔의 역기구학과 관절 제어를 계산해 실제 시뮬레이션 손끝 위치를 저장한다.
- [로봇팔–천 연동](scripts/run_nedo_robot_cloth.py)은 동일한 손끝 위치를 NeDO와 Student의 천 부착점에 전달한다. [3D 데모](scripts/render_nedo_robot_demo.py)는 로봇과 천의 저장된 상태를 함께 재생한다.
- 1,089정점 데모는 GT와 Pred에서 자기교차 0건을 기록했다. 천 솔버의 스텝 p95는 30.67 ms에서 20.30 ms로 줄었다.
- 현재 연동은 MuJoCo에서 NeDO로 손끝 위치를 전달하는 방식이다. 천 반력 피드백과 실물 로봇 검증은 후속 범위다.

## 개발 환경과 라이브러리

- GPU 학습·추론은 Windows의 WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8에서 검증했다. PyTorch 2.14.1+cu126, CUDA 12.6 빌드, Triton 3.8.0, Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1을 사용했다.
- IPC Toolkit 1.6.1로 독립 CCD를 수행한다. Windows 쪽 로봇 시뮬레이션·시각화는 Python 3.13.12, MuJoCo 3.3.7, NumPy 2.4.2, SciPy 1.17.1, PyVista 0.47.1 / VTK 9.6.0, Matplotlib 3.10.8, Pillow 10.4.0, FFmpeg 7.0.1을 사용했다.
- 의존 소스는 로컬 `nedo/`, 체크포인트·데이터·영상 및 로봇 모델 다운로드는 Git 제외 경로에 둔다.

## 원본과 라이선스

- [NeDO 원본 저장소](https://github.com/zhojyu/nedo)를 외부 의존성으로 사용한다. 실험 기준은 `df8f8945dabcc45cb35e5b664cddb71f00b40c61`이며, 원본 코드의 라이선스는 [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)이다. 원본 소스와 체크포인트는 이 저장소의 커밋에서 제외한다.
- Franka Panda 모델은 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)의 [Apache License 2.0 자산](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE)이다.
