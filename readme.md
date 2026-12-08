# Sim2PhysicalAI

**천 시뮬레이션에서 양팔 로봇 조작까지.**

![MuJoCo 양팔 로봇의 천 조작 데모. 왼쪽은 NeDO GT, 오른쪽은 Student 예측.](docs/assets/sim2physicalai-demo.gif)

- NeDO 지식 증류와 양팔 로봇 시뮬레이션을 연결한 천 조작 연구 프로젝트다. 현재 목표는 단일 모델이 물리 스텝마다 다음 천 상태를 직접 예측해 NeDO 대비 p95를 20% 줄이고, 자기교차 없이 조작을 완료하는 것이다.
- 상단의 **혼합 모델 양팔 데모**는 1,089정점에서 스텝 p95 33.8% 감소와 자기교차 0건을 기록했다.
- 기존 XPBD 프로젝트 설명은 [QoS-Aware CUDA XPBD 문서](docs/xpbd-readme.md)에 있다.

## 릴리즈 노트

- **v0.10 · 5회 롤아웃 학습** — 물리 스텝당 5회 업데이트를 연속 물리 스텝에 걸쳐 학습했다. 공개 비대칭 접기의 첫 0.33초 최대 모서리 길이 비율이 기존 5회 모델의 36.7배에서 2.0배로 낮아졌다. 보류 5종의 저장 검증 궤적에서 IPC 교차 및 그리퍼 오차가 0이었고 당시 스텝 p95는 NeDO 10회보다 29.6–51.6% 낮았다. 후속 반복 계측과 양팔 사각 접기는 [v0.10 성능 리포트](docs/nedo-v0.10-benchmark.md)에 기록했다.
- **v0.9 실험 · 그립 전환과 접촉 복구** — 전환 구간 검사에서 고정 보류 3종은 자기교차 0건과 p95 22.4–33.0% 단축을 기록했다. 공개 교차축 접기는 정식 추적에서 통과했으나 추가 연속 경로 재생에서 3회 중 2회 통과했다. 적응형 검사에서는 공개 깃발 두 접기 모두 교차 및 실제 그립 오차가 0이었고, p95는 NeDO보다 12.1–30.4% 높았다. 두 검사 정책을 실험 옵션으로 제공한다.
- **v0.8 실험 · 접촉 데이터 추가 증류** — 학습용 두 번 접기 7개를 더했고, 경량 모델의 롤아웃에서 DAT가 자유 정점 이동을 축소한 반복 1,117개를 확보했다. 방향 헤드만 혼합한 후보의 보류 비대칭 접기에서 위험 경로는 3건에서 1건으로 줄었으나 최종 고정점 오차 29.4 mm가 생겼다. 교차축 접기의 위험 경로는 0건에서 5건으로 늘어 기본 체크포인트는 v0.7을 유지했다.
- **v0.7 · 경량 반복 최적화기** — NeDO 중간 업데이트를 폭 48 모델에 증류해 파라미터를 113,574개에서 29,142개로 줄였다. 6회 반복과 네이티브 DAT를 사용한 후보는 고정 보류 3종에서 IPC 교차 0건과 전 구간 그리퍼 오차 0 mm를 기록했다. NeDO 10회 대비 스텝 p95가 31.5–35.2% 낮았다.
- **v0.6 · 접힘 안정성 개선** — 엣지 쌍의 접촉 메시지와 긴 롤아웃 손실을 추가했다. 기존 모델과 비교한 직접 실행에서 보류 재접기는 위험 경로 189건에서 4건, 양팔 두 번 접기는 710건에서 292건으로 줄었다. 양팔 접기의 최종 네 겹은 측정점 49곳에서 유지됐다.
- **v0.5 · 공개 의복 추가 학습** — 완성 의복과 공개 두 번 접기 데이터를 합쳐 16 epoch를 학습했다. 보류 비대칭 접기의 위험 경로는 510건에서 413건으로 줄었고, 교차축 접기는 375건에서 448건으로 늘었다.
- **v0.4 · 자기충돌 단계 학습** — 기본 천 변형, 비인접 접촉, 인접 엣지 접촉, 롤아웃 재학습 순으로 체크포인트를 이어간다. 같은 검증용 위험 변위 629개 중 교차 경로가 553개에서 169개로 줄었다.
- **v0.3 · 보정 없는 Student** — 추론을 스텝당 네트워크 1회로 줄였다. 33×33 순차 접기에서 네 겹을 만들고 스텝 p95 10.24 ms를 기록했으며, 709개 프레임에서 자기교차가 검출됐다.
- **v0.2 · 양팔 순차 네 겹 접기** — 팔 A가 반 접고 놓은 뒤 팔 B가 다른 방향으로 한 번 더 접는다. Student와 NeDO를 함께 사용한 조건에서 측정점 49곳 모두 네 겹, 자기교차 0건을 기록했다.
- **v0.1 · NeDO 증류와 양팔 데모** — 다중 해상도 접기 데이터, 접촉 증류, 스텝 지연·자기충돌·떨림 평가, MuJoCo 양팔 데모를 구축했다.

## 1. 데이터셋 생성

- [천 접기 생성](scripts/run_nedo_multires.py)에서 9×9·13×13·21×21 메시와 다섯 그리퍼 위치로 에피소드 15개를 생성한다. 정점 위치·속도 및 NeDO의 DAT 전후 변위를 기록한다.
- [접촉 라벨 생성](scripts/build_nedo_contact_dataset.py)에서 VT·EE 후보 77,082쌍의 3 mm 접근과 0 mm 교차를 구분한다. 학습·검증·테스트는 에피소드 단위로 분할한다.
- [단일 모델 학습 데이터](scripts/build_nedo_endtoend.py)는 공개 의복 자산과 NeDO 교사 궤적의 출처를 기록한다. 실험에서는 공개 번들의 일부 의복에 합성 그립 명령을 적용한다. NeDO 논문의 AMASS CMU 56개 모션과 의복 15개를 그대로 재현한 학습 세트와는 구성이 다르다. [NeDO 논문](https://zhoujingyu.com/nedo.pdf#page=16) · [HOOD](https://github.com/Dolorousrtur/HOOD) · [ContourCraft](https://github.com/Dolorousrtur/ContourCraft) · [VTO](https://github.com/isantesteban/vto-dataset)
- [공개 자산 두 번 접기](scripts/build_public_double_folds.py)는 직물 메시, 단층 의복 윤곽, 재봉 패널에 가상 그립과 접힘 가이드를 적용한다. IPC로 프레임과 프레임 사이의 자기교차를 검사하고 적층을 확인한 NeDO 교사 궤적 21개를 자산 단위로 나눴다. 학습 15개, 검증 4개, 보류 테스트 2개를 포함한다. [DiffCloth](https://github.com/omegaiota/DiffCloth) · [Codim-IPC](https://github.com/ipc-sim/Codim-IPC) · [GarmentCode](https://github.com/maria-korosteleva/GarmentCode)
- [충돌 예제](scripts/build_cloth_collision_probes.py)는 두 번째 접기의 초반·중반·후반을 나눠 샘플링한다. 새 데이터에서 CCD 양성 변위 912개와 각각에 대응하는 무교차 교사 변위를 검증했다.

## 2. 지식 증류(KD)

- [접촉 Student](scripts/train_nedo_contact_student.py)는 접촉 후보의 위험도와 NeDO가 DAT로 보정한 변위 축소율을 학습한다.
- [가속 Student](scripts/train_nedo_acceleration.py)는 NeDO 10회 반복의 중간 상태로 종료 MLP를, DAT가 승인한 교사 변위로 초기 변위 GNN을 학습한다. 초기 변위 모델은 Student 제안 1회와 NeDO 5회를 사용한다.
- [경량 반복 증류](scripts/distill_nedo_optimizer.py)는 NeDO의 중간 변위 방향과 로그 스텝 변화를 학습한다. [경량 실행기](scripts/nedo_compact.py)는 공유 가중치를 반복 사용하며, 경량 체크포인트로 네이티브 에너지·접촉·DAT 루프를 구성할 수 있다.
- [5회 롤아웃 학습](scripts/train_nedo_startup.py)은 초기 정점 위치와 가속도, 모서리 신장으로 5회 반복을 학습한다. [초기 안정성 검증](docs/nedo-acceleration-design.md#5회-반복-학습과-초기-안정성)
- [그립 전환과 국소 접촉 복구](docs/nedo-acceleration-design.md#그립-전환과-국소-접촉-복구)는 v0.7 체크포인트에 GPU DAT 및 정밀 CCD 기반 복구를 적용하고, 검사를 포함한 지연시간을 측정한다.
- [접촉 상태 추가 증류](docs/nedo-acceleration-design.md#접촉-상태-추가-증류)는 그립 전환과 두 번째 접기를 더 촘촘히 기록한다. 경량 모델이 도달한 상태에서 교사를 실행해 DAT가 줄인 이동과 승인한 이동을 정점별로 학습한다.
- [단일 모델 Student](scripts/train_nedo_endtoend.py)는 메시의 이웃과 공간상 가까운 비인접 정점을 함께 보고, 여러 스텝을 연속 예측하며 위치·속도·신장·접촉 간격을 학습한다. 추론은 스텝당 모델 1회이며 NeDO 반복, DAT, XPBD를 호출하지 않는다.
- [자기충돌 추가 학습](scripts/train_cloth_collision.py)은 [IPC로 교차를 확인한 VT·EE 접근 사례](scripts/build_cloth_collision_probes.py)와 기존 조작 궤적을 섞어 학습한다. 모델은 가까운 표면의 법선 방향 접근량과 국소 삼각형 압축·엣지 접근을 사용한다. IPC는 데이터 생성과 오프라인 평가에 사용한다.
- 학습은 기본 천 변형 → 비인접 접촉 → 인접 엣지 접촉 → 모델이 만든 롤아웃 상태에서의 재학습 순으로 이어진다. 단계별 체크포인트는 별도로 저장하며, 자기충돌과 조작 오차를 함께 검증한다.
- [공개 의복 추가 학습](scripts/train_public_cloth.py)은 완성 의복, 두 번 접기, 기존 조작 궤적을 섞는다. 한 epoch에 학습 에피소드 28개를 모두 사용하고 두 번 접기 12개를 추가 샘플링한다. 16 epoch, 유효 배치 8, Muon과 코사인 학습률 감소를 적용한다. [NeDO 논문 부록](https://zhoujingyu.com/nedo.pdf#page=17)
- [접힘 안정성 학습](scripts/train_public_cloth.py)은 공유 정점이 없는 가까운 엣지 쌍을 단일 모델의 접촉 메시지에 사용한다. 공개 접기에서 IPC로 확인한 근접 엣지 사례 760개를 추가하고, 첫 접기 정착·그립 전환과 두 번째 접기 후반을 포함한 24–32스텝 구간에서 접촉 간격을 학습한다. 체크포인트는 검증 시퀀스 전체의 IPC 교차와 형상 오차로 선택한다.
- [실패 상태 수집](scripts/mine_cloth_failures.py)은 Student의 자체 롤아웃에서 처음 교차를 제안하는 상태를 모은다. [실패 복구 증류](scripts/train_onpolicy_cloth.py)는 같은 상태에서 NeDO가 생성하고 IPC가 검증한 다음 상태와 실제 충돌쌍을 학습한다. 수집에 사용한 NeDO와 IPC는 Student의 추론 경로에 들어가지 않는다.
- 같은 학습기는 XPBD로 만든 궤적도 읽을 수 있다. [교사 없는 학습 검증](scripts/train_cloth_physics_smoke.py)은 중력과 작은 경계 변위가 있는 9×9 천에서 물리 손실만으로 가중치를 학습한다.

## 3. 성능 평가

- **[v0.10 속도·떨림 리포트](docs/nedo-v0.10-benchmark.md)** — 동일 조건의 재계측에서 5회 모델은 NeDO 10회 대비 스텝 p95가 24.0–43.9% 낮았다. 초기·조작·정착 구간의 자유 정점 고주파 변위와 로봇 사각 접기 진행 시간을 함께 기록했다.
- [가속 벤치마크](scripts/benchmark_nedo_acceleration.py)에서 동일한 조작으로 NeDO 10회와 Student를 비교한다. 타이밍에서 궤적 기록과 오프라인 CCD를 분리하고 스텝 p95, 자기교차, 정점 RMSE를 보고한다.
- [고해상도 케이스](scripts/nedo_dense_cases.py)는 33×33·41×41 메시의 세 점 접기와 비대칭 재접기를 정의한다. [떨림 분석](scripts/analyze_nedo_jitter.py)은 300 Hz 궤적에서 조작 중 고주파 변위와 정지 후 잔류 진동을 비교한다.
- [학습·평가 설계와 합격 기준](docs/nedo-acceleration-design.md)
- [단일 모델 평가](scripts/evaluate_nedo_endtoend.py)는 보류한 천 조작의 전체 롤아웃에 대해 IPC 검사, 그립 추종, 목표 적층 및 스텝 p95를 측정한다.
- [단계별 비교](scripts/report_cloth_training_stages.py)는 같은 보류 위험 변위 629개에서 각 체크포인트의 IPC 경로 검사를 반복하고 전체 롤아웃 결과를 함께 저장한다.
- [경량 반복 검증](scripts/benchmark_nedo_compact.py)은 기준·후보를 같은 물리 조건에서 반복 실행해 p95 중앙값과 포즈·채택 이동·프레임 경로의 IPC 교차를 측정한다. 고정 보류 세 케이스의 자유 정점 RMSE p95는 77.8–109.7 mm였다. 대각선 접기의 DAT 미사용 비교에서는 위험 프레임 경로가 91건 발생했다. [경량 모델 GT/Pred 렌더러](scripts/render_nedo_student_comparisons.py)
- 공개 깃발 두 번 접기의 경량 6회 기본 모델에서 교차축 접기는 IPC 교차 0건과 최대 그리퍼 오차 3.95 mm를 기록했다. 비대칭 접기는 위험 프레임 경로 3건을 기록했다. 그립 전환에 커밋 DAT를 추가하자 비대칭 접기의 IPC 교차와 그리퍼 오차가 모두 0이었고 p95가 35.2% 낮았다. 이 구성에서 교차축 접기는 위험 경로 7건과 그립 추종 실패가 발생했다.
- [공개 의복 평가](scripts/evaluate_public_cloth.py)는 DiffCloth 깃발 두 번 접기와 VTO 드레스 조작에서 NeDO 및 학습 전후 Student의 자기교차, 스텝 p95, 자유 정점 RMSE와 목표 적층을 측정한다. [비교 영상](scripts/render_public_cloth_comparison.py)은 세 궤적을 같은 카메라와 시간축에서 재생한다.
- 고정 메시의 CUDA Graph 재생은 동일한 단일 Student 스텝을 캡처해 GPU 호출 비용을 줄인다. 그래프 캡처는 시퀀스 준비 단계에서 한 번 수행한다.
- 접힘 안정성 체크포인트의 CUDA Graph 재생에서 다섯 케이스의 위험 경로는 기존 Student의 1,948건에서 908건으로 줄었다. 캡처 이후 스텝 p95는 2.01–4.36 ms였으며, 재접기의 위험 경로는 CUDA Graph에서 33건, 직접 실행에서 4건이었다.
- [NeDO 기준 판정](scripts/grade_onpolicy_cloth.py)은 보류 궤적의 자기교차 포즈와 위험 프레임 경로를 둘 다 집계한다. 통과 기준은 두 교차 지표 각각 0건, NeDO 10회 기준 단계 p95의 80% 이하, 그리고 케이스에 해당하는 그립·적층 지표 충족이다.
- [고정점 검사](scripts/audit_cloth_pins.py)는 자유 정점의 위치와 무관하게 고정된 기하끼리 교차하는 프레임을 집계한다. 원래 명령과, 같은 실제 그립을 유지하면서 가상 가이드에만 교사가 도달한 위치를 사용하는 조건의 결과를 각각 보존한다.
- 공개 깃발 교차축 접기의 원래 명령에는 고정 기하가 교차하는 포즈 50개가 있었다. 실제 그립을 보존하고 가상 가이드를 교사 도달 위치에 맞추자 이 고정 교차는 0개로 줄었다. 수정한 조건에서 실패 복구 증류 후보의 위험 경로는 드레스에서 151건에서 58건, 재접기에서 33건에서 4건으로 줄었고 비대칭 접기에서는 149건에서 336건으로 늘었다. 무관통 기준을 통과한 케이스는 5개 중 0개였다.
- 공개 의복 평가에서 재학습 모델의 스텝 p95는 같은 그립 명령을 재생한 NeDO 대비 38.5–53.6% 낮았다. 저장된 NeDO 교사 궤적은 세 케이스에서 교차 경로 0건을 기록했다. 재학습 모델의 교차 경로는 교차축 접기 448건, 비대칭 접기 413건, 드레스 조작 188건이었다.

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

[![동일한 솔버 계산 시간에 NeDO와 5회 모델이 진행한 로봇 사각 접기](docs/assets/nedo-v0.10-robot-fold.png)](docs/assets/nedo-v0.10-robot-fold.mp4)

- **[NeDO·Ours 사각 접기 영상](docs/assets/nedo-v0.10-robot-fold.mp4)** — 같은 MuJoCo 손끝 궤적에서 두 팔이 순서대로 한 지점씩 집어 접는다. 동일 계산 시간 15.13초에 Ours는 물리 시각 6.00초, NeDO는 3.55초까지 진행했다. 두 모델 모두 49/49개 지점에서 네 겹을 만들고 저장 포즈와 프레임 경로에서 IPC 교차 0건을 기록했다.
- [두 로봇팔 동역학](scripts/run_nedo_robot_demo.py)에서 MuJoCo Franka Panda 두 팔의 역기구학과 관절 제어를 계산해 실제 시뮬레이션 손끝 위치를 저장한다.
- [로봇팔–천 연동](scripts/run_nedo_robot_cloth.py)은 동일한 손끝 위치를 NeDO와 Student의 천 부착점에 전달한다. [3D 데모](scripts/render_nedo_robot_demo.py)는 로봇과 천의 저장된 상태를 함께 재생한다.
- [순차 접기](scripts/run_nedo_robot_four_layer.py)는 팔마다 한 위치를 잡고 접는 33×33 보류 케이스다. [단일 모델 비교 영상](scripts/render_nedo_endtoend.py)은 동일한 시간축과 카메라로 NeDO와 Student를 재생한다.
- [공개 자산 접기 데모](scripts/render_public_double_folds.py)는 각 자산의 가상 그립, 두 번의 접기, 최종 적층을 단계별로 함께 보여준다.
- 1,089정점 데모는 GT와 Pred에서 자기교차 0건을 기록했다. 천 솔버의 스텝 p95는 30.67 ms에서 20.30 ms로 줄었다.
- MuJoCo 손끝 위치를 천의 경계 조건에 전달하는 단방향 시뮬레이션이다.

## 개발 환경과 라이브러리

- GPU 학습·추론은 Windows의 WSL2 Ubuntu 24.04.5, NVIDIA RTX 3070 Laptop GPU, Python 3.14.8에서 검증했다. PyTorch 2.14.1+cu126, CUDA 12.6 빌드, Triton 3.8.0, Warp 1.18.0+cu12, NumPy 2.5.3, SciPy 1.18.1을 사용했다.
- IPC Toolkit 1.6.1로 독립 CCD를 수행한다. Windows 쪽 로봇 시뮬레이션·시각화는 Python 3.13.12, MuJoCo 3.3.7, NumPy 2.4.2, SciPy 1.17.1, PyVista 0.47.1 / VTK 9.6.0, Matplotlib 3.10.8, Pillow 10.4.0, FFmpeg 7.0.1을 사용했다.
- 의존 소스는 로컬 `nedo/`에 둔다. 체크포인트, 데이터, 로봇 모델과 원본 렌더링은 Git에서 제외하고 README의 비교 영상은 `docs/assets/`에 둔다.
- 공개 의복 메시 전처리에는 Trimesh와 fast-simplification을 사용한다. 두 번 접기 데이터의 윤곽 재메시에는 SciPy와 Shapely를 사용한다. 단일 Student의 추론에는 PyTorch를 사용한다.

## 원본과 라이선스

- [NeDO 원본 저장소](https://github.com/zhojyu/nedo)를 외부 의존성으로 사용한다. 실험 기준은 `df8f8945dabcc45cb35e5b664cddb71f00b40c61`이며, 원본 코드의 라이선스는 [Apache License 2.0](https://github.com/zhojyu/nedo/blob/df8f8945dabcc45cb35e5b664cddb71f00b40c61/LICENSE)이다. 원본 소스와 체크포인트는 이 저장소의 커밋에서 제외한다.
- Franka Panda 모델은 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda)의 [Apache License 2.0 자산](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda/LICENSE)이다.
