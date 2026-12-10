# LiNE 천 시뮬레이션 벤치마크

MSS·XPBD·통합 VBD·NeDO·LiNE v0.13을 7개 조건에서 재측정했다. [비교 그래프와 GIF](line-v0.13-five-solvers.md) · [35개 조합 계측 CSV](benchmarks/line-v0.13-shared-five-solvers.csv) · [실행별 지표와 입력 해시](benchmarks/line-v0.13-shared-five-solvers.json)

## 실행과 결과

- RTX 3070 Laptop 작업 환경의 PowerShell에서 다음 명령을 실행한다. 사각 천 5개 해상도와 티셔츠·스커트의 그립 재생을 MSS, XPBD, 통합 VBD, NeDO, LiNE로 비교한다.

```powershell
wsl -d NeDO-Ubuntu -u nedo -- bash scripts/run_cloth_benchmark.sh --shared-contact --method mss --method xpbd --method vbd-shared5 --method nedo5 --method line5
```

- `--scene robot-tshirt` 또는 `--method line5`로 범위를 좁힐 수 있다. 기본 결과 폴더는 `outputs/cloth-benchmark/<실행시각>/`이다. 재개는 `--out <기존폴더>`와 동일한 장면·방법을 사용한다. `--plan`으로 실행 대상과 경로를 확인한다.
- 다섯 방법을 같은 WSL Python·CUDA·Warp 런타임과 GPU에서 순차 계측한다. LiNE v0.13 체크포인트, NeDO 원본 가중치, Newton 설치, 기록된 의복 그립 궤적을 사용한다. 설치 위치가 다른 머신에서는 `LINE_PYTHON`, `LINE_NEWTON_PYTHONPATH`, `LINE_BENCHMARK_CHECKPOINT`, `LINE_BENCHMARK_ARCHIVE`로 지정한다. Newton 소스 커밋 기록은 `LINE_NEWTON_SOURCE`에 지정한 체크아웃을 기준으로 한다.
- `summary.csv`와 `summary.json`에 타이밍과 품질 지표가 들어 있다. `manifest.json`에 입력 자산·체크포인트의 SHA-256, 코드 버전, GPU와 드라이버를 기록한다. `gpu.csv`에는 GPU 온도·클럭·사용률·메모리 사용량을 5초 간격으로 기록한다. 각 타이밍 반복에 UTC 시작·종료 시각이 있어 GPU 기록과 대조할 수 있다. Matplotlib이 있는 환경에서는 프레임 지연시간과 위험 프레임 경로 그래프를 따로 생성하며, 사각 천을 포함한 실행은 `scaling.png`도 생성한다.
- 논문용 계측 전에는 전원 연결과 전력 모드를 고정하고, 학습·렌더링과 같은 별도 GPU 작업을 종료한다. 같은 조건에서 새 결과 폴더로 재실행하면 GPU 상태가 달랐던 반복을 확인할 수 있다. 스크립트는 자체 솔버를 하나씩 실행한다.

## 장면과 판정

- 로봇 장면은 같은 MuJoCo `qpos`에서 내보낸 Panda 충돌 형상을 사용한다. 양팔은 46개, 단일 팔은 23개다. 공통 파일은 기본 `outputs/nedo-robot-demo/colliders/`에서 읽고, 벤치마크 입력과 `qpos`·시각이 일치하는지 검증한다. 장면별 충돌체 SHA-256은 실행 매니페스트에 남긴다. [형상 추출과 CCD](../scripts/robot_cloth_contact.py)
- 300 Hz 물리 스텝마다 동일한 거리 질의로 접촉점·법선·충돌체 변위를 계산한다. NeDO·LiNE·통합 VBD는 이를 공통 접촉 포텐셜에 사용한다. MSS·XPBD·독립 VBD는 같은 접촉 평면을 Newton의 입자 접촉으로 받아 각 솔버의 방식으로 처리한다. 뉴턴 서브스텝에서는 같은 접촉점을 시간에 따라 보간한다. [Newton 어댑터](../scripts/cloth_benchmark/newton_backend.py) · [공통 실행 경로](../scripts/cloth_benchmark/runner.py)
- 로봇–천 IPC는 저장 자세와 인접한 프레임 사이의 상대 이동을 모두 검사한다. 볼록 충돌체 내부에 들어간 정점의 깊이와 고정·자유 정점 발생 프레임도 기록한다. 문서의 v0.13 표는 기존 손끝 재생 조건의 수치다.
- 공통 엣지 접촉과 그립 경계 수정 조건에서는 스커트의 양손 그립 중심을 유지하면서 손가락을 가로지르는 고정 엣지를 없앴다. 이 변형은 원래 여덟 정점 고정 조건과 따로 기록한다. [VBD와 LiNE 후속 평가](line-v0.14b-robot-contact.md#엣지-접촉과-그립-경계-수정)
- 로봇 벤치마크는 모든 솔버에서 이 엣지·면 접촉과 가이드 조건을 기본 적용한다. 정점 접촉과 기존 그립으로 재생한 이전 비교는 `--vertex-robot-contact`로 선택한다.

- 사각 천은 0.6 m 정사각형을 441·1,681·3,721·6,561·10,201정점으로 샘플링한다. 티셔츠는 1,359정점으로 두 번 접고, 스커트는 735정점으로 양손 들기·정지를 재생한다. 의복은 기록한 그립 궤적을 위치 경계 조건으로 사용한다. 티셔츠 상판 높이는 침범을 평가하는 기준면으로 쓴다.
- 추가 장면 `robot-dangle`은 625정점 사각 천을 단일 팔로 한 점만 잡고 들어 올린 뒤 옆으로 이동해 멈춘다. 최대 흔들림, 마지막 0.5초의 천 중심 흔들림 RMS, 20 Hz 고주파 변위, 그립 오차와 교차를 평가한다. 전체 해상도 비교에서는 `--scene robot-dangle`로 선택한다. [장면 생성](../scripts/run_nedo_robot_dangle.py) · [한 점 매달기 결과](line-v0.14b-robot-contact.md#single-arm-dangle)
- 300 Hz 물리 스텝 5개를 60 Hz 출력 프레임으로 묶는다. 90스텝 워밍업 후 3회 재생하며, 매 프레임 GPU 완료까지를 잰다. 각 재생의 p95와 실제 시간 대비 시뮬레이션 진행률(RTF)을 보존한다. 모든 재생에서 `p95 ≤ 16.67 ms`와 `RTF ≥ 1`을 충족하면 실시간 지연 기준을 통과한다.
- 품질은 별도 재생에서 15스텝마다 저장 자세와 그 직전 프레임부터의 경로를 IPC 0 mm로 검사한다. 사각 천은 두 겹 적층과 접힘선 통과율, 티셔츠는 목표 레이어 구성과 상판 기준면 침범, 스커트는 밑단 상승과 정착 떨림을 지표로 쓴다. 자유 정점 최종 오차는 같은 설정의 NeDO 5회 재생을 참조한다.

| 방법 | 시험 설정 |
| --- | --- |
| MSS | Newton semi-implicit Euler와 질량–스프링, 입자 접촉, XPBD의 2배 서브스텝 |
| XPBD | Newton XPBD 입자 접촉, 서브스텝당 5회. 정사각형은 4·8·12·16·20 서브스텝을 적용하고 의복은 최저 양의 정점 질량에서 서브스텝 수를 산정 |
| VBD | Newton 정점 업데이트와 NeDO 접촉·DAT, 물리 스텝당 5회 |
| NeDO | 원본 네트워크와 DAT, 물리 스텝당 5회 |
| LiNE | v0.13, 물리 스텝당 5회, DAT 호출 0회 |

## NeDO 접촉 경로를 공유하는 VBD 비교

```powershell
wsl -d NeDO-Ubuntu -u nedo -- bash scripts/run_cloth_benchmark.sh --shared-contact --scene square-21
```

- `--shared-contact`만 지정하면 LiNE·NeDO·통합 VBD를 실행한다. `--method nedo20 --method vbd-shared20`으로 20회 예산을 비교할 수 있다. 이전 독립 Newton VBD와 NeDO 10회 설정은 기본 실행에서 다시 계측할 수 있다.
- VBD는 Newton의 스칼라 GPU 정점 커널을 색 그룹별로 실행한다. NeDO의 질량·재질·관성 상태와 접촉 후보 및 힘을 사용하고, VBD 업데이트에 필요한 접촉 헤시안 블록은 최근접점 가중치와 법선을 고정해 계산한다. 현재 구현은 색 그룹마다 접촉 후보를 순회하므로 이 비용도 지연시간에 포함된다. NeDO와 VBD는 새 물리 스텝 초기화와 각 반복 제안에 공통 DAT를 적용한다. LiNE는 기존 관성 초기화와 DAT 없는 5회 추론을 사용한다.
- 접촉 공유 비교는 공개 NeDO 코드와 Newton 커널로 구현했다. Newton은 `26ad8339`, Warp는 1.19.0을 사용했다. 논문 그림 24는 세 장면의 평균 수렴 잔차를, 표 1은 전체 시퀀스의 평균 교차 수와 처리량을 비교한다. [NeDO 저자 답변](https://github.com/zhojyu/nedo/issues/4#issuecomment-7517996779) · [논문 그림 24](https://zhoujingyu.com/nedo.pdf#page=10)

### 재측정 결과

- LiNE는 NeDO 5회 대비 프레임 p95를 6개 조건에서 11.3–45.2% 줄였다. 10,201정점 재접기에서는 LiNE 174.22 ms, NeDO 137.90 ms로 LiNE가 26.3% 느렸다.
- IPC 위험 표본이 0건인 조건은 LiNE 3/7, 통합 VBD 6/7, NeDO 7/7이었다. 사각 천 10,201정점에서 LiNE는 15/37, 티셔츠에서는 77/120개 경로가 위험으로 판정됐다. 통합 VBD는 티셔츠에서 1/120개였다.
- 티셔츠의 첫 위험 표본은 첫 그립 해제(2.17초) 직후인 2.20초였다. 스커트 정지 구간의 20 Hz 고주파 변위 RMS는 LiNE 0.0438 mm, NeDO 5회 0.0010 mm였다.
- v0.13 동시 재생은 시뮬레이션 시각과 누적 솔버 시간을 차례로 비교한다. 누적 시간에는 3회 계측 중 총 계산 시간이 중앙값인 실제 실행을 사용한다. 사각 천 1,089정점의 양팔 4겹 접기는 데모용 별도 장면으로 같은 설정에서 계측한다. [v0.13 동시 재생](line-v0.13-five-solvers.md#다섯-솔버-동시-재생)

| 사각 천 양팔 4겹 접기 | MSS | XPBD | VBD 5 + DAT | NeDO 5 + DAT | LiNE 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 프레임 p95 (ms) | 42.38 | 78.29 | 92.85 | 77.54 | 58.90 |
| IPC 위험 표본 경로 | 41/120 | 40/120 | 0/120 | 0/120 | 0/120 |

### NeDO 공개 이중 의복

- 공개 예제의 `two-layers/garment.npz`와 `two-layers/body.npz`를 사용한다. 공식 장면의 23,059정점·45,411삼각형, 인체 궤적, 재질, 300 Hz 물리 스텝을 세 방법에 동일하게 적용한다.
- `paper_scene.py`는 공통 실행 조건으로 전체 스텝의 CUDA Graph 캡처를 끈다. `--steps`는 물리 스텝 수이고, `--methods nedo5 vbd-shared5 line5 nedo20 vbd-shared20`로 5회·20회 예산을 한 번에 실행할 수 있다. LiNE는 항상 5회다.

```bash
PYTHONPATH="$HOME/.cache/line-newton-benchmark:$PWD/outputs/line-solver-comparison/newton" \
  "$HOME/.local/share/nedo-gpu/env/bin/python" scripts/cloth_benchmark/paper_scene.py \
  --assets outputs/nedo-paper-assets --output outputs/cloth-benchmark/two-layers-shared --steps 30
```

RTX 3070 Laptop GPU에서 처음 30 물리 스텝(0.10초)을 실행했다. p95는 60 Hz 환산 프레임 6개에서 계산했다. 천–천 IPC 검사는 별도 재생에서 자세 3개와 직전 스텝부터 이어지는 경로 2개를 검사했다. 인체 깊이는 마지막 자세의 NeDO 접촉 평면 기준 최대값이다.

| 방법 | 반복/스텝 | p95 (ms) | 천–천 IPC 위험 표본 경로 | 최종 인체 평면 침범 (mm) |
| --- | ---: | ---: | ---: | ---: |
| LiNE v0.13 | 5 | 101.49 | 2/2 | 0.00 |
| NeDO | 5 | 157.02 | 0/2 | 0.00 |
| Newton VBD + NeDO 접촉·DAT | 5 | 442.07 | 1/2 | 50.18 |
| NeDO | 20 | 247.62 | 0/2 | 0.00 |
| Newton VBD + NeDO 접촉·DAT | 20 | 606.59 | 0/2 | 0.00 |

LiNE에서 15번째와 30번째 자세에 천–천 교차를 확인했다. 이 표는 초기 0.10초의 비교이며, 논문 수치와 비교하려면 전체 시퀀스와 동일한 교차 집계 기준이 필요하다.
