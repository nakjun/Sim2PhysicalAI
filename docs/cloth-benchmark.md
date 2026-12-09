# LiNE 천 시뮬레이션 벤치마크

MSS·XPBD·VBD·NeDO·LiNE를 7개 조건에서 비교한 프레임 지연시간과 IPC 표본 경로를 확인할 수 있다. [비교 그래프](../readme.md#다섯-솔버-비교) · [35개 조합 계측 CSV](benchmarks/line-v0.13-five-solvers.csv)

## 실행과 결과

- RTX 3070 Laptop 작업 환경의 PowerShell에서 다음 명령을 실행한다. 사각 천 5개 해상도와 티셔츠·스커트의 그립 재생을 MSS, XPBD, VBD, NeDO, LiNE로 비교한다.

```powershell
wsl -d NeDO-Ubuntu -u nedo -- bash scripts/run_cloth_benchmark.sh
```

- `--scene robot-tshirt` 또는 `--method line5`로 범위를 좁힐 수 있다. 기본 결과 폴더는 `outputs/cloth-benchmark/<실행시각>/`이다. 재개는 `--out <기존폴더>`와 동일한 장면·방법을 사용한다. `--plan`으로 실행 대상과 경로를 확인한다.
- 기존 WSL Python과 LiNE v0.13 체크포인트, NeDO 원본 가중치, Newton 설치, 기록된 의복 그립 궤적을 사용한다. 설치 위치가 다른 머신에서는 `LINE_PYTHON`, `LINE_NEWTON_PYTHONPATH`, `LINE_BENCHMARK_CHECKPOINT`, `LINE_BENCHMARK_ARCHIVE`로 지정한다. Newton 소스 커밋 기록은 `LINE_NEWTON_SOURCE`에 지정한 체크아웃을 기준으로 한다.
- `summary.csv`와 `summary.json`에 타이밍과 품질 지표가 들어 있다. `manifest.json`에 입력 자산·체크포인트의 SHA-256, 코드 버전, GPU와 드라이버를 기록한다. `gpu.csv`에는 GPU 온도·클럭·사용률·메모리 사용량을 5초 간격으로 기록한다. 각 타이밍 반복에 UTC 시작·종료 시각이 있어 GPU 기록과 대조할 수 있다. Matplotlib이 있는 환경에서는 프레임 지연시간과 위험 프레임 경로 그래프를 따로 생성하며, 사각 천을 포함한 실행은 `scaling.png`도 생성한다.
- 논문용 계측 전에는 전원 연결과 전력 모드를 고정하고, 학습·렌더링과 같은 별도 GPU 작업을 종료한다. 같은 조건에서 새 결과 폴더로 재실행하면 GPU 상태가 달랐던 반복을 확인할 수 있다. 스크립트는 자체 솔버를 하나씩 실행한다.

## 장면과 판정

- 사각 천은 0.6 m 정사각형을 441·1,681·3,721·6,561·10,201정점으로 샘플링한다. 티셔츠는 1,359정점으로 두 번 접고, 스커트는 735정점으로 양손 들기·정지를 재생한다. 의복은 기록한 그립 궤적을 위치 경계 조건으로 사용한다. 티셔츠 상판 높이는 침범을 평가하는 기준면으로 쓴다.
- 300 Hz 물리 스텝 5개를 60 Hz 출력 프레임으로 묶는다. 90스텝 워밍업 후 3회 재생하며, 매 프레임 GPU 완료까지를 잰다. 각 재생의 p95와 실제 시간 대비 시뮬레이션 진행률(RTF)을 보존한다. 모든 재생에서 `p95 ≤ 16.67 ms`와 `RTF ≥ 1`을 충족하면 실시간 지연 기준을 통과한다.
- 품질은 별도 재생에서 15스텝마다 저장 자세와 그 직전 프레임부터의 경로를 IPC 0 mm로 검사한다. 사각 천은 두 겹 적층과 접힘선 통과율, 티셔츠는 목표 레이어 구성과 상판 기준면 침범, 스커트는 밑단 상승과 정착 떨림을 지표로 쓴다. 자유 정점 최종 오차는 같은 설정의 NeDO 10회 재생을 참조한다.

| 방법 | 시험 설정 |
| --- | --- |
| MSS | Newton semi-implicit Euler와 질량–스프링, 입자 접촉, XPBD의 2배 서브스텝 |
| XPBD | Newton XPBD 입자 접촉, 서브스텝당 5회. 정사각형은 4·8·12·16·20 서브스텝을 적용하고 의복은 최저 양의 정점 질량에서 서브스텝 수를 산정 |
| VBD | Newton 삼각형 메시 자기접촉, 물리 스텝당 5회 |
| NeDO | 원본 네트워크와 DAT, 물리 스텝당 10회 |
| LiNE | v0.13, 물리 스텝당 5회, DAT 호출 0회 |
