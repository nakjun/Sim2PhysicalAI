# LiNE v0.14B 원본 NeDO 무증류 학습

- NeDO의 공개 학습기 `5f9e94f`를 그대로 호출한다. 학습 설정에서 모델 폭만 96에서 48로 줄여 **113,574 → 29,142개 파라미터(74.3% 감소)**로 만든다. 깊이, 초기화, GNN 업데이트 방식은 원본을 따른다. [NeDO 학습 커밋](https://github.com/zhojyu/nedo/commit/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4) · [LiNE 실행 스크립트](../scripts/train_line_v014b.py)
- 무작위 초기화에서 물리 스텝의 증분 포텐셜로 학습한다. 체크포인트 재개는 동일 설정의 v0.14B 자체 실행에만 적용한다. NeDO 교사 가중치와 교사 천 궤적을 학습에 사용하지 않는다.
- 원본의 500,000스텝, 풀 12, 배치 8, 300 Hz, 물리 스텝당 **학습 반복 10·20·30**, Muon과 AdamW, 롤아웃 길이·접촉 강성 커리큘럼 및 재질 랜덤화를 그대로 사용한다. LiNE의 보류 평가에서는 **추론 반복을 5회로 고정하고 DAT를 끈다**. [NeDO 공개 학습 설정](https://github.com/zhojyu/nedo/blob/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4/train.yaml)
- 학습 입력은 HOOD 7종, ContourCraft 8종, 공식 SMPL v1.1.0, VTO 인체 모션이다. 고정한 공개 VTO 리비전에서 원본 `dress_shape01_*.pkl` 패턴과 일치한 파일은 55개였다. 논문과 NeDO README는 56개를 보고한다. 원본 자산과 학습 체크포인트는 로컬에 둔다. [VTO 원본 리비전](https://github.com/isantesteban/vto-dataset/tree/2386902f7686599f01c31dbdd8377a8cfe4e04ca) · [SMPL 라이선스](https://smpl.is.tue.mpg.de/modellicense.html)
- 검증 환경은 WSL2 Ubuntu, RTX 3070 Laptop GPU 8 GiB, Python 3.14.8, PyTorch 2.14.1+cu126, Warp 1.18.0+cu12, SMPL-X 0.1.28이다.

## 초기 GPU 검증

- 15개 의복 캐시와 55개 모션을 준비하고 원본 학습기를 실행했다. 이 노트북에서는 배치 형상별 CUDA Graph 캐시의 메모리 할당이 실패해, 원본 학습기가 제공하는 동적 배치 경로를 사용했다. 배치 크기와 손실, 옵티마이저 설정은 유지했다.
- 실제 학습 데이터로 1,000스텝의 GPU 실행과 체크포인트 저장을 확인했다. 후보의 채택 여부는 전체 학습 후 5회 추론으로 독립 IPC·안정성·지연시간을 평가해 판단한다.
