# LiNE v0.16B · v0.14B 학습에 Panda 조작 추가

- v0.14B의 폭 48, 원본 GNN, **29,142개 파라미터**를 사용한다. 시드 317로 무작위 초기화하며, 기존 LiNE·NeDO 체크포인트와 NeDO 모방 손실은 사용하지 않는다. [v0.14B 원본 학습 설정](line-v0.14b.md)
- 원래 의복 HOOD 7종과 ContourCraft 8종, VTO 인체 모션 55개, SMPL v1.1.0을 포함한다. 별도 MuJoCo Panda 조작 학습 152개를 추가했다. 기존 Panda 학습 88개와 새 로봇 동작 9종으로 얻은 적격 에피소드 64개를 포함한다. 검증 24개는 학습 대상에서 제외한다. [신규 Panda 조작 목록과 해시](benchmarks/line-v0.16b-robot-expansion.json)
- Panda 에피소드의 표집 확률은 25%다. 300 Hz로 기록된 로봇 충돌체와 그립 경계를 학습기에 전달한다. 그립 집합이 일정한 구간으로 자르고, 12개 에피소드에서는 IPC로 검사한 독립 Newton VBD 자세를 시작 상태 후보로도 쓴다. 손실은 원래 증분 포텐셜을 사용한다. [Panda 데이터 어댑터](../scripts/line_v014_robot_data.py)
- **500,000 학습 스텝**을 설정했다. 배치 8·풀 12, Muon과 AdamW, 10·20·30회 학습 반복, 기존 포텐셜·접촉 강성 커리큘럼을 유지한다. RTX 3070 Laptop GPU 8 GiB의 동적 배치 경로를 사용한다. 1,000회마다 복구 체크포인트와 직전 복구본을 보관한다. 두 실행의 `train.yaml` SHA-256은 `5ada8cdd9b8d679c3db40c1644e0ab7c0bfc3c56118b3e3d531a91f45e0afc38`로 일치했다. [실행·복구 코드](../scripts/train_line_v014b.py)
- 1,000회 체크포인트의 풀 12개 중 Panda 장면은 3개였으며, 해당 가중치로 물리 스텝당 5회 호출의 짧은 재생을 검증했다. 500,000회 저장 이후 200,000·350,000·500,000회 가중치를 별도 장면에서 대조한다. 자유 정점 RMSE, IPC 자기교차와 로봇–천 교차, 같은 GPU 조건의 p95를 기록한다. [5회 추론 형식 변환](../scripts/export_line_v014b_five.py) · [보류 검증](../scripts/evaluate_line_v015b.py)

[50만 업데이트 대시보드](http://127.0.0.1:5184/?run=v0.16B) · [이전 스크래치 파일럿](line-v0.16b-pilot.md)
