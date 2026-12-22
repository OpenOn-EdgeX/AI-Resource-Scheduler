# AI Resource Scheduler

엣지 AI 워크로드에 GPU 자원을 얼마나 줄지 정하는 스케줄러 저장소입니다. PPO 강화학습 에이전트, 노드 자원 풀 매니저, Kueue 작업 승인 컨트롤러로 구성됩니다.

## 저장소 정리 (2026-12-22)

PPO 기반 자원 할당 에이전트는 이 저장소의 `ppo-agent/`에서 관리합니다. Heterogeneous-Accelerator에 있던 처음 판(`keti-ppo-agent/`)은 그쪽에서 지웠습니다. 설계 문서는 [docs/ppo-algorithm.md](docs/ppo-algorithm.md)로 옮겼습니다.

Kueue 작업 승인 모듈(`admission-check/`)을 `feat/admission-check-public` 브랜치(v0.1.1)에서 main으로 합쳤습니다.

## 구성

```
AI-Resource-Scheduler/
├── ppo-agent/                  # PPO 에이전트 (LSU 할당량 결정, REST API)
├── resource-pool-manager/      # 노드 자원 수집·실행 이력 저장 (REST, gRPC)
├── admission-check/            # Kueue AdmissionCheck 컨트롤러 (작업 승인·보류)
├── proto/                      # gRPC 계약 (자원 풀, 결정 이력, 실행환경, 파티션)
├── structure-sets/             # 기관 간 주고받는 자료 구조 정의·예시 (JSON)
├── deploy/sliceallocation-crd.yaml   # SliceAllocation CRD (keti.re.kr/v1alpha1)
├── tools/ketris_cr_adapter.py  # SliceAllocation CR → KETRIS controller 등록 브리지
├── docs/                       # PPO 설계, 데이터 정의, 연계 초안
└── env.local.sh                # 로컬 실행용 환경 변수 템플릿
```

| 모듈 | 역할 |
|---|---|
| `ppo-agent` | 요청 정보·가용 자원·모델 실행 이력으로 22차원 상태를 만들고 LSU 할당량(`lsu_amount`)을 정합니다. 오프라인 학습한 SB3 모델을 불러와 판단하며(`SB3_SERVING=1`), 모델을 못 불러오면 온라인 PPO 에이전트를 씁니다. |
| `resource-pool-manager` | 노드의 가용 LSU, overcommit 비율, 활성 테넌트 수를 모아 알려 주고, 모델별 실행 이력을 SQLite에 저장합니다. 기동할 때 KETRIS `/tenants`로 할당 목록을 복원합니다. |
| `admission-check` | Kueue가 쿼터를 잡은 Workload를 노드의 실제 여유 자원으로 다시 걸러(Filter) 점수를 매기고(Score), 승인하거나 보류합니다. GPU(LSU) 작업을 승인하면 자원 풀에 예약(RESERVED)하고, 작업이 끝나면 반납(RELEASED)합니다. 판단마다 결정 이력을 남깁니다. 자세한 내용은 [admission-check/README.md](admission-check/README.md)를 참조하세요. |
| `structure-sets` | 연세대·성균관대 등 기관 간 주고받는 자료(실행환경 정보, 파티션 정보, 계획안, 결정 이력, 프로파일 결과)의 필드 정의와 익명화한 예시입니다. `proto/`의 같은 이름 메시지가 전송 구현입니다. |
| `tools/ketris_cr_adapter.py` | KETRIS가 CR을 직접 감시하기 전까지 쓰는 브리지입니다. CR이 생기면 LSU를 virtual SM으로 바꿔 KETRIS `/register`를 부르고, 지워지면 `/deregister`를 부릅니다. |

## ppo-agent API

| Endpoint | Method | 설명 |
|---|---|---|
| `/allocate` | POST | 자원 할당 요청 처리, `lsu_amount` 산출 |
| `/feedback` | POST | 워크로드 결과 수신 → reward 계산 → 학습 기록 |
| `/evaluate` | POST | 학습 결과 확인용 결정론적 추론 |
| `/partition` | POST | 파티션 이름(A, B, C)을 MPS 파티션 ID로 변환 |
| `/partitions` | GET | 노드의 MPS 파티션 목록 |
| `/history` | GET | 학습 기록 조회 |
| `/dashboard` | GET | 학습 현황 웹 화면 |
| `/status` | GET | 에이전트 상태 |
| `/health` | GET | 헬스 체크 |

## resource-pool-manager API

REST(기본 `:8082`):

| Endpoint | Method | 설명 |
|---|---|---|
| `/pool/status` | GET | 가용 자원 상태 일괄 조회(PPO 상태 입력) |
| `/allocations` | POST / GET | 할당 등록 / 목록 조회 |
| `/allocations/release_by_pod` | POST | Pod 종료 시 할당 해제 |
| `/history/<model_id>` | GET / POST | 모델 실행 이력 조회 / KETRIS 실측 결과 저장 |
| `/health` | GET | 헬스 체크 |

gRPC(기본 `:50052`, `proto/resource_pool.proto`): `GetAvailableResourceStatus`, `GetModelExecutionHistory`, `UpdateAllocationDecision`, `UpsertModelExecutionHistory`.

## 환경 변수

| 변수 | 기본값 | 모듈 |
|---|---|---|
| `API_PORT` | `8081` | ppo-agent |
| `CHECKPOINT_DIR` | `./checkpoints` | ppo-agent |
| `SB3_MODEL_PATH` / `SB3_SERVING` | `$CHECKPOINT_DIR/sb3_ppo_ratio_prio.zip` / `1` | ppo-agent |
| `POOL_TRANSPORT` / `POOL_GRPC_TARGET` | `grpc` / `127.0.0.1:50052` | ppo-agent → 자원 풀 |
| `SLICE_CR_ENABLED` | `1` | ppo-agent |
| `DEVICE_LSU_CAPACITY` | `174` | 둘 다 |
| `POOL_API_PORT` / `POOL_GRPC_PORT` | `8082` / `50052` | resource-pool-manager |
| `KETRIS_URL` | `http://127.0.0.1:8090` | resource-pool-manager |
| `COLLECT_INTERVAL_S` / `FEEDBACK_INTERVAL_S` | `5` / `10` | resource-pool-manager |

로컬에서 돌릴 때는 `env.local.sh`를 `env.sh`로 복사해 `NEED_TO_SET` 값을 채운 뒤 `source env.sh` 합니다.

## 빠른 시작

```bash
kubectl apply -f deploy/sliceallocation-crd.yaml
kubectl apply -f resource-pool-manager/deploy/daemonset.yaml
cd ppo-agent
docker build -t ketidevit2/ppo-agent:latest .   # deploy/deployment.yaml 의 이미지 이름
kubectl apply -f deploy/deployment.yaml
```

## 라이선스

[Apache License 2.0](LICENSE)

## Contributors

| Name | Role |
|------|------|
| corehun | Project Lead |
| DrakwonJ | Developer |
| joingi99 | Developer |
| KilJuHyun | Developer |
| Kim-HanGyeol | Developer |
| Nick-Stokes | Developer |
| Sim-suyeon | Developer |
