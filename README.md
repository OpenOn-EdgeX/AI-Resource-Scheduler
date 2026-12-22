# AI Resource Scheduler

PPO (Proximal Policy Optimization) based GPU resource scheduling for Kubernetes.

## Overview

The PPO agent decides how many LSU (logical slice units) each workload gets. The resource pool manager tracks available resources and per-model execution history, and the admission controller approves or holds Kueue workloads based on the resources actually free on each node.

## Directory Structure
```
AI-Resource-Scheduler/
├── ppo-agent/              # PPO agent (LSU allocation, REST API)
├── resource-pool-manager/  # Available resources and execution history (REST, gRPC)
├── admission-check/        # Kueue AdmissionCheck controller (approve / hold)
├── proto/                  # gRPC contracts
├── structure-sets/         # Data structure definitions and examples (JSON)
├── deploy/                 # SliceAllocation CRD
├── tools/                  # KETRIS SliceAllocation adapter
├── docs/                   # PPO algorithm
└── env.local.sh            # Local environment template
```

## Quick Start
```bash
kubectl apply -f deploy/sliceallocation-crd.yaml
kubectl apply -f resource-pool-manager/deploy/daemonset.yaml

cd ppo-agent
docker build -t ketidevit2/ppo-agent:latest .
kubectl apply -f deploy/deployment.yaml

cd ../admission-check
kubectl apply -f deploy/scheduler.yaml
```

## API Endpoints

ppo-agent

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/allocate` | POST | Request LSU allocation |
| `/feedback` | POST | Report workload result (reward, training) |
| `/evaluate` | POST | Deterministic inference for checking the trained model |
| `/partition` | POST | Convert a partition name to an MPS partition ID |
| `/partitions` | GET | List MPS partitions on the node |
| `/history` | GET | Training history |
| `/dashboard` | GET | Training dashboard |
| `/status` | GET | Agent status |
| `/health` | GET | Health check |

resource-pool-manager (REST `:8082`, gRPC `:50052`)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/pool/status` | GET | Available resource status |
| `/allocations` | POST / GET | Register / list allocations |
| `/allocations/release_by_pod` | POST | Release an allocation when a Pod ends |
| `/history/<model_id>` | GET / POST | Get / store model execution history |
| `/health` | GET | Health check |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_PORT` | 8081 | ppo-agent API port |
| `CHECKPOINT_DIR` | `./checkpoints` | ppo-agent checkpoint directory |
| `SB3_MODEL_PATH` | `$CHECKPOINT_DIR/sb3_ppo_ratio_prio.zip` | Trained model to serve |
| `POOL_GRPC_TARGET` | `127.0.0.1:50052` | Resource pool manager address |
| `DEVICE_LSU_CAPACITY` | 174 | LSU capacity of the device |
| `POOL_API_PORT` / `POOL_GRPC_PORT` | 8082 / 50052 | Resource pool manager ports |
| `KETRIS_URL` | `http://127.0.0.1:8090` | KETRIS controller address |

## License

See [LICENSE](LICENSE) for details.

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
| o-yejin | Developer |
