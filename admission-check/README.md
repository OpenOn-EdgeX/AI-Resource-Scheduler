# admission-check (keti-scheduler)

Kueue AdmissionCheck controller that approves or holds workloads based on the resources actually free on each node.

## Overview

For each Workload that Kueue has reserved quota for, the controller filters the nodes of the assigned ResourceFlavor by physically free resources (allocatable minus requests of running Pods), scores the candidates, and approves or holds the Workload. Every decision is recorded.

| Step | Description |
|---|---|
| Filter | Nodes of the assigned ResourceFlavor with enough physically free resources |
| Score | `W_FREE` × free ratio after placement + `W_FRAG` × (1 − fragmentation after placement) |
| Approve | AdmissionCheck `Ready` + podSetUpdates (planned node nodeSelector, `keti.re.kr/decision-id` label) |
| Not enough resources | `Retry` + `requeueAfterSeconds`, reason `RESOURCE_WAIT` |
| Waiting for profile | `Pending` (quota kept), reason `PROFILE_WAIT` |
| Applied result | Actual node of the Pod with the `decision-id` label is added to the same record |

For GPU (LSU) approvals the controller reserves the allocation in the resource pool manager and releases it when the Workload finishes.

## Directory Structure
```
admission-check/
├── keti_scheduler.py        # Controller
├── test_keti_scheduler.py   # Unit tests
├── rpc/                     # Resource pool gRPC stubs
├── deploy/
│   ├── scheduler.yaml       # Deployment (namespace keti-exec-system)
│   └── test-queue.yaml      # Test ClusterQueue
└── Dockerfile
```

## Quick Start
```bash
kubectl apply -f deploy/scheduler.yaml
kubectl apply -f deploy/test-queue.yaml      # test queue

python3 -m unittest -v test_keti_scheduler   # unit tests
```

To use the controller with an existing ClusterQueue, add the AdmissionCheck to its `spec.admissionChecksStrategy`.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CHECK_NAME` | `keti-scheduler` | AdmissionCheck name |
| `W_FREE` / `W_FRAG` | 0.4 / 0.6 | Score weights |
| `RETRY_AFTER_SECONDS` | 20 | Requeue delay when resources are short |
| `INFLIGHT_SECONDS` | 180 | Time an approved Workload is counted before its Pod is bound |
| `POLL_SECONDS` | 2 | Reconcile interval |
| `RPM_ADDR` | (empty) | Resource pool manager gRPC address |
| `DATA_DIR` | `/data` | Decision history directory |
| `PORT` | 8080 | HTTP port |
