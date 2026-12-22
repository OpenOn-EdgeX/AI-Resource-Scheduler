# structure-sets

Data structure definitions and examples exchanged between the scheduler and partner modules.

## Overview

Each structure has a field definition (`*.json`) and an example (`*.example.json`). The JSON files are the reference definitions; `../proto/*.proto` implements the same fields for transport. Field attributes: `type`, `required`, `desc`, `source`, `now`, `map_to`.

## Directory Structure
```
structure-sets/
├── exec-env-info.json          # Execution environment information
├── partition-set.json          # Partition information set
├── tier1-submission.json       # Items received from the workload submitter
├── scheduler-plan.json         # Partition plan
├── scheduler-decision.json     # Decision history and admission result
├── profile-result.json         # Profiling result
├── *.example.json              # Example for each structure
└── make_examples.py            # Generate examples from a running cluster
```

## Quick Start
```bash
# Regenerate examples from a running cluster (overwrites the example files)
KETI_EXAMPLE_NODE=<node name> python3 make_examples.py
```
