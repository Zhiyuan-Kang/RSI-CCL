# RSI-CCL: Cognitive Multi-Agent Synthesis with Gated Recursive Self-Improvement for Heterogeneous Collective Communication

Official sanitized research artifact accompanying the IEEE TCCN manuscript **"RSI-CCL: Cognitive Multi-Agent Synthesis with Gated Recursive Self-Improvement for Heterogeneous Collective Communication"**.

## Overview

`RSI-CCL` is a dual-loop cognitive multi-agent framework for synthesizing hardware-compliant collective communication schedules (`AllGather` and `AllReduce`) over heterogeneous and degraded datacenter fabrics (Fat-Tree, Leaf-Spine, and Multi-Rail):

- **Hardware-Aware `2D-IR` & Two-Tier Physical Lower Bounds (`bench/dag.py`, `bench/bounds.py`)**:
  - Discrete non-uniform byte partitioning (`B_min`, `B_align`), two-dimensional `(stage, channel)` asynchronous dependencies, exact Weighted-Dilworth peak concurrent QP verification, and two-tier lower bounds (Gomory-Hu min-cut + AllGather witness-flow LP & AllReduce multi-commodity flow LP).
- **Physics-Guided Context-Isolated Inner Loop (`bench/multi_agent.py`, `agent_roles/`)**:
  - Four stateless roles (`Planner`, `Chief`, `Generator`, `Auditor`) grounded by symbolic verification, packet-level `SimAI/ns-3` replay, and physical-edge ECMP load projection.
- **Triple-Regularized Gated RSI Outer Loop (`bench/rsi_*.py`, `scripts/run_rsi_loop.py`)**:
  - Scale-invariant dimensionless predicates, context-isolated adversarial red-teaming (`Skeptic`), deterministic paired A/B `Gatekeeper`, and Leave-One-Out (LOO) pruning.
- **Promoted Knowledge Base (`knowledge/rsi/store-v5-pruned/library.json`)**:
  - Contains the 26 static prior patterns, 5 promoted `Active` RSI strategy cards, and 1 `LOO-Demoted` card audited in Section VI-E.

## Repository Structure

```text
.
├── bench/                          # Core 2D-IR, bounds LP, inner loop, and outer RSI modules
├── agent_roles/                    # Context-isolated system prompts for Planner/Chief/Generator/Auditor
├── knowledge/rsi/store-v5-pruned/  # Frozen static prior + 5 promoted Active RSI strategy cards (v77)
├── scripts/
│   ├── run_rsi_loop.py             # Offline outer-loop Distiller/Skeptic/Gatekeeper runner
│   ├── run_paired_v77_pruned.py    # 24-run paired A/B evaluation for the 5-card Active library
│   ├── run_ch6_fix_solvers_ft_ls.py# Official TECCL (unicast) & TACCL (Locality Sketch) + QP-safe lowering
│   ├── run_ch6_teccl_taccl.py      # TECCL A* / exact window & TACCL group-symmetry formulations
│   ├── teccl_cpsat_shim.py         # Open-source OR-Tools CP-SAT shim for microsoft/TE-CCL
│   ├── run_solver_config_sensitivity.py # TECCL/TACCL num_chunks={1,2,4} sensitivity benchmark
│   ├── run_trihet_ns3_e2e.py       # n=8..256 SimAI/ns-3 end-to-end replay benchmark
│   └── splits_outer_stratified.json# Disjoint n=8 stratified gate_val & n=32 heldout_test splits
├── tests/                          # Unit tests for 2D-IR verifier, Dilworth QP cap, and LP bounds
├── replay.cc                       # SimAI/ns-3 dependency-DAG RDMA replay harness
├── requirements.txt                # Base Python dependencies
├── requirements-multiagent.txt     # Multi-agent & OR-Tools dependencies
└── .env.example                    # Environment variable template (API key & SimAI path)
```

## Quick Start

1. **Install Python dependencies** (Python 3.12+ recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt -r requirements-multiagent.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env.agent
   # Edit .env.agent to set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, and SIMAI_ROOT
   ```

3. **Run unit tests** (verifies 2D-IR semantics, Weighted-Dilworth QP checking, and lower bounds):
   ```bash
   pytest tests/
   ```

4. **Run paired A/B evaluation with the 5 promoted `Active` RSI cards**:
   ```bash
   set -a; source .env.agent; set +a
   python scripts/run_paired_v77_pruned.py            # dry-run predicate matching check
   python scripts/run_paired_v77_pruned.py --launch --workers 4
   ```

## License

Released under the MIT License. See [LICENSE](LICENSE).
