# Adaptive Order LLM Logical Reasoning

## Introduction

This framework enhances LLM logical reasoning capabilities through **adaptive premise reordering**. By reorganizing the order of premises in logical problems, we improve reasoning performance across different solving approaches.

Key features:
- **Adaptive Ordering**: Intelligently reorders premises based on logical dependencies
- **Dual Approaches**: Supports both symbolic solver and Chain-of-Thought (COT) reasoning
- **Multiple Datasets**: Works with ProntoQA, ProofWriter, and LogicalDeduction benchmarks
- **Ablation Studies**: Compare performance with and without adaptive ordering

## Repository Structure

```
Awesome-LLM-logical-reasoning-main/
├── adaptive-order/              # Core implementation
│   ├── solver/                  # External solver approach
│   │   ├── run_pipeline.py     # Complete 4-step pipeline
│   │   └── step[1-4]_*.py      # Individual pipeline steps
│   ├── cot/                     # Chain-of-Thought approach
│   │   ├── run_pipeline.py     # Complete 4-step pipeline
│   │   └── step[1-4]_*.py      # Individual pipeline steps
│   ├── prompts/                 # Prompt templates
│   └── utils/                   # Shared utilities
│
├── solver_engine/               # Symbolic solver implementations
│   └── src/symbolic_solvers/
│       ├── pyke_solver/        # Logic Programming solver
│       ├── fol_solver/         # First-Order Logic (Prover9)
│       └── z3_solver/          # SAT solver (Z3)
│
├── data/                        # Datasets
│   ├── ProntoQA/               # 500 samples (True/False)
│   ├── ProofWriter/            # 300 samples (True/False/Unknown)
│   └── LogicalDeduction/       # 300 samples (5 options)
│
└── results/                     # Output directory
    └── {model}/{dataset}/{method}/
        ├── w_adaptive_order/    # With reordering
        └── wo_adaptive_order/   # Without reordering
```

## How to Run

### Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt

# Set permissions for Prover9 binaries (if using solver approach)
chmod +x solver_engine/src/symbolic_solvers/Prover9/bin/*
```
