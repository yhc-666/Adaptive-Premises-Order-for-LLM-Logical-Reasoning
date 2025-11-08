#!/usr/bin/env python3
"""
Test script to verify the COT pipeline works end-to-end
Tests with a small sample from each dataset
"""

import os
import sys
import json
import subprocess
from typing import List, Dict


def run_command(cmd: str) -> int:
    """Run a shell command and return exit code"""
    print(f"\n{'='*60}")
    print(f"Running: {cmd}")
    print('='*60)
    result = subprocess.run(cmd, shell=True)
    return result.returncode


def sample_data(input_file: str, output_file: str, n_samples: int = 3):
    """Create a sample file with n items from input file"""
    with open(input_file, 'r') as f:
        data = json.load(f)

    # Take first n samples
    sample = data[:n_samples]

    # Save sample
    with open(output_file, 'w') as f:
        json.dump(sample, f, indent=2)

    print(f"Created sample with {len(sample)} items at {output_file}")
    return len(sample)


def main():
    # Configuration
    datasets = ['ProntoQA', 'ProofWriter', 'LogicalDeduction']
    n_samples = 2  # Small sample for quick testing
    adaptive_modes = [True, False]  # Test both adaptive and non-adaptive

    # Base paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cot_dir = os.path.join(base_dir, 'cot')
    data_dir = os.path.join(os.path.dirname(base_dir), 'data')
    results_dir = 'results'

    print(f"Testing COT pipeline implementation")
    print(f"Base directory: {base_dir}")
    print(f"Data directory: {data_dir}")

    # Test each dataset
    for dataset in datasets[:1]:  # Test only ProntoQA for now
        print(f"\n{'#'*60}")
        print(f"Testing dataset: {dataset}")
        print('#'*60)

        # Create sample data file
        input_file = os.path.join(data_dir, dataset, 'dev.json')
        if not os.path.exists(input_file):
            print(f"Warning: Dataset file not found: {input_file}")
            continue

        sample_file = f'test_sample_{dataset}.json'
        sample_size = sample_data(input_file, sample_file, n_samples)

        # Test both adaptive modes
        for adaptive in adaptive_modes:
            adaptive_str = 'w_adaptive_order' if adaptive else 'wo_adaptive_order'
            print(f"\n{'='*60}")
            print(f"Testing {dataset} with adaptive={adaptive}")
            print('='*60)

            # Step 1: Adaptive Order
            print("\n>>> Step 1: Adaptive Order")
            cmd1 = f"""python {cot_dir}/step1_adaptive_order.py \
                --input_file {sample_file} \
                --output_dir {results_dir} \
                --adaptive {adaptive} \
                --method cot"""

            if run_command(cmd1) != 0:
                print(f"Error in step 1 for {dataset} with adaptive={adaptive}")
                continue

            # Determine output paths
            step1_output = os.path.join(
                results_dir, 'deepseek-chat', dataset, 'cot',
                adaptive_str, 'step1_adaptive.json'
            )

            # Step 2: Translate
            print("\n>>> Step 2: Translate")
            step2_output = os.path.join(
                results_dir, 'deepseek-chat', dataset, 'cot',
                adaptive_str, 'step2_translate.json'
            )

            cmd2 = f"""python {cot_dir}/step2_translate.py \
                --input_file {step1_output} \
                --output_file {step2_output}"""

            if run_command(cmd2) != 0:
                print(f"Error in step 2 for {dataset} with adaptive={adaptive}")
                continue

            # Step 3: Solve with COT
            print("\n>>> Step 3: Solve with COT")
            step3_output = os.path.join(
                results_dir, 'deepseek-chat', dataset, 'cot',
                adaptive_str, 'step3_solve.json'
            )

            cmd3 = f"""python {cot_dir}/step3_solve_cot.py \
                --input_file {step2_output} \
                --output_file {step3_output}"""

            if run_command(cmd3) != 0:
                print(f"Error in step 3 for {dataset} with adaptive={adaptive}")
                continue

            # Step 4: Evaluate
            print("\n>>> Step 4: Evaluate")
            eval_output_dir = os.path.join(
                results_dir, 'deepseek-chat', dataset, 'cot', adaptive_str
            )

            cmd4 = f"""python {cot_dir}/step4_evaluate.py \
                --input_file {step3_output} \
                --output_dir {eval_output_dir} \
                --adaptive_mode {adaptive_str}"""

            if run_command(cmd4) != 0:
                print(f"Error in step 4 for {dataset} with adaptive={adaptive}")
                continue

            print(f"\n✓ Successfully tested {dataset} with adaptive={adaptive}")

            # Read and display evaluation results
            eval_report_file = os.path.join(eval_output_dir, 'evaluation_report.txt')
            if os.path.exists(eval_report_file):
                print("\nEvaluation Report:")
                with open(eval_report_file, 'r') as f:
                    print(f.read())

        # Clean up sample file
        if os.path.exists(sample_file):
            os.remove(sample_file)
            print(f"\nCleaned up sample file: {sample_file}")

    print(f"\n{'#'*60}")
    print("Pipeline testing complete!")
    print('#'*60)


if __name__ == '__main__':
    main()