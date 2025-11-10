#!/usr/bin/env python3
"""
Unified pipeline runner for Solver method
Runs all four stages automatically: Adaptive Order -> Translate -> Solve -> Evaluate
"""

import argparse
import json
import os
import sys
import time
import subprocess
from typing import Dict, List, Optional
from tqdm import tqdm

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.llm_helper import LLMHelper
from utils.dataset_detector import detect_dataset


def load_and_sample_data(input_file: str, n_samples: Optional[int] = None) -> List[Dict]:
    """
    Load data from JSON file and optionally sample

    Args:
        input_file: Path to input JSON file
        n_samples: Optional number of samples to take

    Returns:
        List of data items
    """
    with open(input_file, 'r') as f:
        data = json.load(f)

    if n_samples is not None and n_samples < len(data):
        print(f"Sampling {n_samples} items from {len(data)} total")
        data = data[:n_samples]

    return data


def create_output_structure(output_dir: str, model: str, dataset: str, adaptive: bool) -> str:
    """
    Create output directory structure and return the path

    Args:
        output_dir: Base output directory
        model: Model name
        dataset: Dataset name
        adaptive: Whether adaptive ordering is enabled

    Returns:
        Path to the output directory
    """
    adaptive_dir = 'w_adaptive_order' if adaptive else 'wo_adaptive_order'
    output_path = os.path.join(
        output_dir,
        model,
        dataset,
        'solver',
        adaptive_dir
    )
    os.makedirs(output_path, exist_ok=True)
    return output_path


def run_command(cmd: str) -> int:
    """Run a shell command and return exit code"""
    print(f"Running: {cmd}")
    print("-" * 60)
    # Don't capture output to avoid deadlock and show real-time progress
    result = subprocess.run(cmd, shell=True)
    print("-" * 60)
    if result.returncode != 0:
        print(f"Command failed with return code: {result.returncode}")
    return result.returncode


def run_full_pipeline(args) -> None:
    """
    Run the complete solver pipeline

    Args:
        args: Command line arguments
    """
    print("\n" + "="*60)
    print("STARTING SOLVER PIPELINE")
    print("="*60)

    # Step 0: Load and prepare data
    print(f"\n📂 Loading data from {args.input_file}")
    data = load_and_sample_data(args.input_file, args.n_samples)
    print(f"✓ Loaded {len(data)} items")

    # Detect dataset
    dataset_name = detect_dataset(data[0]) if data else 'unknown'
    print(f"📊 Detected dataset: {dataset_name}")

    # Determine symbolic language based on dataset
    sl_mapping = {
        'ProntoQA': 'LP',
        'ProofWriter': 'FOL',
        'LogicalDeduction': 'SAT'
    }
    symbolic_language = sl_mapping.get(dataset_name, 'LP')
    print(f"🔤 Using symbolic language: {symbolic_language}")

    # Create output structure
    output_path = create_output_structure(args.output_dir, args.model, dataset_name, args.adaptive)
    print(f"📁 Output directory: {output_path}")

    # Get base directory for script paths
    solver_dir = os.path.dirname(os.path.abspath(__file__))

    # Step 1: Adaptive Order
    print("\n" + "-"*60)
    print("STEP 1: ADAPTIVE ORDER")
    print("-"*60)
    print(f"Mode: {'Adaptive reordering enabled' if args.adaptive else 'No reordering (original order)'}")

    step1_output = os.path.join(output_path, 'step1_adaptive.json')
    cmd1 = f"""python {solver_dir}/step1_adaptive_order.py \
        --input_file {args.input_file} \
        --output_dir {args.output_dir} \
        --adaptive {str(args.adaptive).lower()} \
        --openai_api_key {args.openai_api_key} \
        --openai_base_url {args.openai_base_url} \
        --model {args.model} \
        --temperature {args.temperature} \
        --max_tokens {args.max_tokens}"""

    if run_command(cmd1) != 0:
        print("❌ Error in Step 1")
        sys.exit(1)
    print(f"✓ Saved to step1_adaptive.json")

    # Step 2: Translate
    print("\n" + "-"*60)
    print("STEP 2: TRANSLATE TO SYMBOLIC LANGUAGE")
    print("-"*60)

    step2_output = os.path.join(output_path, 'step2_translate.json')
    cmd2 = f"""python {solver_dir}/step2_translate.py \
        --input_file {step1_output} \
        --output_file {step2_output} \
        --openai_api_key {args.openai_api_key} \
        --openai_base_url {args.openai_base_url} \
        --model {args.model} \
        --temperature {args.temperature} \
        --max_tokens {args.max_tokens}"""

    if run_command(cmd2) != 0:
        print("❌ Error in Step 2")
        sys.exit(1)
    print(f"✓ Saved translated items to step2_translate.json")

    # Step 3: Solve with External Solver
    print("\n" + "-"*60)
    print(f"STEP 3: SOLVE WITH EXTERNAL SOLVER ({symbolic_language})")
    print("-"*60)

    step3_output = os.path.join(output_path, 'step3_solve.json')
    cmd3 = f"""python {solver_dir}/step3_solve.py \
        --input_file {step2_output} \
        --output_file {step3_output} \
        --sl {symbolic_language}"""

    if run_command(cmd3) != 0:
        print("❌ Error in Step 3")
        sys.exit(1)
    print(f"✓ Saved solved items to step3_solve.json")

    # Step 4: Evaluate
    print("\n" + "-"*60)
    print("STEP 4: EVALUATE RESULTS")
    print("-"*60)

    # Save evaluation results
    eval_output = os.path.join(output_path, 'step4_evaluate.txt')
    eval_detailed = os.path.join(output_path, 'step4_evaluate_detailed.json')

    cmd4 = f"""python {solver_dir}/step4_evaluate.py \
        --input_file {step3_output} \
        --output_file {eval_output} \
        --detailed_output {eval_detailed}"""

    if run_command(cmd4) != 0:
        print("❌ Error in Step 4")
        sys.exit(1)
    print(f"✓ Evaluation complete")

    # Display summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)

    # Read and display evaluation results
    if os.path.exists(eval_output):
        with open(eval_output, 'r') as f:
            print(f.read())

    print(f"\n📊 All results saved to: {output_path}")
    print(f"   - step1_adaptive.json")
    print(f"   - step2_translate.json")
    print(f"   - step3_solve.json")
    print(f"   - step4_evaluate.txt")
    print(f"   - step4_evaluate_detailed.json")


def main():
    parser = argparse.ArgumentParser(
        description='Run complete Solver pipeline: Adaptive Order -> Translate -> Solve -> Evaluate'
    )

    # Required arguments
    parser.add_argument('--input_file', type=str, default='data/ProntoQA/dev.json',
                        help='Input JSON file with logic problems')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Base output directory for results')

    # Adaptive ordering
    parser.add_argument('--adaptive',
                        default=False,
                        help='Enable adaptive reordering (True/False)')

    # LLM configuration
    parser.add_argument('--openai_api_key', type=str, default='sk-81c7577b681e483dbbb2b5e466db3688',
                        help='OpenAI API key')
    parser.add_argument('--openai_base_url', type=str, default='https://api.deepseek.com/v1',
                        help='OpenAI API base URL')
    parser.add_argument('--model', type=str, default='deepseek-chat',
                        help='Model name')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='Temperature for LLM generation')
    parser.add_argument('--max_tokens', type=int, default=4000,
                        help='Max tokens for LLM generation')

    # Optional sampling
    parser.add_argument('--n_samples', type=int, default=2,
                        help='Limit to N samples for testing (default: use all data)')

    args = parser.parse_args()

    # Validate input file exists
    if not os.path.exists(args.input_file):
        # Try relative to project root
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        args.input_file = os.path.join(project_root, args.input_file)
        if not os.path.exists(args.input_file):
            print(f"Error: Input file not found: {args.input_file}")
            sys.exit(1)

    # Run pipeline
    try:
        start_time = time.time()
        run_full_pipeline(args)
        elapsed_time = time.time() - start_time
        print(f"\n⏱️  Total execution time: {elapsed_time:.1f} seconds")
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()