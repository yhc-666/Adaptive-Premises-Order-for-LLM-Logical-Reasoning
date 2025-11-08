#!/usr/bin/env python3
"""
Unified pipeline runner for COT (Chain of Thought) method
Runs all four stages automatically: Adaptive Order -> Translate -> Solve -> Evaluate
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional
from tqdm import tqdm

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.llm_helper import LLMHelper
from utils.dataset_detector import detect_dataset

# Import step modules
from step1_adaptive_order import process_adaptive_order, load_data as load_json, save_data as save_json
from step2_translate import process_translation
from step3_solve_cot import process_cot_solving
from step4_evaluate import evaluate_results, generate_report, generate_detailed_report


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
        'cot',
        adaptive_dir
    )
    os.makedirs(output_path, exist_ok=True)
    return output_path


def run_full_pipeline(args) -> None:
    """
    Run the complete COT pipeline

    Args:
        args: Command line arguments
    """
    print("\n" + "="*60)
    print("STARTING COT PIPELINE")
    print("="*60)

    # Step 0: Load and prepare data
    print(f"\n📂 Loading data from {args.input_file}")
    data = load_and_sample_data(args.input_file, args.n_samples)
    print(f"✓ Loaded {len(data)} items")

    # Detect dataset
    dataset_name = detect_dataset(data[0]) if data else 'unknown'
    print(f"📊 Detected dataset: {dataset_name}")

    # Create output structure
    output_path = create_output_structure(args.output_dir, args.model, dataset_name, args.adaptive)
    print(f"📁 Output directory: {output_path}")

    # Initialize LLM helper (shared across all stages)
    print(f"\n🤖 Initializing LLM helper with model: {args.model}")
    llm_helper = LLMHelper(
        api_key=args.openai_api_key,
        base_url=args.openai_base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )

    # Step 1: Adaptive Order
    print("\n" + "-"*60)
    print("STEP 1: ADAPTIVE ORDER")
    print("-"*60)
    print(f"Mode: {'Adaptive reordering enabled' if args.adaptive else 'No reordering (original order)'}")

    if args.adaptive:
        prompt_file = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'prompts', 'cot', 'adaptive-order.txt'
        )
        step1_results = process_adaptive_order(data, llm_helper, True, prompt_file)
    else:
        # Simply copy original context as reordered_context
        step1_results = []
        for item in data:
            result = {
                'id': item.get('id', ''),
                'context': item.get('context', ''),
                'reordered_context': item.get('context', ''),  # Copy original
                'question': item.get('question', ''),
                'options': item.get('options', []),
                'gold_answer': item.get('answer', ''),
                'dataset': dataset_name
            }
            step1_results.append(result)

    step1_output = os.path.join(output_path, 'step1_adaptive.json')
    save_json(step1_output, step1_results)
    print(f"✓ Saved {len(step1_results)} items to step1_adaptive.json")

    # Step 2: Translate
    print("\n" + "-"*60)
    print("STEP 2: TRANSLATE TO SYMBOLIC LANGUAGE")
    print("-"*60)

    prompt_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'prompts', 'cot'
    )
    step2_results = process_translation(step1_results, llm_helper, prompt_dir)

    step2_output = os.path.join(output_path, 'step2_translate.json')
    save_json(step2_output, step2_results)
    print(f"✓ Saved {len(step2_results)} translated items to step2_translate.json")

    # Step 3: Solve with COT
    print("\n" + "-"*60)
    print("STEP 3: SOLVE WITH CHAIN OF THOUGHT")
    print("-"*60)

    step3_results = process_cot_solving(step2_results, llm_helper, prompt_dir)

    step3_output = os.path.join(output_path, 'step3_solve.json')
    save_json(step3_output, step3_results)
    print(f"✓ Saved {len(step3_results)} solved items to step3_solve.json")

    # Step 4: Evaluate
    print("\n" + "-"*60)
    print("STEP 4: EVALUATE RESULTS")
    print("-"*60)

    step4_results = evaluate_results(step3_results)

    # Save evaluation results
    step4_output = os.path.join(output_path, 'step4_evaluate.json')
    save_json(step4_output, step4_results)

    # Generate and save reports
    adaptive_mode = 'w_adaptive_order' if args.adaptive else 'wo_adaptive_order'
    text_report = generate_report(step4_results, adaptive_mode)
    detailed_report = generate_detailed_report(step4_results)

    # Save text report
    report_file = os.path.join(output_path, 'evaluation_report.txt')
    with open(report_file, 'w') as f:
        f.write(text_report)

    # Save detailed report
    detailed_file = os.path.join(output_path, 'evaluation_detailed.json')
    save_json(detailed_file, detailed_report)

    print(f"✓ Evaluation complete")

    # Display summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(text_report)

    print(f"\n📊 All results saved to: {output_path}")
    print(f"   - step1_adaptive.json")
    print(f"   - step2_translate.json")
    print(f"   - step3_solve.json")
    print(f"   - step4_evaluate.json")
    print(f"   - evaluation_report.txt")
    print(f"   - evaluation_detailed.json")


def main():
    parser = argparse.ArgumentParser(
        description='Run complete COT pipeline: Adaptive Order -> Translate -> Solve -> Evaluate'
    )

    # Required arguments
    parser.add_argument('--input_file', type=str, default='data/LogicalDeduction/dev.json',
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
    parser.add_argument('--n_samples', type=int, default=20,
                        help='Limit to N samples for testing (default: use all data)')

    args = parser.parse_args()

    # Validate input file exists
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