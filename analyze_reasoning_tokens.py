#!/usr/bin/env python3
"""
Script to analyze reasoning token consumption across datasets with and without adaptive order.
Compares token usage in reasoning for ProofWriter, LogicalDeduction, and ProntoQA datasets.
"""

import json
import os
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import tiktoken
except ImportError:
    print("Installing tiktoken...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'tiktoken'])
    import tiktoken


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in text using tiktoken."""
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def load_evaluation_data(file_path: Path) -> List[Dict]:
    """Load evaluation data from JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []


def calculate_token_statistics(data: List[Dict]) -> Tuple[float, float, int, int, List[int]]:
    """Calculate token statistics for reasoning field."""
    token_counts = []

    for item in data:
        if 'reasoning' in item and item['reasoning']:
            tokens = count_tokens(item['reasoning'])
            token_counts.append(tokens)

    if not token_counts:
        return 0, 0, 0, 0, []

    avg_tokens = statistics.mean(token_counts)
    std_tokens = statistics.stdev(token_counts) if len(token_counts) > 1 else 0
    min_tokens = min(token_counts)
    max_tokens = max(token_counts)

    return avg_tokens, std_tokens, min_tokens, max_tokens, token_counts


def analyze_dataset(base_path: Path, model: str, dataset: str) -> Dict:
    """Analyze token usage for a single dataset."""
    results = {}

    # Paths for with and without adaptive order
    w_path = base_path / model / dataset / "cot" / "w_adaptive_order" / "step4_evaluate.json"
    wo_path = base_path / model / dataset / "cot" / "wo_adaptive_order" / "step4_evaluate.json"

    # Load data
    w_data = load_evaluation_data(w_path)
    wo_data = load_evaluation_data(wo_path)

    # Calculate statistics
    w_avg, w_std, w_min, w_max, w_tokens = calculate_token_statistics(w_data)
    wo_avg, wo_std, wo_min, wo_max, wo_tokens = calculate_token_statistics(wo_data)

    results['w_adaptive'] = {
        'count': len(w_data),
        'avg_tokens': w_avg,
        'std_tokens': w_std,
        'min_tokens': w_min,
        'max_tokens': w_max,
        'total_tokens': sum(w_tokens),
        'all_tokens': w_tokens
    }

    results['wo_adaptive'] = {
        'count': len(wo_data),
        'avg_tokens': wo_avg,
        'std_tokens': wo_std,
        'min_tokens': wo_min,
        'max_tokens': wo_max,
        'total_tokens': sum(wo_tokens),
        'all_tokens': wo_tokens
    }

    # Calculate reduction
    if wo_avg > 0:
        reduction_percent = ((wo_avg - w_avg) / wo_avg) * 100
        reduction_per_question = wo_avg - w_avg
    else:
        reduction_percent = 0
        reduction_per_question = 0

    results['reduction'] = {
        'percent': reduction_percent,
        'tokens_per_question': reduction_per_question,
        'total_tokens_saved': results['wo_adaptive']['total_tokens'] - results['w_adaptive']['total_tokens']
    }

    return results


def print_results(results: Dict[str, Dict]):
    """Print formatted analysis results."""
    print("=" * 60)
    print(" " * 15 + "Token Analysis Results")
    print("=" * 60)
    print()

    total_saved = 0
    weighted_reduction = 0
    total_questions = 0

    for dataset, stats in results.items():
        print(f"{dataset} Dataset:")
        print("-" * 40)

        # With adaptive order
        w = stats['w_adaptive']
        print(f"  With Adaptive Order:")
        print(f"    - Total questions: {w['count']}")
        print(f"    - Average tokens: {w['avg_tokens']:.2f}")
        print(f"    - Std deviation: {w['std_tokens']:.2f}")
        print(f"    - Min/Max: {w['min_tokens']} / {w['max_tokens']}")
        print(f"    - Total tokens: {w['total_tokens']:,}")

        # Without adaptive order
        wo = stats['wo_adaptive']
        print(f"  Without Adaptive Order:")
        print(f"    - Total questions: {wo['count']}")
        print(f"    - Average tokens: {wo['avg_tokens']:.2f}")
        print(f"    - Std deviation: {wo['std_tokens']:.2f}")
        print(f"    - Min/Max: {wo['min_tokens']} / {wo['max_tokens']}")
        print(f"    - Total tokens: {wo['total_tokens']:,}")

        # Reduction
        r = stats['reduction']
        print(f"  Reduction with Adaptive Order:")
        if r['percent'] > 0:
            print(f"    - {r['percent']:.2f}% fewer tokens")
            print(f"    - {r['tokens_per_question']:.2f} tokens saved per question")
            print(f"    - {r['total_tokens_saved']:,} total tokens saved")
        else:
            print(f"    - {abs(r['percent']):.2f}% more tokens (negative reduction)")
            print(f"    - {abs(r['tokens_per_question']):.2f} tokens added per question")
            print(f"    - {abs(r['total_tokens_saved']):,} total tokens added")

        print()

        # Accumulate for overall summary
        total_saved += r['total_tokens_saved']
        weighted_reduction += r['percent'] * w['count']
        total_questions += w['count']

    # Overall summary
    print("=" * 60)
    print(" " * 18 + "Overall Summary")
    print("=" * 60)

    if total_questions > 0:
        avg_reduction = weighted_reduction / total_questions
        print(f"Average token reduction with adaptive order: {avg_reduction:.2f}%")
    else:
        print("No data available for overall summary")

    if total_saved > 0:
        print(f"Total tokens saved across all datasets: {total_saved:,}")
        print(f"Average tokens saved per question: {total_saved/total_questions:.2f}")
    else:
        print(f"Total tokens added across all datasets: {abs(total_saved):,}")
        print(f"Average tokens added per question: {abs(total_saved)/total_questions:.2f}")

    print("=" * 60)


def main():
    """Main function to run the analysis."""
    # Set base path
    base_path = Path("/Users/haochengyang/Desktop/adaptive-order/Awesome-LLM-logical-reasoning-main/results")
    model = "deepseek-chat"

    # Datasets to analyze
    datasets = ["ProofWriter", "LogicalDeduction", "ProntoQA"]

    # Analyze each dataset
    all_results = {}
    for dataset in datasets:
        print(f"Analyzing {dataset}...")
        results = analyze_dataset(base_path, model, dataset)
        all_results[dataset] = results

    # Print results
    print("\n")
    print_results(all_results)

    # Print token encoding information
    print("\nNote: Token counts are estimated using tiktoken with cl100k_base encoding")
    print("      (GPT-4/GPT-3.5-turbo compatible tokenizer)")


if __name__ == "__main__":
    main()