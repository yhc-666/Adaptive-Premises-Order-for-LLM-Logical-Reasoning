#!/usr/bin/env python3
"""
Step 4: Evaluate
Evaluates the COT solving results by comparing final_answer with gold_answer
"""

import argparse
import json
import os
from typing import Dict, List
from collections import defaultdict
import sys

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset_detector import detect_dataset


def load_data(input_file: str) -> List[Dict]:
    """Load input data from JSON file"""
    with open(input_file, 'r') as f:
        return json.load(f)


def save_data(output_file: str, data: List[Dict]):
    """Save data to JSON file"""
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_text_report(output_file: str, report: str):
    """Save text report to file"""
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(report)


def evaluate_results(data: List[Dict]) -> List[Dict]:
    """
    Evaluate each item by comparing final_answer with gold_answer

    Args:
        data: List of problem items from step3

    Returns:
        List of items with added is_correct field
    """
    results = []

    for item in data:
        # Copy all existing fields
        result = dict(item)

        # Compare final_answer with gold_answer
        final_answer = result.get('final_answer', '').upper().strip()
        gold_answer = result.get('gold_answer', '').upper().strip()

        # Determine if the answer is correct
        is_correct = (final_answer == gold_answer)
        result['is_correct'] = is_correct

        results.append(result)

    return results


def generate_report(results: List[Dict], adaptive_mode: str) -> str:
    """
    Generate evaluation report with statistics

    Args:
        results: List of evaluated items
        adaptive_mode: Whether adaptive ordering was used

    Returns:
        Text report with statistics
    """
    # Group results by dataset
    dataset_results = defaultdict(list)
    for item in results:
        dataset = item.get('dataset', 'unknown')
        dataset_results[dataset].append(item)

    # Generate report
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("COT EVALUATION REPORT")
    report_lines.append(f"Mode: {adaptive_mode}")
    report_lines.append("=" * 60)
    report_lines.append("")

    # Overall statistics
    total_items = len(results)
    correct_items = sum(1 for r in results if r.get('is_correct', False))
    overall_accuracy = (correct_items / total_items * 100) if total_items > 0 else 0

    report_lines.append(f"Overall Results:")
    report_lines.append(f"  Total Items: {total_items}")
    report_lines.append(f"  Correct: {correct_items}")
    report_lines.append(f"  Incorrect: {total_items - correct_items}")
    report_lines.append(f"  Accuracy: {overall_accuracy:.2f}%")
    report_lines.append("")

    # Per-dataset statistics
    report_lines.append("Results by Dataset:")
    report_lines.append("-" * 40)

    for dataset in sorted(dataset_results.keys()):
        items = dataset_results[dataset]
        total = len(items)
        correct = sum(1 for item in items if item.get('is_correct', False))
        accuracy = (correct / total * 100) if total > 0 else 0

        report_lines.append(f"\n{dataset}:")
        report_lines.append(f"  Total: {total}")
        report_lines.append(f"  Correct: {correct}")
        report_lines.append(f"  Incorrect: {total - correct}")
        report_lines.append(f"  Accuracy: {accuracy:.2f}%")

        # Show some example errors (first 3)
        errors = [item for item in items if not item.get('is_correct', False)][:3]
        if errors:
            report_lines.append(f"  Sample Errors:")
            for error in errors:
                report_lines.append(f"    - ID: {error.get('id', 'unknown')}")
                report_lines.append(f"      Gold: {error.get('gold_answer', 'N/A')}")
                report_lines.append(f"      Predicted: {error.get('final_answer', 'N/A')}")
                report_lines.append(f"      Raw Answer: {error.get('raw_answer', 'N/A')}")

    report_lines.append("")
    report_lines.append("=" * 60)

    return "\n".join(report_lines)


def generate_detailed_report(results: List[Dict]) -> Dict:
    """
    Generate detailed evaluation report in JSON format

    Args:
        results: List of evaluated items

    Returns:
        Detailed report dictionary
    """
    # Group results by dataset
    dataset_results = defaultdict(list)
    for item in results:
        dataset = item.get('dataset', 'unknown')
        dataset_results[dataset].append(item)

    # Generate detailed report
    report = {
        'summary': {},
        'by_dataset': {},
        'errors': []
    }

    # Overall statistics
    total_items = len(results)
    correct_items = sum(1 for r in results if r.get('is_correct', False))

    report['summary'] = {
        'total_items': total_items,
        'correct': correct_items,
        'incorrect': total_items - correct_items,
        'accuracy': (correct_items / total_items) if total_items > 0 else 0
    }

    # Per-dataset statistics
    for dataset in dataset_results:
        items = dataset_results[dataset]
        total = len(items)
        correct = sum(1 for item in items if item.get('is_correct', False))

        report['by_dataset'][dataset] = {
            'total': total,
            'correct': correct,
            'incorrect': total - correct,
            'accuracy': (correct / total) if total > 0 else 0
        }

    # Collect all errors
    for item in results:
        if not item.get('is_correct', False):
            report['errors'].append({
                'id': item.get('id', 'unknown'),
                'dataset': item.get('dataset', 'unknown'),
                'gold_answer': item.get('gold_answer', 'N/A'),
                'predicted_answer': item.get('final_answer', 'N/A'),
                'raw_answer': item.get('raw_answer', 'N/A'),
                'question': item.get('question', 'N/A')
            })

    return report


def main():
    parser = argparse.ArgumentParser(description='Step 4: Evaluate - Assess COT solving accuracy')

    # Input/output arguments
    parser.add_argument('--input_file', type=str, default='results/deepseek-chat/LogicalDeduction/cot/w_adaptive_order/step3_solve.json',
                        help='Input JSON file from step3_solve_cot')
    parser.add_argument('--output_dir', type=str, default='results/deepseek-chat/LogicalDeduction/cot/w_adaptive_order',
                        help='Output directory for evaluation results')

    # Adaptive mode indicator
    parser.add_argument('--adaptive_mode', type=str, default='unknown',
                        help='Whether adaptive ordering was used (for reporting)')

    args = parser.parse_args()

    # Load input data
    print(f"Loading data from {args.input_file}")
    data = load_data(args.input_file)
    print(f"Loaded {len(data)} items")

    # Evaluate results
    print("Evaluating results...")
    results = evaluate_results(data)

    # Generate reports
    text_report = generate_report(results, args.adaptive_mode)
    detailed_report = generate_detailed_report(results)

    # Save evaluated results
    output_file = os.path.join(args.output_dir, 'step4_evaluate.json')
    print(f"Saving evaluated results to {output_file}")
    save_data(output_file, results)

    # Save text report
    report_file = os.path.join(args.output_dir, 'evaluation_report.txt')
    print(f"Saving text report to {report_file}")
    save_text_report(report_file, text_report)

    # Save detailed report
    detailed_file = os.path.join(args.output_dir, 'evaluation_detailed.json')
    print(f"Saving detailed report to {detailed_file}")
    save_data(detailed_file, detailed_report)

    # Print summary to console
    print("\n" + text_report)

    print(f"\nEvaluation complete! Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()