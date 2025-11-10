#!/usr/bin/env python3
"""
Step 1: Adaptive Order for Solver
Optionally reorders premises in the context to improve logical reasoning for external solvers
"""

import argparse
import json
import os
from tqdm import tqdm
from typing import Dict, List
import sys

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.llm_helper import LLMHelper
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


def load_prompt_template(prompt_file: str) -> str:
    """Load prompt template from file"""
    with open(prompt_file, 'r') as f:
        return f.read()


def reorder_context(llm_helper: LLMHelper, context: str, question: str, options: List[str], prompt_template: str) -> str:
    """
    Reorder premises in the context using LLM based on the specific question

    Args:
        llm_helper: LLM helper instance
        context: Original context string
        question: Question to be answered
        options: List of answer options
        prompt_template: Prompt template for reordering

    Returns:
        Reordered context string
    """
    # Replace placeholders in prompt template
    prompt = prompt_template.replace('{context}', context)
    prompt = prompt.replace('{question}', question)
    options_str = '\n'.join(options) if options else 'N/A'
    prompt = prompt.replace('{options}', options_str)

    # Generate reordered context
    response = llm_helper.generate(
        system_prompt="You are an expert in logical reasoning and premise organization for symbolic solver processing.",
        user_prompt=prompt
    )

    # Extract and clean the response
    response = response.strip()

    # Remove any markdown formatting if present
    if response.startswith('```'):
        lines = response.split('\n')
        response = '\n'.join(lines[1:-1] if lines[-1] == '```' else lines[1:])

    return response


def process_adaptive_order(
    data: List[Dict],
    llm_helper: LLMHelper,
    adaptive: bool,
    prompt_file: str
) -> List[Dict]:
    """
    Process adaptive ordering for all items

    Args:
        data: List of problem items
        llm_helper: LLM helper instance
        adaptive: Whether to apply adaptive reordering
        prompt_file: Path to prompt template file

    Returns:
        List of processed items with reordered context
    """
    results = []

    # Load prompt template if adaptive is enabled
    prompt_template = load_prompt_template(prompt_file) if adaptive else None

    for item in tqdm(data, desc="Processing adaptive order"):
        # Create result item with required fields
        result = {
            'id': item.get('id', ''),
            'context': item.get('context', ''),
            'reordered_context': '',
            'question': item.get('question', ''),
            'options': item.get('options', []),
            'gold_answer': item.get('answer', ''),
            'dataset': detect_dataset(item)
        }

        if adaptive:
            # Apply adaptive reordering using LLM
            try:
                result['reordered_context'] = reorder_context(
                    llm_helper,
                    result['context'],
                    result['question'],
                    result['options'],
                    prompt_template
                )
            except Exception as e:
                print(f"Error reordering item {result['id']}: {e}")
                # Fallback to original context on error
                result['reordered_context'] = result['context']
        else:
            # Simply copy the original context
            result['reordered_context'] = result['context']

        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description='Step 1: Adaptive Order - Reorder premises for better solver processing')

    # Input/output arguments
    parser.add_argument('--input_file', type=str, default='data/ProntoQA/dev.json',
                        help='Input JSON file with logic problems')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Base output directory')

    # Adaptive reordering arguments
    parser.add_argument('--adaptive',
                        default=True,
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

    args = parser.parse_args()

    # Load input data
    print(f"Loading data from {args.input_file}")
    data = load_data(args.input_file)[:2]
    print(f"Loaded {len(data)} items")

    # Detect dataset from first item
    dataset_name = detect_dataset(data[0]) if data else 'unknown'
    print(f"Detected dataset: {dataset_name}")

    # Initialize LLM helper
    llm_helper = LLMHelper(
        api_key=args.openai_api_key,
        base_url=args.openai_base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )

    # Determine prompt file path (hardcoded for solver)
    prompt_file = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'prompts',
        'solver',
        'adaptive-order.txt'
    )

    # Process adaptive ordering
    print(f"Processing with adaptive={'enabled' if args.adaptive else 'disabled'}")
    results = process_adaptive_order(data, llm_helper, args.adaptive, prompt_file)

    # Determine output path
    adaptive_dir = 'w_adaptive_order' if args.adaptive else 'wo_adaptive_order'
    output_path = os.path.join(
        args.output_dir,
        args.model,
        dataset_name,
        'solver',  # Hardcoded for solver method
        adaptive_dir,
        'step1_adaptive.json'
    )

    # Save results
    print(f"Saving results to {output_path}")
    save_data(output_path, results)
    print(f"Successfully processed {len(results)} items")


if __name__ == '__main__':
    main()