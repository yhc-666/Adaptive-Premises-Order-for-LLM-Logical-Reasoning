#!/usr/bin/env python3
"""
Step 2: Translate for Solver
Translates the reordered logic problem to symbolic language for external solvers
Adapted from translate_solve/step1_translate.py with prompts extracted to files
"""

import argparse
import json
import os
from this import d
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


def get_symbolic_language(dataset: str) -> str:
    """
    Get the symbolic language for a dataset based on overall_task.md line 9

    Args:
        dataset: Dataset name

    Returns:
        Symbolic language (LP/FOL/SAT)
    """
    mapping = {
        'ProntoQA': 'LP',
        'ProofWriter': 'FOL',
        'LogicalDeduction': 'SAT'
    }
    return mapping.get(dataset, 'LP')


def build_complete_prompt_template(role_description: str, dataset: str) -> str:
    """
    Build the complete prompt template based on dataset

    Args:
        role_description: The role description prompt loaded from file
        dataset: Dataset name

    Returns:
        Complete prompt template with placeholders
    """
    if dataset == 'LogicalDeduction':
        # LogicalDeduction includes options in the prompt
        base_template = """Context:
{context}

Question:
{question}

Options:
{options}

{role_description}"""
    else:
        # ProntoQA and ProofWriter don't include options
        base_template = """Context:
{context}

Question:
{question}

{role_description}"""

    return base_template.replace('{role_description}', role_description)


def translate_to_symbolic(
    llm_helper: LLMHelper,
    context: str,
    question: str,
    options: List[str],
    prompt_template: str,
    dataset: str
) -> str:
    """
    Translate natural language to symbolic language using LLM

    Args:
        llm_helper: LLM helper instance
        context: Context (reordered or original)
        question: Question text
        options: List of options (if applicable)
        prompt_template: Complete prompt template
        dataset: Dataset name

    Returns:
        Translated symbolic representation
    """
    # Format the prompt based on dataset
    if dataset == 'LogicalDeduction':
        # Include options for LogicalDeduction
        options_str = '\n'.join(options)
        prompt = prompt_template.replace('{context}', context)
        prompt = prompt.replace('{question}', question)
        prompt = prompt.replace('{options}', options_str)
    else:
        # ProntoQA and ProofWriter don't use options in translation
        prompt = prompt_template.replace('{context}', context)
        prompt = prompt.replace('{question}', question)

    # Generate translation
    response = llm_helper.generate(
        system_prompt="You are an expert in translating natural language logic problems to symbolic languages for automated solvers.",
        user_prompt=prompt
    )

    return response.strip()


def process_translation(
    data: List[Dict],
    llm_helper: LLMHelper,
    prompt_dir: str
) -> List[Dict]:
    """
    Process translation for all items

    Args:
        data: List of problem items from step1
        llm_helper: LLM helper instance
        prompt_dir: Directory containing prompt templates

    Returns:
        List of items with added translation
    """
    results = []

    for item in tqdm(data, desc="Translating to symbolic language"):
        # Copy all existing fields
        result = dict(item)

        # Determine dataset and symbolic language
        dataset = item.get('dataset', detect_dataset(item))
        sl = get_symbolic_language(dataset)

        # Determine prompt file based on dataset
        if dataset == 'ProntoQA':
            prompt_file = 'translate-prontoqa.txt'
        elif dataset == 'ProofWriter':
            prompt_file = 'translate-proofwriter.txt'
        elif dataset == 'LogicalDeduction':
            prompt_file = 'translate-logideduct.txt'
        else:
            print(f"Warning: Unknown dataset {dataset}, defaulting to ProntoQA prompt")
            prompt_file = 'translate-prontoqa.txt'

        # Load appropriate prompt template (role description)
        prompt_path = os.path.join(prompt_dir, prompt_file)
        role_description = load_prompt_template(prompt_path)

        # Build complete prompt template
        complete_prompt = build_complete_prompt_template(role_description, dataset)

        # Translate using reordered_context
        try:
            translation = translate_to_symbolic(
                llm_helper,
                result['reordered_context'],
                result['question'],
                result.get('options', []),
                complete_prompt,
                dataset
            )
            result['translated'] = translation
            result['symbolic_language'] = sl
        except Exception as e:
            print(f"Error translating item {result.get('id', 'unknown')}: {e}")
            result['translated'] = ""
            result['symbolic_language'] = sl

        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description='Step 2: Translate - Convert to symbolic language for solver')

    # Input/output arguments
    parser.add_argument('--input_file', type=str, default='results/deepseek-chat/ProntoQA/solver/w_adaptive_order/step1_adaptive.json',
                        help='Input JSON file from step1_adaptive_order')
    parser.add_argument('--output_file', type=str, default='results/deepseek-chat/ProntoQA/solver/w_adaptive_order/step2_translate.json',
                        help='Output JSON file path')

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
    data = load_data(args.input_file)
    print(f"Loaded {len(data)} items")

    # Initialize LLM helper
    llm_helper = LLMHelper(
        api_key=args.openai_api_key,
        base_url=args.openai_base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )

    # Process translation
    print("Processing translations...")
    # Hardcode prompt directory for solver
    prompt_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'prompts',
        'solver'
    )
    results = process_translation(data, llm_helper, prompt_dir)

    # Save results
    print(f"Saving results to {args.output_file}")
    save_data(args.output_file, results)
    print(f"Successfully translated {len(results)} items")


if __name__ == '__main__':
    main()