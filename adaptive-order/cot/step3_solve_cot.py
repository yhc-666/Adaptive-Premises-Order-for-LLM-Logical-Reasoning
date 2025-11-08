#!/usr/bin/env python3
"""
Step 3: Solve with COT
Uses Chain of Thought reasoning to solve the translated symbolic problem
"""

import argparse
import json
import os
import re
from tqdm import tqdm
from typing import Dict, List, Tuple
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


def extract_reasoning_and_answer(response: str) -> Tuple[str, str]:
    """
    Extract reasoning and final answer from LLM response

    Args:
        response: LLM response containing reasoning and final answer

    Returns:
        Tuple of (reasoning, final_answer)
    """
    reasoning = ""
    final_answer = ""

    # Try to extract reasoning section
    reasoning_match = re.search(r'### Reasoning\s*\n(.*?)(?=### Final Answer|$)', response, re.DOTALL)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()
    else:
        # If no explicit reasoning section, look for content before Final Answer
        pre_answer_match = re.search(r'^(.*?)(?=### Final Answer|$)', response, re.DOTALL)
        if pre_answer_match:
            reasoning = pre_answer_match.group(1).strip()

    # Try to extract final answer
    answer_match = re.search(r'### Final Answer\s*\n?\s*([A-E]|True|False|Unknown)', response, re.IGNORECASE)
    if answer_match:
        final_answer = answer_match.group(1).strip()
    else:
        # Try alternative patterns
        answer_match = re.search(r'(?:Final Answer|Answer):\s*([A-E]|True|False|Unknown)', response, re.IGNORECASE)
        if answer_match:
            final_answer = answer_match.group(1).strip()

    return reasoning, final_answer


def map_answer_to_option(answer: str, dataset: str) -> str:
    """
    Map the answer from COT to the appropriate option letter

    Args:
        answer: The answer from COT (True/False/Unknown/A/B/C/D/E)
        dataset: Dataset name to determine mapping

    Returns:
        Option letter (A/B/C/D/E)
    """
    answer = answer.strip().lower()

    if dataset == 'ProntoQA':
        # ProntoQA: True → A, False → B
        if answer == 'true':
            return 'A'
        elif answer == 'false':
            return 'B'
        else:
            # Default to B if unclear
            print(f"Warning: Unclear answer '{answer}' for ProntoQA, defaulting to B")
            return 'B'

    elif dataset == 'ProofWriter':
        # ProofWriter: True → A, False → B, Unknown → C
        if answer == 'true':
            return 'A'
        elif answer == 'false':
            return 'B'
        elif answer == 'unknown':
            return 'C'
        else:
            # Default to C if unclear
            print(f"Warning: Unclear answer '{answer}' for ProofWriter, defaulting to C")
            return 'C'

    elif dataset == 'LogicalDeduction':
        # LogicalDeduction: Direct A/B/C/D/E
        answer_upper = answer.upper()
        if answer_upper in ['A', 'B', 'C', 'D', 'E']:
            return answer_upper
        else:
            # Try to extract letter if present
            match = re.search(r'[A-E]', answer.upper())
            if match:
                return match.group()
            # Default to A if unclear
            print(f"Warning: Unclear answer '{answer}' for LogicalDeduction, defaulting to A")
            return 'A'

    else:
        # Unknown dataset, try to extract letter or default to A
        answer_upper = answer.upper()
        if answer_upper in ['A', 'B', 'C', 'D', 'E']:
            return answer_upper
        elif answer == 'true':
            return 'A'
        elif answer == 'false':
            return 'B'
        else:
            print(f"Warning: Unknown dataset {dataset} with answer '{answer}', defaulting to A")
            return 'A'


def solve_with_cot(
    llm_helper: LLMHelper,
    translated_question: str,
    prompt_template: str
) -> Tuple[str, str]:
    """
    Solve the translated question using Chain of Thought

    Args:
        llm_helper: LLM helper instance
        translated_question: The translated symbolic representation
        prompt_template: COT prompt template

    Returns:
        Tuple of (reasoning, raw_answer)
    """
    # Replace placeholder in prompt template
    prompt = prompt_template.replace('{translated_question}', translated_question)

    # Generate COT solution
    response = llm_helper.generate(
        system_prompt="You are an expert in logical reasoning and symbolic logic problem solving.",
        user_prompt=prompt
    )

    # Extract reasoning and answer
    reasoning, answer = extract_reasoning_and_answer(response)

    return reasoning, answer


def process_cot_solving(
    data: List[Dict],
    llm_helper: LLMHelper,
    prompt_dir: str
) -> List[Dict]:
    """
    Process COT solving for all items

    Args:
        data: List of problem items from step2
        llm_helper: LLM helper instance
        prompt_dir: Directory containing prompt templates

    Returns:
        List of items with added reasoning and final_answer
    """
    results = []

    for item in tqdm(data, desc="Solving with COT"):
        # Copy all existing fields
        result = dict(item)

        # Determine dataset
        dataset = item.get('dataset', detect_dataset(item))

        # Determine prompt file based on dataset
        if dataset == 'ProntoQA':
            prompt_file = 'solve-prontoqa.txt'
        elif dataset == 'ProofWriter':
            prompt_file = 'solve-proofwriter.txt'
        elif dataset == 'LogicalDeduction':
            prompt_file = 'solve-logideduct.txt'
        else:
            print(f"Warning: Unknown dataset {dataset}, defaulting to ProntoQA prompt")
            prompt_file = 'solve-prontoqa.txt'

        # Load appropriate prompt template
        prompt_path = os.path.join(prompt_dir, prompt_file)
        prompt_template = load_prompt_template(prompt_path)

        # Solve using COT
        try:
            translated_question = result.get('translated', '')
            if not translated_question:
                print(f"Warning: No translation found for item {result.get('id', 'unknown')}")
                result['reasoning'] = "No translation available"
                result['raw_answer'] = ""
                result['final_answer'] = "A"
            else:
                reasoning, raw_answer = solve_with_cot(
                    llm_helper,
                    translated_question,
                    prompt_template
                )
                result['reasoning'] = reasoning
                result['raw_answer'] = raw_answer  # Store raw answer for debugging

                # Map answer to option letter
                final_answer = map_answer_to_option(raw_answer, dataset)
                result['final_answer'] = final_answer

        except Exception as e:
            print(f"Error solving item {result.get('id', 'unknown')}: {e}")
            result['reasoning'] = f"Error: {str(e)}"
            result['raw_answer'] = ""
            result['final_answer'] = "A"  # Default answer

        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description='Step 3: Solve with COT - Use Chain of Thought reasoning')

    # Input/output arguments
    parser.add_argument('--input_file', type=str, required=True,
                        help='Input JSON file from step2_translate')
    parser.add_argument('--output_file', type=str, required=True,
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

    # Prompt directory
    parser.add_argument('--prompt_dir', type=str, default=None,
                        help='Directory containing prompt templates')

    args = parser.parse_args()

    # Set default prompt directory if not provided
    if args.prompt_dir is None:
        args.prompt_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'prompts',
            'cot'
        )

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

    # Process COT solving
    print("Processing COT solutions...")
    results = process_cot_solving(data, llm_helper, args.prompt_dir)

    # Save results
    print(f"Saving results to {args.output_file}")
    save_data(args.output_file, results)
    print(f"Successfully solved {len(results)} items")


if __name__ == '__main__':
    main()