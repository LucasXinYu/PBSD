import argparse
import json
import re
from pathlib import Path
from datasets import load_from_disk
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from tqdm import tqdm


def get_action_part(text: str) -> str:
    """Extract the Action and Action Input part from the completion or ground truth."""
    if not text:
        return ""
        
    # If the text is the raw JSON string from the test set (like "[{'Action': ...}]")
    if text.startswith("[{") and "'Action'" in text:
        import ast
        try:
            # Safely evaluate the string representation of a list of dicts
            # Since it mixes single and double quotes, json.loads often fails
            actions = ast.literal_eval(text)
            formatted_actions = []
            for action in actions:
                action_name = action.get('Action', '')
                action_input = action.get('Action_Input', '{}')
                formatted_actions.append(f"Action: {action_name}\nAction Input: {action_input}")
            return "\n".join(formatted_actions)
        except:
            pass
            
    idx = text.find("Action:")
    return text[idx:].strip() if idx != -1 else text.strip()


def grade_tooluse(predicted: str, ground_truth: str) -> bool:
    """
    Grade the predicted tooluse action against ground truth.
    We check if the predicted action string (ignoring whitespace and case) 
    contains or matches the ground truth action string.
    """
    if not predicted or not ground_truth:
        return False
        
    pred_action = get_action_part(predicted)
    gt_action = get_action_part(ground_truth)
    
    pred_norm = re.sub(r"\s+", "", pred_action).lower()
    gt_norm = re.sub(r"\s+", "", gt_action).lower()
    
    return bool(gt_norm and gt_norm in pred_norm)


def load_vllm_model(
    base_model_path: str,
    lora_adapter_path: str = None,
    gpu_memory_utilization: float = 0.9,
    tensor_parallel_size: int = 1,
    max_model_len: int = 8192,
):
    print(f"Loading model with vLLM from: {base_model_path}")

    llm_config = {
        "model": base_model_path,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "trust_remote_code": True,
        "max_model_len": max_model_len,
        "distributed_executor_backend": "mp",
        "enforce_eager": True,
    }

    if lora_adapter_path is not None:
        print(f"LoRA adapter path provided: {lora_adapter_path}")
        adapter_path = Path(lora_adapter_path) / "adapter_model.safetensors"
        if not adapter_path.exists():
            adapter_path = Path(lora_adapter_path) / "adapter_model.bin"

        if adapter_path.exists():
            print("LoRA weights found. Enabling LoRA support...")
            llm_config["enable_lora"] = True
            llm_config["max_lora_rank"] = 64
            llm_config["max_loras"] = 1
            llm_config["max_cpu_loras"] = 1
        else:
            print(f"Warning: No LoRA weights found at {lora_adapter_path}")
            lora_adapter_path = None

    llm = LLM(**llm_config)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    
    print("vLLM model loaded successfully!")
    return llm, tokenizer


def evaluate_tooluse(
    llm,
    tokenizer,
    dataset_path: str,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    output_file: str = None,
    lora_request=None,
):
    print(f"\n{'='*70}")
    print(f"EVALUATION CONFIGURATION - TOOLUSE")
    print(f"{'='*70}")
    print(f"Dataset: {dataset_path}")
    print(f"Temperature: {temperature}")
    print(f"Max New Tokens: {max_new_tokens}")
    print(f"{'='*70}\n")

    print(f"Loading ToolUse dataset from {dataset_path}...")
    dataset = load_from_disk(dataset_path)
    if "test" not in dataset:
        raise ValueError(f"Dataset at {dataset_path} does not contain a 'test' split!")
    
    test_dataset = dataset["test"]
    print(f"Evaluating on {len(test_dataset)} problems with vLLM batch inference...")

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )

    all_prompts = []
    ground_truths = []
    
    # Prepare all prompts
    for item in test_dataset:
        problem = item.get("problem", item.get("Question", ""))
        
        # Ensure we properly grab the 'solution' field which holds the ground truth
        solution = item.get("solution", "")
        if not solution:
            solution = item.get("Answer", "")
        
        messages = [{"role": "user", "content": problem}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        all_prompts.append(prompt)
        ground_truths.append(solution)

    # Batch Generate
    print("Starting batch generation...")
    if lora_request:
        outputs = llm.generate(all_prompts, sampling_params, lora_request=lora_request)
    else:
        outputs = llm.generate(all_prompts, sampling_params)

    # Grade
    results = []
    correct_count = 0

    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        gt = ground_truths[i]
        
        is_correct = grade_tooluse(generated_text, gt)
        if is_correct:
            correct_count += 1
            
        results.append({
            "problem": test_dataset[i].get("problem", ""),
            "ground_truth": gt,
            "prediction": generated_text,
            "correct": is_correct
        })

    accuracy = (correct_count / len(test_dataset)) * 100

    print(f"\n{'='*70}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*70}")
    print(f"Total problems: {len(test_dataset)}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"{'='*70}\n")

    # Save results
    if output_file:
        output_dir = Path(output_file).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "accuracy": accuracy,
                "correct_count": correct_count,
                "total": len(test_dataset),
                "results": results
            }, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_file}")

    return accuracy, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ToolUse dataset with vLLM")
    parser.add_argument("--model", type=str, required=True, help="Path to base model")
    parser.add_argument("--peft", type=str, default=None, help="Path to PEFT adapter")
    parser.add_argument("--dataset", type=str, default="./data_tooluse", help="Path to dataset")
    parser.add_argument("--output", type=str, default="output/eval/tooluse_results.json", help="Path to save results")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max new tokens to generate")
    
    args = parser.parse_args()
    
    # Load Model
    llm, tokenizer = load_vllm_model(
        base_model_path=args.model,
        lora_adapter_path=args.peft,
        tensor_parallel_size=args.tp
    )
    
    # Set up LoRA request if provided
    lora_request = None
    if args.peft is not None:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("tooluse_adapter", 1, args.peft)
        
    # Evaluate
    evaluate_tooluse(
        llm=llm,
        tokenizer=tokenizer,
        dataset_path=args.dataset,
        max_new_tokens=args.max_tokens,
        output_file=args.output,
        lora_request=lora_request
    )