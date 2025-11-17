import json
from tqdm import tqdm
import os
import torch
import transformers
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime

import re
import string
from collections import Counter
import random

benchmarks = [
    "2wikimqa.jsonl",
    "multifieldqa_en.jsonl",
    "qasper.jsonl",
    "hotpotqa.jsonl",
]

def normalize_answer(s):
    """Lower, remove punctuation, articles, and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    """Compute F1 score from the WikiMQA script."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    # yes/no/noanswer special handling
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall

def evaluate_single(pred, golds, context_length, benchmark):
    # golds can be a single string or a list of strings
    if not isinstance(golds, list):
        golds = [golds]

    best_f1 = 0.0
    best_p = 0.0
    best_r = 0.0

    for g in golds:
        f1, p, r = f1_score(pred, g)
        if f1 > best_f1:
            best_f1, best_p, best_r = f1, p, r

    return {
        "context_length": context_length,
        "benchmark": benchmark,
        "f1": best_f1,
        "precision": best_p,
        "recall": best_r,
        "total": 1,
    }

def construct_prompt_context(data, jsonl):
    prompt = ""
    context = ""
    if jsonl:
        prompt += (
            "Answer the question based on the given passages.\n"
            "Only give me the answer and do not output any other words.\n"
            "The following are given passages.\n"
        )
        prompt += data['context']
        context += data['context']
        prompt += (
            "\nAnswer the question based on the given passages. "
            "Only give me the answer and do not output any other words.\n"
        )
        prompt += f"Question: {data['input']}\nAnswer: "
    else:
        prompt += (
            "Answer the question based on the given passages.\n"
            "Only give me the answer and do not output any other words.\n"
            "The following are given passages.\n"
        )
        for title, sentences in data["context"]:
            joined = " ".join(sentences)
            prompt += joined + " "
            context += joined + " "
        prompt += (
            "\nAnswer the question based on the given passages. "
            "Only give me the answer and do not output any other words.\n"
        )
        prompt += f"Question: {data['question']}\nAnswer: "
    return prompt, context

if __name__ == "__main__":
    # For reproducible sampling
    random.seed(711)

    # Set up device and dtype
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"Using device: {device} | dtype: {dtype}")

    # Set up model, tokenizer, log path
    model_id = "state-spaces/mamba-(input)-hf"
    all_data = []
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    log_path = "results.txt"
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    results_json_path = "full_results.json"
    print(f'working on {model_id}')
    with open(log_path, "w", encoding="utf-8") as f:
        for benchmark in benchmarks:
            # get separate metrics for each benchmark
            metrics = {"f1": 0, "precision": 0, "recall": 0, "total": 0, "context_length": 0}
            
            # load data
            jsonl = benchmark.endswith(".jsonl")
            if jsonl:
                with open(benchmark, 'r', encoding="utf-8") as f2:
                    data = [json.loads(line) for line in f2]
            else:
                with open(benchmark, 'r', encoding="utf-8") as f2:
                    data = json.load(f2)

            N = len(data)

            total_context_tokens = 0
            total_prompt_tokens = 0

            for d in tqdm(data, desc=f"Evaluating {benchmark}"):
                # Construct prompt and context
                prompt, context = construct_prompt_context(d, jsonl)
                prompt_tokens = len(tok.tokenize(prompt))
                context_tokens = len(tok.tokenize(context))
                total_context_tokens += context_tokens
                total_prompt_tokens += prompt_tokens

                # Get model output
                gen_kwargs = dict(max_new_tokens=128, eos_token_id=tok.eos_token_id)
                inputs = tok(prompt, return_tensors="pt").to(device)
                input_length = inputs.input_ids.shape[1]

                with torch.no_grad():
                    outs = model.generate(**inputs, **gen_kwargs)

                generated_tokens = outs[0][input_length:]
                answer = tok.decode(generated_tokens, skip_special_tokens=True)

                # Ground truth
                if jsonl:
                    actual = d['answers']
                else:
                    actual = d['answer']

                # Evaluate model output vs actual output
                eval_metrics = evaluate_single(answer, actual, context_tokens, benchmark)
                for k in metrics:
                    metrics[k] += eval_metrics[k]

                all_data.append(eval_metrics)

                print(f"\nf1 on {benchmark} so far: {metrics['f1'] / metrics['total']}")

            # Finalize metrics for this benchmark
            for k in metrics:
                if k != "total":
                    metrics[k] = metrics[k] / metrics["total"]
                f.write(f"\n{k} for {benchmark}: {metrics[k]}\n")
                print(f"{k} for {benchmark}: {metrics[k]}")

            avg_context = total_context_tokens / N if N > 0 else 0.0
            avg_prompt = total_prompt_tokens / N if N > 0 else 0.0

            f.write(f"\nAverage context tokens for {benchmark}: {avg_context}\n")
            f.write(f"Average prompt tokens for {benchmark}: {avg_prompt}\n")
            print(f"Average context tokens for {benchmark}: {avg_context}")
            print(f"Average prompt tokens for {benchmark}: {avg_prompt}")

            with open(results_json_path, "w", encoding="utf-8") as f_json:
                json.dump(all_data, f_json, indent=4)
    print(f'finished {model_id}')