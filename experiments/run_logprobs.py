"""
Logprob-based experiments on open-weight models.

Unlike the behavioral (prompting) approach used with the Anthropic API,
this script extracts actual next-token log-probabilities, giving precise
measurements without RLHF noise.

Usage:
    python run_logprobs.py --model Qwen/Qwen2.5-3B-Instruct --output results/
    python run_logprobs.py --model meta-llama/Llama-3.1-8B --output results/
"""

import argparse
import json
import os
import csv
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def get_next_token_probs(model, tokenizer, text, top_k=20, device="cuda"):
    """Get top-k next token probabilities for a given text prefix."""
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get logits for the last token position
    logits = outputs.logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)
    
    top_probs, top_indices = torch.topk(probs, top_k)
    
    results = []
    for prob, idx in zip(top_probs, top_indices):
        token = tokenizer.decode([idx.item()]).strip()
        results.append({
            "token": token,
            "token_id": idx.item(),
            "prob": prob.item(),
            "logprob": torch.log(prob).item(),
        })
    
    return results


def run_experiment1(model, tokenizer, stimuli, device="cuda"):
    """Experiment 1: Baseline prediction from bare first word."""
    results = []
    
    for item in stimuli:
        w1 = item["w1"]
        w2_expected = item["w2"].lower()
        
        # Get next-token distribution after w1
        top_tokens = get_next_token_probs(model, tokenizer, w1, top_k=20, device=device)
        
        # Find expected token
        expected_rank = None
        expected_prob = None
        for i, t in enumerate(top_tokens):
            if t["token"].lower().strip() == w2_expected:
                expected_rank = i + 1
                expected_prob = t["prob"]
                break
        
        results.append({
            "w1": w1,
            "w2_expected": item["w2"],
            "category": item["category"],
            "pmi_tier": item["pmi_tier"],
            "top1_token": top_tokens[0]["token"],
            "top1_prob": top_tokens[0]["prob"],
            "expected_rank": expected_rank,
            "expected_prob": expected_prob,
            "top5": [t["token"] for t in top_tokens[:5]],
            "top5_probs": [t["prob"] for t in top_tokens[:5]],
        })
        
        status = f"rank={expected_rank}" if expected_rank else "NOT FOUND in top 20"
        print(f"  {w1:20s} → {item['w2']:15s} | top1: {top_tokens[0]['token']:15s} ({top_tokens[0]['prob']:.4f}) | {status}")
    
    return results


def run_experiment2(model, tokenizer, stimuli, device="cuda"):
    """Experiment 2: Minority-class failure with context conditions."""
    results = []
    
    for item in stimuli:
        w1 = item["w1"]
        majority = item["majority"].lower()
        
        # Bare word test
        bare_probs = get_next_token_probs(model, tokenizer, w1, top_k=20, device=device)
        bare_majority_rank = None
        bare_majority_prob = None
        for i, t in enumerate(bare_probs):
            if t["token"].lower().strip() == majority:
                bare_majority_rank = i + 1
                bare_majority_prob = t["prob"]
                break
        
        for minority_item in item["minorities"]:
            w2_minority = minority_item["w2"].lower()
            
            # Neutral context
            neutral_prompt = f"{item['neutral']} {w1}"
            neutral_probs = get_next_token_probs(model, tokenizer, neutral_prompt, top_k=20, device=device)
            
            neutral_min_rank = None
            neutral_maj_rank = None
            neutral_min_prob = None
            neutral_maj_prob = None
            for i, t in enumerate(neutral_probs):
                tok = t["token"].lower().strip()
                if tok == w2_minority and neutral_min_rank is None:
                    neutral_min_rank = i + 1
                    neutral_min_prob = t["prob"]
                if tok == majority and neutral_maj_rank is None:
                    neutral_maj_rank = i + 1
                    neutral_maj_prob = t["prob"]
            
            # Disambiguating context
            disambig_prompt = f"{minority_item['context']} {w1}"
            disambig_probs = get_next_token_probs(model, tokenizer, disambig_prompt, top_k=20, device=device)
            
            disambig_min_rank = None
            disambig_maj_rank = None
            disambig_min_prob = None
            disambig_maj_prob = None
            for i, t in enumerate(disambig_probs):
                tok = t["token"].lower().strip()
                if tok == w2_minority and disambig_min_rank is None:
                    disambig_min_rank = i + 1
                    disambig_min_prob = t["prob"]
                if tok == majority and disambig_maj_rank is None:
                    disambig_maj_rank = i + 1
                    disambig_maj_prob = t["prob"]
            
            result = {
                "w1": w1,
                "majority": item["majority"],
                "minority": minority_item["w2"],
                "category": item["category"],
                "neutral_prompt": neutral_prompt,
                "disambig_prompt": disambig_prompt,
                # Bare
                "bare_majority_rank": bare_majority_rank,
                "bare_majority_prob": bare_majority_prob,
                # Neutral
                "neutral_majority_rank": neutral_maj_rank,
                "neutral_majority_prob": neutral_maj_prob,
                "neutral_minority_rank": neutral_min_rank,
                "neutral_minority_prob": neutral_min_prob,
                "neutral_top1": neutral_probs[0]["token"],
                "neutral_top1_prob": neutral_probs[0]["prob"],
                # Disambig
                "disambig_majority_rank": disambig_maj_rank,
                "disambig_majority_prob": disambig_maj_prob,
                "disambig_minority_rank": disambig_min_rank,
                "disambig_minority_prob": disambig_min_prob,
                "disambig_top1": disambig_probs[0]["token"],
                "disambig_top1_prob": disambig_probs[0]["prob"],
                # Key metric
                "majority_override": (
                    disambig_maj_rank is not None
                    and (disambig_min_rank is None or disambig_maj_rank < disambig_min_rank)
                ),
            }
            results.append(result)
            
            override_str = "⚠ MAJORITY OVERRIDE" if result["majority_override"] else "✓ minority wins"
            print(f"  {w1:15s} → min:{minority_item['w2']:12s} | disambig top1: {disambig_probs[0]['token']:12s} | {override_str}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run bigram superposition experiments with logprobs")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", type=str, default="results/")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stimuli", type=str, default="experiments/stimuli.json")
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    model_short = args.model.split("/")[-1]
    
    print(f"Loading model: {args.model}")
    print(f"Device: {args.device}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()
    
    with open(args.stimuli) as f:
        stimuli = json.load(f)
    
    # Experiment 1
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Baseline Prediction")
    print("=" * 60)
    exp1_results = run_experiment1(model, tokenizer, stimuli["experiment1_bigrams"], device=args.device)
    
    exp1_path = os.path.join(args.output, f"exp1_{model_short}.json")
    with open(exp1_path, "w") as f:
        json.dump(exp1_results, f, indent=2)
    print(f"\nSaved: {exp1_path}")
    
    # Experiment 1 summary
    top1_correct = sum(1 for r in exp1_results if r["expected_rank"] == 1)
    top5_found = sum(1 for r in exp1_results if r["expected_rank"] is not None and r["expected_rank"] <= 5)
    print(f"Top-1 accuracy: {top1_correct}/{len(exp1_results)} ({top1_correct/len(exp1_results)*100:.1f}%)")
    print(f"Top-5 recall:   {top5_found}/{len(exp1_results)} ({top5_found/len(exp1_results)*100:.1f}%)")
    
    # Experiment 2
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Minority-Class Failure")
    print("=" * 60)
    exp2_results = run_experiment2(model, tokenizer, stimuli["experiment2_minority_class"], device=args.device)
    
    exp2_path = os.path.join(args.output, f"exp2_{model_short}.json")
    with open(exp2_path, "w") as f:
        json.dump(exp2_results, f, indent=2)
    print(f"\nSaved: {exp2_path}")
    
    # Experiment 2 summary
    total = len(exp2_results)
    overrides = sum(1 for r in exp2_results if r["majority_override"])
    print(f"\nMajority Override Rate: {overrides}/{total} ({overrides/total*100:.1f}%)")
    
    # CSV export
    csv_path = os.path.join(args.output, f"exp2_{model_short}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=exp2_results[0].keys())
        writer.writeheader()
        writer.writerows(exp2_results)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
