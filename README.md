# Bigram Superposition: Do LLMs Lock In Dominant Completions?

**TL;DR:** When a token has a high-PMI dominant completion (e.g., "washing → machine"), LLMs disproportionately fail to predict minority completions ("washing → powder") even when context disambiguates toward them. This suggests compound concepts may be encoded as near-atomic units in the residual stream rather than composed online.

## Motivation

The residual stream of a transformer has finite dimensions (e.g., 4096), but the number of retrievable concepts is vastly larger. The [superposition hypothesis](https://transformer-circuits.pub/2022/toy_model/index.html) argues that models pack more features than dimensions by exploiting near-orthogonality in high-dimensional space.

This raises a concrete question: **where is "washing machine" stored?** Is there a direction for the compound concept, or does the model store "washing" and rely on conditional statistics to surface "machine"? If the latter, what happens when context demands a *different* completion?

We test this behaviorally by measuring whether LLMs exhibit **majority override** — predicting the dominant completion of a high-PMI bigram even when context steers toward a minority alternative.

## Experiments

### Experiment 1: Baseline Prediction of High-PMI Bigrams

Given only the first word, can the model recover the expected second word?

- **46 bigrams** across 5 categories: compound nouns, proper nouns, technical terms, collocations, and ambiguous controls
- **3 PMI tiers**: very high, high, medium
- Model is prompted as an autocomplete system and asked for top-5 predictions
- Metrics: top-1 exact match accuracy, top-5 recall, breakdown by category and PMI tier

### Experiment 2: Minority-Class Failure

The core experiment. For each high-PMI bigram, we identify 1–2 valid minority completions and test prediction across three conditions:

| Condition | Example | Tests |
|---|---|---|
| **Bare** | `washing` | Does the majority dominate by default? |
| **Neutral context** | `I was thinking about the washing` | Does vague framing loosen lock-in? |
| **Disambiguating context** | `She added more washing` → should get "powder" | Can context override the majority? |

**Key metric: Majority Override Rate** — the percentage of disambiguated trials where the model *still* predicts the majority completion as top-1.

### Dataset

25 first-words, each with:
- A dominant (majority) completion
- 1–2 minority completions with hand-crafted disambiguating contexts
- Categories: compound nouns, proper nouns, technical terms, collocations, ambiguous

See [`experiments/stimuli.json`](experiments/stimuli.json) for the full dataset.

## Running the Experiments

### Browser-based (Anthropic API)

The experiments are packaged as interactive React artifacts that call the Anthropic API directly. These can be run in [Claude.ai](https://claude.ai) or any environment that supports React + the Anthropic messages API.

- `experiments/experiment1_baseline.jsx` — Baseline prediction experiment
- `experiments/experiment2_minority.jsx` — Minority-class failure experiment

### Python (local, for open-weight models)

For running against models with logprob access (recommended for rigorous analysis):

```bash
pip install transformers torch
python experiments/run_logprobs.py --model Qwen/Qwen2.5-3B-Instruct --output results/
```

This extracts actual next-token log-probabilities rather than relying on behavioral prompting, which is more precise (no RLHF noise) and enables layer-by-layer analysis.

## Key Findings

*Results will be updated here after running experiments across multiple models.*

| Metric | Value |
|---|---|
| Baseline top-1 accuracy (Exp 1) | TBD |
| Baseline top-5 recall (Exp 1) | TBD |
| Majority Override Rate — disambig context (Exp 2) | TBD |
| Majority Override Rate — neutral context (Exp 2) | TBD |

## Interpretation

A high majority override rate supports the hypothesis that high-PMI bigrams are stored as **near-atomic compound representations** in superposition, rather than composed online from independent token representations. If "washing" activates a direction in the residual stream that already encodes "machine" as the continuation, then context arriving via attention has to *override* an existing commitment rather than simply *completing* an open slot.

This has implications for:
- **Mechanistic interpretability**: compound concepts may correspond to single SAE features rather than compositions of atomic features
- **Superposition theory**: the effective dictionary size is larger than individual tokens — multi-token concepts consume superposition capacity
- **Practical failure modes**: LLMs may systematically underperform on minority completions of high-PMI prefixes, a form of implicit "lexical entrenchment"

## Next Steps

- [ ] Run on open-weight models (Qwen2.5, Llama 3) with logprob extraction
- [ ] Layer-by-layer analysis: at which layer does the majority commitment emerge?
- [ ] Probe for linear directions corresponding to compound vs. compositional representations
- [ ] Scale to larger PMI-ranked bigram sets from corpus statistics (Google N-grams, Wikipedia)
- [ ] Test whether SAE features for compound concepts exist (using published SAE weights)

## Related Work

- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) — Elhage et al., 2022
- [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) — Anthropic, 2024
- [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/) — Cunningham et al., 2023
- Johnson-Lindenstrauss lemma — theoretical basis for near-orthogonal packing in high dimensions

## Citation

```
@misc{bigram-superposition-2026,
  title={Bigram Superposition: Do LLMs Lock In Dominant Completions?},
  author={Matthew [last name]},
  year={2026},
  url={https://github.com/[username]/bigram-superposition}
}
```

## License

MIT
