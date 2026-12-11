# LLMs

How large language models work: tokenisation, the transformer decoder,
pretraining, fine-tuning and alignment.

**Prerequisites:** [Neural networks](../neural_networks/index.md) (especially
attention and transformers), [Generative AI](../generative_ai/index.md).

```{toctree}
:maxdepth: 1

```

## Planned

1. Language modelling (`language_modelling.ipynb`): n-grams to neural language models, perplexity
2. Tokenisation (`tokenisation.ipynb`): BPE, from scratch
3. GPT from scratch (`gpt_from_scratch.ipynb`): a decoder-only transformer
4. Pretraining and scaling (`pretraining_and_scaling.ipynb`): data, compute, scaling laws
5. Decoding (`decoding.ipynb`): greedy, beam search, temperature, top-k, top-p
6. Fine-tuning (`fine_tuning.ipynb`): full fine-tuning, LoRA/PEFT
7. Alignment (`alignment.ipynb`): instruction tuning, RLHF, DPO
8. Efficient inference (`efficient_inference.ipynb`): KV cache, quantisation, speculative decoding
