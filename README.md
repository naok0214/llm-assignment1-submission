
# Fundamentals of LLMs – Assignment 1

## Overview

This repository contains my implementation and experiments for Assignment 1 of the Fundamentals of LLMs.

The assignment focuses on implementing and training a GPT-style language model, evaluating its performance, and comparing a baseline model with a modified model.

## Implementation

The following components were implemented:

- `Attention.forward`: causal self-attention with RoPE.
- `Block.forward`: transformer block with residual connections and a configurable activation function.
- `GPT.forward`: GPT model forward pass and loss computation.
- `make_targets`: creation of shifted input and target sequences.
- `train_step`: one model training step, including backpropagation and gradient clipping.

## Main Experiments

Two models were trained using the same dataset, tokenizer, and training configuration.

| Setting | Baseline | Variant |
|---|---:|---:|
| Activation | SiLU | GELU |
| Layers | 8 | 8 |
| Width | 512 | 512 |
| Attention heads | 8 | 8 |
| Context length | 512 | 512 |
| Vocabulary size | 4,096 | 4,096 |
| Parameters | ~28M | ~28M |
| Training tokens | 500,006,912 | 500,006,912 |
| Validation BPB | 1.344643 | 1.351137 |
| Training time | 4h 23m 18s | 4h 54m 57s |

Lower validation BPB indicates better performance. The baseline achieved a slightly lower validation BPB than the GELU variant in this experiment.

## Additional Experiment

I conducted an additional experiment to investigate the effect of reducing the learning rate (0.001->0.0005) while keeping the baseline architecture and SiLU activation unchanged.

| Setting | Baseline | Lower Learning Rate |
|---|---:|---:|
| Activation | SiLU | SiLU |
| Layers | 8 | 8 |
| Width | 512 | 512 |
| Attention heads | 8 | 8 |
| Context length | 512 | 512 |
| Vocabulary size | 4,096 | 4,096 |
| Parameters | ~28M | ~28M |
| Training tokens | 500,006,912 | 500,006,912 |
| Validation BPB | 1.344643 | 1.350286 |
| Training time | 4h 23m 18s | 4h 40m 02s |

The lower learning rate did not improve validation performance. Its validation BPB was slightly higher than that of the baseline. This suggests that the learning rate alone did not improve performance under the tested conditions.

## Trained Models

Both trained models from the main experimens are available in the following Hugging Face repository:

[Hugging Face – kamenao/llm-assignment1](https://huggingface.co/kamenao/llm-assignment1)

Submission revision:

`2153725d1e4664e47854237f3f356c8e9a03a7db`

## Tests

Custom tests are provided in `assignment1/tests/test_student.py`.

They check:

1. Causal masking.
2. Correct shifting of input and target sequences.
3. Use of GELU in the feed-forward network when configured.

Detailed explanations of the three tests, including their expected behaviour, the bugs they are designed to catch, and their limitations, are provided in [`assignment1/tests/TEST.md`](assignment1/tests/TEST.md).

A bug demonstration showing that the causal masking test detects a missing causal mask is included in [`evidence/bug-demonstration.md`](evidence/bug-demonstration.md).


## Repository Structure

- `assignment1/code/`: model and training implementation.
- `assignment1/configs/`: training configurations.
- `assignment1/tests/`: custom tests and test explanations.
- `evidence/`: bug demonstration.
- `comparison.png`: training and validation metric comparison.
- `comparison-2x2.png`: additional metric comparison.
- `report.pdf`: experimental report.
- `a1-receipt.json`: assignment submission receipt.

## Report

See [`report.pdf`](report.pdf) for the experimental setup, results, and discussion.
