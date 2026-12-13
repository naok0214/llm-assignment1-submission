# Tests

This document explains the purpose and expected behaviour of the three custom tests implemented in assignment1/tests/test_student.py.

## Test 1: Causal Masking

### Purpose

This test checks whether the causal attention mechanism prevents each position from accessing future tokens.

### Expected behaviour

Two input sequences are created: [1, 2, 3, 4] and [1, 2, 3, 9]. They differ only in their final token. The logits at the first three positions should remain identical because predictions at these positions must not depend on future tokens.

### Bug caught

The test catches errors such as a missing causal mask or an incorrectly applied mask that allows information from future positions to influence earlier predictions.

### Limitation

It only checks whether future-token information is blocked for the tested inputs. It does not verify the mathematical correctness of the attention weights, output projection, or other parts of the attention calculation.

## Test 2: Shifted Targets

### Purpose

This test checks whether make_targets correctly creates input and target sequences for next-token prediction.

### Expected behaviour

Given the input windows [10, 11, 12, 13] and [20, 21, 22, 23], the function should return:

Inputs: [10, 11, 12] and [20, 21, 22]

Targets: [11, 12, 13] and [21, 22, 23]

Each input token is therefore paired with the token immediately following it.

### Bug caught

The test catches incorrect target alignment, such as using the same positions as inputs or shifting targets by more than one position.

### Limitation

It does not check whether the model subsequently calculates the loss correctly from the inputs and targets.

## Test 3: GELU Activation

### Purpose

This test checks whether the transformer block uses GELU in its feed-forward network when the configuration specifies activation="gelu".

### Expected behaviour

Controlled weights are assigned to isolate the relevant feed-forward calculation. The actual block output is compared with an expected output calculated explicitly using GELU. It is also checked that the output does not match the corresponding calculation using SiLU.

### Bug caught

The test catches cases where the activation configuration is ignored or where SiLU is used instead of GELU.

### Limitation

It does not verify every possible feed-forward configuration or guarantee that all other components of the transformer block are correct.
