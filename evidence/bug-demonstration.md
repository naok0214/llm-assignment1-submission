# Bug Demonstration: Causal Masking

## Purpose

This experiment demonstrates that the custom causal masking test detects information leakage from future tokens in the attention mechanism.

## Bug introduced

In `Attention.forward` in `model.py`, I temporarily removed the causal masking operation.

**Original (correct) code:**

```python
scores = scores.masked_fill(future, float("-inf"))
```

**Buggy version:**

```python
# scores = scores.masked_fill(future, float("-inf"))
```

Without this operation, each position can attend to future tokens, allowing information leakage.

## Test used

```bash
python -m pytest assignment1/tests/test_student.py::test_causal_masking_blocks_future_information -v
```

## Result with the bug

The test failed as expected:

- 48 out of 48 compared elements mismatched.
- Maximum absolute difference: 0.008423268795013428.

Changing the final token affected the logits at earlier positions, demonstrating that future information was accessible.

**Test output:**

```text
[Paste the actual pytest failure output here.]
```

## Fix and result

I restored the causal masking operation:

```python
scores = scores.masked_fill(future, float("-inf"))
```

The same test passed after the fix.

**Test output:**

```text
[Paste the actual pytest passing output here.]
```

The complete test suite also passed: 7 tests passed.

The packaged custom tests passed as well: 3 tests passed.

## Conclusion

The test detects the removal of causal masking by checking that changing future tokens does not affect logits at earlier positions. This confirms that the test catches this specific information-leakage bug.
