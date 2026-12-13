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
scores = scores.masked_fill(future, float("-inf"))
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
**Test output:**

```text
assignment1/tests/test_student.py::test_causal_masking_blocks_future_information FAILED [100%]

E       AssertionError: Tensor-likes are not close!
E       
E       Mismatched elements: 48 / 48 (100.0%)
E       Greatest absolute difference: 0.008423268795013428 at index (0, 1, 13) (up to 1e-06 allowed)
E       Greatest relative difference: 0.6873211860656738 at index (0, 1, 15) (up to 0 allowed)

======================= 1 failed in 8.00s =======================
```

## Fix and result

I restored the causal masking operation:

```python
scores = scores.masked_fill(future, float("-inf"))
```

The same test passed after the fix.

**Test output:**

```text
====================== test session starts ======================
platform linux -- Python 3.12.16
collected 1 item

assignment1/tests/test_student.py::test_causal_masking_blocks_future_information PASSED [100%]

====================== 1 passed in 17.17s =======================
```

The complete test suite also passed: 7 tests passed.

The packaged custom tests passed as well: 3 tests passed.

## Conclusion

The test detects the removal of causal masking by checking that changing future tokens does not affect logits at earlier positions. This confirms that the test catches this specific information-leakage bug.
