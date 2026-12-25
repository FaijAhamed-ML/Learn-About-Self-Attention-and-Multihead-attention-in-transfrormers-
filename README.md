# Self-Attention and Multi-Head Attention in Transformers

A hands-on notebook that builds self-attention with NumPy, then multi-head attention with PyTorch.

## What’s inside

Everything is in [`learn_with_code.ipynb`](learn_with_code.ipynb).

| Part | Tool | What it covers |
|------|------|----------------|
| Scaled dot-product attention | NumPy | Query, key and value matrices, scores, softmax, context vector |
| Multi-head attention | PyTorch | A `MultiHeadAttention` module with linear projections, head splitting and an output layer |
| Visualization | Matplotlib | Heatmap of the attention weights for one head |

## The core idea

Self-attention lets each token in a sequence look at every token, including itself, and decide how much to take from each:

```
Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V
```

- **Query:** what this token is looking for
- **Key:** what each token offers to be matched against
- **Value:** the information that gets passed along

Dividing by `√d_k` keeps the scores from growing too large, which would make the softmax too sharp.

**Multi-head attention** runs several attention operations in parallel on smaller slices of the projected embedding, then joins the results. Each head can learn a different kind of relationship.

## Shapes in the PyTorch example

With `batch = 1`, `seq_len = 4`, `embed_dim = 8` and `num_heads = 2`:

| Tensor | Shape |
|--------|-------|
| Input | `(1, 4, 8)` |
| Q, K, V after splitting | `(1, 2, 4, 4)` |
| Attention weights | `(1, 2, 4, 4)` |
| Output | `(1, 4, 8)` |

## Run it

```bash
git clone https://github.com/FaijAhamed-ML/Learn-About-Self-Attention-and-Multihead-attention-in-transfrormers-.git
cd Learn-About-Self-Attention-and-Multihead-attention-in-transfrormers-
pip install numpy torch matplotlib notebook
jupyter notebook learn_with_code.ipynb
```

## Notes

- The inputs are random numbers and the model is untrained, so the heatmap shows how the mechanism works, not learned relationships.
- In the NumPy part, Q, K and V are identical because the same random seed is used for each. A full self-attention layer creates them from one input using separate learned weights, as the PyTorch part does.

## Author

**Faijahamed**: [GitHub](https://github.com/FaijAhamed-ML)
