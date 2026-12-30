# Le World Model (but crab)

The goal here is to re-implement
[the official](https://github.com/Lucas-Maes/le-wm) codebase **myself**, in an
attempt to understand best the underlying concepts.

## Key differences

Things I decided to do differently bcz I'm just so much smarter.

- Action `Embedder` Conv1D layer and first Linear layer replaced by a single
  Linear layer projecting directly to `mlp_scale * action_embedding_dim`. It
  looked functionally equivalent to me, but much simpler.
- Disposed of the `Projector`, which was only required to project the final
  `LayerNorm` constrained `ARPredictor` output to the unconstrained
  `StateEncoder` output, final `LayerNorm` which also got removed because it
  seemed pointless. We'll see the consequences in the training results.
- Use **ResNet18** instead of a ViT for the `StateEncoder` for simplicity. Paper
  says it should provide similar performance.
