# Le World Model (but crab)

The goal here is to re-implement [the official](https://github.com/Lucas-Maes/le-wm) codebase **myself**, in an attempt
to understand best the underlying concepts.

## Key differences

Things I decided to do differently bcz I'm just so much smarter.

- Action `Embedder` Conv1D layer and first Linear layer replaced by a single Linear layer projecting directly to `mlp_scale * action_embedding_size`. It looked functionally equivalent to me, but much simpler.
- Default `action_embedding_size` is 16 instead of 10, which is a much more nicer power of 2, and is just enough to encode a gamepad state.
