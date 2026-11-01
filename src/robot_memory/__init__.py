"""Research code for memory-augmented SmolVLA.

The package contains the frozen Meta-World baseline, the oracle flow steerer,
and an action-supervised compressor that turns SmolVLA's VLM prefix KV cache
into 64-D retrieval keys. The action expert and its KV conditioning stay frozen.
"""

__version__ = "0.2.0"
