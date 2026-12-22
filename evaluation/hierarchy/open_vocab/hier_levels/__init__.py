"""WordNet hierarchy-level probing of SigLIP on object crops.

Measures how a SigLIP image embedding aligns to concepts at different levels of
the WordNet hierarchy. Two pure layers (no model dependency):

- :mod:`resolve` — map a label vocabulary to pruned WordNet ancestor chains
  (``label_to_synset`` -> ``hypernym_paths`` -> prune), precomputed once;
- :mod:`scoring` — per-level statistics (global per-level banks + per-crop path
  softmax) from a similarity matrix.

The model-facing pieces (concept text encoding + caching, the val loop) live in
the analysis script and the crop task; they consume this package.
"""
