"""Training-side code of track B, the second line of work of the project (``alt_`` prefix).

Track B explored alternative models (a convolutional teacher, distilled students) and produced
the delivered model's distillation (``scripts/alt_distill.py``). What remains here is the ``dev``
selection set shared by both tracks (``devset``). Training side only: never imported by
``model.py``.
"""
