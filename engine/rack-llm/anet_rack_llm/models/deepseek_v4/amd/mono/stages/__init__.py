"""The stages of the mono layer: the mHC seams (``seam``),
the MoE (``moe``, ``router``) and the GEMV / LDS helpers they share (``gemv``);
the in-kernel all-reduce of both (``allreduce``)."""
