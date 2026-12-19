"""Build-time contracts of a mono kernel, plain Python (no torch, no FlyDSL):
`trace` records a kernel's mailbox accesses while it is traced, `check` proves
the recorded hand-offs against the regions' declarations."""
