# Statistical windows and epoch phases

```python
from lexical_pipeline.stats.phase_windows import resolve_phase_windows
plans = resolve_phase_windows({
    "OffsetPre": {"input_phase": "Delay", "window": [-0.5, 0]},
    "OffsetPost": {"input_phase": "Delay", "window": [0, 0.5]},
})
```

Each record contains `input_phase`, `output_phase`, and `window`. Drivers read
existing epochs by input phase and name statistical outputs by output phase.
This is a naming/selection contract, not new alignment. Legacy
`{"Delay": (0, .5)}` resolves to Delay for both names.

Use `input_phases=["Delay"]` to select all tests for that source or
`output_phases=["OffsetPost"]` to resume only that output. Unknown names,
duplicate selections, unsafe names and nonfinite/reversed windows fail early.
Drivers must reject duplicate JSON keys before constructing the mapping and
verify that source epochs cover each requested interval before inference.
Window sampling and correction families remain the calling pipeline's policy.
