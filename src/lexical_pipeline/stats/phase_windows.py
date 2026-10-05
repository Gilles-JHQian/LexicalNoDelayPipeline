"""Resolve named statistical windows independently of input epoch alignment."""
from collections.abc import Mapping
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class PhaseWindow:
    input_phase: str
    output_phase: str
    window: tuple[float, float]


def resolve_phase_windows(windows, input_phases=None, output_phases=None):
    """Normalize legacy or explicitly mapped windows without changing order.

    Legacy ``{phase: (start, stop)}`` means input == output. Explicit entries
    are ``{output: {'input_phase': source, 'window': (start, stop)}}``.
    Multiple outputs may share a source; output keys must be unique upstream
    (JSON readers should reject duplicate keys). Filters select input phases
    first and output phases second. No sampling, alignment, or inference occurs.
    """
    if not isinstance(windows, Mapping) or not windows:
        raise ValueError('windows must be a nonempty mapping')
    plans = []
    for output, value in windows.items():
        source = output
        if isinstance(value, Mapping):
            if set(value) != {'input_phase', 'window'}:
                raise ValueError(f'{output}: expected input_phase and window')
            source, value = value['input_phase'], value['window']
        for phase in (source, output):
            if not isinstance(phase, str) or re.fullmatch(r'[A-Za-z0-9]+', phase) is None:
                raise ValueError(f'Invalid phase name: {phase!r}')
        try:
            start, stop = map(float, value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{output}: expected two window endpoints') from exc
        if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
            raise ValueError(f'{output}: window must be finite and increasing')
        plans.append(PhaseWindow(source, output, (start, stop)))
    for requested, attribute in ((input_phases, 'input_phase'),
                                  (output_phases, 'output_phase')):
        if requested is None:
            continue
        requested = list(requested)
        available = {getattr(plan, attribute) for plan in plans}
        if not requested or len(set(requested)) != len(requested) or set(requested) - available:
            raise ValueError(f'Invalid {attribute} selection: {requested!r}; available: {sorted(available)}')
        plans = [plan for phase in requested for plan in plans
                 if getattr(plan, attribute) == phase]
    return tuple(plans)
