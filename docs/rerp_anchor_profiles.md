# Configurable rERP anchors (JIA-7)

`assemble_rerp_events` accepts keyword-only `include_up`, `lexical_anchors`,
`frequency_anchor` and `nudge_collisions`. Existing defaults produce UP/Offset
lexical contrasts and the historical one-sample collision adjustment.
For onset/offset/response use `include_up=False`,
`lexical_anchors=("Stim", "Offset", "Resp")`, `frequency_anchor="Stim"`, and
`nudge_collisions=False`. The caller omits Resp for passive tasks. This API owns
no dataset/task policy. Correct/error routing follows existing split_lex and
split_resp; missing response anchors never receive response lexical weights.
No UP-dependent trial restriction is needed: pass `require_up=False` to filtering.

Every active predictor needs a window. Full-rank/no-go checks should run before
fitting with `design_vif_report(..., targets=..., strict=True)`; rank tolerance is
largest normalized Gram eigenvalue times 1e-10. All-zero nuisance columns are
ignored, but absent/zero target columns fail. The reported condition number is
for the normalized Gram matrix, not its square root. Defaults retain legacy
behavior; callers must enforce no-go themselves.

The opt-in sparse_cholesky solver fits exactly the established FIR design and
returns MNE Evoked objects. It uses only design-active samples, no intercept,
no regularization and no event nudging. It requires finite input, decim=1 and
reject=None; input QC remains the caller's responsibility. It handles coincident
anchors that MNE's public event API rejects. Tests recover planted kernels with
and without collisions and compare the no-collision solution to MNE OLS.

Stim/Resp word/nonword reconstruction uses anchor +/- .5*lex at mean nuisance
values, with identical lag axes required. Decision mean anchors may include
error trials: reconstructed correct-lex curves inherit that mean-anchor model
assumption, rather than being raw correct-trial averages. No inferential method,
permutation exchangeability or multiple-testing family changes in this feature.

## Single-class response-error nuisance

For explicit error-split response lexical models, call `reduce_response_error_nuisance` after assembling events and before both the design gate and every fit (including null refits). If errors contain only one lexical class, equal-window `resp_lex_err` is an exact multiple of `Resp_err`. The helper drops only the redundant lexical nuisance and reports its multiplier; Resp_err absorbs its contribution. Keep this report in provenance and do not render the omitted error lexical effect as zero or separately estimated. Main lexical targets and fitted predictions remain estimable without relaxing the rank gate. Unequal windows or nonconstant weights are untouched.
