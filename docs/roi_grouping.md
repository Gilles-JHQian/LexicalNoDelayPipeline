# Coarse ROI grouping (JIA-227)

`stats.roi_grouping.load_grouping` validates the accepted v2 disjoint anatomical
unions; `group_membership` preserves original gross labels, subject, hemisphere,
order and exclusions. Unknown labels fail. Eleven primary groups coexist with
8 standalone structures and the descriptive Sylvian category; exclusions map to
null, never an Other pool. Coarse BH uses all testable retained units jointly L/R.

The grouping is independent of spatial parcellation and WM admission. The saved
v2 source JSON is byte-identical to the accepted visualization configuration;
its historical WM50 coverage note does not impose WM50 on a new caller. The
current requested application retains Gaussian3.5 / legacy WM assignments.

Combine electrode observed and synchronized permutation evidence after grouping,
using `combine_statistics`. Recompute subject weights and coverage for each union;
never combine fine p/q. The catalog adds grouping and hash dimensions while
preserving existing gross analysis IDs and reading frozen v1 catalogs unchanged.
