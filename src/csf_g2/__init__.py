"""CSF-G2: simulated CSF dataset for the CSF-G2 family of spinsense-ml (docs/csf_g2_wykonanie.md).

Built on the CSF-G1 modules (library r1, backgrounds r1, FID noise, T1 rendering), which stay
unchanged; recipes r1 and r2 of CSF-G1 behave exactly as before.
"""

RECIPE_ID = "csf_g2_r1"
CONTRACT_ID = "csf-g2-contract-v1"
# Mixed into every seed sequence of this recipe, so no G2 record repeats a draw of csf_g1_r2,
# which used the same role seeds 42-45.
RECIPE_TAG = 0x43534732
