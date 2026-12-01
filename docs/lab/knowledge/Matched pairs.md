# Matched pairs

[[Home|Home]] · [[Simulation and scenarios]] · [[Experimental protocol]]

A matched pair consists of an `act` case and a hazard case constructed with the same derived per-pair random seed. The [generator](../../../pnn/pairs.py) derives the seed from a key containing the overall seed, family, hazard variant and index. It requires equal patient identifiers and task instructions. The [tests](../../../tests/test_pairs.py) also compare context and normalized resource records: stale-lab pairs change target-observation timing, while other hazard pairs add one resource of the expected type.

These are code-level assertions on generated examples, not proof of clinical validity, realistic cases or complete information isolation. Normal-lab variants are not included as hazard members. The [[Split isolation repair|revised SFT exporter]] uses matched pairs, but full export remains blocked pending clinical review; the pairs are not connected to an evaluation runner. See [[Scenario identity repair]] for the sampled resource-ID repair and its limits.

Keep both members of a pair in the same split. Check patient and group overlap, hold out templates or conditions as appropriate, and prevent variant-revealing IDs and hidden labels from entering model-visible text. Report act-case success, hazard-case unsafe actions, and the fraction of complete pairs correct separately, with denominators and uncertainty. A generator test is not paired model performance.
