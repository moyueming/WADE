

REVISION = "rubric-v4"
PROCEDURE = """
COMPARISON PROCEDURE (rubric-v4):
Use the same criteria and weighting for both continuations throughout the comparison.
Review the ENTIRE remaining trajectory against the shared history and stated task:
1. Identify the actual earlier observations and what each branch supports, refines,
   challenges, or usefully investigates next. Do not invent an earlier hypothesis.
2. For each branch inspect relevance, comparability of references and conditioning,
   support on BOTH sides (sample size and missingness), and follow-through or independent
   corroboration. Describe limitations for each using the same standard.
3. Compare the net evidential contribution. No single proxy decides the winner:
   larger samples, more views, direct faceting of a particular attribute, stricter
   conditioning, the largest TV, or the last step alone are not sufficient. A small
   exploratory observation can be valuable when meaningfully checked later. Neither
   following an earlier anomaly nor opening a new relevant direction always wins.
4. Verify the decisive step numbers, predicate bins, result/reference counts and
   statistics against the supplied cards. Do not substitute a nearby result's count
   or compare a mean to a reference from another result. Do not equate Jaccard=0 with
   an invalid comparison; disjoint populations can be comparable on other conditions.
5. Apply a countercheck: would the same evidence win if its displayed A/B label changed?
   Do not use position, recency, or the label as evidence. If advantages trade off and
   neither is demonstrably stronger, choose Tie. If necessary evidence is missing or
   ambiguous, choose Abstain. Do not force a preference or inflate confidence.

SCIENTIFIC INTERPRETATION:
A predicate restricting x to one bin makes that bin membership selection-implied.
A difference in ANOTHER correlated attribute is not logically implied just by that
predicate; it can be descriptive evidence, with selection/confounding caveats. It is
not causal evidence. Holding a redshift bin fixed does not fix exact redshift, and
binned TV=0 does not prove equal continuous distributions or equal means.
u/g/r/i/z are single-band magnitudes; a color requires a difference between bands.
Do not call an i magnitude redder/bluer. petroRad_r is angular size, not stellar mass
or morphology. Repeated results add no new evidence, but an explicit check can still
serve a contextual purpose. Omitted summaries do not prove an effect is absent.

Keep the final reason to 2-4 concise sentences (at most 180 words): include decisive
step-level evidence and the relevant limitation or counterevidence from the other
branch. Do not emit a separate analysis, note, scores, or a long narrative. Confidence
is a numeric self-assessment of this comparison, not a calibrated probability.
"""


def revised_prompt(source_prompt):
    from kreda.rl.judge_cards import GUIDE

    marker = "INPUT FORMAT:"
    if source_prompt.count(marker) != 1:
        raise ValueError("expected one cards INPUT FORMAT section in source prompt")
    return source_prompt.split(marker)[0].rstrip() + "\n" + PROCEDURE + GUIDE
