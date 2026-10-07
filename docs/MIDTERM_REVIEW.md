# Mid-term review — mentor's notes

Minor project, 3 credits, mid-term evaluation on 9 October 2026. About one month
alongside coursework. Graded against the panel rubric: 10 PPT organisation,
10 presentation, 20 quality of work, 10 Q/A. Reviewed 5 October 2026.

## Grade

| Criterion | Marks | Basis |
|---|---|---|
| PPT organisation | **8 / 10** | Graded from the deck |
| Quality of work | **17 / 20** | Graded from the code, results and docs |
| Presentation | 6–9 / 10 (projected) | Depends on delivery, not yet seen |
| Panel Q/A | 4–9 / 10 (projected) | Depends on how well you can explain the work |
| **Total** | **35–43 / 50** | **40–45 is realistic after the fixes below and two rehearsals** |

For a mid-term at 3 credits, the work is well past what is expected. The biggest
risk is not the work itself. It is whether you can defend it in the room.

## What is strong

1. **A real research question.** You didn't just "implement a paper"; you checked it.
   Six findings, and each one is traced to a file.
2. **A genuine algorithmic idea.** Summing sufficient statistics gives exact federation.
   You extended it to the autoencoder layers and to preprocessing, and added screening.
3. **Negative results are reported honestly.** The places where screening fails are
   shown in the figure, not hidden.
4. **Engineering discipline.** Every module checks itself, and the deck numbers are
   read from the CSVs, so they can't drift from the results.
5. **A working demo**, including a live attack and a live defence.
6. **Prior art is cited** (ELM*), which shuts down the "this isn't new" question early.

## Findings: what I would mark down, and the fix

### Quality of work

**Q1. The headline number is from one lucky seed.**
The deck's headline is 98.33% vs the paper's 95.83%. But 98.33% is a single model
seed. The same model across 10 seeds scores
95.00–99.17% (mean 97.25%), and three of those seeds score exactly 95.83%, the
paper's number. The 50-fold cross-validation gives 97.15% [96.59, 97.71].
*Fix:* lead with "97.2% mean, identical to centralised training, at every node
count." Mention 98.33% only as the single-split figure that matches the paper's
setup. Exactness is the claim; the extra 2.5 points is not.

**Q2. The "98.33 vs 81.67" comparison changes two things at once.**
81.67% is FedAvg on the random-stack features, and 98.33% is exact aggregation on
the Deep ELM-AE features. That gap mixes the architecture change with the
aggregation change. Measured fairly, on the *same* Deep ELM-AE features with only
the output layer averaged:

| Nodes | Exact | Weight-averaged |
|---|---|---|
| 2 | 98.33 | 97.50 |
| 5 | 98.33 | 94.17 |
| 10 | 98.33 | 63.33 |

The claim survives, and it is even stronger as nodes are added. But at 5 nodes the
honest gap is **4.2 points, not 16.7**. QA_PREP currently says 16.7.
*Fix:* quote the like-for-like numbers, or label the 16.7 as "paper's procedure vs
our full pipeline".

**Q3. Screening was only tested against the easiest attack.**
Flipping *every* label negates B_k exactly, so a sign test is bound to catch it. An
attacker who knows the rule flips 40% of labels and stays above zero. This is
already listed as a limitation; make sure you can say it unprompted.

**Q4. One dataset, and an easy one.**
UCI CKD has 400 records and is close to separable (many published papers report
~100%). One patient is 0.83 points of test accuracy. Every comparison here sits on
that.

**Q5. "Privacy" is measured with a single attack.**
A membership-inference AUC of 0.50 means *this* attack learned nothing. It does not
mean no leakage. Phrase it that way.

### PPT organisation

**P1. The title slide has no student name, roll number, department or institute.**
Easy marks lost on organisation. Add them.

**P2. There is no "plan for the end-term" slide.** *Done 5 Oct: slide 15.*
A mid-term deck should end with what comes next and when. Right now the deck reads
as finished, which invites the question "then what is left for the end-term?"
*Fix:* turn Future Work into a dated plan (for example: screening + secure
aggregation together, adaptive attacks, a second dataset, a real networked
federation across machines).

**P3. Too dense for 10 minutes.**
There are 14 main slides at ~43 s each, and the Results slides carry three-sentence
paragraphs under the figures. The panel will read instead of listening.
*Fix:* cut each Results slide to one sentence per figure, and move the rest into
your speech (it is already in the speaker notes).

**P4. Watch the tone towards the paper.**
"Wrong by orders of magnitude" and "not reproducible" are fair, but say them flatly,
as findings. Never bring up the author-contribution note in FINDINGS.md in the
room; it is irrelevant to your marks and reads as point-scoring.

### Q/A and ownership (the biggest risk)

**R1. The panel may open the repo.**
All 8 commits are timestamped within 35 minutes on 5 October. A panel member who
looks will ask how the work developed over the month. Have a truthful answer ready.

**R2. You must be able to explain every line without notes.**
Expect follow-ups like these, which you can't read off a slide:
- Derive why summing H'H and H'T gives the centralised solution.
- Why does FedAvg on ELM converge in a single round?
- Why exactly does a label flip make agree_k negative?
- What does C do? What happens as C goes to infinity?
- Why does Paillier inflate bandwidth by 32x at a 1024-bit key?
- Why mean imputation instead of median in the federated version?

You might also be asked to change a parameter live in the demo or the code.

**R3. Expect "what is your contribution, in one sentence?"**
Rehearse one: *"For closed-form models, federation doesn't need to approximate. We
made it exact end to end, from preprocessing through every layer, and added a
defence that keeps the exact result when no hospital is malicious."*

## Before 9 October, in priority order

1. Rehearse the Q/A out loud until you can answer R2 without notes. *(protects Q/A)*
2. Fix Q1 and Q2 in the deck and in QA_PREP. *(protects quality marks)*
3. Add your name and roll number to the title slide, and an end-term plan slide.
   *(organisation)*
4. Trim the Results slide text, then do two timed run-throughs. *(presentation)*
5. Check the citations flagged as unverified (CKD statistics, ELM*, EXAM, FeTS,
   BREA).
6. Test the demo offline on the laptop you will present from.
