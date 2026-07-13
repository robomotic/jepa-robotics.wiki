# LA-JEPA vs AdaJEPA: les enfants terribles?

*Same problem, different rank — a positioning note, written for public sharing. Not
peer-reviewed — its purpose is to compare the two approaches honestly, not to score points.*

## On timing and venue

LA-JEPA — [*Don't Blame the Encoder, Fix the Predictor: Online LoRA Adaptation for Shifting
JEPA Dynamics*](https://zenodo.org/records/20162474), DOI
[10.5281/zenodo.20162474](https://doi.org/10.5281/zenodo.20162474) — was published on Zenodo
on 13 May 2026. AdaJEPA (Wang, Bounou, LeCun, Ren) appeared on arXiv the following month
(arXiv:2606.32026) and is headed to ICML. So: LA-JEPA was first out the door, on the same
core idea (adapt the JEPA predictor online, leave the encoder alone, keep the update
low-parameter).

Worth saying plainly: I'm an independent researcher, not part of a lab, and this is a Zenodo
preprint, not an ICML paper. Getting into a venue like ICML takes a research group, review
cycles, and institutional support I don't have — that's a real asymmetry, not a knock on
either side. It also isn't the point of this note. Two groups arriving at the same diagnosis
independently is a good sign the problem is real, and I'd rather spend the effort comparing
the two approaches carefully than arguing about who got there first. That's healthy
competition, and the field benefits more from a fair comparison than from either side
overclaiming.

**Caveat up front:** AdaJEPA's reference code is not yet public (`robomotic/adajepa`'s
README states release is pending ICML). Everything below about their method is drawn from
the arXiv paper text alone, not from running or reading their implementation — treat
comparisons as provisional until their code ships.

## TL;DR

[AdaJEPA](https://arxiv.org/abs/2606.32026) (Wang, Bounou, LeCun, Ren) and LA-JEPA both
start from the same diagnosis — *JEPA predictors go stale under test-time distribution
shift while the encoder is usually fine* — and both propose adapting a small number of
predictor parameters online. AdaJEPA already ran a LoRA ablation (rank 8, fixed, applied
everywhere) and found it doesn't clearly beat naive full-rank last-layer updates. LA-JEPA's
contribution has to be more specific than "use LoRA": it's a **drift-triggered, prunable
rank schedule**, aimed at **sustained regime shift** rather than AdaJEPA's per-episode
short-horizon MPC setting.

## What's the same

| | AdaJEPA | LA-JEPA |
|---|---|---|
| Diagnosis | Frozen predictor causes planning failure under test-time shift | Same |
| Loop | Plan → execute → adapt → replan (closed-loop MPC) | Same framing, applied to MPPI/CEM planners |
| Adaptation signal | Self-supervised one-step latent prediction error on observed transitions | Same (prediction-error spike as trigger) |
| Params touched | Small subset of predictor/encoder | Predictor only, via `W = W_base + AB` |

## Where they actually diverge

**1. Static rank vs. scheduled rank.**
AdaJEPA's LoRA ablation (`rank=8, α=16`, inserted into *every* linear layer of the full
predictor and encoder, `sec/2_app.tex:136`) is fixed from step one and never changes size.
Their own finding: *"LoRA also improves over the frozen model, but does not consistently
outperform direct adaptation of selected predictor and encoder layers"* (`sec/1_main.tex:394`).
LA-JEPA's rank is not fixed — it grows when a prediction-error spike signals a KL-divergence
shift, and singular-value monitoring prunes it back down once the new regime is captured.
AdaJEPA has no analogous mechanism, because its Ω never grows, so there's nothing to prune.

**2. Per-episode reset vs. persistent regime tracking.**
AdaJEPA resets to the frozen checkpoint at every episode boundary and runs short episodes
(20–30 MPC steps, `sec/1_main.tex:150`) — it recalibrates to one fixed OOD condition per
episode, then throws the adaptation away. LA-JEPA's target benchmarks (OGBScene-v0 discrete
mode switch, PFRocketLanding's three aero regimes, WalkerDMControl gravity perturbation)
are sustained regime shifts across many steps — the setting where a rank *budget* that grows
and prunes over time, rather than resetting, should matter most. This is untested territory
for AdaJEPA.

**3. Throughput recovery.**
LA-JEPA's singular-value pruning is explicitly there to recover MPPI/CEM planner throughput
once adaptation has converged. AdaJEPA reports adaptation latency as "negligible" — true for
them, because Ω is tiny and fixed by construction. LA-JEPA needs the pruning step precisely
*because* its rank is allowed to grow.

## The open tension: the encoder

LA-JEPA's framing ("don't blame the encoder, fix the predictor") is not free ground. AdaJEPA's
own results are partial evidence against a blanket version of that claim:

> "For visual and layout shifts, updating only the predictor is less effective, as the
> mismatch enters through the observation representation and cannot be fully corrected with
> predictor alone." (`sec/1_main.tex:177`)

Their `predlast+encfrozen` ablation is the closest analogue to LA-JEPA's predictor-only
stance, and it underperforms specifically under visual/representation shift. LA-JEPA's three
benchmarks read as pure *dynamics* shifts (discrete mode, aero regime, gravity) rather than
representation shifts — which is where AdaJEPA's own dynamics-shift results suggest
predictor-only adaptation *should* hold up. This needs to be checked, not assumed: if any of
LA-JEPA's benchmarks smuggle in a representation-level shift, the "don't touch the encoder"
claim needs qualification, not just a citation.

## Pros and cons, taking AdaJEPA's reported results at face value

The two methods modulate different axes of the same design space. AdaJEPA asks *which
layers* should adapt this episode — a discrete, structural choice (Ω), then runs full-rank
gradient steps on whatever's unfrozen. LA-JEPA asks *how much capacity* the current drift
warrants — a continuous rank budget, confined by construction to the predictor. Assuming
AdaJEPA's published results hold, here's what that trade costs and buys each side.

**AdaJEPA**

| Pros | Cons |
|---|---|
| Validated broadly: 4 shift types (shape/visual/dynamics/layout), multiple architectures (ResNet-global, ResNet-spatial, DINO-WM), both GD and CEM planners | Ω itself is a hyperparameter search — their own text: "the best adaptation target is environment-dependent" — nothing picks it automatically per deployment |
| Dead simple: one gradient step, training-rate default, no extra machinery — "robust, not highly sensitive to Ω choice" | Full-rank updates to a whole block, uncapped over an episode — no monitoring for how far weights drift from the pretrained manifold over many replans (untested since episodes are short, 20–30 steps) |
| Can touch the encoder when the shift is representational (visual/color/layout) — their data shows this matters | No mechanism to *scale* capacity with drift severity — a huge regime change and a tiny one get the same fixed Ω |
| Negligible latency (0.01–0.03s/replan) precisely because Ω is architecturally tiny by choice | Per-episode reset discards everything — no way to accumulate adaptation across a persistent regime; every episode re-pays the same adaptation cost from scratch |

**LA-JEPA**

| Pros | Cons |
|---|---|
| Capacity scales with actual drift (rank grows on spike, prunes when converged) — AdaJEPA has no equivalent, since its Ω is fixed-size regardless of drift magnitude | AdaJEPA's own visual/layout results say predictor-only adaptation underperforms when the mismatch is representational — a *structural* ceiling for LA-JEPA (can't turn on encoder adaptation as an option), not just a tunable choice |
| Prunability gives an interpretable "adaptation has converged" signal and protects planner throughput over long deployments | More machinery = more hyperparameters (trigger threshold, growth rate, prune threshold) — exactly the tuning burden AdaJEPA's single-step/training-lr default claims to avoid |
| Well-suited to *sustained* regime shift (persist/grow across many replans) rather than AdaJEPA's throwaway-per-episode model | SVD monitoring adds per-replan compute; AdaJEPA already owns "negligible latency" as a claim — LA-JEPA needs to clear that same bar, not just assert it |
| Encoder frozen by construction — no risk of representation-space drift/collapse from touching encoder weights, even a little | Low-rank update is a strict subspace of what full fine-tuning of a block can express — for a large enough regime change, matching AdaJEPA's full-rank capacity could require rank so high it erodes the efficiency argument |
| — | No equivalent empirical breadth yet: AdaJEPA has results across 4 shift types and 3 architectures; LA-JEPA's claims currently rest on 3 target benchmarks, not yet run |

**The load-bearing question, if AdaJEPA's results hold:** their paper already shows a
dead-simple recipe (fixed Ω, one step, training lr) is "not highly sensitive" to design
choices and wins broadly. That raises the bar for LA-JEPA — the extra complexity (rank
scheduling + pruning) has to buy something a fixed recipe doesn't, and the most defensible
place to show that is exactly the regime AdaJEPA never tested: sustained/evolving shift
across many episodes, where a fixed-size Ω either over- or under-provisions capacity and a
persistent, prunable rank budget should have room to win.

## AdaJEPA ablation study

Rerun AdaJEPA's exact `LoRA` ablation config (`r=8, α=16`, every linear layer, PushT/PointMaze,
their released hyperparameters) as a baseline, and show LA-JEPA's scheduled-rank/pruned
version beating it head-to-head on the same benchmarks. That single comparison — same task,
same fixed-vs-scheduled rank, controlling for everything else — is the strongest evidence
either paper could offer.

**It doesn't exist yet, and we can't produce it unilaterally.** `robomotic/adajepa`'s
top-level README states the authors' code release is pending ICML — as of this note, the
repo contains only the paper source, not the reference implementation. Everything above is
derived from the arXiv text (`sec/1_main.tex`, `sec/2_app.tex`), not from running their code.
That means:

- Their PushT/PushObj/PointMaze/ResNet-encoder architecture, exact data splits, and training
  recipe (Table in `app:exp`) would all have to be reconstructed from the paper description
  alone to attempt a real rerun — any gap between our reconstruction and their actual code
  (e.g. exact LoRA insertion points, optimizer state handling across replans) would make the
  comparison non-apples-to-apples, and we couldn't tell which differences are ours vs. theirs.
- Until the reference code lands, any claim of the form "we beat their LoRA ablation" should
  be treated as *not yet falsifiable against their actual system* — a reason to soften public
  claims now and revisit once code is out, not a reason to skip the comparison.
- The more honest near-term move: reproduce LA-JEPA's own scheduled-rank mechanism on
  AdaJEPA's benchmarks (PushT/PointMaze) as best we can from the paper, report it as an
  approximate/unverified comparison, and explicitly flag it as provisional pending their code
  release — then redo it properly once `robomotic/adajepa` ships.

## Work in progress: LA-JEPA on PushT (and, maybe, PointMaze)

**Status: planned, not started.** Given the "reproduce their own benchmarks" move above is
blocked on their code release, the more useful near-term work is running *our* mechanism on
*their* task family now, using infrastructure we already have working, rather than waiting.

**PushT: feasible now, low infra risk.** `stable-worldmodel` (the framework
`reproduction_swm` already runs against for TwoRoom) ships a native `swm/PushT-v1`
environment — Pymunk physics, same success criterion DINO-WM/AdaJEPA use (agent+block
position error < 20px, orientation error < 20°). No new environment plumbing needed: swap
`reproduction_swm`'s existing LeWM + `WorldModelPolicy` + CEM/GD pipeline from TwoRoom onto
`swm/PushT-v1`.

**PointMaze: deferred.** It is not available in `stable-worldmodel` (checked `docs/envs/`:
TwoRoom, Push-T, ALE, Craftax, DMC, Gymnasium-Robotics/Fetch, OGB, piecewise — no maze env).
Adding it would mean pulling in D4RL/Gymnasium-Robotics maze environments separately, which
risks repeating the MuJoCo/legacy-dependency infrastructure fight `reproduction_swm/README.md`
already documents from the DINO-WM reproduction attempt. Treated as a stretch goal, revisited
only if PushT results are promising enough to justify the infra cost.

**The actual work, once the env is picked:** the harder part isn't the environment, it's
porting LA-JEPA's Algorithm 1 out of the synthetic proof-of-concept
(`proof_of_concept/run_poc.py` — a 2D point-mass, MLP encoder, linear predictor, gravity-switch
shift) into LeWM's real ViT-style causal transformer predictor: LoRA-wrapping the predictor's
linear layers, replacing the PoC's synthetic `σ_z² = μ_0/d` KL-drift estimate with one computed
from real LeWM latents, and wiring the expand/prune trigger into the same replan-boundary hook
`AdaJEPAWorldModelPolicy.get_action()` already uses. This is comparable in scope to the porting
work AdaJEPA's own reproduction did for its full-rank `select_omega` mechanism.

**Comparison plan:** Frozen vs. `AdaJEPAWorldModelPolicy` (full-rank `predlast+enclast`,
already implemented in `reproduction_swm`) vs. a new `LAJEPAWorldModelPolicy` (scheduled-rank
LoRA), all on held-out `swm/PushT-v1` episodes, same dataset-driven evaluation protocol
`run_compare.py` already uses for TwoRoom.

**Caveat, same as above:** this will not be an exact reproduction of AdaJEPA's published PushT
numbers — different training recipe (LeWM vs. their custom ResNet+ViT), different scale, no
PushObj shape variants. Any resulting comparison is "same task family, our own baselines,"
not a benchmarked reproduction of their paper — report it with that qualification, not as
"we beat AdaJEPA on PushT."

## References

- Di Prodi, P. (2026). *Don't Blame the Encoder, Fix the Predictor: Online LoRA Adaptation
  for Shifting JEPA Dynamics*. Zenodo. https://zenodo.org/records/20162474.
  DOI: [10.5281/zenodo.20162474](https://doi.org/10.5281/zenodo.20162474). Published 13 May 2026.
- Wang, Y., Bounou, O., LeCun, Y., Ren, M. (2026). *AdaJEPA: An Adaptive Latent World Model*.
  arXiv:2606.32026. https://arxiv.org/abs/2606.32026
- Di Prodi, P. Z-taxonomy companion paper (dynamical complexity axis, KL-drift definition).
  Zenodo. DOI: [10.5281/zenodo.20017759](https://doi.org/10.5281/zenodo.20017759)
