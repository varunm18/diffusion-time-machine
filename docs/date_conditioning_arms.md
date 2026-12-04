# Stronger date conditioning: arms A, B and C (plan, 2026-11-30)

## Why

Today the date enters MVGenMaster in one place. Each view's date goes through Fourier features (t = (year − 1900) / 100,
`sin/cos(2^k π t)` for k = 0..7, plus t) and an MLP, and the result is added to the timestep embedding `emb(t)`.
Every ResBlock reads that sum through its time projection, as a per-channel shift of its features. The date never
reaches the attention layers except through LoRA, and nothing in the model knows how far apart in time two views are.

But a target is drawn mostly by copying from the references, along two paths that both ignore time:

- **multi-view self-attention:** target tokens attend to reference tokens (full attention over all views' tokens in
  the 11 transformer blocks of width 640 and 1280; the 5 blocks of width 320 attend within each view; the 3D position
  encoding is added to queries and keys);
- **the warped-pixel prior:** the references' pixels, forward-warped into each target with depth, go through a small
  strided CNN and are added to the first U-Net features (`conv_in`).

On places that really changed and that the model never saw (the iconic test set, `data/benchmark/iconic/`), the
renders keep the references' structure: from modern references, Hiroshima's 1916–1930 targets come out as today's ruin
in sepia; Sydney's 1966–1971 targets show the finished shells.

**Goal:** let the date steer *what is copied from which reference*, give it more direct control of the features, and
encode it in a way that suits many places, without losing quality. Three architecture arms, each against a control, no loss or sampling tricks (they stay separate
arms, per the project rule).

## The arms

All four runs start from the same ms1 checkpoint (proposed: step 360,000, the last one saved), train on ms1's 118
places with ms1's sampler, data, optimizer and seed, for the same number of steps. New parameters are zero-initialized
so that **every arm equals ms1 at its first step**; the existing parameters (date and appearance MLPs, LoRA) keep
training as in ms1.

### Control: plain continuation

ms1's recipe, unchanged. Separates the effect of the new modules from the effect of more training.

### Arm A: time-gap-aware copying (attention bias + prior gate)

**A1. Time-gap bias in the multi-view self-attention.** For every pair of views (query view *i*, key view *j*) of a
sample, a small MLP maps the pair's features to one bias per head, added to the attention logits of every token of *i*
attending to every token of *j*:

- features: Fourier features of the signed gap Δt = date(i) − date(j) (same encoding as the dates, on the gap), whether
  *i* and *j* are references, and an "unknown" flag when either date is unknown (the unconditional branch of guidance,
  date dropout); same-view pairs get Δt = 0;
- one shared MLP trunk with a per-layer output head (one bias per attention head) for the 11 multi-view attention
  layers, output heads zero-initialized, so the bias starts at exactly 0;
- implementation without an `[L, L]` mask (L = views × tokens, too large at 64 × 64 latents): the bias depends only
  on the view pair, so it is added as extra query and key channels. The query gets a one-hot of its view, the key gets
  the bias column `M[:, view(k)]`, and their dot product is `M[view(q), view(k)]` (scaled by √d to cancel the softmax
  scaling). With 8 views this adds 8 channels per head (64 → 72), and the call stays in
  `F.scaled_dot_product_attention`. The change is confined to MVGenMaster's attention processor (`attention_processor.py`,
  the full-attention branch), installed by our model wrapper (`timemachine.mvgen.model`) when the model is built;
  MVGenMaster's checkout is not edited.

**A2. Time-gap FiLM on the warped-pixel prior.** The prior CNN's output (320 channels at the latent resolution) is
scaled and shifted per target view, `p ← p · (1 + γ) + β`, with `γ, β` from an MLP of the target's date and its gaps to
the three references (Fourier features of each signed gap, sorted, plus their mean and minimum magnitude), zero-initialized.
This lets the model discount warped pixels from references far away in time. It is a learned, graded version of the
existing `cross_date_pixels` switch (which drops them outright).

Parameters: A1 about 0.1 M (a 256-wide shared trunk and 11 small output heads of 10–20 values), A2 about 0.4 M. Cost per step: the 8 extra channels per head and the small MLPs; expected under 10%.

### Arm B: multiplicative date modulation (adaLN-zero style)

Today the date is a per-channel *addition* inside ResBlocks. Arm B adds *scale, shift and gate*, also in the
transformer blocks, from the per-view date embedding (the existing date MLP's output, 1280-d):

- **ResBlocks:** after the second normalization, `h ← h · (1 + γ) + β` per view (γ, β from the date embedding);
- **transformer blocks (attention and FFN):** DiT's adaLN-zero on each sub-layer: the normalized input is scaled and
  shifted, and the sub-layer's output is multiplied by `1 + g` before it joins the residual (γ, β, g from the date
  embedding);
- all projections low-rank (1280 → 64 → the layer's width) to keep the parameter count near the LoRA's, the last
  layer zero-initialized, so γ = β = g = 0 at the start.

Parameters: about 5–8 M (rank 64 over the ResBlocks and transformer sub-layers of all levels). Cost per step: expected
10–15%. The same mechanism was written for SEVA (`src/timemachine/seva/model/date_film.py`) but those runs were
invalid (the half-precision bug, `docs/audit_2026-11-19.md`), so it is untested, not failed.

### Arm C: a smooth era encoding (replaces the Fourier features)

The Fourier features (periods 200 down to 1.6 years) suited Notre-Dame alone, where the date had to draw one sharp
edge (April 2019). With many places, a sharp feature at a year applies to every place, while the sharp changes are
place-specific; what is shared is slow (photography, dress, vehicles, signage, cities filling in). The learned ms1
embedding (step 220,000) is jagged: it moves about 4 units per year against a norm of 10.5 (2015 vs 2021: cosine
0.41), it does not order the eras (1950 vs 2000: 0.60; 2000 vs 2020: 0.12), and the features repeat (2200 reads like
2000, 2030 like 1830/1930, both seen in our renders). Measured on ms1 step 220,000 (seed 0, each target's own
appearance, `data/benchmark/date_checks/`, not in git): moving a target's date by 2 years changes the render by 4.4-5.4
gray levels per pixel on average, about half of what 10 years does (8.5-10.4; two seeds differ by 25-30), so the
year-scale jitter reaches the renders; and at places other than Notre-Dame the renders change more across April 2019
(2019.0 vs 2019.6) than across the same half-year at 2017 (+1.1 ± 0.35 gray levels on the NSC benchmark's places,
+1.6 ± 0.3 on the iconic places): Notre-Dame's fire edge leaks, as small changes of detail (no scaffolding appears
elsewhere). Arm C:

- **era knots:** piecewise-linear ramps at knots every 10 years from 1840 to 2030 (clamped: dates after 2030 hold at
  the last knot, before 1840 at the first), the same MLP after them; thin decades borrow from their neighbors through
  the interpolation;
- **uncertainty in the encoding:** each feature averaged over the date's interval (the integrated encoding of
  Mip-NeRF), so a "circa 1890" view gets coarse information and "1 May 1890" the full detail; replaces drawing a
  year inside the interval;
- the date MLP is re-initialized (its output layer at zero), LoRA and the appearance MLP warm-start from ms1;
- place-specific sharp change is left to the references (arm A's time gaps) and, later, same-era example photos.

Arms A and B keep the current encoding, so each comparison changes one factor. If C wins, the next round combines it
with the winning arm.

## Measuring

Same checkpoint steps for all four runs (every 10,000 steps, plus the last).

1. **Training probe (logged):** the held-out Notre-Dame loss with the true, a swapped and an unknown date
   (`rel_gap_swapped`, `rel_gap_unknown` in `log.jsonl`): does the date's share of the loss grow faster than in the
   control?
2. **Held-out Notre-Dame evaluation** (`scripts/mvgen/eval_dates.py`, look1 evaluation sets): the date flip and the
   wrong-date cost, inside and outside the changed region.
3. **The iconic test set** (11 sets, 55 targets): for each target, the render at its own date against the render at
   the references' date, both with the target's appearance code (paired, per target). A stronger date makes this gap
   larger and in the right direction; also the comparison sheets, by eye, for Hiroshima, Coventry, Piccadilly, Sydney.
4. **Quality guard: the NSC benchmark** (57 targets): PSNR / SSIM / LPIPS with the target's appearance must stay within
   noise of the control (proposed: no worse than 0.2 dB PSNR or 0.01 LPIPS).
5. **Null check:** on places that did not change between two modern dates (2014 vs 2022, same cameras, noise and
   appearance code), the date must not change the building more than in the control.
6. **Date smoothness and leaks (for arm C):** how much a render changes when only its date moves by 2 and by 10
   years (same seed), against the change between two seeds; and whether places other than Notre-Dame change more
   across April 2019 (2019.0 vs 2019.6) than across the same half-year at 2017.0 vs 2017.6. A good encoding changes a
   render little for 2 years and clearly for 10, and shows no Notre-Dame edge elsewhere.

**Decision rule (proposed, for the team to agree):** an arm is kept if it increases the wrong-date cost on Notre-Dame
and the date gap on the iconic set by at least two standard errors over the control, passes the quality guard and
the null check. If several pass, combine them; if neither, the next step is date tokens through the unused cross-attention
slot (MVGenMaster removed SD 2.1's text cross-attention) and same-era example photos.

## Compute

Measured on ms1: 1.04 s per step on 4 RTX A6000 (1 sample of 8 views per GPU, bf16 autocast, gradient checkpointing,
8.8 GB per GPU). ms2 runs at 1.23 s per step on 4 RTX A5000.

| Run | Steps | Expected time on 4 A6000 |
|---|---|---|
| control | 50,000 | ~14.5 h |
| arm A | 50,000 | ~15–16 h |
| arm B | 50,000 | ~16–17 h |
| arm C | 50,000 | ~14.5 h |

About 60 h of one 4-GPU node, or about 16 h with four jobs in parallel (two fit in the `vulcan-high` QOS and two in
`vulcan-medium`, or H200s). Evaluation per checkpoint: about 1 GPU-hour (Notre-Dame evaluation, the two test sets, 3 seeds).
Before the full runs, a gate per arm on one GPU: the zero-initialized model reproduces ms1's loss exactly at step 0
(as `scripts/mvgen/check_step.py` does for the released model), and a 2,000-step run whose probe moves.

## Implementation order

1. ~~Arm C's encoding (era knots, integrated over the interval) behind `--date-encoding {fourier,knots}`, with tests:
   clamping outside 1840-2030, an exact date equals the point encoding, a wide interval smooths it.~~
   **Done 2026-12-04** (`docs/date_encoding.md`). Two changes to this plan, both to make the comparison
   sharper rather than to change the arm: the interval averaging is its own flag (`--date-interval
   {draw,integrate}`) and not part of the encoding, so a run can tell which of the two factors did the
   work; and the knot basis is a choice (`--date-knot-basis {hat,ramp}`), because the two bases are one
   fixed linear map apart and so can compute the same functions, while the gradient geometry they give
   the MLP is quite different (a tent date reaches 2 knots, a ramp date every knot before it). The arm's
   starting checkpoint is written by `scripts/mvgen/fork_date_arm.py`, since a new encoding changes the
   date MLP's input width and cannot be resumed into; measurement 6 below is
   `scripts/mvgen/date_encoding_report.py`, which also reproduces the ms1 numbers quoted above.
2. Arm A: the attention-processor patch (view-pair bias via extra channels) and the prior FiLM, behind flags in
   `timemachine.mvgen.model` (`--date-attn-bias`, `--date-prior-film`); tests: zero bias at init, the bias reaches the
   right view pairs, the unknown-date path.
3. Arm B: the modulation layers (`--date-adaln`), tests as in 2.
4. Gates (step-0 identity for A and B, 2,000 steps for all), then the four runs from the same checkpoint and seed.
