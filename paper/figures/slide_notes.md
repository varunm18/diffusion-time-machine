# Slide notes for the method and data figures

Figures: `pdf/method.pdf`, `pdf/data.pdf` (previews in `previews/`). Rebuild with
`.venv/bin/python paper/figures/make_assets.py && .venv/bin/python paper/figures/build_figures.py`.

## Method (`method.pdf`)

- **Notation:** k indexes the references (input views), j the targets, and i any of the 8 views; the date and the appearance
  are per view (d_i = d_k for a reference, τ for a target).
- **Base model: MVGenMaster**, a multi-view diffusion model built on the Stable Diffusion 2.1 U-Net. From 3
  reference photos with cameras and depth, it draws the views of new target cameras, all in one pass. Every view
  attends to every other (multi-view self-attention), so the new views agree with each other.
- **3D priors (from MVGenMaster):** each reference's depth warps its pixels into every target camera. Each target
  view gets, at full resolution (H×W = 512×512):
  - the warped reference pixels, RGB plus validity (4 channels);
  - its Plücker rays (6 channels);
  - a reference/target mask (1 channel).

  A strided CNN takes these 11 channels down ×8 to the latent grid (h×w = 64×64). There they are joined by a 3D
  position encoding (193 channels, below) and added to the U-Net's first features (`conv_in` of the latent:
  4 channels, encoded references or noisy targets). This prior path is MVGenMaster's and is frozen.
- **3D position encoding (MVGenMaster's "3DPE"):** for each latent cell of each view, the world (x, y, z) of the
  scene point seen there.
  - References: their own pixels back-projected with their depth.
  - Targets: the references' points forward-warped into the target camera (nearest point wins).
  - Encoding: x, y, z are normalized to [0, 1] over the sample, then each axis gets sin and cos at 32 frequencies
    (3 × 32 × 2 = 192 channels), plus a mask of where a point landed (1). Cells nothing lands on are 0.
  - Why: a target cell and the reference pixel that see the same 3D point carry the same code, an explicit
    correspondence that does not depend on color. Plücker rays describe each camera's rays; this describes where
    the scene is.
- **Ours: a date for every view.** References carry their capture date; targets carry the date we ask for (τ). The
  year becomes 17 Fourier features (t = (year − 1900)/100; sin and cos at periods of 200, 100, …, 1.6 years; plus t).
  An MLP maps them to 1280 numbers, the size of the timestep embedding, and the result is added to it (e_k), so every
  ResBlock reads it.
- **Ours: an appearance code for every view.** It is 24 numbers computed from the photo, with no training, always in the same
  order:
  - the whole image's mean color and its spread (6);
  - the mean color (RGB) of 5 class groups (5 × 3). SegFormer-B2 labels every pixel with one of the 150 ADE20K
    classes, and we group a few of them:
    - sky: sky;
    - building: wall, building, house, skyscraper, bridge, tower;
    - vegetation: tree, grass, plant, flower, palm;
    - ground: road, sidewalk, earth, floor, path, sand, stairs;
    - water: water, sea, river, lake.

    Other classes (people, cars, …) belong to no group but count in the whole-image numbers;
  - the tone: gray, sepia or color (3).

  The figure shows it as tiles, one per slot: the whole image in its mean color, then each class's region painted in
  that class's mean color, then the tone (a rainbow for a color photo). The model never sees the class map, only the
  24 numbers. Because the slots are fixed, it learns from the data what each slot means (e.g. that slots 7–9 go with
  the sky).
  - A class the photo does not show gets the dataset's average (0 once standardized).
  - In training such entries are filled from another photo, so an entry never tells whether a class is present, and
    30% of class entries are randomly replaced by the average, so the model copes with missing ones.

  A second MLP (24 → 1280) adds it to the timestep embedding the same way. It explains *how the photo looks*
  (black-and-white, sepia, light), so the date has to explain *what the place looked like*. Without it, the date
  learned photo tone: swapping the date moved the appearance by +0.63 sd. With it, the shift is +0.06 sd.
- **Trained:**
  - date MLP 0.67 M;
  - appearance MLP 0.67 M;
  - LoRA rank 32 on attention, FFN and the ResBlocks' time projection, 10.3 M (11.7 M in all).

  Everything else is frozen. The output layers start at zero, so at step 0 the model *is* MVGenMaster.
- **Sampling:** the targets start as noise z_t. Each step, the U-Net predicts the denoised latent z_{t−1}, which goes back
  in as the next z_t (the references stay clean); after the last step the clean latent z_0 is decoded.
- **Training:** MVGenMaster's v-prediction loss on the 5 target latents, with the references given clean.
  - Dropout: in 10% of samples all dates become a learned "unknown" input; appearance codes are dropped in 50% of views; cameras
    and 3D priors are dropped as in MVGenMaster.
  - Optimization: AdamW, lr 1e-4, bf16, EMA 0.999, 4 GPUs.
- **Inference:**
  - Same inputs and cameras, one pass per date. Classifier-free guidance 2; a date-free unconditional branch
    amplifies the date's effect.
  - Up to 25 views along a camera path, consistent enough to feed to a feed-forward 3D Gaussian splatting model
    (AnySplat) for a fly-through at that date.
- **The example in the figure:** 3 photos from 2010–2017 (before the 2019 fire). At τ = 2016 the spire stands; at
  τ = 2021 the apse is under scaffolding with no spire. Notre-Dame is a training place.

## Data (`data.pdf`)

- **Source: MegaScenes.** It provides Wikimedia Commons photos of landmarks with COLMAP reconstructions (camera
  poses, 3D points). We surveyed its 802 largest scenes, counting photos per era and how many old photos are posed
  and linked to modern ones.
- **Dates:** each photo gets a capture-date interval with a confidence, parsed from its Commons metadata and title
  ("1890s" → 1890–1899). Training draws a year inside the interval.
- **Selecting places (131):**
  - 49 *core*: old photos already posed and linked to modern ones;
  - 52 *extension*: old photos that are not posed yet;
  - 30 *modern*: modern photos only, for geometry and appearance diversity.

  At most 3 places per city, a cap per photo archive, and no interiors. 13 whole places are held out (11 usable), so
  the model never sees a photo of them; 118 places are used for training.
- **Dataset:** 35,758 dated, posed photos, 2,639 of them from before 1970; 29,205 training views after the hold-out.
  Within each place, 10% of each era's photos are also held out. Notre-Dame has 1,115 usable photos, 1859–2023.
- **Per photo:**
  - Depth-Pro depth, scaled to the photo's COLMAP points. Only photos with reliable depth can be references.
  - SegFormer-B2 (ADE20K) classes, which give the appearance code.
  - Duplicate, stereo-card and rolled images are flagged and excluded.
- **Per pair:** co-visibility, the number of COLMAP points two photos share. It picks views that see the same thing.
- **One training sample:**
  - The place: Notre-Dame 15% of the time; otherwise in proportion to the square root of its size.
  - Targets: an anchor photo and its 4 most co-visible photos of the same period.
  - References: 3 co-visible photos with depth, from *another period* half of the time (as in the figure: before vs.
    after the fire). This way the model learns to change a place, not just copy it.
- **Decoupling date and tone:**
  - 10% of color photos are turned gray and 5% sepia, keeping their real date.
  - Old (pre-1970) anchors are boosted to 20% of a place's draws when it has at least 10 of them.
- **Second run (ms2):** adds 59 places the same way, for 177 places and 43,530 training views. It excludes every
  photo that ms1 holds out.
