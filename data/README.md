# data/

Everything the pipeline downloads or builds goes here. Almost all of it is too large for git (MegaScenes metadata
and poses, about 300 scene folders with images and depth, checkpoints, renders) and is ignored. The small files below
are kept in git because they define the experiments or hold their results.

| Path | What |
|---|---|
| `multiscene_plan/PLAN.md` | the multi-scene experiment plan: place selection, hold-outs, storage, build order |
| `multiscene_plan/scenes_train_ms1.txt`, `scenes_train_ms2.txt`, `scenes_heldout.txt` | the scene folders of the two training runs and the 11 held-out places |
| `multiscene_plan/ms1_args.txt`, `ms2_args.txt` | the exact training arguments of ms1 and ms2 |
| `multiscene_plan/dataset_stats.json` | statistics of the multi-scene dataset (`scripts/mvgen/dataset_stats.py`) |
| `multiscene_plan/change/` | Wikidata build years and dated events of 5,009 candidate places (`wikidata_change.py`) |
| `tables/census_scenes.csv`, `census_models.csv` | the census of the 5,000 largest MegaScenes reconstructions (+175 big scenes with small or no models): dated photos per era, posed photos, gates |
| `benchmark/nsc/` | the benchmark against Neural Scene Chronology: view sets (`sets.json`), cameras, scores (`scores_{right,left,full}.{json,md}`), comparison sheets (`figures/`, `figures_slides/`), dense NSC on Notre-Dame (`dense/`) |
| `experiments/mvgen/multi/ms1/log.jsonl`, `ms2/log.jsonl` | the training logs of the two multi-scene runs (loss, probes, learning rate per step) |
| `experiments/mvgen/eval_look1/{ms1_step220000,ms2_step220000,released}/results.json` | the held-out Notre-Dame evaluation (`scripts/mvgen/eval_dates.py`) of ms1 and ms2 at step 220,000 and of the released model: losses with true, wrong and unknown dates per view set |
| `experiments/mvgen/nvs_test*/results.json`, `experiments/seva/nvs_test21/` | untouched MVGenMaster vs untouched SEVA (21 frames) on the same Notre-Dame view sets |
| `vet/` | vetting places for historical change: the judged old/modern pairs of the benchmark and of the candidate places, and the ranking (`scripts/vet/`) |
| `sample_images/riverview/` | sample images for the 3D reconstruction tools |

To rebuild the rest, follow the main README: `scripts/data/` (index, metadata, poses, dates, census),
`scripts/mvgen/build_scene.py` with `prepare_depth.py` and `prepare_look.py` (scene folders), then training and
evaluation.
