# Units of code and their tests

Written by `python tests/unit_map.py > tests/UNITS.md`. A unit is one Python file; its tests are the test files that import it or load it as a script (with their number of test functions). How to run them: [`tests/README.md`](README.md).

**162 of 162 units have tests; 2863 test functions in 133 test files.**

## The method: date-conditioned MVGenMaster (`src/timemachine/mvgen`)

| Unit | Tests |
|---|---|
| `src/timemachine/mvgen/data.py` | [`scripts/test_mvgen_benchmark_render.py`](scripts/test_mvgen_benchmark_render.py) (19), [`scripts/test_mvgen_fit_readout.py`](scripts/test_mvgen_fit_readout.py) (29), [`scripts/test_mvgen_look_edit.py`](scripts/test_mvgen_look_edit.py) (18), [`scripts/test_mvgen_make_benchmark_sets.py`](scripts/test_mvgen_make_benchmark_sets.py) (16), [`scripts/test_mvgen_mark_heldout_leaks.py`](scripts/test_mvgen_mark_heldout_leaks.py) (15), [`scripts/test_mvgen_prepare_look.py`](scripts/test_mvgen_prepare_look.py) (29), [`scripts/test_mvgen_render_path.py`](scripts/test_mvgen_render_path.py) (38), [`scripts/test_mvgen_scene_sets.py`](scripts/test_mvgen_scene_sets.py) (8), [`scripts/test_mvgen_search_paths.py`](scripts/test_mvgen_search_paths.py) (39), [`scripts/test_nsc_scene_to_nsc.py`](scripts/test_nsc_scene_to_nsc.py) (19), [`test_mvgen_data.py`](test_mvgen_data.py) (49), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_multiscene.py`](test_mvgen_multiscene.py) (37), [`test_mvgen_regions.py`](test_mvgen_regions.py) (24), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/mvgen/date.py` | [`test_era_encoding.py`](test_era_encoding.py) (47), [`test_mvgen_date_encoding.py`](test_mvgen_date_encoding.py) (20), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_model.py`](test_mvgen_model.py) (28), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/mvgen/date_arms.py` | [`test_date_arms.py`](test_date_arms.py) (44), [`test_mvgen_date_encoding.py`](test_mvgen_date_encoding.py) (20) |
| `src/timemachine/mvgen/evaluation.py` | [`test_eval_stats.py`](test_eval_stats.py) (46), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32) |
| `src/timemachine/mvgen/look.py` | [`scripts/test_mvgen_benchmark_render.py`](scripts/test_mvgen_benchmark_render.py) (19), [`scripts/test_mvgen_look_edit.py`](scripts/test_mvgen_look_edit.py) (18), [`scripts/test_mvgen_prepare_look.py`](scripts/test_mvgen_prepare_look.py) (29), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_multiscene.py`](test_mvgen_multiscene.py) (37) |
| `src/timemachine/mvgen/model.py` | [`scripts/test_mvgen_benchmark_render.py`](scripts/test_mvgen_benchmark_render.py) (19), [`scripts/test_mvgen_look_edit.py`](scripts/test_mvgen_look_edit.py) (18), [`scripts/test_mvgen_render_path.py`](scripts/test_mvgen_render_path.py) (38), [`scripts/test_mvgen_search_paths.py`](scripts/test_mvgen_search_paths.py) (39), [`scripts/test_mvgen_train_multi.py`](scripts/test_mvgen_train_multi.py) (27), [`test_date_arms.py`](test_date_arms.py) (44), [`test_mvgen_date_encoding.py`](test_mvgen_date_encoding.py) (20), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_model.py`](test_mvgen_model.py) (28), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_step.py`](test_mvgen_step.py) (33), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/mvgen/multiscene.py` | [`scripts/test_mvgen_mark_heldout_leaks.py`](scripts/test_mvgen_mark_heldout_leaks.py) (15), [`scripts/test_mvgen_search_paths.py`](scripts/test_mvgen_search_paths.py) (39), [`scripts/test_mvgen_train_multi.py`](scripts/test_mvgen_train_multi.py) (27), [`scripts/test_nsc_scene_to_nsc.py`](scripts/test_nsc_scene_to_nsc.py) (19), [`test_mvgen_multiscene.py`](test_mvgen_multiscene.py) (37) |
| `src/timemachine/mvgen/probes.py` | [`scripts/test_mvgen_benchmark_render.py`](scripts/test_mvgen_benchmark_render.py) (19), [`scripts/test_mvgen_look_edit.py`](scripts/test_mvgen_look_edit.py) (18), [`scripts/test_mvgen_render_path.py`](scripts/test_mvgen_render_path.py) (38), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_regions.py`](test_mvgen_regions.py) (24), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/mvgen/profiling.py` | [`test_mvgen_profiling.py`](test_mvgen_profiling.py) (33) |
| `src/timemachine/mvgen/readout.py` | [`scripts/test_mvgen_fit_readout.py`](scripts/test_mvgen_fit_readout.py) (29), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34) |
| `src/timemachine/mvgen/regions.py` | [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_regions.py`](test_mvgen_regions.py) (24), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32) |
| `src/timemachine/mvgen/step.py` | [`scripts/test_mvgen_search_paths.py`](scripts/test_mvgen_search_paths.py) (39), [`scripts/test_mvgen_train_multi.py`](scripts/test_mvgen_train_multi.py) (27), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_step.py`](test_mvgen_step.py) (33), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/mvgen/sweep.py` | [`test_mvgen_sweep.py`](test_mvgen_sweep.py) (45) |
| `src/timemachine/mvgen/trainer.py` | [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |

## Date encodings, LoRA, which views see a date (`src/timemachine/conditioning`)

| Unit | Tests |
|---|---|
| `src/timemachine/conditioning/date_embedding.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32), [`scripts/test_seva_inspect_checkpoint.py`](scripts/test_seva_inspect_checkpoint.py) (25), [`test_era_encoding.py`](test_era_encoding.py) (47), [`test_lora.py`](test_lora.py) (5), [`test_model.py`](test_model.py) (5), [`test_mvgen_model.py`](test_mvgen_model.py) (28) |
| `src/timemachine/conditioning/date_views.py` | [`test_conditioning_date_views.py`](test_conditioning_date_views.py) (13) |
| `src/timemachine/conditioning/era_encoding.py` | [`test_date_arms.py`](test_date_arms.py) (44), [`test_era_encoding.py`](test_era_encoding.py) (47), [`test_mvgen_date_encoding.py`](test_mvgen_date_encoding.py) (20) |
| `src/timemachine/conditioning/lora.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32), [`test_lora.py`](test_lora.py) (5), [`test_mvgen_model.py`](test_mvgen_model.py) (28), [`test_training.py`](test_training.py) (17) |

## Dating Commons photos (`src/timemachine/dating`)

| Unit | Tests |
|---|---|
| `src/timemachine/dating/interval.py` | [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_interval.py`](test_interval.py) (5), [`test_resolve.py`](test_resolve.py) (8), [`test_sources.py`](test_sources.py) (15) |
| `src/timemachine/dating/medium.py` | [`test_dating_medium.py`](test_dating_medium.py) (14), [`test_dating_pipeline.py`](test_dating_pipeline.py) (27) |
| `src/timemachine/dating/pipeline.py` | [`test_dating_pipeline.py`](test_dating_pipeline.py) (27) |
| `src/timemachine/dating/resolve.py` | [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_resolve.py`](test_resolve.py) (8) |
| `src/timemachine/dating/sources/categories.py` | [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_sources.py`](test_sources.py) (15) |
| `src/timemachine/dating/sources/exif.py` | [`test_sources.py`](test_sources.py) (15) |
| `src/timemachine/dating/sources/qs.py` | [`test_sources.py`](test_sources.py) (15) |
| `src/timemachine/dating/sources/text.py` | [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_sources.py`](test_sources.py) (15) |
| `src/timemachine/dating/sources/title.py` | [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_sources.py`](test_sources.py) (15) |

## MegaScenes access (`src/timemachine/megascenes`)

| Unit | Tests |
|---|---|
| `src/timemachine/megascenes/colmap.py` | [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_data.py`](test_data.py) (13), [`test_megascenes.py`](test_megascenes.py) (9) |
| `src/timemachine/megascenes/index.py` | [`scripts/test_iconic_harvest.py`](scripts/test_iconic_harvest.py) (45), [`test_megascenes.py`](test_megascenes.py) (9), [`test_megascenes_index.py`](test_megascenes_index.py) (24) |
| `src/timemachine/megascenes/metadata.py` | [`scripts/test_iconic_harvest.py`](scripts/test_iconic_harvest.py) (45), [`test_dating_medium.py`](test_dating_medium.py) (14), [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_megascenes.py`](test_megascenes.py) (9), [`test_megascenes_metadata.py`](test_megascenes_metadata.py) (33) |
| `src/timemachine/megascenes/poses.py` | [`test_data_views.py`](test_data_views.py) (21), [`test_megascenes_poses.py`](test_megascenes_poses.py) (13) |
| `src/timemachine/megascenes/s3.py` | [`scripts/test_data_pose_old_photos.py`](scripts/test_data_pose_old_photos.py) (35), [`scripts/test_data_process_scenes_generic_ua.py`](scripts/test_data_process_scenes_generic_ua.py) (2), [`scripts/test_iconic_old_photos.py`](scripts/test_iconic_old_photos.py) (70), [`scripts/test_vet_build_pairs.py`](scripts/test_vet_build_pairs.py) (28), [`test_data_images.py`](test_data_images.py) (19), [`test_megascenes.py`](test_megascenes.py) (9), [`test_megascenes_metadata.py`](test_megascenes_metadata.py) (33), [`test_megascenes_poses.py`](test_megascenes_poses.py) (13), [`test_megascenes_s3.py`](test_megascenes_s3.py) (22) |

## Posing old photos (`src/timemachine/posing`)

| Unit | Tests |
|---|---|
| `src/timemachine/posing/align.py` | [`test_posing.py`](test_posing.py) (8) |
| `src/timemachine/posing/batches.py` | [`test_posing.py`](test_posing.py) (8) |
| `src/timemachine/posing/pnp.py` | [`scripts/test_data_pose_old_photos.py`](scripts/test_data_pose_old_photos.py) (35), [`test_posing_pnp.py`](test_posing_pnp.py) (36) |
| `src/timemachine/posing/register.py` | [`scripts/test_data_pose_with_vggt.py`](scripts/test_data_pose_with_vggt.py) (16), [`test_posing.py`](test_posing.py) (8) |
| `src/timemachine/posing/retrieval.py` | [`test_posing_retrieval.py`](test_posing_retrieval.py) (10) |
| `src/timemachine/posing/vggt.py` | [`test_posing_vggt.py`](test_posing_vggt.py) (14) |

## Datasets, hold-outs, splits, metrics (`src/timemachine/data`, `eval`, `analysis`, `config.py`)

| Unit | Tests |
|---|---|
| `src/timemachine/analysis/census.py` | [`test_analysis_census.py`](test_analysis_census.py) (23), [`test_census.py`](test_census.py) (3) |
| `src/timemachine/config.py` | [`scripts/test_data_build_scene_dataset.py`](scripts/test_data_build_scene_dataset.py) (13), [`scripts/test_data_census.py`](scripts/test_data_census.py) (8), [`scripts/test_data_fetch_index.py`](scripts/test_data_fetch_index.py) (8), [`scripts/test_data_pose_with_vggt.py`](scripts/test_data_pose_with_vggt.py) (16), [`scripts/test_data_process_scenes.py`](scripts/test_data_process_scenes.py) (18), [`scripts/test_iconic_harvest.py`](scripts/test_iconic_harvest.py) (45), [`scripts/test_iconic_match.py`](scripts/test_iconic_match.py) (30), [`scripts/test_iconic_old_photos.py`](scripts/test_iconic_old_photos.py) (70), [`scripts/test_iconic_summarize.py`](scripts/test_iconic_summarize.py) (30), [`scripts/test_vet_build_pairs.py`](scripts/test_vet_build_pairs.py) (28), [`scripts/test_vet_select_shortlist.py`](scripts/test_vet_select_shortlist.py) (16), [`test_analysis_census.py`](test_analysis_census.py) (23), [`test_config.py`](test_config.py) (18), [`test_data_images.py`](test_data_images.py) (19), [`test_data_views.py`](test_data_views.py) (21), [`test_dating_pipeline.py`](test_dating_pipeline.py) (27), [`test_megascenes.py`](test_megascenes.py) (9), [`test_megascenes_metadata.py`](test_megascenes_metadata.py) (33), [`test_megascenes_poses.py`](test_megascenes_poses.py) (13), [`test_megascenes_s3.py`](test_megascenes_s3.py) (22), [`test_mvgen_look.py`](test_mvgen_look.py) (33) |
| `src/timemachine/data/cameras.py` | [`scripts/test_data_pose_with_vggt.py`](scripts/test_data_pose_with_vggt.py) (16), [`scripts/test_mvgen_build_scene.py`](scripts/test_mvgen_build_scene.py) (29), [`scripts/test_seva_seva_on_sample.py`](scripts/test_seva_seva_on_sample.py) (19), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_data.py`](test_data.py) (13), [`test_mvgen_dataset_build.py`](test_mvgen_dataset_build.py) (38), [`test_mvgen_regions.py`](test_mvgen_regions.py) (24), [`test_posing.py`](test_posing.py) (8), [`test_posing_pnp.py`](test_posing_pnp.py) (36), [`test_splits.py`](test_splits.py) (20) |
| `src/timemachine/data/dataset.py` | [`scripts/test_mvgen_prepare_look.py`](scripts/test_mvgen_prepare_look.py) (29), [`scripts/test_nsc_scene_to_nsc.py`](scripts/test_nsc_scene_to_nsc.py) (19), [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18), [`scripts/test_seva_export_nvs_samples.py`](scripts/test_seva_export_nvs_samples.py) (24), [`scripts/test_seva_retrieval_baseline.py`](scripts/test_seva_retrieval_baseline.py) (13), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_data.py`](test_data.py) (13), [`test_holdout.py`](test_holdout.py) (8), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_regions.py`](test_mvgen_regions.py) (24) |
| `src/timemachine/data/holdout.py` | [`scripts/test_mvgen_scene_sets.py`](scripts/test_mvgen_scene_sets.py) (8), [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18), [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_holdout.py`](test_holdout.py) (8), [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_multiscene.py`](test_mvgen_multiscene.py) (37), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `src/timemachine/data/images.py` | [`test_data.py`](test_data.py) (13), [`test_data_images.py`](test_data_images.py) (19) |
| `src/timemachine/data/preview.py` | [`test_data_preview.py`](test_data_preview.py) (8) |
| `src/timemachine/data/sampling.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32), [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18), [`scripts/test_seva_export_nvs_samples.py`](scripts/test_seva_export_nvs_samples.py) (24), [`scripts/test_seva_render_probes.py`](scripts/test_seva_render_probes.py) (19), [`scripts/test_seva_retrieval_baseline.py`](scripts/test_seva_retrieval_baseline.py) (13), [`scripts/test_seva_seva_baseline.py`](scripts/test_seva_seva_baseline.py) (35), [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_data.py`](test_data.py) (13), [`test_holdout.py`](test_holdout.py) (8) |
| `src/timemachine/data/views.py` | [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_data.py`](test_data.py) (13), [`test_data_views.py`](test_data_views.py) (21) |
| `src/timemachine/eval/benchmark.py` | [`test_eval_benchmark.py`](test_eval_benchmark.py) (42), [`test_eval_claims.py`](test_eval_claims.py) (46) |
| `src/timemachine/eval/claims.py` | [`test_eval_claims.py`](test_eval_claims.py) (46) |
| `src/timemachine/eval/metrics.py` | [`test_metrics.py`](test_metrics.py) (10) |
| `src/timemachine/eval/retrieval.py` | [`scripts/test_seva_retrieval_baseline.py`](scripts/test_seva_retrieval_baseline.py) (13), [`test_retrieval_baseline.py`](test_retrieval_baseline.py) (27) |
| `src/timemachine/eval/splits.py` | [`scripts/test_data_make_splits.py`](scripts/test_data_make_splits.py) (10), [`scripts/test_seva_retrieval_baseline.py`](scripts/test_seva_retrieval_baseline.py) (13), [`test_splits.py`](test_splits.py) (20) |
| `src/timemachine/eval/stats.py` | [`test_eval_benchmark.py`](test_eval_benchmark.py) (42), [`test_eval_claims.py`](test_eval_claims.py) (46), [`test_eval_stats.py`](test_eval_stats.py) (46) |

## First backbone, SEVA (`src/timemachine/seva`, kept for reference)

| Unit | Tests |
|---|---|
| `src/timemachine/seva/model/date_film.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32), [`scripts/test_seva_inspect_checkpoint.py`](scripts/test_seva_inspect_checkpoint.py) (25), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_date_film.py`](test_date_film.py) (9) |
| `src/timemachine/seva/model/dated_seva.py` | [`scripts/test_seva_seva_baseline.py`](scripts/test_seva_seva_baseline.py) (35), [`test_date_film.py`](test_date_film.py) (9), [`test_model.py`](test_model.py) (5), [`test_seva_loading.py`](test_seva_loading.py) (29) |
| `src/timemachine/seva/model/diagnostics.py` | [`scripts/test_seva_inspect_checkpoint.py`](scripts/test_seva_inspect_checkpoint.py) (25), [`test_lora.py`](test_lora.py) (5) |
| `src/timemachine/seva/model/finetune.py` | [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_date_film.py`](test_date_film.py) (9) |
| `src/timemachine/seva/model/grad_checkpoint.py` | [`test_date_film.py`](test_date_film.py) (9), [`test_lora.py`](test_lora.py) (5) |
| `src/timemachine/seva/model/inference.py` | [`test_model.py`](test_model.py) (5) |
| `src/timemachine/seva/model/loading.py` | [`test_seva_loading.py`](test_seva_loading.py) (29) |
| `src/timemachine/seva/training/conditioning.py` | [`test_holdout.py`](test_holdout.py) (8), [`test_training.py`](test_training.py) (17) |
| `src/timemachine/seva/training/loss.py` | [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_training.py`](test_training.py) (17) |
| `src/timemachine/seva/training/probes.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32), [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18), [`scripts/test_seva_render_probes.py`](scripts/test_seva_render_probes.py) (19), [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_holdout.py`](test_holdout.py) (8), [`test_training.py`](test_training.py) (17) |
| `src/timemachine/seva/training/trainer.py` | [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18), [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26), [`test_audit_fixes.py`](test_audit_fixes.py) (14), [`test_training.py`](test_training.py) (17) |

## 3D reconstruction and splatting (`src/viz`)

| Unit | Tests |
|---|---|
| `src/viz/__init__.py` | [`scripts/test_splat_mvgen_year.py`](scripts/test_splat_mvgen_year.py) (7), [`test_viz_package.py`](test_viz_package.py) (5) |
| `src/viz/anysplat.py` | [`viz/test_anysplat.py`](viz/test_anysplat.py) (8) |
| `src/viz/reconstruction.py` | [`viz/test_reconstruction.py`](viz/test_reconstruction.py) (6) |
| `src/viz/splat.py` | [`viz/test_splat.py`](viz/test_splat.py) (11) |
| `src/viz/viewer.py` | [`viz/test_viewer.py`](viz/test_viewer.py) (15) |

## Scripts: method (`scripts/mvgen`)

| Unit | Tests |
|---|---|
| `scripts/mvgen/baseline_choices.py` | [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `scripts/mvgen/benchmark_grids.py` | [`scripts/test_mvgen_benchmark_grids.py`](scripts/test_mvgen_benchmark_grids.py) (19) |
| `scripts/mvgen/benchmark_render.py` | [`scripts/test_mvgen_benchmark_render.py`](scripts/test_mvgen_benchmark_render.py) (19) |
| `scripts/mvgen/benchmark_score.py` | [`scripts/test_mvgen_benchmark_score.py`](scripts/test_mvgen_benchmark_score.py) (21) |
| `scripts/mvgen/benchmark_stats.py` | [`scripts/test_mvgen_benchmark_stats.py`](scripts/test_mvgen_benchmark_stats.py) (19) |
| `scripts/mvgen/build_dataset.py` | [`scripts/test_iconic_add_posed_views.py`](scripts/test_iconic_add_posed_views.py) (24), [`test_mvgen_dataset_build.py`](test_mvgen_dataset_build.py) (38) |
| `scripts/mvgen/build_scene.py` | [`scripts/test_iconic_add_posed_views.py`](scripts/test_iconic_add_posed_views.py) (24), [`scripts/test_mvgen_build_scene.py`](scripts/test_mvgen_build_scene.py) (29) |
| `scripts/mvgen/check_step.py` | [`scripts/test_mvgen_check_step.py`](scripts/test_mvgen_check_step.py) (18), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `scripts/mvgen/dataset_stats.py` | [`scripts/test_mvgen_dataset_stats.py`](scripts/test_mvgen_dataset_stats.py) (15) |
| `scripts/mvgen/date_encoding_report.py` | [`test_date_arms.py`](test_date_arms.py) (44) |
| `scripts/mvgen/eval_dates.py` | [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32) |
| `scripts/mvgen/fit_readout.py` | [`scripts/test_mvgen_fit_readout.py`](scripts/test_mvgen_fit_readout.py) (29), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34) |
| `scripts/mvgen/fork_date_arm.py` | [`test_date_arms.py`](test_date_arms.py) (44) |
| `scripts/mvgen/grad_precision.py` | [`test_mvgen_step.py`](test_mvgen_step.py) (33) |
| `scripts/mvgen/look_edit.py` | [`scripts/test_mvgen_look_edit.py`](scripts/test_mvgen_look_edit.py) (18) |
| `scripts/mvgen/make_benchmark_sets.py` | [`scripts/test_mvgen_make_benchmark_sets.py`](scripts/test_mvgen_make_benchmark_sets.py) (16) |
| `scripts/mvgen/make_eval_sets.py` | [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34) |
| `scripts/mvgen/mark_heldout_leaks.py` | [`scripts/test_mvgen_mark_heldout_leaks.py`](scripts/test_mvgen_mark_heldout_leaks.py) (15) |
| `scripts/mvgen/nvs_test.py` | [`scripts/test_mvgen_nvs_test.py`](scripts/test_mvgen_nvs_test.py) (33), [`test_mvgen_data.py`](test_mvgen_data.py) (49) |
| `scripts/mvgen/pool_worker.py` | [`scripts/test_mvgen_pool_worker.py`](scripts/test_mvgen_pool_worker.py) (22) |
| `scripts/mvgen/prepare_depth.py` | [`test_mvgen_data.py`](test_mvgen_data.py) (49) |
| `scripts/mvgen/prepare_look.py` | [`scripts/test_mvgen_prepare_look.py`](scripts/test_mvgen_prepare_look.py) (29), [`test_mvgen_look.py`](test_mvgen_look.py) (33) |
| `scripts/mvgen/prepare_regions.py` | [`test_mvgen_signal.py`](test_mvgen_signal.py) (32) |
| `scripts/mvgen/profile_step.py` | [`scripts/test_mvgen_profile_and_sweep.py`](scripts/test_mvgen_profile_and_sweep.py) (14) |
| `scripts/mvgen/render.py` | [`test_mvgen_eval.py`](test_mvgen_eval.py) (31), [`test_mvgen_eval_look.py`](test_mvgen_eval_look.py) (34), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `scripts/mvgen/render_path.py` | [`scripts/test_mvgen_render_path.py`](scripts/test_mvgen_render_path.py) (38) |
| `scripts/mvgen/rife_path.py` | [`scripts/test_mvgen_rife_path.py`](scripts/test_mvgen_rife_path.py) (16) |
| `scripts/mvgen/scene_sets.py` | [`scripts/test_mvgen_scene_sets.py`](scripts/test_mvgen_scene_sets.py) (8) |
| `scripts/mvgen/search_paths.py` | [`scripts/test_mvgen_search_paths.py`](scripts/test_mvgen_search_paths.py) (39) |
| `scripts/mvgen/search_sheets.py` | [`scripts/test_mvgen_search_sheets.py`](scripts/test_mvgen_search_sheets.py) (11) |
| `scripts/mvgen/share_path.py` | [`scripts/test_mvgen_share_path.py`](scripts/test_mvgen_share_path.py) (26) |
| `scripts/mvgen/show_regions.py` | [`test_mvgen_regions.py`](test_mvgen_regions.py) (24) |
| `scripts/mvgen/sweep_settings.py` | [`scripts/test_mvgen_profile_and_sweep.py`](scripts/test_mvgen_profile_and_sweep.py) (14) |
| `scripts/mvgen/train.py` | [`test_mvgen_look.py`](test_mvgen_look.py) (33), [`test_mvgen_signal.py`](test_mvgen_signal.py) (32), [`test_mvgen_trainer.py`](test_mvgen_trainer.py) (66) |
| `scripts/mvgen/train_multi.py` | [`scripts/test_mvgen_train_multi.py`](scripts/test_mvgen_train_multi.py) (27) |
| `scripts/mvgen/wandb_sync.py` | [`scripts/test_mvgen_wandb_sync.py`](scripts/test_mvgen_wandb_sync.py) (37) |
| `scripts/mvgen/write_scene_lists.py` | [`scripts/test_mvgen_write_scene_lists.py`](scripts/test_mvgen_write_scene_lists.py) (10) |

## Scripts: data (`scripts/data`, `scripts/iconic`, `scripts/vet`)

| Unit | Tests |
|---|---|
| `scripts/data/build_scene_dataset.py` | [`scripts/test_data_build_scene_dataset.py`](scripts/test_data_build_scene_dataset.py) (13) |
| `scripts/data/census.py` | [`scripts/test_data_census.py`](scripts/test_data_census.py) (8) |
| `scripts/data/fetch_index.py` | [`scripts/test_data_fetch_index.py`](scripts/test_data_fetch_index.py) (8) |
| `scripts/data/make_splits.py` | [`scripts/test_data_make_splits.py`](scripts/test_data_make_splits.py) (10) |
| `scripts/data/pose_check_sheet.py` | [`scripts/test_data_pose_check_sheet.py`](scripts/test_data_pose_check_sheet.py) (10) |
| `scripts/data/pose_old_photos.py` | [`scripts/test_data_pose_old_photos.py`](scripts/test_data_pose_old_photos.py) (35) |
| `scripts/data/pose_with_vggt.py` | [`scripts/test_data_pose_with_vggt.py`](scripts/test_data_pose_with_vggt.py) (16) |
| `scripts/data/process_scenes.py` | [`scripts/test_data_process_scenes.py`](scripts/test_data_process_scenes.py) (18) |
| `scripts/data/process_scenes_generic_ua.py` | [`scripts/test_data_process_scenes_generic_ua.py`](scripts/test_data_process_scenes_generic_ua.py) (2) |
| `scripts/iconic/add_posed_views.py` | [`scripts/test_iconic_add_posed_views.py`](scripts/test_iconic_add_posed_views.py) (24) |
| `scripts/iconic/commons.py` | [`scripts/test_iconic_commons.py`](scripts/test_iconic_commons.py) (53) |
| `scripts/iconic/contact_sheet.py` | [`scripts/test_iconic_contact_sheet.py`](scripts/test_iconic_contact_sheet.py) (25) |
| `scripts/iconic/explore.py` | [`scripts/test_iconic_explore.py`](scripts/test_iconic_explore.py) (14) |
| `scripts/iconic/harvest.py` | [`scripts/test_iconic_harvest.py`](scripts/test_iconic_harvest.py) (45) |
| `scripts/iconic/make_iconic_sets.py` | [`scripts/test_iconic_make_iconic_sets.py`](scripts/test_iconic_make_iconic_sets.py) (27) |
| `scripts/iconic/match.py` | [`scripts/test_iconic_match.py`](scripts/test_iconic_match.py) (30) |
| `scripts/iconic/old_photos.py` | [`scripts/test_iconic_old_photos.py`](scripts/test_iconic_old_photos.py) (70), [`scripts/test_iconic_summarize.py`](scripts/test_iconic_summarize.py) (30) |
| `scripts/iconic/places.py` | [`scripts/test_iconic_match.py`](scripts/test_iconic_match.py) (30), [`scripts/test_iconic_old_photos.py`](scripts/test_iconic_old_photos.py) (70), [`scripts/test_iconic_places.py`](scripts/test_iconic_places.py) (16), [`scripts/test_iconic_summarize.py`](scripts/test_iconic_summarize.py) (30) |
| `scripts/iconic/sources.py` | [`scripts/test_iconic_sources.py`](scripts/test_iconic_sources.py) (40) |
| `scripts/iconic/summarize.py` | [`scripts/test_iconic_summarize.py`](scripts/test_iconic_summarize.py) (30) |
| `scripts/vet/build_pairs.py` | [`scripts/test_vet_build_pairs.py`](scripts/test_vet_build_pairs.py) (28) |
| `scripts/vet/judge_change.py` | [`scripts/test_vet_judge_change.py`](scripts/test_vet_judge_change.py) (20) |
| `scripts/vet/rank_places.py` | [`scripts/test_vet_rank_places.py`](scripts/test_vet_rank_places.py) (13) |
| `scripts/vet/select_shortlist.py` | [`scripts/test_vet_select_shortlist.py`](scripts/test_vet_select_shortlist.py) (16) |

## Scripts: baselines and 3D (`scripts/nsc`, `scripts/recon`, top-level scripts)

| Unit | Tests |
|---|---|
| `scripts/nsc/benchmark_to_nsc.py` | [`scripts/test_nsc_benchmark_to_nsc.py`](scripts/test_nsc_benchmark_to_nsc.py) (31) |
| `scripts/nsc/nsc_fit_render.py` | [`scripts/test_nsc_nsc_fit_render.py`](scripts/test_nsc_nsc_fit_render.py) (13) |
| `scripts/nsc/scene_to_nsc.py` | [`scripts/test_nsc_scene_to_nsc.py`](scripts/test_nsc_scene_to_nsc.py) (19) |
| `scripts/nsc/score_dense.py` | [`scripts/test_nsc_score_dense.py`](scripts/test_nsc_score_dense.py) (19) |
| `scripts/recon/anysplat_path.py` | [`scripts/test_anysplat_path.py`](scripts/test_anysplat_path.py) (4) |
| `scripts/recon/path_splats.py` | [`scripts/test_recon_path_splats.py`](scripts/test_recon_path_splats.py) (32) |
| `scripts/run_3d_pipeline.py` | [`scripts/test_run_3d_pipeline.py`](scripts/test_run_3d_pipeline.py) (6) |
| `scripts/splat_mvgen_year.py` | [`scripts/test_splat_mvgen_year.py`](scripts/test_splat_mvgen_year.py) (7) |

## Scripts: SEVA (`scripts/seva`, kept for reference)

| Unit | Tests |
|---|---|
| `scripts/seva/ablate_checkpoint.py` | [`scripts/test_seva_ablate_checkpoint.py`](scripts/test_seva_ablate_checkpoint.py) (32) |
| `scripts/seva/eval_heldout.py` | [`scripts/test_seva_eval_heldout.py`](scripts/test_seva_eval_heldout.py) (18) |
| `scripts/seva/export_nvs_samples.py` | [`scripts/test_mvgen_nvs_test.py`](scripts/test_mvgen_nvs_test.py) (33), [`scripts/test_seva_export_nvs_samples.py`](scripts/test_seva_export_nvs_samples.py) (24), [`test_mvgen_data.py`](test_mvgen_data.py) (49) |
| `scripts/seva/inspect_checkpoint.py` | [`scripts/test_seva_inspect_checkpoint.py`](scripts/test_seva_inspect_checkpoint.py) (25) |
| `scripts/seva/plot_training.py` | [`scripts/test_seva_plot_training.py`](scripts/test_seva_plot_training.py) (17) |
| `scripts/seva/render_probes.py` | [`scripts/test_seva_render_probes.py`](scripts/test_seva_render_probes.py) (19) |
| `scripts/seva/retrieval_baseline.py` | [`scripts/test_seva_retrieval_baseline.py`](scripts/test_seva_retrieval_baseline.py) (13) |
| `scripts/seva/seva_baseline.py` | [`scripts/test_seva_seva_baseline.py`](scripts/test_seva_seva_baseline.py) (35), [`test_model.py`](test_model.py) (5) |
| `scripts/seva/seva_on_sample.py` | [`scripts/test_seva_seva_on_sample.py`](scripts/test_seva_seva_on_sample.py) (19) |
| `scripts/seva/seva_vs_mvgen_figure.py` | [`scripts/test_seva_seva_vs_mvgen_figure.py`](scripts/test_seva_seva_vs_mvgen_figure.py) (18) |
| `scripts/seva/train_dated_seva.py` | [`scripts/test_seva_train_dated_seva.py`](scripts/test_seva_train_dated_seva.py) (26) |

## First data-pipeline prototype (`data_pipeline`)

| Unit | Tests |
|---|---|
| `data_pipeline/audit_date_coverage.py` | [`data_pipeline/test_audit.py`](data_pipeline/test_audit.py) (6) |
| `data_pipeline/check_downloads.py` | [`data_pipeline/test_check_downloads.py`](data_pipeline/test_check_downloads.py) (5) |
| `data_pipeline/colmap_reader.py` | [`data_pipeline/test_colmap_reader.py`](data_pipeline/test_colmap_reader.py) (6) |
| `data_pipeline/commons_dates.py` | [`data_pipeline/test_commons_dates.py`](data_pipeline/test_commons_dates.py) (6) |
| `data_pipeline/date_parser.py` | [`data_pipeline/test_commons_dates.py`](data_pipeline/test_commons_dates.py) (6), [`data_pipeline/test_date_parser.py`](data_pipeline/test_date_parser.py) (38) |
| `data_pipeline/explore_metadata.py` | [`data_pipeline/test_explore_metadata.py`](data_pipeline/test_explore_metadata.py) (7) |
| `data_pipeline/find_scene.py` | [`data_pipeline/test_find_scene.py`](data_pipeline/test_find_scene.py) (8) |
| `data_pipeline/inspect_reconstruction.py` | [`data_pipeline/test_inspect_reconstruction.py`](data_pipeline/test_inspect_reconstruction.py) (13) |
| `data_pipeline/plot_poses.py` | [`data_pipeline/test_plot_poses.py`](data_pipeline/test_plot_poses.py) (4) |

## Paper figures and tables (`paper/figures`)

| Unit | Tests |
|---|---|
| `paper/figures/build_figures.py` | [`test_paper_figures.py`](test_paper_figures.py) (21) |
| `paper/figures/make_assets.py` | [`test_paper_figures.py`](test_paper_figures.py) (21) |
| `paper/figures/tikz.py` | [`test_paper_figures.py`](test_paper_figures.py) (21) |

