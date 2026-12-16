# Data and code for "CSafe-HASA: A Framework for Measuring Human–AI Shared Situation Awareness in Construction Safety"

This repository holds the coding manual, the coding specification and prompts, the serving settings, the model outputs from both runs, the two annotators' codes and confidence ratings, the clip table, and the analysis scripts of the study. The videos are publicly posted on TikTok and are not included; the clip table and the preparation scripts allow them to be rebuilt.

## Contents

| Path | Content |
|---|---|
| `coding_manual/` | The coding manual followed by the annotators and, through the prompt, by the models |
| `video_classification/src/taxonomy.py` | Coding specification: dimensions, codes, output schema, and the rules that derive risk severity and the safety outcome |
| `video_classification/src/prompts.py` | Prompt, built from the specification |
| `video_classification/src/frames.py`, `*_classify.py` | Frame sampling and the calls to each model |
| `serving/vllm_serving.md` | Commands and server settings for all seven models |
| `video_classification/results_3rd/` | Run 1: model outputs on the full clips |
| `video_classification/results_4th/` | Run 2: model outputs on the clips trimmed to their first scenario, used in the main analysis, and the result tables |
| `video_classification/annotation/annotator_A.csv`, `annotator_B.csv` | The two annotators' codes and confidence ratings |
| `video_classification/annotation/clips.csv` | Clip table: TikTok video ID, scene span, and trimming window of each clip |
| `video_classification/src/split_scenes.py`, `video_classification/annotation/mask_captions.py`, `make_scene1_set.py` | Scripts that split, mask, and trim the videos |
| `paper/` | Analysis scripts for the results, tables, and figures |

## Model outputs

Each model folder holds one JSON record per clip (200 per run) and a summary table of all records (`_annotations*.csv`). A record gives the model identifier, the number of frames, the token usage, and, for each dimension, the code and an evidence sentence, with one confidence rating (1–5) per clip. `risk_severity` and `safety_outcome` are derived from the coded dimensions by the rules in `taxonomy.derive_fields`. `adjudication_flag` is the review flag of the article: it marks clips with a confidence rating of 1 or 2. No adjudication between the annotators took place.

| Folder | Name in the article | Model identifier |
|---|---|---|
| `results_openai` | ChatGPT-5.5 | gpt-5.5 |
| `results_claude` | Claude-4.8 | claude-opus-4-8 |
| `results_gemini` | Gemini-3.5 Flash | gemini-3.5-flash |
| `results_oss_qwen3vl` | Qwen3-VL | Qwen/Qwen3-VL-235B-A22B-Instruct |
| `results_oss_internvl3` | InternVL3 | OpenGVLab/InternVL3-78B |
| `results_oss_llama4v` | Llama-4 Scout | meta-llama/Llama-4-Scout-17B-16E-Instruct |
| `results_oss_glm45v` | GLM-4.5V | zai-org/GLM-4.5V |

## Annotator codes

`annotator_A.csv` and `annotator_B.csv` hold one row per clip: `video_id`, `video_file`, the 15 coded dimensions, and `your_confidence`, the annotator's confidence on the same five-point scale. Labels on multi-label dimensions are separated by commas. Values are as entered by the annotators; the analysis maps one misspelled label, `real_world_footage`, to `real_work_footage` (`paper/human_comparison.py`). Risk severity and the safety outcome are derived by the same rules as for the models.

## Clip table

| Column | Meaning |
|---|---|
| `clip` | File name used in the study, `<row>_<video_id>.mp4` |
| `video_id` | TikTok video ID, followed by `_sNN` for a scene clip |
| `tiktok_id` | TikTok video ID of the original post |
| `scene_index`, `scene_start_s`, `scene_end_s` | For the 26 scene clips: scene number and span in the original video, in seconds |
| `dur` | Duration of the clip before trimming, in seconds |
| `approved` | 1 for the 66 clips trimmed to their first scenario |
| `first_scene_start`, `first_scene_end` | Window kept in run 2, in seconds; the whole clip when `approved` is 0 |

## Rebuilding the clips

1. Download each post with yt-dlp (version 2025.10.14 was used), for example `yt-dlp "https://www.tiktok.com/@/video/<tiktok_id>"`. Posts that their authors have removed can no longer be retrieved.
2. Cut each scene clip from its original video at `scene_start_s`–`scene_end_s`; the FFmpeg settings are in `split_scenes.py`.
3. Save each clip under its `clip` name in `video_classification/annotation/human_set_200_videos/`.
4. Blur the overlaid text with `mask_captions.py`, which writes `human_set_200_videos_masked/` (the input of run 1 and the clips the annotators watched). The script uses Apple's Vision text recognition and runs on macOS.
5. Trim the clips with `make_scene1_set.py`, which writes `human_set_200_videos_scene1/` (the input of run 2).

The masking depends on text recognition, so rebuilt clips may differ slightly from those used in the study.

## Running the analysis

The analysis needs Python 3.12 and the packages in `requirements-analysis.txt`. From the repository root, run:

```bash
pip install -r requirements-analysis.txt
cd video_classification
python src/reliability_stats.py --experiment results_3rd
python src/reliability_stats.py --experiment results_4th
python src/compare_experiments.py
cd ..
python paper/human_comparison.py
python paper/human_kappa_ac1.py
python paper/human_irr.py
python paper/human_confidence.py
python paper/rater_patterns.py --figs
python paper/build_paper_assets.py --no-sync --figs-only
python paper/review_analyses.py
python paper/consensus_reference.py
python paper/error_sources.py
python paper/sa_levels.py
python paper/build_paper_assets.py --no-sync --tables-only
python paper/manuscript_figs.py
python paper/hasa_outline_figs.py
python paper/example_drawings.py
```

The scripts rewrite the result tables in `video_classification/results_3rd/` and `results_4th/`, print the values reported in the article, and draw the figures into `paper/figs/`. Some figure labels were edited after drawing, for example to US spelling, so the drawn figures can differ in wording from the published ones.

To rerun the models, see `serving/vllm_serving.md` and install the packages in `video_classification/src/requirements*.txt`.

## Licence

The code is released under the MIT licence (`LICENSE`). The model outputs, annotator codes, clip table, and coding manual are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). The videos remain with their creators and are not distributed.

## Citation

Please cite the article and this repository (`CITATION.cff`).
