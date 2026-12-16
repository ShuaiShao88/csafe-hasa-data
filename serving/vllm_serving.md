# Model runs

All seven models received the same frames, sampled at one frame per second up to 90 frames per clip, and the same prompt (`video_classification/src/prompts.py`). Each run writes one JSON record per clip into its model folder.

- Run 1 (`results_3rd/`): the masked full clips (`annotation/human_set_200_videos_masked/`).
- Run 2 (`results_4th/`): the masked clips trimmed to their first scenario (`annotation/human_set_200_videos_scene1/`).

## Commercial models

Run from `video_classification/`, with the provider's API key in the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`/`GOOGLE_API_KEY`, as each script states). For run 2:

```bash
V=annotation/human_set_200_videos_scene1
python src/openai_classify.py --video-dir $V --fps 1 --fps-cap 90 --results-dir results_4th/results_openai
python src/claude_classify.py --video-dir $V --fps 1 --fps-cap 90 --results-dir results_4th/results_claude
python src/gemini_classify.py --video-dir $V --mode frames --fps 1 --fps-cap 90 --results-dir results_4th/results_gemini
```

For run 1, use `annotation/human_set_200_videos_masked` and `results_3rd/`.

## Open models

The four open models were served with vLLM's OpenAI-compatible server. The vLLM version was not recorded. Server settings (the GPU selection is omitted, and the port is any free port):

```bash
vllm serve Qwen/Qwen3-VL-235B-A22B-Instruct \
    --tensor-parallel-size 4 --max-model-len 128000 \
    --limit-mm-per-prompt '{"image": 96}'

vllm serve OpenGVLab/InternVL3-78B \
    --tensor-parallel-size 2 --max-model-len 65536 --trust-remote-code \
    --limit-mm-per-prompt '{"image": 96}' \
    --mm-processor-kwargs '{"max_dynamic_patch": 1}'

vllm serve meta-llama/Llama-4-Scout-17B-16E-Instruct \
    --tensor-parallel-size 2 --max-model-len 131072 \
    --limit-mm-per-prompt '{"image": 96}' --max-num-seqs 4 \
    --gpu-memory-utilization 0.95 --enforce-eager

vllm serve zai-org/GLM-4.5V \
    --tensor-parallel-size 2 --max-model-len 65536 \
    --limit-mm-per-prompt '{"image": 96}' \
    --gpu-memory-utilization 0.95 --enforce-eager
```

Client, for run 2 (temperature 0; InternVL3 also needs `--system-in-user`):

```bash
V=annotation/human_set_200_videos_scene1
python src/oss_classify.py --model Qwen/Qwen3-VL-235B-A22B-Instruct \
    --base-url http://localhost:<port>/v1 --video-dir $V \
    --results-dir results_4th/results_oss_qwen3vl --fps 1 --fps-cap 90
python src/oss_classify.py --model OpenGVLab/InternVL3-78B \
    --base-url http://localhost:<port>/v1 --video-dir $V --system-in-user \
    --results-dir results_4th/results_oss_internvl3 --fps 1 --fps-cap 90
python src/oss_classify.py --model meta-llama/Llama-4-Scout-17B-16E-Instruct \
    --base-url http://localhost:<port>/v1 --video-dir $V \
    --results-dir results_4th/results_oss_llama4v --fps 1 --fps-cap 90
python src/oss_classify.py --model zai-org/GLM-4.5V \
    --base-url http://localhost:<port>/v1 --video-dir $V \
    --results-dir results_4th/results_oss_glm45v --fps 1 --fps-cap 90
```

For run 1, use `annotation/human_set_200_videos_masked` and `results_3rd/`. Labels outside the coding vocabulary are removed from open-model outputs and counted in each record's `labels_dropped`.
