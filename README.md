<h3 align="center">
    vlm-staged-crosscheck
</h3>

<hr />

Staged screening and heterogeneous model cross-checking for vision-language model image interpretation, implemented for UAV wildfire reconnaissance images.

### Features

- Staged screening: a small model reads every frame and forwards only the frames that need attention.
- Two large models from different families read the same frame independently, and a program compares the two reports item by item.
- Items the models disagree on are listed for human confirmation instead of being silently resolved.
- Rule-based resource recommendations, each with its supporting observations.
- Report format enforced with a JSON schema at generation time.
- All models are served locally. No external API.

#### Models

- Qwen2.5-VL-7B-Instruct with a LoRA adapter (screening)
- Qwen2.5-VL-32B-Instruct-AWQ (main reading)
- Gemma 3 27B (verification)
- vLLM

### Usage

#### Setup

```sh
pip install -r requirements.txt
```

- Four 48 GB GPUs (developed on RTX A6000 x4), Ubuntu 24.04, Python 3.12.
- Model files are downloaded from Hugging Face in advance. Gemma requires accepting its terms of use.
- The LoRA adapter for the screening model is not included. Train it with `training/train_lora.py`.
- The serving scripts use the development server's paths (`/data/...`). Change them for your environment.

#### Serve

```sh
bash scripts/serve_qwen32b.sh
bash scripts/serve_gemma.sh
bash scripts/serve_qwen7b.sh
```

#### Run

```sh
bash run.sh
```

To check the flow without models or GPUs, summarize the saved sample result:

```sh
bash run.sh --dry-run
```

### Documentation

- `docs/README.ko.md`: detailed guide in Korean (folder structure, input and output formats, run records).
- `CONTRIBUTING.md`: how to contribute.

### Sample images

The three images in `samples/` are unmodified images from FASDD_UAV (Wang et al., 2024, DOI 10.57760/sciencedb.j00104.00103), licensed under CC BY-SA 4.0.

### License

MIT. See `LICENSE`. The sample images follow their own license (see above).
