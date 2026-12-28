# wGPT

A GPT-style language model built from scratch in numpy, one building block at a time.
One page shows the whole pipeline and what each part does.

## See it

Open `docs/index.html` in a browser, or visit https://walid-idrissi-labs.github.io/wGPT/.

## Run it

```
uv run python prepare.py    # downloads 200 MB of stories into data/ and cleans them
uv run python train.py      # trains the model: 10,000 steps, about two and a half minutes, kept in checkpoints/
uv run pytest               # runs the checks
```

## Data

The model learns from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan and Li, 2023), released under CDLA-Sharing-1.0. The data is downloaded to your machine
and is not part of this repository.
