# wGPT

A GPT-style language model built from scratch in numpy, one building block at a time.
One page shows the whole pipeline and what each part does.

## See it

Open `docs/index.html` in a browser, or visit https://walid-idrissi-labs.github.io/wGPT/.

## Run it

```
uv run python prepare.py    # downloads 200 MB of stories into data/ and cleans them
uv run python train.py      # trains the model: 50,000 steps, kept in checkpoints/
uv run pytest               # runs the checks
```

## Findings

What was tried along the way, and what the numbers said.

### How many heads for attention?

A head is one way of looking back at the text. With several heads, the 64 numbers of a query
are shared out among them, and each head looks back in its own way. More heads add nothing to
learn: the model has 69,143 numbers whatever their number.

To choose, the same model was trained four times, 50,000 steps each, from the same starting
numbers and on the same text. Only the number of heads changed.

| Heads | Numbers per head | Loss on unseen text | Cost of a training step (2 heads = 1) |
|---|---|---|---|
| 1 | 64 | 1.2276 | 0.8 |
| 2 | 32 | 1.1908 | 1 |
| 4 | 16 | **1.1811** | 1.4 |
| 8 | 8 | 1.1955 | 2.2 |

What these runs say:

- **Heads help.** With 2, 4 or 8 heads the loss ends 0.03 to 0.05 lower than with one.
- **How many matters little.** 2, 4 and 8 heads end within 0.015 of each other, and luck alone
  does more than that: the one-head model trained from three random starts differed by 0.024.
  So these runs do not rank the three.
- **More heads cost time.** The code works one head at a time, so every head added makes a
  step longer.
- **Too many heads leave the last place behind.** No later token ever looks back at the last
  place of a text, so the model learns it late. With 8 heads the loss there was still 2.15
  after 50,000 steps, when it had come down to about 1.3 with 1, 2 and 4. A text longer than
  the 128 tokens the model reads is written from that place, and with 8 heads it falls apart
  there.
- 6 heads cannot be built: 64 numbers do not share out evenly among 6.

**Chosen: 4 heads.** The lowest loss of the four, at well under the cost of 8. In the trained
model three of the four heads keep to the word they stand in, and the fourth looks further back.

To repeat it, change `N_HEAD` in `train.py` and run it again: each run keeps its own file.

## Data

The model learns from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan and Li, 2023), released under CDLA-Sharing-1.0. The data is downloaded to your machine
and is not part of this repository.
