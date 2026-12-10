# SVG-LLM

**Training a language model to write SVG code and testing whether the output renders**

A PyTorch research project that takes raw SVG markup through data cleaning, tokenizer training, decoder-only Transformer pretraining, and image-based evaluation. It tests how model size and learning-rate transfer affect next-token prediction, then measures how often the resulting models complete a renderable vector graphic.

| Best standard model | Best standard validation loss | Final generation test perplexity | Final sweep render rate |
| :--- | :--- | :--- | :--- |
| **Medium Plus**, 21.6M parameters | **1.1640** across five model sizes | **3.54** on the filtered test set | **17.67%** overall · **43%** with a real prefix |

[Architecture](#model-architecture) · [Scaling experiments](#scaling-experiments) · [Generation results](#svg-generation) · [Reproduce](#reproduce-the-workflow) · [Tokenizer deep dive](#tokenizer-deep-dive)

![Six selected renders from the final generation sweep. The first two use only an SVG header. The remaining four complete real SVG prefixes.](docs/assets/generated-svgs.png)

*Selected successful renders from the 300-sample sweep. Sample IDs match the recorded notebook outputs.*

## Data and task

The inputs are SVG icons, emoji, and font glyphs from the StarVector datasets. The data preparation script strips XML comments, normalizes whitespace, and checks the SVG root and XML syntax. The final run used a 50-character minimum, retained the original numeric precision, and split **244,476 cleaned SVGs** into roughly 98% train, 1% validation, and 1% test with a fixed seed. [Data preparation script](scripts/prepare_svg_data.py)

A custom **4,096-token ByteLevel BPE** vocabulary turns SVG markup into token IDs. Each document ends with an end-of-sequence token. Training samples contiguous windows from memory-mapped token streams and predicts the next token at each position. See the [tokenizer deep dive](#tokenizer-deep-dive) for the vocabulary training, file format, and an actual encoding example.

## Model architecture

![Medium Plus architecture showing learned token and position embeddings, eight causal decoder blocks, final normalization, and a tied output projection. The expanded block shows pre-normalized attention and the MLP with residual connections.](docs/assets/transformer-architecture.svg)

The standard model uses learned token and position embeddings, masked multi-head self-attention, pre-layer normalization, and GELU feed-forward layers. The output projection shares weights with the token embeddings. Medium Plus has **8 layers, 8 attention heads, 448 embedding channels**, and a **1,024-token context window**. Each head has 56 channels.

The model combines two residual updates per block with a one-token shift between inputs and targets. [Decoder block](model.py#L84) · [Batching code](train.py#L27)

```python
# Inside the decoder block
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))

# A training window and its next-token targets
inputs = tokens[start : start + block_size]
targets = tokens[start + 1 : start + 1 + block_size]
```

The standard training loop uses AdamW, linear warmup, cosine learning-rate decay, and gradient clipping. It saves the checkpoint with the lowest sampled validation cross-entropy as `best.pt`, alongside per-evaluation metrics and a run summary.

## Scaling experiments

### Learning-rate selection

A 500-step Tiny sanity run reduced validation loss from **8.3313 to 4.1481**. The standard sweep then tested peak learning rates from `1e-4` to `1e-2`, followed by a narrower sweep at `6e-3`, `1e-2`, `2e-2`, and `3e-2`. The selected standard rate was **`6e-3`**. A separate six-rate sweep on the µP width-128 proxy selected **`1e-2`**. Each sweep trial processed about 32.77M token positions.

![Validation loss across peak learning rates for the standard Tiny and µP width-128 proxies. The selected rates are 6e-3 and 1e-2, respectively.](docs/assets/learning-rate-sweeps.svg)

### Standard versus µP scaling

The five standard runs vary depth and width. The five maximal update parameterization (µP) runs hold depth at six layers and vary width and head count. Each family uses the peak learning rate selected on its own small model and processes roughly **177.4M token positions per run**. Random window sampling makes this approximately one epoch's worth of tokens.

![Best validation loss by parameter count for five standard and five µP models. The lowest points are Medium Plus at 1.1640 and µP width 256 at 1.3103.](docs/assets/model-scaling.svg)

| Model | Params | Layers | Heads | Width | Best validation loss ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Standard Tiny | 1.45M | 4 | 4 | 128 | 1.7532 |
| Standard Small | 3.65M | 6 | 6 | 192 | 1.3640 |
| Standard Medium | 12.61M | 6 | 6 | 384 | 1.2438 |
| **Standard Medium Plus** | **21.61M** | **8** | **8** | **448** | **1.1640** |
| Standard Large | 27.84M | 8 | 8 | 512 | 1.2983 |
| µP width 128 | 2.37M | 6 | 4 | 128 | 1.5683 |
| µP width 192 | 4.44M | 6 | 6 | 192 | 1.4044 |
| **µP width 256** | **7.10M** | **6** | **8** | **256** | **1.3103** |
| µP width 384 | 14.19M | 6 | 8 | 384 | 1.4044 |
| µP width 512 | 23.63M | 6 | 8 | 512 | 1.3680 |

**Standard scaling.** Medium Plus reduced validation loss by **33.6%** relative to Tiny. Loss rose again at 27.84M parameters under the tested schedule. The notebook plots training and validation trajectories, compares runtime, and fits an exploratory power law of the form `L(N) = a × N^(−α) + c`. The fitted exponent is about **1.48**, based on five points with a non-monotonic tail.

**µP implementation.** The model uses an untied `MuReadout`, base and delta models to identify width-dependent parameter shapes, and `1 / head_dim` attention scaling. The trainer uses `MuAdamW` and assigns the same scheduled learning rate to each optimizer group. The different model shapes and shared group schedule limit what the loss comparison can establish about µP learning-rate transfer. [µP model](model_mup.py) · [µP trainer](train_mup.py)

## SVG generation

The first checkpoint had low test perplexity and still failed to produce a renderable sample in the initial pilot. Malformed attributes, truncated paths, and missing closing tags showed where predictions broke down during full-document generation.

| Experiment | What changed | Recorded outcome |
| :--- | :--- | :--- |
| Standard Medium Plus pilot | 1,024-token context on the original corpus | **0 / 15** rendered, test perplexity **3.21** |
| Longer context pilot | 2,048-token context, about half an epoch of training | **1 / 15** rendered, test perplexity **4.28** |
| Generation-focused pilot | Retrained Medium Plus on shorter, renderable SVGs | **1 / 15** rendered, test perplexity **3.54** on the filtered test split |
| Final decoding sweep | Evaluated that checkpoint across header-only sampling and completions from real prefixes | **53 / 300** parsed as XML and rendered |

The generation dataset builder reused the tokenizer and checked for an SVG root, CairoSVG renderability, and a maximum length of **1,024 tokens before EOS**. It retained **157,469 training SVGs** and **98.16M tokens including EOS**. Medium Plus was trained from scratch on this subset for 5,981 steps at a peak learning rate of `3e-3`, reaching **1.2539 validation loss** and **1.2645 test loss**. [Generation dataset builder](scripts/build_generation_dataset.py)

The larger sweep used **200 SVG-header-only prompts** and **100 real SVG prefixes** from the filtered validation split. The prefixes exposed 256 existing tokens before generation. They were decoded greedily. The header-only runs varied temperature and top-k.

![CairoSVG render rate for the final sweep. Real SVG prefixes rendered 43 of 100, SVG headers rendered 10 of 200, and 53 of 300 rendered overall.](docs/assets/render-rates.svg)

| Prompt and decoding | Temperature | Top-k | Rendered |
| :--- | ---: | ---: | ---: |
| Real SVG prefix, greedy | 0.0 | 1 | **43 / 100 (43%)** |
| SVG header, greedy | 0.0 | 1 | 0 / 40 (0%) |
| SVG header, sampled | 0.1 | 5 | 1 / 40 (2.5%) |
| SVG header, sampled | 0.2 | 5 | 3 / 40 (7.5%) |
| SVG header, sampled | 0.3 | 10 | **4 / 40 (10%)** |
| SVG header, sampled | 0.4 | 10 | 2 / 40 (5%) |

The prompt groups use different decoding settings, and the pilots also differ in training budget or evaluation inputs. The 43% figure describes real-prefix completion under the tested decoding setup. Across all header-only trials, the rate was **5%**. Successful rendering measures whether CairoSVG produced a PNG. Visual quality and diversity were outside the evaluation.

## Reproduce the workflow

Work from the repository root. The commands below use `runs/` for tokenizers and data produced locally. Use a CUDA-enabled PyTorch build for GPU runs and install the system Cairo library for the rendering steps.

```bash
python -m pip install torch numpy datasets lxml tokenizers tqdm cairosvg pillow pandas matplotlib mup
```

<details>
<summary>Prepare the corpus and run a Tiny sanity check</summary>

```bash
python scripts/prepare_svg_data.py \
  --datasets starvector/svg-icons-simple starvector/svg-emoji-simple starvector/svg-fonts-simple \
  --out_dir runs/data --min_chars 50 --train_frac 0.98 --val_frac 0.01 --seed 42

python scripts/train_svg_tokenizer.py \
  --data_dir runs/data --tokenizer_dir runs/tokenizer --out_dir runs/data/tokens \
  --vocab_size 4096 --max_tokens 2048

python train.py \
  --train_bin runs/data/tokens/train.bin --val_bin runs/data/tokens/val.bin \
  --out_dir runs/tiny --block_size 1024 --n_layer 4 --n_head 4 --n_embd 128 \
  --batch_size 16 --max_iters 500 --lr 3e-4 --min_lr 3e-5 \
  --warmup_iters 100 --eval_interval 100 --eval_iters 10 --device cuda
```

</details>

<details>
<summary>Run the best standard and µP scaling configurations</summary>

```bash
python train.py \
  --train_bin runs/data/tokens/train.bin --val_bin runs/data/tokens/val.bin \
  --out_dir runs/scaling/medium_plus --n_layer 8 --n_head 8 --n_embd 448 \
  --batch_size 8 --max_iters 21657 --lr 6e-3 --min_lr 6e-4 \
  --warmup_iters 300 --eval_interval 1000 --eval_iters 30 --device cuda

python train_mup.py \
  --train_bin runs/data/tokens/train.bin --val_bin runs/data/tokens/val.bin \
  --out_dir runs/scaling/mup_w256 --n_layer 6 --n_head 8 --n_embd 256 \
  --base_width 128 --delta_width 256 --batch_size 16 --max_iters 10828 \
  --lr 1e-2 --min_lr 1e-3 --warmup_iters 300 --eval_interval 1000 --eval_iters 30 --device cuda
```

</details>

<details>
<summary>Train the generation-focused model and evaluate 15 samples</summary>

```bash
python scripts/build_generation_dataset.py \
  --input_data_dir runs/data --output_data_dir runs/generation_data \
  --tokenizer runs/tokenizer/svg_bpe_4096.json --max_tokens 1024 \
  --target_train_tokens 105000000 --target_val_tokens 1000000 --target_test_tokens 1000000

python train.py \
  --train_bin runs/generation_data/tokens/train.bin --val_bin runs/generation_data/tokens/val.bin \
  --out_dir runs/generation_model --n_layer 8 --n_head 8 --n_embd 448 \
  --batch_size 16 --max_iters 5981 --lr 3e-3 --min_lr 3e-4 \
  --warmup_iters 300 --eval_interval 1000 --eval_iters 30 --device cuda

python -m scripts.generate_eval_svg \
  --ckpt runs/generation_model/best.pt --tokenizer runs/tokenizer/svg_bpe_4096.json \
  --test_bin runs/generation_data/tokens/test.bin --out_dir runs/generation_eval \
  --device cuda --max_new_tokens 1024 --top_k 50 --top_p 0.95 --eval_batch_size 8
```

The checked-in evaluator measures test loss and perplexity, validates XML and the SVG root, renders with CairoSVG, and saves SVGs, PNGs, a sample grid, and CSV/JSON metrics. Use the [committed tokenizer](tokenizer/svg_bpe_4096.json) with the original checkpoints.

</details>

The [Colab notebook](%5Bfinal%5Dsvg_llm.ipynb) and [PDF export](project_notebook.pdf) preserve the full experiment history, including the 300-sample sweep. The sweep command in the notebook refers to a script absent from this checkout. Cleaned datasets, token streams, and model checkpoints were stored outside Git. The small charts above use the recorded notebook data.

*Completed for CS-GY 6923 Machine Learning at NYU Tandon. The decoder implementation is inspired by nanoGPT.*

## Tokenizer deep dive

The experiments use one custom **ByteLevel byte-pair encoding (BPE)** tokenizer, implemented with Hugging Face `tokenizers`. ByteLevel represents every input byte with a token alphabet symbol and preserves punctuation and spacing at the tokenization stage. BPE learns frequent adjacent symbol pairs and merges them into reusable pieces. In SVG, those pieces span markup fragments such as `="`, attribute names, common coordinate fragments, and path commands.

1. **Fit on training SVGs.** The trainer reads the `svg` field from all **239,586 cleaned training records**. Validation and test records are encoded afterward with the frozen vocabulary. The 2,048-token filter applies during encoding, after the vocabulary has been learned.
2. **Reserve four special tokens and seed the full byte alphabet.** The vocabulary starts with `[PAD]` = 0, `[BOS]` = 1, `[EOS]` = 2, and `[UNK]` = 3, plus the 256 initial byte symbols. The committed tokenizer has **4,096 entries** and **3,836 learned merges**. ByteLevel pre-tokenization uses `add_prefix_space=False`, and decoding reconstructs the original bytes.
3. **Encode whole documents and append EOS.** The standard run keeps SVGs of at most **2,048 encoded tokens** before appending `[EOS]`. The flat streams use NumPy `uint16`, which the training loader memory-maps. Training windows can cross document boundaries, with EOS marking the transition. BOS and PAD are reserved for possible use and are never inserted into these streams.
4. **Reuse the same IDs for generation.** The generation-focused dataset applies its 1,024-token cap to IDs from the same tokenizer. This keeps the ID-to-token mapping consistent across data preparation, training, and decoding.

The committed tokenizer encodes a short SVG into the following pieces. The `Ġ` marker represents a space in the ByteLevel alphabet.

```python
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer/svg_bpe_4096.json")
svg = '<svg><path d="M4 12 L20 12"/></svg>'
encoded = tokenizer.encode(svg)

print(encoded.tokens)
# ['<', 'svg', '><', 'path', 'Ġd', '="', 'M', '4', 'Ġ12', 'ĠL',
#  '20', 'Ġ12', '"', '/', '></', 'svg', '>']

assert tokenizer.decode(encoded.ids) == svg
training_ids = [*encoded.ids, tokenizer.token_to_id("[EOS]")]
```

| Standard split | Cleaned SVGs | Kept at ≤2,048 tokens | Median tokens per kept SVG | Total tokens with EOS |
| :--- | ---: | ---: | ---: | ---: |
| Train | 239,586 | 214,615 | 756 | 177,418,221 |
| Validation | 2,444 | 2,214 | 750 | 1,834,317 |
| Test | 2,446 | 2,212 | 736 | 1,789,826 |

[Tokenizer training code](scripts/train_svg_tokenizer.py) · [Vocabulary and merges](tokenizer/svg_bpe_4096.json) · [Dataset counts](data/stats/data_summary.json) · [Encoding statistics](data/stats/tokenizer_stats.json)
