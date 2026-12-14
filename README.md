<div align="center">

<h1>PATCH: Propagation-Aware Two-Stage Quantization Error Compensation<br>via Fine-Grained Correction for High-Fidelity 2-Bit LLMs</h1>

<h3>📝 Under review</h3>

<!-- TODO (on acceptance): replace the status line with the venue, add the author block and affiliations here, and fill in the Citation section. -->

<p>
<a href="#-citation"><img src="https://img.shields.io/badge/Status-Under%20review-8250df.svg" alt="Status: under review"></a>
<a href="#-citation"><img src="https://img.shields.io/badge/Paper-coming%20soon-b31b1b.svg" alt="Paper"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-yellow.svg" alt="License: Apache 2.0"></a>
<img src="https://img.shields.io/badge/Python-3.12-3776ab.svg?logo=python&logoColor=white" alt="Python 3.12">
<img src="https://img.shields.io/badge/PyTorch-2.11.0-ee4c2c.svg?logo=pytorch&logoColor=white" alt="PyTorch 2.11.0">
<img src="https://img.shields.io/badge/Precision-2--bit-2ea44f.svg" alt="2-bit">
</p>

<p>
<a href="#-highlights"><b>Highlights</b></a> &nbsp;|&nbsp;
<a href="#-method"><b>Method</b></a> &nbsp;|&nbsp;
<a href="#-results"><b>Results</b></a> &nbsp;|&nbsp;
<a href="#-setup"><b>Setup</b></a> &nbsp;|&nbsp;
<a href="#-usage"><b>Usage</b></a> &nbsp;|&nbsp;
<a href="#-citation"><b>Citation</b></a>
</p>

</div>

**PATCH** is a two-stage quantization-error compensation method for 2-bit large language models. It first fits a **fine-grained, rank-unconstrained correction** for every linear layer, and then regulates **how strongly each layer applies it** according to the end-to-end loss. The result is fused into the existing quantization parameters, so the compensated model runs **without a separate compensation branch**.

<div align="center">

<img src="assets/overview.png" width="100%" alt="Overview of PATCH: fine-grained vector compensation followed by propagation-aware regulation">

<p><sub><b>Figure 1. Overview of PATCH.</b><br>❶ Stage 1 fits group-wise compensation on quantized-network activations, one layer after another. ❷ Stage 2 freezes the fitted compensation and jointly optimizes one regulation coefficient per layer against an end-to-end objective.</sub></p>

<table>
<tr>
<td align="center" width="25%">📉 <b>−24.7%</b><br><sub>WikiText-2 perplexity</sub></td>
<td align="center" width="25%">🎯 <b>+2.03 pp</b><br><sub>zero-shot accuracy</sub></td>
<td align="center" width="25%">⚡ <b>1.01×</b><br><sub>GPU latency vs. GPTQ</sub></td>
<td align="center" width="25%">⏱️ <b>&lt; 3 min</b><br><sub>to fit both stages</sub></td>
</tr>
</table>

<sub>2-bit GPTQ (W2G128). Perplexity and accuracy are relative to the best competing compensation method for each model, averaged over six models.<br>Latency is for Gemma-2-2B on an NVIDIA B200. Fitting time covers Gemma-2-2B and Llama-3.1-8B.</sub>

</div>

## 🔥 Highlights

- **Two limits of existing compensation at 2 bits.** <br>
Capturing 90% of the 2-bit quantization error takes about 1K ranks, and a channel-wise coefficient cannot follow errors that change sign across the groups of one channel. In addition, the compensation strength that is best for one layer is generally not the best for the whole network.
- **Fine-grained group-wise compensation.** <br>
PATCH assigns one coefficient to every (output channel, quantization group) pair, plus one bias per output channel. The coefficients are solved in closed form on the activations of the quantized network, with no rank constraint.
- **Propagation-aware strength regulation.** <br>
One scalar per linear layer sets how much of the fitted compensation is applied. All scalars are optimized together against the full-precision model's output distribution, so each one accounts for the errors propagated through the rest of the network. The compensation direction is preserved.
- **No extra operator at inference.** <br>
The coefficients are multiplied into the quantization scales that the checkpoint already stores. The only added tensor is an output bias: 1.35 MiB of metadata for Gemma-2-2B and 2.63 MiB for Llama-3.1-8B.
- **Evaluated broadly.** <br>
Six models from the Gemma-2, Llama-3 and Qwen3 families, three PTQ methods (GPTQ, AWQ and QuIP), WikiText-2 and eight zero-shot tasks, and latency on a server GPU and an on-device NPU.

## 📰 News

- 📝 PATCH is **under review**.
- **2026-12:** Code for the GPTQ pipeline is released.

**Release status**

- [x] GPTQ pipeline: quantization, Stage 1, Stage 2 and packing (`patch/`)
- [x] WikiText-2 perplexity evaluation
- [ ] Zero-shot evaluation scripts for the eight downstream tasks
- [ ] AWQ and QuIP backends
- [ ] Latency benchmark for the B200 GPU and the Hexagon NPU

## 🧠 Method

### Why existing compensation falls short at 2 bits

<div align="center">

<img src="assets/error_structure.png" width="88%" alt="Characteristics of quantization error under 2-bit quantization">

<p><sub><b>Figure 2. Quantization error under 2-bit quantization.</b><br>(a) Share of the error recovered by a rank-<i>r</i> correction, as the median and spread over seven models. (b) Residual left in each quantization group after channel-wise compensation. Black groups are under-corrected and gray groups are over-corrected.</sub></p>

</div>

**Limitation 1: expressiveness.** The 2-bit error has a broad singular-value spectrum, so a low-rank correction needs roughly 1K ranks to capture 90% of it. Channel-wise vector compensation has no rank limit, but it shares one coefficient across all quantization groups of a channel, and the residuals in Figure 2(b) differ in both magnitude and sign from group to group.

<div align="center">

<img src="assets/objective_mismatch.png" width="88%" alt="Local error and end-to-end loss over the compensation strength">

<p><sub><b>Figure 3. Local error and end-to-end loss over the compensation strength.</b><br><code>q_proj</code> layers of four transformer blocks in Llama-3.1-8B. (a) Every layer is quantized. (b) Only the target layer is quantized.</sub></p>

</div>

**Limitation 2: optimization scope.** Existing methods minimize each layer's local error. Applying the local correction at full strength always lowers the local error, but the end-to-end loss has its own optimum that depends on the block, and error propagation moves it further. Compensation strength therefore has to be set per layer, against the end-to-end objective.

### ❶ Stage 1: fine-grained vector compensation

Each output channel $`c`$ and quantization group $`g`$ gets its own coefficient $`m_{c,g}`$. With $`g(i)`$ the group that contains input channel $`i`$, the compensated layer is

```math
M_{c,i} = m_{c,\,g(i)}, \qquad \hat{\mathbf{y}} = (\mathbf{M} \odot \mathbf{W}_q)\,\tilde{\mathbf{x}} + \boldsymbol{\beta}
```

where $`\tilde{\mathbf{x}}`$ is the activation **collected from the quantized network** and $`\boldsymbol{\beta}`$ is an output-channel bias. The coefficients minimize the layer's weight error on that input:

```math
\min_{\{m_{c,g}\},\ \boldsymbol{\beta}}\ \ \mathbb{E}_{\tilde{\mathbf{x}}} \left[\, \left\lVert (\mathbf{M} \odot \mathbf{W}_q)\,\tilde{\mathbf{x}} + \boldsymbol{\beta} - \mathbf{W}\tilde{\mathbf{x}} \right\rVert_2^2 \,\right]
```

- The objective separates over output channels, so it is solved **in closed form**, one small normal equation per channel.
- The groups are the ones the base quantizer already uses. No new grouping is introduced.
- Layers are fitted in execution order, and each layer sees the compensation already applied upstream.
- The correction $`\Delta\mathbf{W} = (\mathbf{M} - \mathbf{1}) \odot \mathbf{W}_q`$ has **no prescribed rank**. Channel-wise compensation is the special case where every group of a channel shares one coefficient.

### ❷ Stage 2: propagation-aware compensation regulation

Stage 1 cannot know how much of a layer's correction survives further down the network. Each linear layer $`\ell`$ therefore gets one learnable scalar $`\theta_\ell`$ and a regulation coefficient $`\lambda_\ell = \sigma(\theta_\ell) \in (0, 1)`$ that interpolates between no compensation and the Stage 1 result:

```math
\mathbf{M}_\ell^{(\lambda_\ell)} = \mathbf{1} + \lambda_\ell\,(\mathbf{M}_\ell - \mathbf{1}), \qquad \boldsymbol{\beta}_\ell^{(\lambda_\ell)} = \lambda_\ell\,\boldsymbol{\beta}_\ell
```

The quantized weights and the Stage 1 parameters stay fixed. Only $`\boldsymbol{\theta} = (\theta_1, \dots, \theta_N)`$ is trained, jointly, on the KL divergence from the full-precision model's output token distribution:

```math
\min_{\boldsymbol{\theta}}\ \ \mathcal{L} = \frac{1}{T} \sum_{t=1}^{T} \mathrm{KL}\left( p_t^{\mathrm{FP}} \,\Vert\, p_t(\boldsymbol{\theta}) \right)
```

Every gradient passes through the whole quantized network, so it reflects error propagation across layers. All coefficients start at 0.5 and are trained with Adam (learning rate 0.05, 60 steps) on four held-out C4 sequences that do not overlap the calibration set.

<div align="center">

<img src="assets/regulation.png" width="46%" alt="Stage 2 strength regulation on Llama-3.1-8B">

<p><sub><b>Figure 4. Stage 2 strength regulation.</b><br><code>o_proj</code> layers of four transformer blocks in Llama-3.1-8B. The strength moves from the Stage 1 setting (△, λ = 1) to the regulated value (○), toward the end-to-end optimum (★).</sub></p>

</div>

### Fusing into the quantization parameters

The regulated coefficients $`m^{\ast}_{c,g} = 1 + \lambda^{\ast}_\ell\,(m_{c,g} - 1)`$ have exactly the shape of the group scales that the quantized checkpoint already stores, so they are folded in by multiplication:

```math
s^{\ast}_{c,g(i)} = m^{\ast}_{c,g(i)}\, s_{c,g(i)}, \qquad W^{\ast}_{q,c,i} = s^{\ast}_{c,g(i)} \left( q_{c,i} - z_{c,g(i)} \right)
```

Here $`q_{c,i}`$ is the quantized integer weight, and $`s`$ and $`z`$ are the scale and zero-point of its group. The bias $`\lambda^{\ast}_\ell\,\boldsymbol{\beta}_\ell`$ becomes the layer's ordinary bias term. Dequantization absorbs the whole correction, and inference needs **no additional matrix multiplication**.

## 📊 Results

> [!NOTE]
> All results use 2-bit weight-only quantization with group size 128 (W2G128) and 128 calibration sequences of 2,048 tokens from C4. <br>
> Best results are in **bold**, second best are <ins>underlined</ins>.

### WikiText-2 perplexity on GPTQ

Lower is better.

<div align="center">

| Model | BF16 | GPTQ | L<sup>2</sup>QER | QERA-E | SERQ | GlowQ | QwT | QwT-v2 | **PATCH (ours)** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Llama-3.2-1B | 12.90 | 6,171.7 | 6,487.6 | 4,497.8 | 3,362.8 | 4,266.4 | 3,498.3 | <ins>1,499.3</ins> | **582.7** |
| Llama-3.1-8B | 8.07 | 292.1 | 187.6 | <ins>172.2</ins> | 210.0 | 200.1 | 640.0 | 349.8 | **85.37** |
| Qwen3-8B | 10.98 | 59.34 | 47.55 | 48.20 | 44.30 | 47.55 | <ins>34.37</ins> | 76.08 | **28.37** |
| Qwen3-14B | 8.89 | 64.97 | 29.81 | 40.54 | 29.39 | 29.97 | **26.51** | 33.92 | <ins>26.52</ins> |
| Gemma-2-2B | 11.40 | 168.9 | 173.8 | 111.8 | 103.7 | 107.7 | <ins>66.00</ins> | 105.8 | **54.43** |
| Gemma-2-9B | 8.99 | 32.77 | 30.20 | 30.14 | 26.36 | 29.77 | <ins>22.96</ins> | 36.27 | **22.51** |

</div>

### Zero-shot accuracy on GPTQ

Average accuracy (%) over eight tasks: BoolQ, PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA and SIQA. Higher is better.

<div align="center">

| Model | BF16 | GPTQ | L<sup>2</sup>QER | QERA-E | SERQ | GlowQ | QwT | QwT-v2 | **PATCH (ours)** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Llama-3.2-1B | 55.28 | 35.71 | 35.64 | 35.63 | 35.46 | 35.32 | 35.97 | <ins>36.54</ins> | **38.10** |
| Llama-3.1-8B | 68.58 | 36.81 | <ins>37.87</ins> | 37.81 | 36.58 | 37.45 | 35.01 | 37.77 | **41.33** |
| Qwen3-8B | 68.36 | 39.46 | 41.13 | 40.69 | 40.64 | 41.15 | 44.10 | <ins>47.56</ins> | **49.97** |
| Qwen3-14B | 71.17 | 42.51 | 43.97 | 43.82 | 44.52 | 44.61 | 47.09 | <ins>52.93</ins> | **54.61** |
| Gemma-2-2B | 64.57 | 38.49 | 39.73 | 39.64 | 41.23 | 41.05 | 41.74 | <ins>43.09</ins> | **44.72** |
| Gemma-2-9B | 72.14 | 49.35 | 50.82 | 50.91 | 50.94 | 50.55 | <ins>53.52</ins> | 51.51 | **54.99** |
| **Average** | 66.68 | 40.39 | 41.53 | 41.42 | 41.56 | 41.69 | 42.91 | <ins>44.90</ins> | **47.29** |

</div>

<details>
<summary><b>Other PTQ methods: WikiText-2 perplexity on AWQ and QuIP</b></summary>
<br>

Base is the PTQ method without quantization-error compensation.

<div align="center">

**AWQ**

| Model | BF16 | Base | L<sup>2</sup>QER | QERA-E | GlowQ | QwT-v2 | **PATCH (ours)** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Llama-3.2-1B | 12.90 | 2.06e5 | 1.49e5 | 4.00e4 | 4.10e4 | <ins>9.36e3</ins> | **1.77e3** |
| Llama-3.1-8B | 8.07 | 5.29e5 | 6.36e4 | 2.67e3 | <ins>1.37e3</ins> | 5.47e3 | **382.6** |
| Qwen3-8B | 10.98 | 6.57e4 | 920.5 | 375.0 | <ins>121.0</ins> | 532.7 | **41.24** |
| Qwen3-14B | 8.89 | 8.50e3 | 778.6 | 114.0 | <ins>94.07</ins> | 450.0 | **73.81** |
| Gemma-2-2B | 11.40 | 2.04e5 | 4.81e3 | 895.9 | <ins>594.4</ins> | 989.0 | **186.5** |
| Gemma-2-9B | 8.99 | 1.07e4 | 306.5 | 53.53 | <ins>45.17</ins> | 137.9 | **33.78** |

**QuIP**

| Model | BF16 | Base | L<sup>2</sup>QER | QERA-E | GlowQ | QwT-v2 | **PATCH (ours)** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Llama-3.2-1B | 12.90 | 2.23e3 | 3.01e3 | 2.56e3 | 2.16e3 | <ins>792.1</ins> | **281.6** |
| Llama-3.1-8B | 8.07 | 221.9 | 263.0 | 218.4 | 221.1 | <ins>175.3</ins> | **40.34** |
| Qwen3-8B | 10.98 | 3.23e3 | 88.25 | 60.46 | <ins>51.97</ins> | 52.49 | **28.59** |
| Qwen3-14B | 8.89 | 58.29 | 30.50 | 27.77 | <ins>25.98</ins> | 36.90 | **25.64** |
| Gemma-2-2B | 11.40 | 69.53 | 60.96 | 54.47 | <ins>52.13</ins> | 58.64 | **34.29** |
| Gemma-2-9B | 8.99 | 22.25 | 21.15 | 21.17 | <ins>20.82</ins> | 22.27 | **17.31** |

</div>

</details>

<details>
<summary><b>Optimization time, deployment metadata and latency</b></summary>
<br>

Optimization time and additional deployment metadata under 2-bit GPTQ, measured on an NVIDIA B200. LQER, L<sup>2</sup>QER, QERA-E and QERA-A store the same amount of metadata.

<div align="center">

| Method | Type | Gemma-2-2B<br><sub>time (min)</sub> | Gemma-2-2B<br><sub>metadata (MiB)</sub> | Llama-3.1-8B<br><sub>time (min)</sub> | Llama-3.1-8B<br><sub>metadata (MiB)</sub> |
|:---|:---:|:---:|:---:|:---:|:---:|
| LQER | Adapter | 0.59 | 79.22 | 2.9 | 160.00 |
| L<sup>2</sup>QER | Adapter | 0.69 | 79.22 | 3.1 | 160.00 |
| QERA-E | Adapter | 2.0 | 79.22 | 7.8 | 160.00 |
| QERA-A | Adapter | 0.70 | 79.22 | 3.1 | 160.00 |
| SERQ | Adapter | 6.5 | 173.47 | 16.8 | 338.48 |
| GlowQ | Adapter | 0.95 | 136.50 | 3.0 | 272.00 |
| QwT | Adapter | 2.1 | 263.36 | 3.8 | 1024.25 |
| QwT-v2 | Vector | 1.0 | 1.35 | 1.2 | 2.63 |
| **PATCH (ours)** | **Vector** | **1.5** | **1.35** | **2.8** | **2.63** |

<br>

<img src="assets/latency.png" width="46%" alt="Normalized end-to-end latency on the B200 GPU and the Hexagon NPU">

<p><sub><b>Figure 5. End-to-end latency normalized to GPTQ.</b><br>128-token prefill and 128-token decode on an NVIDIA B200 GPU and on the Hexagon V81 NPU of the Snapdragon 8 Elite Gen 5.</sub></p>

</div>

Relative to GPTQ, PATCH adds 1.01× and 1.04× latency on the B200 GPU, and 1.09× and 1.05× on the NPU, for Gemma-2-2B and Llama-3.1-8B respectively. The three low-rank methods (LQER, SERQ and GlowQ) average 1.22× and 1.29× on the GPU, and 1.24× and 1.18× on the NPU.

</details>

<details>
<summary><b>Ablation: compensation structure and regulation granularity</b></summary>
<br>

QuIP as the base PTQ method. PPL is WikiText-2 perplexity and Acc. is the average zero-shot accuracy (%).

<div align="center">

| Compensation | Regulation | Llama-3.1-8B<br><sub>PPL ↓ / Acc. ↑</sub> | Qwen3-8B<br><sub>PPL ↓ / Acc. ↑</sub> | Gemma-2-9B<br><sub>PPL ↓ / Acc. ↑</sub> |
|:---|:---|:---:|:---:|:---:|
| None | None | 221.9 / 37.35 | 3,234.3 / 36.90 | 22.25 / 55.15 |
| Low-rank (r = 32) | Layer | 136.6 / 37.51 | 58.82 / 41.49 | 21.12 / 56.30 |
| Channel | Layer | 44.82 / 42.84 | 30.97 / 49.92 | 17.71 / 59.40 |
| Group | None | 124.9 / 39.42 | 49.43 / 45.46 | 21.08 / 58.51 |
| Group | Global | 55.06 / 41.95 | 33.82 / 48.76 | 18.12 / 59.00 |
| Group | Block | 50.32 / 41.40 | 30.71 / 49.75 | 17.86 / 59.65 |
| **Group** | **Layer** | **40.34 / 44.74** | **28.59 / 50.21** | **17.31 / 59.81** |

</div>

Group-wise compensation improves on low-rank and channel-wise compensation, and layer-wise regulation improves on global and block-wise regulation, on all three models.

</details>

Zero-shot results on AWQ and QuIP, rank sweeps of the low-rank baselines and further ablations are reported in the paper.

## 🔧 Setup

### Tested environment

<div align="center">

| | |
|:---|:---|
| GPU | 1× NVIDIA B200 (180 GB) |
| NVIDIA driver / CUDA | 570.211.01 / 12.8 (toolkit 12.8.93, torch built for cu128) |
| OS | Ubuntu 24.04.4 LTS, Linux 6.8 |
| Python | 3.12.13 |
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| transformers | 5.14.1 |
| GPTQModel | 7.3.2 |
| lm-evaluation-harness | 0.4.12 |

</div>

The full package list is in [`requirements.txt`](requirements.txt). Every step runs on one GPU.

### Environment

Prerequisites are an NVIDIA driver that supports CUDA 12.8 (driver ≥ 570), the CUDA 12.8 toolkit (`nvcc`, used to build GPTQModel's kernels) and conda.

1. Clone this repository.

```bash
git clone https://github.com/wonjun-seoultech/PATCH.git
cd PATCH
```

2. Install the necessary packages.

```bash
conda create -n patch python=3.12 -y
conda activate patch

pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-build-isolation gptqmodel==7.3.2
```

GPTQModel compiles its CUDA kernels during installation, which takes several minutes. If several toolkits are installed, point `CUDA_HOME` at the 12.8 one first, for example `export CUDA_HOME=/usr/local/cuda-12.8`.

3. Check the installation.

```bash
python -c "import torch, gptqmodel, lm_eval; print(torch.__version__, torch.cuda.is_available())"
```

### Models and data

The Llama models are gated on Hugging Face 🤗. Accept the license on the model page, then log in once with `hf auth login`.

`scripts/download.sh` fetches the model, the calibration shard and the WikiText-2 data, each pinned to the revision used for the reference numbers below:

```bash
bash scripts/download.sh meta-llama/Llama-3.2-1B
bash scripts/download.sh meta-llama/Llama-3.1-8B
```

<div align="center">

| What | Source | Revision | Local path |
|:---|:---|:---:|:---|
| Model | `meta-llama/Llama-3.2-1B` | `4e20de36…` | `models/Llama-3.2-1B` |
| Model | `meta-llama/Llama-3.1-8B` | `d04e592b…` | `models/Llama-3.1-8B` |
| Calibration | `allenai/c4`, `en/c4-train.00000-of-01024.json.gz` | `1588ec45…` | `data/c4/` |
| Evaluation | `EleutherAI/wikitext_document_level`, `wikitext-2-raw-v1` | `64723477…` | Hugging Face cache |

</div>

Any other Hub model ID is downloaded from `main`, or from the revision given in `REVISION`.

Calibration uses 128 windows of 2,048 tokens from the C4 shard (seed 0), shared by GPTQ and Stage 1. Stage 2 uses a separate held-out stream from the same shard that excludes every document the calibration set used: 4 sequences to fit the regulation coefficients and 32 more only to report.

## 🚀 Usage

All commands run from the repository root and take the local model directory.

**The whole flow** (quantize → Stage 1 → Stage 2 → pack → evaluate):

```bash
bash scripts/run_all.sh models/Llama-3.1-8B
```

**Step by step** (defaults: 2 bits, group size 128):

```bash
bash scripts/quantize.sh models/Llama-3.1-8B     # 1. GPTQ
bash scripts/fit.sh      models/Llama-3.1-8B     # 2. Stage 1, then Stage 2
bash scripts/pack.sh     models/Llama-3.1-8B     # 3. fuse into the checkpoint
bash scripts/eval.sh     models/Llama-3.1-8B     # 4. WikiText-2: BF16, GPTQ, PATCH
```

Each of these scripts also accepts the bit width and the group size, for example `bash scripts/run_all.sh models/Llama-3.1-8B 4 128`.

> [!TIP]
> **Quick check.** `bash scripts/run_all.sh models/Llama-3.2-1B` runs the whole flow on the smallest model. <br>
> **Limited GPU memory.** If the GPU cannot hold a full-precision and a quantized copy of the model together, pass the memory options. They do not change the arithmetic: <br>
> `STAGE1_ARGS=--fp-cpu STAGE2_ARGS=--lean bash scripts/fit.sh models/Llama-3.1-8B`

### Outputs

```
checkpoints/
  <model>-gptq-w2g128/                GPTQ checkpoint
    stage1/state.pt, report.json      Stage 1 coefficients and per-layer checks
    stage2/state.pt, report.json      Stage 2 regulation coefficients and training trace
  packed/<model>-gptq-w2g128/         packed checkpoint (the deployable artifact)
outputs/
  <model>/bf16/wikitext/results.json
  <model>/gptq-w2g128-base/wikitext/results.json
  <model>/gptq-w2g128-patch/wikitext/results.json
```

Paths can be changed with `PATCH_CHECKPOINTS`, `PATCH_OUTPUTS` and `PATCH_C4`. A step whose output already exists is skipped, so an interrupted run can be resumed.

Each stage prints its own checks:

- **Stage 1** prints the residual of the normal equations, the number of layers whose error did not decrease (expected 0), and the agreement between the applied layer and its analytic prediction.
- **Stage 2** checks that its differentiable form matches the applied path before training. It then prints the held-out cross-entropy at the start and after regulation.

### Loading a packed checkpoint

The packed checkpoint is an ordinary GPTQ checkpoint, about 0.07% larger, and is loaded with GPTQModel:

```python
from patch.pack import load_packed

model = load_packed("checkpoints/packed/Llama-3.1-8B-gptq-w2g128")
```

### Reference numbers for this release

WikiText-2 word perplexity at sequence length 2,048 (lm-evaluation-harness 0.4.12, bfloat16), GPTQ 2-bit, group size 128. These numbers come from running `scripts/run_all.sh` from a fresh environment on the tested setup above.

<div align="center">

| Model | BF16 | GPTQ | GPTQ + PATCH |
|:---|:---:|:---:|:---:|
| Llama-3.2-1B | 12.90 | 4311.56 | 499.54 |

</div>

> [!NOTE]
> At 2 bits the GPTQ result is sensitive to numerical detail, so a different GPU or software stack can produce a different GPTQ checkpoint. In that case both columns move, so compare PATCH against the GPTQ number from the same run.

## 🧩 Code structure

```
PATCH
├── patch/
│   ├── config.py      # paths, fixed settings and the list of compensated layers
│   ├── calib.py       # calibration and held-out streams from C4
│   ├── modeling.py    # model loading and shared helpers
│   ├── quantize.py    # base quantization with GPTQ (GPTQModel)
│   ├── stage1.py      # Stage 1: fine-grained group-wise compensation, closed form
│   ├── stage2.py      # Stage 2: layer-wise regulation on the end-to-end KL
│   ├── pack.py        # fusing into the checkpoint, loading the packed result
│   └── evaluate.py    # WikiText-2 perplexity (lm-evaluation-harness)
├── scripts/           # one shell script per step, and run_all.sh
├── assets/            # figures used in this README
└── requirements.txt
```

The code uses shorter names than the paper for a few quantities:

<div align="center">

| Paper | Code |
|:---|:---|
| Linear layer $`\ell`$ | *site* (`config.SITES`) |
| Group-wise coefficients $`m_{c,g}`$ | `alpha`, shape `[d_out, G]` |
| Compensation bias $`\boldsymbol{\beta}`$ | `beta`, shape `[d_out]` |
| Quantization group $`g(i)`$ | `g_idx`, read from the GPTQ layer |
| Regulation coefficient $`\lambda_\ell = \sigma(\theta_\ell)`$ | *gate* `g` (`config.GATE_*`) |

</div>

## 🔖 Citation

The paper is currently under review. A BibTeX entry will be added here once it is published.

## 🎟️ License

PATCH is released under the [Apache 2.0 license](LICENSE). GPTQModel and lm-evaluation-harness are used as installed packages under their own licenses. No third-party source is bundled.

## 🏅 Acknowledgement

We appreciate the open-source efforts of [GPTQModel](https://github.com/ModelCloud/GPTQModel) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP, AI Computing Support Project for R&D) grant funded by the Korea government(MSIT) (High-Performance Research AI Computing Infrastructure Support at the 2 PFLOPS Scale, RS-2026-25505492)
