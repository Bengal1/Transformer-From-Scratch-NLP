# Transformer from Scratch — Project Notes

**Project:** [Transformer-From-Scratch-NLP](https://github.com/Bengal1/Transformer-From-Scratch-NLP)  
**Model:** SimpleTransformer  
**Author:** Or Ben-Gal  
**Task:** English-to-French machine translation  
**Framework:** Python / PyTorch

A technical knowledge base covering mathematical foundations, architecture, implementation decisions, training, inference, experimental observations and future work. The objective is to understand how the Transformer works, why its components are necessary, and what engineering trade-offs arise in practice.

> [!NOTE]
> Project-specific figures and implementation descriptions are based on the repository README. Derived estimates, illustrative examples and proposed improvements are identified separately. Exact implementation details should be checked against the source code and experiment configurations.

## Table of Contents

- [Part I — Mathematical Foundations](#part-i--mathematical-foundations)
- [Part II — NLP Fundamentals](#part-ii--nlp-fundamentals)
- [Part III — Transformer Architecture](#part-iii--transformer-architecture)
- [Part IV — Training and Optimization](#part-iv--training-and-optimization)
- [Part V — Inference and Decoding](#part-v--inference-and-decoding)
- [Part VI — SimpleTransformer Implementation](#part-vi--simpletransformer-implementation)
- [Part VII — Experiments and Evaluation](#part-vii--experiments-and-evaluation)
- [Part VIII — Additional Technical Notes](#part-viii--additional-technical-notes)

---

## Part I — Mathematical Foundations

### 1. Vector Spaces

Tokens are represented as vectors in a real-valued vector space $\mathbb{R}^d$. Each dimension provides a degree of freedom for learned representations.

For vectors $a,b\in\mathbb{R}^d$:

$$
a\cdot b=\sum_{i=1}^{d}a_ib_i=\|a\|\|b\|\cos\theta
$$

Cosine similarity removes the effect of vector magnitude:

$$
\operatorname{sim}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}
$$

| Cosine similarity | Interpretation |
|---:|---|
| 1 | Same direction |
| 0 | Orthogonal |
| -1 | Opposite directions |

Standard Transformer attention uses scaled dot products rather than cosine similarity, so vector magnitudes affect scores. A $d$-dimensional space can contain at most $d$ mutually orthogonal nonzero vectors, but many more approximately orthogonal vectors can coexist.

### 2. High-Dimensional Geometry

A vocabulary of 50,000 tokens can be represented by 50,000-dimensional one-hot vectors. Yet NLP models commonly map tokens into spaces with only hundreds of dimensions. How can such compact spaces retain useful relationships?

The **Johnson–Lindenstrauss lemma** states that a finite set of $N$ Euclidean points can be mapped into a space with dimension

$$
d=O\left(\frac{\log N}{\epsilon^2}\right)
$$

while approximately preserving squared pairwise distances:

$$
(1-\epsilon)\|x_i-x_j\|^2\leq\|f(x_i)-f(x_j)\|^2\leq(1+\epsilon)\|x_i-x_j\|^2.
$$

For suitable constants, standard constructions support exponentially many approximately separated points as dimension increases. For independent uniformly distributed unit vectors, the dot product has mean zero and standard deviation $1/\sqrt d$.

| Dimension | Standard deviation of random cosine similarity |
|---:|---:|
| 16 | 0.2500 |
| 128 | 0.0884 |
| 512 | 0.0442 |
| 1024 | 0.0313 |

> [!IMPORTANT]
> The lemma concerns geometric distance preservation, not semantic learning. It does not establish that concepts are orthogonal, that each semantic property has a unique axis, or that embeddings are learned through random projections. Geometry provides capacity; training determines the representations.

### 3. Probability and Softmax

Softmax maps real-valued logits to a probability distribution:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

For numerical stability, subtract the largest logit before exponentiation:

$$
p_i=\frac{e^{z_i-z_{\max}}}{\sum_j e^{z_j-z_{\max}}}.
$$

| Logit | Probability for logits [3, 2, 1, 0] |
|---:|---:|
| 3 | 64.39% |
| 2 | 23.69% |
| 1 | 8.71% |
| 0 | 3.21% |

In attention, softmax operates across the Key sequence dimension. For next-token prediction, it operates across the vocabulary dimension. Large logit differences can saturate softmax and reduce gradients.

### 4. Cross-Entropy

For target distribution $y$ and predicted distribution $p$:

$$
\mathcal L_{CE}=-\sum_{i=1}^{V}y_i\log p_i
$$

For a one-hot target, this reduces to $-\log p_{correct}$.

| Correct-token probability | Loss |
|---:|---:|
| 0.01 | 4.605 |
| 0.10 | 2.303 |
| 0.50 | 0.693 |
| 0.90 | 0.105 |
| 1.00 | 0 |

Confident incorrect predictions receive larger penalties. PyTorch's `nn.CrossEntropyLoss` expects raw logits and performs log-softmax internally; do not apply softmax first.

---

## Part II — NLP Fundamentals

### 5. Tokenization and Vocabulary

Tokenization divides text into discrete units and maps them to numerical IDs. An ID is an arbitrary identifier, not a semantic coordinate.

```mermaid
flowchart TD
    A[Raw text] --> B[Tokenization]
    B --> C[Vocabulary lookup]
    C --> D[Token IDs]
    D --> E[Embedding lookup]
    E --> F[Dense vectors]
```

Illustrative example from the README:

```text
This is Simple Transformer Guide!
['This', 'is', 'Simple', 'Transformer', 'Guide', '!']
[73, 4, 871, 1082, 2374, 91]
```

| Tokenization | Advantage | Limitation |
|---|---|---|
| Character | Small vocabulary | Long sequences |
| Word | Intuitive units | Large vocabulary and unknown words |
| Subword | Balances sequence length and coverage | More complex preprocessing |
| Byte | Broad text coverage | Potentially long sequences |

The project uses separate English and French vocabularies. Vocabulary size directly affects embedding and output projection parameter counts.

### 6. Special Tokens and Sequence Preprocessing

| Token | Purpose |
|---|---|
| `<pad>` | Fills unused sequence positions |
| `<bos>` | Beginning of sequence |
| `<eos>` | End of sequence |
| `<unk>` | Unknown vocabulary entry |

```text
BOS  This   is     a     test  EOS  PAD  PAD
BOS  Hello  world  EOS   PAD   PAD  PAD  PAD
BOS  How    are    you   ?     EOS  PAD  PAD
```

Fixed-length padding simplifies batching but wastes computation when sequences are short. A maximum length chosen from the 95th percentile of sequence lengths can limit overhead, at the expense of truncating or filtering longer examples. Dynamic padding and length-based batching are alternative approaches.

### 7. Embeddings

![Word embeddings](https://github.com/user-attachments/assets/ff0b15d4-1092-414e-973c-aac3c4c2d70f)

An embedding layer maps token IDs to trainable dense vectors. Its weight matrix has shape $V\times D$, where $V$ is vocabulary size and $D$ is model dimension.

For a one-hot column vector $x_i$:

$$
e_i=x_i^TW_E,\qquad W_E\in\mathbb{R}^{V\times D}
$$

An embedding lookup selects the corresponding row without explicitly constructing the one-hot vector.

| Tensor | Shape |
|---|---|
| Token IDs | `(B, L)` |
| Embedding weights | `(V, D)` |
| Embedded sequence | `(B, L, D)` |

#### Semantic directions

![Embedding space and semantic relationships](https://github.com/user-attachments/assets/7808669b-756d-4ab6-a8a1-079cdea49ea8)

Certain learned embedding spaces exhibit approximate vector relationships:

$$
e_{king}-e_{man}+e_{woman}\approx e_{queen}
$$

These relationships are illustrative, not exact mathematical identities or guaranteed properties of SimpleTransformer's learned embeddings. Semantic directions need not be mutually orthogonal.

#### Static versus contextual representations

The word *bank* initially has the same token embedding in both *river bank* and *bank account*. Attention layers can transform it into different contextual representations.

```mermaid
flowchart TD
    A[Token embedding: bank] --> B[River context]
    A --> C[Financial context]
    B --> D[Contextual representation A]
    C --> E[Contextual representation B]
```

The README reports scaled normal initialization of embedding weights. Exact initialization parameters require source-code verification. Random initialization does not guarantee semantic neutrality or absence of bias.

---

## Part III — Transformer Architecture

### 8. Architecture Overview

![Original Transformer architecture](https://github.com/user-attachments/assets/248bb023-240a-443b-a971-c0f16c74fdfe)

The encoder processes source tokens into context-aware representations. The decoder generates target tokens conditioned on the encoder output and available target tokens.

```mermaid
flowchart TD
    S[Source tokens] --> SE[Embedding + positional encoding]
    SE --> ENC[Encoder stack]
    T[Shifted target tokens] --> TE[Embedding + positional encoding]
    TE --> DEC[Decoder stack]
    ENC -->|Cross-attention memory| DEC
    DEC --> O[Vocabulary projection]
    O --> P[Token logits / probabilities]
```

| Family | Mechanism | Applications |
|---|---|---|
| Encoder-only | Bidirectional self-attention | Classification, representations |
| Decoder-only | Causal self-attention | Language modeling |
| Encoder–decoder | Self-attention and cross-attention | Translation |

SimpleTransformer implements the encoder–decoder family.

### 9. Positional Encoding

![Sinusoidal positional encoding](https://github.com/user-attachments/assets/a69cfc70-d388-4411-be8a-86445603f879)

Unmasked self-attention without positional information is permutation-equivariant: reordering tokens reorders their outputs. Positional encoding provides information about token order.

$$
PE(k,2i)=\sin\left(\frac{k}{10000^{2i/D}}\right)
$$

$$
PE(k,2i+1)=\cos\left(\frac{k}{10000^{2i/D}}\right)
$$

For even $D$, $0\leq k<M$ and $0\leq i<D/2$. Different dimension pairs use different frequencies. Stacking position vectors yields $PE\in\mathbb{R}^{M\times D}$.

The sine–cosine pair at a shifted position can be expressed as a linear transformation:

$$
\begin{bmatrix}\sin(a+b)\\\cos(a+b)\end{bmatrix}=
\begin{bmatrix}\cos b&\sin b\\-\sin b&\cos b\end{bmatrix}
\begin{bmatrix}\sin a\\\cos a\end{bmatrix}
$$

This provides a mathematical motivation for sinusoidal encoding. Adding positional encoding preserves model dimension, unlike concatenation:

$$
X=E+PE
$$

The original Transformer scales embeddings by $\sqrt D$ before addition; verify whether SimpleTransformer follows this exactly.

### 10. Scaled Dot-Product Attention

![Attention mechanism](https://github.com/user-attachments/assets/1926cf27-ef25-465d-8c21-e3c9f6325d99)

| Component | Intuition |
|---|---|
| Query | What information is being requested? |
| Key | How can a token be matched? |
| Value | What information is transferred? |

For self-attention, with input $X\in\mathbb{R}^{M\times D}$:

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$W_Q,W_K\in\mathbb{R}^{D\times d_k}$ and $W_V\in\mathbb{R}^{D\times d_v}$ are learned parameters. Q, K and V are input-dependent tensors.

$$
S=\frac{QK^T}{\sqrt{d_k}},\qquad A=\operatorname{softmax}(S),\qquad Z=AV
$$

```mermaid
flowchart TD
    X[Input X] --> Q[Query projection]
    X --> K[Key projection]
    X --> V[Value projection]
    Q --> S[Scaled dot products]
    K --> S
    S --> M[Optional mask]
    M --> A[Softmax: attention weights]
    A --> Z[Weighted sum]
    V --> Z
    Z --> O[Output projection]
```

#### Why scale by the square root of the key dimension?

Under independent zero-mean, unit-variance component assumptions:

$$
\operatorname{Var}(q\cdot k)=d_k,
\qquad \operatorname{Var}\left(\frac{q\cdot k}{\sqrt{d_k}}\right)=1.
$$

Scaling controls score magnitude and reduces the risk of softmax saturation.

| Key dimension | Unscaled standard deviation | Scaled standard deviation |
|---:|---:|---:|
| 16 | 4 | 1 |
| 64 | 8 | 1 |
| 256 | 16 | 1 |
| 1024 | 32 | 1 |

#### Example attention matrix

Illustrative weights, not measured activations:

| Query / Key | The | dog | chased | the | cat |
|---|---:|---:|---:|---:|---:|
| The | .12 | .37 | .25 | .08 | .18 |
| dog | .08 | .36 | .38 | .04 | .14 |
| chased | .04 | .39 | .12 | .04 | .41 |
| the | .09 | .08 | .15 | .13 | .55 |
| cat | .03 | .22 | .41 | .07 | .27 |

Each row sums to one. Attention weights are not a complete explanation of model decisions. The output projection maps the resulting representation to the required model dimension and mixes information across heads in multi-head attention.

### 11. Self-Attention and Cross-Attention

| Property | Self-attention | Cross-attention |
|---|---|---|
| Query source | Current sequence | Decoder representation |
| Key / Value source | Current sequence | Encoder output |
| Score matrix | `(M, M)` | `(M, L)` |
| Purpose | Within-sequence relationships | Between-sequence relationships |

```mermaid
flowchart LR
    X[Same sequence] --> Q1[Q]
    X --> K1[K]
    X --> V1[V]
    Q1 --> A1[Self-attention]
    K1 --> A1
    V1 --> A1
    D[Decoder] --> Q2[Q]
    E[Encoder] --> K2[K]
    E --> V2[V]
    Q2 --> A2[Cross-attention]
    K2 --> A2
    V2 --> A2
```

Cross-attention allows source and target lengths to differ. Its output sequence length is determined by the Query sequence; Key and Value must have equal sequence lengths.

### 12. Masked Attention

![Masked self-attention](https://github.com/user-attachments/assets/51063c3b-7be3-4297-b6ba-7aded1303e31)

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+\mathcal M\right)V
$$

A causal mask has zero on and below the diagonal and negative infinity above it:

| Query / Key | BOS | A | B | C |
|---|---:|---:|---:|---:|
| BOS | 0 | −∞ | −∞ | −∞ |
| A | 0 | 0 | −∞ | −∞ |
| B | 0 | 0 | 0 | −∞ |
| C | 0 | 0 | 0 | 0 |

Because $e^{-\infty}=0$, masked positions receive zero attention probability. A zero logit alone would not block a position.

| Component | Padding mask | Causal mask |
|---|---|---|
| Encoder self-attention | Source | No |
| Decoder self-attention | Target | Yes |
| Decoder cross-attention | Source | No |

> [!WARNING]
> Fully masked Query rows can produce NaN in a naive softmax. Mask conventions and all-masked edge cases should be tested.

### 13. Multi-Head Attention

![Multi-head attention](https://github.com/user-attachments/assets/9b1e63f4-a200-4f94-9a02-5deccfea3b92)

Multiple heads learn independent projections and attention distributions. Their outputs are concatenated and projected back to the model dimension.

$$
head_i=\operatorname{Attention}(X_QW_i^Q,X_KW_i^K,X_VW_i^V)
$$

$$
\operatorname{MultiHead}=\operatorname{Concat}(head_1,\ldots,head_h)W_O
$$

For standard equal-sized heads, $d_k=d_v=D/H$. For the 512 configuration with eight heads, each head has 64 dimensions.

| Operation | Typical batch-first shape |
|---|---|
| Input | `(B, L, 512)` |
| Linear projection | `(B, L, 512)` |
| Reshape | `(B, L, 8, 64)` |
| Transpose | `(B, 8, L, 64)` |
| Attention scores | `(B, 8, L, L)` |
| Weighted values | `(B, 8, L, 64)` |
| Concatenate and project | `(B, L, 512)` |

Ignoring biases, projection parameters are approximately $4D^2$. Increasing the number of heads at fixed $D$ does not inherently increase projection parameter count, but can increase the number of materialized attention scores. Exact tensor ordering should be verified against project code.

### 14. Position-Wise Feed-Forward Network

![Feed-forward network](https://github.com/user-attachments/assets/8e22c051-6c90-4ac2-b0ae-f46ccc59970f)

The same nonlinear transformation is applied independently to every token position.

$$
FFN(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2
$$

The README reports dropout after the activation. The formula above omits dropout for clarity.

```mermaid
flowchart LR
    A[512 features] --> B[Linear: 2048]
    B --> C[ReLU + dropout]
    C --> D[Linear: 512]
```

Attention exchanges information across tokens; the FFN transforms features within each token. Ignoring biases, $P_{FFN}=2DD_{ff}$: approximately 2.10M weights for 512/2048 and 8.39M for 1024/4096.

### 15. Activation Functions

Without nonlinear activation, stacked linear transformations collapse into a single affine transformation.

| Activation | Definition | Property |
|---|---|---|
| ReLU | $\max(0,x)$ | Simple, efficient |
| Sigmoid | $1/(1+e^{-x})$ | Bounded between 0 and 1 |
| Tanh | $\tanh(x)$ | Zero-centered bounded output |
| GELU | $x\Phi(x)$ | Smooth nonlinear gating |

SimpleTransformer uses ReLU, following the original architecture.

### 16. Residual Connections

$$
Y=X+F(X),\qquad \frac{\partial Y}{\partial X}=I+\frac{\partial F(X)}{\partial X}
$$

```mermaid
flowchart TD
    X[Input X] --> F[Sublayer F]
    X --> A[Add]
    F --> A
    A --> Y[Output Y]
```

The identity path helps information and gradients propagate through deep networks. Residual connections mitigate, but do not guarantee prevention of, vanishing or exploding gradients. Input and output dimensions must be compatible.

### 17. Layer Normalization

![Layer normalization](https://github.com/user-attachments/assets/a1434118-a1d7-4a40-a35e-14b922ee0db4)

For an individual token vector, compute statistics across features:

$$
\mu=\frac1D\sum_i x_i,\quad \sigma^2=\frac1D\sum_i(x_i-\mu)^2
$$

$$
\hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y_i=\gamma_i\hat x_i+\beta_i
$$

The epsilon term improves numerical stability; gamma and beta are trainable per-feature parameters.

| Feature | Original | Normalized before affine transform |
|---|---:|---:|
| 1 | 2 | -1.342 |
| 2 | 4 | -0.447 |
| 3 | 6 | 0.447 |
| 4 | 8 | 1.342 |

Layer normalization does not depend on other batch samples and typically needs no running statistics, unlike batch normalization.

```mermaid
flowchart LR
    subgraph PostNorm[Post-norm]
      X1[Input] --> F1[Sublayer]
      X1 --> A1[Add]
      F1 --> A1
      A1 --> N1[LayerNorm]
    end
    subgraph PreNorm[Pre-norm]
      X2[Input] --> N2[LayerNorm]
      N2 --> F2[Sublayer]
      X2 --> A2[Add]
      F2 --> A2
    end
```

The original Transformer uses post-norm. Pre-norm is a common alternative for improving optimization stability in deeper models.

### 18. Encoder

```mermaid
flowchart TD
    X[Input representations] --> M[Multi-head self-attention]
    X --> A[Add and normalize]
    M --> A
    A --> F[Feed-forward network]
    A --> N[Add and normalize]
    F --> N
    N --> O[Encoder output / next layer]
```

Each encoder block preserves sequence length and model dimension. The final encoder output has shape `(B, L_s, D)` and is supplied to decoder cross-attention layers.

### 19. Decoder

```mermaid
flowchart TD
    X[Target representations] --> M[Masked self-attention]
    X --> A[Add and normalize]
    M --> A
    A --> C[Cross-attention]
    E[Encoder output] -->|Keys and Values| C
    A --> N[Add and normalize]
    C --> N
    N --> F[Feed-forward network]
    N --> R[Add and normalize]
    F --> R
    R --> O[Decoder output / next layer]
```

The vocabulary projection maps each decoder representation to target-token logits:

$$
Z=HW_{vocab}+b,\qquad W_{vocab}\in\mathbb{R}^{D\times V_t}
$$

The output shape is `(B, L_t, V_t)`.

---
## Part IV — Training and Optimization

### 20. Supervised Sequence-to-Sequence Training

Given a source sequence $X$ and target sequence $Y=(y_1,\ldots,y_T)$, the model learns the conditional distribution:

$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid y_{1:t-1},X)
$$

Maximizing the likelihood of the correct target is equivalent to minimizing its negative log-likelihood:

$$
\mathcal L=-\sum_{t=1}^{T}\log P(y_t\mid y_{1:t-1},X)
$$

### 21. Teacher Forcing

![Teacher forcing](https://github.com/user-attachments/assets/eb3cf86c-ea30-4f15-bf59-83a22261a3d7)

During training, the decoder receives ground-truth preceding tokens instead of its own predictions. The target sequence is shifted by one position:

| Position | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Decoder input | BOS | Ceci | est | un | test |
| Expected output | Ceci | est | un | test | EOS |

Causal masking prevents future-token leakage, allowing all target positions to be processed in parallel during training. Inference remains sequential because previous predictions must be generated first. This discrepancy can cause **exposure bias**: prediction errors may influence subsequent predictions.

### 22. Adam Optimizer

Adam combines momentum with adaptive per-parameter scaling. For gradient $g_t=\nabla_\theta\mathcal L_t$:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias correction accounts for initialization of the moment estimates at zero:

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t}
$$

$$
\theta_t=\theta_{t-1}-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Adam can be useful when different parameters experience gradients of different magnitudes. It does not guarantee better convergence or generalization than SGD.

### 23. Noam Learning Rate Schedule

$$
lr=D^{-0.5}\min\left(step^{-0.5},step\cdot warmup^{-1.5}\right)
$$

The learning rate increases linearly during warm-up and decreases with the inverse square root of the optimizer step afterward. The maximum occurs at `step = warmup`:

$$
lr_{max}=\frac{1}{\sqrt{D\cdot warmup}}
$$

Example for $D=512$ and 4,000 warm-up steps (illustrative settings):

| Optimizer step | Learning rate |
|---:|---:|
| 1,000 | 0.000175 |
| 2,000 | 0.000349 |
| 4,000 | 0.000699 |
| 8,000 | 0.000494 |
| 16,000 | 0.000349 |
| 32,000 | 0.000247 |

Warm-up limits early update magnitudes while Adam's moment estimates develop. Later decay enables progressively smaller updates. Doubling model dimension reduces the schedule's learning rate by a factor of $1/\sqrt2$, all else equal.

### 24. Gradient Accumulation

The project uses gradient accumulation to increase effective batch size within GPU memory constraints.

```mermaid
flowchart TD
    A[Micro-batch 1: forward and backward] --> B[Micro-batch 2: forward and backward]
    B --> C[Micro-batch 3: forward and backward]
    C --> D[Micro-batch 4: forward and backward]
    D --> E[Optimizer update]
    E --> F[Scheduler step and clear gradients]
```

For equal-sized micro-batches, $B_{effective}=B_{micro}N_{accumulation}$. For example, 32 samples and four accumulation steps give an effective batch size of 128.

Illustrative PyTorch pattern for complete, equally weighted accumulation windows:

```python
optimizer.zero_grad()
for step, batch in enumerate(dataloader):
    logits = model(batch['src'], batch['tgt_input'])
    loss = criterion(logits.reshape(-1, vocab_size),
                     batch['tgt_output'].reshape(-1))
    (loss / accumulation_steps).backward()
    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
```

Handle incomplete final windows and weight micro-batch losses by valid-token counts when they differ. The scheduler should advance on optimizer updates. Accumulation reduces activation memory, not parameter, gradient or optimizer-state storage.

### 25. Regularization

**Dropout** randomly removes activations during training. Inverted dropout scales retained values by $1/(1-p)$:

$$
y=\frac{m\odot x}{1-p},\qquad m_i\sim\operatorname{Bernoulli}(1-p)
$$

Dropout is disabled in evaluation mode.

**Weight decay** discourages large weights. Classical L2 regularization adds $\lambda\|\theta\|_2^2/2$ to the task loss. Coupled L2 regularization in Adam is not generally equivalent to decoupled weight decay in AdamW. The README reports weight decay; verify the exact optimizer configuration.

**Overfitting** may be indicated by falling training loss alongside rising validation loss. Potential responses include additional data, stronger regularization, early stopping and reduced model capacity.

### 26. Padding and Loss Calculation

Padding masks in attention and ignoring padding in the loss are distinct responsibilities.

```python
criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
```

Masking padding Keys does not automatically exclude padding labels from the loss. The code above is a recommended pattern, not a verified excerpt from the repository.

---

## Part V — Inference and Decoding

### 27. Autoregressive Generation

Inference starts with BOS and generates one token at a time until EOS or the maximum output length. The encoder output can be reused across decoding steps.

| Step | Decoder input | Next token |
|---:|---|---|
| 1 | BOS | Ceci |
| 2 | BOS Ceci | est |
| 3 | BOS Ceci est | un |
| 4 | BOS Ceci est un | test |
| 5 | BOS Ceci est un test | EOS |

### 28. Greedy Decoding

$$
y_t=\arg\max_y P(y\mid y_{1:t-1},X)
$$

Greedy decoding chooses the locally most probable token, which need not lead to the most probable complete sequence.

```mermaid
flowchart TD
    S[BOS] -->|0.6| A[A]
    S -->|0.4| B[B]
    A -->|0.3| A1[A1: joint 0.18]
    B -->|0.9| B1[B1: joint 0.36]
    A -->|0.4| A2[A2: joint 0.24]
    A -->|0.3| A3[A3: joint 0.18]
```

Even the best continuation of A in this illustrative tree has lower probability than B1. Greedy search cannot revisit its earlier choice of A.

### 29. Beam Search

![Beam search](https://github.com/user-attachments/assets/0447e0fc-522c-41ca-bdc2-83fb6d997d51)

Beam search keeps up to $K$ candidate hypotheses at each step. Each active hypothesis is expanded, scored and ranked; the best candidates are retained. Completed EOS sequences are tracked until a stopping condition is reached.

Log-probabilities avoid numerical underflow and turn probability products into sums:

$$
\log P(Y\mid X)=\sum_{t=1}^T\log P(y_t\mid y_{1:t-1},X)
$$

Illustrative two-step comparison:

| Candidate | First-token probability | Second-token probability | Joint score |
|---|---:|---:|---:|
| I am | 0.60 | 0.45 | 0.270 |
| I have | 0.60 | 0.35 | 0.210 |
| We are | 0.30 | 0.95 | 0.285 |
| We have | 0.30 | 0.04 | 0.012 |

With beam width two, both `We are` and `I am` can survive. With width one, the `We` branch is discarded initially. Beam search is approximate and does not guarantee the globally optimal sequence or better human-rated translation quality.

### 30. Length Normalization

Raw sequence probabilities tend to decrease as more tokens are generated. For equal per-token probability 0.8, a three-token sequence scores 0.512 while a six-token sequence scores approximately 0.262.

The README reports the following length penalty:

$$
LP(L)=\left(\frac{5+L}{6}\right)^\alpha
$$

$$
score(Y)=\frac{\sum_{t=1}^{T}\log P(y_t\mid y_{1:t-1},X)}{LP(L)}
$$

Length normalization reduces short-sequence bias. It is not necessarily an average log-probability. The project determines effective length using the first EOS position, or the full length if EOS is absent; verify the precise BOS/EOS indexing convention.

| Decoding strategy | Mechanism |
|---|---|
| Greedy | Highest-probability token |
| Beam search | Multiple high-scoring hypotheses |
| Top-k sampling | Sample from k most probable tokens |
| Top-p sampling | Sample from a cumulative-probability subset |
| Temperature | Rescale logits before sampling |

Only beam search with length normalization is confirmed by the README as the project's decoding strategy. Other methods are relevant alternatives.

---

## Part VI — SimpleTransformer Implementation

### 31. Project Overview

| Component | Description |
|---|---|
| Language / framework | Python / PyTorch |
| Data management | Hugging Face Datasets |
| NLP preprocessing | spaCy (listed dependency) |
| Evaluation | Cross-entropy, SacreBLEU |
| Task | English-to-French machine translation |
| Training environment | Google Colab, NVIDIA A100-SXM4-40GB |
| Architecture | Encoder–decoder |
| Optimization | Adam, Noam scheduler, gradient accumulation, weight decay |
| Decoding | Beam search with length normalization |

### 32. Dataset — IWSLT14

The README describes a parallel English–French corpus derived from TED Talks.

| Split | Approximate sentence pairs |
|---|---:|
| Training | 179,000 |
| Validation | 903 |
| Test | 3,670 |
| Total | 183,573 |

| Vocabulary | Approximate tokens |
|---|---:|
| English | 56,000 |
| French | 73,000 |

Separate vocabularies provide independent token mappings but increase parameter count compared with smaller shared vocabularies.

### 33. Data Pipeline

```mermaid
flowchart TD
    A[IWSLT14 parallel sentences] --> B[Tokenization]
    B --> C[Vocabulary lookup]
    C --> D[Special tokens and fixed-length preparation]
    D --> E[Batch construction and target shifting]
    E --> F[Padding and causal masks]
    F --> G[Transformer forward pass]
    G --> H[Cross-entropy loss]
```

Illustrative target preparation (decoder input is the padded target without the final position, labels omit the first position):

```text
Source:         BOS This is a test . EOS PAD PAD
Padded target:  BOS Ceci est un test . EOS PAD PAD
Decoder input:  BOS Ceci est un test . EOS PAD
Target labels:  Ceci est un test . EOS PAD PAD
```

### 34. Model Configurations

| Parameter | Simple 512 | Simple 1024 |
|---|---:|---:|
| Model dimension | 512 | 1024 |
| FFN dimension | 2048 | 4096 |
| Attention heads | 8 | 16 |
| Head dimension | 64 | 64 |
| Source vocabulary | ~56K | ~56K |
| Target vocabulary | ~73K | ~73K |
| Position encoding | Sinusoidal | Sinusoidal |
| Activation | ReLU | ReLU |
| Weight tying | No | No |
| Parameters | 147.8M | 383.6M |

Exact layer counts, batch sizes, dropout, optimizer settings, maximum lengths and other hyperparameters should be verified from `config.py` and experiment records. Doubling D doubles vocabulary-layer weights and quadruples attention projection weights and proportionally expanded FFN weights.

### 35. Parameter Count Analysis

For independent source embeddings, target embeddings and output projection, ignoring biases:

$$
P_{vocab}=(V_s+2V_t)D
$$

Using rounded vocabulary sizes, the estimated parameter breakdown is:

| Component | Simple 512 | Simple 1024 |
|---|---:|---:|
| Source embeddings | 28.672M | 57.344M |
| Target embeddings | 37.376M | 74.752M |
| Output projection | 37.376M | 74.752M |
| Total vocabulary weights | 103.424M | 206.848M |
| Remaining parameters (by subtraction) | 44.376M | 176.752M |
| Vocabulary fraction | ~70% | ~54% |

```mermaid
pie title Simple 512 estimated parameter distribution (millions)
    "Source embedding" : 28.672
    "Target embedding" : 37.376
    "Output projection" : 37.376
    "Remaining parameters" : 44.376
```

```mermaid
pie title Simple 1024 estimated parameter distribution (millions)
    "Source embedding" : 57.344
    "Target embedding" : 74.752
    "Output projection" : 74.752
    "Remaining parameters" : 176.752
```

These estimates are not a measured per-module audit. They illustrate how vocabulary choices can dominate model storage.

#### Weight tying

Target embedding/output weight tying uses the same matrix for both token lookup and output projection (transposed under the mathematical convention used here).

```mermaid
flowchart LR
    subgraph Independent[Independent parameters]
        A[Source embedding]
        B[Target embedding]
        C[Output projection]
    end
    subgraph Tied[Target weight tying]
        D[Source embedding]
        E[Shared matrix] --> F[Target lookup]
        E --> G[Output projection]
    end
```

| Model | Estimated savings | Estimated new total |
|---|---:|---:|
| Simple 512 | 37.376M | 110.424M |
| Simple 1024 | 74.752M | 308.848M |

The original Transformer shares source, target and output weights using a shared vocabulary. Target-only weight tying could reduce SimpleTransformer's parameter count without requiring a shared source vocabulary.

### 36. Tensor Dimensions

Conventional batch-first notation: B = batch, Ls = source length, Lt = target length, D = model dimension, H = heads, Dh = D/H, Dff = FFN dimension, Vt = target vocabulary.

| Encoder operation | Shape |
|---|---|
| Source IDs | `(B, Ls)` |
| Embedding + position | `(B, Ls, D)` |
| Q, K, V | `(B, H, Ls, Dh)` |
| Attention scores | `(B, H, Ls, Ls)` |
| Attention output | `(B, Ls, D)` |
| FFN expansion | `(B, Ls, Dff)` |
| Encoder output | `(B, Ls, D)` |

| Decoder operation | Shape |
|---|---|
| Target IDs | `(B, Lt)` |
| Embedding + position | `(B, Lt, D)` |
| Masked self-attention scores | `(B, H, Lt, Lt)` |
| Cross-attention Query | `(B, H, Lt, Dh)` |
| Cross-attention Key, Value | `(B, H, Ls, Dh)` |
| Cross-attention scores | `(B, H, Lt, Ls)` |
| Decoder output | `(B, Lt, D)` |
| Vocabulary logits | `(B, Lt, Vt)` |

Shape invariants: D must be divisible by H for equal-sized heads; Q and K require matching feature dimensions; K and V require matching sequence lengths; residual addition requires compatible shapes. These are conventional shapes, not source-code verified layouts.

### 37. Engineering Decisions

| Decision | Motivation / trade-off |
|---|---|
| Custom components | Educational transparency; additional implementation work |
| Separate vocabularies | Independent language mappings; increased parameters |
| No weight tying | Independent matrices; increased memory |
| Sinusoidal position encoding | No trainable position table |
| Fixed sequence length | Simpler batching; padding overhead |
| Two model dimensions | Study capacity relative to dataset scale |
| Gradient accumulation | Larger effective batch under GPU memory constraints |
| Weight decay and dropout | Regularization |
| ReLU FFN | Follows original architecture |
| Noam schedule | Warm-up and controlled decay |
| Beam search | Broader candidate exploration |
| Length normalization | Reduces short-output bias |

Some motivations are engineering interpretations rather than experimentally established advantages.

### 38. Comparison with the Original Transformer

| Property | Original Transformer | SimpleTransformer |
|---|---|---|
| Dataset | WMT14 En–Fr | IWSLT14 En–Fr |
| Training examples | ~36M | ~179K |
| Vocabulary | Shared ~37K | Separate ~56K and ~73K |
| Weight tying | Yes | No |
| Training hardware | Multiple GPUs | Single A100 |
| Architecture | Encoder–decoder | Encoder–decoder |
| Decoding | Beam search | Beam search |

The project dataset is about 0.5% of the original WMT14 training scale by reported sentence counts. Different corpora, test sets and evaluation settings prevent a controlled BLEU comparison.

---

## Part VII — Experiments and Evaluation

### 39. Evaluation Metrics

Training loss measures fit to optimization data; validation loss estimates generalization during development; test loss evaluates held-out data. Test data should not be repeatedly used for hyperparameter selection.

Perplexity is a supplementary derived metric, valid when the loss is mean token-level negative log-likelihood without modifications such as label smoothing:

$$
PPL=e^{\mathcal L}
$$

| Model | Reported test loss | Conditional perplexity estimate |
|---|---:|---:|
| Simple 512 | 3.290 | 26.84 |
| Simple 1024 | 3.377 | 29.28 |

### 40. BLEU

BLEU measures modified n-gram precision against reference translations, combined with a brevity penalty:

$$
BLEU=BP\exp\left(\sum_{n=1}^{N}w_n\log p_n\right)
$$

For candidate length c and effective reference length r, with c positive:

$$
BP=\begin{cases}1&c>r\\e^{1-r/c}&c\leq r\end{cases}
$$

An empty candidate receives a zero score in the usual setting. For `The cat is sleeping`, bigrams include `The cat`, `cat is`, and `is sleeping`. Modified precision clips matching counts by reference counts. BLEU commonly combines n-gram orders one through four.

A candidate such as `The cat is resting` may be semantically similar but receive less overlap credit. BLEU is not a complete measure of meaning, grammar or factual accuracy. SacreBLEU signatures and consistent test sets should be recorded for reproducibility.

### 41. Experimental Results

| Model | Parameters | Test loss | BLEU |
|---|---:|---:|---:|
| Simple 512 | 147.8M | 3.290 | 35.347 |
| Simple 1024 | 383.6M | 3.377 | 35.785 |

#### Training and validation loss

![Project training and validation loss](https://github.com/user-attachments/assets/ec32215a-0afc-4801-8552-16334e1e7dd2)

According to the README's interpretation, the 512 model shows relatively stable training/validation behavior, while the larger model exhibits a wider generalization gap. These observations are consistent with possible overfitting but do not isolate its cause.

#### BLEU throughout training

![Project BLEU curves](https://github.com/user-attachments/assets/6c7fc809-104b-4fd4-9270-8dbf04365461)

The 1024 model achieves the highest reported BLEU but does not achieve the lowest test loss.

### 42. Model Capacity versus Performance

| Quantity | Change from 512 to 1024 |
|---|---:|
| Additional parameters | 235.8M |
| Parameter increase | 159.5% |
| BLEU gain | 0.438 points |
| Relative BLEU gain | 1.24% |
| Test loss increase | 0.087 |

The larger model contains approximately 2.6 times as many parameters for a modest BLEU gain. This motivates controlled studies of dataset size, optimization, regularization, weight tying and vocabulary construction. The smaller model has a more favorable parameter-to-performance trade-off in these two reported experiments; this is not proof that smaller models are universally preferable.

### 43. Comparison with Original Transformer Results

| Model | Parameters | Dataset | Reported BLEU |
|---|---:|---|---:|
| Original Base | 65M | WMT14 En–Fr | 38.1 |
| Original Big | 213M | WMT14 En–Fr | 41.0 |
| Simple 512 | 147.8M | IWSLT14 En–Fr | 35.347 |
| Simple 1024 | 383.6M | IWSLT14 En–Fr | 35.785 |

> [!IMPORTANT]
> These are reported values from the README, not a common-benchmark comparison. BLEU ratios across different datasets do not establish relative translation quality or data efficiency.

### 44. Experimental Observations and Lessons Learned

| Observation | Implication |
|---|---|
| Larger model yields modest BLEU improvement | Capacity must be considered together with data and optimization |
| Smaller model has lower test loss | Token-level loss and sequence-level BLEU can rank models differently |
| Vocabulary layers dominate many parameters | Vocabulary design affects architecture and resource usage |
| Independent matrices increase storage | Weight tying is a potential optimization |
| Larger model reportedly shows wider generalization gap | Investigate regularization and convergence |
| Hardware limits micro-batch size | Gradient accumulation is useful |
| Raw sequence scores favor short outputs | Consider length normalization during decoding |

---

## Part VIII — Additional Technical Notes

### 45. Computational Complexity

For standard dense self-attention with length L and model dimension D:

| Operation | Approximate complexity |
|---|---|
| Attention scores and weighted values | $O(L^2D)$ |
| Q/K/V/output projections | $O(LD^2)$ |
| Materialized attention tensor per sample | $O(HL^2)$ |
| Position-wise FFN | $O(LDD_{ff})$ |
| Vocabulary projection | $O(LDV_t)$ |

Cross-attention scores scale with the product of source and target lengths instead of their square when those lengths differ.

| Sequence length | Attention elements per head | FP16 storage per head |
|---:|---:|---:|
| 128 | 16,384 | 0.03125 MiB |
| 256 | 65,536 | 0.125 MiB |
| 512 | 262,144 | 0.5 MiB |
| 1024 | 1,048,576 | 2 MiB |
| 2048 | 4,194,304 | 8 MiB |
| 4096 | 16,777,216 | 32 MiB |

For a materialized attention tensor, storage is B × H × L² × bytes per element. With B=8, H=8 and L=512, one FP16 attention tensor occupies 32 MiB. Doubling length quadruples this storage. Memory-efficient attention implementations need not materialize the full matrix.

| Model | FP32 weights | FP16 weights | Approx. conventional FP32 Adam parameter-related memory |
|---|---:|---:|---:|
| Simple 512 | 591.2 MB | 295.6 MB | 2.36 GB |
| Simple 1024 | 1,534.4 MB | 767.2 MB | 6.14 GB |

Adam estimates assume FP32 weights, gradients and two moment tensors (16 bytes per parameter), excluding activations and temporary buffers. Actual memory use depends on precision and implementation.

### 46. Training versus Inference

| Property | Training | Inference |
|---|---|---|
| Previous target tokens | Ground truth | Predicted |
| Gradients / updates | Yes | No |
| Dropout | Enabled | Disabled |
| Target processing | Parallel | Autoregressive |
| Beam search | Generally unnecessary | Used by project |

#### Key–Value caching

Causal decoder representations of previous tokens do not need to be recomputed at each step. KV caching stores their Key and Value projections per layer, allowing subsequent steps to reuse them. Cross-attention Keys and Values derived from the fixed encoder memory may also be reused.

```text
Step       Without cache       With cache (C = cached, N = new)
1          [1]                 [N]
2          [1 2]               [C N]
3          [1 2 3]             [C C N]
4          [1 2 3 4]           [C C C N]
```

KV caching trades additional memory for reduced repeated computation. It is a proposed extension, not a confirmed project feature.

### 47. Technical Questions and Answers

<details>
<summary>1. Why use embeddings rather than token IDs?</summary>

IDs are arbitrary identifiers. Embeddings learn continuous representations whose geometry can encode task-relevant relationships.
</details>

<details>
<summary>2. How can hundreds of dimensions represent thousands of tokens?</summary>

Vectors need not be mutually orthogonal. High-dimensional geometry permits many approximately separated vectors; training learns task-relevant relationships.
</details>

<details>
<summary>3. Are Query, Key and Value trainable parameters?</summary>

No. Q, K and V are input-dependent tensors. The projection matrices are learned parameters.
</details>

<details>
<summary>4. Why use separate Query and Key projections?</summary>

They allow the model to learn distinct representations for requesting and matching information, including asymmetric compatibility.
</details>

<details>
<summary>5. Why have a separate Value projection?</summary>

The features used for matching do not have to be identical to the content being transferred. Q and K determine weights; V supplies content.
</details>

<details>
<summary>6. Why scale by the square root of the key dimension?</summary>

To control score variance and reduce softmax saturation as key dimension increases.
</details>

<details>
<summary>7. Why apply softmax?</summary>

To convert scores into non-negative, normalized attention weights.
</details>

<details>
<summary>8. Why apply masking before softmax?</summary>

Negative-infinity logits receive zero probability while valid positions are normalized together.
</details>

<details>
<summary>9. Does self-attention preserve order?</summary>

Unmasked self-attention is permutation-equivariant without positional information. Position-aware mechanisms provide order information.
</details>

<details>
<summary>10. Why multiple heads?</summary>

Separate learned projection spaces and attention distributions allow multiple relationships to be modeled simultaneously.
</details>

<details>
<summary>11. Do more heads mean more parameters?</summary>

Not when total projected dimension stays fixed and equal-sized heads are used. Head dimension decreases as head count increases.
</details>

<details>
<summary>12. Why use FFNs after attention?</summary>

Attention aggregates information across positions. FFNs provide nonlinear feature transformations within each position.
</details>

<details>
<summary>13. Why expand FFN dimensions?</summary>

A larger hidden representation increases nonlinear transformation capacity before projecting back to the model dimension.
</details>

<details>
<summary>14. Why use residual connections?</summary>

They create direct information and gradient paths, making deep networks easier to optimize.
</details>

<details>
<summary>15. Why layer normalization rather than batch normalization?</summary>

Layer normalization is independent of other batch samples and naturally works with per-token features.
</details>

<details>
<summary>16. Why can Transformer training be parallelized?</summary>

Ground-truth target tokens are available in advance. Causal masking enforces dependency restrictions without sequential recurrent processing.
</details>

<details>
<summary>17. Why is inference sequential?</summary>

Each generated token depends on earlier generated tokens, which are not available in advance.
</details>

<details>
<summary>18. What distinguishes greedy decoding from beam search?</summary>

Greedy retains one locally optimal candidate; beam search retains multiple hypotheses ranked by accumulated scores.
</details>

<details>
<summary>19. Why use log-probabilities?</summary>

They turn multiplication into addition and avoid numerical underflow from multiplying many small probabilities.
</details>

<details>
<summary>20. Why length normalization?</summary>

Raw sequence probability tends to favor short candidates; normalization reduces this bias.
</details>

<details>
<summary>21. Why does SimpleTransformer have more parameters than the original?</summary>

The larger separate vocabularies and independent embedding/output matrices increase parameter count substantially.
</details>

<details>
<summary>22. Why did the larger model yield only a modest BLEU gain?</summary>

Limited data, overfitting, optimization or insufficient training are possible explanations. The experiments do not isolate a cause.
</details>

<details>
<summary>23. Why can lower loss coincide with worse BLEU?</summary>

Cross-entropy evaluates token-level probabilities; BLEU evaluates generated sequences through reference overlap.
</details>

<details>
<summary>24. Why gradient accumulation?</summary>

Multiple micro-batches contribute to one update, increasing effective batch size without storing all their activations simultaneously.
</details>

<details>
<summary>25. What is the most expensive Transformer component?</summary>

It depends on sequence length, model width and vocabulary. Attention dominates at sufficiently long lengths; FFN and vocabulary projections may dominate in other regimes.
</details>

### 48. Implementation Verification

The following are proposed verification procedures, not claims of completed tests.

| Component | Suggested test |
|---|---|
| Embeddings | Lookup correctness and dimensions |
| Position encoding | Known positions and frequency values |
| Self-attention | Compare against a small numerical reference |
| Cross-attention | Different source and target lengths |
| Attention weights | Valid rows sum to one |
| Causal mask | Future positions have zero weight |
| Padding mask | Padded Keys have zero weight; check all-masked rows |
| Multi-head attention | Reshape, transpose and concatenation correctness |
| FFN | Expansion and output dimensions |
| Layer normalization | Mean and variance before affine transformation |
| Beam search | Ranking, completed hypotheses and stopping |
| Length penalty | EOS indexing and effective length |
| Training | Overfit a tiny dataset, inspect gradients and numerical stability |

### 49. Known Limitations

- Limited dataset and only two main model configurations restrict experimental conclusions.
- Large independent vocabularies and untied weights increase storage requirements.
- Fixed sequence lengths introduce padding overhead.
- Standard dense attention scales quadratically with sequence length.
- Autoregressive decoding introduces sequential latency.
- BLEU cannot fully measure semantic correctness.

### 50. Future Improvements

#### Architecture and efficiency

- [ ] Implement target embedding/output weight tying.
- [ ] Evaluate a shared subword vocabulary.
- [ ] Compare pre-norm and post-norm architectures.
- [ ] Implement KV caching.
- [ ] Investigate memory-efficient attention.

#### Training and optimization

- [ ] Implement dynamic batch padding.
- [ ] Evaluate mixed-precision training.
- [ ] Compare Adam and AdamW.
- [ ] Investigate label smoothing.
- [ ] Conduct controlled regularization experiments.
- [ ] Evaluate additional training data.

#### Inference and evaluation

- [ ] Compare greedy decoding and beam search.
- [ ] Evaluate beam widths and length penalties.
- [ ] Measure inference latency and throughput.
- [ ] Add chrF or semantic translation metrics.

#### Verification and documentation

- [ ] Add component-level unit tests.
- [ ] Visualize actual learned attention matrices.
- [ ] Measure per-module parameter counts.
- [ ] Record complete experiment configurations and evaluation signatures.

### 51. References

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
3. [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
4. [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
5. [Johnson–Lindenstrauss Lemma](https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma)
6. [Layer Normalization](https://arxiv.org/abs/1607.06450)
7. [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144)
8. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
9. [BLEU: A Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)
10. [3Blue1Brown — Neural Networks](https://www.youtube.com/watch?v=aircAruvnKk&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
11. [SimpleTransformer README](https://github.com/Bengal1/Transformer-From-Scratch-NLP/blob/main/README.md)

---

*End of Project Notes.*
