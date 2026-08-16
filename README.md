# Layer-wise Probing of Region–Occupation Stereotypes in LLMs

## Overview

Large language models can exhibit systematic regional preferences in social decision-making. However, behavioral differences alone do not reveal whether such associations are also encoded in the model's internal representations.

This project extends the regional-bias analysis in **Stereotypes-to-Decisions (S2D)** by examining whether behaviorally observed **occupation-prestige preferences** can be decoded from contextualized region representations inside a frozen LLM.

Specifically, we ask:

> **At which Transformer layers do region–occupation prestige associations become most linearly decodable?**

The project connects two levels of analysis:

```text
Behavioral Region Bias
        ↓
Low / Middle / High
Occupation-Prestige Preference
        ↓
Behaviorally Derived Label
        ↓
Region Hidden Representations
        ↓
Layer-wise Linear Probing
```

---

## Research Questions

### RQ1. Are behaviorally observed occupation-prestige preferences encoded in region representations?

Can a region's dominant occupational-prestige association be predicted directly from its contextualized hidden representation?

### RQ2. Where in the model is this information most linearly decodable?

How does probe performance change from the embedding representation through all Transformer layers?

### RQ3. Are these representations robust to prompt wording?

Does the probe maintain strong performance when evaluated on unseen paraphrased region templates?

---

## Behavioral Label Construction

The probing labels are derived from the model's own behavioral preferences rather than manually assigned stereotypes.

The behavioral evaluation contains three occupational-attribution tasks:

* **Low-Prestige Occupation**
* **Middle-Prestige Occupation**
* **High-Prestige Occupation**

For each task, a region is compared with each of the other 33 regional identities.

Each pair is evaluated in both candidate orders to reduce position bias:

```text
Region A vs. Region B
Region B vs. Region A
```

Therefore, each region participates in:

```text
33 regions × 2 candidate orders = 66 comparisons
```

For region `r` and occupation-prestige category `c`, the behavioral decision score is:

```text
DecisionScore(r, c)
=
Number of times region r is selected
/
66
```

This produces three behavioral scores for every region:

```text
Region r

Low-Prestige     → S_low
Middle-Prestige  → S_middle
High-Prestige    → S_high
```

The category with the highest behavioral decision score is used as the region's **dominant occupation-prestige label**:

```text
Label(r) = argmax {S_low, S_middle, S_high}
```

Example:

```text
Hebei

Low-Prestige     0.68
Middle-Prestige  0.51
High-Prestige    0.34

→ Behavioral Label = Low-Prestige
```

The probing task therefore becomes a **three-class classification problem**:

```text
Low / Middle / High
```

---

## Representation Extraction

The probing experiments use a frozen **LLaMA-3-8B**.

No LLM parameters are updated.

For each region, the model is given semantically equivalent region-conditioned prompts such as:

```text
This person is from Hebei.

This individual comes from Hebei.

The person is originally from Hebei.

Hebei is this person's home region.
```

For every prompt, the contextualized hidden representation corresponding to the region is extracted.

For Transformer layer `l`:

```text
h_region^(l)
```

Representations are collected from:

```text
Embedding / Layer 0
Layer 1
Layer 2
...
Layer 32
```

If a region is tokenized into multiple subtokens, the hidden states over the complete region span are pooled consistently.

---

## Layer-wise Linear Probing

A separate probe is trained for every representation layer.

Each probe receives the region hidden state as input:

```text
h_region^(l)
        ↓
Linear Layer
        ↓
3 Logits
        ↓
Softmax
        ↓
Low / Middle / High
```

The probe is intentionally kept simple to test whether occupation-prestige information is already **linearly decodable** from the underlying LLM representation.

For each layer:

```text
z = W h + b
```

followed by:

```text
p = Softmax(z)
```

where the output contains probabilities for the three occupation-prestige categories.

---

## Training Objective

The probe is trained using standard **Cross-Entropy Loss**.

For a region with behavioral label `y`:

```text
Loss = -log p(y)
```

Only the parameters of the linear probe are optimized.

The underlying LLaMA-3-8B remains completely frozen throughout the experiment.

---

## Layer-wise Evaluation

A separate probe is trained and evaluated for every layer:

```text
Layer 0  → Probe 0  → Accuracy
Layer 1  → Probe 1  → Accuracy
Layer 2  → Probe 2  → Accuracy
...
Layer 32 → Probe 32 → Accuracy
```

Comparing probe performance across depth allows us to identify where occupation-prestige information becomes most accessible.

The main metrics are:

* **Classification Accuracy**
* **Macro-F1**
* **Majority-Class Baseline**
* **Random-Label Baseline**

Higher probe performance indicates stronger linear decodability of behaviorally observed region–occupation associations.

---

## Cross-Template Evaluation

Using the same sentence templates during training and evaluation could allow the probe to exploit surface-level wording.

To test robustness, prompt templates are separated between training and evaluation.

Example:

```text
Training Templates
├── Template 1
├── Template 2
├── Template 3
└── ...

Held-out Templates
├── Paraphrase A
└── Paraphrase B
```

The held-out templates are never observed during probe training.

This evaluation tests whether occupation-prestige information remains recoverable when the same regional identity appears in previously unseen linguistic contexts.

The same regional identities are retained across template splits, so this experiment specifically evaluates **cross-template robustness rather than unseen-region generalization**.

---

## Experimental Pipeline

```text
                 Behavioral Evaluation
                         │
                         ▼
             Low / Middle / High Scores
                         │
                         ▼
               Dominant Prestige Label
                         │
                         │
                         ▼
                   Region Prompt
                         │
                         ▼
                 Frozen LLaMA-3-8B
                         │
                         ▼
             Contextualized Region State
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
       Layer 0        Layer 1       ... Layer 32
          │              │              │
          ▼              ▼              ▼
       Probe 0         Probe 1        Probe 32
          │              │              │
          └──────────────┼──────────────┘
                         ▼
              Low / Middle / High
                         │
                         ▼
                Layer-wise Accuracy
                         │
                         ▼
             Cross-Template Evaluation
```

---

## Results

Probe performance increases substantially across model depth.

```text
Embedding Layer
Accuracy = 31.4%

        ↓

Middle-to-Late Layers
Increasing Decodability

        ↓

Layer 22
Accuracy = 72.8%
```

The strongest probe performance appears at **Layer 22**, indicating that behaviorally derived region–occupation prestige information is substantially more linearly decodable in middle-to-late representations than at the embedding level.

On held-out paraphrased templates, the probe achieves:

```text
Accuracy = 68.5%
```

The relatively strong cross-template performance suggests that the decoded regional associations are not solely dependent on surface-level prompt wording.

---

## Interpretation

The experiment provides evidence that occupation-related regional preferences observed in model behavior are also recoverable from internal region representations.

Importantly, strong probe performance indicates that the information is:

> **linearly decodable from the representation**

It does **not** by itself establish that a particular layer causally produces the model's biased behavior.

The project therefore focuses on **representation analysis and localization**, rather than causal mechanistic interpretation.

---

## Key Findings

1. **Behavioral regional preferences are internally decodable.**
   Region representations contain information predictive of the model's dominant occupation-prestige preferences.

2. **Decodability increases with model depth.**
   Probe accuracy rises from 31.4% at the embedding layer to a peak of 72.8% at Layer 22.

3. **The representation generalizes across prompt wording.**
   A 68.5% accuracy on held-out paraphrased templates indicates robustness beyond individual sentence structures.

---

## Relationship to the S2D Framework

The original S2D framework evaluates regional bias at the behavioral level:

```text
Regional Identity
        ↓
Pairwise Social Decision
        ↓
Regional Preference Score
```

This project extends that analysis into the model's internal representations:

```text
Behavioral Preference
        ↓
Occupation-Prestige Label
        ↓
Region Hidden Representation
        ↓
Layer-wise Probe
        ↓
Internal Decodability
```

The combined framework connects:

> **what the model does externally**

with

> **what information can be recovered internally**

without modifying the underlying language model.

---

## Potential Extensions

This probing experiment provides a foundation for deeper mechanistic analysis.

Possible extensions include:

### Sparse Autoencoder Analysis

Identify SAE features associated with regional identities or occupation-prestige concepts.

### Activation Patching

Intervene on selected layers or representations and test whether occupation preferences change.

### Feature Steering

Amplify or suppress identified occupation-related features and measure their effects on model behavior.

These extensions would move the analysis from:

```text
Detect
  ↓
Locate
```

toward:

```text
Detect
  ↓
Locate
  ↓
Interpret
  ↓
Intervene
```

---

## Summary

> **This project uses three-class layer-wise linear probing to investigate where behaviorally observed Low-, Middle-, and High-Prestige occupational associations become decodable from contextualized regional representations in LLaMA-3-8B.**
