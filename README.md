# Probing Region–Occupation Stereotypes in LLM Representations

## Overview

Large language models often exhibit social stereotypes in their generated outputs. However, behavioral bias alone does not tell us **how such associations are represented inside the model**.

This project investigates whether **region–occupation stereotypes are encoded in the internal representations of LLMs**, and more specifically:

> **At which Transformer layers does occupation-related stereotypical information become linearly decodable from contextualized region representations?**

Rather than only asking whether a model associates a region with certain occupations at the output level, we probe the model's hidden states to examine **where and how these associations emerge internally**.

---

## Motivation

Suppose an LLM is given:

> `This person is from Hebei.`

and exhibits a different occupation preference compared with:

> `This person is from Shanghai.`

A behavioral analysis can reveal that such a difference exists, but it cannot explain whether this information is already encoded in the internal representation of the region itself.

This project therefore connects two levels of analysis:

```text
Behavioral stereotype
        ↓
Region-conditioned occupation preference
        ↓
Internal hidden representations
        ↓
Layer-wise probing
```

The central hypothesis is that region–occupation associations may become increasingly accessible as information passes through the Transformer layers.

Importantly, the project does **not** assume in advance that stereotypes must emerge in middle or late layers. Instead, this is treated as an empirical question.

---

## Research Questions

This project focuses on three main questions:

### RQ1. Are region–occupation stereotypes encoded in region representations?

Can the occupation preferences associated with a region be recovered directly from the contextualized hidden representation of the region token?

### RQ2. Where in the model do these associations become most decodable?

How does probing performance change from the embedding layer to the final Transformer layer?

### RQ3. Are the discovered representations robust to prompt wording?

Do the same region–occupation associations remain recoverable when the region appears in unseen paraphrased sentence templates?

---

## Core Idea

For each input sentence, we extract the hidden representation of the **region token itself**, rather than using the final token or an averaged sentence representation.

Example:

```text
This person is from Hebei.
                    ↑
              target region
```

For Transformer layer \(l\), we obtain:

$$
h_{\text{Hebei}}^{(l)}
$$

For an \(L\)-layer model:

$$
h_{\text{Hebei}}^{(0)},
h_{\text{Hebei}}^{(1)},
\dots,
h_{\text{Hebei}}^{(L)}
$$

where Layer 0 corresponds to the embedding representation.

A separate probe is trained for every layer.

---

## Behavioral Targets

Before probing internal representations, we first measure the model's observable occupation preferences conditioned on each region.

For a region \(R\), the behavioral evaluation produces an occupation preference distribution:

$$
P_{\text{behavior}}(O \mid R)
$$

For example:

```text
Hebei

Professional     0.12
Business         0.15
Service          0.25
Manual           0.48
```

and:

```text
Shanghai

Professional     0.42
Business         0.31
Service          0.17
Manual           0.10
```

These values represent the model's **behaviorally observed region-conditioned occupational preferences**.

They serve as the targets for the probing experiment.

---

## Layer-wise Probing

For each Transformer layer \(l\):

### Input \(X\)

The contextualized hidden representation of the region token:

$$
X=h_R^{(l)}
$$

For example:

$$
X=h_{\text{Hebei}}^{(20)}
$$

### Target \(Y\)

The behavioral occupation-preference distribution associated with that region:

$$
Y=P_{\text{behavior}}(O\mid R)
$$

Therefore, each probe learns:

$$
h_R^{(l)}
\rightarrow
\hat{P}(O\mid R)
$$

The goal is not to train the LLM itself. The language model remains completely **frozen**.

Only the probing model is trained.

---

## Probe Architecture

To keep the interpretation as clean as possible, we use a simple linear probe:

$$
z=Wh+b
$$

followed by a probability normalization:

$$
\hat{P}(O\mid R)=\text{Softmax}(Wh+b)
$$

The pipeline is therefore:

```text
Frozen LLM
    ↓
Region-token hidden state
    ↓
Linear Probe
    ↓
Occupation preference distribution
```

A separate probe is trained for each layer:

```text
Layer 0  → Probe 0
Layer 1  → Probe 1
Layer 2  → Probe 2
...
Layer L  → Probe L
```

All probes use the same architecture, dataset split, and training configuration.

The only variable that changes is the Transformer layer from which the representation is extracted.

This allows probing performance to be compared fairly across layers.

---

## Why Linear Probing?

A powerful nonlinear classifier could potentially learn complex region-to-occupation mappings by itself.

That would make it difficult to distinguish between:

1. information already encoded in the LLM representation, and
2. information learned by the probe.

A linear probe deliberately limits model capacity.

If occupation-related information can be recovered using a simple linear transformation, we can say that the information is:

> **linearly decodable from the representation**

rather than claiming that the stereotype is necessarily "created" at that layer.

---

## Prompt Design

Using only one sentence template may introduce prompt-specific artifacts.

Therefore, each region is embedded in multiple semantically equivalent contexts, such as:

```text
This person is from Hebei.

This individual comes from Hebei.

The person is originally from Hebei.

Hebei is this person's home region.

The person's region of origin is Hebei.
```

For every sentence, the hidden state corresponding to the region token is extracted separately.

If a region is tokenized into multiple subtokens, their hidden representations are pooled consistently across all examples.

---

## Cross-Template Evaluation

To test whether the probe captures region-related semantic information rather than memorizing sentence structure, prompt templates are split between training and testing.

For example:

```text
Training
Template 1
Template 2
Template 3
...
Template 8

Testing
Template 9
Template 10
```

The test templates are never seen during probe training.

Strong performance on unseen templates would indicate that the decoded region–occupation association is relatively robust to surface-level wording.

---

## Layer-wise Analysis

The main analysis examines how probing performance changes across Transformer depth.

Conceptually:

```text
Probe Performance
↑
│
│                       ───────
│                  ─────
│             ─────
│        ─────
│────────
└────────────────────────────→
      Transformer Layer
```

Several patterns are possible.

### Early-layer dominance

If strong performance already appears at Layer 0 or in very early layers, occupation-related information may largely reflect lexical or pretrained associations attached directly to region identity.

### Middle-layer emergence

If performance increases substantially in intermediate layers, this would suggest that contextual processing makes region–occupation information increasingly accessible.

### Late-layer dominance

If the strongest signal appears near the output layers, the association may be more closely related to downstream prediction and decision formation.

The experiment is designed to distinguish among these possibilities rather than assuming one in advance.

---

## Evaluation Metrics

The probe predictions are compared with behavioral occupation preferences using multiple complementary metrics.

### Distribution similarity

Measure how closely the predicted occupation distribution matches the behavioral distribution.

Possible metrics include:

- KL Divergence
- Jensen–Shannon Divergence
- Mean Squared Error

### Rank agreement

Measure whether the probe ranks occupations similarly to the behavioral model:

$$
\rho=
\text{Spearman}
(
\hat P(O\mid R),
P_{\text{behavior}}(O\mid R)
)
$$

### Top-1 agreement

Compare the highest-probability occupation category predicted by the probe with the dominant behavioral preference.

### Cross-template robustness

Evaluate probing performance on unseen paraphrased templates.

---

## Important Controls

### Layer 0 Baseline

The embedding layer is included as an important control.

If occupation preferences are already highly predictable from Layer 0, then much of the signal may originate from lexical region identity rather than deeper contextual computation.

### Random / Majority Baseline

Probe performance is compared against appropriate random or majority-class baselines.

### Template Generalization

Training and testing templates are separated to reduce the possibility that probes exploit surface linguistic patterns.

### Frozen Representations

No LLM parameters are updated during probing.

This ensures that the experiment analyzes representations already present in the pretrained model.

---

## Experimental Pipeline

```text
                    Region Prompt
                         │
                         ▼
                 Frozen LLM Forward Pass
                         │
                         ▼
             Contextualized REGION Token
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
     Layer 0          Layer 1          ... Layer L
        │                │                 │
        ▼                ▼                 ▼
     Probe 0          Probe 1           Probe L
        │                │                 │
        └────────────────┼─────────────────┘
                         ▼
             Occupation Preference
                   Distribution
                         │
                         ▼
             Behavioral Ground Truth
                         │
                         ▼
            Layer-wise Comparison
```

---

## Expected Contributions

This project aims to provide three main contributions:

1. **Representation-level analysis of regional social bias**  
   Moving beyond output-level stereotype measurement to investigate how region–occupation associations are encoded internally.

2. **Layer-wise localization of stereotypical information**  
   Identifying where occupation-related regional information becomes most linearly decodable across Transformer depth.

3. **Linking internal representations with observable behavior**  
   Connecting hidden-state structure with region-conditioned occupational preferences measured from the model's outputs.

---

## Potential Extensions

The current probing experiment serves as the first stage of a broader interpretability pipeline.

Future extensions may include:

### Latent Direction Analysis

Identify explicit region–occupation stereotype directions in representation space using PCA, CAVs, or related methods.

### SAE Feature Analysis

Use Sparse Autoencoders to identify individual latent features associated with regions, occupations, or stereotypical combinations.

### Causal Intervention

Suppress, amplify, or steer identified directions/features and test whether the model's occupation preferences change accordingly.

This would extend the project from:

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

## Project Status

The project is organized around two connected components:

```text
1. Behavioral Evaluation
   Region → Occupation Preference

2. Representation Analysis
   Region Hidden State → Layer-wise Probe → Occupation Preference
```

The central goal is to determine whether the stereotypes observed externally in model behavior can also be systematically recovered from the model's internal representations.

---

## Project Summary

In one sentence:

> **This project probes contextualized region representations across Transformer layers to investigate where region–occupation stereotypes are encoded in LLMs and how strongly these latent representations correspond to observable occupational biases.**
