# Physically Recurrent Neural Networks ($\text{PRNN}$) for Multiscale Homogenization

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Jem/Jive](https://img.shields.io/badge/Jem%2FJive-FE%C2%B2%20Ready-2ea44f.svg)](https://github.com/jive-project)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modular, domain-driven Python library designed for multiscale material homogenization using **Physically Recurrent Neural Networks ($\text{PRNN}$)**. This framework bridges high-fidelity Representative Volume Element (RVE) simulations with efficient surrogate constitutive models, ensuring strict thermodynamic and physical consistency across both standalone PyTorch workflows and embedded C++ finite element solvers (**Jem/Jive $\text{FE}^2$**).

---

## Table of Contents

1. [Key Features](#-key-features)
2. [Multiscale Mechanics & The $\text{FE}^2$ Bottleneck](#1-multiscale-mechanics--the-fe2-bottleneck)
3. [From Black-Box Surrogates to Physically Recurrent Neural Networks](#2-from-black-box-surrogates-to-physically-recurrent-neural-networks)
4. [Mathematical Formulation of PRNN Topologies](#3-mathematical-formulation-of-prnn-topologies)
   * [3.1 Localization Layer (Encoder)](#31-localization-layer-encoder)
   * [3.2 Multi-Phase Constitutive Layer (`MaterialLayer`)](#32-multi-phase-constitutive-layer-materiallayer)
   * [3.3 Homogenization Topologies (Decoders)](#33-homogenization-topologies-decoders)
5. [Software Architecture & Directory Structure](#4-software-architecture--directory-structure)
6. [Usage Guide: Instantiating & Composing Classes](#5-usage-guide-instantiating--composing-classes)
   * [5.1 Pure-Python Constitutive Models (Single & Multi-Phase)](#51-pure-python-constitutive-models-single--multi-phase)
   * [5.2 Building `PRNNCell` and `PRNNSequence`](#52-building-prnncell-and-prnnsequence)
7. [Training Examples](#6-training-examples)
   * [6.1 Example A: Standalone Training in Pure Python (CPU/GPU)](#61-example-a-standalone-training-in-pure-python-cpugpu)
   * [6.2 Example B: Training with Native Jem/Jive C++ Materials](#62-example-b-training-with-native-jemjive-c-materials)
8. [Coupling the Trained PRNN into an $\text{FE}^2$ Simulation in Jive](#7-coupling-the-trained-prnn-into-an-fe2-simulation-in-jive)

---

## 🚀 Key Features

- **Domain-Driven & Decoupled Architecture**: Clean separation of concerns featuring abstract base classes (`interfaces.py`), factory registries (`EncoderFactory`, `DecoderFactory`), single-step physics (`PRNNCell`), and sequence/online solver orchestration (`PRNNSequence`).
- **Multi-Phase Constitutive Engine (`MaterialLayer`)**: Composite-by-default material layer supporting heterogeneous multi-phase microstructures (e.g., elastic inclusions + elastoplastic matrix) across both pure-Python vectorized models and native C++ Jem/Jive materials.
- **Physical & Thermodynamic Constraint Enforcement**:
  - *Strict Non-Negativity*: Enforced via `abs` (fast gradient flow) or `softplus` ($C^\infty$ smooth positivity) to prevent non-physical negative volume stiffness.
  - *Sparsity & Partition of Unity*: Decoupled component-wise (`SparseLayer`) and point-wise (`PointLayer`) topologies with optional weight normalization ($\sum \tilde{w}_p = 1.0$).
  - *Hill-Mandel Consistency*: Thermodynamically consistent decoder (`ConsistentDecoder`) enforcing $\boldsymbol{\sigma}_M = \sum_p \tilde{w}_p \mathbf{E}_p^T \boldsymbol{\sigma}_p$.
- **Exact Algorithmic Tangents via Implicit Differentiation**: Scalar radial-return mapping in `J2Material3DVectorized` attaches exact first-order implicit derivatives ($\frac{\partial \Delta\gamma}{\partial q_{\text{tr}}} = \frac{1}{3G + H}$), preserving quadratic Newton-Raphson convergence in Jive and exact Backpropagation Through Time (BPTT) during training.
- **Jive-Compatible Hardening Compiler**: Compiles string-based yield laws (e.g., `"90.0740 * (1. - exp(-113.0268 * x)) + 444.1184"`) into vectorized PyTorch bytecode once at initialization, deriving $H(\bar{\varepsilon}^p)$ automatically via `torch.autograd.grad`.
- **Advanced Training Control & Specialized Losses**: Built-in early stopping, gradient clipping (preventing exploding gradients in recurrent unrolling), CPU/GPU device-agnostic execution, and regularized relative error metrics (`RelativeError`, `RobustRelativeError`) for near-zero unloading paths.
- **Self-Describing Checkpoints & Jem/Jive $\text{FE}^2$ Ready**: Serializes architectural metadata (`config`) alongside trained weights (`.pth`) with JIT-scripted neural layers and full `evaluate` / `commit` / `cancel` / `observe` / `reset` lifecycle callbacks.

---

## 1. Multiscale Mechanics & The $\text{FE}^2$ Bottleneck

In heterogeneous materials (such as fiber-reinforced composites, polycrystals, and porous metals), macroscopic mechanical behavior emerges from complex microstructural interactions—including local yielding, phase contrast, and path-dependent internal variable evolution.

In a classical **Finite Element Squared ($\text{FE}^2$)** scheme:

1. At every macroscopic Gauss integration point $\mathbf{x}_M$, the macro-scale solver passes a macroscopic strain increment $\boldsymbol{\varepsilon}_M$ to a **Representative Volume Element (RVE)** boundary value problem.
2. The RVE solves a full micro-scale finite element equilibrium problem under periodic boundary conditions, integrating path-dependent constitutive laws $\boldsymbol{\sigma}_m(\boldsymbol{\varepsilon}_m, \boldsymbol{\alpha}_m)$ across thousands of micro-Gauss points.
3. The homogenized macroscopic Cauchy stress and consistent algorithmic tangent are computed via volume averaging over the RVE domain $\Omega_m$:

$$
\boldsymbol{\sigma}_M = \frac{1}{\vert\Omega_m\vert} \int_{\Omega_m} \boldsymbol{\sigma}_m \, \mathrm{d}\Omega, \qquad \mathbb{C}_M = \frac{\partial \boldsymbol{\sigma}_M}{\partial \boldsymbol{\varepsilon}_M}
$$

While $\text{FE}^2$ is exact, solving a nested nonlinear FE problem at every macroscopic integration point and Newton-Raphson iteration incurs prohibitive computational costs.

---

## 2. From Black-Box Surrogates to Physically Recurrent Neural Networks

Standard data-driven surrogates attempt to replace the RVE directly using purely statistical architectures:

* **Feed-Forward Neural Networks (FFNN):** Map $\boldsymbol{\varepsilon}_M \mapsto \boldsymbol{\sigma}_M$ instantaneously; incapable of capturing loading/unloading hysteresis or plastic path dependence.
* **Recurrent Neural Networks (GRU / LSTM):** Capture history through abstract hidden states $\mathbf{h}_t$, but require massive datasets, struggle to extrapolate outside trained loading paths, and often violate thermodynamic dissipation inequalities.

**Physically Recurrent Neural Networks ($\text{PRNN}$)** (Maia et al., 2023) resolve this by embedding **real physical constitutive models** inside the hidden layer of the network:

* Instead of abstract latent neurons, the latent space consists of $N_p$ **fictitious material points** ($p = 1, \dots, N_p$).
* History dependence is not learned statistically—it is **computed exactly** by classical constitutive return-mapping algorithms (e.g., $J_2$ von Mises plasticity) carrying real internal state variables ($\boldsymbol{\varepsilon}^p_p, \bar{\varepsilon}^p_p$).
* The neural network learns only the **scale-transition operators** (kinematic localization and static homogenization), achieving high accuracy with very few parameters and guaranteed thermodynamic consistency.

---

## 3. Mathematical Formulation of PRNN Topologies

In 3D Voigt notation, macroscopic and microscopic strain/stress vectors live in $\mathbb{R}^6$ following the Jive ordering convention:

$$
\boldsymbol{\varepsilon} = \begin{bmatrix} \varepsilon_{11} & \varepsilon_{22} & \varepsilon_{33} & \gamma_{12} & \gamma_{23} & \gamma_{13} \end{bmatrix}^T, \qquad \boldsymbol{\sigma} = \begin{bmatrix} \sigma_{11} & \sigma_{22} & \sigma_{33} & \tau_{12} & \tau_{23} & \tau_{13} \end{bmatrix}^T
$$

A single constitutive time step $t$ inside `PRNNCell` executes three sequential stages:

### 3.1 Localization Layer (Encoder)

Maps the macroscopic strain $\boldsymbol{\varepsilon}_M \in \mathbb{R}^{d}$ ($d=6$ in 3D, $d=3$ in 2D) to local strains $\boldsymbol{\varepsilon}_p \in \mathbb{R}^{d}$ at each fictitious point $p \in \{1, \dots, N_p\}$:

1. **`LinearEncoder` (`encoder_type="linear"`):**
   Unconstrained linear projection via weight matrix $\mathbf{W}_{\text{enc}} \in \mathbb{R}^{(N_p d) \times d}$:

   $$
   \begin{bmatrix} \boldsymbol{\varepsilon}_1 \\ \vdots \\ \boldsymbol{\varepsilon}_{N_p} \end{bmatrix} = \mathbf{W}_{\text{enc}} \, \boldsymbol{\varepsilon}_M
   $$

2. **`ConsistentEncoder` (`encoder_type="consistent"` or `"tc"`):**
   Stores explicit per-point strain concentration tensors $\mathbf{E}_p \in \mathbb{R}^{d \times d}$ initialized around the identity tensor $\mathbf{I}_d$:

   $$
   \boldsymbol{\varepsilon}_p = \mathbf{E}_p \, \boldsymbol{\varepsilon}_M, \qquad p = 1, \dots, N_p
   $$

### 3.2 Multi-Phase Constitutive Layer (`MaterialLayer`)

Evaluates the exact path-dependent constitutive operator $\mathcal{M}_p$ at every fictitious point $p$, advancing internal history variables $\boldsymbol{\alpha}_{p, t-1} \to \boldsymbol{\alpha}_{p, t}$:

$$
\boldsymbol{\sigma}_{p, t} = \mathcal{M}_p\!\left(\boldsymbol{\varepsilon}_{p, t}; \, \boldsymbol{\alpha}_{p, t-1}\right)
$$

`MaterialLayer` is **multi-phase by default**: the $N_p$ material points can be partitioned across distinct material phases (e.g., $N_1$ elastic inclusion points + $N_2$ elastoplastic matrix points, with $N_1 + N_2 = N_p$).

### 3.3 Homogenization Topologies (Decoders)

Aggregates the local Cauchy stresses $\{\boldsymbol{\sigma}_1, \dots, \boldsymbol{\sigma}_{N_p}\}$ back into the macroscopic stress $\boldsymbol{\sigma}_M \in \mathbb{R}^{d}$. All decoders enforce non-negative weights via $\phi(\cdot) = \vert\cdot\vert$ (`abs`) or $\phi(\cdot) = \ln(1 + e^{(\cdot)})$ (`softplus`), with optional partition-of-unity normalization (`normalize_weights=True`):

#### A. Dense Homogenization (`DenseLayer` / `decoder_type="dense"`)

Full linear combination across all components and material points using $\tilde{\mathbf{W}}_{\text{dec}} \in \mathbb{R}^{d \times (N_p d)}$:

$$
\boldsymbol{\sigma}_M = \sum_{p=1}^{N_p} \tilde{\mathbf{W}}^{(p)} \boldsymbol{\sigma}_p, \qquad \tilde{W}_{ij} = \frac{\phi(W_{ij})}{\sum_{k=1}^{N_p d} \phi(W_{ik})} \quad (\text{if normalized})
$$

#### B. Component-Wise Sparse Homogenization (`SparseLayer` / `decoder_type="sparse"`)

Eliminates unphysical cross-coupling between normal and shear components. Each macroscopic stress component $i \in \{1, \dots, d\}$ depends strictly on the $i$-th stress component of each material point via $\mathbf{W} \in \mathbb{R}^{d \times N_p}$:

$$
\sigma_{M, i} = \sum_{p=1}^{N_p} \tilde{w}_{i, p} \, \sigma_{p, i}, \qquad \tilde{w}_{i, p} = \frac{\phi(W_{i, p})}{\sum_{q=1}^{N_p} \phi(W_{i, q})} \quad (\text{if normalized})
$$

In matrix form for a single point $p$, the homogenization block is strictly diagonal:

$$
\mathbf{D}_p = \operatorname{diag}\!\left(\tilde{w}_{1,p}, \, \tilde{w}_{2,p}, \, \dots, \, \tilde{w}_{d,p}\right)
$$

#### C. Point-Wise Scalar Homogenization (`PointLayer` / `decoder_type="point"`)

Assigns a single scalar weight $\tilde{w}_p$ (analogous to an RVE quadrature volume fraction) to all stress components of material point $p$, parameterized by $\mathbf{w} \in \mathbb{R}^{N_p \times 1}$:

$$
\boldsymbol{\sigma}_M = \sum_{p=1}^{N_p} \tilde{w}_p \, \boldsymbol{\sigma}_p, \qquad \tilde{w}_p = \frac{\phi(w_p)}{\sum_{q=1}^{N_p} \phi(w_q)} \quad (\text{if normalized})
$$

In matrix form, $\mathbf{D}_p = \tilde{w}_p \mathbf{I}_d$.

#### D. Thermodynamically Consistent Hill-Mandel Homogenization (`ConsistentDecoder` / `decoder_type="consistent"` or `"tc"`)

Enforces the **Hill-Mandel macro-homogeneity condition** ($\boldsymbol{\sigma}_M : \delta\boldsymbol{\varepsilon}_M = \sum_{p=1}^{N_p} \tilde{w}_p \, \boldsymbol{\sigma}_p : \delta\boldsymbol{\varepsilon}_p$) by coupling the decoder weights directly to the transpose of the `ConsistentEncoder` concentration tensors $\mathbf{E}_p^T$:

$$
\boldsymbol{\sigma}_M = \sum_{p=1}^{N_p} \tilde{w}_p \, \mathbf{E}_p^T \boldsymbol{\sigma}_p, \qquad \tilde{w}_p = \frac{\phi(w_p)}{\sum_{q=1}^{N_p} \phi(w_q)}, \quad \tilde{w}_p > 0, \quad \sum_{p=1}^{N_p} \tilde{w}_p = 1
$$

Because $\delta\boldsymbol{\varepsilon}_p = \mathbf{E}_p \delta\boldsymbol{\varepsilon}_M$, virtual work equivalence holds identically for arbitrary nonlinear constitutive laws inside the material points.

---

## 4. Software Architecture & Directory Structure

```text
prnn_project/
├── config.py                  # Dataclass definitions (MaterialPhaseConfig, SimulationConfig)
├── main.py                    # Parametric & parallel training benchmark runner
├── evaluate.py                # Standalone checkpoint evaluation & metric computation
├── data/
│   └── GP_loading.out         # Stress-strain sequence dataset [xx, yy, zz, xy, yz, xz]
│
└── prnn/                      # Core PRNN package (shared by Python training & Jem/Jive C++)
    ├── __init__.py            # Public API exports (GUI-free for headless HPC/Jive execution)
    ├── interfaces.py          # Abstract Base Classes: ConstitutiveModel, Encoder, Decoder, PRNN
    ├── layers.py              # Encoders, unified Decoders, EncoderFactory & DecoderFactory
    ├── constitutive.py        # Pure-Python vectorized Elastic3D & J2Material3D + implicit diff
    ├── material.py            # Multi-phase MaterialLayer & MaterialLayerContext (Python + Jive)
    ├── prnn.py                # PRNNCell (single step) & PRNNSequence (BPTT + Jive lifecycle)
    ├── checkpoint.py          # Self-describing .pth loader (`load_model`) for Jive C++ driver
    ├── runtime.py             # Autograd tangent & trial evaluation bridge for Jem/Jive
    ├── utils.py               # Dataset, Normalizer, Losses, Trainer, algebraic weight inspector
    └── visualize.py           # STIX publication-ready 6-panel stress-strain & convergence plots
```

---

## 5. Usage Guide: Instantiating & Composing Classes

### 5.1 Pure-Python Constitutive Models (Single & Multi-Phase)

```python
import torch
from prnn import Elastic3DVectorized, J2Material3DVectorized

# 1. Single-phase elastoplastic material using a Jive-compatible yield string
j2_matrix = J2Material3DVectorized(
    young_modulus=79500.0,
    poisson_ratio=0.33,
    yield_expr="90.0740 * (1. - exp(-113.0268 * x)) + 444.1184",
    dtype=torch.float64,
)

# 2. Multi-phase composite specification: (material_instance, num_points)
elastic_fiber = Elastic3DVectorized(
    young_modulus=400000.0,
    poisson_ratio=0.20,
    dtype=torch.float64,
)

composite_phases = [
    (elastic_fiber, 2),  # 2 fictitious points representing stiff elastic fibers
    (j2_matrix, 3),      # 3 fictitious points representing ductile J2 matrix
]
```

### 5.2 Building `PRNNCell` and `PRNNSequence`

```python
from prnn import PRNNCell, PRNNSequence

# Option A: Thermodynamically Consistent (Hill-Mandel) PRNN
cell_tc = PRNNCell(
    dim=3,
    num_material_points=5,
    materials=composite_phases,      # Or pass `j2_matrix` directly for single-phase
    encoder_type="consistent",
    decoder_type="consistent",
    normalize_weights=True,
    dtype=torch.float64,
)
model_tc = PRNNSequence(cell=cell_tc)

# Option B: Component-wise Sparse Normalized PRNN
cell_sparse = PRNNCell(
    dim=3,
    num_material_points=5,
    materials=j2_matrix,
    encoder_type="linear",
    decoder_type="sparse",
    normalize_weights=True,
    dtype=torch.float64,
)
model_sparse = PRNNSequence(cell=cell_sparse)

# Option C: Point-wise Homogenization PRNN
cell_point = PRNNCell(
    dim=3,
    num_material_points=5,
    materials=j2_matrix,
    encoder_type="linear",
    decoder_type="point",
    normalize_weights=False,
    dtype=torch.float64,
)
model_point = PRNNSequence(cell=cell_point)
```

---

## 6. Training Examples

### 6.1 Example A: Standalone Training in Pure Python (CPU/GPU)

This workflow runs completely independent of Jem/Jive and exports a self-describing `.pth` checkpoint ready for both standalone evaluation and later $\text{FE}^2$ deployment in Jive:

```python
import torch
from torch.utils.data import DataLoader, Subset
from prnn import (
    J2Material3DVectorized,
    PRNNCell,
    PRNNSequence,
    StressStrainDataset,
    Trainer,
    inspect_human_readable_weights,
)

# 1. Enforce float64 precision (mandatory for Jive compatibility)
torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load stress-strain trajectories [xx, yy, zz, xy, yz, xz]
dataset = StressStrainDataset(
    filename="data/GP_loading.out",
    features=[0, 1, 2, 3, 4, 5],
    targets=[6, 7, 8, 9, 10, 11],
    seq_length=61,
    normalize_features=False,
    dtype=torch.float64,
)

train_loader = DataLoader(Subset(dataset, range(0, 100)), batch_size=10, shuffle=True)
val_loader = DataLoader(Subset(dataset, range(100, 250)), batch_size=25, shuffle=False)

# 3. Instantiate constitutive physics & PRNN architecture
j2_mat = J2Material3DVectorized(
    young_modulus=79500.0,
    poisson_ratio=0.33,
    yield_expr="90.0740 * (1. - exp(-113.0268 * x)) + 444.1184",
    device=device,
    dtype=torch.float64,
)

cell = PRNNCell(
    dim=3,
    num_material_points=5,
    materials=j2_mat,
    encoder_type="consistent",
    decoder_type="consistent",
    normalize_weights=True,
    device=device,
    dtype=torch.float64,
)
model = PRNNSequence(cell).to(device)

# 4. Train with BPTT and save self-describing Jive checkpoint
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
trainer = Trainer(model, optimizer=optimizer)
trainer.train(train_loader, val_loader, epochs=5000, patience=500, verbose=True)
trainer.save("trained_models/prnn_pts5_tc.pth")

# 5. Inspect learned localization tensors E^(k) and volume weights w_k
inspect_human_readable_weights(model.cell)
```

### 6.2 Example B: Training with Native Jem/Jive C++ Materials

When training directly against Jive's compiled C++ constitutive models (`_fe2_material`), `device` **must** be `torch.device("cpu")` and `dtype` **must** be `torch.float64`:

```python
import torch
from torch.utils.data import DataLoader, Subset
from _fe2_material import MaterialFactory
from prnn import PRNNCell, PRNNSequence, StressStrainDataset, Trainer

torch.set_default_dtype(torch.float64)
device = torch.device("cpu")

# Define native Jive constitutive block
JIVE_J2_CONFIG = """
type = "J2";
young = 79500.0;
poisson = 0.33;
yield = "90.0740 * (1. - exp(-113.0268 * x)) + 444.1184";
"""

jive_factory = MaterialFactory(JIVE_J2_CONFIG)

# Multi-phase C++ materials are also supported via [(factory_1, 2), (factory_2, 3)]
cell = PRNNCell(
    dim=3,
    num_material_points=5,
    materials=jive_factory,
    encoder_type="linear",
    decoder_type="sparse",
    normalize_weights=True,
    device=device,
    dtype=torch.float64,
)
model = PRNNSequence(cell)

dataset = StressStrainDataset(
    filename="data/GP_loading.out",
    features=list(range(6)),
    targets=list(range(6, 12)),
    seq_length=61,
    dtype=torch.float64,
)
train_loader = DataLoader(Subset(dataset, range(0, 100)), batch_size=10, shuffle=True)
val_loader = DataLoader(Subset(dataset, range(100, 250)), batch_size=25, shuffle=False)

trainer = Trainer(model, optimizer=torch.optim.Adam(model.parameters(), lr=1e-3))
trainer.train(train_loader, val_loader, epochs=5000, patience=500)
trainer.save("trained_models/prnn_pts5_sparse_jive.pth")
```

---

## 7. Coupling the Trained PRNN into an $\text{FE}^2$ Simulation in Jive

Once a `.pth` checkpoint has been generated (either via pure-Python training in **Example A** or C++ training in **Example B**), it can be embedded directly into a macro-scale Jive finite element simulation as a constitutive surrogate replacing the RVE.

### Step 1: Verify Checkpoint Compatibility

You can verify that Jive's loader deserializes the checkpoint properly before launching the FE simulation:

```python
from _fe2_material import MaterialFactory
from prnn.checkpoint import load_model

jive_factory = MaterialFactory("""
type = "J2";
young = 79500.0;
poisson = 0.33;
yield = "90.0740 * (1. - exp(-113.0268 * x)) + 444.1184";
""")

# Automatically reads 'config' from the .pth file, reconstructs the exact
# encoder/decoder topology, loads best validation weights, and JIT-scripts layers
surrogate = load_model("trained_models/prnn_pts5_tc.pth", jive_factory)
```

### Step 2: How the C++ Jive Driver Interacts with `PRNNSequence`

During the macroscopic Newton-Raphson loop in Jive, the embedded Python bridge (`prnn/runtime.py`) drives `PRNNSequence` through five lifecycle callbacks:

1. **Trial Step (`evaluate` & `evaluate_with_tangent`):**
   At each macroscopic Newton iteration $k$, Jive passes the batch of macroscopic Gauss-point strains $\boldsymbol{\varepsilon}_M^{(k)} \in \mathbb{R}^{N_{\text{gp}} \times 6}$ to `runtime.evaluate_with_tangent(model, strain)`:
   * `model.evaluate(strain)` initializes the `MaterialLayerContext` at $t=0$ and computes trial stresses without committing internal plastic variables.
   * `torch.autograd.grad` differentiates the homogenized macroscopic stress through the decoder, exact implicit return-mapping tangent, and encoder to return the exact consistent macroscopic tangent stiffness $\mathbb{C}_M^{(k)} = \frac{\partial \boldsymbol{\sigma}_M^{(k)}}{\partial \boldsymbol{\varepsilon}_M^{(k)}} \in \mathbb{R}^{N_{\text{gp}} \times 6 \times 6}$.
2. **Load-Step Convergence (`commit`):**
   Once the macroscopic residual norm falls below tolerance, Jive invokes `model.commit()`, permanently advancing internal plastic strains ($\boldsymbol{\varepsilon}^p_n \leftarrow \boldsymbol{\varepsilon}^{p,\text{trial}}_{n+1}$) across all fictitious material points.
3. **Step Rejection / Cutback (`cancel`):**
   If Newton-Raphson fails to converge and Jive reduces the time increment $\Delta t$, `model.cancel()` discards the trial internal variables and restores the last converged state.
4. **Post-Processing Output (`observe`):**
   When Jive writes stresses/strains to output files mid-step, `model.observe(strain)` evaluates the stress field and restores any active Newton trial state without corrupting convergence.
5. **New Simulation (`reset`):**
   `model.reset()` clears the online material context when restarting a boundary value problem.

### Step 3: Configure the Jive `.pro` Input File

In your macroscopic Jive simulation input file (e.g., `macro_fe2.pro`), configure the `PRNN` material model to point to the `prnn.checkpoint` module and your trained `.pth` weights:

```pro
model =
{
  type = "Solid";
  elements = "all";

  material =
  {
    type    = "PRNN";
    module  = "prnn.checkpoint";
    func    = "load_model";
    weights = "trained_models/prnn_pts5_tc.pth";

    // Material definition passed as `material_factory` to `load_model(weights, material_factory)`
    baseMaterial =
    {
      type    = "J2";
      young   = 79500.0;
      poisson = 0.33;
      yield   = "90.0740 * (1. - exp(-113.0268 * x)) + 444.1184";
    };
  };
};
```

### Step 4: Run the $\text{FE}^2$ Simulation

Ensure the project root is in `PYTHONPATH` so Jive's embedded Python interpreter can import `prnn`, then launch your Jive executable:

```bash
export PYTHONPATH="/path/to/your/project_root:${PYTHONPATH}"
./jive-opt macro_fe2.pro
```