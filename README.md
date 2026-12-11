# Neural-Network Training and the Role of Initialization

Final project for Mathematics of Machine Learning (Fall 2026), Project 15.

**Central question:** Why can identical networks trained on the same data produce different results?

## Overview

This project studies a one-hidden-layer neural network trained by deterministic full-batch gradient descent on a nonlinear classification task (XOR). Everything is written from scratch in NumPy. The project:

1. derives the network's gradients by hand and verifies them against finite differences,
2. explains why a linear model cannot solve XOR while a network with a hidden layer can, and compares the network with logistic regression,
3. proves that identical initial weights keep all hidden units identical for the whole of training (a consequence of permutation symmetry), derives how a symmetric network trains, and shows that the symmetric configuration is a saddle whose linearization predicts how fast a small asymmetry grows; all of this is checked numerically,
4. measures how much the random initialization alone changes the outcome, as a function of width, initialization scale, and learning rate.

Because the data and the optimizer are fully deterministic, the initial weights are the only source of randomness in any run.

### Main findings

- **Identical initialization wastes the hidden layer.** Identical hidden units stay identical under gradient descent (proved by induction, and more generally from permutation symmetry), so the network acts as one hidden unit with a straight decision boundary. Over 200 seeds per width, identical initialization solves 0 of 800 runs within 5000 steps and never exceeds 74% test accuracy. Most runs stall on the one-unit plateau at loss about 0.52 (seed 0: 71.5% test accuracy); the rest are still at the starting loss $\ln 2$ after 5000 steps.
- **A network solves XOR; a linear model cannot.** With random initialization a five-unit network reaches 97.5% test accuracy (the best achievable is about 98.8%). Logistic regression stays at chance (48.5%) and at the guessing loss $\ln 2$.
- **Tiny perturbations break the symmetry, slowly, and the linear theory predicts how slowly.** The plateau lasts about 300 steps when the identical start is perturbed by $\varepsilon = 10^{-1}$ and over 11,000 steps at $\varepsilon = 10^{-12}$. The symmetric configuration is a saddle, and linearizing about it predicts the escape step to within 11% for every $\varepsilon$ from $10^{-3}$ to $10^{-11}$. Floating-point rounding can act as such a perturbation. At $k = 5$ it breaks the symmetry in 82 of 200 identical runs within 40,000 steps (31 solve XOR), while at $k = 2, 3, 10$ the units stay bitwise identical.
- **Width makes the outcome reliable.** Over 200 seeds per width, 60.5% of two-unit networks solve the task, 94.5% of three-unit networks, and 100% of five- and ten-unit networks.
- **Initialization scale trades speed for reliability.** Larger initial weights shorten the plateau but lower the success rate (for $k = 3$: 100% of seeds at scale $\le 0.3$, 55% at scale 5).

## Contents

1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [Mathematics](#mathematics)
4. [Stages of development and how to run them](#stages-of-development-and-how-to-run-them)
5. [Results](#results)
6. [Troubleshooting](#troubleshooting)
7. [References](#references)

## Quick start

Requires Python 3.10 or newer (developed on 3.13) and `make`. Run everything from the repository root.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
make install                       # or: pip install -r requirements.txt

# 3. Run the tests (takes a few seconds). Do this before anything else.
make test

# 4. Run every experiment, in order (roughly 10 to 12 minutes in total)
make all
```

`make all` runs the tests first, then the six experiments in order. To run one experiment at a time, use the commands in [Stages of development](#stages-of-development-and-how-to-run-them). `make help` lists every target.

## Repository layout

```
math4377-final-project/
├── README.md
├── Makefile
├── requirements.txt
├── .gitignore
├── src/                          reusable code
│   ├── __init__.py               empty; marks src as a package
│   ├── data.py                   noisy XOR dataset and train/val/test split
│   ├── model.py                  init, forward pass, loss, accuracy
│   ├── gradients.py              analytic backpropagation
│   ├── gradcheck.py              finite-difference gradient check
│   ├── train.py                  full-batch gradient descent loop
│   ├── baseline.py               logistic regression
│   ├── inits.py                  random, identical, near-symmetric inits; symmetry gap
│   ├── linearize.py              linearized symmetry breaking: instability matrix M
│   └── sweeps.py                 run many seeds / settings, CSV output, Wilson intervals
├── tests/                        automated correctness checks
│   ├── test_data.py
│   ├── test_shapes.py
│   ├── test_gradcheck.py
│   ├── test_train.py
│   ├── test_symmetry.py
│   ├── test_linearize.py
│   └── test_sweeps.py
├── experiments/                  one script per question
│   ├── 01_gradient_check.py
│   ├── 02_baseline.py
│   ├── 03_symmetry.py
│   ├── 04_seed_sweep.py
│   ├── 05_param_sweeps.py
│   └── 06_linearization.py
└── results/                      generated by the experiments
    ├── figures/
    └── tables/
```

## Mathematics

### 1. Model

For an input $x \in \mathbb{R}^2$ with label $y \in 0, 1$, and $k$ hidden units:

$$
a = W_1 x + b_1, \qquad h = \tanh(a), \qquad z = w_2^\top h + b_2, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

where $W_1 \in \mathbb{R}^{k \times 2}$, $b_1 \in \mathbb{R}^{k}$, $w_2 \in \mathbb{R}^{k}$, and $b_2 \in \mathbb{R}$. The output $p$ is read as $P(y = 1 \mid x)$.

The loss on one example is the cross-entropy

$$
L = -\left[\, y \log p + (1 - y) \log (1 - p) \,\right],
$$

and the training loss is the average of $L$ over the training set. Training uses deterministic full-batch gradient descent, $\theta \leftarrow \theta - \eta \nabla_\theta L$, on $\theta = (W_1, b_1, w_2, b_2)$.

### 2. Gradients

Working backward from the loss with the chain rule.

**Loss to logit.** 

We have $\frac{\partial L}{\partial p} = \frac{p - y}{p(1 - p)}$ and $\frac{\partial p}{\partial z} = p(1 - p)$, so the factors cancel:

$$
\frac{\partial L}{\partial z} = p - y.
$$

**Output layer**

$$
\frac{\partial L}{\partial w_2} = (p - y)\, h, \qquad \frac{\partial L}{\partial b_2} = p - y.
$$

**Hidden layer** 

Since $\frac{\partial L}{\partial h} = (p - y) w_2$ and $\tanh'(a) = 1 - h^2$, define the gradient at the pre-activation as

$$
\delta = \frac{\partial L}{\partial a} = (p - y)\; w_2 \odot (1 - h^2),
$$

where $\odot$ is elementwise multiplication.

**First layer**

Since $a = W_1 x + b_1$:

$$
\frac{\partial L}{\partial W_1} = \delta\, x^\top \;(k \times 2), \qquad \frac{\partial L}{\partial b_1} = \delta.
$$

The shapes serve as a check: $\delta$ is $k \times 1$ and $x^\top$ is $1 \times 2$, so their outer product has the same shape as $W_1$.

### 3. Identical initialization keeps hidden units identical

**Claim.** If every hidden unit starts with identical parameters, then under deterministic full-batch gradient descent they remain identical at every step. The network then behaves as if it had a single hidden unit.

**Setup.** "Identical" means every row of $W_1$ equals some $r^\top$, every entry of $b_1$ equals some $c$, and every entry of $w_2$ equals some $v$.

**Proof (induction on the step $t$).**

*Base case.* At $t = 0$, the units are identical by assumption.

*Inductive step.* Assume the units are identical at step $t$.

1. Every unit has the same pre-activation $a_i = r^\top x + c$, so every $h_i$ is the same.
2. The gradient on $w_2$ is $(p - y) h$, so every entry is the same, and the update to $w_2$ is uniform.
3. $\delta_i = (p - y) v_i (1 - h_i^2)$. Here $v_i$, $h_i$, and $p$ are the same for every $i$, so every $\delta_i$ is the same.
4. The gradient on row $i$ of $W_1$ is $\delta_i x^\top$, so every row receives the same update, and the same holds for $b_1$.
5. After the update, the parameters are still identical across units. $\blacksquare$

The argument extends to the full dataset because the loss is a sum of per-example terms, each of which preserves the symmetry.

**Where the assumptions matter.** The proof needs the update to be deterministic and to use the full batch. Random initialization breaks the symmetry at $t = 0$, and minibatch noise or dropout would break it during training.

**Consequence.** With $k$ identical units, the network computes $z = \left(\sum_i v_i\right) \tanh(r^\top x + c) + b_2$, which is one effective hidden unit.

**Floating-point caveat.** The proof is exact in real arithmetic. In floating point, rounding error can act as a perturbation of size about $10^{-16}$. The symmetric point is unstable (3.3 below), so such a perturbation grows, slowly (see [Stage 4](#stage-4-symmetry-experiment)). Whether the units round differently at all depends on how NumPy orders the arithmetic for each unit: in our runs this happens for $k = 5$ but not for $k \in \{2, 3, 10\}$.

### 3.1 The general reason: permutation symmetry

Let a permutation matrix $P$ reorder the hidden units, $P\theta = (PW_1, Pb_1, Pw_2, b_2)$. The logit is unchanged, $z(P\theta) = (Pw_2)^\top P h + b_2 = z(\theta)$, so $\ell(P\theta) = \ell(\theta)$. Differentiating gives $\nabla \ell(P\theta) = P\, \nabla \ell(\theta)$, so one gradient step $\Phi(\theta) = \theta - \eta \nabla\ell(\theta)$ commutes with $P$. If $P\theta_t = \theta_t$, then $P\theta_{t+1} = \Phi(P\theta_t) = \theta_{t+1}$.

Consequences: any symmetry of the start is kept forever. All units equal gives the theorem above, and **any two units that start equal stay equal**, whatever the other units do (tested in `tests/test_linearize.py`).

### 3.2 How a symmetric network trains

With shared parameters $(r, c, v, b_2)$ and $u = kv$, gradient descent with step $\eta$ on the $k$-unit network is exactly gradient descent on the one-unit network $z = u \tanh(r^\top x + c) + b_2$, with step $\eta / k$ on $(r, c)$, step $\eta k$ on $u$, and step $\eta$ on $b_2$. The reason is that each unit's first-layer gradient carries a factor $v = u/k$, while the output-weight gradient is the same as for $u$. So the width does not change what a symmetric network can represent, but it does change how it trains. This is why identical-init outcomes after a fixed number of steps depend on $k$.

### 3.3 Linearized symmetry breaking

Collect unit $i$'s parameters as $\phi_i = (r_i, c_i, v_i) \in \mathbb{R}^4$ and write its contribution to the logit as $\psi(\phi; x) = v \tanh(r^\top x + c)$. Perturb a symmetric point: $\phi_i = \phi + d_i$ with $\sum_i d_i = 0$. To first order the logits do not change, because the deviations cancel in the sum. One gradient step then maps

$$
d_i \;\mapsto\; (I - \eta M)\, d_i, \qquad M = \frac{1}{n} \sum_j (p_j - y_j)\, \nabla^2_\phi \psi(\phi; x_j),
$$

while the mean follows the symmetric trajectory. The $(v, v)$ entry of $\nabla^2_\phi \psi$ is $0$, because $\psi$ is linear in $v$. A symmetric matrix with a zero diagonal entry and a nonzero entry elsewhere in that row is indefinite, so $M$ has a negative eigenvalue whenever the symmetric network's hidden-layer gradient is nonzero. **The symmetric point is a saddle while the hidden layer is still learning.** A perturbation of size $\varepsilon$ grows as $\varepsilon A(t)$, with $A(t) = \|(I - \eta M_{t-1}) \cdots (I - \eta M_0)\, \xi\|$, and the units separate once $\varepsilon A(t) \approx 1$. If $M$ were constant with smallest eigenvalue $-\mu$, the escape time would be $\log(1/\varepsilon) / \log(1 + \eta\mu)$. `src/linearize.py` computes $M$, and experiment 06 checks the prediction.

### 4. Why a linear model cannot solve XOR

XOR assigns the labels $(0,0) \mapsto 0$, $(1,1) \mapsto 0$, $(0,1) \mapsto 1$, $(1,0) \mapsto 1$.

A linear classifier predicts $1$ on one side of a line and $0$ on the other. Suppose such a half-plane contains both class-1 points. Because half-planes are convex, it also contains their midpoint $(\tfrac12, \tfrac12)$. But the two class-0 points have the same midpoint, so the half-plane cannot exclude both of them. No line separates the classes.

This applies to logistic regression, whose decision boundary is a line, and to a network whose hidden units are all identical. With one effective hidden unit, $p = \sigma(\alpha \tanh(r^\top x + c) + b_2)$. The decision boundary is where $z = 0$, which reduces to $r^\top x = \text{const}$, again a straight line. A network with at least two distinct hidden units can separate XOR.

### 5. Worked calculations

These are the calculations behind the code and the numbers in the results.

**5.1 Batch gradients (what** `src/gradients.py` **computes)**

For $n$ training examples stacked as $X \in \mathbb{R}^{n \times 2}$, with the loss averaged over examples, each per-example gradient carries a factor $1/n$. Write $dz = (p - y)/n \in \mathbb{R}^{n}$ and $\Delta \in \mathbb{R}^{n \times k}$ for the matrix whose rows are $\delta^\top$. Then

$$
\frac{\partial L}{\partial w_2} = H^\top dz, \qquad
\frac{\partial L}{\partial b_2} = \textstyle\sum_i dz_i, \qquad
\Delta = (dz\, w_2^\top) \odot (1 - H^{\odot 2}), \qquad
\frac{\partial L}{\partial W_1} = \Delta^\top X, \qquad
\frac{\partial L}{\partial b_1} = \textstyle\sum_i \Delta_{i,:},
$$

where $H \in \mathbb{R}^{n \times k}$ stacks the hidden activations $h^\top$. Shape check: $\Delta^\top X$ is $(k \times n)(n \times 2) = k \times 2$, the shape of $W_1$.

**5.2 Numerically stable loss (what** `src/model.py` **computes)**

Using $\log \sigma(z) = -\log(1 + e^{-z})$, $\log(1 - \sigma(z)) = -\log(1 + e^{z})$, and $\log(1 + e^{-z}) = \log(1 + e^{z}) - z$:

$$
L = y \log(1 + e^{-z}) + (1 - y) \log(1 + e^{z}) = \log(1 + e^{z}) - y z .
$$

The right-hand side is evaluated with `np.logaddexp(0, z)`, which does not overflow for large $|z|$.

**5.3 All-zero initialization**

If every parameter is $0$, then $h = \tanh(0) = 0$, $p = \tfrac12$, and $w_2 = 0$. Hence $\delta = (p - y) w_2 \odot (1 - h^2) = 0$, so $\partial L / \partial W_1 = 0$ and $\partial L / \partial b_1 = 0$; and $\partial L / \partial w_2 = (p - y) h = 0$. Only $b_2$ can receive a gradient, $\frac{1}{n}\sum_i (\tfrac12 - y_i)$, which is $0$ on class-balanced data. On balanced XOR the network does not move at all. This is the extreme case of the symmetry result and is covered by `tests/test_shapes.py`.

**5.4 Ceiling for one effective hidden unit**

The boundary is a straight line, which can separate the four XOR corners into at most $3 + 1$: three corners classified correctly and one wrong. That gives accuracy at most $3/4 = 75\%$ on noiseless corners, slightly less with noise. Observed: 71.5% test accuracy for identical initialization (seed 0). The training loss plateaus at about $0.52$ instead of the guessing loss $\ln 2 \approx 0.693$.

**5.5 Why logistic regression stalls at $\ln 2$**

At $w = 0$, $b = 0$ we have $p = \tfrac12$, so the loss is $\ln 2 = 0.6931$ and

$$
\frac{\partial L}{\partial w} = \frac{1}{n}\sum_i \left(\tfrac12 - y_i\right) x_i = \tfrac14\left(\mu_0 - \mu_1\right) \quad \text{(balanced classes)}, \qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i \left(\tfrac12 - y_i\right) = 0,
$$

where $\mu_0, \mu_1$ are the two class means. For XOR both class means are $(0.5, 0.5)$, so the gradient is zero up to sampling noise. Check on the seed-0 training set: $\mu_0 = (0.486, 0.520)$, $\mu_1 = (0.475, 0.490)$, giving $\partial L/\partial w = (0.0027, 0.0077)$, which equals $\tfrac14(\mu_0 - \mu_1)$ exactly. The gradient is tiny, so gradient descent stays near the loss $\ln 2$.

**5.6 Error of the finite-difference check**

Let $u \approx 1.1 \times 10^{-16}$ be the unit round-off. The central difference has truncation error proportional to $\epsilon^2$ and round-off error proportional to $u/\epsilon$:

$$
E(\epsilon) \approx C_1\, \epsilon^2 + C_2\, \frac{u}{\epsilon}.
$$

Setting $E'(\epsilon) = 0$ gives $\epsilon^\ast = \left(C_2 u / (2 C_1)\right)^{1/3} \propto u^{1/3} \approx 5 \times 10^{-6}$. This matches the minimum observed near $\epsilon = 10^{-5}$ (relative error about $10^{-10}$).

**5.7 What accuracy to expect from noisy XOR**

With corners at $0$ or $1$ and noise $\sigma = 0.2$, the best possible boundary separates at $x_1 = 0.5$ and $x_2 = 0.5$. A point is misclassified when the noise pushes either coordinate across $0.5$, a distance of $2.5\sigma$:

$$
P(\text{cross, one axis}) = 1 - \Phi(2.5) = 0.0062, \qquad
\text{best accuracy} = (1 - 0.0062)^2 = 0.9876 .
$$

On a 200-point test set the standard error is $\sqrt{0.0124 \cdot 0.9876 / 200} \approx 0.008$. So test accuracies near $0.975$ to $0.98$ are within about 1.5 standard errors of the best possible value, and differences smaller than about $0.01$ between runs are within sampling noise.

**5.8 Success rate and its uncertainty (**`src/sweeps.py`**)**

A run is **solved** if its final training loss is below $0.3$. For $s$ solved runs out of $n$, with $\hat p = s/n$ and $z = 1.96$, the 95% Wilson interval is

$$
\frac{\hat p + \frac{z^2}{2n} \;\pm\; z\sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} .
$$

Unlike the plain normal interval, it stays inside $[0, 1]$ and is not degenerate when $s = 0$ or $s = n$.

## Stages of development and how to run them

Run these in order. Each stage builds on the previous one. All commands are run from the repository root. Experiments 01 to 03 accept `--seed` (default 0) and write their figures to `results/figures/`.

### Stage 0: Data

`src/data.py` builds noisy XOR: the four corners $(0,0), (1,1), (0,1), (1,0)$, each sampled with Gaussian noise $\sigma = 0.2$. The split is stratified per corner, giving **200 train / 100 validation / 200 test** points (50 / 25 / 50 per corner). The same seed always gives the same data. All experiments use data seed 0, so the dataset never changes between runs.

```bash
python -m pytest tests/test_data.py -q
```

### Stage 1: Model and gradients

`src/model.py` implements initialization, the forward pass, and the stable cross-entropy of 5.2. `src/gradients.py` implements backpropagation, one line per step of Sections 2 and 5.1. `tests/test_shapes.py` checks that every gradient has the shape of its parameter, and the all-zero initialization case of 5.3.

```bash
python -m pytest tests/test_shapes.py -q
```

Shape tests only prove the code runs. They do not prove the gradient values are correct.

### Stage 2: Gradient check

`src/gradcheck.py` perturbs each parameter by $\pm\epsilon$ and compares the central difference with the analytic gradient (5.6). `tests/test_gradcheck.py` also breaks the gradients on purpose (scaling one block, dropping the $(1 - h^2)$ factor) and confirms the check catches it.

```bash
make gradcheck    # writes results/figures/gradcheck.png
```

### Stage 3: Training and baseline

`src/train.py` is the full-batch gradient descent loop. `src/baseline.py` is logistic regression trained with the same loop, so any difference comes from the model. Hyperparameters ($k = 5$, learning rate 0.5, 5000 steps) were chosen using validation accuracy only. The test set is used once, for the reported numbers.

```bash
make baseline    # writes results/figures/baseline.png
```

### Stage 4: Symmetry experiment

`src/inits.py` provides three initializations: random, identical, and near-symmetric (identical plus noise of size $\epsilon$). It also provides `symmetry_gap`, the largest difference between any hidden unit and hidden unit 0. The experiment trains from each and tracks the gap during training, then measures how many steps the near-symmetric network needs to leave the plateau as a function of $\epsilon$.

```bash
make symmetry    # about 25 seconds; writes results/figures/symmetry.png
```

### Stage 4b: Linearized symmetry breaking

`src/linearize.py` computes the matrix $M$ of 3.3 for a symmetric network. Experiment 06 follows the identical-init trajectory of Stage 4 ($k = 5$, seed 0), computes $M_t$ at every step, and propagates a perturbation through $d \mapsto (I - \eta M_t) d$. This gives the amplification $A(t)$. It then compares the predicted gap $\varepsilon A(t)$ and the predicted escape step ($\varepsilon A(t) = 1$) with the actual near-symmetric runs.

```bash
make linear      # about 20 seconds; writes results/figures/linearization.png
```

### Stage 5: Variability across initializations

`src/sweeps.py` trains many networks that differ only in their random seed. Experiment 04 does this twice over the same seeds and settings: once with random initialization and once with identical initialization (`--inits random identical`, the default), where the seed only picks the shared starting row $r$ and output weight $v$. A run counts as **solved** when its final *training* loss is below 0.3, so the test set plays no part in the definition. Success rates come with 95% Wilson confidence intervals (5.8).

```bash
make seeds    # experiment 04: 200 seeds x widths {2, 3, 5, 10}, random and identical init
make sweeps    # experiment 05: init scale and learning rate, 100 seeds each
```

Through `make` both run on one CPU core and take roughly 4 minutes and 5 minutes. To use two cores or change the settings, run the scripts directly:

```bash
PYTHONPATH=. python experiments/04_seed_sweep.py --seeds 200 --workers 2
PYTHONPATH=. python experiments/05_param_sweeps.py --seeds 100 --workers 2
```

For a quick trial, add `--seeds 20`. The 40,000-step identical-init sweep quoted in the results (and in Section 7.4 of the report) is

```bash
PYTHONPATH=. python experiments/04_seed_sweep.py --inits identical --steps 40000 --workers 4 \
    --table results/tables/identical_40k.csv
```

(about 4 minutes on four cores; with only one init it writes the table and prints the summary, but draws no figures).

| Experiment | Writes |
|---|---|
| 04 | `results/tables/seed_sweep.csv` (both inits, `init` column), `results/figures/seed_sweep.png`, `results/figures/boundaries.png` (random init only), `results/figures/identical_vs_random.png` |
| 05 | `results/tables/param_sweeps.csv`, `results/figures/param_sweeps.png` |

Both scripts also print a summary table to the terminal.

### All commands at a glance

| Command | What it does | Approx. time |
|---|---|---|
| `make install` | Installs dependencies | |
| `make test` | Runs all 63 tests | seconds |
| `make gradcheck` | Experiment 01 | seconds |
| `make baseline` | Experiment 02 | seconds |
| `make symmetry` | Experiment 03 | 25 s |
| `make seeds` | Experiment 04 | about 4 min |
| `make sweeps` | Experiment 05 | about 5 min |
| `make linear` | Experiment 06 | about 20 s |
| `make all` | Tests, then experiments 01 to 05 | about 10 to 12 min |
| `make clean` | Deletes generated figures, tables, and caches | |

Change the seed for experiments 01 to 03 and 06 with `make symmetry SEED=3`.

## Results

Stages 2 to 4 use seed 0; Stage 5 uses 100 or 200 seeds per setting. Figures are in `results/figures/` and per-run results in `results/tables/`.

### Verification (Stage 2)

At $\epsilon = 10^{-5}$ with $k = 5$, the analytic and numerical gradients agree to a relative error of $7.25 \times 10^{-11}$ (`gradcheck.png`). Per block: $W_1$ $8.3 \times 10^{-11}$, $b_1$ $6.4 \times 10^{-11}$, $w_2$ $1.1 \times 10^{-10}$, $b_2$ $2.2 \times 10^{-11}$. The error against $\epsilon$ has the U-shape predicted by 5.6, with slope 2 on the right.

### Network vs logistic regression (Stage 3)

$k = 5$, learning rate 0.5, 5000 steps (`baseline.png`):

| | train acc | val acc | test acc | final train loss |
|---|---|---|---|---|
| Network | 0.990 | 1.000 | 0.975 | 0.0145 |
| Logistic regression | 0.530 | 0.490 | 0.485 | 0.6927 |

Logistic regression stays at the guessing loss $\ln 2 = 0.6931$ (calculation 5.5). The network's test accuracy of 0.975 is close to the best possible 0.9876 (5.7). These numbers come from a single initialization, so Stage 5 is what measures the variation.

### Symmetry (Stage 4)

$k = 5$, learning rate 0.5, 20000 steps (`symmetry.png`):

| Initialization | final train loss | test acc | steps to leave plateau |
|---|---|---|---|
| Identical | 0.520 | 0.715 | never |
| Random | 0.010 | 0.975 | 108 |
| Near-symmetric, $\epsilon = 10^{-3}$ | 0.011 | 0.980 | 3,226 |
| Near-symmetric, $\epsilon = 10^{-8}$ | 0.016 | 0.975 | 5,430 |

"Leaving the plateau" means training loss falls below 0.3.

- Identical initialization (seed 0) first sits at the starting loss $\ln 2$ for about 5000 steps, then stalls at loss 0.52 and about 71% accuracy, below the ceiling for a straight-line boundary (5.4), as the proof predicts.
- The smaller the perturbation $\epsilon$, the longer the plateau:
  | $\epsilon$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ | $10^{-9}$ | $10^{-10}$ | $10^{-11}$ | $10^{-12}$ |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | steps to leave plateau | 316 | 1,179 | 3,226 | 3,996 | 4,598 | 5,050 | 5,262 | 5,430 | 5,635 | 6,054 | 7,318 | 11,527 |
- Even exactly identical initialization drifts: the gap between units grows from about $10^{-16}$ to $3.6 \times 10^{-4}$ over 20,000 steps, because rounding error is itself a perturbation. In some other runs (for example $k = 7$, seed 0, run for 40,000 steps) the identical network eventually escaped from rounding noise alone.
- Every run that escapes ends with large gaps between units (the units specialize) and test accuracy at the level of the random start.

### Linearized symmetry breaking (Stage 4b)

Same trajectory as Stage 4 ($k = 5$, seed 0, learning rate 0.5, 20,000 steps; `linearization.png`):

- $\lambda_{\min}(M_t)$ is negative at **every** step, so the symmetric point is always a saddle. Its size peaks at $2.7 \times 10^{-2}$ (step 5251) when the symmetric network drops from $\ln 2$ to 0.52, and fades to $3 \times 10^{-4}$ on the plateau.
- For $\varepsilon = 10^{-8}$ the predicted and actual gaps agree to 3 to 4 significant digits for 4500 steps, while the gap grows by a factor of $2 \times 10^4$.
- Predicted vs observed escape step:

  | $\varepsilon$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ | $10^{-9}$ | $10^{-10}$ | $10^{-11}$ | $10^{-12}$ |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | observed | 316 | 1,179 | 3,226 | 3,996 | 4,598 | 5,050 | 5,262 | 5,430 | 5,635 | 6,054 | 7,318 | 11,527 |
  | predicted | 1,479 | 2,709 | 3,572 | 4,199 | 4,673 | 4,983 | 5,178 | 5,352 | 5,569 | 5,964 | 6,933 | 9,561 |

  Within 6% from $10^{-4}$ to $10^{-11}$ and 11% at $10^{-3}$. The theory fails for large $\varepsilon$, where the start is not close to symmetric.
- The identical run's final gap ($3.6 \times 10^{-4}$) corresponds to an initial perturbation of $2 \times 10^{-17}$, i.e. one rounding error.

### Variability across initializations (Stage 5)

**Width.** 200 seeds per width, scale $\tau = 0.5$, learning rate 0.5, 5000 steps (`seed_sweep.png`, `boundaries.png`; the report uses `identical_vs_random.png`):

| $k$ | solved | 95% CI | mean test acc | min test acc | mean test acc (solved only) |
|---|---|---|---|---|---|
| 2 | 60.5% | [53.6%, 67.0%] | 0.861 | 0.720 | 0.948 |
| 3 | 94.5% | [90.4%, 96.9%] | 0.955 | 0.720 | 0.968 |
| 5 | 100.0% | [98.1%, 100.0%] | 0.974 | 0.965 | 0.974 |
| 10 | 100.0% | [98.1%, 100.0%] | 0.978 | 0.965 | 0.978 |

- The intervals for $k = 2$ and $k = 3$ do not overlap, so that difference is not sampling noise. This sweep cannot separate $k = 5$ from $k = 10$.
- The worst runs for $k = 2$ and $k = 3$ reach 0.720 test accuracy, the three-corner ceiling for a straight boundary (5.4).

**Identical vs random initialization.** Same 200 seeds, widths, and settings, but every hidden unit starts with the same parameters (`identical_vs_random.png`):

| $k$ | solved | 95% CI | mean test acc | min test acc | max test acc | mean final train loss | median final gap |
|---|---|---|---|---|---|---|---|
| 2 | 0.0% | [0.0%, 1.9%] | 0.720 | 0.480 | 0.740 | 0.520 | 0 |
| 3 | 0.0% | [0.0%, 1.9%] | 0.704 | 0.470 | 0.740 | 0.533 | 0 |
| 5 | 0.0% | [0.0%, 1.9%] | 0.673 | 0.470 | 0.740 | 0.561 | $1.8 \times 10^{-11}$ |
| 10 | 0.0% | [0.0%, 1.9%] | 0.648 | 0.465 | 0.740 | 0.582 | 0 |

- No identical run solves XOR at any width (0 of 800), and no test accuracy exceeds 0.740, the straight-line ceiling (5.4). Random initialization solves 60.5% to 100% of the same seeds.
- The losses fall into two groups. Most runs sit on the one-unit plateau near 0.52 with test accuracy 0.70 to 0.74 (195, 180, 143, 128 runs for $k = 2, 3, 5, 10$). The rest have not yet left the starting saddle near $\ln 2 \approx 0.693$ after 5000 steps and score about 0.465 to 0.62 (5, 18, 47, 67 runs at loss above 0.65). This second group grows with width, which is why the mean loss rises with $k$. The width matters only through the training dynamics (3.2), because the function a symmetric network computes does not depend on $k$.
- In 4 runs, all at $k = 5$, rounding noise pulled the units measurably apart (final gap above $10^{-6}$): seeds 17, 94, 133, 159, with gaps from $2.2 \times 10^{-6}$ to $9.1 \times 10^{-2}$. None of them solved the task: final losses 0.508 to 0.692.

**Identical init, continued to 40,000 steps.** Same 800 runs:

| $k$ | solved | 95% CI | still near $\ln 2$ | gap $> 10^{-6}$ | max test acc |
|---|---|---|---|---|---|
| 2 | 0/200 | [0.0%, 1.9%] | 0 | 0 | 0.740 |
| 3 | 0/200 | [0.0%, 1.9%] | 0 | 0 | 0.740 |
| 5 | 31/200 | [11.1%, 21.2%] | 0 | 82 | 0.960 |
| 10 | 0/200 | [0.0%, 1.9%] | 26 | 0 | 0.740 |

- For $k = 2, 3, 10$ the gap is exactly 0 in every run: the units round identically, so the symmetry holds to the last bit.
- For $k = 5$ the units round differently and the saddle amplifies the difference. The 31 solved runs all end at training loss 0.170 and test accuracy 0.955 to 0.960, worse than random init at $k = 5$ (mean loss 0.018, mean accuracy 0.974).

**Initialization scale.** 100 seeds per setting, learning rate 0.5, 5000 steps (`param_sweeps.png`). "Median steps" is over solved runs.

| $\tau$ | $k=3$ solved [95% CI] | $k=3$ median steps | $k=5$ solved [95% CI] | $k=5$ median steps |
|---|---|---|---|---|
| 0.01 | 100% [96.3, 100] | 1506 | 100% [96.3, 100] | 1531 |
| 0.03 | 100% [96.3, 100] | 1254 | 100% [96.3, 100] | 1200 |
| 0.1 | 100% [96.3, 100] | 722 | 100% [96.3, 100] | 646 |
| 0.3 | 100% [96.3, 100] | 245 | 100% [96.3, 100] | 182 |
| 0.5 | 96% [90.2, 98.4] | 160 | 100% [96.3, 100] | 112 |
| 1 | 83% [74.5, 89.1] | 94 | 100% [96.3, 100] | 59 |
| 2 | 64% [54.2, 72.7] | 51 | 98% [93.0, 99.4] | 29 |
| 5 | 55% [45.2, 64.4] | 47 | 88% [80.2, 93.0] | 23 |

Larger initial weights leave the plateau faster but fail more often, and wider networks tolerate larger scales. Small weights start near the all-zero point, where gradients are small (5.3); large weights saturate $\tanh$, where $1 - h^2 \approx 0$ and units receive almost no gradient. Neither mechanism was tested directly.

**Learning rate.** $k = 3$, $\tau = 0.5$, 100 seeds per setting:

| $\eta$ | 0.01 | 0.03 | 0.1 | 0.3 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|---|---|---|
| solved | 9% | 91% | 96% | 96% | 96% | 97% | 97% | 62% |
| median steps | 4634 | 2578 | 788 | 264 | 160 | 81 | 42 | 36 |

The success rate is flat for $\eta$ between 0.1 and 2 while the time to solve falls by a factor of about 19. At $\eta = 0.01$ the 5000-step budget is too short rather than the runs being stuck; at $\eta = 5$ the steps are too large and training becomes unstable.

### Limitations

- One small, synthetic, two-dimensional dataset, drawn once; the sweeps vary the initialization, not the data.
- Full-batch gradient descent only. Minibatch noise would break the symmetry argument.
- Factors are varied one at a time, so interactions between width, scale, and learning rate are not studied.
- The failure probability as a function of width, the growth of the plateau length in $\epsilon$, and the saturation mechanism at large scales are observations, not theorems.

## Troubleshooting

- `make: command not found` (Windows without make): run the underlying commands directly, for example `python -m pytest tests -q` and `PYTHONPATH=. python experiments/03_symmetry.py` (PowerShell: `$env:PYTHONPATH="."` first).
- `ModuleNotFoundError: No module named 'src'`: run from the repository root, and check that `src/__init__.py` exists.
- `python: command not found`: use `python3`, or run `make PYTHON=python3 test`.
- **Figures missing or stale**: `make clean`, then rerun the experiment.

## References

- Roch, S. *Mathematical Methods in Data Science*. Course textbook.
- Wilson, E. B. Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158):209–212, 1927.
- SciPython, [A shallow neural network for simple nonlinear classification](https://scipython.com/blog/a-shallow-neural-network-for-simple-nonlinear-classification/)

## Author

Yash Shah, Southern Methodist University, Class of 2027

B.S. Computer Science, Artificial Intelligence and Machine Learning Specialization

B.S. Data Science

B.A. Mathematics