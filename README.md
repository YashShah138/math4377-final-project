# Neural-network training and the role of initialization

**Central question:** Why can identical networks trained on the same data produce different results?

## Overview

This project studies a one-hidden-layer neural network trained by gradient descent on a nonlinear classification task (XOR). It derives the network's gradients by hand, proves that identical initial weights keep all hidden units identical for the whole of training, and explains why a linear model cannot solve XOR while a network with a hidden layer can.

## 1. Model

For an input $x \in \mathbb{R}^2$ with label $y \in \{0, 1\}$, and $k$ hidden units:

$$
a = W_1 x + b_1, \qquad h = \tanh(a), \qquad z = w_2^\top h + b_2, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

where $W_1 \in \mathbb{R}^{k \times 2}$, $b_1 \in \mathbb{R}^{k}$, $w_2 \in \mathbb{R}^{k}$, and $b_2 \in \mathbb{R}$. The output $p$ is read as $P(y = 1 \mid x)$.

The loss on one example is the cross-entropy

$$
L = -\left[\, y \log p + (1 - y) \log (1 - p) \,\right],
$$

and the training loss is the average of $L$ over the training set. Training uses deterministic full-batch gradient descent, $\theta \leftarrow \theta - \eta \nabla_\theta L$, on $\theta = (W_1, b_1, w_2, b_2)$.

## 2. Gradients

Working backward from the loss with the chain rule.

We have $\frac{\partial L}{\partial p} = \frac{p - y}{p(1 - p)}$ and $\frac{\partial p}{\partial z} = p(1 - p)$, so the factors cancel:

$$
\frac{\partial L}{\partial z} = p - y.
$$

**Output layer**

$$
\frac{\partial L}{\partial w_2} = (p - y)\, h, \qquad \frac{\partial L}{\partial b_2} = p - y.
$$

**Hidden layer** 

Since $\frac{\partial L}{\partial h} = (p - y)\, w_2$ and $\tanh'(a) = 1 - h^2$, define the gradient at the pre-activation as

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

## 3. Identical initialization keeps hidden units identical

**Claim.** If every hidden unit starts with identical parameters, then under deterministic full-batch gradient descent they remain identical at every step. The network then behaves as if it had a single hidden unit.

**Setup.** "Identical" means every row of $W_1$ equals some $r^\top$, every entry of $b_1$ equals some $c$, and every entry of $w_2$ equals some $v$.

**Proof (induction on the step $t$).**

*Base case.* At $t = 0$, the units are identical by assumption.

*Inductive step.* Assume the units are identical at step $t$.

1. Every unit has the same pre-activation $a_i = r^\top x + c$, so every $h_i$ is the same.
2. The gradient on $w_2$ is $(p - y)\, h$, so every entry is the same, and the update to $w_2$ is uniform.
3. $\delta_i = (p - y)\, v_i\, (1 - h_i^2)$. Here $v_i$, $h_i$, and $p$ are the same for every $i$, so every $\delta_i$ is the same.
4. The gradient on row $i$ of $W_1$ is $\delta_i x^\top$, so every row receives the same update, and the same holds for $b_1$.
5. After the update, the parameters are still identical across units. $\blacksquare$

The argument extends to the full dataset because the loss is a sum of per-example terms, each of which preserves the symmetry.

**Where the assumptions matter.** The proof needs the update to be deterministic and to use the full batch. Random initialization breaks the symmetry at $t = 0$, and minibatch noise or dropout would break it during training.

**Consequence.** With $k$ identical units, the network computes $z = \left(\sum_i v_i\right) \tanh(r^\top x + c) + b_2$, which is one effective hidden unit.

## 4. Why a linear model cannot solve XOR

XOR assigns the labels $(0,0) \mapsto 0$, $(1,1) \mapsto 0$, $(0,1) \mapsto 1$, $(1,0) \mapsto 1$.

A linear classifier predicts $1$ on one side of a line and $0$ on the other. Suppose such a half-plane contains both class-1 points. Because half-planes are convex, it also contains their midpoint $(\tfrac12, \tfrac12)$. But the two class-0 points have the same midpoint, so the half-plane cannot exclude both of them. No line separates the classes.

This applies to logistic regression, whose decision boundary is a line, and to a network whose hidden units are all identical. With one effective hidden unit, $p = \sigma(\alpha \tanh(r^\top x + c) + b_2)$. The decision boundary is where $z = 0$, which reduces to $r^\top x = \text{const}$, again a straight line. A network with at least two distinct hidden units can separate XOR.

## 5. References

- Roch, S. *Mathematical Methods in Data Science.*
- SciPython, https://scipython.com/blog/a-shallow-neural-network-for-simple-nonlinear-classification/

## Author

Yash Shah, Southern Methodist University (SMU)
