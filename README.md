# Mathematical Foundations of Control and Machine Learning

**Friedrich-Alexander-Universität Erlangen-Nürnberg — Department of Mathematics**
Master's level course, Winter semester 2026.

| | |
|---|---|
| **Lecturer** | Prof. Dr. Enrique Zuazua |
| **Teaching Assistant** | Daniel López Montero |
| **Evaluation** | Oral examination (100%): examiner-led questions or project presentation |
| **Contact** | [cml.fau@gmail.com](mailto:cml.fau@gmail.com) | 
| **Website** | [cml-fau.github.io](https://cml-fau.github.io/) |
| **StudOn** | [studon.fau.de/campo/course/579004](https://www.studon.fau.de/campo/course/579004) |

This repository holds the lecture notebooks and the slides for the students. The notebooks, with
their outputs, are published as a website at **https://cml-fau.github.io/**.

## Contents

- [About the course](#about-the-course)
- [Learning objectives](#learning-objectives)
- [Evaluation](#evaluation)
- [Prerequisites](#prerequisites)
- [Course material](#course-material)
- [Installation and running the notebooks](#installation-and-running-the-notebooks)
- [Website](#website)
- [Bibliography](#bibliography)

## About the course

The course provides a unified mathematical perspective on control theory and machine learning. It
introduces key concepts from the analysis of dynamical systems governed by ordinary and partial
differential equations (ODEs and PDEs) — controllability, observability and stability — and builds
on them to show how control-theoretic and optimization-based methods explain the dynamics of
state-of-the-art machine learning systems: deep neural networks, federated learning frameworks,
reinforcement learning and large language models (LLMs).

## Learning objectives

By the end of the course students will have developed a solid understanding of the mathematical and
dynamical foundations underlying control and learning systems. They will be able to

- analyse the optimization and stability properties of deep learning algorithms,
- explain how control-theoretic principles extend to large-scale models such as LLMs,
- deliver clear and rigorous scientific presentations of technical concepts and research results.

## Evaluation

Evaluation is by oral examination (100%). Students may choose between two formats:

1. **Examiner-led questions** on the course material (15 minutes), intended for students who have
   not attended the course regularly.
2. **Project presentation and questions** on a course-related topic agreed in advance with the
   examiner. The student gives a short presentation (15 minutes), provides a PDF handout of the
   presentation, and answers questions on the project and its connection to the course. Projects
   may be prepared in groups. This format is available to students who have attended the course
   regularly.

For the project presentation this semester:

- **Groups** of at least three students choose any topic related to the course, provided it has
  substantial mathematical content.
- **Registration:** before 1 November 2026, email [cml.fau@gmail.com](mailto:cml.fau@gmail.com) the
  names of all group members, the topic and your preferred presentation dates.
- **Slides** (PDF) are sent to the same address before the day of the presentation.
- **Format:** 15 minutes of presentation and 15 minutes of questions; every member takes part in both.
- **Attendance** at all presentation sessions is strongly recommended, also after your own group has presented.

| | |
|---|---|
| **Lectures** | 12 Oct – 14 Dec 2026 |
| **Presentations** | 21 Dec 2026 · 11, 18, 25 Jan & 1 Feb 2027 |

## Prerequisites

Strongly recommended: basic knowledge of calculus, linear algebra, ODEs and PDEs. The code is
written in Python with PyTorch, but no prior exposure to either is assumed — the notebooks keep the
code to the shortest fragment that illustrates the mathematics.

## Course material

Each notebook in [`notebooks/`](notebooks/) is self-contained: the mathematics is developed in the
text and the code is the smallest runnable confirmation of it.

**Part 0 — The map**

| # | Notebook | Topics |
|---|---|---|
| 00 | [The Big Picture: Control and Machine Learning](notebooks/00_course_map.ipynb) | The three control problems and the learning problem, the course map, a control ↔ ML dictionary, the recurring examples |

**Part I — Control**

| # | Notebook | Topics |
|---|---|---|
| 01 | [What is Control?](notebooks/01_control_fundamentals.ipynb) | States, controls, targets; optimal control vs. controllability vs. stabilization; open and closed loop; the overdamping paradox; a short history |
| 02 | [Linear Control Systems and the Kalman Rank Condition](notebooks/02_linear_control_kalman.ipynb) | Variation of constants, reachable sets, the Kalman theorem with proof, the controllability Gramian and an explicit steering control, quantitative controllability |
| 03 | [Observability, Duality and the Construction of Controls](notebooks/03_observability_duality_adjoints.ipynb) | The adjoint system, the duality identity, the HUM functional, observability and coercivity, minimal-norm controls, conditioning and gradient descent |
| 04 | [Bang-Bang and Switching Controls](notebooks/04_bangbang_switching.ipynb) | Structured controls from modified dual functionals: minimal-amplitude bang-bang controls, switching controls, Hölder duality |
| 05 | [Feedback Stabilization, LQR and MPC](notebooks/05_feedback_stabilization.ipynb) | Stabilization from observability, the overdamping ceiling, pole placement, LQR and the Riccati equation, model predictive control |

**Part II — Optimization and long-time control**

| # | Notebook | Topics |
|---|---|---|
| 06 | [Minimizers, Gradient Flows and Gradient Descent](notebooks/06_variational_principles_gradient_flows.ipynb) | Lagrange multipliers, existence of minimizers, the gradient flow and its Lyapunov function, step sizes and conditioning, Snell's law, optimal transport |
| 07 | [Adjoint Methods, Density and Control of the Heat Equation](notebooks/07_adjoints_density_heat_control.ipynb) | The adjoint method (two solves per gradient), density and approximate controllability, null controllability of the heat equation, where observability fails |
| 08 | [Long-Time Optimal Control and the Turnpike Property](notebooks/08_long_time_control_turnpike.ipynb) | The steady optimum, forward–backward optimality systems, hyperbolicity of the Hamiltonian matrix, the exponential turnpike theorem |

**Part III — Machine learning**

| # | Notebook | Topics |
|---|---|---|
| 09 | [Machine Learning Foundations: Fitting Is Not Learning](notebooks/09_machine_learning_foundations_generalization.ipynb) | Risks and representations, models and training, backpropagation, overfitting and selection bias, the train/validation/test protocol, federated learning, a zoo of architectures |
| 10 | [Universal Approximation and Optimization](notebooks/10_universal_approximation_and_optimization.ipynb) | Polynomials, Gaussian translates, hat functions and sigmoid neurons as approximation families, gradient descent and the descent lemma, momentum, noisy gradients, mini-batch training |
| 11 | [Optimization Algorithms: Momentum and Adaptive Methods](notebooks/11_optimization.ipynb) | Heavy ball and Nesterov momentum as damped dynamics, RMSProp and Adam, fair comparisons of optimizers, the Gibbs measure of noisy gradient descent (appendix) |

**Part IV — Neural networks as dynamical systems**

| # | Notebook | Topics |
|---|---|---|
| 12 | [Shallow Networks: Representation, Sparsity, Convexity](notebooks/12_shallow_networks.ipynb) | Universal approximation, the outer-weight convexification, sparsity via linear programming |
| 12b | [Coding Lesson: Multilayer Perceptrons and Residual Networks](notebooks/12b_mlps_and_resnets.ipynb) | A hands-on session in PyTorch: classes and `nn.Module`, the training loop, a one-layer classifier of two moons, MNIST with mini-batches, a deep network, a residual network and the path of the data through its layers; final project: a ResNet for MNIST |
| 13 | [ResNets and Neural ODEs](notebooks/13_neuralodes.ipynb) | Residual networks as Euler schemes, numerical ODE solvers, the error of Euler's method, training as simultaneous optimal control, backpropagation as the discrete adjoint, learning the Lorenz dynamics, flows that deform the plane |
| 13b | [Scientific Machine Learning: Neural Networks for Differential Equations](notebooks/13b_neural_ode_pde_solvers.ipynb) | Physics-informed neural networks for ODEs and PDEs, automatic differentiation, inverse problems, spectral bias, accuracy and runtime comparisons with Runge–Kutta and finite elements |
| 14 | [Classification as Simultaneous Control](notebooks/14_classification_simultaneous_control.ipynb) | The classification theorem, the three exact actions of a ReLU neuron, explicit switching controls, switch counts and width vs. depth, a pre-registered comparison of constructed and trained classifiers |
| 15 | [Language Models and Attention](notebooks/15_transformers.ipynb) | Tokens and byte-pair encoding, embeddings, self-attention as a soft look-up table, the $1/\sqrt{d}$ scaling, multi-head attention, positional encoding and masking, the transformer block, a character-level GPT trained on Tiny Shakespeare by next-character prediction, sampling and temperature, what changes at scale |
| 15b | [Coding Lesson: Self-Attention and Transformers](notebooks/15b_self_attention_and_transformers.ipynb) | A hands-on session in PyTorch: self-attention and multi-head attention, RMS normalization, sinusoidal positional encoding, encoder (BERT-style) and decoder (GPT-style) blocks with the causal mask, tokenization, a small transformer encoder for the sentiment of IMDb movie reviews, text generation with the pretrained GPT-2 and top-p sampling |
| 16 | [Neural Transport and Learning Dynamics from Data](notebooks/16_neural_transport.ipynb) | Push-forward and the transport equation, the Wasserstein-1 distance, atoms versus laws, semi-autonomous neural ODEs, Gronwall estimates |
| 17 | [Diffusion Models](notebooks/17_diffusion_models.ipynb) | The heat equation as noising, Feynman–Kac, Ornstein–Uhlenbeck forward process, reverse-time SDE and probability-flow ODE, score matching |

**Part V — Closing the loop**

| # | Notebook | Topics |
|---|---|---|
| 18 | [Reinforcement Learning](notebooks/18_reinforcement_learning.ipynb) | Bellman equation and value iteration, Q-learning, exploration vs. exploitation, Pontryagin's maximum principle, Hamilton–Jacobi–Bellman (appendix) |
| 19 | [Control and Learning: A Synthesis](notebooks/19_synthesis_control_and_learning.ipynb) | The three threads of the course, the dictionary with its scope, one oscillator hosting four different problems, capacity vs. optimization vs. generalization |

Lecture slides go in [`lectures/`](lectures/), one folder per lecture
(`00_introduction_control_and_machine_learning/`, `01_introduction_control_theory/`,
`02_universal_approximation_and_optimization/`, `03_the_training_loop/`,
`04_the_training_loop_ii/`, `05_self_attention_and_transformers/`,
`06_neural_ode_pde_solvers/`); each holds
the `.tex`, the compiled `.pdf` and its `images/`; the first one also has a small `videos/` folder with
the clips of the lecture that have no public source, and lecture 06 one with the GIFs of the
animations on its slides. Presentations from previous years are in
[`presentations/`](presentations/).

## Installation and Running the notebooks

**In the browser, with nothing to install:** every notebook runs on
[Google Colab](https://colab.research.google.com/) with a Google account, from the *Open in Colab*
badge on its page of the [website](https://cml-fau.github.io/), or from
`https://colab.research.google.com/github/cml-fau/cml-fau.github.io/blob/main/notebooks/<notebook>.ipynb`.
The first code cell of each notebook fetches `plotting.py` there (see `colab_setup.py`).

**On your computer:** the python environment is managed with [uv](https://docs.astral.sh/uv/). 

```bash
git clone https://github.com/cml-fau/cml-fau.github.io.git mfcml
cd mfcml
uv sync # This creates a `.venv/` with all python dependencies installed
```



To run the notebooks, open one in VS Code and select `.venv/bin/python` as the kernel.

<details>
<summary>Without uv</summary>

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv/bin/pip install numpy scipy matplotlib jupyter ipykernel scikit-learn transformers datasets
```
</details>



<details>
<summary>In JupyterLab</summary>

```bash
uv run jupyter lab notebooks/
```
</details>

<!-- 
## Website

The website is built with [Quarto](https://quarto.org) from `_quarto.yml`, `index.qmd` and the
notebooks, and is deployed to GitHub Pages by
[`.github/workflows/publish.yml`](.github/workflows/publish.yml) on every push to `main`. Notebooks
are **not re-executed**: the site shows the outputs saved in them, so run a notebook and save it
before pushing. Code cells are shown unfolded. To hide a cell on the site, put one of these
comments on its first line: `#| include: false` (drop the cell), `#| echo: false` (hide the code,
keep the output) or `#| output: false` (keep the code, hide the output).

To preview locally (requires the [Quarto CLI](https://quarto.org/docs/get-started/)):

```bash
quarto preview
``` -->

## Bibliography

1. I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. MIT Press, 2016.
2. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
3. C. F. Higham and D. J. Higham, "Deep learning: An introduction for applied mathematicians," *SIAM Review*, 61(4) (2019), 860–891.
4. L. Bottou, F. E. Curtis, and J. Nocedal, "Optimization methods for large-scale machine learning," *SIAM Review*, 60(2) (2018), 223–311.
5. J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed. Springer, 2006.
6. J.-M. Coron, *Control and Nonlinearity*, Mathematical Surveys and Monographs, Vol. 136. American Mathematical Society, 2007.
7. D. Ruiz-Balet and E. Zuazua, "Neural ODE control for classification, approximation and transport," *arXiv preprint* arXiv:2104.05278, 2021.
8. E. Zuazua, "Propagation, observation, and control of waves approximated by finite difference methods," *SIAM Review*, 47(2) (2005), 197–243.
9. E. Zuazua, "Controllability and observability of partial differential equations: Some results and open problems," in *Handbook of Differential Equations: Evolutionary Equations*, Vol. 3, North-Holland, 2006, pp. 527–621.
