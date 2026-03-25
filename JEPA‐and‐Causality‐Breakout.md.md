# The Promises of JEPA in Causality

> A case study in Atari Breakout: how Joint-Embedding Predictive Architectures discover causal structure through data, masking, and latent intervention, and how these mechanisms correspond to Judea Pearl's framework for causal inference.

*For the parallel analysis in humanoid robotics, see [JEPA and Causality](JEPA-and-Causality).*

---

## Abstract

![Atari Breakout](https://cdn.shopify.com/s/files/1/0609/3658/5381/files/breakout_00.jpg?v=1699298710)

Joint-Embedding Predictive Architectures (JEPA) are designed to build world models (latent representations of how environments evolve in response to actions). This article argues that JEPA's core architectural choices (latent-space prediction, spatio-temporal masking, action-conditioning, and object-centric slots) are not merely engineering conveniences but correspond to formal operations in Judea Pearl's framework for causal inference. Using Atari Breakout as a controlled case study, we trace how data collection strategy determines whether a world model learns correlations or causal physics; how masking and slot attention perform implicit causal discovery; how interventional noise implements the $do$-operator; and how intrinsic curiosity drives an agent to autonomously climb Pearl's Ladder of Causation. We identify both the promises of this correspondence (autonomous causal discovery from raw pixels without human-drawn DAGs) and the limits (Markov equivalence ambiguity, vulnerability to unobserved confounders, and the semantic gap that arises without structured latent spaces).

---

## 1. Introduction: The World Model as a Causal Engine

Merging the **connectionist** world of deep learning with the **symbolic/causal** world of Pearl's Structural Causal Models (SCMs) is one of the central challenges in current AI research. JEPA sits at the heart of this intersection.

| <img src="https://bayes.cs.ucla.edu/jp-seas-2018.jpg" alt="Judea Pearl" width="300"> | <img src="https://upload.wikimedia.org/wikipedia/commons/8/8e/Laura_Chaubard_%26_Yann_Le_Cun_-_2024_%2853814052697%29_%28cropped%29.jpg" alt="Yann LeCun" width="300"> |
|:---:|:---:|
| **Judea Pearl** — Turing Award 2011, founder of the causal inference framework (SCMs, $do$-calculus, Ladder of Causation). | **Yann LeCun** — Turing Award 2018, architect of JEPA and the vision of self-supervised world models. |

In a JEPA architecture, the goal is not to predict pixels but to build a robust **world model** (a latent representation of how the environment evolves based on an agent's actions). The central question of this article is whether that world model captures mere statistical associations or discovers genuine causal structure.

[Atari Breakout](https://gymnasium.farama.org/v0.26.3/environments/atari/breakout/) provides an ideal case study. The player controls a paddle at the bottom of the screen, bouncing a ball upward to destroy rows of colored bricks. The game is simple to describe but rich in causal structure: the paddle's position determines whether the ball bounces or falls, the angle of contact determines the ball's trajectory, and the ball's trajectory determines which bricks are destroyed.

[![Atari Breakout gameplay](https://gymnasium.farama.org/v0.26.3/_images/breakout.gif)](https://www.youtube.com/watch?v=IK1wbIBbjyI)

*See [full gameplay video](https://www.youtube.com/watch?v=IK1wbIBbjyI) for context.*

This environment has a clear Directed Acyclic Graph (DAG):

```mermaid
graph LR
    A["Action (A)"] --> Xp["Paddle Position (X_p)"]
    Xp --> C["Collision Event (C)"]
    Sb["Ball State (S_b)"] --> C
    C --> Sb2["Future Ball State (S'_b)"]
```

1. **Action ($A$)** $\rightarrow$ **Paddle Position ($X_p$)**
2. **Paddle Position ($X_p$)** + **Ball State ($S_b$)** $\rightarrow$ **Collision Event ($C$)**
3. **Collision Event ($C$)** $\rightarrow$ **Future Ball State ($S'_b$)**

The game also contains confounders (the ball's position influences both the agent's heuristic policy and the future state), irrelevant variables (the score counter, background pixels), and delayed causal chains (ball $\rightarrow$ brick $\rightarrow$ score). This makes it a compact but rigorous testbed for studying the causal properties of a learned world model.

Before turning to the Breakout case study, we introduce the two foundational frameworks that underpin the analysis. Section 2 presents Pearl's **Structural Causal Models** and the **Ladder of Causation**. Section 3 reviews the standard **steps of causal inference** (from model specification through sensitivity analysis) that any causal analysis must follow. With these tools in hand, we examine how the **data collection strategy** determines the quality of causal information available to the model (Section 4) and how a naive strategy introduces **spurious correlations** (Section 5). We then analyze JEPA's internal mechanisms (**masking**, **latent prediction**, and **slot attention**) and their role in causal discovery (Section 6). The theoretical core of the article (Section 7) formalizes the correspondence between JEPA's operations and Pearl's $do$-calculus, including a precise statement of the identification limits. Finally, we show how **intrinsic curiosity** drives an agent to autonomously climb Pearl's Ladder of Causation (Section 8) and how JEPA's invariance-seeking nature solves the **CRT noise problem** (scan-line jitter as a causally irrelevant distractor) through implicit $d$-separation (Section 9).

---

## 2. Structural Causal Models and the Ladder of Causation

The causal framework used throughout this article originates with Judea Pearl's **Structural Causal Model (SCM)** formalism. An SCM is a triple $\mathcal{M} = \langle U, V, F \rangle$ consisting of:

- **Exogenous variables ($U$):** Background factors that are determined outside the model (e.g., initial conditions, hidden noise).
- **Endogenous variables ($V$):** The variables of interest, whose values are determined by functions of other variables in the model.
- **Structural equations ($F$):** A set of functions $\{f_i\}$, one per endogenous variable, specifying how each $V_i$ is generated from its parents and its exogenous noise: $V_i = f_i(\text{Pa}_i, U_i)$.

The causal structure is encoded in a **Directed Acyclic Graph (DAG)** $G$, where each node is an endogenous variable and each edge $X \to Y$ means that $X$ appears as an argument in the structural equation for $Y$. The DAG is not a statistical object; it encodes **asymmetric, mechanistic** claims about how the world generates data.

### 2.1 The Ladder of Causation

Pearl organizes causal reasoning into three hierarchical levels, each requiring strictly more information than the last:

![The Ladder of Causation](https://media.licdn.com/dms/image/v2/C4D12AQG0ttjnwtWHag/article-inline_image-shrink_1000_1488/article-inline_image-shrink_1000_1488/0/1652727615676?e=2147483647&v=beta&t=K_lXn9uespgZ9QAu3Jx0bssvMELss1_anYI3De2p8yg)

| Rung | Name | Typical Question | Mathematical Object | What It Requires |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Association** (Seeing) | *"If I see the paddle move left, does the ball tend to go left?"* | $P(Y \mid X)$ | Observational data only. |
| **2** | **Intervention** (Doing) | *"If I force the paddle left, will the ball go left?"* | $P(Y \mid do(X))$ | The DAG + the $do$-operator (graph surgery). |
| **3** | **Counterfactual** (Imagining) | *"The ball fell. Had I moved the paddle left, would it have bounced?"* | $P(Y_x \mid X=x', Y=y')$ | The full SCM: structural equations + exogenous noise values. |

**Rung 1 (Association)** is purely statistical. Any sufficiently large dataset and a good pattern matcher can answer Rung 1 questions. Standard deep learning, including vanilla JEPA, operates natively at this level.

**Rung 2 (Intervention)** requires understanding what happens when a variable is **set** by an external agent rather than observed passively. The $do$-operator formalizes this: $do(X = x)$ deletes all incoming arrows to $X$ in the DAG, replacing its structural equation with $X = x$. This is "graph surgery." The interventional distribution $P(Y \mid do(X))$ generally differs from the observational conditional $P(Y \mid X)$ whenever there are confounders.

**Rung 3 (Counterfactuals)** requires reasoning about what *would have happened* in a specific situation that has already been observed. This demands **abduction** (inferring the exogenous noise $U$ from the observed outcome), **action** (modifying the structural equations), and **prediction** (re-running the modified model). Counterfactuals are the most demanding level because they require the full specification of the structural equations, not just the DAG.

### 2.2 Why the Ladder Matters for World Models

The Ladder provides a precise diagnostic for what a learned world model can and cannot do:

- A model that answers only Rung 1 questions has learned **correlations**. It can say "when the paddle is on the left, the ball tends to go left" but cannot distinguish causation from confounding.
- A model that answers Rung 2 questions has learned **causal mechanisms**. It can simulate the effect of actions it has never taken, which is essential for planning.
- A model that answers Rung 3 questions has learned **full structural equations**. It can diagnose *why* a specific failure occurred and determine whether a different action would have prevented it.

The central claim of this article is that JEPA's architectural choices push a world model from Rung 1 toward Rung 2, and, under specific conditions (object-centric slots, active interaction), begin to approach Rung 3.

---

## 3. The Steps of Causal Inference

![The Causal Inference Process](https://appliedcausalinference.github.io/aci_book/img/InferencingProcess.png)

Any rigorous causal analysis (whether performed by a human statistician or implicitly by a neural architecture) must navigate a sequence of well-defined steps. These steps, formalized by Pearl and elaborated by the broader causal inference community, form the "scientific method" of causality.

### 3.1 Model Specification

The first step is to **propose a causal model**: define the variables, draw the DAG, and write down (or assume the existence of) the structural equations.

- **In classical SCM:** A domain expert draws the DAG based on subject-matter knowledge. For example, in Breakout: $A \to X_p$, $(X_p, S_b) \to C$, $C \to S'_b$.
- **The challenge:** The DAG is an assumption, not derived from data. If the DAG is wrong (e.g., an arrow is missing or reversed), all downstream conclusions may be invalid.

### 3.2 Identification

Given a causal model (DAG), **identification** asks: *"Can the causal quantity of interest be computed from the available data?"* Formally, can $P(Y \mid do(X))$ be expressed purely in terms of the observational distribution $P(V)$?

- **The $do$-calculus** provides a complete algorithm for answering this question. If $do$-calculus cannot reduce the interventional query to an observational expression, the effect is **non-identifiable** (it cannot be estimated from data alone, regardless of sample size).
- **Key graphical criteria:**
  - **Backdoor Criterion:** If a set of variables $Z$ blocks all back-door paths from $X$ to $Y$, then $P(Y \mid do(X)) = \sum_z P(Y \mid X, z)P(z)$.
  - **Front-door Criterion:** When direct backdoor adjustment is impossible but there exists a mediator $M$ between $X$ and $Y$ with no unblocked back-door path, the effect can still be identified through $M$.
  - **Instrumental Variables:** When a variable $Z$ affects $Y$ only through $X$ (and shares no common causes with $Y$), it can serve as an instrument to identify the causal effect.
- **Non-identifiability** is a hard limit. No amount of data or computational power can overcome it. This is the "Causal Wall."

### 3.3 Estimation

Once a causal effect is identified (expressed as a statistical functional), the next step is to **estimate** its value from finite data.

- **Methods include:** regression adjustment, inverse probability weighting (IPW), doubly robust estimators, matching, and (increasingly) neural network-based conditional density estimators.
- **The distinction from identification:** Identification is a logical/mathematical question ("is the formula derivable?"); estimation is a statistical question ("given $n$ data points, how precisely can we compute the formula?"). A causal effect can be identifiable but poorly estimated in small samples, or well-estimated but non-identifiable (in which case the estimate is biased regardless of sample size).

### 3.4 Sensitivity Analysis

Even when a causal effect is identified under the assumed DAG, the analysis rests on **untestable assumptions** (e.g., "there are no unobserved confounders between $X$ and $Y$"). Sensitivity analysis asks: *"How wrong would the conclusions be if the assumptions were violated?"*

- **Approach:** Introduce a hypothetical unobserved confounder $U$ with a specified strength, and re-derive the causal effect. If the conclusion changes sign only under implausibly strong confounding, the result is considered **robust**.
- **Formal tools:** The Cornfield inequality, the E-value, and the Rosenbaum bounds provide quantitative answers to "how strong would a hidden confounder need to be to explain away the observed effect?"

### 3.5 Robustness and Refutation

A complementary step to sensitivity analysis is **refutation** (actively trying to falsify the causal model).

- **Placebo tests:** Replace the treatment with a variable known to have no effect. If the model still finds an "effect," it is picking up confounding, not causation.
- **Data subset tests:** Re-run the analysis on subgroups where the causal mechanism should not apply. Stability of the estimate across subgroups increases confidence.
- **Cross-validation of the DAG:** Test conditional independence implications of the assumed DAG against the data. If the data violate an implied independence, the DAG is mis-specified.

### 3.6 Transportability and External Validity

The final step asks: *"Does the causal conclusion generalize to a new population or environment?"*

- **Transportability theory** (Pearl & Bareinboim) formalizes the conditions under which a causal effect estimated in one domain can be applied to another, given knowledge of which mechanisms differ between domains.
- **The relevance to JEPA:** A world model that has learned the "physics" of Breakout should, in principle, transfer to a modified version of the game (e.g., different colors, faster ball) if it has correctly identified the **structural invariants** (the mechanisms that remain constant across environments).

### 3.7 Summary: The Causal Inference Pipeline

| Step | Question | Failure Mode |
| :--- | :--- | :--- |
| **Specification** | What is the causal graph? | Wrong DAG $\Rightarrow$ wrong conclusions. |
| **Identification** | Can the effect be computed from data? | Non-identifiable $\Rightarrow$ no valid estimate exists. |
| **Estimation** | What is the numerical value of the effect? | Finite-sample bias or high variance. |
| **Sensitivity Analysis** | How fragile are the assumptions? | Hidden confounders invalidate the estimate. |
| **Robustness / Refutation** | Does the model survive falsification attempts? | Placebo or subset tests fail. |
| **Transportability** | Does the conclusion generalize? | Environment shift breaks the mechanism. |

In the sections that follow, we examine how JEPA's architecture maps onto each of these steps, sometimes performing them implicitly through gradient descent and architectural inductive biases, and sometimes failing at steps that require explicit symbolic reasoning.

---

## 4. Data Collection and Causal Discovery

### 4.1 The Data Distribution Problem

In a JEPA with an action conditioner, the predictor $P$ maps a current latent state $z_t$ and an action $a_t$ to a predicted future state $\hat{z}_{t+1}$. The quality of this predictor depends entirely on the **distribution of causal events** in the training data. Not all data collection strategies are equal. Consider four strategies for learning to play Breakout:

| Strategy | Effect on Data Distribution | Impact on World Model & Planning |
| :--- | :--- | :--- |
| **A) Expert Player** | Very narrow; only "optimal" trajectories. | **The "Brittle" Model:** The model only learns the physics of winning. If the agent makes a small mistake during planning, it enters a state it has never seen, and the latent predictions collapse because it does not know how "failure" works. |
| **B) Random Movement** | High entropy; lots of "moving air." | **The "Noisy" Model:** The model sees the paddle move, but the ball-paddle collision (the most important causal event) happens rarely. It takes a massive amount of data to learn the physics of the bounce. |
| **C) Static Paddle** | Minimal action-effect correlation. | **The "Passive" Model:** Since the paddle does not move, the model fails to learn the *action conditioner* part of JEPA. It learns ball physics but does not understand its own agency. |
| **D) Heuristic (Follow X)** | **Dense causal interactions.** | **The "Causal" Model:** By following the ball, you maximize the frequency of the "collision" event. This provides the JEPA model with a rich dataset of how its actions directly influence the ball's trajectory. |

From first principles, the most effective strategy for building a latent space that enables future planning is **Strategy D**.

### 4.2 The Ghost Ball and Latent Collapse

Strategy B (random movement) fails in a particularly instructive way. If the training data never contains the event where the paddle and ball collide, the JEPA predictor learns a "broken" physics engine.

The predictor $P$ maps $(z_t, a_t)$ to $\hat{z}_{t+1}$. If the ball always passes the paddle and the game resets, the model learns that the bottom of the screen is a **"sink"**: no matter where the paddle is, when the ball reaches $Y=0$, it disappears. The latent space will perfectly represent the paddle moving left and right (because that happens every frame) and the ball hitting the top bricks (because that happens automatically at the start), but it will encode **no latent transition** for a bounce off the paddle.

When the model is later asked to plan (i.e., "Find a sequence of actions $a_{t:t+k}$ that results in a high-reward state"), the planner encounters a dead end. It asks the world model how to make the ball go back up. The world model replies: *"You cannot. In my experience, once the ball goes down, it never comes back up."* The model never saw the **causal link** between the paddle's position and the ball's direction change, so it does not know it has the "agency" to keep the game alive.

Worse, the model might actually decide the ball is **unpredictable noise** and "collapse" its representation. Since it cannot find a consistent rule for why the ball sometimes resets and sometimes (rarely) bounces, it might ignore the ball entirely to minimize its prediction error, focusing only on the paddle movement which is 100% predictable.

### 4.3 Why Strategy D Wins: Dense Causal Interactions

Strategy D (heuristic tracking) provides the best "curriculum" for a JEPA architecture because it maximizes the frequency of **collision events** (the causal interaction that defines the game).

**Learning controllable features.** JEPA is designed to ignore noise and focus on predictable, controllable elements. By following the ball, the model learns that the paddle's position is perfectly correlated with the action $a_t$, and that the ball's velocity vector is conditionally dependent on the paddle's position at the moment of impact:

$$\hat{z}_{t+1} = \text{Predictor}(z_{t}, a_{t})$$

**Planning efficiency.** When it comes time to plan (e.g., using Model Predictive Control to hit a specific brick), a model trained on Strategy D is superior because it has seen many successful bounces and, because the heuristic is not "perfect," it has also seen near-misses and varied angles. The latent space is organized around the relationship between paddle movement and ball deflection, and the planner has a high-confidence transition path ready.

But Strategy D, while superior, introduces its own critical problem.

---

## 5. The Spurious Correlation Problem

### 5.1 Action Leakage: The Telekinetic Ball

If the data collection heuristic is a perfect tracker (where the paddle is essentially "glued" to the ball's X-coordinate), a standard predictor $P(z_t, a_t)$ might conclude that the "Move Left" command is what *causes* the ball to drift left. This is the classic **"Confederate" or spurious correlation** problem in world modeling.

In a naive JEPA, the predictor minimizes the distance between its guess $\hat{z}_{t+1}$ and the target $\bar{z}_{t+1}$. If **Action (Left)** and **Ball (Moving Left)** always co-occur, the model can "cheat." It uses the action $a_t$ as a low-noise shortcut to predict the ball's future position, rather than learning the actual momentum of the ball.

The planning failure is severe: later, when the model is used to plan and the agent "hypothetically" moves right while the ball is moving left, the model hallucinates that the ball also moves right. The agent's "imagination" is broken because it thinks it has telekinetic powers over the ball.

In Pearlian terms, Strategy D introduces a **back-door path**. The ball's position ($X_b$) causes the agent's action ($A$) via the heuristic, and the action causes the paddle position ($X_p$). The result is: $S_b \leftarrow \text{Heuristic} \rightarrow A \rightarrow X_p$, creating a non-causal path from the ball's state to the paddle.

```mermaid
graph LR
    Sb["Ball State (S_b)"] -->|"observes"| H["Heuristic"]
    H -->|"chooses"| A["Action (A)"]
    A --> Xp["Paddle Position (X_p)"]
    Xp --> C["Collision (C)"]
    Sb --> C
    C --> Sb2["Future Ball State (S'_b)"]

    style H fill:#f96,stroke:#333
    linkStyle 0 stroke:#f96,stroke-width:2px
    linkStyle 1 stroke:#f96,stroke-width:2px
```

*The orange path ($S_b \to \text{Heuristic} \to A \to X_p$) is the back-door path that creates spurious correlation between the action and the ball.*

### 5.2 JEPA's Architectural Defenses

JEPA has several "first principles" defenses against this leakage:

**Residual learning.** The predictor is often structured to separate what is "action-dependent" from what is "environment-persistent." If the ball moves left even when the agent *does not* move (during those few frames before the agent reacts), the model sees that the ball's velocity is a better predictor of the ball's position than the action is.

**The information bottleneck.** JEPA focuses on the most *predictable* aspects. The paddle's movement is 100% predictable given the action. The ball's movement is only *correlated* with the action in Strategy D, but it is *governed* by physics. A compact latent space prefers the "Physics Rule" because it is more universal across different trajectories.

### 5.3 The Fix: Dithering as Soft Intervention

To make Strategy D work robustly, the heuristic must not be a "perfect" follower. The solution is **"Noisy Following" (Dithering)**:

1. Track the ball generally.
2. But add random "jitter" to the paddle (e.g., 10% of the time, ignore the ball and move randomly).
3. This provides the model with **counterfactuals**: it sees the ball moving left while the paddle moves right, and the ball moving left while the paddle stays still.

By breaking the perfect correlation, the JEPA predictor is forced to realize: *"The ball's X-velocity is independent of my action, UNLESS we are at the same $(X, Y)$ coordinate."*

This 10% of "bad" data is the most valuable data in the dataset. It provides the **counterfactual evidence** that proves to the model the action does not move the ball; it only moves the paddle. The formal connection between this dithering and Pearl's $do$-operator is developed in Section 7.

---

## 6. Masking, Latent Prediction, and Object Discovery

### 6.1 The Masking Dilemma

To learn a causal world model, a system faces a fundamental "Catch-22": to understand a causal event, it needs to see the cause and the effect together, but if it sees them together *too* consistently, it cannot tell which is which. If the paddle is arbitrarily masked and the ball bounces off "thin air," the predictor encounters high prediction error. How does JEPA resolve this without a human labeling which rectangle is the paddle?

The answer is **spatio-temporal patch masking**. Rather than masking "the paddle" (which requires prior knowledge), JEPA divides the video into a grid of blocks and masks random sections. Over thousands of frames, the model encounters three distinct scenarios:

| Scenario | What is Masked? | Resulting Latent Logic |
| :--- | :--- | :--- |
| **I. Clean Physics** | Paddle visible; Ball visible; bounce occurs. | The model learns: "Paddle @ X + Ball @ X $\rightarrow$ Direction Change." |
| **II. The "Miracle"** | Paddle **masked**; Ball visible; bounce occurs. | **Huge Prediction Error.** The model realizes it *lacks information* to predict the ball's path. |
| **III. The "Ghost"** | Paddle visible; Ball **masked**; no bounce. | The model learns: "Action Left $\rightarrow$ Paddle moves Left." |

By comparing Scenarios I and II, the model learns that the pixels in the "Paddle Region" are **conditionally necessary** to predict the pixels in the "Ball Region." This is how it discovers "objects" and "causality" from scratch.

The **action bottleneck** reinforces this discovery. The model must explain the movement of everything in the scene using only $z_t$ (the past) and $a_t$ (the action). The paddle's movement is easy to explain with $a_t$. The ball's movement is much harder to explain with $a_t$ because the ball moves even when $a_t = 0$. The model eventually concludes that $a_t$ has high **mutual information** with the paddle's latents, but low mutual information with the ball's latents. It learns that the action *controls* the paddle, and the paddle *influences* the ball.

### 6.2 Pixel-Space Masking, Latent-Space Prediction

A common point of confusion is where masking occurs. The answer is a "sandwich": the **masking** happens in the pixel/patch space, but the **loss (prediction)** happens in the latent space.

**Step 1: Context (Pixel-Level Masking).** When an image or video frame is fed into the Context Encoder, large chunks of pixels are physically removed. The model is told: *"Here is 20% of the screen. The rest is deleted."*

**Step 2: Target (Latent-Level Selection).** Unlike a standard autoencoder, where the "answer key" is the original deleted pixels, in JEPA the Target Encoder takes the **entire, unmasked image** and turns it into a grid of high-level features (latents). The latents corresponding to the *visible* parts are discarded; only the latents for the *hidden* parts are kept as the target.

**Step 3: Prediction (Latent Space Loss).** The Predictor takes the context latents and the action and tries to guess the target latents. It does not try to guess pixel colors; it tries to guess **feature vectors**.

This "latent prediction" is what gives JEPA its invariance. The encoder learns to map a flickering ball to a stable "Ball" vector and the changing score to a generic "Text" vector. By predicting in the latent space, the model gains the power to focus on signal and discard noise:

| Feature Type | Predictability | JEPA's Treatment |
| :--- | :--- | :--- |
| **Paddle** | High (Directly linked to $a_t$) | **Core Latent:** Becomes a primary "object" in the model. |
| **Ball** | High (Physics-based) | **Core Latent:** Becomes the "dynamic" object. |
| **Score** | Low (Complex logic, delayed) | **Noise:** The encoder "smooths" this out into a constant. |
| **Flickering Pixels** | Zero (Random) | **Discarded:** Completely ignored by the latent space. |

Because the latent space has filtered out the score, when the model is used to plan, the planner is not distracted. It does not think "to get a higher score, I need to change the pixels at the top left." It only sees: "to hit the bricks, I must move the paddle to intercept the ball."

### 6.3 Slot Attention and the Semantic Gap

Performing causal ablation studies requires two prerequisites: (a) a structured latent space with identifiable variables, and (b) a way to auto-generate causal hypotheses. If the latent space is just a single entangled vector (a "black box"), then surgical ablation is impossible because there is no way to know which "bits" represent the paddle and which represent the ball.

**The mapping problem.** In a standard JEPA (like I-JEPA) with a Vision Transformer backbone, the latent space maintains a **topographic map** of the input. If the paddle's pixel location is known, the corresponding patches in the latent space can be ablated. However, this "dumb" spatial ablation fails if the paddle and ball overlap (occlusion).

**The slot solution.** A more sophisticated approach uses **Slot Attention** (or Object-Centric Representations). Instead of one big latent vector, the model maintains several "slots" (discrete buckets that compete for pixels):

1. The model looks at the scene and tries to put different moving clusters into different buckets.
2. It notices that **Slot A** (the paddle) changes whenever $a_t$ changes.
3. It notices that **Slot B** (the ball) changes its velocity vector **only** when its coordinates overlap with Slot A.

The "prior knowledge" here is not a label but the assumption of **locality**: things usually only affect other things when they are near each other.

**Auto-generating causal hypotheses.** In a JEPA-based system, **sensitivity analysis** (latent gradients) replaces human experimental design. The model calculates the gradient of the prediction error with respect to all other latent slots:

$$\frac{\partial \text{Error}(z_{ball, t+1})}{\partial z_{slot, t}}$$

The model discovers that the "Paddle Slot" has a massive influence on the "Ball Slot" only when their spatial coordinates are close. It then "ablate-tests" this link by imagining the future *without* that influential slot to see if the prediction changes.

The following table compares this autonomous workflow to the classical SCM steps:

| Step | Pearlian SCM (Manual) | JEPA (Autonomous) |
| :--- | :--- | :--- |
| **Variable Selection** | You define "Paddle" and "Ball." | **Slots** partition the latent space into candidate variables. |
| **Hypothesis** | You assume $A \to \text{Paddle} \to \text{Ball}$. | **Gradient Attribution** identifies which slots affect each other. |
| **Ablation / Intervention** | You set $X = x$ in the equation. | You **zero-out a Slot** in the predictor's input. |
| **Validation** | You check for statistical significance. | You check for **Prediction Error spikes.** |

### 6.4 Causal Ablation at Inference Time

Once a JEPA world model is trained, it can be validated for causal correctness using a technique sometimes called **Causal Ablation** or **Interventional Latent Rollouts** (using latent masking at inference time to test whether the model has identified the correct causal links).

The procedure: take a trained model, present a scene where the ball is heading toward the paddle, then "zero out" or mask the **Paddle Slot** in the latent space. Issue an action (e.g., "Move Left") and ask the predictor: *"If I press Left, but the paddle 'does not exist' in your latent memory, where does the ball go?"*

| Prediction Result | What it Tells Us About the World Model |
| :--- | :--- |
| **The Ball Bounces** | **Causal Failure:** The model has a shortcut. It thinks the Action $A$ directly causes the Ball to move. It has not realized the Paddle is a required **Mediator**. |
| **The Ball Falls** | **Causal Success:** The model understands the conditional physics. Without the Paddle latent, the Collision Event cannot trigger, and the ball's trajectory cannot change. |

This procedure is the latent-space analogue of Pearl's Level 3 counterfactual query: *"Had the paddle not been there, would the ball have bounced?"* It tests for the **necessity** of the mediator in the causal chain.

---

## 7. The Pearlian Correspondence

### 7.1 Three Bridges: Interventional Noise, Slots, and Latent Masking

JEPA does not "know" it is doing causal inference. However, by using **action-conditioning** (which is an intervention) and **latent masking** (which tests for sufficiency and necessity), it effectively performs **causal discovery**. The following table maps the core correspondence:

| Pearlian Concept | JEPA Implementation | Why It Matters in Breakout |
| :--- | :--- | :--- |
| **$do$-operation** | **Interventional Noise** | Breaks the "telekinetic" illusion that $A$ moves the Ball. |
| **Back-door Path** | **Heuristic D (Follow X)** | The "trap" where the ball's movement is misattributed to the action. |
| **Mediator** | **The Paddle Slot** | The model realizes the action only affects the ball *through* the paddle. |
| **Structural Invariance** | **Latent Prediction** | The physics of the bounce stays the same even if the score or colors change. |

The key insight is that JEPA learns the world is composed of **independent mechanisms**. It does not just learn "what happens next"; it learns *"how $A$ changes the mechanism that determines what happens next."*

### 7.2 The Mathematics of the $do$-Operator

In the Pearlian framework, the $do$-operator is a mathematical surgery on the DAG. In a standard observational setting, suppose $Z$ (Ball position) causes both $X$ (Paddle movement via the heuristic) and $Y$ (Future Ball position):

```mermaid
graph LR
    subgraph "Observational (confounded)"
        Z1["Z (Ball)"] --> X1["X (Paddle)"]
        Z1 --> Y1["Y (Future Ball)"]
    end
```

$$P(X, Y, Z) = P(Z)P(X|Z)P(Y|Z)$$

When we apply $do(X = x)$, we perform **graph surgery**: we delete all incoming arrows to $X$. The variable $X$ is no longer determined by its parents (the Ball $Z$); it is set by an external force.

```mermaid
graph LR
    subgraph "Interventional: do(X = x)"
        Z2["Z (Ball)"] -.->|"deleted"| X2["X (Paddle)"]
        Z2 --> Y2["Y (Future Ball)"]
        E["External Force"] ==>|"sets"| X2
    end

    style E fill:#4a9,stroke:#333
    linkStyle 0 stroke:#ccc,stroke-width:1px,stroke-dasharray:5
```

**The truncated factorization becomes:**

$$P(Y, Z \mid do(X=x)) = P(Z)P(Y \mid Z, X=x)$$

Note that $P(X|Z)$ is gone. The influence of $Z$ on $X$ has been removed.

**Soft interventions.** In pure mathematics, the $do$-operator usually sets $X$ to a fixed value. In causal discovery and reinforcement learning, however, "soft interventions" are used. Instead of $X = \text{constant}$, the structural equation $X = f(Z) + \epsilon$ is replaced by:

$$X := \eta, \quad \text{where } \eta \perp\!\!\!\perp Z$$

This is precisely what happens when interventional noise is added to Strategy D. By making the paddle move randomly, the agent decouples the paddle from the ball. In the JEPA gradient, the only way to minimize prediction error is to recognize that the Ball $Z$ moves independently of $X$ unless they collide.

**The adjustment formula.** To find the true effect of the Paddle ($X$) on the Ball ($Y$) without the $do$-operator, one must "control" for the Ball's previous state ($Z$). This is the **Backdoor Criterion**:

$$P(Y \mid do(X)) = \sum_z P(Y \mid X, z) \, P(z)$$

JEPA does this implicitly. The action-conditioned predictor learns the function $P(z_{t+1} \mid z_t, a_t)$. If $z_t$ already contains the information needed to predict the ball's path, the action $a_t$ is ignored for that part of the prediction. The model only "assigns" causal power to $a_t$ for the parts of $z_{t+1}$ that **cannot be explained by $z_t$ alone** (namely, the paddle's movement and the bounce).

The following table summarizes the correspondence:

| Concept | Pearlian Math ($do$) | JEPA Implementation |
| :--- | :--- | :--- |
| **Graph Surgery** | Deleting $P(X\|Z)$ from the factorization. | Adding noise to the "Follow-X" heuristic. |
| **Invariance** | $P(Y\|do(X))$ is stable across environments. | The predictor ignores the score/colors because they are not causal. |
| **Counterfactuals** | $P(Y_{x'} \mid X=x, Y=y)$ | Masking the paddle in the latent space to see if the ball still bounces. |

### 7.3 Identification Limits: Where JEPA Meets the Causal Wall

Even with perfect slots, JEPA faces the same **identifiability** hurdles as any causal learner.

**Markov equivalence.** Observational data can often be explained by multiple DAGs (e.g., $X \to Y$ and $Y \to X$ are observationally identical). Without the $do$-operator (i.e., without acting in the world), JEPA cannot distinguish between "the paddle moving causes the ball to move" and "the ball moving causes the paddle to move" if they always happen simultaneously. Slots identify separate entities, but they do not determine the direction of the arrow between them.

**Unobserved confounders.** In Pearl's framework, if there is a hidden variable $U$ that influences both the Paddle ($X$) and the Ball ($Y$), and $U$ cannot be measured, the effect of $X$ on $Y$ is **non-identifiable** without an intervention. If the game has a hidden "wind" or "difficulty" variable $U$ that changes both the paddle's speed and the ball's bounce angle, JEPA will incorrectly attribute the ball's behavior to the paddle. A Pearlian analyst would use the Backdoor Criterion and, if the path from $U$ cannot be blocked, would declare the effect non-identifiable. JEPA, being a neural network, will simply produce a biased prediction.

**The passive video limit.** The critical nuance is that JEPA "cheats" the observational limit because the **action conditioner** turns passive observation into interventional learning. Every time the agent chooses an action, it is performing a $do(A = a_t)$. This converts the problem from observational causal discovery (hard and often impossible) to interventional learning (much easier). However, if JEPA is trained on **passive video** (e.g., watching a movie of Breakout), it is bound by the same non-identifiability limits as any other observational method. It might learn that the score counter *causes* the ball to disappear, because the score increments at the exact moment the ball hits the top.

The following table compares the formal SCM workflow with JEPA's approach:

| SCM Step | Pearlian Framework (Symbolic) | JEPA Framework (Neural/Slots) |
| :--- | :--- | :--- |
| **1. Specification** | Human draws the DAG $G$ based on domain knowledge. | **Slots** attempt to auto-discover the nodes through prediction loss. |
| **2. Identification** | Check if $P(Y\|do(X))$ is solvable using $do$-calculus. | **Implicit:** The Predictor $P(z_t, a_t)$ *assumes* it can predict the future from the present. |
| **3. Estimation** | Use regression/matching to find the value of the effect. | **Gradient Descent:** Minimize the distance between predicted and target latents. |
| **4. Counterfactuals** | Compute $P(Y_{x} \mid X=x', Y=y')$. | **Latent Rollouts:** The model "imagines" a future where it took a different action $a'_t$. |

**Summary.** Slots solve the **ontology problem** (what are the variables?), but they do not solve the **identifiability problem** (what causes what?). To solve that, JEPA must either: (1) interact with the environment (the $do$-operator), (2) use **temporal priority** (assuming causes must precede effects), or (3) use **structural sparsity** (assuming the simplest explanation is the correct one).

---

## 8. Climbing Pearl's Ladder: Intrinsic Curiosity as Causal Discovery

### 8.1 The Three Rungs of Autonomous Learning

In a standard RL agent, "curiosity" is often just a bonus for visiting new pixels. In JEPA, curiosity is the drive to reduce **epistemic uncertainty in the world model**. Framed in the Pearlian hierarchy, the agent autonomously climbs the three rungs.

**Rung 1: Association (The Boredom of Strategy D).** At first, the agent uses Strategy D. It observes $P(\text{Bounce} \mid \text{Paddle At Ball})$. The JEPA predictor becomes very good at predicting the bounce after thousands of examples. The latent prediction error $\mathcal{L} = \| \hat{z}_{t+1} - \bar{z}_{t+1} \|^2$ drops toward zero. In intrinsic curiosity, a low prediction error means there is nothing left to learn. The "association" is solved. The agent becomes "bored."

**Rung 2: Intervention (The $do$-Operator as Exploration).** The agent notices the **Bricks**. In its latent space, the "Brick Slots" are static. It has no data on what happens if the ball hits them at an angle. The model's internal sensitivity analysis suggests that the Ball Slot *might* influence the Brick Slot, but it lacks data to be sure. To minimize future uncertainty, the agent's policy decides to intervene: $do(A = \text{hit the ball with the edge of the paddle})$. By intentionally changing the angle, the agent breaks the "Follow-X" correlation and observes a new causal chain:

$$A \to \text{Paddle Position} \to \text{Ball Angle} \to \text{Brick Disappearance}$$

```mermaid
graph LR
    A["Action (A)"] --> P["Paddle Position"]
    P --> BA["Ball Angle"]
    BA --> BD["Brick Disappearance"]

    style BD fill:#f66,stroke:#333
```

This is the discovery of a new **edge** in the DAG.

**Rung 3: Counterfactuals (Credit Assignment).** Now the agent can perform "mental rollouts." The ball breaks a brick. The agent asks its JEPA predictor: *"If I had moved the paddle 5 pixels to the right ($a'$), would that brick still be there?"* The model predicts the ball would have missed. This validates the causal link. The agent now "knows" (in its latent weights) that its action was the *cause* of the brick breaking.

| Pearlian Concept | Intrinsic Curiosity in JEPA | The "Breakout" Experience |
| :--- | :--- | :--- |
| **Backdoor Path** | **Spurious Correlation** | "I thought pressing Left always made the ball go Left." |
| **Soft Intervention** | **Exploratory Action** | "Let me try hitting the ball with the *corner* of the paddle." |
| **Information Gain** | **$\Delta$ Latent Prediction Error** | "Wait, I did not expect the ball to speed up after hitting that red brick!" |
| **Causal Sufficiency** | **Latent Slot Stability** | "I do not need to know the score to predict where the ball goes next." |

### 8.2 Strategy D as the Causal Seed

Without Strategy D, the agent is at "Level 0" (Randomness). It never hits the ball, so it never sees a bounce. If it never sees a bounce, it never sees a brick break.

Strategy D provides the **"Causal Seed":**
1. It ensures the agent sees the **Paddle $\to$ Ball** link (Rung 1).
2. Once that link is "boring" (low error), curiosity pushes the agent to Rung 2 ($do$-operations).
3. The $do$-operations reveal the **Ball $\to$ Brick** link.
4. Counterfactuals (Rung 3) allow the agent to plan backward: *"I want to break that top-corner brick. What sequence of bounces causes that?"*

The deep insight is that the agent is not "chasing a high score." It is **chasing a perfect world model.** Mastering the game is a side effect of the agent trying to prove its own DAG is correct.

---

## 9. The CRT Noise Problem and Causal Irrelevance

### 9.1 Why JEPA Walks Away from Noise

Atari games were played on CRT televisions driven by analog video signals. These signals routinely produced **scan-line jitter**: drifting horizontal bands, static interference, and luminance flicker overlaid on the game image. Crucially, these artifacts are generated by the display hardware's signal path, not by the game engine. The ball, paddle, and bricks are entirely unaffected by scan-line noise. Yet a curiosity-driven agent that rewards itself for encountering "surprising" observations might waste all its capacity encoding these shifting patterns, because their positions change unpredictably frame-to-frame. This is the Breakout-native manifestation of the classic "Noisy TV" problem from the RL literature (Burda et al., 2018), and it is the Achilles' heel of prediction-error curiosity.

JEPA solves this because it is **invariance-seeking**. The scan-line artifacts have zero mutual information with the past latent state ($z_t$) or the action ($a_t$). Since the encoder is trained to help the predictor succeed, it eventually decides that the CRT interference is "un-encodable" junk. It maps the scan-line pixels to a constant "null" vector in the latent space. Because a constant is perfectly predictable, the prediction error drops to **zero**. The agent gets bored and walks away.

### 9.2 The Pearlian Equivalent: Exogenous Variables, $d$-Separation, and PIM

In the Pearlian framework, the CRT noise problem is a question of **identifying the boundaries of the causal system.**

**Exogenous noise ($U$).** In Pearl's framework, variables are either endogenous (part of the system, like the Ball and Paddle) or exogenous (external noise sources, like $U$). CRT scan-line jitter is a variable $N_{\text{CRT}}$ where $N_{\text{CRT}} = f(U_{\text{signal}})$: a deterministic function of the analog signal noise, which is itself exogenous to the game engine. There are no arrows from the Action ($A$) to $N_{\text{CRT}}$, and no arrows from $N_{\text{CRT}}$ to the Ball ($S_b$). In the DAG, the scan-line noise is an **isolated node.**

```mermaid
graph LR
    subgraph Causal System
        A["Action (a_t)"] --> P["Paddle"]
        P --> C["Collision"]
        C --> B["Ball (S_b)"]
        B --> Bk["Brick"]
    end

    subgraph Isolated
        U_signal["U_signal (analog noise)"] --> N_CRT["CRT Scan-Lines (N_CRT)"]
    end

    style N_CRT fill:#ff6666,stroke:#cc0000,color:#000
    style U_signal fill:#ff9999,stroke:#cc0000,color:#000
    style A fill:#66bb6a,stroke:#2e7d32,color:#000
    style P fill:#66bb6a,stroke:#2e7d32,color:#000
    style C fill:#66bb6a,stroke:#2e7d32,color:#000
    style B fill:#66bb6a,stroke:#2e7d32,color:#000
    style Bk fill:#66bb6a,stroke:#2e7d32,color:#000
```

The CRT scan-line noise ($N_{\text{CRT}}$) is completely disconnected from the Breakout causal system. No directed path connects $A$ to $N_{\text{CRT}}$ or $N_{\text{CRT}}$ to $S_b$, making them $d$-separated by definition.

**$d$-separation.** Pearl uses the concept of $d$-separation to determine if two variables are independent given the observed data. If $N_{\text{CRT}}$ (scan-line noise) is $d$-separated from $A$ (Action) and $Z$ (State), it is causally irrelevant. JEPA's latent space is essentially a **discovery engine for $d$-connected components.** It only allocates "slots" to variables that are $d$-connected to the agent's agency ($a_t$) or the transition dynamics ($z_{t+1}$).

**The Principle of Independent Mechanisms (PIM).** A core tenet of modern causality (often cited by Scholkopf and Pearl) states that the causal world is composed of independent modules. The "mechanism" of the CRT signal noise is completely independent of the "mechanism" of the Breakout game physics. JEPA's loss function (specifically the information bottleneck) forces it to ignore independent mechanisms that do not help it predict the *consequences* of its own actions.

| Concept | Pearlian Framework (Symbolic) | JEPA Framework (Latent) |
| :--- | :--- | :--- |
| **CRT Noise** | An isolated node $N_{\text{CRT}}$ in the DAG. | A high-entropy, low-mutual-information signal (scan-line jitter). |
| **Why ignore it?** | It is **$d$-separated** from the reward and the action. | It is **unpredictable**, so the encoder "collapses" it to save capacity. |
| **Selection Criterion** | **Faithfulness:** We only care about variables that show causal dependency. | **Predictive Power:** We only care about latents predictable by $a_t$. |
| **The Goal** | Find the **Minimal Causal Circuit.** | Build a **Minimal World Model.** |

### 9.3 The Minimal Causal Circuit

The CRT scan-line jitter is a Faithfulness violation in reverse. In causality, we assume that if two things are correlated, there is a reason. The scan-line noise has *no* correlations with anything else.

By following Strategy D (tracking the ball), the JEPA model is provided with a "Causal North Star." The model observes three tiers of correlation:
1. **Action $\leftrightarrow$ Paddle** (Strong Correlation)
2. **Paddle + Ball $\leftrightarrow$ Bounce** (Conditional Correlation)
3. **Action $\leftrightarrow$ CRT Scan-Lines** (Zero Correlation)

Because JEPA is looking for the "Minimal Causal Circuit" to explain the world, it keeps (1) and (2) and discards (3). JEPA ignores the CRT interference for the same reason a scientist ignores the color of their socks while studying gravity: **it has no causal power within the system being modeled.**

---

## 10. Discussion: Promises and Limits

### 10.1 The Promises

The analysis above identifies several ways in which JEPA performs implicit causal inference:

- **Autonomous causal discovery from raw pixels.** Through slot attention and sensitivity analysis, JEPA discovers the "nodes" (objects) and "edges" (causal links) of a DAG without a human drawing the graph.
- **Implicit Pearlian operations.** Interventional noise implements the $do$-operator; latent masking tests for sufficiency and necessity; the information bottleneck performs implicit $d$-separation.
- **Data-efficient learning.** A focused data collection strategy (Strategy D with dithering) maximizes the density of causal events, dramatically reducing the data needed to learn the transition dynamics.
- **Natural solution to the CRT noise problem.** JEPA's invariance-seeking encoder filters out causally irrelevant variables (like scan-line jitter) without explicit causal reasoning.
- **Curiosity-driven Ladder climbing.** The prediction error signal naturally drives the agent from Rung 1 (Association) through Rung 2 (Intervention) toward Rung 3 (Counterfactuals), without explicit reward shaping.

### 10.2 The Limits

However, JEPA cannot bypass the mathematical laws of identifiability:

- **Markov equivalence.** Observational data alone cannot determine arrow direction. Slots tell the model that the Paddle and Ball are separate *things*; they do not tell it the *direction* of the arrow.
- **Unobserved confounders.** JEPA cannot flag non-identifiability. A Pearlian analyst can declare "this effect cannot be estimated"; JEPA simply produces a biased prediction.
- **The semantic gap.** Without slots or structured latent spaces, causal ablation is impossible. A "flat" latent vector is like trying to perform surgery with a sledgehammer.
- **The passive video limitation.** On non-interactive data, JEPA falls back to purely observational inference with all its limitations.
- **No explicit uncertainty over the DAG.** JEPA does not maintain a distribution over possible causal graphs; it commits to a single predictive model.

### 10.3 The Road Ahead

Recent work on **Causal-JEPA (C-JEPA)** addresses several of these limits through object-level latent interventions, achieving significant improvements on counterfactual reasoning tasks. As architectures evolve toward structured latent spaces with explicit slot-level interaction models, the gap between neural world models and formal causal reasoning may continue to narrow. For the parallel analysis of how these limits manifest in physical robotics, see [JEPA and Causality](JEPA-and-Causality).

---

## 11. Conclusion

JEPA's architecture, when analyzed through the Pearlian lens, reveals a system that performs implicit causal inference at multiple levels. The data collection strategy determines whether the world model encounters the causal events it needs to learn (Section 4). The masking and slot mechanisms discover objects and test causal links without human supervision (Section 6). The mathematical correspondence to $do$-calculus formalizes what the network is "doing" when it conditions on actions and masks latent variables (Section 7). And the curiosity-driven exploration cycle autonomously drives the agent up Pearl's Ladder of Causation (Section 8).

The Atari Breakout case study demonstrates this concretely: the agent discovers objects (paddle, ball, bricks), identifies causal arrows (action $\to$ paddle $\to$ ball $\to$ bricks), tests counterfactuals (masking the paddle to validate the mediator role), and filters irrelevant noise (the score counter, flickering pixels), all without a human-specified DAG.

However, the identification limits (Section 7.3) and the semantic gap (Section 6.3) remind us that JEPA is not a complete causal reasoner. It approximates Rungs 1-2 of Pearl's Ladder natively but reaches Rung 3 only under specific architectural conditions: object-centric slots, active interaction with the environment, and sufficient interventional noise. The promise of JEPA in causality is not that it replaces formal causal reasoning, but that it provides a **connectionist substrate** in which causal structure can emerge from data, interaction, and architectural inductive biases, bridging the gap between learning and reasoning.
