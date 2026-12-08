# SOC4180 Robot and AI — Final Study Guide

**Scope: Weeks 7 – 11** (everything after the midterm, which covered weeks 0 – 6).

| Week | Topic |
| --- | --- |
| 7 | Writing a learning problem: the MDP |
| 7b | Learning a table: Q-learning and SARSA |
| 8 | Learning one number: the policy gradient |
| 9 | Big learning: PPO, and testing in new worlds |
| 10 | Planning while moving (MPPI), and copying an expert |
| 11 | Camera and words, and checking your own work |

**Format:** to be announced.

**How to use this guide.** Each week has four short parts:

- **Big idea**: the week in a few sentences.
- **Key formulas**: the few equations to know, with every symbol explained.
- **Numbers to remember**: results from our G1 robot. Know roughly how big
  they are and what they mean; you do not need decimals.
- **Common mistakes**: wrong answers that sound right.

Practice questions with answers are at the end.

---

## The story of the second half

In weeks 0–6 **you** wrote every controller by hand. From week 7 on, you
describe the **problem** and let a computer **learn** the controller.

Each week removes one thing the previous week needed:

| Week | Method | What it needs | What changes next week |
| --- | --- | --- | --- |
| 7 | value iteration | the full rules of the world ($P$) as a table | 7b: learn without $P$ |
| 7b | Q-learning, SARSA | a small table of states | 8: drop the table |
| 8 | policy gradient | one number to tune | 9: a big network |
| 9 | PPO | millions of practice episodes | 10: plan instead of practise |
| 10 | MPPI planning; copying an expert | a simulator, or an expert | 11: see with a camera |
| 11 | camera + words + a check | a way to check the result | — |

**Four questions that describe any method:**

1. **What does it learn?** Values (how good each state is), or the policy (the
   rule for acting) directly, or both.
2. **Does it use a model?** *Model-based*: it can predict or simulate the world.
   *Model-free*: it only learns by trying.
3. **Whose experience does it learn from?** *On-policy*: only its own current
   behaviour. *Off-policy*: any experience, even someone else's.
4. **How is it stored?** A **table** (one box per state) or a **function**
   (a few numbers, or a neural network).

---

# Week 7 — The MDP: writing a learning problem

## Big idea

To learn, the robot needs a clearly written problem, called an **MDP** (Markov
decision process). It has these parts:

| Part | Meaning | For our G1 |
| --- | --- | --- |
| state $s$ | the situation | 71 numbers (joint angles and speeds) |
| action $a$ | what the robot does | 12 numbers, one per leg joint |
| transition $P$ | where an action leads | the MuJoCo simulator |
| reward $r$ | a score for each step | stay up, stay upright, move at the right speed |
| discount $\gamma$ | how much the future counts | 0.99 |

The goal: find the **policy** (the rule "situation → action") that collects the
most reward on average.

**The robot does not see everything.** The full state has 71 numbers, but the
robot only **observes** 42 (things a real sensor can measure: tilt, gyro, leg
angles, leg speeds, last action). It cannot measure its position or height.

**Three design choices** shape what the robot can learn:

- **What it sees**: only what real sensors measure.
- **What it commands**: small **changes** ("residuals") added to a good standing
  pose, so even an untrained robot starts by standing.
- **How often it decides**: 50 times per second. Physics runs 10 steps between
  decisions.

## Key formulas

**Return** (the total reward, with later rewards counting less):
$$G = r_1 + \gamma r_2 + \gamma^2 r_3 + \cdots$$

**Constant reward for ever:** if every step pays $r$, then
$$G = \frac{r}{1-\gamma}$$
Example: $r = 1$, $\gamma = 0.9$ gives $G = 10$.

**How far ahead the robot "looks"** (the effective horizon):
$$H = \frac{1}{1-\gamma}\ \text{steps}$$
$\gamma = 0.99$ gives 100 steps. At 50 decisions per second that is **2 seconds**.

**Value** $V(s)$: the total reward you expect from state $s$ onward.

**Bellman equation** (the most important idea of the week):
$$V(s) = r + \gamma\,V(s')$$
*The value of here = the reward now + the discounted value of where you land.*

**Best action:** $Q(s,a)$ is the value of doing $a$ in $s$, then acting well.
The best policy picks the action with the largest $Q$.

**Value iteration:** start with $V = 0$ and apply the Bellman equation again and
again until the numbers stop changing. It needs the full table $P$.

**End of an episode:** the target for learning is
$$y = r + \gamma\,(1 - \text{terminated})\,V(s')$$

- **terminated** = the robot **fell**: no future reward, so use $y = r$.
- **truncated** = **time ran out** (10 s): the robot could have kept going, so
  keep the $V(s')$ term.

## Numbers to remember

- Standing still for one 10 s episode: total reward **774**. Random actions:
  **26**, and it falls in under 1 second. Always measure these "do nothing" and
  "random" baselines first.
- Episode ends when the robot falls: pelvis below **0.5 m** or tilted more than
  **44°**.
- On the small balance problem, value iteration found by itself the same answer
  as week 4's **capture point**: it saved exactly the states the capture point
  says can be saved (32 %).
- The week 4 walker **falls** inside this environment, because the action range
  is too small and 50 Hz is too slow. With a larger range and 100 Hz it walks.

## Common mistakes

- **Treating "time ran out" as "fell".** Then the robot learns that standing late
  in an episode is worthless.
- **Comparing rewards from different setups.** A 250 Hz episode has more steps
  than a 100 Hz one, so it collects more reward for the **same** walk.
- **The action range limits what can be learned.** If a good behaviour needs
  actions outside the allowed range, no algorithm can find it.

---

# Week 7b — Learning a table from experience

## Big idea

In week 7 we knew $P$ (the rules of the world). Usually we don't. Now the robot
learns only from its own **experience**: "I was in $s$, did $a$, got reward $r$,
and landed in $s'$."

It keeps a **table** $Q(s, a)$: how good each action is in each state. To act,
it picks the action with the largest $Q$.

**Exploration (ε-greedy):** with probability ε, try a random action (explore);
otherwise pick the best one so far (exploit).

## Key formulas

**Q-learning** (after each step):
$$Q(s,a) \leftarrow Q(s,a) + \alpha\big[\,r + \gamma\max_{a'}Q(s',a') - Q(s,a)\,\big]$$

- $\alpha$ = learning rate (how big a step to take)
- the part in brackets = the **error**: "what this step says" minus "what the
  table said"

**SARSA** is the same, except it uses the action it **will really take next**,
$a'$, instead of the best one:
$$Q(s,a) \leftarrow Q(s,a) + \alpha\big[\,r + \gamma\,Q(s',a') - Q(s,a)\,\big]$$

| | Uses in the target | Type | Learns |
| --- | --- | --- | --- |
| **Q-learning** | the **best** next action | **off-policy** | the best possible behaviour |
| **SARSA** | the action it **actually takes** | **on-policy** | the behaviour it really does (mistakes included) |

**Continuous states need bins.** A table needs a row number, so each real number
(e.g. the pole angle) is cut into bins. Number of rows = product of the bin
counts. Example: 6 angle bins × 6 speed bins = 36 rows.

## Numbers to remember

- **Frozen lake:** Q-learning reached the same answer as value iteration
  (reaches the goal **74 %** of the time), but needed **5,000 episodes**.
- **Cliff walk:** Q-learning learns the **short path along the cliff edge** (13
  steps) and falls off more often while learning. SARSA learns a **safer path**
  away from the edge (17–19 steps).
- **Inverted pendulum:** angle alone → fails (25 steps); angle + angular speed
  → balances for the full 1,000 steps; all four numbers → fails again (57 steps,
  too many rows to learn).

## Common mistakes

- **"More information is always better."** Every extra number multiplies the
  number of table rows. Each row then gets less practice. This is the **curse of
  dimensionality**.
- **The angle alone is not enough.** The same angle needs a different push
  depending on which way the pole is moving. The state must include speed.
- **Tables do not scale.** The walking G1 would need about $10^{71}$ rows. That is
  why week 8 drops the table.

---

# Week 8 — Learning one number: the policy gradient

## Big idea

The G1 is shoved sideways. It can save itself by tilting its ankles against the
tilt it feels:
$$a = \theta \times (\text{forward tilt})$$
The robot must **learn the single number $\theta$** (the gain) from reward alone.

Instead of a table, the policy is now a **rule with a knob**. We try values of
the knob, see which gets more reward, and move the knob that way.

**Reward:** +1 for every step it stays up, minus a penalty for tilting, minus a
small penalty for effort.

## Key formulas

**Policy gradient idea:** if an action led to a high reward, make that action
more likely next time.

**What the lab does (parameter search):** try a slightly bigger gain and a
slightly smaller gain on the **same** push, then move toward the better one:
$$\theta \leftarrow \theta + \eta \cdot \frac{(G^+ - G^-)\,\varepsilon}{2\sigma}$$

- $G^+$ = reward with gain $\theta + \sigma\varepsilon$ (a bit more)
- $G^-$ = reward with gain $\theta - \sigma\varepsilon$ (a bit less)
- $\sigma$ = how far apart the two tries are, $\eta$ = step size

In words: *try a bit more and a bit less; move toward the one that paid.*

## Numbers to remember

- **The gain from 0.6 to 4** survives a 75 N shove. Too small (gain 0) or
  too large (gain 8) falls. The best region is a wide "hill".
- **Every gain falls at 80 N**: the ankle strategy itself has a limit.
- **The learned gain ≈ 2** (1.5 to 2.0 over three runs), in about 1 minute. This
  matches the gain an engineer chose by hand in week 7.

## Common mistakes

- **Random noise on every action hurts a balancing robot.** Shaking the ankles 50
  times a second made the robot fall in almost every practice episode, so it
  learned nothing. The fix: keep each episode steady and put the randomness in
  the gain instead.
- **"More gain is better."** No: too much gain over-corrects and falls.
- **The reward is a design choice.** The robot learns whatever the reward pays
  for, even if that is not what you meant.

---

# Week 9 — Big learning: PPO, and new worlds

## Big idea

A real robot policy is a **neural network** with thousands of numbers, not one
gain. The standard algorithm for this is **PPO**. It needs **millions** of
practice episodes, so simulation speed matters.

We tested two PPO policies against a sideways shove:

- **PPO nominal**: trained in one normal world.
- **PPO random**: trained in many worlds with random **friction**, **mass** and
  **motor strength**. This is **domain randomisation**.

Then we tested them in worlds they had never seen (heavier, icy, weak motors).

## Key ideas of PPO (no derivations needed)

- **Actor**: the network that chooses actions.
- **Critic**: a second network that predicts how good a state is, $V(s)$. Used
  only during training.
- **Advantage**: "was this action better or worse than expected?"
  $$A = (\text{what actually happened}) - V(s)$$
- **Clipping**: each update is only allowed to change the policy a little
  (about 20 %), so one bad batch of data cannot ruin it.

## Key formula: why more computers help only so much

Amdahl's law: if a fraction $s$ of the work cannot be shared,
$$\text{best possible speed-up} = \frac{1}{s}$$
Example: $s = 0.05$ gives at most 20× faster, no matter how many computers.

## Numbers to remember

- The two policies trained on **3 million** decisions each (about 16 minutes on
  a 36-core machine; many hours on one laptop core).
- **Normal world:** standing still survives 60 N; PPO survives 80 N.
- **New worlds:** PPO random was the best in **every** world tested, even ones
  slightly outside its training range (e.g. +15 kg on the torso: survives 120 N).
- Week 8's ankle rule did **not** help against a **sideways** shove: it only acts
  on **forward** tilt.

## Common mistakes

- **"Robust" means nothing alone.** Always ask: robust **to what?** A policy is
  only proven in the worlds you actually tested.
- **10 out of 10 does not prove 100 %.** It only shows the success rate is
  probably above about 70 %. And 9 of 10 vs 10 of 10 is **not** a real difference.
- **Running many environments in a loop on one core is not parallel.** You need
  separate processes (or a GPU) to go faster.
- **Simulation ≠ reality.** The **sim-to-real gap** includes delays, sensor
  noise, motor limits, and contact. Each must be added on purpose.

---

# Week 10 — Planning while moving, and copying an expert

## Big idea

**Part 1: planning (MPPI).** No learning at all. Every 40 ms the robot:

1. imagines **64 possible futures** in the simulator (0.4 s ahead),
2. scores each one with a **cost** (low = good),
3. takes a weighted average, favouring the cheap futures,
4. does the first bit of that plan, then plans again.

This is called **model predictive control (MPC)**. It works because MuJoCo can be
restarted from the current state.

**Part 2: copying (behaviour cloning).** The planner is slow (about 90 ms per
decision). So we record what an **expert** does and fit a fast **copy** with
least squares.

| | Learning (weeks 7–9) | Planning (week 10) |
| --- | --- | --- |
| when it thinks | before, for hours | while moving, every step |
| needs | a reward and lots of practice | a simulator of the world |
| new task | retrain | just change the cost |

## Key formula

**MPPI weights** (cheaper futures get more weight):
$$w_k \propto e^{-J_k/\lambda}$$

- $J_k$ = cost of future $k$
- $\lambda$ = temperature. Small $\lambda$: only the best future counts. Large
  $\lambda$: all futures count equally.

**Behaviour cloning:** find the copy that best matches the expert's actions
(least squares, like fitting a line).

**DAgger** improves cloning: run the **copy**, and at the states the copy visits,
**ask the expert** what it would do. Add those to the data and fit again.

## Numbers to remember

- At **150 N**, standing still falls; the planner **survives by stepping**. But
  its feet travel **3 m**: nothing in the cost says "stop".
- The planner takes about **90 ms** per decision, slower than real time.
- **Copying the ankle rule from the tilt** works as well as the expert.
- **Copying from 29 inputs** matched the expert's data almost perfectly, but the
  copy **fell at every push**.

## Common mistakes

- **"A small fit error means a good copy."** No. Test the robot, not the fit.
  The 29-input copy used the wrong clues, made small mistakes, and drifted into
  situations it had never seen (**covariate shift**).
- **The rule for copying:** the expert's action must depend on **what the copy
  can see**, must **not be random**, and must react to the robot (closed loop).
  The planner breaks the first two (it uses hidden information and random
  samples), so it is hard to copy.
- **The cost is the specification.** The robot does exactly what the cost says,
  not what you meant.

---

# Week 11 — Camera, words, and the check

## Big idea

"**Look at the green ball.**" The robot:

1. **Words → colour**: finds a colour word in the sentence. An unknown word (e.g.
   "crimson") → refuse.
2. **Picture → direction**: finds pixels close to that colour, and takes their
   centre.
3. **Turns** its waist toward the ball (a P controller, like week 5).
4. **Checks**: takes another picture and confirms the ball is in the middle.

**The main lesson is step 4.** A check that uses the **same sense** that made a
mistake will **agree with the mistake**. A good check needs a **second,
independent** sense.

## Key formulas

**Pixel → direction:** the camera picture runs from $u = -1$ (left edge) to
$u = +1$ (right edge), with a 90° view, so
$$\text{azimuth} = \arctan(-u)$$
Example: $u = 1$ (right edge) → −45°, turn right.

**Colour distance** of a pixel from the ball's colour (RGB, each 0 to 1):
$$d = \sqrt{(r - r_c)^2 + (g - g_c)^2 + (b - b_c)^2}$$
A pixel counts if $d$ is below a **threshold** (0.25).

**Turning loop:** with gain $g$, the error shrinks each step as
$$\text{error}_\text{next} = (1 - g) \times \text{error}$$

- $0 < g \le 1$: smooth, no overshoot
- $1 < g < 2$: overshoots, then settles
- $g \ge 2$: **unstable**, the error grows

## Numbers to remember

- As shipped: all 8 looks succeed (within 0.3°); the hidden ball and "crimson"
  are correctly refused.
- **Threshold too strict (0.05):** refuses everything. Safe failure.
- **Threshold too loose (0.6), or dim light:** says "done" while up to **40° off**,
  and even "sees" a ball that is **behind** the robot. Dangerous failure.
- A trained neural network was very accurate on red balls (1°) but **28° off** on
  a blue ball, and gave **no warning**.

## Common mistakes

- **"The robot checked, so it is right."** Not if the check uses the same faulty
  detector.
- **Neural networks cannot say "I don't know"** unless trained to. They can be
  **confidently wrong**.
- **A language model** could understand "crimson = red", but it does not remove
  the need for a check.

---

# Formula sheet

| Topic | Formula |
| --- | --- |
| Return | $G = r_1 + \gamma r_2 + \gamma^2 r_3 + \cdots$ |
| Constant reward for ever | $G = r/(1-\gamma)$ |
| How far ahead it looks | $H = 1/(1-\gamma)$ steps |
| Bellman equation | $V(s) = r + \gamma V(s')$ |
| Learning target | $y = r + \gamma(1 - \text{terminated})V(s')$ |
| Q-learning | $Q \leftarrow Q + \alpha[r + \gamma\max Q(s',\cdot) - Q]$ |
| SARSA | $Q \leftarrow Q + \alpha[r + \gamma Q(s',a') - Q]$ |
| Table rows | product of the bin counts |
| Parameter search | $\theta \leftarrow \theta + \eta(G^+ - G^-)\varepsilon/(2\sigma)$ |
| Advantage | $A = \text{actual} - V(s)$ |
| Amdahl's law | best speed-up $= 1/s$ |
| MPPI weight | $w_k \propto e^{-J_k/\lambda}$ |
| Pixel to angle | azimuth $= \arctan(-u)$ |
| Colour distance | $d = \lVert\text{pixel} - \text{colour}\rVert$ |
| Turning loop | error$_\text{next} = (1-g)\,$error; stable if $0 < g < 2$ |

---

# Glossary

- **Action**: what the robot does at one step.
- **Advantage**: how much better an action was than expected.
- **Behaviour cloning**: learning by copying an expert's actions.
- **Covariate shift**: a copy's small mistakes take it to situations it never saw.
- **Critic**: a network that predicts how good a state is (used in training).
- **Curse of dimensionality**: each extra input multiplies the table size.
- **DAgger**: ask the expert what to do in the states the copy visits.
- **Discount $\gamma$**: how much future rewards count (0 to 1).
- **Domain randomisation**: training in many slightly different worlds.
- **Episode**: one try, from start until the robot falls or time runs out.
- **ε-greedy**: usually take the best action, sometimes a random one.
- **MDP**: the written-down learning problem (states, actions, transitions, rewards).
- **MPC / MPPI**: planning a few steps ahead at every decision, then re-planning.
- **Off-policy / on-policy**: learns from any experience / only its own.
- **Policy**: the rule that maps a situation to an action.
- **PPO**: the standard algorithm for training robot policy networks.
- **Return**: the total (discounted) reward of an episode.
- **Reward**: the score for one step.
- **Sim-to-real gap**: the differences between simulation and the real world.
- **State / observation**: the full situation / the part the robot can sense.
- **Terminated / truncated**: the robot fell / time ran out.
- **Value $V(s)$, $Q(s,a)$**: expected total reward from a state / from a state
  and action.

---

# Practice questions (answers at the bottom)

1. Name the five parts of an MDP.
2. Every step pays 1 reward for ever, $\gamma = 0.9$. What is the return?
3. With $\gamma = 0.99$ and 50 decisions per second, how many seconds ahead does
   the robot look?
4. The last step has $r = 1$, $\gamma = 0.9$, $V(s') = 10$. What is the learning
   target if (a) time ran out, (b) the robot fell?
5. Why does the robot observe only 42 numbers when the state has 71?
6. Why are actions "small changes to a standing pose" instead of raw angles?
7. Q-learning: $Q(s,a) = 2$, $\alpha = 0.5$, $r = 1$, $\gamma = 0.9$, and the best
   $Q$ at the next state is 4. What is the new $Q(s,a)$?
8. Which rule walks along the cliff edge: Q-learning or SARSA? Which is on-policy?
9. A table uses 5 bins for angle and 4 bins for speed. How many rows?
10. Why does adding more inputs to a table sometimes make learning worse?
11. In week 8, what single number does the robot learn, and what value did it find?
12. Parameter search: $\sigma = 0.5$, $\eta = 0.01$, $\varepsilon = 1$, $G^+ = 190$,
    $G^- = 170$. How much does $\theta$ change?
13. Why did random noise on every action make the robot fail to learn?
14. In PPO, what is the difference between the actor and the critic?
15. What does "domain randomisation" mean, and why does it help?
16. If 10% of the work cannot be split across computers, what is the best
    possible speed-up?
17. A policy survives 10 of 10 tests. Can you say it never falls?
18. MPPI: what happens to the weights when $\lambda$ is very small? Very large?
19. Why does the MPPI robot keep walking sideways after the shove?
20. The copy matched the expert's data almost perfectly but fell. Give one reason.
21. The camera sees the ball at $u = 0$. Which way should the robot turn?
22. Pixel (0.2, 0.7, 0.1), ball colour (0.1, 0.8, 0.1), threshold 0.25. Is the
    pixel counted?
23. Turning gain $g = 0.5$, starting error 20°. What are the next two errors? Is
    $g = 3$ stable?
24. Why did the check say "done" when the threshold was 0.6?

**Answers.**

1. states, actions, transitions ($P$), rewards, discount ($\gamma$) (plus the start distribution).
2. $1/(1-0.9) = 10$.
3. $H = 100$ steps $= 100/50 = 2$ s.
4. (a) $1 + 0.9 \times 10 = 10$; (b) $1$.
5. a real robot has no sensor for position, height and some other quantities; it only sees what its sensors measure.
6. so that doing nothing (zero action) already means standing; learning starts from a pose that works.
7. target $= 1 + 0.9 \times 4 = 4.6$; new $Q = 2 + 0.5 \times (4.6 - 2) = 3.3$.
8. Q-learning walks the edge; SARSA is on-policy.
9. $5 \times 4 = 20$.
10. each input multiplies the number of rows, so each row gets less practice (curse of dimensionality).
11. the ankle gain $\theta$; about 2.
12. $0.01 \times (190 - 170) \times 1 / (2 \times 0.5) = 0.2$.
13. the shaking ankles made almost every practice episode fall, so there was nothing good to learn from.
14. the actor chooses actions; the critic predicts how good a state is, to judge the actor's actions during training.
15. training in many worlds with random friction, mass and motor strength, so the policy works even when the real world differs from the simulation.
16. $1/0.1 = 10\times$.
17. no; it only suggests the success rate is high (above about 70%).
18. small $\lambda$: only the best future counts; large $\lambda$: all futures count almost equally.
19. the cost has no term that says "stop" or "stay where you started".
20. it learned the wrong clues (the result of the action instead of the cause), so in new situations its small mistakes grew (covariate shift).
21. it does not need to turn: $\arctan(0) = 0°$, the ball is in the middle.
22. $d = \sqrt{0.1^2 + 0.1^2} \approx 0.14 < 0.25$: yes.
23. $10°$, then $5°$; $g = 3$ is unstable ($1 - 3 = -2$, so the error doubles and flips sign).
24. the loose threshold counted wrong pixels, and the check used the same detector, so it agreed with its own mistake.

---

## Final advice

- Know the **big idea** of each week in one or two sentences.
- For each formula, be able to say what each symbol means.
- For each method, know **what it needs** (a model, a reward, an expert, a check).
- Re-run the labs and try to predict what they print.
