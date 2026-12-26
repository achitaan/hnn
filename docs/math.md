# The math inside the brain

25 December 2026.

Almost everything the brain does is one calculation repeated many times: add up the incoming signals, let the total fade with time, and send a signal on if it passes a limit. Learning means nudging the strength of the connections that were just used.

Numbers in square brackets point to the papers at the end. Links to code go to the exact line in the version explained here, commit 339dc3f. Round 3 (PR 60) added skills around it and left the neuron, the attention and the Sorter as they are here.

## Worked example: is the apple cold?

I ran this on one raised brain (seed 1, the version on main) and recorded every signal. It had first been told “i see an apple .” and “i see a coffee .”, so it had two things in mind.

**1. Work out what each word is doing.** Every clue about a word adds its connection strengths to each possible role, and the biggest total wins. The totals were 6.77 for apple as the thing and 7.11 for cold as the quality. The sentence as a whole scored 18.27 as a yes-or-no question, against 16.20 for the runner-up.

**2. Remember how the things feel.** Strengths run from 0 to 1.

| Thing | Cold | Hot |
| --- | --- | --- |
| Apple | 0.639 | 0.361 |
| Coffee | 0.209 | 0.791 |

**3. Pay attention to the apple.** The apple’s detector neuron gets one signal from the apple’s place in memory, at 2.3746 ms, and one from the question, at 3.1556 ms. Each adds 0.86. By the time the second arrives, the first has faded a little:

```math
V = 0.86\,e^{-(3.1556-2.3746)/7.98975} + 0.86 = 1.640 \;\ge\; 1.415
```

That is over the limit, so the neuron fires. The coffee’s detector never gets both signals together. One signal alone is 0.86, which is under the limit, so it stays silent. Attention came out as 1.0 on the apple and 0.0 on the coffee.

**4. Bring up the apple’s qualities.** With the apple selected, its stored qualities can pass. The cold neuron fired at 6.27 ms with a voltage of 1.582 against a limit of 1.415.

**5. Decide.** The two strongest thoughts were smooth and hard, not cold. In that case a rule written by hand compares the two opposites directly: cold 0.639 is more than hot 0.361, so the answer is yes ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/conversation/conversation.py#L1023)).

**6. Say it.** Each next word is again the one with the biggest total. For the first word, “yes” had 62.6 and the runner-up “the” had 54.3. The reply was “yes , the apple is cold .”

## The neuron

Picture a leaky bucket. Signals pour in, the level leaks away, and when it reaches the rim the neuron fires and empties.

**The leak.** After a gap of Δt milliseconds, the voltage V has faded towards its resting level, which is 0 by default ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L490)):

```math
V \leftarrow V_{rest} + (V - V_{rest})\,e^{-\Delta t/\tau_m}
```

**The input.** An arriving signal adds the strength w of its connection. The gain g is a volume knob for a whole group of connections ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L519)):

```math
V \leftarrow V + g\,w
```

**The firing.** The neuron fires when V reaches the limit θ. Then V drops, the limit jumps up, and the neuron rests briefly ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L558)):

```math
V \ge \theta \;\Rightarrow\; V \leftarrow -0.35,\quad \theta \leftarrow \theta + 0.45
```

**The tiring.** The raised limit sinks back to normal, so a neuron that just fired is harder to fire again for a while ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L496)):

```math
\theta \leftarrow \theta_{base} + (\theta - \theta_{base})\,e^{-\Delta t/\tau_\theta}
```

| Default value | Setting |
| --- | --- |
| Leak time τ_m | 18 ms |
| Limit θ_base | 1.0 |
| Time for the limit to sink back, τ_θ | 65 ms |
| Rest after firing | 3 ms |

These are [the defaults](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/network.py#L341). Many groups of neurons use their own. The attention detectors, for example, leak in about 8 ms.

**Compared with the papers.** A limit that jumps with each spike and then decays is the adaptive neuron described in \[1\]. That paper moves time forward in fixed steps and trains with backpropagation. Ours does neither: it jumps from one signal to the next and works out the fading in between exactly, which is the event-driven method reviewed in \[2\].

## Attention

Attention picks which thing in mind the sentence is about.

**Contrast first.** When two or more things are in mind, each quality x is compared with the average over all of them, so what sets a thing apart stands out ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/transformer/spiking_transformer.py#L1966)). For everything except looks:

```math
k = 0.42\,x + 0.58\cdot\frac{1}{1+e^{-(x-\bar{x})/0.14}}
```

The apple’s cold went from 0.639 to 0.746 this way, because the coffee next to it is hot.

**Strong means early.** A key k of at least 0.36 becomes a spike, and a stronger one comes sooner ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/transformer/spiking_transformer.py#L2919)). Tiny extra delays keep any two spikes apart:

```math
t = 1 + 6.5\,(1-k)\ \text{ms}
```

**Two signals must meet.** A detector fires only if the key and the question arrive close together, because one alone gives 0.86 and the limit is about 1.42 ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/transformer/spiking_transformer.py#L1135)):

```math
0.86\,e^{-\Delta t/8} + 0.86 \ge 1.42
```

**The winner silences the rest.** The first thing selected switches on neurons that push the others down by 2.5 ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/transformer/spiking_transformer.py#L1159)).

**The score.** The number of spikes n, with a bonus for an early first spike, then divided by the total over all things ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/transformer/spiking_transformer.py#L3049)):

```math
s = n\,(1 + 0.8\,e^{-t_{first}/12})
```

In the example the apple was called by name, so the question was matched to its place in memory and not to a quality. A question like “which one is cold?” goes through the quality keys.

**Compared with the papers.** An ordinary transformer \[4\] uses this formula:

```math
\mathrm{softmax}\!\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V
```

Ours keeps the idea of keys, questions and values, but uses spike timing and a race instead of multiplying and softmax. The wiring and the numbers above were set by hand, not learned. That stronger inputs fire earlier comes from \[3\]. That a thalamus-like gate acts as a searchlight comes from \[5\]. The exact formulas are our own.

### Is it really that simple?

Yes. Attention here is a small choice, and much less than what a transformer does with the same word.

| | This brain | A transformer [4] |
| --- | --- | --- |
| What it chooses from | At most 4 things in mind | Every word it has read, often thousands |
| How it chooses | One winner takes all | A blend of all, weighted by softmax |
| What each "head" looks at | Six kinds, set by hand: looks, touch, taste, sound, place, action | Learned |
| How often | Once a question, and a second step for "next to" | Many heads in many layers, for each word |

So it is closer to looking something up than to a language model's attention. It does well where that is enough: with few things in mind the choice is easy, and other circuits have already worked out what the words are doing. In ten-turn conversations about its own world the brain gets 96% of turns right and Qwen3.5-9B 86%; in school science it guesses (28% on easy questions) and Qwen gets 99.5% ([against_qwen.md](against_qwen.md)). Open conversation would need attention over many more items that learns what to look for.

A version that learns from lessons what the words of a question mean exists (`gpt-train --learned-attention`): 95.4% of objects chosen rightly, against 98.1% wired by hand (`results/fair_final_learned_attention.json`, `fair_final_wired.json`).

## How it learns

There are four learning rules and one nightly tidy-up. None of them uses backpropagation.

### 1. Timing (STDP)

If one neuron fires just before another, the connection between them gets stronger. If it fires just after, the connection gets weaker ([stronger](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L633), [weaker](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L539)):

```math
\begin{aligned}
\text{before: } \Delta w &= +\eta\,A_{+}\,x\,(w_{max}-w)\\
\text{after: } \Delta w &= -\eta\,A_{-}\,y\,(w-w_{min})
\end{aligned}
```

Here η is the learning speed, and x and y are fading memories of the last spikes (18 and 22 ms by default). The brackets make changes shrink as a connection nears its top or bottom. While the senses are trained, A₊ is 1.30 and A₋ is 0.40 ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/connectome.py#L1095)).

**Compared with the papers.** The timing rule is the one modelled in \[6\]. In \[7\] weakening depends on the current strength but strengthening does not; ours limits both. Some of our memory connections get stronger in either order, as measured in the hippocampus in \[8\], but our window is much shorter than the one measured there. We also weaken inputs that stayed silent while a neuron fired.

### 2. Learning from mistakes (the Sorter)

The Sorter picks word roles, sentence types and the next word to say. It adds up the strengths of all clues c for each kind k, and the biggest total fires first ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/conversation/sorting.py#L91)):

```math
\text{total}_k = \sum_{c} w_{c,k}
```

It learns only when it was wrong or won by less than 1.5. Then the clues’ connections to the right kind go up and those to the wrong kind go down, using the timing rule above.

I taught an empty one that two clues mean “yes-or-no question”, three times:

| Strength per clue | Start | Lesson 1 | Lesson 2 | Lesson 3 |
| --- | --- | --- | --- | --- |
| To the right kind | 0.500 | 0.545 | 0.586 | 0.623 |
| To the wrong kind | 0.500 | 0.457 | 0.417 | 0.381 |

**Compared with the papers.** Learning only from mistakes and narrow wins, by raising the right class and lowering the wrong one, is the family of methods in \[11\]. They calculate the ideal step size; ours comes out of spike timing. In practice 30% of the clues are dropped at random, which is close to dropout \[12\].

### 3. Learning from reward

This is used for choosing tools and help. The brain compares what it got with what it hoped for, and shares the difference over the active inputs a ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/tool_use.py#L106)):

```math
\Delta w = r\,\frac{a}{\sum a^2}\,(\text{reward} - \text{hope}),\qquad r = \max\!\left(\tfrac{1}{2+n},\,0.02\right)
```

Here n is how often that input was used, so it learns fast at first and then settles. With a reward of 1 three times in a row, the hope went 0.681, 0.788, 0.860, 0.905.

**Compared with the papers.** Dopamine neurons signal this kind of difference between expected and actual reward \[13\]. Dividing by the size of the input is the normalised LMS filter from engineering \[14\]. In our code this step is ordinary arithmetic; only the hope itself is read from spikes.

### 4. Running averages (word meanings)

Each word keeps an average of how things felt when it was heard ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/shared/words.py#L117)):

```math
\text{seen} = \tanh\!\left(\frac{2\,(\text{felt}-\text{usual})}{\text{spread}}\right),\qquad
\text{link} \leftarrow \text{link} + r\,(\text{seen}-\text{link})
```

The rate r is 1 divided by the times heard, but never under 0.02. After 60 hearings, “cold” has a link of −0.905 to warmth, so it clearly means not warm. This part uses no spikes and the formula is our own.

### The nightly tidy-up

During sleep, connections are multiplied by about 0.98 and very weak ones by about 0.64, so noise fades and strong memories stay ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/connectome.py#L1270)). A second rule scales a neuron’s inputs towards a target total ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/engine/spiking_core.cpp#L793)).

**Compared with the papers.** The idea that sleep turns connections back down is from \[10\], and the idea of scaling all of a neuron’s inputs in proportion is from \[9\]. The numbers are ours.

## Cause and effect, planning and choosing

### What will happen if I do this?

Each feeling, such as warmth, is spread over five cells with favourite values from 0 to 1. A cell responds more the closer the felt value v is to its favourite b ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/consequences.py#L157)):

```math
\text{response} = e^{-(v-b)^2/(2\cdot 0.14^2)}
```

Those cells and the action together push six outcome cells: “stays the same”, or ends at 0, 0.25, 0.5, 0.75 or 1. The first to fire is the prediction ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/consequences.py#L229)). These are the firing times for the apple’s warmth:

| Action | Stays | 0 | 0.25 | 0.5 | 0.75 | 1 | Prediction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heat | 89 ms | 87 | 87 | 89 | 87 | **80** | Fully hot |
| Cool | 90 ms | **80** | 88 | 87 | 87 | 87 | Fully cold |

It learns with the timing rule, and only when the right outcome did not come at least 3 ms ahead of the wrong ones ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/consequences.py#L210)).

### Which plan is best?

The planner tries every plan of one or two steps in its head, up to 16 times. It shakes the feelings a little each time, with random noise of size 0.10. Trust is how often the plan worked, counting each try by how sure the prediction was ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/planning.py#L96)):

```math
\text{trust} = \frac{1}{16}\sum_{\text{tries that worked}} \text{sureness}
```

The most trusted plan wins, and ties go to the shorter one. In conversation every action it knows counts as fully sure.

I asked “how do i make the apple hot ?”. Heating got a trust of 1.0. Dropping, soaking and cooling got 0.0. Cooling and then heating also got 1.0 but is longer, so the answer was “heat it .”

**Compared with the papers.** Judging plans by running a learned model many times with chance in it is the approach in \[15\]. That paper uses a group of neural networks to represent doubt. Ours uses one spiking circuit and adds the noise itself.

### Which kind of help should I use?

For tools, the notebook or asking a person, it takes the option with the highest worth ([code](https://github.com/achitaan/hnn/blob/339dc3fe25bee3b88eba4bd2c06dae8ad2d05258/neurogenesis/brain/choosing.py#L133)). The hope comes from the reward rule above, and cost is the usual number of acts it takes:

```math
\text{worth} = \text{hope} - 0.002\cdot\text{cost}
```

The small price of 0.002 per act is our own choice.

## References

I opened a page for each of these: the full paper for some, only the abstract or summary page for others (marked).

1. Bellec and others, 2018. [Long short-term memory and learning-to-learn in networks of spiking neurons](https://arxiv.org/pdf/1803.09574). Neurons with an adapting limit.
2. Brette and others, 2007. [Simulation of networks of spiking neurons: a review of tools and strategies](https://arxiv.org/pdf/q-bio/0611089.pdf). Event-driven simulation.
3. Thorpe, Delorme and VanRullen, 2001. [Spike-based strategies for rapid processing](https://sccn.ucsd.edu/~arno/mypapers/ThorpeSpiking_Neurons.pdf). Stronger inputs fire earlier.
4. Vaswani and others, 2017. [Attention is all you need](https://arxiv.org/html/1706.03762v7). Transformer attention.
5. Crick, 1984. [Function of the thalamic reticular complex: the searchlight hypothesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC345636), PNAS 81. Abstract only.
6. Song, Miller and Abbott, 2000. [Competitive Hebbian learning through spike-timing-dependent synaptic plasticity](https://link.springer.com/article/10.1038/78829), Nature Neuroscience 3. Abstract only.
7. van Rossum, Bi and Turrigiano, 2000. [Stable Hebbian learning from spike timing-dependent plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC6773092), Journal of Neuroscience 20.
8. Mishra, Kim, Guzman and Jonas, 2016. [Symmetric spike timing-dependent plasticity at CA3–CA3 synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC4869174), Nature Communications 7.
9. Turrigiano and others, 1998. [Activity-dependent scaling of quantal amplitude in neocortical neurons](https://ideas.repec.org/a/nat/nature/v391y1998i6670d10.1038_36103.html), Nature 391. Abstract only.
10. Tononi and Cirelli, 2014. [Sleep and the price of plasticity](https://pmc.ncbi.nlm.nih.gov/articles/3921176/), Neuron 81.
11. Crammer and Singer, 2003. [Ultraconservative online algorithms for multiclass problems](https://www.jmlr.org/papers/v3/crammer03a.html), JMLR 3. Abstract only.
12. Srivastava and others, 2014. [Dropout: a simple way to prevent neural networks from overfitting](https://www.jmlr.org/papers/v15/srivastava14a.html), JMLR 15. Abstract only.
13. Schultz, Dayan and Montague, 1997. [A neural substrate of prediction and reward](https://pubmed.ncbi.nlm.nih.gov/9054347/), Science 275. Abstract only.
14. Wikipedia, [Least mean squares filter](https://en.wikipedia.org/wiki/Least_mean_squares_filter), the part on the normalised version. This one is an encyclopedia page, not a paper.
15. Chua and others, 2018. [Deep reinforcement learning in a handful of trials using probabilistic dynamics models](https://arxiv.org/abs/1805.12114). Abstract only.
