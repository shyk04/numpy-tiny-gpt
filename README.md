# AlgoMonster LLM Course: What Do You Actually Build, How Much Does It Cost, and Who Should Skip It? (A 36,800-Parameter Tiny GPT in Pure NumPy)

AlgoMonster's "Build a (Tiny) LLM from Scratch" course walks you through hand-building a working mini-GPT in pure NumPy: a 20-word vocabulary, a single attention block, 36,800 total parameters, and a model that runs in your browser. It assumes zero machine learning knowledge, and every component (multi-head attention, layer normalization, GELU, residual connections, causal masking) is written out explicitly rather than hidden behind PyTorch calls.

Two things you should know before reading further, because most coverage of this course leaves them out. First, the training module (Module 5, covering backpropagation and loss functions) is still marked "Coming Soon" on the official course page, so the published material covers the full forward pass but not how the model learns. Second, AlgoMonster doesn't publish a clear, standalone price for this course; its site-wide subscription is priced per plan, and the intro chapters are freely readable. I'll lay out what's confirmed below.

## Plans and pricing at a glance

AlgoMonster started as a coding interview prep platform and has expanded into AI engineering courses, including this LLM course and a Claude Code bootcamp. Its subscription covers the platform, though the course pages I checked are openly accessible and the site doesn't state which parts of the LLM course sit behind a paywall.

Recent checks of AlgoMonster's pricing page (October 2026) put the current plans at:

| Plan | What you get | Price | Billing | Link |
| --- | --- | --- | --- | --- |
| Free | Limited AI assistant usage, community support | $0 | n/a | [Start with the free course intro](https://algo.monster/courses/llm/llm_course_introduction?fpr=li69) |
| Pro | Full platform access | $99 (shown as ~$8.25/mo) | Annual, billed yearly | [See Pro's current annual price](https://algo.monster/subscribe?fpr=li69) |
| Lifetime | Full platform access, one-time payment | $189 (listed against a $378 regular price) | One-time | [Check the Lifetime one-time price](https://algo.monster/subscribe?fpr=li69) |

Three billing caveats worth knowing before you pay:

- **There is no monthly plan.** Paid access means committing to at least a year up front.
- **Prices move around.** A 2026 third-party review found the yearly plan quoted anywhere from $99 to $149, and lifetime access from $189 to $459, depending on when and where it was checked. AlgoMonster's own blog has also listed $119 for the annual plan while its pricing page showed $99. Treat any figure, including these, as that day's price.
- **No published refund policy.** As of October 2026, AlgoMonster's Terms and Conditions page had no refund or cancellation section. Users on its forum have reported unexpected yearly renewals, and one user got a refund by emailing support@algo.monster while another said the same address never replied. If you buy Pro annual, set a renewal reminder. Lifetime access sidesteps the renewal problem entirely.

👉 [View all current plans on AlgoMonster](https://algo.monster/subscribe?fpr=li69)

## What the course actually builds

The pitch is disarmingly honest: the course calls a "small LLM" an oxymoron, since the L stands for Large. What you build is a minimal transformer with a 20-word vocabulary: the, cat, dog, sat, ran, on, mat, house, a, big, small, quickly, slowly, and, is, red, blue, to, PAD, END.

That vocabulary is small enough to trace by hand, but the model exhibits real transformer behavior. After "the cat sat on the", the softmax output assigns "mat" roughly 98% probability. After "the dog ran to the", it predicts "house". Five documented capabilities:

- **Long-range attention**: "the big cat sat on the" → "big mat", remembering "big" from five words earlier
- **Selective attention**: "the red big cat sat on the" → still "big mat", ignoring the color
- **Context awareness**: "the cat and the" → "dog", preferring variety over repetition
- **Pattern completion**: "the small dog ran to the small" → "house"
- **Autoregressive generation**: coherent multi-word output, one token at a time

The training data behind this is deliberately engineered, and the course explains it. There are 64 variations of size-matching sentences ("the big cat sat on the big mat"), color-distractor sentences where color appears but never predicts the outcome, and variety sentences where "the cat and the dog" appears five times more often than "the cat and the cat". The official course page is explicit that these behaviors aren't programmed: attention heads specialized on their own, some tracking size, others learning to ignore color. That emergence-from-data point is something you rarely get at this level of detail in other introductions.

## The architecture, down to the parameter count

This is where the course separates itself from most LLM primers. The assembly chapter itemizes every learned parameter:

| Component | Shape | Parameters |
| --- | --- | --- |
| Token embeddings | (20, 64) | 1,280 |
| Positional embeddings | (10, 64) | 640 |
| W_Q, W_K, W_V, W_O (attention) | 4 × (64, 64) | 16,384 |
| Layer norms (gamma + beta) | 4 × (64,) | 256 |
| Output head (lm_head) | (64, 20) | 1,280 |

The model runs with `d_model = 64`, 4 attention heads, `d_k = 16`, and a context window of 10 positions. At the assembly stage that totals about **19,840 parameters**; once the feed-forward network, a second layer norm, and biases are added, the complete model reaches **36,800**. The course distinguishes these two numbers clearly, which matters if you're following along chapter by chapter and wondering why the totals differ.

One detail most introductory material skips: this model uses **pre-norm** (normalization before the transformation, residual after) rather than the post-norm arrangement in the original 2017 "Attention Is All You Need" paper. The course explains why: pre-norm guarantees attention always receives inputs with mean 0 and standard deviation 1, regardless of what came before. If you've ever wondered why modern GPT-style architectures don't match the paper's diagram exactly, this is the answer.

Everything is implemented in NumPy, with the trained weights loaded as a `tiny_english_gpt.npz` file through Pyodide in the browser. The stated rationale: "it's explicit and clear - no magic hidden in framework abstractions." Production models use PyTorch or JAX for automatic differentiation, but the concepts transfer directly once you've seen the NumPy version.

## How tiny is tiny, really?

| Model | Transformer blocks |
| --- | --- |
| This course's tiny GPT | 1 |
| GPT-2 | 12–48 |
| GPT-3 | 96 |
| GPT-4 | rumored to be 120+ |

The comparison is the point. The course's argument is that the core building blocks are identical across scales, so understanding one block deeply beats skimming a hundred. Early blocks in real models learn part-of-speech patterns, middle blocks learn syntax and semantics, deep blocks learn reasoning and long-range dependencies. Your single block only needs to handle "cat sat on mat" patterns, and it does.

## What's published, and what isn't

The official course page lists five modules:

1. **From Text to Numbers**: tokenization, embeddings, vector similarity
2. **Predicting the Next Word**: matrix multiplication, softmax, a simple next-word predictor
3. **Attention Mechanism**: comparing every word to every other word
4. **The Transformer Architecture**: FFN, LayerNorm, stacked blocks, temperature sampling, autoregressive generation
5. **Training the Model**: backpropagation, loss functions, training vs. inference cost — **marked "(Coming Soon)"**

Module 5 is the gap. As things stand, you learn the forward pass in full detail (from "the cat" to predicting "sat") and run a pre-trained model, but the "how does it learn" chapter doesn't exist yet. If your goal is specifically to understand backpropagation and training loops, this course can't deliver that today. If your goal is understanding what happens inside an LLM at inference time, and why temperature, context length, and repetition loops behave the way they do, the published material covers it.

For readers who want the training piece now, it's worth knowing that an open-source NumPy course on GitHub (inspired by this very curriculum, per its own acknowledgments, alongside Karpathy's nanoGPT) includes a final step that trains the full tiny GPT with real backpropagation and Adam. That's a free complement, not a replacement for the step-by-step explanations here.

## Who this course fits, and who it doesn't

The prerequisites are refreshingly low. You need to write Python functions, loops, and work with lists and dictionaries, plus multiplication, addition, and averages. The course's own framing: "If you've written a web server or built a database-backed application, you have more than enough background." You explicitly do not need linear algebra, calculus, probability theory, PyTorch experience, or any prior neural network knowledge.

It's a good fit if you're a working developer who calls LLM APIs and wants to stop treating them as black boxes, or if you want to finally read "Attention Is All You Need" and have terms like "8-head attention over a 512-dimensional model" and "pre-norm vs post-norm" actually mean something.

Skip it (or at least wait) if you already work with transformers daily, if your immediate goal is training and fine-tuning models, or if you need hands-on experience with production ML frameworks. The 20-word vocabulary and single block are teaching choices, not limitations to complain about, but they do mean you won't touch tokenizer subtleties at real vocabularies or multi-GPU anything.

## FAQ

**Do I need an ML or math background?**
No. The course assumes zero ML knowledge and teaches concepts as they come up. Python basics and arithmetic are the whole prerequisite list.

**Is the course free?**
The introduction and published chapters are freely readable on the site. AlgoMonster doesn't clearly state which future parts of this specific course will require a paid subscription. Its platform-wide plans are Pro at $99/year and Lifetime at $189 per recent checks, but pricing fluctuates and there's no monthly option, so confirm the live figure before paying.

**Is there a refund?**
No refund policy is published as of late 2026. The safest options are starting with the free chapters, or choosing Lifetime to avoid renewal surprises.

**Will this help me debug real LLM applications?**
That's the stated outcome, and the mechanics taught do map to it: you'll understand why models repeat themselves, what temperature does, and why context windows are hard limits. You won't learn prompt engineering or API integration specifically.

## Bottom line

If you can write a Python loop and you've been bothered by not knowing what actually happens between your prompt and the response, this is one of the few courses that takes you from zero to a running transformer with every parameter accounted for, and the published chapters cost nothing to try. Just go in knowing the training module isn't out yet, and that AlgoMonster's paid plans are annual or lifetime with no published refund policy. Start with the free intro, and only consider a paid plan once you know the teaching style works for you.

👉 [Start the Build a (Tiny) LLM from Scratch course](https://algo.monster/courses/llm/llm_course_introduction?fpr=li69)
