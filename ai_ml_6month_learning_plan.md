# 6-Month AI/ML Learning Plan

**Commitment:** 9 hours/week × 26 weeks ≈ 234 hours
**Suggested split per week:** ~3 hrs theory · ~5 hrs hands-on · ~1 hr notes

**Focus areas:** LLM engineering, RAG, fine-tuning, classical ML, reinforcement learning, agents, AI for code, evaluation and feedback systems, production pipelines.

---

## Month 1 — Foundations: Python ML Stack + LLM Basics

### Week 1 — Python/PyTorch refresher
- **Read/watch:** PyTorch official 60-min blitz; *Deep Learning with PyTorch* (Stevens et al.) chapters 1–4.
- **Build:** train a small transformer on a toy dataset from scratch (no HuggingFace). Goal: understand tensors, autograd, training loops.
- **Deliverable:** GitHub repo with a clean training script + README.

### Week 2 — HuggingFace ecosystem
- **Read:** HF `transformers`, `datasets`, `accelerate` quickstarts; HF NLP course chapters 1–3.
- **Build:** fine-tune a small model (e.g., DistilBERT) for a classification task end-to-end with HF Trainer.
- **Deliverable:** notebook + write-up comparing your from-scratch loop vs. HF.

### Week 3 — LLM fundamentals
- **Read:** *The Illustrated Transformer* (Jay Alammar); Karpathy's "Let's build GPT" video (do the code-along).
- **Concepts to nail:** attention, KV cache, tokenization, decoding strategies (greedy/beam/top-p), context windows.
- **Build:** implement a nanoGPT-style model; generate text; experiment with sampling parameters.

### Week 4 — Prompt engineering basics
- **Read:** Anthropic + OpenAI prompting guides; *Prompt Engineering Guide* (promptingguide.ai).
- **Patterns:** zero/few-shot, chain-of-thought, self-consistency, structured outputs (JSON mode, function calling).
- **Build:** prompt library for 5 common code-related tasks (summarize diff, explain function, generate test, find bug, suggest refactor). Measure outputs across 3 models.

---

## Month 2 — LLM Engineering: RAG + Fine-tuning

### Week 5 — Retrieval & embeddings
- **Read:** Pinecone/Weaviate intro; sentence-transformers docs; "Lost in the Middle" paper (Liu et al.).
- **Concepts:** embedding models, cosine vs. dot product, ANN indexes (HNSW, IVF), reranking.
- **Build:** semantic search over your own codebase using `sentence-transformers` + FAISS.

### Week 6 — RAG systems end-to-end
- **Read:** RAG survey (Gao et al. 2023); LlamaIndex + LangChain core docs (focus on patterns, not API memorization).
- **Patterns:** naive RAG, parent-child chunks, hybrid search (BM25 + dense), HyDE, contextual compression.
- **Build:** RAG over the PyTorch docs; evaluate retrieval quality with hit-rate and MRR.

### Week 7 — Fine-tuning: LoRA / QLoRA
- **Read:** LoRA paper (Hu et al.); QLoRA paper (Dettmers et al.); HF PEFT docs.
- **Concepts:** when to fine-tune vs. prompt vs. RAG; full FT vs. PEFT; quantization (4-bit, 8-bit).
- **Build:** QLoRA fine-tune a 7B model on a small instruction dataset using a single GPU (Colab/RunPod).

### Week 8 — Decision framework: prompt vs. RAG vs. fine-tune
- **Read:** "RAG vs. Fine-tuning" posts (Microsoft, Anthropic blogs); structured-extraction patterns (Instructor, Outlines libraries).
- **Deliverable:** write a 1500-word memo: *"When to prompt, when to RAG, when to fine-tune"* with a decision tree and 3 worked examples.

---

## Month 3 — Classical ML + Reinforcement Learning

### Week 9 — Classical ML refresher
- **Read:** *Hands-On ML* (Géron) chapters on linear/logistic regression, trees, random forests, gradient boosting.
- **Concepts:** bias/variance, regularization, feature importance, calibration.
- **Build:** XGBoost classifier on a tabular dataset; compare against an LLM zero-shot baseline.

### Week 10 — When NOT to use LLMs
- **Read:** "Don't use LLMs for X" blog posts; cost/latency benchmarks.
- **Deliverable:** add a section to your decision memo: *"When classical ML beats LLMs"* (latency, cost, interpretability, structured tabular data).
- **Build:** a hybrid system — classical model gates which inputs go to the LLM.

### Week 11 — RL fundamentals
- **Read:** Sutton & Barto chapters 1–6 (skim); Hugging Face Deep RL course units 1–4.
- **Concepts:** MDPs, value/policy methods, Q-learning, policy gradients, PPO.
- **Build:** train a PPO agent on CartPole or LunarLander with `stable-baselines3`.

### Week 12 — RLHF, DPO, and reward modeling
- **Read:** InstructGPT paper; DPO paper (Rafailov et al.); Anthropic Constitutional AI paper.
- **Concepts:** SFT → reward model → PPO/DPO pipeline; preference data; KL constraints.
- **Build:** DPO fine-tune on a small preference dataset (UltraFeedback subset) using TRL.

---

## Month 4 — Agents + AI for Code

### Week 13 — Agent architectures
- **Read:** ReAct paper; Reflexion paper; "Building effective agents" (Anthropic, 2024).
- **Patterns:** ReAct loop, plan-and-execute, reflection, tool use, prompt chaining vs. agent loops.
- **Build:** a single-agent ReAct loop with 3 tools (web search, code exec, file read) — first without a framework, then with one (e.g., LangGraph or pydantic-ai).

### Week 14 — Multi-agent + orchestration
- **Read:** AutoGen paper; CrewAI / LangGraph docs; "When to use multi-agent" — most teams overuse it, understand why.
- **Build:** a 2-agent system (planner + executor) for a code task. Compare quality vs. a single well-prompted agent.

### Week 15 — AI for code: generation
- **Read:** Codex paper; CodeLlama paper; SWE-bench paper; HumanEval / MBPP overview.
- **Concepts:** repo-level context, fill-in-the-middle, AST-aware retrieval, infilling.
- **Build:** a code-completion tool that uses repo context (RAG over your own repo's AST chunks).

### Week 16 — AI for code: review & dev tooling
- **Read:** how Cursor, Continue, Aider, GitHub Copilot work (architecture blog posts); SWE-agent paper.
- **Build:** an automated PR reviewer — takes a diff, retrieves related code, returns structured review (issues + severity + suggestions). Use JSON schema for outputs.

---

## Month 5 — Evaluation, Feedback Loops, Production

### Week 17 — Offline evaluation
- **Read:** "Evaluating LLMs is a minefield" (Anthropic); HELM paper; LLM-as-judge papers (G-Eval, MT-Bench).
- **Concepts:** task-specific benchmarks, exact-match vs. semantic, pairwise comparison, judge bias/calibration.
- **Build:** an eval harness for your Week 16 PR reviewer using LLM-as-judge + a small golden set.

### Week 18 — Online evaluation & telemetry
- **Read:** "Building LLM apps in production" (Eugene Yan, Chip Huyen blogs); A/B testing for ML; Langfuse / Phoenix Arize docs.
- **Concepts:** logging, tracing, drift detection, online A/B vs. interleaving, user-feedback signals.
- **Build:** instrument your PR reviewer with traces; build a dashboard showing latency, cost, quality scores.

### Week 19 — Feedback loops
- **Read:** "Data flywheels" posts; how Cursor/Copilot use accept/reject signals; active learning basics.
- **Concepts:** implicit (accept/edit/reject) vs. explicit (thumbs up/down) feedback; data curation; closing the loop into eval set or training data.
- **Build:** add a feedback collection layer to your PR reviewer; design how that data would feed back into prompts/eval/fine-tuning.

### Week 20 — Production AI pipelines
- **Read:** Triton Inference Server overview; vLLM docs; "LLM inference economics" posts.
- **Concepts:** serving, batching, KV-cache reuse, quantization for inference, cost per request.
- **Build:** serve one of your fine-tuned models with vLLM; benchmark throughput and latency.

---

## Month 6 — Capstone + Polish

### Weeks 21–23 — Capstone Project
Build a coherent end-to-end project that demonstrates everything learned. Suggested scope:

> **An AI code-review pipeline with risk-tiered review depth.**
> - Classifies incoming PRs by risk (classical ML on metadata: lines changed, files touched, author tenure, test coverage delta).
> - Routes high-risk PRs to a deeper multi-agent review (planner + security agent + style agent), low-risk to a single fast LLM pass.
> - Uses RAG over the repo for context.
> - Has an offline eval suite (golden PRs + LLM-as-judge) and online telemetry.
> - Includes a written architecture doc with trade-off rationale.

### Week 24 — Architecture & trade-off reasoning
- **Practice:** take 3 published AI products (Cursor, Copilot, v0) — write a critique of each architecture: what would you change, why, what are the weaknesses?

### Week 25 — Portfolio + open source
- Polish 2–3 GitHub repos with strong READMEs.
- Make 1–2 meaningful open-source contributions (HuggingFace, LangChain, vLLM, TRL — pick one).
- Write 2 blog posts: the decision-tree memo (Week 8) and the capstone architecture.

### Week 26 — Consolidation
- Review your weekly logs (see below) and write a synthesis: what you'd do differently if starting over, what the deepest lessons were, where your gaps still are.
- Pick 2–3 follow-on topics for your next learning cycle (e.g., distributed training, CUDA kernels, MoE architectures, multimodal).

---

## Tracking your progress

Each week, write a 5-line log:
1. What I learned.
2. What I built (link).
3. What confused me.
4. What I'd ask a senior engineer.
5. How it connects to the bigger picture.

By the end of Month 6 you'll have ~26 entries — a complete record of your journey.

---

## What to skip if time-pressed

If you fall behind, drop in this order: Week 11 (basic RL theory — RLHF in W12 is enough on its own), Week 14 (multi-agent — single-agent is more fundamental), Week 20 (serving — nice-to-have, not core).

**Never skip:** Weeks 5–8 (RAG/fine-tune decision), Weeks 17–19 (eval/feedback — the hardest and most underrated skill), Weeks 21–23 (capstone — this is where it all comes together).
