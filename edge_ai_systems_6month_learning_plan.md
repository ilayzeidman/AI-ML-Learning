# 6-Month Edge AI Systems Learning Plan

**Companion to:** [`ai_ml_6month_learning_plan.md`](ai_ml_6month_learning_plan.md)
**Commitment:** 9 hours/week × 26 weeks ≈ 234 hours
**Suggested split per week:** ~3 hrs theory · ~5 hrs hands-on · ~1 hr notes

**Why a second plan:** the first plan teaches you the AI/ML stack (models, RAG, fine-tuning, agents, eval). It does **not** teach you the systems side of an Edge AI Principal Engineer role: distributed systems, Kubernetes, cloud (Azure-leaning), hardware acceleration, model optimization for constrained devices, edge orchestration, and architecture/technical-leadership craft. This plan fills that gap.

**Focus areas:** distributed systems, Linux/networking internals, containers & Kubernetes, cloud platforms (Azure/AWS/GCP), hybrid & disconnected operations, AI hardware (CPU/GPU/NPU/FPGA), model compression & inference runtimes, edge fleet orchestration, security & attestation, system design, technical writing, and AI technical foresight.

> Run this plan **in parallel** with the AI/ML plan if you can sustain the load (~18 hrs/week), or **sequentially** after it. Cross-references to the first plan are marked `[AI/ML W##]`.

---

## Month 1 — Systems Foundations

### Week 1 — Distributed systems fundamentals
- **Read:** *Designing Data-Intensive Applications* (Kleppmann) chapters 1–5; "Fallacies of Distributed Computing"; CAP and PACELC primers.
- **Concepts to nail:** consistency models, replication, partitioning, consensus (Raft/Paxos at a high level), idempotency, retries, backpressure.
- **Build:** a tiny replicated key-value store in Python or Go using gRPC; implement leader election with a simple heartbeat.
- **Deliverable:** README explaining the consistency guarantees and failure modes of your KV store.

### Week 2 — Linux & systems performance
- **Read:** Brendan Gregg's *Systems Performance* (skim chapters on CPU, memory, I/O); "The USE method" article.
- **Concepts:** processes/threads, cgroups, namespaces, page cache, syscalls, `epoll`, file descriptors, `/proc`.
- **Build:** profile a misbehaving process on your machine using `perf`, `bpftrace`, `strace`, `iostat`. Write up findings.
- **Deliverable:** a one-page "Linux performance cheat sheet" written from memory at the end of the week.

### Week 3 — Networking for systems engineers
- **Read:** *High Performance Browser Networking* (Grigorik) chapters on TCP, TLS, HTTP/2, HTTP/3; gRPC docs.
- **Concepts:** TCP handshake, congestion control, TLS 1.3 handshake, HTTP/2 multiplexing, gRPC streaming, mTLS.
- **Build:** a gRPC service with bidirectional streaming + mTLS between two containers; capture traffic with `tcpdump` and inspect in Wireshark.
- **Deliverable:** a packet-capture walkthrough showing handshake + a streaming RPC.

### Week 4 — Storage & data at scale
- **Read:** DDIA chapters 6–9; "The Log: What every software engineer should know" (Jay Kreps).
- **Concepts:** B-trees vs. LSM trees, write-ahead logs, replication topologies, eventual consistency, exactly-once semantics, change data capture.
- **Build:** a small append-only log + index in Go/Rust/Python; expose read/write RPCs.
- **Deliverable:** benchmark write throughput vs. SQLite on the same hardware; explain the difference.

---

## Month 2 — Containers, Kubernetes, and Cloud Native

### Week 5 — Container internals
- **Read:** "What is a container, really?" (Julia Evans); Docker docs on storage drivers and networking; OCI runtime spec overview.
- **Concepts:** namespaces (pid, net, mnt, user), cgroups v2, union filesystems, image layers, OCI bundle, `runc` vs. `containerd`.
- **Build:** create a minimal container *without Docker* using `unshare`, `chroot`, and `cgroups` directly.
- **Deliverable:** a script + write-up showing how isolation is achieved at each layer.

### Week 6 — Kubernetes fundamentals
- **Read:** *Kubernetes Up & Running* chapters 1–10; the official "Concepts" docs.
- **Concepts:** Pods, Deployments, ReplicaSets, Services, Ingress, ConfigMaps, Secrets, namespaces, RBAC, scheduling basics.
- **Build:** spin up a local cluster (`kind` or `k3d`); deploy a 3-tier app (frontend, API, Postgres); expose via Ingress; rolling update it.
- **Deliverable:** YAML manifests checked in to a repo with a `Makefile` to bring the whole stack up.

### Week 7 — Kubernetes advanced
- **Read:** "Programming Kubernetes" (Hausenblas & Schimanski) chapters on controllers, CRDs, operators; Kubebuilder docs.
- **Concepts:** CRDs, controller pattern, reconciliation loops, admission webhooks, finalizers, leader election, StatefulSets, DaemonSets.
- **Build:** write a tiny custom controller (Kubebuilder or `controller-runtime`) that reconciles a CRD — e.g., a `ModelDeployment` that spawns a Pod + Service.
- **Deliverable:** the operator running in `kind` with logs showing a full reconcile cycle.

### Week 8 — Cloud-native platform: observability, GitOps, service mesh
- **Read:** Prometheus/Grafana docs; OpenTelemetry overview; Argo CD or Flux quickstart; Istio or Linkerd "concepts".
- **Concepts:** metrics vs. logs vs. traces, RED/USE methods, GitOps reconciliation, sidecars, mTLS in mesh, traffic shifting.
- **Build:** wire Prometheus + Grafana + OpenTelemetry traces into your Week 6 app; manage it with Argo CD from a Git repo.
- **Deliverable:** a Grafana dashboard + a written runbook for one synthetic incident.

---

## Month 3 — Cloud Platforms + Hybrid/Edge Infrastructure

### Week 9 — Azure fundamentals (deep)
- **Read:** Microsoft Learn paths "AZ-104" + "AZ-305" core modules (skim, focus on architecture not exam trivia).
- **Concepts:** Resource Manager, subscriptions/tenants, AAD/Entra ID, VNets, NSGs, Private Link, Managed Identities, AKS, Azure Container Registry.
- **Build:** deploy your Week 7 operator to AKS; use Managed Identity to pull from ACR; expose via Application Gateway.
- **Deliverable:** Bicep or Terraform that provisions the whole stack reproducibly.

### Week 10 — Azure Arc, Azure Stack, Azure IoT Edge
- **Read:** Azure Arc overview docs; Azure Stack HCI docs; Azure IoT Edge architecture; "Jumpstart ArcBox" walkthroughs.
- **Concepts:** projecting on-prem/edge resources into Azure, GitOps on Arc-enabled clusters, IoT Edge runtime, modules, twin/desired state, offline operation.
- **Build:** Arc-enable a local `k3s` cluster; deploy a workload to it via Azure portal + GitOps. Bonus: run an IoT Edge device in a VM with one custom module.
- **Deliverable:** a diagram + write-up on what Arc actually does at the protocol level (agents, outbound connectivity, identity).

### Week 11 — Hybrid & disconnected operations patterns
- **Read:** "Designing for disconnected operation" (Microsoft Specialized Clouds blogs, AWS Outposts/Snow whitepapers, Google Distributed Cloud docs); "Local-first software" (Ink & Switch).
- **Concepts:** intermittent connectivity, store-and-forward, conflict resolution (CRDTs, last-writer-wins), partial autonomy, sync windows, data sovereignty.
- **Build:** an edge service that buffers telemetry locally (SQLite or BadgerDB), syncs in batches when online, and continues serving inference offline.
- **Deliverable:** chaos test — kill the network, verify zero data loss and graceful degradation; document the recovery story.

### Week 12 — Multi-cloud literacy: AWS & GCP equivalents
- **Read:** AWS EKS + IoT Greengrass overview; GCP GKE + Distributed Cloud Edge overview; "Cloud comparison" tables (BigQuery vs. Synapse vs. Redshift, etc.).
- **Concepts:** service mapping across clouds; portability layers (Crossplane, Terraform); where lock-in actually bites.
- **Deliverable:** a 1500-word memo: *"Edge AI on Azure vs. AWS vs. GCP — what's the same, what's actually different, and where would you lose sleep?"*

---

## Month 4 — AI Hardware & Model Optimization

### Week 13 — AI hardware landscape
- **Read:** "Making Deep Learning go Brrr from First Principles" (Horace He); NVIDIA Ampere/Hopper whitepapers (skim); Apple Neural Engine & Qualcomm Hexagon overviews; "A Survey of Accelerator Architectures for Deep Neural Networks".
- **Concepts:** roofline model, memory bandwidth vs. compute, FP32/FP16/BF16/INT8/FP8/INT4, tensor cores, NPU/DSP/FPGA trade-offs, PCIe vs. NVLink, unified memory.
- **Build:** profile a small model on CPU and (if available) GPU using `torch.profiler` and Nsight; identify whether it's compute- or memory-bound.
- **Deliverable:** a roofline plot for your model on at least two hardware targets.

### Week 14 — Quantization deep dive
- **Read:** "A Survey of Quantization Methods for Efficient Neural Network Inference" (Gholami et al.); GPTQ, AWQ, SmoothQuant papers; `bitsandbytes` and `llama.cpp` quantization docs.
- **Concepts:** PTQ vs. QAT, symmetric vs. asymmetric, per-tensor vs. per-channel vs. per-group, calibration, outliers, mixed-precision.
- **Build:** quantize a 7B model with three methods (e.g., GPTQ, AWQ, GGUF Q4_K_M); benchmark perplexity, latency, memory on the same hardware.
- **Deliverable:** a table of the trade-offs and a paragraph recommending which to use for an edge appliance with 16 GB RAM.

### Week 15 — Pruning, distillation, sparsity
- **Read:** "The Lottery Ticket Hypothesis" (Frankle & Carbin); "DistilBERT" paper; NVIDIA's 2:4 structured sparsity docs.
- **Concepts:** unstructured vs. structured pruning, magnitude vs. movement pruning, knowledge distillation (logits, hidden states, attention), sparse kernels, when sparsity actually wins on real hardware.
- **Build:** distill a small student from a larger teacher on a focused task (e.g., classification or extraction); compare to a quantized version of the teacher.
- **Deliverable:** notebook + writeup: "When does distillation beat quantization, and vice versa?"

### Week 16 — Inference runtimes
- **Read:** ONNX Runtime architecture docs; TensorRT, OpenVINO, TFLite, ExecuTorch, MLC-LLM, llama.cpp design docs; "vLLM" and "TGI" papers/blogs (revisit from `[AI/ML W20]`).
- **Concepts:** graph optimizations, kernel fusion, execution providers, dynamic shapes, KV cache management, speculative decoding, paged attention.
- **Build:** export a model to ONNX; run it with ONNX Runtime CPU, then with at least one accelerator EP (CUDA, OpenVINO, or DirectML); compare to PyTorch eager.
- **Deliverable:** a small CLI tool that takes a HF model and benchmarks it across 3 runtimes and reports tokens/sec, p50/p99 latency, and memory.

---

## Month 5 — Edge AI Systems in Production

### Week 17 — Edge fleet orchestration
- **Read:** KubeEdge, K3s, MicroK8s, Akri, Fleet (Rancher) architecture docs; "Operating Kubernetes at the edge" talks (KubeCon).
- **Concepts:** lightweight control planes, intermittent connectivity, device plugins, node taints for hardware classes, multi-cluster fleet management, single-node clusters.
- **Build:** simulate a 10-node "fleet" with `k3d` or `kind`; label nodes by hardware class; schedule different model variants per class; roll out a config change to all of them with Fleet or Argo CD.
- **Deliverable:** a one-page architecture diagram of the fleet + the GitOps repo.

### Week 18 — Model lifecycle on the edge
- **Read:** "MLOps at the edge" (Microsoft + Google blogs); ExecuTorch on-device update flows; OSTree / A/B partition update strategies; OTA update best practices (Mender, RAUC).
- **Concepts:** signed model bundles, A/B partitions and atomic rollback, canary fleets, staged rollouts, version skew with the surrounding application.
- **Build:** a "model registry → fleet" delivery pipeline: a new model version triggers a canary deploy on 10% of (simulated) devices, with auto-rollback on quality regression (use your `[AI/ML W17]` eval harness as the gate).
- **Deliverable:** the pipeline running end-to-end with a forced rollback demo.

### Week 19 — Edge telemetry, drift, and data flywheel
- **Read:** "Monitoring ML in production" (Chip Huyen); drift detection libraries (Evidently, NannyML); "Data flywheels" revisited from `[AI/ML W19]` but for fleets.
- **Concepts:** sampling strategies on bandwidth-constrained links, privacy-preserving telemetry, federated evaluation, drift on distributions you can't see directly.
- **Build:** add telemetry sampling + a drift signal to your Week 17 fleet; visualize per-cluster quality drift in Grafana.
- **Deliverable:** a written "data flywheel design" for a disconnected appliance — what gets shipped back, when, and how it improves the next model.

### Week 20 — Security & trust for edge AI
- **Read:** "Hardware Root of Trust" primers; TPM 2.0 basics; Confidential Computing overview (Intel SGX/TDX, AMD SEV, Azure Confidential VMs); SLSA and supply-chain security; Sigstore/cosign; model signing proposals.
- **Concepts:** measured boot, remote attestation, sealed secrets, signed images & SBOMs, model provenance, threat modeling for an appliance you ship to a customer's data center.
- **Build:** sign a container image and a model artifact with `cosign`; verify them in an admission webhook before they can run on your fleet.
- **Deliverable:** a STRIDE threat model for a hypothetical edge AI appliance + the mitigation list mapped to controls you actually built.

---

## Month 6 — Architecture, Leadership, and Capstone

### Week 21 — System design at scale (study real architectures)
- **Read:** the architecture sections of these public write-ups: Tesla Dojo / FSD compute, Apple Private Cloud Compute, Azure OpenAI Service, AWS Outposts, Cloudflare Workers AI, Anthropic's serving stack (any public talks), Meta's LLaMA inference infra.
- **Practice:** for each, write a 1-page critique: what trade-offs did they make, what would you have done differently, what are the weaknesses?
- **Deliverable:** a short "patterns I see across edge & specialized cloud architectures" memo (≤2000 words).

### Week 22 — Technical writing & RFCs
- **Read:** "Writing One-Pagers" (Stripe / Amazon style); "Scaling Engineering Organizations" (Will Larson) sections on RFCs; example public RFCs (Rust RFCs, Kubernetes KEPs, Oxide RFDs).
- **Practice:** rewrite your Month 4 quantization memo and Month 5 fleet design as proper RFCs with: context, goals, non-goals, options considered, decision, risks, rollout, open questions.
- **Deliverable:** 2 polished RFC documents in your repo (`/rfcs/`).

### Week 23 — AI technical foresight (becoming the trusted source)
- **Practice:** build a *durable* personal radar — not a one-time list.
  - **Inputs:** arXiv-sanity / HF Daily Papers, key blogs (Anthropic, OpenAI, Google DeepMind, Microsoft Research, NVIDIA, Hugging Face, Together, Modal, vLLM project, llama.cpp, ExecuTorch), conferences to track (NeurIPS, ICML, MLSys, OSDI, ASPLOS, KubeCon).
  - **Filter:** *practical impact for Edge AI specifically* — hardware acceleration, model compression, on-device inference, multi-tenant inference, agent systems on constrained devices.
  - **Cadence:** 30 min/day skim → 1 hr/week synthesis → monthly internal note.
- **Deliverable:** a written radar process + your first monthly "Edge AI signals" note (5 trends, why each matters, what it would change for your architecture).

### Weeks 24–25 — Capstone: design (and partially build) an Edge AI Platform
> **Brief:** Design an Edge AI inference & lifecycle platform for a fleet of customer-managed appliances that run partially disconnected. It must:
> - Run heterogeneous hardware (CPU-only, GPU, NPU) and select the right model variant per node.
> - Pull signed model bundles from a central registry, with A/B partitions, canary, and auto-rollback.
> - Continue serving inference offline; buffer telemetry; sync when online.
> - Provide attestation that only signed images and signed models are running.
> - Expose a control-plane API (Azure-Arc-style projection into a cloud control plane) for ops.
> - Have an offline eval gate (reuse `[AI/ML W17–W19]`) that blocks bad rollouts.
>
> **Two-week split:**
> - **Week 24 — Design.** Write the architecture document: components, data flows, API shapes, failure modes, threat model, scaling story, costs. Include diagrams. Aim for something you'd hand to a peer principal engineer.
> - **Week 25 — Build a vertical slice.** Implement *one* end-to-end flow on `k3d`/`kind`: signed model bundle → registry → Arc-style controller → fleet rollout → eval gate → rollback. It does not need to be production; it needs to prove the design.
>
> **Deliverable:** the design doc + a runnable demo + a 10-minute talk you record to camera explaining the architecture. (Recording yourself is the practice for "presenting to leadership".)

### Week 26 — Synthesis & next cycle
- Re-read your weekly logs (same 5-line format as the AI/ML plan).
- Write a "what I'd do differently" reflection.
- Pick the 2–3 deepest gaps for the next cycle. Likely candidates: CUDA / kernel programming, compiler stacks (MLIR, Triton, TVM), confidential computing in depth, federated learning, formal verification of distributed protocols, leadership/communication craft.

---

## Tracking your progress

Use the same 5-line weekly log as the AI/ML plan:
1. What I learned.
2. What I built (link).
3. What confused me.
4. What I'd ask a senior principal engineer.
5. How it connects to the bigger picture (and to the AI/ML plan).

By the end of Month 6 you'll have ~26 entries here plus ~26 from the AI/ML plan — together a complete skill record across the AI stack *and* the systems stack.

---

## What to skip if time-pressed

If you fall behind, drop in this order:
- Week 12 (multi-cloud literacy — read after Azure is solid).
- Week 15 (pruning/distillation — quantization in W14 covers ~80% of what edge needs in practice).
- Week 8 GitOps/mesh deep-dive (you can get by with Argo CD + bare Prom/Graf for a long time).

**Never skip:**
- Weeks 6–7 (Kubernetes — non-negotiable for the JD's 3–5 yrs K8s requirement).
- Week 11 (disconnected operations — this is the *defining* concern of the role).
- Week 14 (quantization — the single highest-leverage edge AI skill).
- Week 20 (security & attestation — table stakes for customer-managed hardware).
- Weeks 24–25 (capstone — where systems + AI come together).

---

## How this plan pairs with the AI/ML plan

| AI/ML plan teaches | This plan teaches |
|---|---|
| How models work | What hardware they run on, and how to make them fit |
| RAG, fine-tuning, agents | How to ship and operate them on customer hardware |
| Eval & feedback loops | How to run those eval gates inside a fleet rollout pipeline |
| `vLLM` for inference (W20) | ONNX Runtime / TensorRT / OpenVINO / llama.cpp on heterogeneous edge HW |
| AI for code & dev tooling | The platform those tools eventually live on |
| A capstone code-review pipeline | A capstone *edge platform* that could host pipelines like that one |

Run them together and you cover both halves of the Principal Edge AI role: **the AI** and **the AI platform**.
