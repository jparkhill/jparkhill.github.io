---
published: true
layout: post
title:  "The meta-harness manifesto"
comments: true
categories: [AI economy]
---

There is huge heterogeneity in "AI leverage per person," which is somewhat to be expected. At the top end, you have the [Levent Alpöges](https://alpo.ge/) of the world, and at the bottom, the 99% of people who find no occasion to use AI in their everyday lives. This is a little depressing, since Fable/Neon are basically like having Einstein at your disposal. In the middle, you have vibe coders, who live out of harnesses and subscription plans. They are the median people getting something out of AI, and so they are probably the most important group to think about stewarding through this economic revolution. As with their use of social media, these people do not have the time or desire to fret about the direction of society implied by their consumption of AI. They are mostly trying to survive and get things done. They will post on Twitter or Reddit asking about harnesses, but their market discretion consists mostly of shifting between Antigravity, Claude, and Codex. Besides a very vocal minority, most are not putting a lot of work into AI sovereignty. I don't think that's great. As George Hotz posts today—and I agree—pluralism is probably the best path to AI safety (https://geohot.github.io/blog/jekyll/update/2026/11/29/dario-amodei.html).

Agy, Codex, and Claude are all fine harnesses. I also quite like using the pi harness with DeepSeek (especially for quick and cheap things). The problem with simply switching between harnesses as vendors tempt you with discounts and better models is:

- Most of the benefits of AI for most people are related to integration with your life (being able to sieve emails, bank stuff, etc.), and these integrations don't move easily.
- You accumulate history in the harness that probably knows more about your life than you know, but you give it to a frontier lab and cannot then access it without staying in their walled garden.
- None of these harnesses has a swarming tool which does more than burn a lot of tokens.
- None of these harnesses (besides pi) has an incentive to facilitate your choices between them.
- None of these harnesses easily facilitates coherent agency spread between phones and various computers, unless you stay within the garden.
- When you change harnesses, you have very little continuity, and you don't get good cross-agent alignment checks.
- At the end of the day, harnesses are about the same type of lock-in dynamics that lead to the American medical system and many other sorts of disasters.

Many people are aware of this situation and are working on solutions. Nous Harness, Omarchy, Herdr, etc. I like all these projects, but none of them quite fit my needs perfectly. I have made a personal solution for myself. It's named "Durian". I wanted to describe Durian's features so that it might inspire others. If there were broad interest, I would consider open-sourcing it. Of course, it can be replicated for a few hundred dollars in tokens.

Desiderata for the Durian meta-harness:

- Obviously self-sovereignty. If all external LLMs disappear, it's still usable.
- Orchestrated by a self-hosted LLM (presently DeepSeek) I genuinely own.
- Assumes pi/Codex/Claude/agy are great harnesses, and we don't wanna reinvent them—we just want to put them in an environment we control, log them, etc.
- Transparent meshing between machines (via Tailscale).
- Can answer any question about my life, if I ask.
- A TUI that hosts and automatically logs and encapsulates other harnesses (support for Claude, agy, pi, Codex).
- OpenBAO for holding secrets so they never go into LLMs.
- An internal database for all the metadata of modern agentic workflows, which is portable, backed up, and fits into child harnesses with skills.
- A growing hierarchical wiki.
- Frameworks for serving basic HTTP UIs when those are needed, but letting projects skip the setup of those UIs.
- The usual channels and integrations with the stuff I run my life out of.
- Oversight of mesh computer disk/CPU/memory usage.
- Authenticated users appropriately tied to the secrets and tools which allow the human to gate the use of secrets.
- Support for two ways of getting things done:
    - Usual harness sessions (but living in Durian as "interactive projects")—the harnesses automatically get injected skills allowing them to use some meta-harness features.
    - "Tasks" including a verifier spec that can be queued and meshed out.
- An "overlay" concept where the basic meta-harness gains functionality for particular purposes. I've built out three:
    - durian_finance: Which runs a bunch of quant strategies from my past lives, watches our accounts, and alerts me to big moves because I'm doing other things.
    - durian_lab: Which basically provides Weights & Biases-like functionality, but meshed across my local compute, Modal, and Colab.
    - durian_lawoffice: An extension which runs a small law firm.

Here's what information flow looks like in Durian:

![Durian information flows through its operator channels, orchestrator, child harnesses, metadata store, and approval-gated secret broker](/assets/meta-harness/durian-information-flows.svg)

*Durian's information flows. OpenBAO is reached through the approval policy and secret broker; the LLM does not read secrets. [Full-size diagram](/assets/meta-harness/durian-information-flows.svg).*

Durian keeps the metadata and injects skills and context into the child harnesses. Interactive projects keep a harness around. Queued tasks carry a verifier spec and go through review. The machine mesh ties the work together.

<!-- Mermaid source (HTML-escaped; decode entities before editing):
flowchart TB
  T[TUI] --&gt; D[Durian meta-harness]
  W[Webapp] --&gt; D
  G[Telegram] --&gt; D
  D &lt;--&gt; L[Self-hosted&lt;br/&gt;orchestrator LLM]
  D &lt;--&gt; S[(SurrealDB&lt;br/&gt;metadata)]
  D --&gt; O[Overlays&lt;br/&gt;durian_finance&lt;br/&gt;durian_lab&lt;br/&gt;durian_lawoffice]
  D --&gt; C
  subgraph M[Tailscale machine mesh]
    C[Skills and context injection] --&gt; H[Child harnesses in tmux&lt;br/&gt;claude · agy · pi · codex]
    H --&gt; I[Interactive projects]
    H --&gt; Q[Spec-gated queued tasks&lt;br/&gt;verification and review]
  end
  H --&gt;|logs and evidence| D
  D --&gt; A[Human approval policy]
  A --&gt; B[Secret broker]
  B --&gt; V[(OpenBAO&lt;br/&gt;secret store)]
  B --&gt;|scoped credentials| P[Approved program]
  P --&gt;|redacted results| D
  classDef core fill:#e8f1ec,stroke:#315d44,color:#173d27
  classDef gate fill:#fff1d5,stroke:#a56d13,color:#624107
  class D,L,S,O,C,H,I,Q core
  class A,B,V,P gate
-->

I've built all that out. Here's what it looks like:

![Real Durian TUI conversation about harness development, with unrelated drafts and project names masked](/assets/meta-harness/durian-tui-redacted.png)

*The live TUI, captured by Durian. Solid masks remove unrelated drafts, queued-task content, and non-qm project names. Machine names and tailnet addresses remain visible.*

The TUI keeps the conversation and the machine mesh in one place. This frame is the harness working on this post and its captures. The right pane shows the nodes, resource use, and the qm project. I can keep track of the work without switching between machines.

![Real Durian webapp Views index and navigation for core, lab, and finance interfaces](/assets/meta-harness/durian-views.png)

*The live webapp's Views index. No custom views were registered for this identity at capture time.*

The webapp is the browser front end to the same system. Its sidebar gets me to tables, sessions, reports, and the overlay interfaces. This particular page is empty—the table-backed interfaces still live under Tables.

![Real task-report index cropped to mesh development and quantum-mechanics reports](/assets/meta-harness/durian-reports.png)

*The report index, cropped to three mesh-development reports and one quantum-mechanics report. These are capture-time report counts, not the live task totals below.*

The reports page puts the evidence next to the task. I can see what was accepted, whether verification was certified, and open the HTML report or notebook. The crop shows machine-mesh work and a quantum-mechanics calculation.
![Real finance forecast schema showing net Greeks, coupling modes, and bid, ask, and midpoint field names](/assets/meta-harness/finance-forecast-schema.png)

*The finance forecast schema from the live webapp. This capture shows field names and population metadata, not option-price rows or a plotted surface.*

The finance overlay stores spread forecasts with net delta, gamma, and vega, coupling modes, and bid, ask, and midpoint fields for each leg. That's the schema shown here. The dedicated priced-surface chart wasn't captured, so there isn't a surface plot in this post.





It's been like three weeks of Durian so far, and the thing is already perhaps the most useful thing I ever made, letting me do vastly more things by myself than would previously have been possible. And that's how I do my work. If people want me to open-source it, hit me up on Twitter or whatever.

As of 2026-11-29 UTC:

| Statistic | Recorded value | Command |
| --- | ---: | --- |
| Total tokens burnt | 4,896,700,754 | `python3 artifacts/agt_22e9b86b159d/measure_usage.py tokens` |
| Completed work: accepted tasks | 360 | `python3 artifacts/agt_22e9b86b159d/measure_usage.py tasks` |
| Projects: containers for the work | 21 total; 14 active | `python3 artifacts/agt_22e9b86b159d/measure_usage.py projects` |

The token count is the complete stored spend ledger: 9,466 unique records over 48 pages, from 2026-11-01 through 2026-11-29, read to the end. It sums input plus output tokens once per record; cached-token counters and overlapping turn or session totals are not added again. It is recorded usage, not an audit of unrecorded vendor activity. The orchestrator inference shown here is self-hosted through Modal.

“Completed work” means accepted tasks, not project containers. The live task states reconcile: 360 accepted + 58 cancelled + 18 in other states = 436 total tasks.


\- John
