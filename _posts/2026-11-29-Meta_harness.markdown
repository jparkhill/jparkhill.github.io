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

![Durian information flows from operator channels through the meta-harness, with a brokered secrets path](/assets/meta-harness/information-flows.svg)

*Durian's information flows. The secret store is reached through the human approval gate and broker. [Open the full-size diagram](/assets/meta-harness/information-flows.svg).*

Durian keeps the metadata and passes skills and context to the child harnesses. Interactive projects keep a harness around; queued tasks carry a verifier spec and go through review. The LLM asks for work. The approval gate and broker control the program that gets a secret.

<!-- Mermaid source for the pre-rendered SVG (HTML-escaped; decode entities before editing):
flowchart TB
  subgraph channels[Operator channels]
    direction LR
    TUI[TUI] ~~~ Web[Webapp] ~~~ TG[Telegram]
  end
  TUI --&gt; D[Durian meta-harness]
  Web --&gt; D
  TG --&gt; D
  D &lt;--&gt; L[Self-hosted orchestrator LLM]
  D &lt;--&gt; DB[(SurrealDB metadata)]
  D --&gt; C[Skills and context injection]
  subgraph mesh[Tailscale machine mesh]
    direction TB
    C --&gt; H[Child harnesses in tmux&lt;br/&gt;claude · agy · pi · codex]
    H --&gt; I[Interactive projects]
    H --&gt; Q[Spec-gated queued tasks&lt;br/&gt;verifier and review]
  end
  H --&gt;|logs and evidence| D
  D --&gt; O[Overlays&lt;br/&gt;durian_finance · durian_lab · durian_lawoffice]
  D --&gt; A[Human approval gate]
  A --&gt; B[Secret broker&lt;br/&gt;approved program only]
  B --&gt; V[(OpenBAO secret store)]
  B --&gt;|scoped credentials| P[Approved program]
  P --&gt;|redacted result| D
  classDef main fill:#dceadf,stroke:#25543c,color:#173523
  classDef secret fill:#fff0d4,stroke:#936200,color:#5e4000
  class D,L,DB,C,H,I,Q,O main
  class A,B,V,P secret

-->

I've built all that out. Here's what it looks like:

![Live Durian TUI showing its web-interface registry and machine resource pane, with unrelated drafts and projects masked](/assets/meta-harness/tui.png)

*Live TUI capture, with opaque redactions. Machine names and addresses are visible; unrelated drafts, projects, and tasks are masked.*

The TUI is where I keep the harnesses and the machine mesh in one place. This view lists the web interfaces, with the nodes and their resource use on the right. The qm project and this harness-development task are visible. I can get to the interfaces without remembering which machine serves them.

![Live Durian webapp overview showing the signed-in role, table clusters, and registered views and forms](/assets/meta-harness/webapp.png)

*Live webapp capture, cropped to its overview and navigation. No private records are open.*

The webapp gives me a browser front end to the same system. The overview shows the signed-in role, table clusters, and available views and forms. The sidebar gets me to reports, sessions, and the overlay interfaces. Projects don't have to build all that plumbing themselves.

![RSP option midpoint and implied-volatility surfaces reconstructed from 105 stored market quotes across five expiries](/assets/meta-harness/options-surfaces.png)

*Reconstructed from stored market data: RSP quotes captured on November 27, 2026, at 20:46 UTC. Points are stored quotes; lines connect strikes at the same expiry. Blue circles are calls; orange triangles are puts.*

The finance overlay has an option-chain explorer and an NSDE surface pricer. The live fit stayed at “Ready to Fit” during this capture, so these views use the stored chain instead. They show option prices and Black–Scholes implied volatility across strikes and expiries. It's market data, with no account information in the frame.

It's been like three weeks of Durian so far, and the thing is already perhaps the most useful thing I ever made, letting me do vastly more things by myself than would previously have been possible. And that's how I do my work. If people want me to open-source it, hit me up on Twitter or whatever.

As of 2026-11-29 UTC, from Durian's recorded state:

| Statistic | Recorded value | Command |
| --- | ---: | --- |
| Total tokens burnt | 4,886,557,625 tokens | `python3 artifacts/agt_22e9b86b159d/report/usage-statistics.py tokens` |
| Projects completed | 0 recorded as accepted/completed | `python3 artifacts/agt_22e9b86b159d/report/usage-statistics.py projects` |

The token count sums `spend.tokens_in + spend.tokens_out` once for each of 9,365 unique records. All 47 pages were read to the end—no history-limit truncation. It includes recorded child-harness usage; cached-token counters and overlapping turn/session totals are not added again. This is the stored ledger, not an audit of unrecorded vendor usage. “Completed” means a project has an accepted phase or an explicit completed status. Archived projects alone don't establish completion.


\- John
