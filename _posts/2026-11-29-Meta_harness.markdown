---
published: true
layout: post
title:  "The meta-harness manifesto"
comments: true
categories: [AI economy]
---

There is a huge heterogeneity "AI leverage per person", which is somewhat to be expected. On the top end you have the Levant Alpolge's of the world and on the bottom, the 99% of people who find no occasion to use AI in their everyday lives. This is a little depressing, since Fable/Neon are basically like having Einstein at your disposal. In the middle you have vibecoders, who live out of harnesses and subscription plans. They are the median people getting something out of AI, and so they are probably the most important group to think about stewarding through this economic revolution. Like social media, these people do not have the time or desire to fret about the direction of society implied by their consumption of AI. They are mostly trying to survive and get things done. They will post on Twitter, or reddit asking about harnesses but their market discretion consists mostly of shifting between Antigravity, Claude, and Codex. Besides a very vocal minority most are not putting a lot of work into AI-soverignty. I don't think that's great. As George Hotz posts today and I agree, pluralism is probably the best path to AI safety (https://geohot.github.io/blog/jekyll/update/2026/11/29/dario-amodei.html). 

Agy, codex, and claude are all fine harnesses. I also quite like using Pi harness with deepseek (especially for quick and cheap things). The problem with simply switching between harnesses as vendors tempt you with discounts and better models is: 
- Most of the benefits of AI for most people are related to integration with your life (being able to sieve emails, bank stuff, etc.), and these integrations don't move easily. 
- You accumulate history in the harness that probably knows more about your life than you know, but you give it to a frontier lab and cannot then access it without staying in their walled garden. 
- None of these harnesses have a swarming tool which does more than burn a lot of tokens. 
- None of these harnesses (besides pi) have an inventive to facilitate your choices between them. 
- None of these harnesses easily facilitate coherent agency spread between phones and various computers, unless you stay within the garden. 
- When you change harnesses you have very little continuity, and you don't get good cross-agent alignment checks. 
- At the end of the day, harnesses are about the same type of lock-in dynamics that lead to the american medical system, and many other sorts of disasters. 

Many people are aware of this situation, and are working on solutions. Nous Harness, OMarchy, Herdr, etc. I like all these projects, but none of them quite fit my needs perfectly. I have made a personal solution for myself. It's named "Durian". I wanted to describe Durian's features so that it might inspire others. If there was broad interest, I would consider open sourcing, ofc. it can be replicated for a few hundred dollars in tokens. 

Desiderata for Durian Meta-Harness: 
- Obviously self-sovereignty. If all external LLMs disappear, it's still usable. 
- Orchestrated by a self-hosted LLM (Presently DeepSeek) I genuinely own. 
- Assumes pi/codex/claude/agy are great harnesses, and we don't wanna re-invent them we just want to put them in an environment we control, log etc. 
- transparent meshing between machines (via Tailscale)
- can answer any question about my life, if I ask. 
- A TUI that hosts and automatically logs and encapsulates other harnesses. (support for claude, agy, pi, codex)
- OpenBAO for holding secrets so they never go into LLMs. 
- An internal database for all the metadata of modern agentic workflows, which is portable, backed up, and fits into child harnesses with skills. 
- A growing heirarchical wiki. 
- Frameworks for serving basic http UI's when those are needed, but letting projects skip the setup of those UIs. 
- The usual channels, and integrations with the stuff I run my life out of. 
- Oversight of mesh computer disk/cpu/memory usage. 
- Authenticated users appropriately tied to the secrets and tools which allow the human to gate the use of secrets. 
- Support for two ways of getting things done: 
    - usual harness sessions (but living in Durian as "interactive projects") the harnesses automatically get injected skills allowing them to use some meta-harness features. 
    - "tasks" including a verifier spec, that can be queued and meshed out. 
- An "overlay" concept where the basic meta harness gains functionality for particular purposes I've built out 3: 
    - durian_finance: Which runs a bunch of quant strategies from my past lives, watches our accounts, alerts me of big moves because I'm doing other things. 
    - durian_lab: Which basically provides a weights-and-biases like functionality, but meshed across my local compute, modal, and colab. 
    - durian_lawoffice: an extension which runs a small law firm. 

here's what information flow looks like in Durian

# Generate a mermaid like diagram of the structure of information flows in Durian. 

I've built all that out. Here's what it looks like: 

# HERE INSERT Screenshots of the TUI and webapp with any personal information fuzzed out. 
# Views of priced options surfaces would be nice. 
# addresses and machine names are fine. 
# the qm research can be shared as examples, anything just related to harness dev or qm not the other stuff. 
# also include short descriptions of the functionality. 


It's been like 3 weeks of Durian so far, and the thing is already perhaps the most useful thing I ever made, facilitating me doing vastly more things by myself than would have been previously possible. And that's how I do my work. If people want me to open source it, hit me up on twitter or whatever. 

# Here give some usage statistics, how many total tokens burnt, projects completed.

\- John
