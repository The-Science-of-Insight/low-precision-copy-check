# How this tool was made

This tool is the deliverable of one case study in [The Science of Insight](https://insight.agenticstandardmodel.ai/). The study

1. selected a question from that day's Small-model fine-tuning letter, scored for need, how well it can be specified
   and verified, scope, and whether a maintained library already covers it;
2. investigated it in at most four recorded rounds of simulation, each with its question and plan written down
   before it ran, reporting negative results and dead ends as well as positive ones;
3. built this tool with a docstring that scopes every claim to the simulated setting, and tests that reproduce
   the investigation's key numbers exactly;
4. passed independent review: a fresh reviewer re-ran the simulation and tests, checked every number against
   the saved results and looked for design flaws that would change the conclusions.

Read the [full study](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/) and its [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-13/case/graph/), which records every round of the study.

**Tested in simulation only** means the simulation shows the tool behaves as described under the simulated
conditions. It does not show those conditions hold for your data. Read the *when not to* part of the docstring,
and where you can, try the tool on a case where you know the answer first.
