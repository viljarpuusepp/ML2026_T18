# AI use disclosure — ML2026_T18

ChatGPT helped draft this disclosure. Each team member should complete their section and state if they used no generative AI.

## Marielin Pomberg-Kalm

I used artificial intelligence (ChatGPT Sora-6.2) in this project in chat mode, no agents. I reviewed, revised, or discarded suggestions and tested the code I kept by comparing saved predictions and metrics with reruns of the original scripts.

***Refactor and rerun comarisons**: I was the sole contributor to the refactor from the original `proposed_refactor` branch to my pre-commit working copy. I designed the repository structure and decided which runs and outputs to compare. I worked through the changes and reruns myself. I used ChatGPT in conversation mode to draft and debug parts of the refactor and the run-comparison code, including shared export, verification, and summaries, replay scripts, and a timing helper. I found explicit AI assistance in 14 Python files and identified three more from the conversation.

**Writing**: I also used ChatGPT to edit my changelog and draft reports and replay documentation from my notes and results.

**Labeling**: I used AI as a reserach assistant. I also used AI to compile all of the code had written to create v6.


## Viljar Puusepp

**Tools and uses:** I used OpenAI ChatGPT and its Codex coding-agent functionality throughout the project. AI helped create, modify, explain and debug Python code for data preparation, feature construction, labeling, training/prediction, cross-validation, evaluation and plotting. I also used it to develop the separate Trace inspection tool, help analyze experiment outputs, draft repository documentation and assist with Git integration and refactoring. AI assistance was substantial, including generation of code and documentation, not merely language correction.

**What I kept and checked:** I defined the filtering objectives and label policies, made and revised manual decisions by inspecting jumps on the map, selected the experiments and comparators to try, and reviewed the resulting paths, metrics and trade-offs. I requested corrections when labels, radii, timestamps, visualizations or results did not behave as expected. I used automated tests, comparison against saved labels and predictions, reproducibility checks and visual inspection to verify selected outputs. These checks do not amount to independent validation of every generated file or proof of actual device positions. The manual labeling decisions and partner requirements remain distinct from AI-generated rule labels and model predictions.

See [my contribution and supporting evidence](viljar.md). This disclosure was drafted with ChatGPT from the documented project work.


## Ibrahim

- **Tools and uses** [Which tools you used and for what.]
- **What you kept and checked** [What you incorporated, changed, and verified.]


## Umid

- **Tools and uses** [Which tools you used and for what.]
- **What you kept and checked** [What you incorporated, changed, and verified.]
