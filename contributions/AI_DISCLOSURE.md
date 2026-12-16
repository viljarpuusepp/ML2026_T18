# AI use disclosure — ML2026_T18

ChatGPT helped draft this disclosure. Each team member should complete their section and state if they used no generative AI.

## Marielin Pomberg-Kalm

I used artificial intelligence (ChatGPT Sora-6.2) in this project in chat mode, no agents. I reviewed, revised, or discarded suggestions and tested the code I kept by comparing saved predictions and metrics with reruns of the original scripts.

***Refactor and rerun comarisons**: I was the sole contributor to the refactor from the original `proposed_refactor` branch to my pre-commit working copy. I designed the repository structure and decided which runs and outputs to compare. I worked through the changes and reruns myself. I used ChatGPT in conversation mode to draft and debug parts of the refactor and the run-comparison code, including shared export, verification, and summaries, replay scripts, and a timing helper. AI was used to generate some scripts and functions, all of which have the necessary disclaimers. See the (file index)[file_index.md] for more information.

**Writing**: I also used ChatGPT to edit my changelog and draft reports and replay documentation from my notes and results.

**Labeling**: I used AI as a reserach assistant. I also used AI to compile all of the code had written to create v6.


## Viljar Puusepp

**Tools and uses:** I used OpenAI ChatGPT and its Codex coding-agent functionality throughout the project. AI helped create, modify, explain and debug Python code for data preparation, feature construction, labeling, training/prediction, cross-validation, evaluation and plotting. I also used it to develop the separate Trace inspection tool, help analyze experiment outputs, draft repository documentation and assist with Git integration and refactoring. AI assistance was substantial, including generation of code and documentation, not merely language correction.

**What I kept and checked:** I defined the filtering objectives and label policies, made and revised manual decisions by inspecting jumps on the map, selected the experiments and comparators to try, and reviewed the resulting paths, metrics and trade-offs. I requested corrections when labels, radii, timestamps, visualizations or results did not behave as expected. I used automated tests, comparison against saved labels and predictions, reproducibility checks and visual inspection to verify selected outputs. These checks do not amount to independent validation of every generated file or proof of actual device positions. The manual labeling decisions and partner requirements remain distinct from AI-generated rule labels and model predictions.

See [my contribution and supporting evidence](viljar.md). This disclosure was drafted with ChatGPT from the documented project work.


## Ibrahim Alibayov

**Tools and uses:** I used Anthropic's Claude (Claude Code in the desktop app) as an assistant for my part of the project: feature engineering and the rule-based baseline. It helped me write, run and debug Python code for the features, filters, evaluation and SQL checks, explore the data and results, and draft my README files, progress summaries and contribution text from my notes and results. I also used it for Git tasks, such as moving my branch work into the refactored repository.

**What I kept and checked:** I set the goals for my part from Reach-U's requirements (a simple filter, ideally SQL, that works on late and unsorted data and keeps the 15-minute windows) and the instructor's advice to use context features. I chose which features and filters to keep, reviewed the results, and asked for corrections when numbers or explanations did not match. I reran the scripts and compared the outputs with the saved results, checked the SQL filters against the Python versions, and ran the repository tests before pushing. These checks measure agreement with the team's labels, not verified physical locations.


## Umid

**Tools and uses:** I used Anthropic's Claude for my part of the project: the evaluation and the reusable pipeline. It ran the Python code that I wrote for the evaluation, the pipeline and the charts, and drafted the README file. AI assistance was used, including testing of the code and language editing.

**What I kept and checked:** I took the role of ML pipeline and evaluation, decided what to build, and chose to work on a separate branch for review. I reviewed the results and questioned the approach, for example whether the pipeline duplicated Viljar's predict_new.py, and what exactly was tuned in the KNN (only the decision threshold). The scores measure agreement with the team's labels, not verified physical locations.
