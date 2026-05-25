# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

This repository is a local Claude Code skill library, not a conventional software application. The primary content lives under `.claude/skills/`, where each subdirectory represents a slash-command skill for research, experiment execution, academic writing, patent drafting, and related workflows.

There is no git repository metadata, package manifest, README, Cursor rules, Copilot instructions, or project-level build/test configuration currently present.

## Common commands

Because this repository contains Markdown skill definitions rather than executable application code, there are no standard build, lint, or test commands configured.

Useful inspection commands:

```bash
# List all available local skills
find .claude/skills -maxdepth 2 -name SKILL.md | sort

# Summarize skill names, descriptions, and tool permissions
python3 - <<'PY'
from pathlib import Path
for p in sorted(Path('.claude/skills').glob('*/SKILL.md')):
    lines = p.read_text(errors='replace').splitlines()
    name = desc = tools = ''
    for line in lines[:30]:
        if line.startswith('name:'):
            name = line.split(':', 1)[1].strip()
        elif line.startswith('description:'):
            desc = line.split(':', 1)[1].strip().strip('"')
        elif line.startswith('allowed-tools:'):
            tools = line.split(':', 1)[1].strip()
    print(f'{p.parent.name}\t{name}\t{tools}\t{desc}')
PY

# Find malformed skill directories that do not contain SKILL.md
python3 - <<'PY'
from pathlib import Path
for d in sorted(p for p in Path('.claude/skills').iterdir() if p.is_dir()):
    if not (d / 'SKILL.md').exists():
        print(d)
PY
```

When editing a single skill, validate by reading its frontmatter and checking that the `name`, `description`, and `allowed-tools` fields match the workflow described in the body. There is no automated validator in this repository.

## Skill file format

Each implemented skill is a Markdown file at:

```text
.claude/skills/<skill-name>/SKILL.md
```

The file starts with YAML frontmatter. Common fields include:

- `name`: slash-command skill name.
- `description`: trigger-oriented description used to decide when the skill applies.
- `argument-hint`: optional hint for command arguments.
- `allowed-tools`: tools the skill may use, often including combinations of `Bash`, `Read`, `Write`, `Edit`, `Grep`, `Glob`, `Agent`, `Skill`, `WebSearch`, `WebFetch`, and MCP tools.

The body usually defines a concrete workflow with constants, staged procedures, command snippets, expected artifacts, and verification gates.

## High-level architecture

The skills are organized around research automation workflows:

- Literature and paper retrieval: `arxiv`, `deepxiv`, `semantic-scholar`, `openalex`, `exa-search`, `gemini-search`, `research-lit`.
- Idea and experiment planning: `idea-discovery`, `idea-creator`, `novelty-check`, `research-refine`, `experiment-plan`, `experiment-bridge`.
- Experiment execution and monitoring: `run-experiment`, `experiment-queue`, `monitor-experiment`, `training-check`, `vast-gpu`, `serverless-modal`, `qzcli`.
- Result analysis and claim validation: `analyze-results`, `result-to-claim`, `experiment-audit`, `paper-claim-audit`, `citation-audit`, `ablation-planner`.
- Paper production: `paper-plan`, `paper-write`, `paper-writing`, `paper-figure`, `figure-spec`, `paper-compile`, `paper-slides`, `paper-poster`, `paper-talk`, `rebuttal`, `resubmit-pipeline`.
- Patent workflows: `invention-structuring`, `prior-art-search`, `patent-novelty-check`, `claims-drafting`, `specification-writing`, `embodiment-description`, `figure-description`, `jurisdiction-format`, `patent-pipeline`, `patent-review`.
- Meta and utility workflows: `research-pipeline`, `auto-review-loop`, `auto-paper-improvement-loop`, `research-wiki`, `render-html`, `feishu-notify`, `meta-optimize`.

Several higher-level workflow skills orchestrate lower-level skills. For example, `research-pipeline` chains idea discovery, implementation, review, and paper-writing stages; `paper-writing` orchestrates paper planning, figure generation, drafting, audit, and compilation; `rebuttal` and `resubmit-pipeline` handle post-review paper workflows.

## Editing guidance specific to this repository

When modifying skills, preserve the frontmatter/body contract: the `description` should accurately describe when the skill should be invoked, and `allowed-tools` should cover only the tools actually needed by the workflow.

Keep workflow skills internally consistent with the lower-level skill names they invoke. If renaming a skill or changing a major artifact name such as `IDEA_REPORT.md`, `EXPERIMENT_PLAN.md`, `AUTO_REVIEW.md`, or `NARRATIVE_REPORT.md`, search all skill files for references and update the orchestration text together.

Do not add build or test instructions unless corresponding tooling is added to the repository.