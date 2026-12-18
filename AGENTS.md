# Agent instructions

## 1. Scope and communication

- Before writing tests or implementation code, read this file, `README.md`, `project.md`, `TASKS.md`, `CONTRIBUTING.md` and `docs/decisions.md`. Report missing documents and never invent their contents.
- Handle [agent setup](README.md#agent-setup) yourself before code or experiment work. Do not delegate installation to a teammate. Reuse existing local settings and verify the pinned checkout. Report blockers and continue independent work.
- Follow `CONTRIBUTING.md`. Never add AI attribution, signatures or contributor identities.
- Write all repository content in English, including code, identifiers, comments, tests, Markdown, commit messages and pull requests. Reply to the user in their language.
- Complete only the assigned task in one pass where possible. Avoid unrelated changes, unnecessary abstractions and repeated approval requests.
- Preserve the architecture, stack and other contributors' work. Report out-of-scope problems without fixing them. Ask about blocking ambiguity or choices affecting architecture, scientific methods or behavior. State low-risk assumptions in the final report.
- Never invent files, APIs, experiments or results. Report unexecuted checks as "Not run".

## 2. Write tests first and keep them immutable

- After reading the documents, inspect the assigned code and existing tests. Write the required tests from the documented behavior and acceptance criteria before writing or changing implementation code.
- Treat existing tests as immutable from the start. Once written, new tests are equally immutable, even before their first execution. This applies to every agent across tasks and sessions.
- Never edit, delete, rename, skip, disable or weaken a test. Never bypass it by changing fixtures, expected values, tolerances, snapshots, test discovery or runner settings.
- When a test fails, correct the implementation. Never hardcode test answers or add test-specific behavior.
- If a test appears incorrect or contradicts the specification, leave it untouched. Report the conflict to the user and continue independent work.

## 3. Coding standards

- Follow PEP 8 and existing project conventions. Type all function parameters and return values. Write short docstrings for public classes and functions.
- Use descriptive names and simple code the team can explain. Avoid duplication, unnecessary patterns, abstractions, comments and dependencies.
- Keep hyperparameters and experiment settings in configuration. Use named constants and portable paths.
- Never suppress errors silently or use `except: pass`.
- Do not leave TODOs, placeholders or incomplete production code. Only the interface stubs explicitly required by T00 are exempt.

## 4. Scientific integrity

- Follow the paper and approved decisions. Consult the authors' code to clarify implementation details. Obtain approval before changing formulas or hyperparameters. Document deviations and reasons in `docs/decisions.md`.
- Keep training, validation and test seeds disjoint. Prevent data leakage and never tune on test results.
- Record the code revision, environment, configuration and seeds needed to reproduce each experiment. Retain failed runs.
- Never change the protocol, calculations or metrics to reach expected results. Never fabricate numbers, plots or statistics or present mock data as experimental results.

## 5. Execution permissions

- Read files and implement assigned work. Write tests first. Run unit and integration tests, lint, static analysis and small smoke tests within scope. After a failure, fix the implementation and rerun the unchanged tests.
- Obtain explicit user permission before long RL training, full experiments or new dependencies. Never delete existing results.
- Commit and push only on user instruction. You may open and merge assigned PRs into `dev` under `CONTRIBUTING.md`. Never modify `main`, alter tests or add AI attribution.

## 6. Completion report

Keep the report brief. Use these headings in order, omitting empty sections and translating them into the user's language.

- Done
- Changed Files
- Tests
- Scientific Deviations
- Assumptions
- Blockers
- Not Run

## 7. Replication prerequisites

- Before writing a test, check the relevant decisions in `docs/decisions.md`. If a scientific assumption is unresolved, defer only tests and implementation that depend on it. Report the question and continue independent work. Never change a frozen test.
- Use the pinned RL4BG checkout and the project uv environment. Keep upstream code intact and implement compatibility changes in project adapters. Do not launch the upstream debug script as an experiment.
- Separate replication from T16. Preserve the original results, identify upstream work and report the team's contribution separately.
