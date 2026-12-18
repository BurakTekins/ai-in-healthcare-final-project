# Contributing

## 1. Branch workflow

- Keep `main` ready for submission. Integrate work on `dev`. Never commit or push directly to either branch.
- Start one branch per task from current `origin/dev`. Keep branches after merging. Never delete branches or use permanent personal branches.
- Submit task PRs to `dev`. Only humans may merge `dev` into `main` via PR. Agents must never commit, push or merge to `main`.

## 2. Branch names

Use lowercase English kebab-case with a descriptive name. Include the task ID when applicable. Omit personal and agent names.

- Core and stretch tasks use `task/t03-risk-metrics` or `task/s1-rl-oracle`.
- Other work uses `fix/`, `docs/`, `refactor/`, `chore/` or `test/`, as in `fix/t03-risk-calculation` and `docs/project-rules`.

## 3. Commits

Use Conventional Commits, for example `feat(t03): implement Magni risk calculation`. Use the task ID as scope when applicable, otherwise use a scope such as `repo` or `deps`.

- Allowed types are `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `style`, `ci` and `revert`.
- Write an imperative English subject without a trailing period. Limit the full title to 72 characters.
- Commit one logical change at a time. Stage specific files and inspect `git status`, `git diff --cached --stat` and `git diff --cached`. Exclude unrelated user changes.

## 4. Human Git identity only

**Never add an AI system as author, committer, co-author, contributor or signatory.** This includes commit trailers, PRs, merge messages, generated-by footers and repository metadata.

Agents must verify the existing human author and committer identities and the full message before committing or merging. Never override identity, change Git configuration or enable automatic AI attribution. Stop and inform the user if attribution cannot be prevented.

## 5. Pull requests

- Use an English Conventional Commit title and a brief English description. No template, code review or PR approval is required.
- Task owners may merge their own ready PRs into `dev`. Agents may do so for their assigned work. Use **Create a merge commit**. Never squash or rebase.
- Resolve conflicts and outstanding blocking comments first. Verify the merge and close any related issue. Use a new `fix/` branch for subsequent fixes.

## 6. Synchronization and conflicts

- Check the current branch and working tree, then run `git fetch origin`. Reuse an existing task branch. Preserve local work.
- Before opening a PR, fetch again and run `git merge origin/dev` on the task branch. Recheck conflicts before merging.
- Agents may resolve formatting, import order and independent additions. Ask before resolving competing implementations, dependency versions, interfaces, scientific choices, deletions or changes affecting another task.
- Never force-push, rebase, amend, rewrite history, discard changes, blindly accept one side of a conflict or bypass hooks or protections. Agents need permission to modify stashes or another contributor's work.

## 7. Files and dependencies

- Track source, tests, shared configuration, documentation, summary CSVs, PID gains, training and validation metrics, statistics, final figures and deliverables.
- Keep raw rollouts, weights, checkpoints, replay buffers and training logs out of Git. Share them via the team's Google Drive. Record patient, seed, epoch and source commit for each model. Preserve failed runs and existing checkpoints. Agents need permission before external uploads.
- Exclude credentials, local environments, caches, IDE settings and temporary files. Agents may extend `.gitignore` as needed. Preserve existing rules and required outputs. Never force-add ignored files. Use portable paths.
- Use the agreed Python version, a local `.venv` and the root `pyproject.toml` and committed `uv.lock`. Ask before adding or changing dependencies, switching tools or enabling Git LFS. Avoid global installs and overwriting requirements with `pip freeze`.

## 8. Ownership and completion

- Assign one human owner per task. Record Owner and Branch in `TASKS.md`. Track progress through branches and PRs. Issues are optional.
- Work only on assigned tasks. Check dependencies on `dev` and follow the shared interfaces in `TASKS.md`. Use mocks only in tests. Report blockers and continue independent work.
- Ask before editing another task, shared configuration, project rules or task definitions. Interface changes need team agreement. Update your README section and append decision proposals without changing approved decisions.
- A task is complete once required outputs, tests, acceptance checks and documentation are complete, deviations are recorded and the PR is merged into `dev`.
- Report implementation, experiment completion and replication outcome separately. Keep negative results. Never change the protocol to match published numbers or claim an unrun experiment is complete.

## 9. Security and privacy

- Never commit secrets, tokens, API keys or credentials.
- Use simulated patient data from `simglucose` for the replication. Do not use real patient records.
- Agents need explicit user permission to send data or files to external services, start cloud instances, rent GPUs or use paid services.
- Agents must not change user permissions, security controls or repository protections. Report security issues to the user.

## 10. Course environment

Use `uv sync --locked` and `uv run --locked` with the root `.python-version` as described in [README.md](README.md). Generate `requirements.txt` with uv export. Never edit the export manually. Keep local settings in the ignored `.env`. Share only non-sensitive defaults in `.env.example`. Keep the pinned RL4BG checkout outside the tracked files. This project is intended for private course review and a final presentation.
