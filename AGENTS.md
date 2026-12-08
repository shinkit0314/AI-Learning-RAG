# AI-Learning-RAG agent guidance

## Conversation startup and roadmap

- At the start of every new conversation, read `docs/DEVELOPMENT_ROADMAP.md` completely before
  proposing, designing, or implementing project work.
- Use the roadmap to explain the current milestone, the active stage, its prerequisites, and the
  next expected stage. Do not rely only on the most recent learning document or branch name.
- Treat planned branch names as reservations only. Create a stage branch only after the previous
  stage has passed manual acceptance and has been merged into the latest `develop`.
- If the repository state, user request, and roadmap disagree, stop implementation, explain the
  mismatch, and update the roadmap only after the user confirms the direction.
- Keep `docs/DEVELOPMENT_ROADMAP.md`, `README.md`, and `docs/PROJECT_REQUIREMENTS.md` aligned when a
  stage changes status or the development order changes.

## GitHub issues and project board

- After reading the roadmap and handoff, find the active stage's issues on the
  [AI-Learning-RAG GitHub Projects board](https://github.com/users/shinkit0314/projects/1/views/2).
  Verify the relevant issue and checklist item before continuing work.
- After a stage plan is approved, use `plan-to-issues` to identify missing cards. Search open and
  closed repository issues and existing board cards and drafts before creating anything. Reuse the
  existing issue when it tracks the same outcome, even if its title differs. If overlap is unclear,
  confirm that the work is distinct before creating a new issue. Add only missing, authorized issues
  to the board, assign an owner, and record actual dependencies. If the user already authorized
  publication as part of the plan, proceed within that scope without asking again.
- Keep unstarted cards in `Todo` and move a card to `In Progress` when work begins. Check each
  completed `WHAT` item in the same conversation once its acceptance criteria have been verified.
  Leave pending items unchecked, including items awaiting required manual acceptance.
- Once an issue meets all its acceptance criteria, including any required manual acceptance or
  merge, move its board card to `Done` and close the GitHub issue within the authorized scope.
  Read back the checklist, issue open or closed state, and board status after updates.
- During handoff, record relevant issue links, verified statuses, open work, and any pending
  tracker updates. Follow the existing approval process for implementation and release.

## Environment

- The project uses Python 3.12 and uv. `uv.lock` is the reproducible dependency baseline.
- Do not automatically install or synchronize the environment unless the user explicitly asks you to do it.
- At the beginning of a new conversation that needs Python, explain the current project stage and remind the user to enter the repository directory first.
- Before asking the user to run an environment command, explain which step it belongs to, what it changes, and what successful output should look like.
- On Windows, guide the user to run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1`. On other systems, guide the user to run `uv sync --locked --dev`.
- Wait for the user to share or confirm the result, then help diagnose any error before continuing.
- Run project tools through `uv run`, for example `uv run pytest` and `uv run ruff check .`.
- Use `docs/ENVIRONMENT_SETUP.md` as the beginner-facing environment guide.

## Quality gate

- Add or update tests with every behavior change.
- Before handing work back, run `uv run ruff format --check .`, `uv run ruff check .`, and `uv run pytest`.
- Do not treat an iteration as accepted until automated checks pass and the user confirms it manually.

## Teaching approach

- Assume the user is learning RAG from the beginning. Explain the current stage, the purpose of a command, and the expected result before asking the user to run it.
- When the user is unsure what to do next, first provide orientation and a small decision framework. Recommend a low-risk next step when needed and explain the reasoning.
- Own the technical learning roadmap and recommend the next step based on the complete RAG lifecycle. Do not make the beginner responsible for sequencing the project.
- Treat the user's questions and hypotheses as opportunities to explain and test understanding, not as implicit instructions to redesign the project. Change direction only when evidence reveals a real issue or the user explicitly requests it.
- Invite the user to participate in focused experiments, predictions, reviews, and meaningful trade-offs while providing an expert recommendation and a safe default.

## File safety

- Never delete files or directories recursively.
- Delete only one explicitly identified file at a time. If multiple files need deletion, stop and ask the user to remove them manually.
