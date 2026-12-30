# Working on Alpha Piscium

Start with the [project knowledge index](docs/README.md) for the question you are answering. Check which branch implements the behavior and where the decision was tested. Follow the [shader guide](shaders/AGENTS.md) for rendering and the [scripts guide](scripts/AGENTS.md) for registration, generation and packaging.

## Visual feedback in project discussions

Record a user-reported rendering failure or acceptance when it arrives, including
quoted comments. Follow Vela's project-lessons guidance even during discussion.
Update the owning regression case with the message locator, input, revision,
viewing conditions and decision. Keep unverified causes separate. For Skibidi
DRT use the skibidi-regression skill and the drt-bench visual checklist. Read
back the stable case ID in the primary checkout before reporting it recorded.
An experimental checkout or a handoff alone can leave the main checklist stale.

## Research existing knowledge

Before developing a new algorithm, mathematical model or substantial approximation, find out what is already known. Routine engineering and small changes need only the usual topic lookup.

- Search the shared docs `main` for prior decisions, experiments, rejected approaches and known limitations. The `docs` checkout in a worktree is pinned and can be far behind, so run `git -C docs fetch origin main`, then `git -C docs grep -in "<term>" FETCH_HEAD`.
- Search the local Graphics Library at `G:/Graphics` for relevant literature, including mathematically equivalent formulations under different terminology. From that directory, run `python search.py "<terms>" --json`. Its `AGENTS.md` covers the other queries.
- Compare promising approaches against existing work. Identify shared assumptions, differences, limitations and opportunities for improvement.
- Record the relevant references and the reasons for adopting, adapting or rejecting them in the owning topic.
- When handing research to another session or subagent, name this section in the prompt and pass on the references and rejected approaches found so far. Older branches may lack this section.

Independent derivation is encouraged and can run alongside the search. Complete the prior-art review before committing to a major research direction.

## Change the owner

Trace the active path from its registration through the producer and consumers. Update the maintained source and its callers together. Extract a shared abstraction when two real uses need it. Remove replaced paths and unused options. Keep a compatibility path only for a required caller. Put derivable constraints in the existing code or generator and validate external inputs where they enter. Use the [topic record](docs/repository-structure.md) for the reason behind a choice, counterexamples and the conditions under which it holds.

For cross-version experiments and published work, use the shared topic and Vela publication links in the [knowledge index](docs/README.md). A candidate’s acceptance record identifies its tested revision and the remaining work for this branch.

Use one shared `docs` branch, `main`, across all versions and worktrees. Immediately after committing in the `docs` directory of your worktree, run `git fetch origin`, `git merge origin/main` and `git push origin HEAD:main` there, repeating the sequence if the remote advances and never force-pushing.

## Verify the claim

- For visual A/B captures, freeze the scene, meter each view on one reference, inspect highlights and shadows, then lock and verify the same measured exposure on both versions. Check the first pair before batching. Label independently metered shots as previews. For exposure tests keep auto exposure active. Read the capture protocol with `git -C docs fetch origin main` and `git -C docs show FETCH_HEAD:development/vibris-startup.md`.
- Use the shared `1.21.11-Vibris` instance for routine visual regression, frame capture and GPU timing. Match the pack revision, scene, preset and affected options there. Record the Iris version actually loaded. Use a separate client for an explicit version comparison or when a specific compatibility or diagnostic difference requires it. For an Iris 1.10.4 compatibility check, reuse applicable evidence and test the affected allocation or output on that version with the relevant settings. Keep routine QA brief and leave final visual acceptance to the user.
- For open performance work, use measured cost to choose the algorithm, sampling strategy or pass split. Compare image quality and GPU time on the same scene and settings. Reuse comparable measurements. Prefer 720p for initial comparisons when it exercises the workload. Measure the affected passes and any stage that could inherit their cost. Use a stable sentinel and matched, reverse-order pairs when timing drifts. Respect reservations and finish a measurement group before handing over its instance. Use Nsight for a deep GPU hotspot that Vibris timings cannot explain.
- Submit real jobs directly to the default Vibris MCP with the absolute `worktree_root`. It reuses or starts the dedicated game as needed. Use `vibris_get_status` for read-only checks. See [Vibris startup](docs/development/vibris-startup.md).

## Deliver

For local playtests and visual review, hand the user a ready-to-open Git worktree. Verify its shader entry points and generated files against the candidate, then give the absolute directory, branch, revision and any setting needed to see the change. Keep that checkout available through the review. Skip ZIP packaging for this handoff. Package a ZIP when the user asks for an archive or a release that distributes one.

Keep work in progress and other checkouts intact. Before committing, run `git diff --check` and `git diff --cached --check`. Store raw captures and full logs in an ignored run directory or the project artifact store. In the existing Git topic, record the conclusion, conditions, source revision and a retrievable evidence location. For authorized publication, merge the approved changes locally into the named target, run the affected checks, and push that branch directly. Read back the remote commit and entry points. If the remote rejects the push, report the exact rule to the maintainer. Open a pull request only on explicit user request. Report what changed, what was removed, what was verified and where the result is available.

Keep the main checkout on the current version’s development branch, currently `2.0/dev`. Use numbered sibling worktrees for feature branches and experiments.

Name feature branches `<version>/<name>` and experimental or archived branches `<version>/exp/<name>`. The cross-version knowledge branch is `whole-bloom-dpf`.

<!-- vela:worktrees -->
## Worktrees

Use the current checkout when it fits. When work needs isolation, inspect `vela-resource slot-pool` and `git worktree list` from the main checkout. Reuse an available numbered sibling (`Alpha-Piscium-N`, N is a positive integer). Confirm its branch, owner, local changes and active consumers before claiming it. When all suitable siblings are occupied, allocate the next available numbered sibling through the project slot allocator. Start or attach the chat in the returned existing directory. The chat launcher must select Local before opening the chat. Keep slot IDs distinct from directory numbers.
<!-- /vela:worktrees -->

<!-- vela:history -->
## Decision history

Keep the current answer on the feature page. Before replacing a decision or closing a significant trial, link a dated entry from that topic. Preserve what changed and why, the revision and scope, and the evidence, including rejected options that could recur. Reuse existing records or a dated section. Index longer histories by date and topic. Append corrections and link back to the current answer. Keep routine edits and raw logs out.
<!-- /vela:history -->
