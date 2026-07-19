# CS4603 PA4 — Document Analyst

> This `README.md` is a **graded deliverable**:
>
> - Document how to set up, run, and deploy your Document Analyst so a TA can reproduce your results.
> - **Answer every ANALYSIS QUESTION** from the assignment in the sections below.
> - Code that runs but is not explained will not receive full marks.
> - Replace every `TODO` before submitting.
> - Keep it self-contained: a reader should be able to follow this file top-to-bottom —
>   setup → ingest → run → deploy → results — without opening the assignment PDF.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in your values
```

## Running locally

TODO: how to ingest the corpus, run the graph in `pa4.ipynb`, and test queries.

> **Example of the level of detail expected** (replace with your own steps/values):
>
> 1. **Ingest the corpus** (run once, from a Databricks notebook):
>    ```python
>    from rag.ingest import ingest
>    ingest(spark, volume_path="/Volumes/main/default/pa4/annual_report.pdf")
>    ```
>    This parses the PDF, chunks it into `main.default.ali_analyst_chunks`, and syncs the
>    Vector Search index `main.default.ali_analyst_index`. Wait until the index is `READY`.
>
> 2. **Build and run the graph** in `pa4.ipynb`:
>    ```python
>    from agent.graph import build_graph
>    graph = build_graph()          # uses config.py + rag/store.py + the MCP server
>    result = graph.invoke({"messages": [{"role": "user",
>              "content": "What was the net revenue in 2023?"}]})
>    print(result["messages"][-1].content)
>    ```
>
> 3. **Test queries I ran** (retrieval-only, computation-only, combined):
>    | Query | Answer produced |
>    |-------|-----------------|
>    | "What was the net income in 2023?" | ¥1.11 trillion [source: annual_report.pdf, p.4] |
>    | "What is 15% of 2.4 billion?" | 360 million |
>    | "What was 2023 revenue, and its value after 10% growth?" | ¥16.91T → ¥18.60T (16.91 × 1.10) |

## Deployment

TODO: how you logged, registered, and served the model; endpoint name; URL.

## Design decisions

TODO: graph architecture, routing, deployment choices.

---

## Analysis Questions




### Task 1.2 — Planner
1. When a step depends on a prior step's result (e.g., "calculate a 10% increase from the retrieved FY2023 net revenue"), the planner itself does not resolve the dependency — it just writes a step referencing the earlier one in plain English. The dependency is actually resolved later, at execution time, by whichever node processes that step: our `mcp_tools` node reads all of `state["step_results"]` (not just the current step text) and substitutes the real retrieved number before calling a tool. We hit this exact failure live: before we passed prior `step_results` into the MCP node's prompt, it tried to evaluate `'1.1 * FY2023_net_revenue'` literally as a string and failed with "Expression contains an unsupported operation," because it had no way to know what that variable meant. After passing prior results as context, the same query correctly computed `16910 * 1.1 = 18601`. So: the planner produces a *linear* plan assuming sequential availability of results, and it's the executor nodes' job to actually thread that data through — the architecture handles inter-step dependencies via the shared `state["step_results"]` list, not via the plan text itself.

2. A replanning step after each execution would likely help in cases where a step fails or returns "not found in documents" — for example, if the first retrieval step returns nothing useful, replanning could let the agent try a differently-worded retrieval query instead of blindly moving to a doomed calculation step. However, for this use case (short, mostly-independent financial lookups over a small annual report), replanning after every step adds a real cost: an extra LLM call per step, increasing latency and cost roughly 2x, for a benefit that mostly shows up only in the failure case. We saw one clear opportunity where it would have helped: our computation-only test ("What is 15% of 2.4 billion?") produced a wasted, unnecessary retrieval step ("Retrieve the value 2.4 billion") that came back "not found in documents" since the value was given directly in the question rather than needing lookup — a replanning step could have caught that the value was already known and skipped straight to calculation. On balance, for this assignment's scope, a single upfront plan is simpler and cheap enough; replanning would be worth it at larger scale or with a corpus where retrieval failures are more common.




### Task 1.3 — Supervisor
1. If the supervisor misroutes a step — e.g., sending a calculation step to `rag_agent` instead of `mcp_tools` — the RAG agent will search the vector index for a phrase that isn't actually a retrievable fact (like "calculate 15% of 2.4 billion") and most likely return weak, low-relevance chunks or explicitly "not found in documents," since that content simply doesn't exist in the annual report. The failure is silent in the sense that the graph doesn't crash — it just produces a low-quality or empty `step_results` entry, which then gets surfaced honestly by the synthesizer's "not found" handling rather than fabricating an answer. To detect a misroute, you could check whether the RAG agent's response is "not found in documents" for a step that contains obvious computation keywords ("calculate," "%", "compare") — a strong smell that it should have gone to `mcp_tools`. To recover, you could add a lightweight fallback in the supervisor: if `rag_agent` returns "not found" for a step with numeric/computation-sounding phrasing, re-route the same step to `mcp_tools` on a retry rather than moving straight to the next step.

2. The supervisor pattern's main advantage over a single ReAct agent with all tools bundled together is separation of concerns and predictability: the supervisor only has to make one binary-ish decision per step (retrieval vs. computation), which is a much easier classification task than a single agent reasoning about which of five+ tools (retrieval + all MCP math tools) to call next while also tracking a multi-step plan. It's worth the added complexity when the toolset is heterogeneous enough that routing itself is a nontrivial decision (as here — RAG retrieval is a fundamentally different operation from calling `calculate`/`growth_rate`/etc.), and when you want auditability — our step-by-step trace test showed each node individually (planner → supervisor → rag_agent → supervisor → mcp_tools → supervisor → synthesizer), which is much easier to debug than one ReAct agent's internal tool-call reasoning. A single ReAct agent would likely be simpler and sufficient for a small, homogeneous toolset, or when the extra LLM calls per routing decision aren't worth the latency/cost tradeoff.




### Task 1.4 — RAG Agent
1. Retrieving for a single decomposed step rather than the full original question generally improves retrieval precision, because the step text is narrower and more specific to a single fact (e.g., "Retrieve FY2023 net revenue" vs. the fuller original question "What was the revenue in 2023, and what would a 10% increase look like?"). We saw this hold up in practice — retrieving on the narrow step returned exactly the right chunk about net revenue. The tradeoff is that a decomposed step can lose context that the original question had, and a badly-decomposed step can retrieve the *wrong* fact when a document has multiple similarly-named figures — we saw a live example of this ambiguity: when asked "What was the net income in 2023?", the RAG agent retrieved "Profit for the year" (¥1,137B) rather than "Attributable to owners" (¥1,107B), since the report actually contains two distinct net-income-like figures and the step text didn't disambiguate which one was wanted.

2. For a vague step like "find relevant financial data," I would improve the retrieval query by having the planner (or a small query-rewriting step before retrieval) expand vague steps into more specific sub-queries grounded in the kind of document being searched — e.g., using the LLM to rewrite "find relevant financial data" into something like "revenue, net income, and operating profit for the relevant fiscal year," informed by the original user question. Alternatively, retrieving with a higher `k` (more chunks) for vague steps and asking the LLM extraction step to explicitly filter down to only what's relevant, rather than assuming the first few retrieved chunks are sufficient, would make retrieval more robust to an underspecified query.








### Task 2.1 — Model Definition

1. `models-from-code` serializes the *code* of the model definition, not a live Python object. At serving time Databricks spins up a fresh container, installs the declared `pip_requirements`, copies the packages listed in `code_paths`, and then *re-executes* `agent_model.py` from scratch to rebuild the graph. Nothing from my local process — no open connections, no in-memory objects, no local file paths — travels with it. So the file must be able to reconstruct everything it needs purely from imports and environment variables.

   If the model references external state that only exists on my laptop, the container has no way to reach it and model load fails. A local database is the clearest example: a `localhost:5432` pgvector instance is unreachable from the serving container's network, so any retriever pointing at it would throw at import. I effectively saw this failure mode in a different form — the container couldn't authenticate to Vector Search until the credentials were supplied through the endpoint's own environment, because the container does not inherit my local `.env`. The reason my design works is that the only "external state" it depends on (the Vector Search index and the LLM endpoint) are *managed Databricks services* reachable over the network with injected credentials, not process-local resources. Anything local — a laptop DB, a subprocess bound to my terminal, a hard-coded absolute path — breaks the moment the code runs somewhere else.

2. Querying an external managed index (my approach):
   - *Freshness*: the index can be re-synced independently; the served model always sees the latest corpus without redeploying. Baking the corpus in freezes it at build time — any document update requires re-logging and redeploying the model.
   - *Cold-start size*: the artifact stays small (just code + dependencies), so the container image is lighter and spins up faster. Baking in an embedded corpus + vector store inflates the artifact and lengthens cold starts.
   - *Latency*: every retrieval is a network round-trip to the Vector Search service, adding per-request latency. A baked-in local vector store would answer in-process with no network hop, so warm-path retrieval could be faster.
   - *Failure modes*: I introduce a runtime dependency — if Vector Search is unreachable, unauthorized (exactly the credential failure I debugged), or the index isn't `READY`, inference fails at query time even though the model loaded fine. A baked-in corpus removes that external dependency but replaces it with a stale-data risk and a much heavier, harder-to-update artifact.

   Net: the external-index design trades a little per-request latency and an added network failure mode for a small artifact, fast cold starts, independent freshness, and — critically for this assignment — a retriever whose code path is *identical* locally and in the container, since both hit the same managed service.





### Task 2.3 — Serving Endpoint

1. The endpoint's own serving identity authorizes it to *receive and answer* inference requests — that's the auth that lets a caller invoke the endpoint. But it does not automatically authorize the code *inside* the model to make *outbound* calls to other Databricks services on my behalf. My graph, at inference time, has to reach out to three separate services: the LLM serving endpoint (via `ChatOpenAI`), the Vector Search index (via the retriever), and Unity Catalog for the index metadata. Those outbound calls need their own credential.

   The serving container does not inherit my local `.env`, so without an explicitly supplied token those outbound calls have no credential to present — which is exactly the failure I hit: model load reached `get_retriever()` and Vector Search returned `401 Credential was not sent or was of an unsupported type` until a valid `DATABRICKS_TOKEN` was made available to the container. Passing `DATABRICKS_HOST`/`DATABRICKS_TOKEN` as environment variables (sourced from a secret scope) gives the code the credential it needs for those service-to-service calls. In short: serving-identity auth covers *inbound* "can you call me," while the injected token covers *outbound* "can I call the LLM and the index" — two different things.

2. Databricks performs a rolling, zero-downtime transition rather than a hard swap. When I updated the endpoint to a new registered version, it entered a `config_update = IN_PROGRESS` state while the new version's container was built and brought up in the background — I watched exactly these `NOT_READY / IN_PROGRESS` transitions in my deploy loop. During that window the *previous* version keeps serving traffic, so in-flight and incoming requests continue to be answered by the old container. Only once the new version has fully loaded and passed its readiness check does the endpoint flip to `READY` and route new traffic to it; the old version is then drained and torn down. In-flight requests already being handled by the old version complete against it. If the new version *fails* to load — which I also experienced as `UPDATE_FAILED` — the endpoint does not cut over at all; the previously healthy version stays live and keeps serving, so a bad deploy degrades gracefully instead of taking the endpoint down.







### Task 3.2 — Client

1. Exponential backoff is better than fixed-interval retries because the failure modes it targets — 429 (rate limit) and 503 (endpoint scaling / cold start) — both need *time* to clear, and that time is variable. A rate limit resets after a window; a scaled-to-zero endpoint needs seconds to spin a container up. Fixed-interval retries (e.g. every 1s) hammer the endpoint at a constant rate, and if many clients retry on the same fixed cadence they synchronize into repeated bursts that keep the endpoint saturated — the retries themselves prolong the overload. Exponential backoff (1s, 2s, 4s, …) spaces attempts further apart over time, so the client backs off precisely when the server is struggling, giving a rate limit time to reset or a cold container time to come up. It also spreads load: with backoff (especially combined with jitter) concurrent clients desynchronize instead of retrying in lockstep. My client retries 429/503 and connection failures this way — the same path that automatically absorbed the real 429 I saw in my deployment logs.

2. Setting `max_retries` too high multiplies load at exactly the wrong moment. If the endpoint is genuinely overloaded (returning 429/503), every client that keeps retrying adds more requests to an already-saturated service — a high retry count turns a transient blip into a self-sustaining "retry storm" where the retries themselves prevent recovery. It also ties up client-side resources: each in-flight request with long backoff waits holds a thread/connection open, so under many concurrent users a high `max_retries` can exhaust the client's own connection pool and inflate tail latency dramatically (my 2-retry demo already took ~13s to fail; at 6 retries the backoff alone would exceed a minute per request). The right posture is a small retry count plus backoff-with-jitter, and then failing fast with a clear error so the caller — not an unbounded loop — decides what to do next.

3. I'd choose `ask_streaming()` over `ask()` whenever perceived latency matters more than receiving the whole answer atomically — i.e. any user-facing, interactive surface. Concrete example: a chat UI for the Document Analyst. With `ask()` the user watches a spinner for the full multi-second round-trip (planner → retrieval → tool call → synthesis) and then the entire answer appears at once; with `ask_streaming()` the first text can render as soon as it's produced, so the answer visibly forms and the interface feels responsive even though total time is unchanged. It also enables progress indication and early cancellation. `ask()` is the right choice for non-interactive/programmatic callers — batch jobs or another service that needs the complete string before its next step. Worth noting for my specific deployment: this endpoint does not support token streaming (it rejects `stream: True` with a 400), so my `ask_streaming()` degrades to yielding the full answer as a single chunk — the client interface still works, but the incremental-UX benefit only materializes against a backend that genuinely streams.

### Bonus A / B / C (if attempted)


### Bonus B — databricks-agents SDK

1. The `agents.deploy()` approach trades manual control for convenience and integration. With the manual MLflow + WorkspaceClient path (Part 2) I control everything explicitly: the endpoint name, workload size, scale-to-zero, and — critically — authentication, which I wire myself by injecting `DATABRICKS_HOST`/`DATABRICKS_TOKEN` from a secret scope. That control is also the burden: I manage the secret scope, the endpoint lifecycle, and the auth plumbing. `agents.deploy()` removes most of that — it auto-provisions the serving endpoint, handles authentication automatically (no secret scope; the container gets credentials via the automatic auth context), and additionally provisions a Review App and monitoring/tracing wired to an MLflow experiment, none of which the manual path gives me. What I lose is fine-grained control and transparency: it dictates the endpoint naming and auth model, and it imposes a stricter contract — my model's output had to conform to the Agent Framework chat schema (`ChatAgentResponse`), which the raw-state output from Part 2 did not satisfy, forcing me to add a `ChatAgent` wrapper. So Part 2 is maximally flexible but more work and more moving parts I own; `agents.deploy()` is faster and richer (Review App, feedback, monitoring) but more opinionated and constrained.

2. The Review App feedback closes an evaluation loop that raw deployment lacks. Concretely: (1) real users (or reviewers) chat with the deployed agent through the Review App and rate each response thumbs-up/down, optionally with a comment; (2) those ratings are logged as assessments attached to the request traces in the monitoring experiment; (3) I periodically pull the low-rated traces and inspect them — each trace shows the full path (plan, retrieved chunks, tool calls, synthesized answer), so I can see *where* a bad answer went wrong (e.g. the retriever missed the relevant chunk, or the planner mis-decomposed the query); (4) I turn recurring failure patterns into a labeled evaluation set — the thumbs-down examples become regression tests; (5) I use that set to drive targeted fixes (better retrieval query rewriting, prompt changes, re-chunking the corpus) and to gate future deployments, only promoting a new version if it improves on the human-rated failures without regressing the thumbs-up cases. The key is that the feedback is tied to full traces, so it's not just "users are unhappy" but "here is the specific step that failed," which is what makes the loop actionable rather than anecdotal.