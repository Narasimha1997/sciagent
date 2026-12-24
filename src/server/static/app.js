const $ = (id) => document.getElementById(id);

const TOOLS = {
  execute_code: "Python", web_search: "Web search", web_fetch: "Read page", read_pdf: "Read PDF",
  search_document: "Search text", recall_memory: "Recall", verify_claim: "Check claim",
  final_answer: "Review",
};
const NOTICES = {
  model_failed: "The model's reply could not be used",
  decision_rejected: "Step rejected",
  memory_update_skipped: "Memory update skipped",
  reflection_triggered: "Changing approach",
};
const REASONS = {
  max_iterations: "It reached the turn limit.",
  model_limit: "It used all its model calls.",
  tool_limit: "It used all its tool calls.",
  token_limit: "It used its whole token budget.",
  time_limit: "It ran out of time.",
  cost_limit: "It reached the cost limit.",
  context_limit: "The research no longer fits in the model's context.",
  stagnation: "It stopped making progress.",
  insufficient_evidence: "Some requested results are missing.",
  refusal: "The model declined the request.",
};
const EXAMPLES = [
  "Find all real roots of x^4 - 5x^2 + 4 and explain why the list is complete.",
  "Is the sum of the first n odd numbers always n^2? Prove it and test it numerically.",
  "State Lamport's Clock Condition from his 1978 paper and show by example that its converse fails.",
];

const state = { info: null, sessions: [], session: null, streams: new Map(), uploads: 0, view: 0 };

// DOM helpers. All server and model text is inserted as text, never as HTML.

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

function link(url, text) {
  try {
    const parsed = new URL(url);
    if (!["http:", "https:"].includes(parsed.protocol)) return text;
    return h("a", { href: parsed.href, target: "_blank", rel: "noopener noreferrer" }, text);
  } catch {
    return text;
  }
}

function inline(text) {
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/).map((part) => {
    if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) return h("code", {}, part.slice(1, -1));
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) return h("strong", {}, part.slice(2, -2));
    return part;
  });
}

function prose(text) {
  const root = h("div", { class: "prose" });
  let list = null;
  let paragraph = [];
  let fence = null;
  const flush = () => {
    if (paragraph.length) {
      const lines = paragraph.flatMap((line, i) => (i ? [h("br"), ...inline(line)] : inline(line)));
      root.append(h("p", {}, lines));
    }
    paragraph = [];
  };
  for (const line of text.split("\n")) {
    if (line.trim().startsWith("```")) {
      if (fence) { root.append(h("pre", {}, fence.join("\n"))); fence = null; }
      else { flush(); list = null; fence = []; }
      continue;
    }
    if (fence) { fence.push(line); continue; }
    const heading = line.match(/^#{1,6}\s+(.*)/);
    const item = line.match(/^\s*(?:[-*]|(\d+)[.)])\s+(.*)/);
    if (heading) { flush(); list = null; root.append(h("h3", {}, inline(heading[1]))); }
    else if (item) {
      flush();
      const tag = item[1] ? "OL" : "UL";
      if (list?.tagName !== tag) { list = h(tag, item[1] ? { start: item[1] } : {}); root.append(list); }
      list.append(h("li", {}, inline(item[2])));
    } else if (!line.trim()) { flush(); }
    else { list = null; paragraph.push(line); }
  }
  if (fence) root.append(h("pre", {}, fence.join("\n")));
  flush();
  return root;
}

const seconds = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${Math.round(n / 1024)} KB` : `${(n / 1048576).toFixed(1)} MB`);
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// API

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, { method = "GET", body } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "Can't reach the server. Check that it is still running.");
  }
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && path !== "/api/login") showLogin();
    throw new ApiError(response.status, data?.error || "The server could not complete the request.");
  }
  return data;
}

function showError(error) {
  $("composer-error").textContent = error?.message || "";
  $("composer-error").hidden = !error;
}

async function guarded(action) {
  try {
    showError(null);
    return await action();
  } catch (error) {
    if (error.status !== 401) showError(error);
    return undefined;
  }
}

// Sign-in

function closeStreams() {
  for (const stream of state.streams.values()) stream.close();
  state.streams.clear();
}

function showLogin() {
  closeStreams();
  state.session = null;
  $("app").hidden = true;
  $("login").hidden = false;
  $("token").focus();
}

async function signIn(token) {
  await api("/api/login", { method: "POST", body: { token } });
  $("token").value = "";
  $("login-error").hidden = true;
}

async function boot() {
  const token = new URLSearchParams(location.hash.slice(1)).get("token");
  if (token) {
    history.replaceState(null, "", "/");
    try { await signIn(token); } catch (error) { loginError(error); }
  }
  await enter();
}

function loginError(error) {
  $("login-error").textContent = error.message;
  $("login-error").hidden = false;
}

async function enter() {
  try {
    state.info = await api("/api/info");
  } catch (error) {
    showLogin();
    if (error.status !== 401) loginError(error);
    return;
  }
  $("login").hidden = true;
  $("app").hidden = false;
  $("picker").accept = state.info.file_types.join(",");
  const protocol = performance.getEntriesByType("navigation")[0]?.nextHopProtocol;
  const names = { h2: "HTTP/2", h3: "HTTP/3", "http/1.1": "HTTP/1.1" };
  $("connection").textContent = [names[protocol], state.info.model || "No model set"].filter(Boolean).join(" · ");
  await guarded(refreshSessions);
  await route();
  if (!state.info.ready) showError(new Error("Set OPENAI_API_KEY and OPENAI_MODEL, then restart the server."));
}

// Sessions

const isActive = (status) => status === "queued" || status === "running";

async function refreshSessions() {
  state.sessions = await api("/api/sessions");
  $("sessions").replaceChildren(...state.sessions.map((s) => h("a", {
    href: `#/s/${s.id}`,
    title: s.title,
    "aria-current": s.id === state.session?.id ? "page" : null,
    onclick: closeMenu,
  }, h("span", {}, s.title), isActive(s.status) && h("span", { class: "running" }, "Running"))));
}

async function route() {
  const id = location.hash.match(/^#\/s\/(\w+)/)?.[1];
  if (id) return openSession(id);
  if (state.sessions.length) return location.replace(`#/s/${state.sessions[0].id}`);
  return newSession();
}

async function newSession() {
  const created = await guarded(() => api("/api/sessions", { method: "POST" }));
  if (created) location.hash = `#/s/${created.id}`;
}

async function openSession(id) {
  const view = ++state.view;
  closeStreams();
  showError(null);
  let session;
  try {
    session = await api(`/api/sessions/${id}`);
  } catch (error) {
    if (error.status === 404 && view === state.view) {
      await guarded(refreshSessions);
      history.replaceState(null, "", "/");
      return route();
    }
    if (error.status !== 401) showError(error);
    return;
  }
  if (view !== state.view) return;
  state.session = session;
  $("title").textContent = session.title;
  document.title = `${session.title} · sciagent`;
  $("rename").hidden = $("delete").hidden = false;
  renderFiles();
  $("timeline").replaceChildren(...session.runs.map((run) => new RunCard(run).root));
  if (!session.runs.length) $("timeline").append(emptyState());
  updateControls();
  $("scroll").scrollTop = $("scroll").scrollHeight;
  await guarded(refreshSessions);
  if (matchMedia("(min-width: 761px)").matches) $("question").focus();
}

function emptyState() {
  return h("div", { class: "empty" },
    h("h2", {}, "What do you want to work out?"),
    h("p", { class: "muted" }, "The agent runs Python and SageMath, reads papers and checks its claims. Try one of these:"),
    ...EXAMPLES.map((text) => h("button", { type: "button", onclick: () => { $("question").value = text; $("question").focus(); } }, text)));
}

function updateControls() {
  const active = state.session?.runs.find((run) => isActive(run.status));
  $("stop").hidden = !active;
  $("stop").disabled = Boolean(active?.stopping);
  $("stop").textContent = active?.stopping ? "Stopping…" : "Stop";
  $("send").hidden = Boolean(active);
  $("send").disabled = state.uploads > 0 || !state.info?.ready;
}

// Runs

class RunCard {
  constructor(run) {
    this.run = run;
    this.count = 0;
    this.last = 0;
    this.pending = null;
    this.list = h("div", { class: "step-list" });
    this.summary = h("summary", {}, "Steps");
    this.steps = h("details", { class: "steps", ontoggle: () => this.load() }, this.summary, this.list);
    this.liveText = h("span", {}, "Waiting to start…");
    this.live = h("div", { class: "live", role: "status" }, h("span", { class: "pulse" }), this.liveText);
    this.outcome = h("div");
    this.root = h("article", { class: "run" },
      h("div", { class: "question" }, run.question), this.steps, this.live, this.outcome);
    if (isActive(run.status)) this.follow();
    else this.settle(run.status, run.result);
  }

  follow() {
    this.run.stopping = false;
    this.streaming = true;
    this.steps.open = true;
    this.live.hidden = false;
    this.outcome.replaceChildren();
    const stream = new EventSource(`/api/runs/${this.run.id}/events?after=${this.last}`);
    state.streams.set(this.run.id, stream);
    for (const kind of ["start", "thinking", "action", "result", "notice", "finished", "interrupted"]) {
      stream.addEventListener(kind, (event) => {
        this.last = Number(event.lastEventId);
        this.keepScrolled(() => this.apply(kind, JSON.parse(event.data)));
      });
    }
    stream.addEventListener("draft", (event) => { this.liveText.textContent = JSON.parse(event.data).text; });
    stream.addEventListener("end", () => {
      stream.close();
      state.streams.delete(this.run.id);
      if (!isActive(this.run.status)) return;
      // The log ended without a result, so the server stopped during the run.
      this.streaming = false;
      this.loaded = true;
      this.setStatus("interrupted");
      this.settle("interrupted", null);
      guarded(refreshSessions);
    });
    stream.onerror = () => {
      if (stream.readyState === EventSource.CLOSED) api("/api/info").catch(showError);
      else this.liveText.textContent = "Connection lost. Reconnecting…";
    };
  }

  // Finished runs fetch their steps only when someone opens them.
  async load() {
    if (this.streaming || this.loaded || !this.steps.open) return;
    this.loaded = true;
    const events = await guarded(() => api(`/api/runs/${this.run.id}/history`));
    if (!events) { this.loaded = false; this.steps.open = false; return; }
    this.list.replaceChildren();
    this.count = 0;
    for (const event of events) {
      this.last = event.sequence;
      if (event.kind !== "finished") this.apply(event.kind, event.data, true);
    }
    this.label();
  }

  keepScrolled(change) {
    const box = $("scroll");
    const near = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
    change();
    if (near) box.scrollTop = box.scrollHeight;
  }

  label(usage) {
    const parts = [count(this.count, "step")];
    this.usage = usage || this.usage;
    const used = this.run.result?.usage || this.usage;
    if (used) parts.push(seconds(Math.round(used.elapsed_seconds * 1000)), count(used.model_calls, "model call"),
      `${(used.input_tokens + used.output_tokens).toLocaleString()} tokens`);
    this.summary.textContent = parts.join(" · ");
  }

  apply(kind, data, replay = false) {
    if (kind === "start") {
      if (!replay) this.setStatus("running");
      this.liveText.textContent = data.resumed ? "Resuming…" : "Starting…";
    } else if (kind === "thinking") {
      // Usage here includes the tokens reserved for this call, so it isn't shown.
      this.liveText.textContent = "Thinking…";
    } else if (kind === "action") {
      this.count += 1;
      this.pending = new Step(data, !replay);
      this.list.append(this.pending.root);
      if (!replay) this.label();
      this.liveText.textContent = `${TOOLS[data.action.type] || data.action.type} is running…`;
    } else if (kind === "result") {
      this.pending?.finish(data, this.run.id);
      this.pending = null;
      if (!replay) this.label(data.usage);
    } else if (kind === "notice") {
      this.list.append(h("p", { class: "notice" }, `${NOTICES[data.kind] || data.kind}: ${data.text}`));
    } else if (kind === "interrupted") {
      this.pending?.lost();
      this.pending = null;
      this.list.append(h("p", { class: "notice" }, "The server stopped during this run."));
    } else if (kind === "finished") {
      this.pending?.lost();
      this.pending = null;
      this.run.result = data.result;
      this.streaming = false;
      this.loaded = true;
      this.setStatus(data.status);
      this.settle(data.status, data.result, data.message);
      guarded(refreshSessions);
    }
  }

  setStatus(status) {
    this.run.status = status;
    updateControls();
  }

  settle(status, result, message) {
    this.live.hidden = true;
    this.steps.open = false;
    if (result || this.count) {
      if (this.count) this.label();
      else this.summary.textContent = [`Steps`, seconds(Math.round(result.usage.elapsed_seconds * 1000)),
        count(result.usage.model_calls, "model call")].join(" · ");
    }
    this.steps.hidden = !result && !this.count && status !== "interrupted" && status !== "failed";
    this.outcome.replaceChildren(outcome(this.run, status, result, message, () => this.resume()));
  }

  async resume() {
    const run = await guarded(() => api(`/api/runs/${this.run.id}/resume`, { method: "POST" }));
    if (!run) return;
    if (!this.loaded) { this.list.replaceChildren(); this.count = 0; this.last = 0; }
    this.setStatus(run.status);
    this.steps.hidden = false;
    this.follow();
    guarded(refreshSessions);
  }
}

class Step {
  constructor({ objective, action }, open) {
    this.action = action;
    this.state = h("span", { class: "state" }, "Running…");
    this.body = h("div", { class: "step-body" }, ...describe(action));
    this.root = h("details", { class: "step", open },
      h("summary", {}, h("span", { class: "tool" }, TOOLS[action.type] || action.type),
        h("span", { class: "goal" }, objective || ""), this.state), this.body);
  }

  finish(data, run) {
    const words = { success: "Done", error: "Error", timeout: "Timed out", rejected: "Needs changes", unknown: "Unknown" };
    this.state.textContent = `${words[data.status] || data.status} · ${seconds(data.duration_ms)}`;
    if (data.status !== "success") this.state.classList.add(data.status === "rejected" ? "warn" : "bad");
    this.body.append(...output(this.action, data));
    if (data.artifacts.length) this.body.append(artifacts(run, data.artifacts));
    this.root.open = data.artifacts.some((a) => a.mime_type === "image/png");
  }

  lost() {
    this.state.textContent = "Stopped";
    this.root.open = false;
  }
}

function describe(action) {
  if (action.type === "execute_code") return [h("pre", { tabindex: "0" }, action.code)];
  if (action.type === "verify_claim") return [h("p", {}, action.claim.statement)];
  if (action.type === "final_answer") return [prose(action.answer)];
  const parts = [];
  if (action.query) parts.push(`Query: ${action.query}`);
  if (action.source_id) parts.push(`Source: ${action.source_id}`);
  if (action.page) parts.push(`Page: ${action.page}`);
  if (action.ids?.length) parts.push(`Items: ${action.ids.join(", ")}`);
  return parts.map((text) => h("p", {}, text));
}

function output(action, data) {
  if (!data.content) return [h("p", { class: "muted" }, "No output")];
  if (data.status === "success") {
    try {
      const value = JSON.parse(data.content);
      if (action.type === "web_search") {
        return value.map((hit) => h("div", {}, h("div", {}, `${hit.id} · `, link(hit.url, hit.title)), h("div", { class: "passage" }, hit.snippet)));
      }
      if (value.passages) {
        return value.passages.map((p) => h("div", {}, h("h4", {}, p.page ? `${p.id} · page ${p.page}` : p.id), h("div", { class: "passage" }, p.text)));
      }
    } catch { /* Shortened or plain output is shown as text below. */ }
  }
  const title = data.truncated ? "Output (shortened)" : "Output";
  return action.type === "execute_code"
    ? [h("h4", {}, title), h("pre", { tabindex: "0" }, data.content.trimEnd())]
    : [h("p", {}, data.content)];
}

function artifacts(run, items) {
  return h("div", { class: "artifacts" }, items.map((item) => {
    const url = `/api/runs/${run}/artifacts/${item.id}`;
    const download = h("a", { href: `${url}?download` }, `Download ${item.filename}`);
    if (item.mime_type !== "image/png") return h("div", {}, download);
    return h("figure", {}, h("img", { src: url, alt: item.filename }), h("figcaption", {}, download));
  }));
}

function outcome(run, status, result, message, resume) {
  const answer = result?.answer || result?.draft;
  const total = result?.answer?.claims.length || 0;
  const open = new Set(result?.unverified_claims || []);
  const checked = total - (result?.unverified_claims.length || 0);
  // Some of the sentence matched the evidence, but the statement as a whole is unconfirmed.
  const partial = new Map((result?.answer ? result.verifications || [] : [])
    .filter((check) => check.scope === "partial" && open.has(check.statement))
    .map((check) => [check.statement, check.details]));
  const more = partial.size ? ` ${partial.size} more ${partial.size === 1 ? "was" : "were"} partly checked.` : "";
  const heads = {
    completed: ["good", total ? `Answered. All ${count(total, "claim")} passed automated checks.` : "Answered."],
    completed_unverified: ["warn", `Answered. ${checked} of ${count(total, "claim")} passed automated checks.${more}`],
    partial: ["warn", `Partly answered. ${REASONS[result?.stop_reason] || ""}`],
    cancelled: ["", "Stopped."],
    failed: ["bad", `The run failed. ${message || result?.diagnostic || ""}`],
    interrupted: ["warn", "The server stopped before this run finished."],
  };
  const [tone, text] = heads[status] || ["", status];
  const box = h("div", { class: "answer" }, h("p", { class: `status ${tone}` }, text));
  if (status === "interrupted") {
    box.append(h("div", { class: "controls" }, h("button", { type: "button", onclick: resume }, "Resume"),
      h("span", { class: "muted" }, "Time spent stopped counts toward the run's time limit.")));
  }
  if (!result) return box;
  if (!result.answer && result.draft) {
    box.append(h("section", {}, h("h3", { class: "label" }, "Unaccepted draft"),
      h("p", { class: "muted" }, result.draft_feedback)));
  }
  if (answer) box.append(prose(answer.answer));
  const listed = (title, items) => items?.length && box.append(h("section", {}, h("h3", { class: "label" }, title), h("ul", { class: "plain" }, items.map((i) => h("li", {}, i)))));
  if (!answer) listed("Findings", result.findings);
  listed("Limitations", answer?.limitations);
  if (result.answer) listed("Still open", result.unresolved);
  if (result.artifact_ids.length) box.append(h("p", { class: "muted" }, `${count(result.artifact_ids.length, "file")} created. Open the steps to view or download.`));
  if (answer?.claims.length) {
    box.append(h("details", {}, h("summary", {}, `Claims (${answer.claims.length})`),
      h("ul", { class: "claims" }, answer.claims.map((claim) => {
        const good = result.answer && !open.has(claim.statement);
        const detail = partial.get(claim.statement);
        return h("li", {},
          h("span", { class: good ? "mark good" : detail ? "mark partly" : "mark" }, good ? "Checked" : detail ? "Partly checked" : "Not checked"),
          h("span", {}, claim.statement, h("span", { class: "muted" }, ` ${claim.evidence_ids.join(", ")}`),
            detail && h("span", { class: "detail" }, detail)));
      }))));
  }
  if (result.citations.length) {
    box.append(h("details", {}, h("summary", {}, `Sources (${result.citations.length})`),
      h("ul", { class: "plain" }, result.citations.map((source) => h("li", {}, `${source.id} · `, link(source.url, source.title),
        source.location?.page ? `, page ${source.location.page}` : "")))));
  }
  return box;
}

// Files

function renderFiles() {
  $("files").replaceChildren(...state.session.files.map((file) => h("li", {},
    h("a", { href: `/api/sessions/${state.session.id}/files/${encodeURIComponent(file.name)}` }, file.name),
    h("span", { class: "muted" }, size(file.size)),
    h("button", { type: "button", "aria-label": `Remove ${file.name}`, onclick: () => removeFile(file.name) }, "×"))));
}

async function removeFile(name) {
  const session = state.session;
  const files = await guarded(() => api(`/api/sessions/${session.id}/files/${encodeURIComponent(name)}`, { method: "DELETE" }));
  if (files) { session.files = files; if (session === state.session) renderFiles(); }
}

function send(session, file, bar) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("PUT", `/api/sessions/${session.id}/files/${encodeURIComponent(file.name)}`);
    request.upload.onprogress = (event) => { if (event.lengthComputable) bar.value = event.loaded / event.total; };
    request.onerror = () => reject(new Error(`${file.name}: the upload was interrupted.`));
    request.onload = () => {
      let data = null;
      try { data = JSON.parse(request.responseText); } catch { /* Handled by the status below. */ }
      if (request.status === 201) resolve(data);
      else reject(new Error(`${file.name}: ${data?.error || "The upload failed."}`));
    };
    request.send(file);
  });
}

async function upload(list) {
  const session = state.session;
  if (!session) return;
  showError(null);
  const errors = [];
  for (const file of [...list]) {
    const suffix = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!state.info.file_types.includes(suffix)) {
      errors.push(`${file.name}: use ${state.info.file_types.join(", ")}.`);
      continue;
    }
    if (file.size > state.info.max_file_bytes) {
      errors.push(`${file.name}: files can be up to ${size(state.info.max_file_bytes)}.`);
      continue;
    }
    const bar = h("progress", { max: 1, value: 0, "aria-label": `Uploading ${file.name}` });
    const row = h("li", {}, h("span", {}, file.name), bar);
    if (session === state.session) $("files").append(row);
    state.uploads += 1;
    updateControls();
    try {
      session.files = await send(session, file, bar);
    } catch (error) {
      errors.push(error.message);
    } finally {
      state.uploads -= 1;
      row.remove();
      if (session === state.session) renderFiles();
      updateControls();
    }
  }
  if (errors.length) showError(new Error(errors.join(" ")));
}

// Dialogs

function ask({ title, text = "", value, ok }) {
  const dialog = $("dialog");
  $("dialog-title").textContent = title;
  $("dialog-text").textContent = text;
  $("dialog-text").hidden = !text;
  $("dialog-input").hidden = value === undefined;
  $("dialog-input").required = value !== undefined;
  $("dialog-input").value = value ?? "";
  $("dialog-ok").textContent = ok;
  dialog.returnValue = "cancel";
  dialog.showModal();
  if (value !== undefined) $("dialog-input").select();
  return new Promise((resolve) => dialog.addEventListener("close", () => {
    resolve(dialog.returnValue === "ok" ? $("dialog-input").value.trim() || true : null);
  }, { once: true }));
}

// Wiring

function closeMenu() {
  $("sidebar").classList.remove("open");
  $("scrim").hidden = true;
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try { await signIn($("token").value.trim()); await enter(); } catch (error) { loginError(error); }
});
$("logout").addEventListener("click", async () => { await guarded(() => api("/api/logout", { method: "POST" })); showLogin(); });
$("menu").addEventListener("click", () => { $("sidebar").classList.add("open"); $("scrim").hidden = false; });
$("scrim").addEventListener("click", closeMenu);
$("new-session").addEventListener("click", () => { closeMenu(); newSession(); });

$("rename").addEventListener("click", async () => {
  const session = state.session;
  const title = await ask({ title: "Rename session", value: session.title, ok: "Rename" });
  if (typeof title !== "string") return;
  const saved = await guarded(() => api(`/api/sessions/${session.id}`, { method: "PATCH", body: { title } }));
  if (!saved) return;
  session.title = saved.title;
  if (session === state.session) { $("title").textContent = saved.title; document.title = `${saved.title} · sciagent`; }
  await guarded(refreshSessions);
});

$("delete").addEventListener("click", async () => {
  const session = state.session;
  const confirmed = await ask({
    title: "Delete this session?",
    text: "This permanently deletes its questions, answers, uploads and created files. A running question is stopped.",
    ok: "Delete session",
  });
  if (!confirmed) return;
  const done = await guarded(async () => { await api(`/api/sessions/${session.id}`, { method: "DELETE" }); return true; });
  if (!done) return;
  await guarded(refreshSessions);
  if (session === state.session) { history.replaceState(null, "", "/"); await route(); }
});

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const session = state.session;
  const question = $("question").value.trim();
  if (!session || !question || $("send").disabled || $("send").hidden) return;
  $("send").disabled = true;
  const run = await guarded(() => api(`/api/sessions/${session.id}/runs`, {
    method: "POST",
    body: { question, web_search: $("web-search").checked, strict: $("strict").checked, history: $("history").checked },
  }));
  if (run) {
    $("question").value = "";
    session.runs.push(run);
    if (session === state.session) {
      $("timeline").querySelector(".empty")?.remove();
      $("timeline").append(new RunCard(run).root);
      $("scroll").scrollTop = $("scroll").scrollHeight;
    }
    await guarded(refreshSessions);
    const listed = state.sessions.find((s) => s.id === session.id);
    if (listed && session === state.session) { session.title = listed.title; $("title").textContent = listed.title; document.title = `${listed.title} · sciagent`; }
  }
  updateControls();
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
});
$("stop").addEventListener("click", async () => {
  const run = state.session?.runs.find((r) => isActive(r.status));
  if (!run) return;
  run.stopping = true;
  updateControls();
  const done = await guarded(() => api(`/api/runs/${run.id}/stop`, { method: "POST" }));
  if (!done) { run.stopping = false; updateControls(); }
});

$("attach").addEventListener("click", () => $("picker").click());
$("picker").addEventListener("change", async () => { const files = [...$("picker").files]; $("picker").value = ""; await upload(files); });
let depth = 0;
const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
$("main").addEventListener("dragenter", (event) => { if (hasFiles(event)) { event.preventDefault(); depth += 1; $("drop").hidden = false; } });
$("main").addEventListener("dragover", (event) => { if (hasFiles(event)) event.preventDefault(); });
$("main").addEventListener("dragleave", (event) => { if (hasFiles(event) && --depth <= 0) { depth = 0; $("drop").hidden = true; } });
$("main").addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  depth = 0;
  $("drop").hidden = true;
  upload(event.dataTransfer.files);
});
window.addEventListener("hashchange", route);
// Keep the other sessions' status current while any of them is running.
setInterval(() => {
  if (!document.hidden && !$("app").hidden && state.sessions.some((s) => isActive(s.status))) refreshSessions().catch(() => {});
}, 5000);

boot();
