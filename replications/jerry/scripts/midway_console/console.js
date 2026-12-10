"use strict";
const $ = (id) => document.getElementById(id);
const key = "gkx-access-" + location.port;
const token = location.hash.slice(1) || sessionStorage.getItem(key);
if (location.hash) {
  sessionStorage.setItem(key, token);
  history.replaceState(null, "", location.pathname);
}
let snapshot,
  limits,
  historyRows,
  selectedTrial,
  activeCampaign,
  page = 0,
  scorePage = 0;
let grid = [],
  gridKey = "",
  historyVisible = false,
  refreshing = false,
  selectedView = "monitor";
let gridVersion = 0,
  scoreVersion = 0,
  detailVersion = 0,
  scoreKey = "";
const size = 6;
const readable = (x) => (x == null || x === "" ? "–" : String(x));
const count = (x) => (x == null ? "–" : Number(x).toLocaleString("en-US"));
const stable = (p) => JSON.stringify(p, Object.keys(p).sort());
const bytes = (n) =>
  n == null
    ? "–"
    : n >= 1073741824
      ? (n / 1073741824).toFixed(2) + " GiB"
      : (n / 1048576).toFixed(1) + " MiB";
function el(tag, value, style) {
  const n = document.createElement(tag);
  if (value != null) n.textContent = value;
  if (style) n.className = style;
  return n;
}
function append(parent, value) {
  parent.append(
    value instanceof Node ? value : document.createTextNode(readable(value)),
  );
}
function label(top, sub) {
  const span = el("span", readable(top));
  if (sub) span.append(el("small", sub, "cellnote"));
  return span;
}
function badge(state) {
  const good = ["RUNNING", "COMPLETED", "DONE", "MONITORING"].includes(state);
  const bad = /FAIL|ERROR|OOM|TIMEOUT|UNKNOWN|BLOCK|MEMORY|CANCEL/.test(state);
  return el(
    "span",
    readable(state),
    "badge " + (good ? "good" : bad ? "bad" : "wait"),
  );
}
function table(headers, rows, emptyText) {
  if (!rows.length)
    return el("p", emptyText || "No records in this view.", "empty");
  const t = el("table"),
    h = t.createTHead().insertRow(),
    b = t.createTBody();
  headers.forEach((v) => h.append(el("th", v)));
  rows.forEach((row) => {
    const r = b.insertRow();
    row.forEach((v) => append(r.insertCell(), v));
  });
  return t;
}
function message(s, error = false) {
  $("message").hidden = !s;
  $("message").textContent = s || "";
  $("message").className = error ? "error" : "";
}
function action(fn) {
  return async () => {
    try {
      await fn();
    } catch (e) {
      message(e.message, true);
    }
  };
}
function button(text, fn) {
  const b = el("button", text);
  b.onclick = action(fn);
  return b;
}
async function api(actionName, params = {}) {
  const response = await fetch("/api", {
    method: "POST",
    headers: {
      Authorization: "Bearer " + token,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ action: actionName, params }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}
function options(id, values) {
  const node = $(id),
    old = node.value;
  if (
    JSON.stringify([...node.options].map((o) => [o.value, o.text])) ===
    JSON.stringify(values)
  )
    return;
  node.replaceChildren(...values.map(([v, txt]) => new Option(txt, v)));
  if (values.some(([v]) => v === old)) node.value = old;
}
function view(name) {
  selectedView = name;
  document.querySelectorAll(".view").forEach((n) => (n.hidden = n.id !== name));
  document.querySelectorAll("[data-nav]").forEach((b) => {
    b.classList.toggle("chosen", b.dataset.nav === name);
    if (b.dataset.nav === name) $("title").textContent = b.textContent;
  });
  if (name === "experiments" && snapshot) {
    action(loadGrid)();
    if (scoreKey === "") action(() => scores(0))();
  }
  if (name === "data" && snapshot && !$("lineage").children.length)
    action(lineage)();
}
function renderJobs() {
  const rows = historyVisible ? historyRows || [] : snapshot.jobs;
  $("jobs").replaceChildren(
    table(
      historyVisible
        ? ["Job", "State", "Partition", "Start", "Elapsed / limit", "Exit"]
        : [
            "Job / task",
            "State",
            "Partition",
            "CPU / memory",
            "Elapsed / limit",
            "Latest stage or reason",
          ],
      rows.map((j) =>
        historyVisible
          ? [
              label(j.id, j.name),
              badge(j.state),
              j.partition,
              j.start,
              j.elapsed + " / " + j.limit,
              j.exit,
            ]
          : [
              label(
                j.task || j.name,
                j.id + (j.origin ? " · " + j.origin : ""),
              ),
              badge(j.state),
              j.partition,
              j.cpus + " / " + j.memory,
              j.elapsed + " / " + j.limit,
              label(j.progress || j.reason, j.directory),
            ],
      ),
      "No matching jobs in Slurm.",
    ),
  );
}
function renderLimits() {
  const rows = limits.partitions;
  $("partitions").replaceChildren(
    ...rows.map((p) => {
      const card = el("div", null, "meter"),
        line = el("div"),
        meter = el("progress");
      line.append(
        el("b", p.name),
        el("small", count(p.idle) + " / " + count(p.total) + " CPUs idle"),
      );
      meter.max = Math.max(p.total, 1);
      meter.value = p.idle;
      card.append(
        line,
        meter,
        el(
          "small",
          "Nodes alloc/idle/other/total " +
            p.nodes +
            " · " +
            (p.node_gib || []).join(" / ") +
            " GiB per node",
        ),
      );
      return card;
    }),
  );
  $("limits").replaceChildren(
    table(
      [
        "Partition",
        "Run / queue caps¹",
        "CPU / memory per user",
        "Effective wall",
      ],
      rows.map((p) => [
        p.name,
        readable(p.maxjobs) + " / " + readable(p.maxsubmit),
        readable(p.cpulimit) +
          " / " +
          (p.memlimit == null ? "–" : (p.memlimit / 1024).toFixed(0) + " GiB"),
        p.hours == null ? p.wall : p.hours + " h",
      ]),
    ),
    el(
      "small",
      "¹ Run / total submitted. A dash means Slurm did not expose a value. Wall includes the configured ceiling.",
    ),
  );
  $("quota").textContent = limits.quota || "No storage quota returned.";
  $("assoc").textContent =
    limits.associations || "No association rows returned.";
}
function snapshots(id, records, local) {
  const cards = records.map((s) => {
    const card = el("div", null, "sourceCard"),
      line = el("div");
    line.append(
      el("b", s.start + " – " + s.end),
      el(
        "small",
        (s.debug ? "Synthetic" : "Historical") +
          " · " +
          count(s.rows) +
          " stock-months",
      ),
    );
    card.append(
      line,
      el("code", s.path),
      el("small", "Manifest " + s.id.slice(0, 12)),
      document.createElement("br"),
    );
    if (!local)
      card.append(
        button("Inspect metadata", async () => {
          const m = await api("inspect_source", { id: s.id });
          $("snapDetails").hidden = false;
          $("snapMeta").replaceChildren(
            el(
              "p",
              m.source + " · " + m.partition_count + " WRDS partitions",
              "note",
            ),
            el("code", m.path),
            table(
              [
                "Prepared file",
                "Size",
                "Rows",
                "Row groups",
                "Manifest SHA-256",
              ],
              m.files.map((f) => [
                f.name,
                bytes(f.bytes),
                count(f.rows),
                count(f.groups),
                el("code", f.sha256),
              ]),
            ),
            el("pre", JSON.stringify(m.observed, null, 2)),
          );
          $("snapDetails").scrollIntoView({ block: "nearest" });
        }),
      );
    card.append(
      button(local ? "Upload to Midway" : "Download to this PC", async () => {
        await api(local ? "upload" : "download", { id: s.id });
        updateTransfer(await api("transfer"));
      }),
    );
    return card;
  });
  $(id).replaceChildren(
    ...(cards.length
      ? cards
      : [
          el(
            "p",
            local
              ? "No prepared snapshots in this local directory."
              : "No prepared snapshots discovered.",
            "empty",
          ),
        ]),
  );
}
function updateTransfer(t) {
  $("transfer").textContent =
    t.state === "Idle"
      ? ""
      : t.state +
        " · " +
        (t.error ||
          t.path ||
          [t.file, bytes(t.bytes) + " / " + bytes(t.total)]
            .filter(Boolean)
            .join(" · "));
}
function renderOverview() {
  const s = snapshot,
    rs = s.jobs.filter((j) => j.state === "RUNNING");
  $("running").textContent = count(rs.length);
  $("pending").textContent = count(
    s.jobs.filter((j) => j.state === "PENDING").length,
  );
  $("cpus").textContent = count(
    rs.reduce((a, j) => a + Number(j.cpus || 0), 0),
  );
  $("completed").textContent = count(
    s.trials.filter((t) => t.state === "DONE").length,
  );
  $("location").textContent = s.host + " / " + s.account;
  $("connection").textContent = s.user + " · SSH connected";
  $("build").textContent = "Git " + s.release;
  $("sync").textContent =
    "Queue sampled " + new Date(s.timestamp * 1000).toLocaleTimeString();
  renderJobs();
  $("campaigns").replaceChildren(
    ...s.campaigns.map((c) => {
      const n = el("div", null, "campaignCard"),
        h = el("div"),
        cov = c.coverage || {};
      h.append(el("strong", c.name), badge(c.state));
      n.append(
        h,
        el("code", c.path),
        el(
          "p",
          Object.entries(c.counts)
            .map(([k, v]) => k + " " + v)
            .join(" · ") ||
            (c.ready
              ? "Prepared snapshot available"
              : "Awaiting a run manifest or tasks"),
          "note",
        ),
      );
      if (c.asof || cov.train_end)
        n.append(
          el(
            "small",
            "Vintage " +
              readable(c.asof) +
              " · training through " +
              readable(cov.train_end) +
              " · reports through " +
              readable(cov.report_end),
          ),
        );
      if (c.error) n.append(el("pre", JSON.stringify(c.error, null, 2)));
      return n;
    }),
  );
  const warnings = [
    ...(s.warnings || []),
    ...(s.local_issues || []),
    ...(limits?.warnings || []),
  ];
  $("diagnostics").hidden = !warnings.length;
  $("warnings").textContent = warnings.join("\n");
  options(
    "source",
    s.sources.map((x) => [
      x.id,
      x.start +
        " – " +
        x.end +
        " · " +
        (x.debug ? "Synthetic" : "Historical") +
        " · " +
        x.id.slice(0, 8),
    ]),
  );
  options(
    "model",
    s.models.map((x) => [x, x]),
  );
  snapshots("sources", s.sources, false);
  snapshots("locals", s.local, true);
  $("localdir").textContent = s.local_directory;
  $("repos").replaceChildren(
    table(
      ["Repository", "Commit"],
      s.repos.map((r) => [el("code", r.path), r.commit]),
    ),
  );
  $("inventory").textContent =
    [...s.raw, ...s.sessions.map((x) => "tmux · " + x)].join("\n") ||
    "No raw directories or local tmux sessions reported.";
  $("dispatcher").textContent =
    s.dispatcher || "No console dispatcher log yet.";
  updateTransfer(s.transfer);
  renderTrials();
}
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  $("refresh").disabled = true;
  try {
    const [q, l] = await Promise.allSettled([api("overview"), api("limits")]);
    if (q.status === "rejected") throw q.reason;
    snapshot = q.value;
    if (l.status === "fulfilled") {
      limits = l.value;
      renderLimits();
    } else message(l.reason.message, true);
    if (historyVisible) historyRows = await api("recent");
    renderOverview();
    if (selectedView === "experiments") {
      await loadGrid();
      if (selectedTrial) await detail(selectedTrial);
    }
    if (selectedView === "data" && !$("lineage").children.length)
      await lineage();
  } finally {
    refreshing = false;
    $("refresh").disabled = false;
  }
}
async function lineage() {
  const rows = await api("lineage");
  $("lineage").replaceChildren(
    table(
      [
        "Source / observation",
        "Research use",
        "Stored files",
        "Receipt & coverage",
      ],
      rows.map((r) => [
        label(r.source, r.key),
        r.use,
        label(count(r.files) + " · " + bytes(r.bytes), r.path),
        label(
          Object.entries(r.observed)
            .map(([k, v]) => k + " " + v)
            .join(" · ") || "Coverage pending",
          r.digest
            ? r.receipt_file +
                " · recorded SHA-256 " +
                r.digest +
                " · " +
                readable(r.retrieved) +
                (r.receipt_rows == null || r.receipt_rows < 0
                  ? ""
                  : " · " + count(r.receipt_rows) + " raw rows")
            : "Transfer receipts: " + r.transfers,
        ),
      ]),
      "No raw inputs found in these workspaces. A prepared snapshot can still be inspected above.",
    ),
  );
}
const source = () => snapshot?.sources.find((x) => x.id === $("source").value);
function years() {
  const result = new Set(),
    text = $("years").value.trim();
  if (!text) return [];
  for (const part of text.split(",")) {
    const m = part.trim().match(/^(\d{4})(?:\s*[-–]\s*(\d{4}))?$/);
    if (
      !m ||
      Number(m[2] || m[1]) < Number(m[1]) ||
      Number(m[2] || m[1]) - Number(m[1]) > 150
    )
      throw Error("Enter years such as 1987, 1990–1992.");
    for (let y = +m[1]; y <= +(m[2] || m[1]); y++) result.add(y);
  }
  if (
    !source() ||
    [...result].some((y) => y < source().first || y > source().last)
  )
    throw Error("Select years within the eligible snapshot period.");
  return [...result].sort();
}
function selections() {
  const arr = JSON.parse($("custom").value);
  if (
    !Array.isArray(arr) ||
    arr.some((x) => x === null || typeof x !== "object" || Array.isArray(x))
  )
    throw Error("Enter a JSON array of parameter objects.");
  return [...new Map(arr.map((p) => [stable(p), p])).values()];
}
function summary() {
  const mode = $("mode").value;
  try {
    const ys = years(),
      n = mode === "defaults" ? grid.length : selections().length,
      jobs = ys.length * (mode === "independent" ? n : 1);
    $("batchCount").textContent =
      count(jobs) +
      " jobs · " +
      count(ys.length * n) +
      " candidate evaluations";
    $("submit").disabled = !ys.length || !n || jobs > 512;
    if (jobs > 512)
      $("batchCount").textContent += " · limit 512 jobs per batch";
  } catch (e) {
    $("batchCount").textContent = e.message;
    $("submit").disabled = true;
  }
}
function candidates() {
  const full = $("mode").value === "defaults";
  let current = [];
  try {
    current = selections().map(stable);
  } catch (e) {
    /* keep the editable draft */
  }
  $("custom").disabled = full;
  $("candidates").replaceChildren(
    ...grid.slice(page * size, (page + 1) * size).map((p) => {
      const l = el("label", null, "candidate"),
        box = el("input");
      box.type = "checkbox";
      box.disabled = full;
      box.checked = full || current.includes(stable(p));
      box.onchange = action(() => {
        const arr = selections().filter((v) => stable(v) !== stable(p));
        if (box.checked) arr.push(p);
        $("custom").value = JSON.stringify(arr, null, 2);
        summary();
      });
      l.append(box, el("code", stable(p)));
      return l;
    }),
  );
  $("gridCount").textContent = count(grid.length) + " profile defaults";
  $("prev").disabled = page === 0;
  $("next").disabled = (page + 1) * size >= grid.length;
  $("page").textContent = grid.length
    ? page + 1 + " / " + Math.ceil(grid.length / size)
    : "–";
  summary();
}
async function loadGrid() {
  const s = source(),
    model = $("model").value,
    profile = $("profile").value;
  const id = [s?.id, model, profile].join("|");
  if (id === gridKey) return;
  const request = ++gridVersion;
  gridKey = id;
  scoreVersion++;
  grid = [];
  page = 0;
  $("custom").value = "[]";
  scoreKey = "";
  $("performance").replaceChildren();
  $("scorePager").hidden = true;
  if (!s || !model) {
    candidates();
    return;
  }
  if (
    !$("years").value ||
    Number($("years").value) < s.first ||
    Number($("years").value) > s.last
  )
    $("years").value = String(s.first);
  if (
    !+$("compareYear").value ||
    +$("compareYear").value < s.first ||
    +$("compareYear").value > s.last
  )
    $("compareYear").value = s.first;
  try {
    const rows = await api("grid", {
      model,
      profile,
      debug: s.debug,
      source: s.id,
    });
    if (request !== gridVersion) return;
    grid = rows;
    $("custom").value = JSON.stringify(rows.slice(0, 1), null, 2);
    candidates();
  } catch (e) {
    if (request === gridVersion) gridKey = "";
    throw e;
  }
}
async function scores(n) {
  if (!$("model").value || !+$("compareYear").value) return;
  const args = {
    model: $("model").value,
    profile: $("profile").value,
    source: $("source").value,
    year: +$("compareYear").value,
    page: n,
  };
  const req = ++scoreVersion,
    data = await api("performance", args);
  if (req !== scoreVersion) return;
  scoreKey = JSON.stringify(args);
  scorePage = n;
  const cards = data.groups.map((g) => {
    const c = el("div", null, "campaignCard");
    c.append(
      el("b", g.origin),
      el("p", g.context, "mono"),
      el(
        "small",
        (g.snapshot
          ? "Snapshot " + g.snapshot.slice(0, 12)
          : "Snapshot unverified") +
          " · " +
          count(g.count) +
          " validation scores · " +
          count(g.defaults_scored) +
          " / " +
          count(g.default_total) +
          " profile defaults evaluated",
      ),
      el(
        "p",
        g.best
          ? "Lowest recorded validation MSE: " +
              Number(g.best.mse).toPrecision(7) +
              " with " +
              stable(g.best.params)
          : "No scored candidates.",
        "note",
      ),
      table(
        [
          "Candidate",
          "Parameters",
          "Validation MSE",
          "Fit choice",
          "Realized OOS R²",
        ],
        g.rows.map((s) => [
          s.default ? "Profile default" : "Custom",
          el("code", stable(s.params)),
          Number(s.mse).toPrecision(7),
          s.selected ? "Selected in this fit" : "–",
          s.oos?.r2_percent == null
            ? "–"
            : label(
                s.oos.r2_percent.toFixed(3) + "%",
                count(s.oos.rows) +
                  " stock-months · " +
                  s.oos.months +
                  " months",
              ),
        ]),
      ),
    );
    return c;
  });
  $("performance").replaceChildren(
    ...(cards.length
      ? cards
      : [
          el(
            "p",
            "No saved validation scores for this selection. Queue the default grid to establish a baseline.",
            "empty",
          ),
        ]),
  );
  const max = Math.ceil(
    Math.max(0, ...data.groups.map((g) => g.count)) / data.size,
  );
  $("scorePager").hidden = max <= 1;
  $("scorePrev").disabled = !n;
  $("scoreNext").disabled = n + 1 >= max;
  $("scorePage").textContent = n + 1 + " / " + max;
}
function renderTrials() {
  $("trials").replaceChildren(
    table(
      ["Trial", "State", "Grid", "Job / elapsed", "Last checkpoint"],
      [...snapshot.trials]
        .reverse()
        .map((t) => [
          button(t.year + " / " + t.model, () => detail(t.id)),
          badge(t.state),
          label(t.profile, t.candidates + " candidates · " + t.mode),
          label(t.job, t.elapsed),
          t.progress,
        ]),
      "No console trials queued in this workspace.",
    ),
  );
}
async function detail(id) {
  selectedTrial = id;
  const version = ++detailVersion,
    d = await api("detail", { id });
  if (version !== detailVersion) return;
  const s = d.spec,
    t = snapshot.trials.find((x) => x.id === id) || {},
    box = $("details"),
    actions = el("div", null, "actions");
  box.replaceChildren(
    el("h3", s.year + " / " + s.model + " · " + s.profile),
    el("p", id, "mono"),
    badge(t.state),
  );
  for (const name of ["pause", "resume", "retry"]) {
    if (
      t.state === "DONE" ||
      (name === "pause" && t.paused) ||
      (name === "resume" && !t.paused) ||
      (name === "retry" && t.state !== "BLOCKED")
    )
      continue;
    actions.append(
      button(name[0].toUpperCase() + name.slice(1), async () => {
        await api(name, { id });
        message("Requested " + name + " for " + s.year + " / " + s.model + ".");
        await refresh();
      }),
    );
  }
  box.append(
    actions,
    el(
      "pre",
      s.candidates.length > 12
        ? JSON.stringify(s.candidates.slice(0, 12), null, 1) +
            "\nFirst 12 of " +
            s.candidates.length
        : JSON.stringify(s.candidates, null, 2),
    ),
  );
  if (d.result) {
    box.append(
      el(
        "p",
        "Selected " +
          stable(d.result.selection) +
          " · validation MSE " +
          Number(d.result.mse).toPrecision(7),
      ),
      el("code", d.result.path),
    );
    if (d.result.oos)
      box.append(
        el(
          "p",
          "Realized OOS R² " +
            (d.result.oos.r2_percent == null
              ? "–"
              : d.result.oos.r2_percent.toFixed(3) + "%") +
            " · " +
            count(d.result.oos.rows) +
            " labeled stock-months",
        ),
      );
    box.append(
      button("Download fit and forecasts", async () => {
        await api("results", { id });
        message(
          "Download started. Data & access shows its progress and local path.",
        );
      }),
    );
    if (d.predictions.length) {
      const keys = Object.keys(d.predictions[0]);
      box.append(
        table(
          keys,
          d.predictions.map((r) => keys.map((k) => r[k])),
        ),
      );
    }
  }
  if (d.attempts.length)
    box.append(
      table(
        ["Job", "Partition", "CPU / GiB", "Wall min", "State"],
        d.attempts.map((a) => [
          a.job,
          a.partition,
          a.cpus + " / " + a.GiB,
          a.minutes,
          a.terminal || a.observed,
        ]),
      ),
    );
  if (d.log) box.append(el("pre", d.log));
}
document
  .querySelectorAll("[data-nav]")
  .forEach((b) => (b.onclick = () => view(b.dataset.nav)));
$("refresh").onclick = action(refresh);
for (const id of ["live", "recent"])
  $(id).onclick = action(async () => {
    historyVisible = id === "recent";
    $("recent").setAttribute("aria-pressed", historyVisible);
    $("live").setAttribute("aria-pressed", !historyVisible);
    if (historyVisible) historyRows = await api("recent");
    if (snapshot) renderJobs();
  });
for (const id of ["source", "model", "profile"])
  $(id).onchange = action(async () => {
    await loadGrid();
    await scores(0);
  });
$("mode").onchange = candidates;
$("custom").oninput = candidates;
$("years").oninput = summary;
$("prev").onclick = () => {
  page--;
  candidates();
};
$("next").onclick = () => {
  page++;
  candidates();
};
$("compare").onclick = action(() => scores(0));
$("scorePrev").onclick = action(() => scores(scorePage - 1));
$("scoreNext").onclick = action(() => scores(scorePage + 1));
$("submit").onclick = action(async () => {
  const btn = $("submit");
  btn.disabled = true;
  try {
    const mode = $("mode").value,
      r = await api("submit", {
        source: source().id,
        years: years(),
        model: $("model").value,
        profile: $("profile").value,
        mode,
        candidates: mode === "defaults" ? [] : selections(),
      });
    message(
      "Queued " +
        r.created +
        " new trials. Already registered: " +
        r.existing +
        ".",
    );
    await refresh();
    if (r.ids.length) await detail(r.ids[0]);
  } finally {
    summary();
  }
});
$("fresh").onclick = action(async () => {
  const name = $("campaignName").value.trim();
  const r = await api("fresh", { name });
  activeCampaign = name;
  $("wrds").disabled = false;
  $("attach").hidden = false;
  $("attach").textContent = r.terminal;
  message(
    "Campaign " +
      name +
      " is available at " +
      r.path +
      ". Open its terminal for any WRDS prompt.",
  );
  await refresh();
});
$("campaignName").oninput = () =>
  ($("wrds").disabled = $("campaignName").value.trim() !== activeCampaign);
$("wrds").onclick = action(async () => {
  $("attach").textContent = (
    await api("wrds", { name: activeCampaign })
  ).command;
});
$("reloadLineage").onclick = action(lineage);
action(refresh)();
setInterval(action(refresh), 30000);
setInterval(
  action(async () => {
    if (snapshot && selectedView === "data")
      updateTransfer(await api("transfer"));
  }),
  5000,
);

let scheduling;
function shape() {
  const v = scheduling?.classes[$("category").value];
  if (!v) return;
  [$("shapeCpu").value, $("shapeMem").value, $("shapeHours").value] = v;
}
async function loadPolicy() {
  scheduling = await api("policy");
  $("inflight").value = scheduling.inflight;
  $("burst").value = scheduling.submit_per_poll;
  $("poll").value = scheduling.poll_seconds;
  options(
    "category",
    Object.keys(scheduling.classes)
      .filter((c) => !["prepare", "report"].includes(c))
      .map((c) => [c, c]),
  );
  shape();
}
$("allocation").ontoggle = action(async () => {
  if ($("allocation").open) await loadPolicy();
});
$("category").onchange = shape;
$("setPolicy").onclick = action(async () => {
  const number = (id) => Number($(id).value);
  await api("set_policy", {
    category: $("category").value,
    inflight: number("inflight"),
    submit_per_poll: number("burst"),
    poll_seconds: number("poll"),
    cpu: number("shapeCpu"),
    memory: number("shapeMem"),
    hours: number("shapeHours"),
  });
  message("Saved. The dispatcher reads the new policy on its next poll.");
  await loadPolicy();
});
