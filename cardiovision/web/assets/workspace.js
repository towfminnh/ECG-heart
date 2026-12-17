import { copy } from "./workspace-copy.js";
import { language } from "./language.js";
import { plotWaveform } from "./waveform.js";

const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const labels = ["NORM", "MI", "STTC", "CD", "HYP"];
const thresholds = ["0.45", "0.25", "0.40", "0.40", "0.25"];
const leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
const views = ["overview", "test", "usage", "keys", "members", "settings"];
const next = new URLSearchParams(location.search).get("next");
let view = ["test", "keys"].includes(next) ? next : "overview";
let state;
let pending;
let mode = "login";
let message;
let recording;
let raw;
let result;
let usage;
let sample = true;
let running = false;
let revision = 0;
let runController;
const channel = new BroadcastChannel("tdm-context");

const t = (key) => copy[key]?.[language === "vi" ? 0 : 1] ?? key;
const active = () => state?.active_organization;
const option = (value, title) => Object.assign(document.createElement("option"), { value, textContent: title });

function status(key, seconds) {
  message = [key, seconds];
  $("#workspace-status").textContent = key ? t(key).replace("{seconds}", seconds ?? "") : "";
}

class RequestError extends Error {
  constructor(response, data) {
    super(data?.code || "unavailable");
    this.status = response.status;
    this.seconds = Number(response.headers.get("Retry-After"));
  }
}

async function api(route, { method = "GET", body, signal } = {}) {
  const headers = {};
  if (state) headers["X-CSRF-Token"] = state.csrf_token;
  if (active()) headers["X-Organization"] = active().id;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(route, {
    method, headers, body: body === undefined ? undefined : typeof body === "string" ? body : JSON.stringify(body),
    signal: signal ?? AbortSignal.timeout(10000), cache: "no-store",
  });
  const payload = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) throw new RequestError(response, payload);
  return payload;
}

function hideKey() {
  $("#new-key").hidden = true;
  $("#key-value").textContent = "";
}

function clearSignal() {
  revision++;
  runController?.abort();
  runController = null;
  running = false;
  recording = raw = result = undefined;
  $("#ecg-file").value = "";
  $("#test-lead").disabled = true;
  const canvas = $("#test-waveform");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  canvas.removeAttribute("aria-label");
  paintResult();
}

function clearWorkspace() {
  clearSignal();
  hideKey();
  usage = undefined;
  $("#usage-metrics").replaceChildren();
  $("#overview-usage").textContent = "";
  for (const id of ["key-list", "member-list", "invite-list"]) $(`#${id}`).replaceChildren();
  $("#invite-form").reset();
  $("#key-form").reset();
  $("#key-form select").replaceChildren();
  $("#team-form").reset();
}

function paintAccount() {
  const password = $("#account-form input[name=password]");
  const email = $("#account-form input[name=email]");
  const loggedIn = !!state;
  const verified = state?.verified === true;
  const passwordNeeded = ["login", "register", "reset"].includes(mode);
  $("#account-panel").hidden = verified && mode !== "reset";
  $("#account-title").textContent = t(loggedIn && !verified ? "verifyPrompt" : mode);
  $("#account-submit").textContent = t(loggedIn && !verified ? "resend" : mode);
  $("#account-actions").hidden = mode === "reset" || loggedIn;
  $("#email-field").hidden = mode === "reset";
  email.disabled = mode === "reset" || (loggedIn && !verified);
  if (loggedIn && !verified) email.value = state.email;
  $("#password-field").hidden = !passwordNeeded || (loggedIn && !verified);
  password.disabled = $("#password-field").hidden;
  password.minLength = mode === "login" ? 1 : 12;
  password.autocomplete = mode === "login" ? "current-password" : "new-password";
}

function paintContext() {
  const org = active();
  const verified = state?.verified === true;
  if (org && org.role !== "Owner" && ["keys", "members"].includes(view)) {
    view = "test";
    status("denied");
  }
  $("#team-context").textContent = org ? `${org.name} · ${t(org.role.toLowerCase())}` : state?.email ?? "";
  $("#logout").hidden = !state;
  $("#workspace-main").hidden = !org;
  $("#setup-panel").hidden = !verified || (!!org && view !== "settings" && pending?.purpose !== "invite");
  $("#team-form").hidden = !verified || pending?.purpose === "invite";
  $("#select-form").hidden = !verified || !state.organizations.length || pending?.purpose === "invite";
  $("#accept-invite").hidden = !verified || pending?.purpose !== "invite";
  const select = $("#select-form select");
  select.replaceChildren(...(state?.organizations ?? []).map((team) => option(team.id, `${team.name} · ${team.role}`)));
  if (org) select.value = org.id;
  all("[data-owner]").forEach((item) => item.hidden = org?.role !== "Owner");
  all("[data-screen]").forEach((item) => item.hidden = item.dataset.screen !== view);
  all(".workspace-tabs [data-view]").forEach((item) => {
    if (item.dataset.view === view) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  paintAccount();
}

function setState(value) {
  if (state?.csrf_token !== value?.csrf_token || active()?.id !== value?.active_organization?.id) clearWorkspace();
  state = value;
  paintContext();
}

async function report(error) {
  if (error.message === "invalid_session" || error.message === "stale_organization" || error.message === "organization_required") {
    clearWorkspace();
    await syncSession();
  }
  const codes = {
    invalid_session: "signedOut", stale_organization: "selectDenied", organization_required: "noTeam",
    invalid_credentials: "credentials", invalid_link: "invalidLink", invalid_account_input: "invalidInput",
    permission_denied: "denied", invalid_csrf: "denied", resource_not_found: "gone",
    invalid_ecg: "invalidSignal", body_too_large: "largeFile", already_member: "alreadyMember",
  };
  if (error.status === 429) status("retry", error.seconds);
  else status(codes[error.message] ?? "unavailable");
}

async function syncSession() {
  const previous = state?.csrf_token;
  try {
    const latest = await api("/portal/session");
    if (state?.csrf_token === previous) setState(latest);
  } catch (error) {
    if (state?.csrf_token === previous) setState(undefined);
    if (error.status !== 401) status("unavailable");
  }
}

function row(target, text, action, onClick) {
  const li = document.createElement("li");
  const label = document.createElement("span");
  label.textContent = text;
  li.append(label);
  if (action) {
    const button = Object.assign(document.createElement("button"), {
      type: "button", className: "button outline", textContent: t(action),
    });
    button.addEventListener("click", () => perform(button, onClick));
    li.append(button);
  }
  target.append(li);
}

function paintUsage() {
  if (!usage) return;
  const day = new Date(usage.utc_day + "T00:00:00Z");
  day.setUTCDate(day.getUTCDate() + 1);
  const fields = {
    reserved: usage.reserved_requests, successful: usage.successful_requests,
    remaining: Math.max(0, usage.daily_limit - usage.reserved_requests),
    daily: usage.daily_limit, minute: usage.minute_limit,
    resetUtc: day.toISOString().slice(0, 10) + " 00:00",
  };
  $("#usage-metrics").replaceChildren(...Object.entries(fields).map(([key, value]) => {
    const group = document.createElement("div");
    group.append(Object.assign(document.createElement("dt"), {textContent: t(key)}),
                 Object.assign(document.createElement("dd"), {textContent: value}));
    return group;
  }));
  $("#overview-usage").textContent = usage.reserved_requests ? `${t("remaining")} · ${fields.remaining}` : t("firstRun");
}

async function loadUsage() {
  const key = state?.csrf_token;
  const response = await api("/portal/usage");
  if (state?.csrf_token === key) {
    usage = response;
    paintUsage();
  }
}

async function refreshView() {
  if (!active()) return;
  const key = state.csrf_token;
  if (view === "usage" || view === "overview") await loadUsage();
  if (view === "keys") {
    const data = await api("/portal/keys");
    if (view !== "keys" || state?.csrf_token !== key) return;
    $("#key-form select").replaceChildren(...data.applications.map((app) => option(app.id, app.name)));
    const target = $("#key-list");
    target.replaceChildren();
    const names = new Map(data.applications.map((app) => [app.id, app.name]));
    for (const item of data.keys) row(target,
      [names.get(item.application_id), item.id, ...item.scopes, t(item.revoked ? "revoked" : "active")].join(" · "),
      item.revoked ? null : "revoke", async () => {
        if (!confirm(`${t("revoke")} ${item.id}?`)) return;
        await api(`/portal/keys/${item.id}`, {method: "DELETE"});
        await refreshView();
      });
  }
  if (view === "members") {
    const [members, invites] = await Promise.all([api("/portal/members"), api("/portal/invitations")]);
    if (view !== "members" || state?.csrf_token !== key) return;
    const memberList = $("#member-list");
    const inviteList = $("#invite-list");
    memberList.replaceChildren();
    inviteList.replaceChildren();
    for (const member of members) row(memberList, `${member.email} · ${member.role}`,
      member.role === "Owner" ? null : "remove", async () => {
        if (!confirm(`${t("remove")} ${member.email}?`)) return;
        await api(`/portal/members/${member.id}`, {method: "DELETE"});
        await refreshView();
      });
    for (const invite of invites) row(inviteList,
      `${invite.email} · ${t("expires")} ${new Date(invite.expires * 1000).toISOString().slice(0, 16).replace("T", " ")}`,
      "cancel", async () => {
        await api(`/portal/invitations/${invite.id}`, {method: "DELETE"});
        await refreshView();
      });
  }
}

async function perform(button, handler) {
  button.disabled = true;
  status();
  try { await handler(); }
  catch (error) { await report(error); }
  finally { button.disabled = false; }
}

function bindForm(selector, action) {
  $(selector).addEventListener("submit", (event) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    void perform(event.submitter, () => action(data));
  });
}

function applyLanguage() {
  document.title = `${t("workspace")} · TDM`;
  all("[data-copy]").forEach((element) => element.textContent = t(element.dataset.copy));
  if (message) status(...message);
  paintContext();
  paintResult();
  paintUsage();
  draw();
}

function paintResult() {
  const rows = labels.map((code, index) => {
    const group = document.createElement("div");
    const selected = result?.predicted_labels.includes(code);
    group.className = selected ? "score selected" : "score";
    const value = result?.scores[code];
    const dd = document.createElement("dd");
    dd.append(Object.assign(document.createElement("output"), {textContent: Number.isFinite(value) ? value.toFixed(4) : "—"}),
              Object.assign(document.createElement("span"), {textContent: `${thresholds[index]}${result ? " · " + t(selected ? "selected" : "below") : ""}`}));
    group.append(Object.assign(document.createElement("dt"), {textContent: code}), dd);
    return group;
  });
  $("#test-scores").replaceChildren(...rows);
  $("#result-json").hidden = !result;
  $("#result-json").open = false;
  $("#result-json pre").textContent = result ? JSON.stringify(result, null, 2) : "";
  $("#test-source").textContent = recording ? t(sample ? "sample" : "fileReady") : "";
  $("#test-run").disabled = running || !recording;
}

function draw() {
  if (!recording || $("#test-waveform").clientWidth === 0) return;
  const name = $("#test-lead").value;
  plotWaveform($("#test-waveform"), recording.samples[leads.indexOf(name)]);
  $("#test-waveform").setAttribute("aria-label", `ECG · ${t("lead")} ${name} · 10 s`);
}

function validEcg(data) {
  return data && Object.keys(data).length === 4 && data.sampling_rate_hz === 100 && data.units === "mV" &&
    Array.isArray(data.lead_order) && data.lead_order.length === 12 && leads.every((lead, i) => data.lead_order[i] === lead) &&
    Array.isArray(data.samples) && data.samples.length === 12 &&
    data.samples.every((lead) => Array.isArray(lead) && lead.length === 1000 && lead.every(Number.isFinite));
}

function prepared(data, text) {
  if (!validEcg(data)) { status("invalidFile"); return; }
  recording = data;
  raw = text;
  sample = text === undefined;
  $("#test-lead").disabled = false;
  paintResult();
  draw();
}

async function contextChange(value) {
  setState(value);
  channel.postMessage("updated");
  await refreshView();
}

all("[data-mode]").forEach((button) => button.addEventListener("click", () => {
  mode = button.dataset.mode;
  $("#account-form input[name=password]").value = "";
  status();
  paintAccount();
}));

all("[data-view]").forEach((button) => button.addEventListener("click", () => {
  if (view === button.dataset.view || !views.includes(button.dataset.view)) return;
  clearSignal();
  hideKey();
  view = button.dataset.view;
  paintContext();
  void refreshView().catch(report);
}));

bindForm("#account-form", async (data) => {
  const route = {login: "login", register: "register", forgot: "password/forgot", resend: "verification/resend", reset: "password/reset"};
  const entered = {email: data.get("email") ?? state?.email, language};
  const password = data.get("password");
  $("#account-form input[name=password]").value = "";
  if (["login", "register"].includes(mode) && !state) entered.password = password;
  if (mode === "reset") {
    await api("/portal/password/reset", {method: "POST", body: {token: pending.token, password}});
    pending = undefined;
    mode = "login";
    await contextChange(undefined);
    status("resetDone");
  } else if (mode === "login" && !state) {
    await contextChange(await api("/portal/login", {method: "POST", body: entered}));
    if (!active() && state.verified && !pending) status("noTeam");
  } else {
    await api(`/portal/${state ? route.resend : route[mode]}`, {method: "POST", body: entered});
    status("mail");
  }
});

bindForm("#team-form", async (data) => {
  if (view === "settings") view = "overview";
  await contextChange(await api("/portal/organizations", {method: "POST", body: {name: data.get("name")}}));
});
bindForm("#select-form", async (data) => {
  if (view === "settings") view = "overview";
  await contextChange(await api("/portal/organizations/select", {method: "POST", body: {organization_id: data.get("organization_id")}}));
});
bindForm("#invite-form", async (data) => {
  await api("/portal/invitations", {method: "POST", body: {email: data.get("email"), language}});
  $("#invite-form").reset();
  status("mail");
  await refreshView();
});
bindForm("#key-form", async (data) => {
  hideKey();
  const session = state.csrf_token;
  const issued = await api("/portal/keys", {method: "POST", body: {
    application_id: data.get("application_id"), scopes: data.getAll("scope"),
  }});
  if (state?.csrf_token !== session || view !== "keys") return;
  $("#key-value").textContent = issued.api_key;
  $("#new-key").hidden = false;
  await refreshView();
});

$("#accept-invite").addEventListener("click", (event) => perform(event.currentTarget, async () => {
  const joined = await api("/portal/invitations/accept", {method: "POST", body: {token: pending.token}});
  pending = undefined;
  view = "test";
  await contextChange(joined);
}));
$("#logout").addEventListener("click", (event) => perform(event.currentTarget, async () => {
  clearWorkspace();
  await api("/portal/logout", {method: "POST"});
  mode = "login";
  $("#account-form").reset();
  await contextChange(undefined);
}));
$("#copy-key").addEventListener("click", (event) => perform(event.currentTarget, async () => {
  await navigator.clipboard.writeText($("#key-value").textContent);
  status("copied");
}));
$("#hide-key").addEventListener("click", hideKey);
$("#refresh-usage").addEventListener("click", (event) => perform(event.currentTarget, loadUsage));
document.addEventListener("tdm-language-change", () => {
  applyLanguage();
  void refreshView().catch(report);
});
$("#test-lead").replaceChildren(...leads.map((lead) => option(lead, lead)));
$("#test-lead").value = "II";
$("#test-lead").addEventListener("change", draw);
new ResizeObserver(draw).observe($("#test-waveform"));

$("#use-sample").addEventListener("click", (event) => perform(event.currentTarget, async () => {
  clearSignal();
  const current = revision;
  const data = await api("/demo/sample.json");
  if (revision === current) prepared(data);
}));
$("#choose-file").addEventListener("click", async () => {
  try {
    const current = await api("/portal/session");
    if (!active() || active().id !== current.active_organization?.id || current.csrf_token !== state.csrf_token) {
      setState(current);
      status("selectDenied");
      return;
    }
    $("#ecg-file").click();
  } catch (error) { await report(error); }
});
$("#ecg-file").addEventListener("change", async (event) => {
  const file = event.currentTarget.files[0];
  clearSignal();
  status();
  if (!file) return;
  if (file.size > 512 * 1024) { status("largeFile"); return; }
  const current = revision;
  try {
    const text = await file.text();
    if (revision === current) prepared(JSON.parse(text), text);
  } catch {
    if (revision === current) status("invalidFile");
  }
});
$("#test-run").addEventListener("click", async () => {
  if (running || !active() || !recording) return;
  const current = revision;
  running = true;
  result = undefined;
  runController = new AbortController();
  paintResult();
  status("running");
  try {
    const data = await api(sample ? "/portal/predictions/sample" : "/portal/predictions", {
      method: "POST", body: raw, signal: AbortSignal.any([runController.signal, AbortSignal.timeout(10000)]),
    });
    if (revision === current) {
      result = data;
      status();
    }
  } catch (error) {
    if (revision === current) {
      if (["TimeoutError", "TypeError"].includes(error.name)) status("timeout");
      else await report(error);
    }
  } finally {
    if (revision === current) {
      running = false;
      runController = null;
      paintResult();
      await loadUsage().catch(() => {});
    }
  }
});

channel.addEventListener("message", async () => {
  clearWorkspace();
  await syncSession();
  await refreshView().catch(report);
});
window.addEventListener("focus", () => {
  if (state) void syncSession();
});
window.addEventListener("pagehide", () => {
  clearWorkspace();
  setState(undefined);
  pending = undefined;
  $("#account-form").reset();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted) location.reload();
});

async function processLink() {
  const match = /^#(verify|reset|invite)=([A-Za-z0-9_-]{43})$/.exec(location.hash);
  if (!match) return;
  history.replaceState(null, "", location.pathname + location.search);
  const [, purpose, token] = match;
  if (purpose === "verify") {
    try {
      await api("/portal/verify", {method: "POST", body: {token}});
      mode = "login";
      paintAccount();
      status("verified");
      channel.postMessage("updated");
    } catch (error) { await report(error); }
    await syncSession();
  } else {
    pending = {purpose, token};
    mode = purpose === "reset" ? "reset" : "login";
    paintContext();
  }
}
window.addEventListener("hashchange", () => void processLink());
applyLanguage();
await processLink();
await syncSession();
await refreshView().catch(report);
