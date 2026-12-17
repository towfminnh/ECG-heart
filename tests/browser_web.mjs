// Browser acceptance for the local service, using Node 22+ and Chrome's DevTools protocol.
import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { promisify } from "node:util";

const base = process.env.CARDIO_TEST_URL || "http://127.0.0.1:8765";
const profile = await mkdtemp(join(tmpdir(), "tdm-browser-"));
const browser = spawn(process.env.CHROME_PATH || "google-chrome", [
  "--headless=new", "--no-first-run", "--disable-dev-shm-usage", "--renderer-process-limit=2",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank",
], { stdio: "ignore" });
const stopped = new Promise((resolve) => browser.once("close", resolve));
let socket;

async function until(check, description) {
  for (let attempt = 0; attempt < 100; attempt++) {
    const value = await check();
    if (value) return value;
    await delay(75);
  }
  throw new Error(`Timed out waiting for ${description}`);
}

try {
  const port = await until(async () => {
    try { return (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0]; }
    catch (error) { if (error.code !== "ENOENT") throw error; }
  }, "Chrome");
  const [page] = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json())
    .filter((target) => target.type === "page");
  socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });

  let commandId = 0;
  const pending = new Map();
  const crashes = [];
  let dialogType;
  socket.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data);
    if (message.method === "Runtime.exceptionThrown") crashes.push(message.params.exceptionDetails.text);
    if (message.method === "Page.javascriptDialogOpening") dialogType = message.params.type;
    const command = pending.get(message.id);
    if (!command) return;
    pending.delete(message.id);
    if (message.error) command.reject(new Error(message.error.message));
    else command.resolve(message.result);
  });
  function send(method, params = {}) {
    const id = ++commandId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const value = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    assert.equal(value.exceptionDetails, undefined, expression);
    return value.result.value;
  }
  async function visit(path) {
    await send("Page.navigate", { url: base + path });
    await until(async () => {
      return await evaluate(`location.href === ${JSON.stringify(base + path)} && document.readyState === 'complete'`);
    }, path);
  }

  await send("Runtime.enable");
  await send("Page.enable");
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  for (const [width, height] of [[1440, 900], [1024, 768], [768, 1024], [390, 844], [320, 800]]) {
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
    for (const path of ["/", "/evaluation", "/api-docs"]) {
      await visit(path);
      const [contentWidth, visibleWidth] = await evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]");
      assert.equal(contentWidth, visibleWidth, `${path} at ${width}`);
      assert.equal(await evaluate("document.querySelector('nav a[aria-current]').getAttribute('href')"), path);
      assert.equal(await evaluate("document.querySelector('.brand img').naturalWidth > 0"), true);
      if (process.env.CARDIO_TEST_SHOTS && [1440, 390].includes(width)) {
        const capture = await send("Page.captureScreenshot", { format: "png" });
        await writeFile(join(process.env.CARDIO_TEST_SHOTS, `${path.slice(1) || "demo"}-${width}.png`),
          Buffer.from(capture.data, "base64"));
      }
    }
  }

  for (const [width, height] of [[1440, 900], [390, 844]]) {
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
    const start = performance.now();
    await visit("/");
    assert.equal(await evaluate("document.documentElement.lang"), "vi");
    assert.match(await evaluate("document.querySelector('h1').textContent"), /Phân tích ECG/);
    assert.equal(await evaluate("document.querySelector('#hero-run').getBoundingClientRect().bottom <= innerHeight"), true);
    await evaluate("document.querySelector('#hero-run').click()");
    await until(() => evaluate("!document.querySelector('#model-version').hidden"), "CV sample prediction");
    assert.equal(await evaluate("[...document.querySelectorAll('.score output')].filter(node => node.textContent !== '—').length"), 5);
    assert.equal(await evaluate("[...document.querySelectorAll('[data-cutoff]')].every(node => node.textContent.startsWith(node.dataset.cutoff))"), true);
    await evaluate("document.querySelector('a[href=\x22#fold10-case\x22]').click()");
    await until(() => evaluate("location.hash === '#fold10-case'"), "CV benchmark anchor");
    assert.match(await evaluate("document.querySelector('#fold10-case').textContent"), /0\.0255/);
    assert.match(await evaluate("document.querySelector('#fold10-case').textContent"), /0\.25/);
    assert.equal(await evaluate("document.querySelector('#fold10-case a').pathname + document.querySelector('#fold10-case a').hash"), "/evaluation#per-label");
    const seconds = (performance.now() - start) / 1000;
    assert.ok(seconds < 60, `CV walkthrough at ${width}px in ${seconds.toFixed(2)} seconds`);
    console.log(`CV scripted walkthrough at ${width}px reached the sample result and error case in ${seconds.toFixed(2)} s.`);
  }

  await visit("/");
  await evaluate("document.querySelector('#language').click()");
  assert.equal(await evaluate("document.documentElement.lang"), "en");
  for (const path of ["/evaluation", "/api-docs"]) {
    await visit(path);
    assert.equal(await evaluate("document.documentElement.lang"), "en");
    assert.equal(await evaluate("document.querySelector('nav a[aria-current]').textContent"), path === "/evaluation" ? "Evaluation" : "API Docs");
  }
  assert.match(await evaluate("document.querySelector('#swagger-note').textContent"), /Protected requests require your API key/);
  assert.equal(await evaluate(`document.querySelector('a[download="sample.json"]').pathname`), "/demo/sample.json");
  await visit("/");
  await until(() => evaluate("!document.querySelector('#lead').disabled"), "public waveform");
  assert.equal(await evaluate("document.querySelector('#lead').options.length"), 12);
  await evaluate("document.querySelector('#lead').value = 'V3'; document.querySelector('#lead').dispatchEvent(new Event('change'))");
  assert.match(await evaluate("document.querySelector('#waveform').getAttribute('aria-label')"), /lead V3/);

  await evaluate("document.querySelector('#run').focus()");
  assert.equal(await evaluate("document.activeElement.id"), "run");
  for (const type of ["keyDown", "keyUp"]) {
    await send("Input.dispatchKeyEvent", {
      type, key: " ", code: "Space", windowsVirtualKeyCode: 32,
      ...(type === "keyDown" ? { text: " " } : {}),
    });
  }
  await until(() => evaluate("!document.querySelector('#model-version').hidden"), "real model prediction");
  assert.match(await evaluate("document.querySelector('#model-version').textContent"), /^ptbxl-ecg-resnet@/);
  assert.equal(await evaluate(String.raw`[...document.querySelectorAll('.score output')].filter(el => /^(0\.\d{4}|1\.0000)$/.test(el.textContent)).length`), 5);
  const scores = await evaluate("[...document.querySelectorAll('.score output')].map(el => el.textContent)");
  await evaluate(`window.savedFetch = window.fetch;
    window.languageRequests = 0;
    window.fetch = (...args) => { window.languageRequests++; return window.savedFetch(...args); };
    document.querySelector('#language').click();`);
  assert.equal(await evaluate("document.documentElement.lang"), "vi");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.score output')].map(el => el.textContent)"), scores);
  assert.match(await evaluate("document.querySelector('#waveform').getAttribute('aria-label')"), /chuyển đạo V3/);
  await evaluate("document.querySelector('#language').click()");
  assert.equal(await evaluate("window.languageRequests"), 0);
  await evaluate("window.fetch = window.savedFetch");

  await evaluate(`window.savedFetch = window.fetch;
    window.fetch = (path, init) => path === '/demo/prediction' ?
      new Promise(resolve => { window.resolveTest = resolve; }) : window.savedFetch(path, init);
    document.querySelector('#run').click();`);
  assert.equal(await evaluate("document.querySelector('#run').disabled"), true);
  assert.match(await evaluate("document.querySelector('#prediction-status').textContent"), /Running inference/);
  await until(() => evaluate("typeof window.resolveTest === 'function'"), "request sent");
  await evaluate("window.resolveTest(new Response('', {status: 503}))");
  await until(() => evaluate("!document.querySelector('#run').disabled"), "retry enabled");
  assert.match(await evaluate("document.querySelector('#prediction-status').textContent"), /unavailable/);
  assert.equal(await evaluate("document.querySelector('#model-version').hidden"), true);

  await evaluate(`window.fetch = async (path, init) => path === '/demo/prediction' ?
      new Response('', {status: 429, headers: {'Retry-After': '17'}}) : window.savedFetch(path, init);
    document.querySelector('#run').click();`);
  await until(() => evaluate("!document.querySelector('#run').disabled"), "rate-limit response");
  assert.match(await evaluate("document.querySelector('#prediction-status').textContent"), /17 seconds/);
  await evaluate("window.fetch = window.savedFetch; document.querySelector('#run').click();");
  await until(() => evaluate("!document.querySelector('#model-version').hidden"), "successful retry");

  if (process.env.CARDIO_TEST_MAIL_URL) {
    await evaluate("document.querySelector('#language').click()");
    const mailbox = process.env.CARDIO_TEST_MAIL_URL;
    const email = `browser-${Date.now()}@example.test`;
    const colleague = email.replace("browser-", "colleague-");
    const password = "local-browser-test-password";
    const fill = async (name, value) => evaluate(
      `document.querySelector(${JSON.stringify(name)}).value = ${JSON.stringify(value)}; true`,
    );
    const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click(); true`);
    const waitText = (selector, expected) => until(() => evaluate(
      `document.querySelector(${JSON.stringify(selector)}).textContent.includes(${JSON.stringify(expected)})`,
    ), expected);
    async function mailFragment(address, purpose) {
      return until(async () => {
        const response = await fetch(`${mailbox}/api/v1/messages`);
        const data = await response.json();
        for (const message of data.messages ?? []) {
          if (!message.To.some((recipient) => recipient.Address === address)) continue;
          const detail = await (await fetch(`${mailbox}/api/v1/message/${message.ID}`)).json();
          const fragment = detail.Text.match(new RegExp(`#${purpose}=[A-Za-z0-9_-]{43}`))?.[0];
          if (fragment) {
            if (purpose === "verify") assert.equal(message.Subject, "Verify your TDM email");
            return fragment;
          }
        }
      }, `${purpose} email delivery`);
    }
    async function credentials(address) {
      await fill('#account-form input[name=email]', address);
      await fill('#account-form input[name=password]', password);
      await click("#account-submit");
    }
    async function register(address) {
      await click('[data-mode="register"]');
      await credentials(address);
      await waitText("#workspace-status", "Check your mailbox");
      await send("Page.navigate", {url: base + "/workspace" + await mailFragment(address, "verify")});
      await waitText("#workspace-status", "Email verified");
      assert.equal(await evaluate("location.hash"), "");
    }
    async function checkUsage(reserved) {
      await click('.workspace-tabs [data-view="usage"]');
      await until(() => evaluate(`document.querySelector('#usage-metrics dd')?.textContent === '${reserved}'`),
        `organization usage of ${reserved}`);
    }
    for (const width of [1440, 1024, 768, 390, 320]) {
      await send("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: false });
      await visit("/workspace");
      await until(() => evaluate("document.querySelector('#language').textContent === 'EN'"), "VI default");
      assert.equal(await evaluate("document.documentElement.scrollWidth === document.documentElement.clientWidth"), true);
    }
    await click("#language");
    await waitText("#account-title", "Sign in");
    await register(email);
    assert.equal(await evaluate("document.documentElement.lang"), "en");
    await credentials(email);
    await until(() => evaluate("!document.querySelector('#team-form').closest('[hidden]')"), "organization setup");
    await fill('#team-form input[name=name]', "Browser Research");
    await click("#team-form button");
    await waitText("#team-context", "Browser Research · Owner");
    await visit("/");
    await click("#run");
    await until(() => evaluate("!document.querySelector('#model-version').hidden"), "signed-in Demo inference");
    await visit("/workspace?next=test");
    await waitText("#team-context", "Browser Research · Owner");
    await click('.workspace-tabs [data-view="test"]');
    await click("#use-sample");
    await until(() => evaluate("!document.querySelector('#test-run').disabled"), "workspace sample");
    await click("#test-run");
    await until(() => evaluate("!document.querySelector('#result-json').hidden"), "workspace real inference");
    assert.equal(await evaluate("document.querySelectorAll('#test-scores output').length"), 5);
    assert.match(await evaluate("JSON.parse(document.querySelector('#result-json pre').textContent).model_version"), /^ptbxl-ecg-resnet@/);
    await send("Emulation.setDeviceMetricsOverride", {width: 1440, height: 900, deviceScaleFactor: 1, mobile: false});
    assert.equal(await evaluate("document.documentElement.scrollWidth === document.documentElement.clientWidth"), true);
    await evaluate(`(async () => {
      const file = await (await fetch('/demo/sample.json')).text();
      const transfer = new DataTransfer();
      transfer.items.add(new File([file], 'synthetic-test-file.json', {type: 'application/json'}));
      document.querySelector('#ecg-file').files = transfer.files;
      document.querySelector('#ecg-file').dispatchEvent(new Event('change'));
    })()`);
    await waitText("#test-source", "JSON is ready");
    assert.equal(await evaluate("document.querySelector('#result-json pre').textContent"), "");
    await click("#test-run");
    await until(() => evaluate("!document.querySelector('#result-json').hidden"), "private file inference");
    assert.equal(await evaluate("document.querySelector('#ecg-file').files.length"), 0);
    await evaluate(`window.portalFetch = window.fetch;
      window.portalAttempts = 0;
      window.fetch = async (path, init) => {
        if (path === '/portal/predictions') {
          window.portalAttempts++;
          throw new DOMException('Synthetic timeout', 'TimeoutError');
        }
        return window.portalFetch(path, init);
      };`);
    await click("#test-run");
    await waitText("#workspace-status", "Check Usage before retrying");
    assert.equal(await evaluate("document.querySelector('#result-json pre').textContent"), "");
    assert.equal(await evaluate("window.portalAttempts"), 1);
    assert.equal(await evaluate("document.querySelector('#test-run').disabled"), false);
    await evaluate("window.fetch = window.portalFetch");
    await click('.workspace-tabs [data-view="usage"]');
    await until(() => evaluate("[...document.querySelectorAll('#usage-metrics dd')].slice(0,2).every(node => node.textContent === '3') && document.querySelector('#usage-metrics dd') !== null"), "three accounted runs");
    assert.equal(await evaluate("document.querySelector('#result-json pre').textContent"), "");
    await click('.workspace-tabs [data-view="keys"]');
    await until(() => evaluate("document.querySelector('#key-form select').options.length > 0"), "default application");
    await click("#key-form button");
    await until(() => evaluate("!document.querySelector('#new-key').hidden"), "one-time API key");
    const secret = await evaluate("document.querySelector('#key-value').textContent");
    const sample = await (await fetch(base + "/demo/sample.json")).text();
    const integration = await fetch(base + "/v1/predictions", {
      method: "POST", headers: {Authorization: `Bearer ${secret}`, "Content-Type": "application/json"}, body: sample,
    });
    assert.equal(integration.status, 200);
    await click("#hide-key");
    assert.equal(await evaluate("document.querySelector('#key-value').textContent"), "");
    await click('.workspace-tabs [data-view="usage"]');
    await until(() => evaluate("document.querySelector('#usage-metrics dd')?.textContent === '4'"), "API reconciliation");
    await click('.workspace-tabs [data-view="keys"]');
    await waitText("#key-list", "Active");
    const revoke = click("#key-list button");
    await until(() => dialogType === "confirm", "key revocation confirmation");
    await send("Page.handleJavaScriptDialog", {accept: true});
    await revoke;
    await waitText("#key-list", "Revoked");
    const afterRevoke = await fetch(base + "/v1/predictions", {
      method: "POST", headers: {Authorization: `Bearer ${secret}`, "Content-Type": "application/json"}, body: sample,
    });
    assert.equal(afterRevoke.status, 401);

    await click('.workspace-tabs [data-view="members"]');
    await fill('#invite-form input[name=email]', colleague);
    await click("#invite-form button");
    const invitation = await mailFragment(colleague, "invite");
    await click("#logout");
    await until(() => evaluate("!document.querySelector('#account-panel').hidden"), "colleague account");
    await register(colleague);
    await credentials(colleague);
    await until(() => evaluate("!document.querySelector('#team-form').closest('[hidden]')"), "second organization setup");
    await fill('#team-form input[name=name]', "Independent Research");
    await click("#team-form button");
    await waitText("#team-context", "Independent Research · Owner");
    const secondOrg = await evaluate(`fetch("/portal/session").then(r => r.json()).then(s => s.active_organization.id)`);
    await checkUsage(0);

    await send("Page.navigate", {url: base + "/workspace" + invitation});
    await until(() => evaluate("!document.querySelector('#accept-invite').closest('[hidden]')"), "invitation action");
    await click("#accept-invite");
    await waitText("#team-context", "Browser Research · Member");
    await checkUsage(4);
    assert.equal(await evaluate("document.querySelector('.workspace-tabs [data-view=keys]').hidden"), true);
    assert.equal(await evaluate(`(async () => {
      const state = await fetch("/portal/session").then(r => r.json());
      const response = await fetch("/portal/keys", {headers: {"X-Organization": state.active_organization.id}});
      return response.status;
    })()`), 403);
    await visit("/");
    await click("#hero-run");
    await until(() => evaluate("!document.querySelector('#model-version').hidden"), "Member inference");
    await visit("/workspace");
    await waitText("#team-context", "Browser Research · Member");
    await checkUsage(5);
    await click('.workspace-tabs [data-view="settings"]');
    await fill('#select-form select', secondOrg);
    await click("#select-form button");
    await waitText("#team-context", "Independent Research · Owner");
    await checkUsage(0);

    const project = process.env.CARDIO_TEST_COMPOSE_PROJECT;
    if (project) {
      await promisify(execFile)("docker", ["compose", "-p", project, "-f", "compose.portal.yaml",
        "restart", "postgres", "api"], { timeout: 30000 });
      await until(async () => {
        try { return (await fetch(base + "/health/ready")).ok; }
        catch { return false; }
      }, "restarted portal readiness");
      await visit("/workspace");
      await waitText("#team-context", "Independent Research · Owner");
      await checkUsage(0);
      await click('.workspace-tabs [data-view="settings"]');
      await until(() => evaluate("document.querySelector('#select-form select').options.length === 2"), "restored memberships");
      await evaluate(`
        const select = document.querySelector('#select-form select');
        select.value = [...select.options].find(option => option.textContent.includes("Browser Research")).value;
      `);
      await click("#select-form button");
      await waitText("#team-context", "Browser Research · Member");
      await checkUsage(5);
      assert.equal((await fetch(base + "/v1/usage", {headers: {Authorization: `Bearer ${secret}`}})).status, 401);
      console.log("Compose restart preserved memberships, organization counters and bearer revocation.");
    }

    await click("#logout");
    await until(() => evaluate("document.querySelector('#workspace-main').hidden"), "logout");
    assert.deepEqual(await evaluate("Object.keys(localStorage)"), ["tdm-language"]);
    assert.equal(await evaluate("sessionStorage.length"), 0);
    assert.equal(await evaluate("document.cookie.includes('tdm_session')"), false);
    console.log("Workspace browser acceptance passed across two organizations, SMTP, Owner/Member access, real ONNX and bearer API reconciliation.");
  }
  assert.deepEqual(crashes, []);

  console.log("Browser acceptance passed on 5 viewports, including real inference, retry and quota feedback.");
} finally {
  socket?.close();
  browser.kill();
  await stopped;
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 });
}
