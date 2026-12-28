/**
 * Smoke test of the built page in a browser: a running experiment appears by
 * itself, true values stay hidden until asked for, a custom section is cut, and
 * an exported record replays from plain files under a sub-path.
 *
 * Usage: pnpm build && pnpm smoke
 * Env: CHROMIUM_PATH (optional executable), SCREENSHOTS (optional folder).
 */
import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { cpSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { chromium, type Page } from "playwright";

const root = join(import.meta.dirname, "../../..");
const temp = mkdtempSync(join(tmpdir(), "thermo-verse-"));
const db = join(temp, "runs.sqlite");
const children: ChildProcess[] = [];

function uv(...args: string[]): ChildProcess {
  const child = spawn("uv", ["run", ...args], {
    cwd: root,
    stdio: ["pipe", "pipe", "inherit"],
    detached: true, // own group, so that uv's child stops with it
  });
  children.push(child);
  return child;
}

async function waitFor(url: string): Promise<void> {
  for (let i = 0; i < 150; i++) {
    if (
      await fetch(url).then(
        (r) => r.ok,
        () => false,
      )
    )
      return;
    await sleep(200);
  }
  throw new Error(`${url} did not start`);
}

const shot = async (page: Page, name: string) => {
  const folder = process.env.SCREENSHOTS;
  if (folder) await page.screenshot({ path: join(folder, `${name}.png`), fullPage: true });
};

try {
  const recorder = uv("python", "web/tests/e2e/record.py", db);
  const [line] = (await once(recorder.stdout!, "data")) as [Buffer];
  const run = line.toString().trim();
  uv("thermo-verse", "view", "--db", db, "--port", "4181");
  await waitFor("http://127.0.0.1:4181/api/meta.json");

  const executablePath = process.env.CHROMIUM_PATH;
  const browser = await chromium.launch(executablePath ? { executablePath } : {});
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(60_000); // sections take seconds
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("http://127.0.0.1:4181/");
  await page.getByRole("link", { name: "smoke" }).click();
  await page.getByText("2 / 6", { exact: false }).waitFor();
  await page.getByRole("img", { name: "の擬三元断面" }).waitFor();
  assert.equal(await page.getByText("真の生成相").count(), 0, "truth is hidden by default");
  assert.equal(await page.locator("[data-region]").count(), 0, "no phase regions without truth");

  recorder.stdin!.write("Li5.5PS4.5Cl1.5\n");
  await page.getByText("3 / 6", { exact: false }).waitFor();

  await page.getByLabel("真値も表示").check();
  await page.getByText("真の生成相").waitFor();
  await page.locator("[data-region]").first().waitFor();
  assert.ok((await page.locator("[data-region]").count()) > 3, "phase regions are drawn");
  await shot(page, "ternary");
  await page.getByLabel("左下").fill("Li2S");
  await page.getByLabel("右下").fill("P2S5");
  await page.getByLabel("上", { exact: true }).fill("GeS2");
  await page.getByRole("button", { name: "表示", exact: true }).click();
  await page.getByRole("img", { name: "Li2S–P2S5–GeS2" }).waitFor();

  await page.getByRole("button", { name: "温度–組成" }).click();
  await page.getByLabel("左", { exact: true }).fill("Li3PS4");
  await page.getByLabel("右", { exact: true }).fill("Li4GeS4");
  await page.getByRole("button", { name: "表示", exact: true }).click();
  await page.getByRole("img", { name: "Li3PS4–Li4GeS4" }).waitFor();
  assert.ok((await page.locator("[data-region]").count()) > 3, "temperature fields are drawn");
  await shot(page, "temperature");

  await page.getByRole("button", { name: "三角柱" }).click();
  await page.getByLabel("端成分 3").fill("LiCl");
  await page.getByRole("button", { name: "表示", exact: true }).click();
  await page.locator('[data-layers="10"]').waitFor();
  assert.equal(await page.locator("[data-layers] canvas").count(), 1);
  await shot(page, "prism");

  const site = join(temp, "site");
  cpSync(join(root, "web/dist"), join(site, "repo"), { recursive: true });
  const out = join(site, "repo/api");
  const [code] = await once(uv("thermo-verse", "export", "--db", db, run, "--out", out), "exit");
  assert.equal(code, 0);
  uv("python", "-m", "http.server", "4182", "--bind", "127.0.0.1", "--directory", site);
  await waitFor("http://127.0.0.1:4182/repo/");
  await page.goto(`http://127.0.0.1:4182/repo/#/run/${run}`);
  await page.getByText("3 / 6", { exact: false }).waitFor();
  await page.getByLabel("真値も表示").check();
  await page.getByRole("img", { name: "の擬三元断面" }).waitFor();
  assert.equal(await page.getByRole("button", { name: "表示", exact: true }).count(), 0);
  await page.getByRole("button", { name: "温度–組成" }).click();
  await page.getByRole("img", { name: "温度–組成" }).waitFor();
  await page.getByRole("button", { name: "三角柱" }).click();
  await page.locator('[data-layers="10"]').waitFor();
  await shot(page, "static");

  assert.deepEqual(errors, []);
  await browser.close();
  console.log("smoke test passed");
} finally {
  for (const child of children) {
    try {
      process.kill(-child.pid!, "SIGTERM");
    } catch {
      // already gone
    }
  }
  rmSync(temp, { recursive: true, force: true });
}
