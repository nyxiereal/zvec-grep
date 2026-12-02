import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [task, action, outDir] = process.argv.slice(2);
const fixtures = JSON.parse(readFileSync(new URL("./data/appendix_replay.json", import.meta.url), "utf8"));
const arms = ["A", "B", "C"];
const heading = "\nadditional evidence:\n";

function summary(text) {
  const index = text.indexOf(heading);
  const main = index < 0 ? text : text.slice(0, index);
  const appendix = index < 0 ? "" : text.slice(index);
  assert.doesNotMatch(text, /^related:[ \t]*$/m);
  assert.ok(Buffer.byteLength(appendix) <= 2048, "appendix exceeds byte budget");
  assert.ok(appendix.split("\n").filter((row) => /^  \S/.test(row)).length <= 3);
  return {
    mainSha256: createHash("sha256").update(main).digest("hex"),
    mainBytes: Buffer.byteLength(main),
    hasRankedSource: /^#\d+ /m.test(main),
    appendixBytes: Buffer.byteLength(appendix),
  };
}

if (action === "compare") {
  const reports = Object.fromEntries(
    arms.map((arm) => [arm, JSON.parse(readFileSync(join(outDir, `${arm}.json`), "utf8"))]),
  );
  assert.ok(reports.A.some((request) => request.hasRankedSource), `${task} replay never returned any ranked source`);
  for (const [index, a] of reports.A.entries()) {
    assert.equal(a.appendixBytes, 0);
    for (const arm of ["B", "C"]) {
      assert.equal(reports[arm][index].mainSha256, a.mainSha256, `${task} request ${index + 1} arm ${arm}: main text changed`);
    }
  }
  const result = { task, arms: reports };
  writeFileSync(join(outDir, "summary.json"), JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result));
  process.exit(0);
}
assert.ok(arms.includes(action));
assert.equal(fixtures[task].length, 2);

let sessionId;
let protocolVersion;
async function exchange(method, params, id) {
  const headers = {
    accept: "application/json, text/event-stream",
    "content-type": "application/json",
  };
  if (sessionId) headers["mcp-session-id"] = sessionId;
  if (protocolVersion) headers["mcp-protocol-version"] = protocolVersion;
  const response = await fetch("http://127.0.0.1:7999/mcp", {
    method: "POST",
    headers,
    signal: AbortSignal.timeout(45_000),
    body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
  });
  assert.ok(response.ok, `MCP ${method}: HTTP ${response.status}`);
  sessionId ||= response.headers.get("mcp-session-id");
  if (id === undefined) return;
  const body = await response.text();
  const messages = response.headers.get("content-type")?.includes("text/event-stream")
    ? body.split(/\r?\n\r?\n/).map((event) => event.split(/\r?\n/)
      .filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart()).join("\n"))
      .filter(Boolean).map((data) => JSON.parse(data))
    : [JSON.parse(body)];
  const message = messages.find((item) => item.id === id);
  assert.ok(message && !message.error, `MCP ${method} failed: ${JSON.stringify(message?.error)}`);
  return message.result;
}

const handshake = await exchange("initialize", {
  protocolVersion: "2025-03-26",
  capabilities: {},
  clientInfo: { name: "swe-qa-appendix-replay", version: "1" },
}, 1);
protocolVersion = handshake.protocolVersion;
await exchange("notifications/initialized", {});
const requests = [...fixtures[task], ...fixtures[task].map((request) => ({ ...request, limit: 10 }))];
const results = [];
for (const [index, request] of requests.entries()) {
  const result = await exchange("tools/call", {
    name: "zvec_grep_search",
    arguments: { ...request, root: "/app", autoUpdate: false },
  }, index + 2);
  assert.ok(!result.isError, `search ${index + 1} failed: ${JSON.stringify(result.content)}`);
  assert.ok(!result._meta?.zg_search_appendix, "appendix diagnostics leaked into the experiment");
  const text = result.content.filter((part) => part.type === "text").map((part) => part.text).join("\n");
  if (action === "C" && text.includes(heading)) {
    assert.doesNotMatch(text.slice(text.indexOf(heading)), /^    via:/m);
  }
  results.push(summary(text));
}
writeFileSync(join(outDir, `${action}.json`), JSON.stringify(results) + "\n");
