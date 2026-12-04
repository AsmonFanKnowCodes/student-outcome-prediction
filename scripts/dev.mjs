import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const scripts = ["server/index.mjs", "node_modules/vite/bin/vite.js"];
let stopping = false;
const children = scripts.map((script, index) => spawn(process.execPath, [script], {
  cwd: root,
  stdio: "inherit",
  env: index === 0 ? { ...process.env, PORT: "4411" } : process.env,
}));

function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  process.exitCode = code;
  for (const child of children) {
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}

for (const child of children) {
  child.on("error", (error) => {
    console.error(error.message);
    stop(1);
  });
  child.on("exit", (code) => stop(code ?? 0));
}
process.on("SIGINT", () => stop());
process.on("SIGTERM", () => stop());
