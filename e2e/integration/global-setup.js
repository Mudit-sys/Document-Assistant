import { mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { randomUUID } from "node:crypto";

const ROOT = path.resolve(import.meta.dirname, "..");
const MARKER = path.join(ROOT, ".integration-temp");
const TEMP_ROOT = os.tmpdir();
const PREFIX = "rag-playwright-";
const runId = randomUUID();

export default async function setup() {
  await mkdir(MARKER, { recursive: true });
  await writeFile(path.join(MARKER, "run-id"), runId, "utf8");

  return async () => {
    const entries = await readdir(TEMP_ROOT, { withFileTypes: true });
    await Promise.all(entries.map(async (entry) => {
      if (!entry.isDirectory() || !entry.name.startsWith(PREFIX)) return;
      const candidate = path.resolve(TEMP_ROOT, entry.name);
      if (path.dirname(candidate) !== path.resolve(TEMP_ROOT)) return;
      const marker = path.join(candidate, ".playwright-run");
      let owner;
      try {
        owner = await readFile(marker, "utf8");
      } catch {
        return;
      }
      if (owner.trim() !== runId) return;
      await rm(candidate, { recursive: true, force: true });
    }));
    await rm(MARKER, { recursive: true, force: true });
  };
}
