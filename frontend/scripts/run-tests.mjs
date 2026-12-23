import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "sift-frontend-tests-"));
const tscBin = path.join(root, "node_modules", "typescript", "bin", "tsc");

try {
  execFileSync(
    process.execPath,
    [
      tscBin,
      "--module",
      "commonjs",
      "--target",
      "ES2022",
      "--moduleResolution",
      "node",
      "--jsx",
      "react-jsx",
      "--esModuleInterop",
      "--strict",
      "--skipLibCheck",
      "--outDir",
      outDir,
      path.join(root, "app", "types.ts"),
      path.join(root, "app", "lib.ts"),
      path.join(root, "app", "components", "JobCard.tsx"),
      path.join(root, "tests", "frontend.test.tsx"),
    ],
    { cwd: root, stdio: "inherit" },
  );

  execFileSync(
    process.execPath,
    ["--test", path.join(outDir, "tests", "frontend.test.js")],
    {
      cwd: root,
      stdio: "inherit",
      env: { ...process.env, NODE_PATH: path.join(root, "node_modules") },
    },
  );
} finally {
  fs.rmSync(outDir, { recursive: true, force: true });
}
