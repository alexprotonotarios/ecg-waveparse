#!/usr/bin/env node
var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));

// packages/javascript/src/cli.ts
var import_node_child_process2 = require("node:child_process");
var import_node_path2 = __toESM(require("node:path"), 1);

// packages/javascript/src/index.ts
var import_node_child_process = require("node:child_process");
var import_node_path = __toESM(require("node:path"), 1);
var version = "0.7.0";
var WaveParseError = class extends Error {
  constructor(code, message, runId) {
    super(message);
    this.code = code;
    this.runId = runId;
    this.name = "WaveParseError";
  }
};
function resourceRoot() {
  const directory = true ? __dirname : import_node_path.default.dirname(fileURLToPath(void 0));
  return import_node_path.default.resolve(directory, "../runtime");
}
var Digitizer = class {
  constructor(options) {
    this.sessionChild = null;
    this.sessionBuffer = "";
    this.sessionErrors = "";
    this.sessionWaiter = null;
    this.sessionQueue = Promise.resolve();
    if (!options?.workspaceDir) throw new WaveParseError("invalid_request", "workspaceDir is required.");
    this.options = {
      workspaceDir: import_node_path.default.resolve(options.workspaceDir),
      ...options.runtimeDir ? { runtimeDir: import_node_path.default.resolve(options.runtimeDir) } : {}
    };
    this.keepWarm = Boolean(options.keepWarm);
  }
  digitize(inputPath, options = {}) {
    return this.request({ operation: "digitize", inputPath: import_node_path.default.resolve(inputPath), device: options.device ?? "auto", mode: options.mode === void 0 ? "production" : options.mode, quality: options.quality === void 0 ? "fast" : options.quality, timeoutMs: options.timeoutMs ?? 18e5 }, options);
  }
  getRun(runId) {
    return this.request({ operation: "get", runId });
  }
  getEvidence(runId) {
    return this.request({ operation: "evidence", runId });
  }
  review(runId, options) {
    return this.request({ operation: "review", runId, ...options });
  }
  /** Cleanly stops the warm session worker (if `keepWarm: true` was used). Safe to call multiple times. */
  async close() {
    const child = this.sessionChild;
    if (!child) return;
    await this.enqueueSession(async () => {
      const current = this.sessionChild;
      if (!current || current.exitCode !== null) {
        this.sessionChild = null;
        return;
      }
      try {
        await this.sendSessionRequest({ operation: "shutdown" }, {});
      } catch {
      }
      await this.teardownSession(current);
    });
  }
  enqueueSession(task) {
    const run = this.sessionQueue.then(task, task);
    this.sessionQueue = run.then(() => void 0, () => void 0);
    return run;
  }
  killChildGroup(child, sig) {
    try {
      if (child.pid) {
        if (process.platform !== "win32") process.kill(-child.pid, sig);
        else child.kill(sig);
      }
    } catch {
    }
  }
  async teardownSession(child) {
    if (this.sessionChild === child) {
      this.sessionChild = null;
      this.sessionBuffer = "";
      this.sessionErrors = "";
    }
    if (child.exitCode !== null) return;
    try {
      child.stdin.end();
    } catch {
    }
    await new Promise((resolve) => {
      const termTimer = setTimeout(() => {
        this.killChildGroup(child, "SIGTERM");
        const killTimer = setTimeout(() => {
          this.killChildGroup(child, "SIGKILL");
          resolve();
        }, 5e3);
        killTimer.unref();
      }, 2e3);
      termTimer.unref();
      child.once("close", () => {
        clearTimeout(termTimer);
        resolve();
      });
    });
  }
  ensureSessionChild() {
    if (this.sessionChild && this.sessionChild.exitCode === null && !this.sessionChild.killed) {
      return this.sessionChild;
    }
    const root = resourceRoot();
    const child = (0, import_node_child_process.spawn)(process.execPath, [import_node_path.default.join(root, "runner.cjs"), "--session"], {
      stdio: ["pipe", "pipe", "pipe"],
      detached: process.platform !== "win32",
      env: { ...process.env, WAVEPARSE_RESOURCE_ROOT: root, WAVEPARSE_WORKSPACE_ROOT: this.options.workspaceDir }
    });
    this.sessionChild = child;
    this.sessionBuffer = "";
    this.sessionErrors = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => {
      this.sessionBuffer += chunk;
      if (this.sessionBuffer.length > 16 * 1024 * 1024) {
        const w = this.sessionWaiter;
        this.sessionWaiter = null;
        w?.reject(new WaveParseError("protocol_error", "Runner output exceeded the protocol limit.", w.runId));
        this.killChildGroup(child, "SIGTERM");
        return;
      }
      let end;
      while ((end = this.sessionBuffer.indexOf("\n")) >= 0) {
        const line = this.sessionBuffer.slice(0, end);
        this.sessionBuffer = this.sessionBuffer.slice(end + 1);
        if (!line.trim()) continue;
        const w = this.sessionWaiter;
        if (!w) continue;
        try {
          const event = JSON.parse(line);
          if (event.type === "started") {
            w.runId = event.runId;
            w.onProgress?.(event);
          } else if (event.type === "result") {
            this.sessionWaiter = null;
            w.resolve(event.result);
          } else if (event.type === "error") {
            this.sessionWaiter = null;
            w.reject(new WaveParseError(event.error.code, event.error.message, event.error.runId ?? w.runId));
          } else {
            throw new Error("Unknown runner event.");
          }
        } catch (error) {
          this.sessionWaiter = null;
          w.reject(error instanceof Error ? error : new Error(String(error)));
          this.killChildGroup(child, "SIGTERM");
        }
      }
    });
    child.stderr.setEncoding("utf8").on("data", (chunk) => {
      this.sessionErrors = (this.sessionErrors + chunk).slice(-8192);
    });
    child.stdin.on("error", () => {
    });
    child.on("error", (error) => {
      if (this.sessionChild === child) this.sessionChild = null;
      const w = this.sessionWaiter;
      if (w) {
        this.sessionWaiter = null;
        w.reject(new WaveParseError("runtime_unavailable", error.message));
      }
    });
    child.on("close", (code) => {
      if (this.sessionChild === child) this.sessionChild = null;
      const w = this.sessionWaiter;
      if (w) {
        this.sessionWaiter = null;
        w.reject(new WaveParseError("runner_failed", this.sessionErrors || `Runner exited with code ${code}.`, w.runId));
      }
    });
    return child;
  }
  sendSessionRequest(request, options) {
    if (options.signal?.aborted) return Promise.reject(new WaveParseError("cancelled", "Digitization cancelled."));
    const child = this.ensureSessionChild();
    return new Promise((resolve, reject) => {
      let forceTimer;
      const waiter = {
        resolve: (value) => {
          if (forceTimer) clearTimeout(forceTimer);
          options.signal?.removeEventListener("abort", onAbort);
          resolve(value);
        },
        reject: (error) => {
          if (forceTimer) clearTimeout(forceTimer);
          options.signal?.removeEventListener("abort", onAbort);
          reject(error);
        },
        onProgress: options.onProgress
      };
      const onAbort = () => {
        if (this.sessionWaiter === waiter) {
          this.sessionWaiter = null;
        }
        this.killChildGroup(child, "SIGTERM");
        forceTimer ??= setTimeout(() => this.killChildGroup(child, "SIGKILL"), 3e4);
        forceTimer.unref();
        waiter.reject(new WaveParseError("cancelled", "Digitization cancelled; the admitted source is preserved.", waiter.runId));
      };
      options.signal?.addEventListener("abort", onAbort, { once: true });
      this.sessionWaiter = waiter;
      child.stdin.write(JSON.stringify({ protocolVersion: 1, ...request, ...this.options }) + "\n");
    });
  }
  request(request, options = {}) {
    if (options.signal?.aborted) return Promise.reject(new WaveParseError("cancelled", "Digitization cancelled."));
    if (this.keepWarm) {
      return this.enqueueSession(() => this.sendSessionRequest(request, options));
    }
    return new Promise((resolve, reject) => {
      const root = resourceRoot();
      const child = (0, import_node_child_process.spawn)(process.execPath, [import_node_path.default.join(root, "runner.cjs")], {
        stdio: ["pipe", "pipe", "pipe"],
        detached: process.platform !== "win32",
        env: { ...process.env, WAVEPARSE_RESOURCE_ROOT: root, WAVEPARSE_WORKSPACE_ROOT: this.options.workspaceDir }
      });
      let buffer = "", errors = "", runId;
      let final;
      let forceTimer;
      let callbackError;
      const terminate = () => {
        child.kill("SIGTERM");
        forceTimer ??= setTimeout(() => {
          try {
            if (child.pid) process.kill(process.platform === "win32" ? child.pid : -child.pid, "SIGKILL");
          } catch {
          }
        }, 3e4);
        forceTimer.unref();
      };
      options.signal?.addEventListener("abort", terminate, { once: true });
      if (options.signal?.aborted) terminate();
      child.stdout.setEncoding("utf8").on("data", (chunk) => {
        buffer += chunk;
        if (buffer.length > 16 * 1024 * 1024) {
          callbackError = new WaveParseError("protocol_error", "Runner output exceeded the protocol limit.");
          terminate();
          return;
        }
        let end;
        while ((end = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, end);
          buffer = buffer.slice(end + 1);
          try {
            const event = JSON.parse(line);
            if (event.type === "started") {
              runId = event.runId;
              options.onProgress?.(event);
            } else if (event.type === "result" || event.type === "error") final = event;
            else throw new Error("Unknown runner event.");
          } catch (error) {
            callbackError = error instanceof Error ? error : new Error(String(error));
            terminate();
          }
        }
      });
      child.stderr.setEncoding("utf8").on("data", (chunk) => {
        errors = (errors + chunk).slice(-8192);
      });
      child.stdin.on("error", () => {
      });
      child.on("error", (error) => reject(new WaveParseError("runtime_unavailable", error.message)));
      child.on("close", (code) => {
        if (forceTimer) clearTimeout(forceTimer);
        options.signal?.removeEventListener("abort", terminate);
        if (callbackError) return reject(callbackError);
        if (final?.error) return reject(new WaveParseError(final.error.code, final.error.message, final.error.runId));
        if (options.signal?.aborted) return reject(new WaveParseError("cancelled", "Digitization cancelled; the admitted source is preserved.", runId));
        if (code !== 0 || !final || !("result" in final)) return reject(new WaveParseError("runner_failed", errors || `Runner exited with code ${code}.`, runId));
        resolve(final.result);
      });
      child.stdin.end(JSON.stringify({ protocolVersion: 1, ...request, ...this.options }) + "\n");
    });
  }
};

// packages/javascript/src/cli.ts
function option(name) {
  const i = process.argv.indexOf(name);
  return i < 0 ? void 0 : process.argv[i + 1];
}
var command = process.argv[2];
async function main() {
  if (command === "--version") {
    console.log(version);
    return;
  }
  if (command === "setup" || command === "doctor") {
    const resources = import_node_path2.default.resolve(__dirname, "../runtime");
    const args = [import_node_path2.default.join(resources, "runtime_setup.py"), command, "--resource-root", resources];
    for (const key of ["--runtime-dir", "--device", "--workspace-dir", "--quality"]) {
      const value = option(key);
      if (value) args.push(key, value);
    }
    const python = option("--python") ?? process.env.WAVEPARSE_PYTHON ?? "python3.12";
    await new Promise((resolve, reject) => {
      const child = (0, import_node_child_process2.spawn)(python, args, { stdio: "inherit", env: { ...process.env, WAVEPARSE_NODE: process.execPath } });
      const stop2 = () => child.kill("SIGTERM");
      process.once("SIGINT", stop2);
      process.once("SIGTERM", stop2);
      child.on("error", reject);
      child.on("close", (code) => {
        process.removeListener("SIGINT", stop2);
        process.removeListener("SIGTERM", stop2);
        process.exitCode = code ?? 1;
        resolve();
      });
    });
    return;
  }
  if (command !== "digitize" || !option("--input") || !option("--workspace-dir")) {
    console.log("ECG WaveParse\n  ecg-waveparse setup [--python /path/to/python3.12] [--runtime-dir DIR] [--device auto|cpu|mps] [--quality fast|flagship]\n  ecg-waveparse doctor [--runtime-dir DIR] [--workspace-dir DIR] [--device auto|cpu|mps] [--quality fast|flagship]\n  ecg-waveparse digitize --input ECG.png --workspace-dir DIR [--runtime-dir DIR] [--device auto|cpu|mps] [--quality fast|flagship] [--mode production|trace] [--timeout-ms MS]");
    if (command && command !== "--help") process.exitCode = 1;
    return;
  }
  const controller = new AbortController();
  const stop = () => controller.abort();
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);
  try {
    const digitizer = new Digitizer({ workspaceDir: option("--workspace-dir"), runtimeDir: option("--runtime-dir") });
    const result = await digitizer.digitize(option("--input"), { device: option("--device"), mode: option("--mode"), quality: option("--quality"), timeoutMs: option("--timeout-ms") ? Number(option("--timeout-ms")) : void 0, signal: controller.signal });
    console.log(JSON.stringify(result, null, 2));
    if (result.status === "failed" || result.status === "timed_out") process.exitCode = 2;
  } finally {
    process.removeListener("SIGINT", stop);
    process.removeListener("SIGTERM", stop);
  }
}
main().catch((error) => {
  console.error(JSON.stringify({ error: { code: error.code ?? "execution_error", message: error.message, runId: error.runId } }));
  process.exitCode = 1;
});
