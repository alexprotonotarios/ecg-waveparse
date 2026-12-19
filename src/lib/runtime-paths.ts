import path from "node:path"

// Set only in isolated ECGParse runner processes. Existing app/CLI defaults
// remain the checkout root; installed resources are never writable run storage.
export const RESOURCE_ROOT = path.resolve(
  /* turbopackIgnore: true */
  process.env.ECGPARSE_RESOURCE_ROOT ?? process.cwd()
)
export const WORKSPACE_ROOT = path.resolve(
  /* turbopackIgnore: true */
  process.env.ECGPARSE_WORKSPACE_ROOT ?? process.cwd()
)
