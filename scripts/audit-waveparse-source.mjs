// Inspect only the fresh allowlisted source export, before it gets a git history.
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const [directory, output] = process.argv.slice(2);
assert(directory && output, 'Usage: node audit-waveparse-source.mjs SOURCE_DIR REPORT_JSON');
const root = path.resolve(directory);
const files = [];
const forbiddenDirectory = /^(input|storage|\.git|\.external|node_modules|generated|results|dist|build|benchmark|ecg_benchmark|tests)$/;
const forbiddenExtension = /\.(png|jpe?g|webp|pdf|dcm|csv|onnx|pth|pt|pkl|pickle|safetensors|pem|key|sqlite|db)$/i;
const credentialPatterns = [
  /(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{30,}/,
  /AKIA[0-9A-Z]{16}/,
  /-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----/,
  /(?:sk_live_|sk_test_|wos_sk_)[A-Za-z0-9]{20,}/,
];
const expected = new Set(JSON.parse(await fs.readFile(path.join(root, 'source-files.json'), 'utf8')));
expected.add('source-files.json');
const distribution = JSON.parse(await fs.readFile(path.join(root, 'config/waveparse-distribution.json'), 'utf8'));
async function walk(dir) {
  for (const entry of await fs.readdir(dir, { withFileTypes: true })) {
    const absolute = path.join(dir, entry.name);
    const relative = path.relative(root, absolute).split(path.sep).join('/');
    assert(!/^\.github\/workflows(?:\/|$)/.test(relative), `GitHub Actions workflows excluded: ${relative}`);
    assert(!entry.isSymbolicLink(), `Symlink excluded: ${relative}`);
    if (entry.isDirectory()) {
      assert(!forbiddenDirectory.test(entry.name), `Private/generated directory: ${relative}`);
      await walk(absolute);
    } else {
      assert(entry.isFile(), `Special file: ${relative}`);
      assert(expected.has(relative), `File outside distribution inventory: ${relative}`);
      assert(!entry.name.startsWith('.env') && !forbiddenExtension.test(entry.name), `Data/credential file: ${relative}`);
      const data = await fs.readFile(absolute);
      assert(data.length < 2 * 1024 * 1024, `Unexpected large source file: ${relative}`);
      assert(!data.includes(0), `Binary file: ${relative}`);
      assert(!credentialPatterns.some(pattern => pattern.test(data.toString('utf8'))), `Credential-shaped content in ${relative}`);
      if (relative.endsWith('.md')) {
        assert(!/\bARVC\b|SEM-16|benchmark|ecg_benchmark|(?:BASELINE|EVALUATION|EXPERIMENTS|PERFORMANCE|DELIVERY|VERIFICATION)-?\d*\.md/i.test(data.toString('utf8')), `Development reference in user documentation: ${relative}`);
      }
      assert(!/\/(decoder_backends|local_grid_warp)\.py$/.test(relative), `Experimental module: ${relative}`);
      if (relative.startsWith('docs/')) assert(distribution.documentation.includes(relative.slice(5)), `Unlisted user document: ${relative}`);
      files.push({ path: relative, bytes: data.length, sha256: createHash('sha256').update(data).digest('hex') });
    }
  }
}
await walk(root);
files.sort((a, b) => a.path.localeCompare(b.path));
assert.deepEqual(files.map(file => file.path).sort(), [...expected].sort(), 'Distribution inventory differs from source files');
for (const required of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
  assert(files.some(file => file.path === required), `Missing release source: ${required}`);
}
const rootLicense = await fs.readFile(path.join(root, 'LICENSE'), 'utf8');
assert(rootLicense.startsWith('MIT License\n'), 'Public distribution LICENSE must be the verbatim MIT License');
const forbiddenLegacyFiles = new Set([
  'LICENSES/Open-ECG-Digitizer-CC-BY-SA-4.0.txt',
  'ecg_pipeline/lead_layouts_reliable.yml',
  'ecg_pipeline/lead_layout_standard_6x2.yml',
  'ecg_pipeline/lead_layout_standard_6x2_with_r1_ignored.yml',
  'ecg_pipeline/lead_layout_standard_3x4.yml',
  'ecg_pipeline/lead_layout_standard_3x4_with_r1.yml',
  'ecg_pipeline/lead_layout_standard_12x1.yml',
  'ecg_pipeline/fidelity_inference_wrapper.py',
  'ecg_pipeline/reliable_signal_extractor.py',
  'ecg_pipeline/compact_signal_extractor.py',
  'ecg_pipeline/cpu_unet_lifetime.py',
  'ecg_pipeline/cpu_unet_decoder_lifetime.py',
  'ecg_pipeline/probability_path.py',
  'ecg_pipeline/decoder_coordinates.py',
  'ecg_pipeline/decoder_panel_observation.py',
  'ecg_pipeline/provisional_layout_identifier.py',
  'ecg_pipeline/fixed_row_signal_extractor.py',
  'ecg_pipeline/source_rhythm_assignment.py',
]);
for (const file of files) {
  assert(!forbiddenLegacyFiles.has(file.path), `Removed CC BY-SA legacy file present: ${file.path}`);
}
const runtimeManifest = JSON.parse(await fs.readFile(path.join(root, 'config/waveparse-runtime.json'), 'utf8'));
for (const forbiddenKey of ['engineCommit', 'sourceUrl', 'sourceFiles', 'models']) {
  assert(!(forbiddenKey in runtimeManifest), `Removed legacy runtime key present: ${forbiddenKey}`);
}
assert(Array.isArray(runtimeManifest.cleanroomModels) && runtimeManifest.cleanroomModels.length === 3, 'Expected 3 MIT cleanroomModels entries');
assert(runtimeManifest.cleanroomModels.every(model => model.license === 'MIT'), 'All cleanroomModels must declare MIT license');
assert(Array.isArray(runtimeManifest.optionalModels) && runtimeManifest.optionalModels.length === 1, 'Expected 1 optional MIT flagship model entry');
assert(runtimeManifest.optionalModels.every(model => model.license === 'MIT' && model.quality === 'flagship'), 'All optionalModels must declare MIT license and flagship quality');
const stub = await fs.readFile(path.join(root, 'src/lib/local-reference.ts'), 'utf8');
assert(/LOCAL_REFERENCE_DIGITIZATIONS: KnownDigitization\[\] = \[\]/.test(stub), 'Private reference source was not stubbed');
const report = { schemaVersion: 1, fileCount: files.length, bytes: files.reduce((sum, file) => sum + file.bytes, 0),
  checks: { dataFilesAbsent: true, originalGitHistoryAbsent: true, symlinksAbsent: true, knownCredentialPatternsAbsent: true, referenceStubVerified: true, thirdPartyLicenceIncluded: true, developmentMaterialAbsent: true, githubActionsWorkflowsAbsent: true, exactFileInventory: true },
  limitation: 'Allowlist and targeted credential checks; not proof that arbitrary unrecognised secrets cannot exist.', files };
await fs.mkdir(path.dirname(path.resolve(output)), { recursive: true });
await fs.writeFile(output, JSON.stringify(report, null, 2) + '\n');
console.log(`Audited ${report.fileCount} source files (${report.bytes} bytes); no images, models, history or recognised credentials.`);
