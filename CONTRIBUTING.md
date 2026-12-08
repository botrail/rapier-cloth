# Contributing

Bug reports, focused fixes, documentation improvements and runnable examples are
welcome. Include the reproduction, expected behavior and actual result. For
simulation issues, provide precision, mesh resolution, material, time step,
iterations and the relevant error or diagnostic values.

## Set up a checkout

```bash
git clone https://github.com/botrail/rapier-cloth.git
cd rapier-cloth
```

The repository pins Rust 1.93.0; rustup selects it automatically. Library code must
remain compatible with Rust 1.90. Install Node.js 22.12 or newer for browser work,
and Python 3 for documentation/package checks. The package-check shell script
requires a Unix-compatible environment.

## Rust checks

Select one precision at a time. `--all-features` is intentionally unsupported.

```bash
cargo fmt --all -- --check
cargo test --locked --workspace
cargo test --locked --workspace --no-default-features --features f64
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --no-default-features --features f64 -- -D warnings
bash scripts/check-features.sh
```

The live server is a separate workspace, so check it explicitly when changing it:

```bash
cargo fmt --manifest-path demos/live-server/Cargo.toml -- --check
cargo test --locked --manifest-path demos/live-server/Cargo.toml
cargo test --locked --manifest-path demos/live-server/Cargo.toml --no-default-features --features f64
cargo clippy --locked --manifest-path demos/live-server/Cargo.toml --all-targets -- -D warnings
cargo clippy --locked --manifest-path demos/live-server/Cargo.toml --all-targets --no-default-features --features f64 -- -D warnings
```

## Browser checks

```bash
npm --prefix demos/viewer ci
npm --prefix demos/viewer exec -- playwright install chromium
npm --prefix demos/viewer run build
npm --prefix demos/viewer run test
npm --prefix demos/viewer run test:live
CLOTH_LIVE_PRECISION=f64 npm --prefix demos/viewer run test:live
CLOTH_LIVE_IMPLICIT=1 npm --prefix demos/viewer run test:live -- --grep implicit
```

The implicit tests build the f64 implicit server, exercise pose/release/reset
commands, and compare all 80 live states against a headless robot run.
The last commands use shell environment-variable syntax; set the same variable
through your shell on Windows. An existing Chromium executable can be selected with
`CHROME_PATH`, for example `/usr/bin/google-chrome` on Linux. Live browser tests start
the actual Rust server on port 9174 and a production preview on port 4174. Screenshots
and reports are written under `demos/viewer/test-results/`.

Replay tests also build and run `fold_towel` in f32 and f64, then load the generated
nine-step recordings through the browser file input. They check actual rendering
buffers, both grippers and partial-run status; this is startup/replay coverage,
not complete folding qualification. For a retained longer recording, set
`CLOTH_FOLD_RECORDING_F32` or `CLOTH_FOLD_RECORDING_F64` to its absolute path.
Unspecified precisions still generate their short recording normally.

Live tests exercise both grippers, queued releases, shape inspection and reset.
The nominal towel test runs to a solver stop or the end of the task and can take
several minutes. It verifies application state delivery/recovery, not fold quality
or a CPU budget; a solver stop remains a failed folding result. Retained terminal
frames and screenshots are written to the test output directory.

## Documentation, examples and package checks

```bash
python3 scripts/check-docs.py
cargo test --locked --workspace --doc
cargo test --locked --workspace --doc --no-default-features --features f64
cargo doc --locked --workspace --no-deps
bash scripts/check-examples.sh
bash scripts/check-packages.sh
```

Keep English as the primary language for public documentation and examples. Keep the
root README concise, link detailed usage from `docs/`, and document user-visible
behavior, supported inputs and limitations. Run the documented example commands
when changing their code or usage. The documentation checker validates local links
and anchors; the package check inspects the three crate archives and runs independent
consumers against their extracted sources. These checks do not publish a release.

For performance changes, use the [benchmark guide](docs/performance.md) and preserve
accuracy conditions. Do not turn rendering screenshots or shared-runner timings into
hardware performance guarantees.

## Publish the Rust crates

From a clean release checkout, verify the archives and rehearse the upload.
Use a fresh Cargo cache and target directory for the rehearsal of unpublished versions.

```bash
release_cache="$(mktemp -d)"
CARGO_HOME="$release_cache" bash scripts/check-packages.sh
CARGO_HOME="$release_cache" cargo publish --workspace --locked --dry-run --target-dir "$release_cache/target"
```

For the 0.4.0 release, publish the three crates in dependency order using
your usual crates.io credentials. Wait for each command to succeed before
starting the next.

```bash
cargo publish --locked -p nedo-cpu@0.1.0
cargo publish --locked -p rapier-cloth-core@0.4.0
cargo publish --locked -p rapier-cloth@0.4.0
```

The live server and browser viewer are distributed through the repository.

## Submit a change

Open a pull request with the problem, resulting behavior and relevant checks. Keep
unrelated changes separate, preserve the selected precision and dependency boundaries,
and include regression coverage for changes to solver or integration contracts.
Documentation and example corrections should stay focused on the public workflow.

Unless explicitly stated otherwise, contributions are licensed under the project's
[MIT License](LICENSE-MIT).
