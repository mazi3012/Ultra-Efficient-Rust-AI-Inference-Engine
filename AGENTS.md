# AGENTS.md — Project Rules & Memory

## Permanent Rules

### 1. Test-After-Every-Completion Rule
Never declare a phase complete or move to the next phase without running `cargo test` and `cargo run --release` (or the relevant benchmark), pasting the exact metrics, and verifying every exit gate passes.

### 2. No Moving Past Broken Math
If parity, accuracy, or correctness drops unexpectedly, halt, isolate the root cause (e.g., byte order, transpose, quantization error), and fix it before refactoring or optimizing.

### 3. Zero-Dependency Core
Keep core math in pure `std` Rust whenever possible. Never unpack 2-bit ternary weights into full `f32` matrices at load time.

### 4. Hardware Target
Linux x86_64 (Intel i5, AVX2, io_uring + O_DIRECT). No Android/ARM64/CUDA code.

### 5. LTM / Docs Rule
After every completed phase or bug fix, append a concise entry to `PROGRESS.md` logging: Phase/Task, Date, Exact Metrics (weight KB, bank KB, Hop 1–8 parity %, latency µs/hop), Bugs Found/Fixed, and Next Step. Always read `AGENTS.md` and `PROGRESS.md` at the start of a new task to stay aligned.