# Notes for Claude sessions in this fork

This fork is used to study the USearch v3 redesign (on `main-dev`) against the last 2.x
release (v2.26.6). The work is educational: explore and explain, don't change the library.

## Ground rules

- Never modify the library's own sources. Build from an export outside the checkout.
- No pull requests. Commit only the files under `v3-build/` (and this file) to the session's
  working branch, and only when asked.
- Keep tooling simple: a bash script plus an optional `justfile`. No xmake, Earthly, Bazel or Nix.
- The user is not a C++ developer: explain build issues in plain terms.

## Rebuilding v3 (Python)

```sh
./v3-build/build.sh                          # about 40 min on 4 cores the first time
source ~/.cache/usearch-v3/venv/bin/activate
python v3-build/demo_v3.py                   # feature tour, checked against brute force
```

Needs git, CMake >= 3.28, Python >= 3.12 and GCC >= 13. Run it in the background and poll
`$BUILD_ROOT/build.log`. Re-runs recompile only what changed. See `v3-build/README.md` for knobs.
v3 is not on PyPI (only 2.x is), so `pip install usearch` gives the old API.

## Pitfalls already found

- `main-dev` HEAD does not build from public sources: from `5e441e7` it uses NumKong
  concept names (`nk::a_numeric_dtype`) and from `fcb8afd` ForkUnion's `fu::pool_t` SDK,
  which the pinned and public sibling commits lack. Build `81e8b7d` (the script's default);
  its Python API matches HEAD's.
- `81e8b7d` needs `v3-build/patches/0001-nvme-load-overload.patch`: GCC 13/14 and Clang
  18/19 call the `load_nvme` overload ambiguous. The script applies it.
- Use the default multiversioned build; `USEARCH_MULTIVERSIONED=OFF` fails at `81e8b7d`.
- Clang 18 crashes on the Sapphire Rapids FP16 kernels; use GCC.
- `DenseIndex.view_ram` is unsupported at `81e8b7d`; use `load_ram`.
- Python API: result `counts`/`keys` are arena buffers, wrap them in `np.asarray(...)`;
  `attend` takes values in the index's storage type (bf16 bits as `uint16` with
  `values_dtype=Scalar.BF16`); `multiply`, `maxsim` and `attend` need `DenseMetric.INNER`.
- When judging `attend`, check how peaked attention is: with flat softmax no sparse walk can
  approximate it (cosine ~0.5); with peaked attention it reaches ~0.99998 at 3% of keys.

## Where things are

- `README.md`, `include/usearch/dense/README.md`, `include/usearch/basic/README.md`,
  `c/README.md`, `python/README.md`, `docs/format.md` - the v3 design docs (read via
  `git show origin/main-dev:<path>`; this branch is based on `main`).
- `include/usearch/dense/ram_index.hpp` - the flat graph: random multi-start walks
  (`search_around`), health audits from a drawn root (`health_plan_t`), refine rounds.
- `python/usearch/lib.pyi` - the full Python API with docstrings.
- `v3-build/demo_output.txt` - reference results from one demo run.
