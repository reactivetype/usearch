# Building USearch v3 (Python) from this fork

A one-command recipe for building the v3 Python package from a chosen commit, kept
outside the library's own sources so nothing in the repository is modified.

```sh
./v3-build/build.sh            # or, with `just` installed: cd v3-build && just build
source ~/.cache/usearch-v3/venv/bin/activate
python v3-build/demo_v3.py     # tour of the v3 features, checked against brute force
```

Knobs, all optional environment variables:

| Variable         | Default                 | Meaning                                         |
| ---------------- | ----------------------- | ----------------------------------------------- |
| `USEARCH_REF`    | `81e8b7d`               | Commit of this repository to build              |
| `BUILD_ROOT`     | `~/.cache/usearch-v3`   | Export, siblings, venv and CMake cache          |
| `DENSE_DTYPES`   | `4`                     | Dense storage types to compile: 4 or up to 11   |
| `MULTIVERSIONED` | `ON`                    | Runtime CPU dispatch (the shape wheels ship)    |
| `JOBS`           | `nproc`                 | Parallel compile jobs                           |
| `CC_BIN`/`CXX_BIN` | `gcc`/`g++`           | Compilers                                       |

The first build takes 30-60 minutes on 4 cores; re-runs recompile only what changed.
Needs git, CMake >= 3.28, Python >= 3.12 and GCC 13+ (or Clang 18+).

## Why `81e8b7d` and not `main-dev` HEAD

- From `5e441e7` on, `main-dev` uses NumKong concept names (`nk::a_numeric_dtype`) that no
  public NumKong branch has yet, and from `fcb8afd` on, ForkUnion's `fu::pool_t` SDK, which
  is newer than the ForkUnion commit `main-dev` pins.
- `81e8b7d` is the newest `main-dev` commit whose four sibling pins exist publicly. Its
  Python API is identical to HEAD's.

## Patches

- `0001-nvme-load-overload.patch` - `load_nvme` is overloaded on a `requires` clause and its
  address is taken. C++20 picks the more-constrained overload, but GCC 13/14 and
  Clang 18/19 report it as ambiguous. The patch constrains the fallback with the negated
  condition, which means the same thing and compiles everywhere.

## Known limits

- `MULTIVERSIONED=OFF` with `USEARCH_MARCH=native` does not compile at `81e8b7d`.
- Clang 18 crashes on the Sapphire Rapids FP16 kernels; use GCC.
- `DenseIndex.view_ram` (serve a checkpoint in place) answers `UnsupportedError` at this
  commit; `load_ram` copies it in instead.

## Demo

`demo_output.txt` is one run of `demo_v3.py` on a 4-core Sapphire Rapids VM. Each section
checks a v3 feature against brute force: refine raising recall@10, `search_if` at 1%
selectivity, `multiply` products, `maxsim`, `attend` under flat and peaked attention,
resharding, the SafeGraphs header, whole-batch visibility, deferred calls, and the
sequence, shape and geospatial modalities.
