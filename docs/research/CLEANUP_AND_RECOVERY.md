# Cleanup and recovery — 2026-09-09

The active branch is `main`. The local recycle branch is
`codex/archive-before-mpl-cleanup-20260909`, commit
`661073343b4fc9969fb85e733159aab9da1eec2a`. Nothing has been pushed.

The archive captured 8,251 files (2,870,208,900 bytes), including ignored research
outputs and trained weights. Every captured file was verified byte-for-byte by
SHA-256 against its Git blob before removal. Nested checkout contents were stored
as files; their Git metadata was retained locally under `.local/nested_git_metadata`.
Original datasets, model runtimes and dataset caches remain in place, outside the
archive. Switching Git branches does not reconstruct these ignored dependencies.

## Recover one experiment

From the repository root:

```powershell
git ls-tree -r --name-only codex/archive-before-mpl-cleanup-20260909 -- output/text_embedding_real10
git restore --source=codex/archive-before-mpl-cleanup-20260909 --worktree -- output/text_embedding_real10
```

This restores the files without switching branches. Some experiments import other
archived experiments: inspect the archive's
`docs/research/cleanup_review_experiments.md` before running them.
For a separate full archive checkout, choose a new destination directory:

```powershell
git worktree add --detach ../GeoBayes-archive-20260909 codex/archive-before-mpl-cleanup-20260909
```

The separate checkout contains archived files, not the ignored datasets/runtimes
that remain in the original workspace. This is a local research archive, not a
public release branch.

## Retained artifacts

Core mPL, lattice, Shapley and dataset files remain at their existing paths.
Selected raw measurements from later pilots and additional holdout images are
preserved under local-only `data/measurement_history/`, with original path structure.
They are historical inputs, not active protection experiments; embedded paths may
still refer to the old checkout layout. Original programs and full results remain
available in the archive.

`CLEANUP_APPLIED_20260909.json` lists removed paths and hashes, plus copied
measurement paths and hashes. The active pipeline retains the historical mean-pair
mPL and separate maximum-pair implementation. No new GPU experiment or training
was launched by the cleanup.
