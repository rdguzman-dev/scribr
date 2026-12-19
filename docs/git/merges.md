# Merges

## Titles

Merge commit titles should start with `[merge]` and end with the PR number:

```text
[merge] refactor(experiments): remove the dataset candidate prefix #20
```

## Descriptions

Merge commit descriptions should use the same description as the corresponding
PR.

## Branches

Upon a successful merge, the corresponding branch of the PR should be deleted.
