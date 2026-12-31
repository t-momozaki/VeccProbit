## Submission

This is a new submission.

## Test environments

* local macOS 26.5 (aarch64-apple-darwin20), R 4.5.1
* GitHub Actions: ubuntu-latest (R release, R devel, R oldrel-1),
  macOS-latest (R release), windows-latest (R release)

## R CMD check results

0 errors | 0 warnings | 1 note

```
* checking CRAN incoming feasibility ... NOTE
Maintainer: 'Tomotaka Momozaki <momozaki.stat@gmail.com>'

New submission
```

This note is expected for a first submission.

## Notes for the reviewer

* The package bundles C++ implementing the methods of the two papers cited in
  the Description. `inst/COPYRIGHTS` records the one third-party derivation: the
  numerically stable log normal-probability difference in `src/met/numerics.cpp`
  follows the three-case tail split of Z. Botev's BSD-3-licensed MATLAB toolbox,
  whose licence text is reproduced there. The inverse-normal-CDF coefficients are
  those published by P. Acklam. No GPL-licensed source is included.
* OpenMP is optional. The parallel region is guarded by `_OPENMP`, so the package
  builds and runs where OpenMP is absent, and the default is single-threaded
  (`n_threads = 1`), within the two-thread limit for checks. The result is
  identical at any thread count.
* Examples and tests are sized to run quickly. The tests that compare against an
  exact reference require the suggested package `TruncatedNormal` and are skipped
  on CRAN.
* The `URL` and `BugReports` fields point to the package's public GitHub
  repository and its pkgdown documentation site, which are live as of submission.
  (If checked before the repository is public they report as invalid URLs; this
  submission is made once they resolve, so only the "New submission" note remains.)

## Downstream dependencies

There are currently no downstream dependencies.
