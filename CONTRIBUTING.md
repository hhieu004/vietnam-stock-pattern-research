# Contributing to Vietnam Stock Pattern Discovery

Start with the [synthetic walk-through](README.md#try-a-point-in-time-check) and read [the research rules](CLAUDE.md). The project accepts negative results as useful evidence.

## Reproduce a problem

Include the commit, Python and package versions, exact command, expected output and observed output. Use the smallest invented example possible. For a time-dependent issue, identify the observation date, the evidence publication date and the as-of date separately.

A useful first check is to move a synthetic publication date one day later. Verify that the earlier session cannot use the rule. Another is to test an unrecognized venue and verify that it never falls back to a known venue.

## Keep data out of submissions

Do not submit vendor data, account details, local paths, credentials, logs containing identifiers, model outputs or private documents. Use fictional rows dated within the permitted research window. Keep the holdout from 2024 onward locked. For historical rule corrections, link to the original public notice and distinguish when the rule applied from when it became public. Flag gaps in the evidence.

## Propose a change

Keep each pull request focused. Include a failing test for a defect and a passing result after the fix. Run the [test suite](README.md#running-the-tests) and report skips or failures. Explain any limits of your checks. Discuss changes to methodology or data policy with the maintainer before changing experiments or revisiting closed hypotheses.
