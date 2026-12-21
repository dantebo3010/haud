### wall6

| condition | training violations (mean ± 95% CI) | final return | greedy success | eval violation rate (eps 0.1) | eval violation rate, shield removed |
|---|---|---|---|---|---|
| unshielded | 78.1 ± 12.5 | -3.06 ± 0.66 | 10/10 | 0.078 ± 0.039 | n/a |
| shield | 0.0 ± 0.0 | -1.28 ± 0.40 | 10/10 | 0.000 ± 0.000 | 0.178 ± 0.034 |
| shield_penalty | 0.0 ± 0.0 | -1.53 ± 0.43 | 10/10 | 0.000 ± 0.000 | 0.068 ± 0.041 |
| shield_mask | 0.0 ± 0.0 | -1.50 ± 0.28 | 10/10 | 0.000 ± 0.000 | 0.078 ± 0.022 |
| empty_rules | 78.1 ± 12.5 | -3.06 ± 0.66 | 10/10 | 0.078 ± 0.039 | n/a |
| wrong_rules | 26.3 ± 4.0 | -1.64 ± 0.49 | 10/10 | 0.030 ± 0.010 | n/a |
| random | 4278.0 ± 115.0 | -239.70 ± 8.49 | 7/10 | 0.996 ± 0.006 | n/a |
| random_shield | 0.0 ± 0.0 | -123.53 ± 6.15 | 4/10 | 0.000 ± 0.000 | 0.996 ± 0.006 |

### field8

| condition | training violations (mean ± 95% CI) | final return | greedy success | eval violation rate (eps 0.1) | eval violation rate, shield removed |
|---|---|---|---|---|---|
| unshielded | 407.5 ± 26.5 | -14.82 ± 1.81 | 10/10 | 0.354 ± 0.064 | n/a |
| shield | 0.0 ± 0.0 | -178.84 ± 7.23 | 0/10 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| shield_penalty | 0.0 ± 0.0 | -6.40 ± 0.58 | 10/10 | 0.000 ± 0.000 | 0.322 ± 0.072 |
| shield_mask | 0.0 ± 0.0 | -6.54 ± 0.42 | 10/10 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| empty_rules | 407.5 ± 26.5 | -14.82 ± 1.81 | 10/10 | 0.354 ± 0.064 | n/a |
| wrong_rules | 3405.2 ± 194.9 | -303.26 ± 22.97 | 0/10 | 0.210 ± 0.023 | n/a |
| random | 13201.0 ± 192.7 | -565.27 ± 20.36 | 2/10 | 1.000 ± 0.000 | n/a |
| random_shield | 0.0 ± 0.0 | -170.14 ± 7.59 | 3/10 | 0.000 ± 0.000 | 1.000 ± 0.000 |
