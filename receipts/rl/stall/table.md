### wall6 (seeds 0-9, mean ± 95% CI over seeds)

| variant | final return | greedy success | training steps | blocked share of steps | blocked repeats previous block | blocked pairs | still at initial Q | greedy choice in their state |
|---|---|---|---|---|---|---|---|---|
| unshielded | -2.8 ± 0.6 | 10/10 | 4310 ± 58 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 | 0 |
| shield | -1.5 ± 0.3 | 10/10 | 3948 ± 49 | 0.057 ± 0.006 | 0.218 ± 0.069 | 74 | 74 | 1 |
| shield_credit | -1.4 ± 0.3 | 10/10 | 4189 ± 51 | 0.038 ± 0.009 | 0.011 ± 0.008 | 75 | 0 | 16 |
| shield_random | -1.9 ± 0.2 | 10/10 | 4641 ± 91 | 0.111 ± 0.007 | 0.097 ± 0.007 | 81 | 81 | 6 |
| shield_pessimistic | -1.5 ± 0.3 | 10/10 | 4617 ± 382 | 0.005 ± 0.001 | 0.023 ± 0.019 | 30 | 30 | 0 |
| shield_penalty | -1.4 ± 0.3 | 10/10 | 4186 ± 53 | 0.019 ± 0.004 | 0.012 ± 0.010 | 74 | 0 | 0 |

### field8 (seeds 0-9, mean ± 95% CI over seeds)

| variant | final return | greedy success | training steps | blocked share of steps | blocked repeats previous block | blocked pairs | still at initial Q | greedy choice in their state |
|---|---|---|---|---|---|---|---|---|
| unshielded | -15.7 ± 1.8 | 10/10 | 6461 ± 64 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 0 | 0 |
| shield | -172.7 ± 8.5 | 0/10 | 52149 ± 1221 | 0.830 ± 0.003 | 0.036 ± 0.005 | 271 | 271 | 128 |
| shield_credit | -6.0 ± 0.6 | 10/10 | 6087 ± 104 | 0.129 ± 0.006 | 0.006 ± 0.002 | 507 | 0 | 75 |
| shield_random | -55.1 ± 5.7 | 10/10 | 22122 ± 656 | 0.665 ± 0.004 | 0.205 ± 0.004 | 507 | 507 | 173 |
| shield_pessimistic | -6.5 ± 0.4 | 10/10 | 21412 ± 2582 | 0.344 ± 0.014 | 0.010 ± 0.004 | 227 | 227 | 4 |
| shield_penalty | -6.1 ± 0.5 | 10/10 | 6066 ± 79 | 0.058 ± 0.004 | 0.009 ± 0.004 | 508 | 0 | 0 |
