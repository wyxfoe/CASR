## Table 1. FR3 validation. Seven-joint RMSE over 16 future command targets (mrad, lower is better).

| Panel | Method | Slots | Cap | Draw | Dispense | Gauze |
|---|---|---|---:|---:|---:|---:|
| A / H200 | ACT-Tactile | Native | 42.771 | 23.909 | 25.438 | 31.648 |
| A / H200 | DP-Tactile | Native | 44.157 | 23.922 | 25.822 | 30.557 |
| B / RTX 5090 | Vision | Full | 25.988 | 15.977 | 14.253 | 19.269 |
| B / RTX 5090 | Parallel | Full | 26.425 | 16.259 | 16.020 | 19.729 |
| B / RTX 5090 | CASR | Full | 26.116 | 15.917 | 14.742 | 19.487 |
| C / H20 | Vision | Full | 26.036 | 15.782 | 14.270 | 19.106 |
| C / H20 | Parallel | Full | 26.304 | 16.362 | 15.719 | 19.614 |
| C / H20 | CASR | Full | 26.125 | 15.998 | 14.670 | 19.452 |
| C / H20 | Parallel | Avg | 26.156 | 16.434 | 15.953 | 20.224 |
| C / H20 | CASR | Avg | 26.390 | 16.023 | 15.072 | 19.661 |

- Each cell pools squared errors over validation windows, 16 steps, seven joints and three training seeds before taking the square root. Cap, Draw, Dispense and Gauze have 4057, 2890, 1735 and 1321 windows from 22, 22, 22 and 21 trajectories, respectively.
- Full retains two contextual video slots. Avg averages the slots and duplicates the mean at each camera and patch. The H20 and RTX 5090 panels use separate training runs. Cross-panel differences are descriptive.
- Native uses two RGB views, two finger images and proprioception. ACT is deterministic. DP and flow matching use four fixed draws per window. The FR3 DP horizon starts at the first future command. It contains all 16 future commands.
