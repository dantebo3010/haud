# Roadmap

Every line is an open issue; nothing goes here without one. Fields, priorities
and the other Darg Labs projects are on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1).

## Now

- Run the LeRobot adapter against a real LeRobot policy in simulation, so the VLA part of the thesis rests on a test rather than a stub ([#1](https://github.com/darg-labs/haud/issues/1)).
- Add English templates for package placement and stay-at rules ([#8](https://github.com/darg-labs/haud/issues/8)).
- Test Python 3.13 in CI ([#11](https://github.com/darg-labs/haud/issues/11)).
- Make `ShieldedPolicy` safe to copy, deep-copy and pickle, as training code does with policies ([#22](https://github.com/darg-labs/haud/issues/22)).
- Give clear errors for an unknown hazard-grid map and for a missing Clingo ([#23](https://github.com/darg-labs/haud/issues/23), [#27](https://github.com/darg-labs/haud/issues/27)).
- Reproduce the RL receipt on another machine and record whether it matches ([#28](https://github.com/darg-labs/haud/issues/28)).

## Next

- Run the ROS 2 shield action server on a real ROS 2 install and test it in CI ([#3](https://github.com/darg-labs/haud/issues/3)).
- Add a Safety-Gymnasium benchmark row through a discretised action set and a hazard-prediction bridge ([#4](https://github.com/darg-labs/haud/issues/4)).
- Measure what the shield does when its world model is wrong, on a slippery hazard grid ([#14](https://github.com/darg-labs/haud/issues/14)).
- Write a guide to shielding your own Gymnasium environment ([#9](https://github.com/darg-labs/haud/issues/9)).
- Ship type stubs for the compiled extension module ([#10](https://github.com/darg-labs/haud/issues/10)).
- Turn Nav2 keepout filter masks into haud rules, so a robot's existing keep-out zones become a shield ([#31](https://github.com/darg-labs/haud/issues/31)).
- Port rus's blocks domain to haud and add `NeverHold` rules, for a manipulation task ([#35](https://github.com/darg-labs/haud/issues/35)).
- Separate the effect of the model from that of the prompt in the LLM-planner result ([#36](https://github.com/darg-labs/haud/issues/36)).
- Repeat the hazard-grid experiment with a neural learner ([#37](https://github.com/darg-labs/haud/issues/37)).
- Add a `python -m haud rules` command that shows what each rule became ([#25](https://github.com/darg-labs/haud/issues/25)), and a property test for the rule parser ([#26](https://github.com/darg-labs/haud/issues/26)).
- Add an `rgb_array` render mode ([#24](https://github.com/darg-labs/haud/issues/24)), a notebook tour of the controls ([#30](https://github.com/darg-labs/haud/issues/30)), and latency numbers from an idle machine ([#29](https://github.com/darg-labs/haud/issues/29)).

## Later

- Wrap a vision-language-action policy with haud and report interventions on a simulated task ([#2](https://github.com/darg-labs/haud/issues/2)).
- Shield continuous actions by checking a set of candidate actions ([#5](https://github.com/darg-labs/haud/issues/5)).
- Train policies that stay safe when the shield is removed ([#13](https://github.com/darg-labs/haud/issues/13)).
- Use Clingo unsatisfiable cores to repair LLM-translated rule sets ([#15](https://github.com/darg-labs/haud/issues/15)).
- Get packaging ready for PyPI and crates.io, without publishing ([#16](https://github.com/darg-labs/haud/issues/16)).
- Gate Nav2 goals with a ROS 2 node that checks them against keep-out rules ([#32](https://github.com/darg-labs/haud/issues/32)).
- Expose table-shield lookups to C and C++ controllers ([#33](https://github.com/darg-labs/haud/issues/33)).
- Shield multi-agent PettingZoo environments with per-agent and joint rules ([#34](https://github.com/darg-labs/haud/issues/34)).
- Measure when k-step trap analysis prevents dead ends, on a grid with a battery ([#38](https://github.com/darg-labs/haud/issues/38)).
- Benchmark rule translation with a larger local model on the sealed paraphrases ([#39](https://github.com/darg-labs/haud/issues/39)).
