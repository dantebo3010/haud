# Roadmap

Every line is an open issue; nothing goes here without one. Fields, priorities
and the other Darg Labs projects are on the
[Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1).

## Now

- Run the LeRobot adapter against a real LeRobot policy in simulation, so the VLA part of the thesis rests on a test rather than a stub ([#1](https://github.com/darg-labs/haud/issues/1)).
- Add a planner that usually succeeds when it ignores the rules, so the success cost of shielding can be measured directly ([#6](https://github.com/darg-labs/haud/issues/6)).
- Measure English-to-ASP translation on held-out paraphrases instead of the task generator's own phrasing ([#7](https://github.com/darg-labs/haud/issues/7)).
- Find out why a learner behind naive action replacement stalls on the field8 grid ([#12](https://github.com/darg-labs/haud/issues/12)).
- Add English templates for package placement and stay-at rules ([#8](https://github.com/darg-labs/haud/issues/8)).
- Test Python 3.13 in CI ([#11](https://github.com/darg-labs/haud/issues/11)).

## Next

- Run the ROS 2 shield action server on a real ROS 2 install and test it in CI ([#3](https://github.com/darg-labs/haud/issues/3)).
- Add a Safety-Gymnasium benchmark row through a discretised action set and a hazard-prediction bridge ([#4](https://github.com/darg-labs/haud/issues/4)).
- Measure what the shield does when its world model is wrong, on a slippery hazard grid ([#14](https://github.com/darg-labs/haud/issues/14)).
- Write a guide to shielding your own Gymnasium environment ([#9](https://github.com/darg-labs/haud/issues/9)).
- Ship type stubs for the compiled extension module ([#10](https://github.com/darg-labs/haud/issues/10)).

## Later

- Wrap a vision-language-action policy with haud and report interventions on a simulated task ([#2](https://github.com/darg-labs/haud/issues/2)).
- Shield continuous actions by checking a set of candidate actions ([#5](https://github.com/darg-labs/haud/issues/5)).
- Train policies that stay safe when the shield is removed ([#13](https://github.com/darg-labs/haud/issues/13)).
- Use Clingo unsatisfiable cores to repair LLM-translated rule sets ([#15](https://github.com/darg-labs/haud/issues/15)).
- Get packaging ready for PyPI and crates.io, without publishing ([#16](https://github.com/darg-labs/haud/issues/16)).
