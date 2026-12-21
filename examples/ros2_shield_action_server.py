"""SKETCH, NOT RUN: a ROS 2 action server that puts haud in front of a skill server.

ROS 2 was not installed where this was written, so this file has never been
executed and is not imported by the tests. It shows the shape of the
integration; see docs/adapters.md and https://github.com/darg-labs/haud/issues/3.

The pattern: robots expose skills as actions (for example a Nav2
``NavigateToPose`` per robot, or a custom ``ExecuteSkill`` action). A
planner sends skill goals to ``/haud/execute_skill`` instead. This node keeps
the current symbolic state (facts) from a topic, predicts the facts after the
requested skill with the same STRIPS model the planner uses, checks the rules,
and either forwards the goal to the real server or rejects it with the rule it
would break.

    ros2 run haud_ros2 shield_server --ros-args -p rules_file:=rules.lp
"""

import rclpy  # noqa: F401  (requires a ROS 2 install)
from rclpy.action import ActionClient, ActionServer, GoalResponse
from rclpy.node import Node
from std_msgs.msg import String

import haud

# A message type with fields: string skill; returns: bool ok, string detail.
# Replace with your own package's action definition.
from haud_interfaces.action import ExecuteSkill  # hypothetical package


class ShieldServer(Node):
    def __init__(self):
        super().__init__("haud_shield")
        rules_file = self.declare_parameter("rules_file", "rules.lp").value
        with open(rules_file) as f:
            self.rules = haud.compile_rules(f.read().splitlines())
        self.facts: list[str] = []
        # The current symbolic state, published by whatever tracks it
        # (a world-model node), as one fact per line.
        self.create_subscription(String, "/haud/facts", self._on_facts, 10)
        self.downstream = ActionClient(self, ExecuteSkill, "/skills/execute")
        self.server = ActionServer(
            self, ExecuteSkill, "/haud/execute_skill",
            execute_callback=self._execute, goal_callback=self._check,
        )

    def _on_facts(self, msg: String):
        self.facts = [line for line in msg.data.splitlines() if line]

    def predict(self, skill: str) -> list[str]:
        """Facts after `skill`, from your domain model (the same one the
        planner uses). For the warehouse domain this is the STRIPS update in
        haud.envs.warehouse.Universe; plug yours in here."""
        raise NotImplementedError

    def _check(self, goal_request):
        hit = self.rules.violations(self.predict(goal_request.skill))
        if hit:
            self.get_logger().warn(
                f"blocked {goal_request.skill}: would break {[self.rules.asp[i] for i in hit]}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    async def _execute(self, goal_handle):
        # Forward the accepted goal and relay the result.
        self.downstream.wait_for_server()
        handle = await self.downstream.send_goal_async(goal_handle.request)
        res = await handle.get_result_async()
        goal_handle.succeed()
        return res.result


def main():
    rclpy.init()
    rclpy.spin(ShieldServer())


if __name__ == "__main__":
    main()
