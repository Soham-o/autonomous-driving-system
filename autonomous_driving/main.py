"""
main.py
━━━━━━━
End-to-End Autonomous Driving System — Main Orchestrator
─────────────────────────────────────────────────────────
Wires together all modules and runs the full autonomy loop:

  Camera/Sensors
      ↓
  Perception (Lane + Object + Sign + Depth)
      ↓
  Decision Engine  ←──  Behavior Planner
      ↓
  Path Planner (Global A* + Local Pure Pursuit)
      ↓
  Vehicle Controller (PID Steering + Throttle + AEB)
      ↓
  CARLA Simulator

Usage
-----
  # Rule-based mode (no RL)
  python main.py --mode rule --scenario STRAIGHT_ROAD

  # RL agent mode
  python main.py --mode rl --model models/ppo_final --scenario INTERSECTION

  # Train RL
  python main.py --mode train --timesteps 500000

  # Evaluate all scenarios
  python main.py --mode eval --episodes 5

  # Launch dashboard only
  python main.py --mode dashboard
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

# ── Configure logger ─────────────────────────────────────────────────────────
Path("results").mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
logger.add("results/run.log", level="DEBUG", rotation="10 MB")

# ── Project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulation.carla_env           import CarlaEnv, Scenario
from perception.lane_detection      import LaneDetector
from perception.object_detection    import ObjectDetector
from perception.traffic_sign_detection import TrafficSignDetector
from perception.depth_estimation    import DepthEstimator
from planning.decision_engine       import DecisionEngine, PerceptionBundle
from planning.behavior_planner      import BehaviorPlanner, ScenarioContext
from planning.path_planner          import AStarPlanner, LocalPlanner, Waypoint
from control.steering_control       import VehicleController


# ════════════════════════════════════════════════════════════
# Perception Pipeline
# ════════════════════════════════════════════════════════════

class PerceptionPipeline:
    """Aggregates all perception modules into one callable."""

    def __init__(self, device: str = "cpu") -> None:
        logger.info("Initialising perception modules …")
        self.lane   = LaneDetector()
        self.obj    = ObjectDetector(device=device)
        self.sign   = TrafficSignDetector(device=device)
        self.depth  = DepthEstimator(device=device)

    def run(self, frame: np.ndarray) -> dict:
        """Run all perception modules on a single BGR frame."""
        lane_res  = self.lane.detect(frame)
        det_frame = self.obj.detect(frame)
        sign_frame= self.sign.detect(frame)
        depth_res = self.depth.estimate(frame, det_frame.detections)

        # Nearest object distances
        peds = det_frame.pedestrians()
        vehs = det_frame.vehicles()
        nearest_ped = min((d.distance_m for d in peds if d.distance_m > 0),
                          default=999.0)
        nearest_veh = min((d.distance_m for d in vehs if d.distance_m > 0),
                          default=999.0)

        return {
            "lane":           lane_res,
            "detections":     det_frame,
            "signs":          sign_frame,
            "depth":          depth_res,
            "nearest_ped_m":  nearest_ped,
            "nearest_veh_m":  nearest_veh,
            "nearest_obs_m":  depth_res.min_distance_m,
        }


# ════════════════════════════════════════════════════════════
# Autonomous Agent (Rule-Based)
# ════════════════════════════════════════════════════════════

class RuleBasedAgent:
    """
    Rule-based autonomous agent combining all planning & control modules.
    """

    def __init__(
        self,
        cruise_speed_kmh: float = 30.0,
        device: str = "cpu",
    ) -> None:
        self.perception = PerceptionPipeline(device=device)
        self.decision   = DecisionEngine(cruise_speed_kmh=cruise_speed_kmh)
        self.behavior   = BehaviorPlanner(cruise_speed_kmh=cruise_speed_kmh)
        self.planner    = AStarPlanner()
        self.local_plan = LocalPlanner()
        self.controller = VehicleController(cruise_speed_kmh=cruise_speed_kmh)

        self.behavior.start()
        self._step = 0

    def act(
        self,
        frame: np.ndarray,
        ego_x: float = 0.0,
        ego_y: float = 0.0,
        ego_heading: float = 0.0,
        current_speed_kmh: float = 0.0,
    ) -> dict:
        """Process one frame and return vehicle control commands."""
        self._step += 1

        # 1. Perception
        perc = self.perception.run(frame)
        lane  = perc["lane"]
        signs = perc["signs"]
        dets  = perc["detections"]

        # 2. Build perception bundle for decision engine
        pb = PerceptionBundle(
            lane_center_x       = lane.lane_center_x,
            lane_angle_deg      = lane.lane_angle,
            lateral_offset_m    = lane.lateral_offset,
            lane_confidence     = lane.confidence,
            nearest_vehicle_dist_m  = perc["nearest_veh_m"],
            nearest_pedestrian_dist_m = perc["nearest_ped_m"],
            nearest_obstacle_dist_m = perc["nearest_obs_m"],
            red_light           = signs.is_red_light(),
            green_light         = signs.is_green_light(),
            stop_sign           = signs.is_stop_sign(),
            current_speed_kmh   = current_speed_kmh,
        )

        # 3. Behavior planner
        ctx = ScenarioContext(
            current_speed_kmh       = current_speed_kmh,
            red_light               = signs.is_red_light(),
            stop_sign               = signs.is_stop_sign(),
            leading_vehicle_dist_m  = perc["nearest_veh_m"],
        )
        behavior = self.behavior.tick(ctx)

        # 4. Decision engine
        cmd = self.decision.decide(pb)

        # 5. Local planner steering
        steer_norm, _, goal_done = self.local_plan.compute_steering(
            ego_x, ego_y, ego_heading
        )
        # Blend decision steer with planner steer
        blended_steer = 0.5 * cmd.steering_angle + 0.5 * steer_norm

        # 6. Vehicle controller
        target_speed = min(
            cmd.target_speed_kmh,
            behavior.get("target_speed_kmh", 999.0),
        )
        ctrl = self.controller.control(
            current_speed_kmh   = current_speed_kmh,
            target_speed_kmh    = target_speed,
            heading_error_deg   = lane.lane_angle,
            cross_track_error_m = lane.lateral_offset,
            obstacle_dist_m     = perc["nearest_obs_m"],
            brake_override      = cmd.brake_force,
        )

        return {
            "throttle": ctrl.throttle,
            "brake":    ctrl.brake,
            "steer":    ctrl.steer,
            "state":    cmd.state.name,
            "reason":   cmd.reason,
            "aeb":      self.controller.aeb_active,
            "perc":     perc,
            "cmd":      cmd,
            "step":     self._step,
        }


# ════════════════════════════════════════════════════════════
# RL Agent Wrapper
# ════════════════════════════════════════════════════════════

class RLAgent:
    """Wraps a trained SB3 PPO model for inference."""

    def __init__(self, model_path: str) -> None:
        try:
            from stable_baselines3 import PPO
            self._model = PPO.load(model_path)
            logger.success(f"PPO model loaded: {model_path}")
        except Exception as exc:
            logger.warning(f"Could not load RL model: {exc}. Using random policy.")
            self._model = None

    def act(self, obs: dict) -> np.ndarray:
        if self._model is not None:
            action, _ = self._model.predict(obs, deterministic=True)
            return action
        return np.array([
            np.random.uniform(-0.2, 0.2),
            0.4, 0.0,
        ], dtype=np.float32)


# ════════════════════════════════════════════════════════════
# Run Loops
# ════════════════════════════════════════════════════════════

def run_rule_based(
    scenario_name: str = "STRAIGHT_ROAD",
    max_steps: int = 2000,
    device: str = "cpu",
) -> None:
    """Run the rule-based autonomy loop."""
    scenario = Scenario[scenario_name]
    env      = CarlaEnv(scenario=scenario)
    agent    = RuleBasedAgent(device=device)

    logger.info(f"Starting rule-based agent | Scenario: {scenario_name}")
    obs, _ = env.reset()

    total_reward = 0.0
    t_start      = time.time()

    for step in range(max_steps):
        frame = obs["camera"]
        speed = float(obs["speed"][0])

        result = agent.act(
            frame            = frame,
            current_speed_kmh= speed,
        )

        action = np.array([result["steer"], result["throttle"], result["brake"]])
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 50 == 0:
            logger.info(
                f"Step {step:5d} | "
                f"speed={speed:5.1f} km/h | "
                f"reward={reward:+.3f} | "
                f"state={result['state']:25s} | "
                f"aeb={result['aeb']}"
            )

        if terminated or truncated:
            logger.info(f"Episode ended at step {step}")
            break

    elapsed = time.time() - t_start
    logger.success(
        f"Done | Total reward: {total_reward:.2f} | "
        f"Steps: {step} | Elapsed: {elapsed:.1f}s"
    )
    env.close()


def run_rl_agent(
    model_path: str,
    scenario_name: str = "STRAIGHT_ROAD",
    max_steps: int = 2000,
) -> None:
    """Run trained RL agent inference loop."""
    scenario = Scenario[scenario_name]
    env      = CarlaEnv(scenario=scenario)
    agent    = RLAgent(model_path=model_path)

    logger.info(f"Starting RL agent | Scenario: {scenario_name}")
    obs, _ = env.reset()
    total_reward = 0.0

    for step in range(max_steps):
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 100 == 0:
            logger.info(f"Step {step:5d} | reward={reward:+.3f} | "
                        f"speed={obs['speed'][0]:.1f} km/h")

        if terminated or truncated:
            break

    logger.success(f"RL episode done | Total reward: {total_reward:.2f}")
    env.close()


def run_training(timesteps: int = 500_000, scenario_name: str = "STRAIGHT_ROAD") -> None:
    """Kick off PPO training."""
    from rl_agent.train import RLTrainer
    trainer = RLTrainer(config={
        "total_timesteps": timesteps,
        "scenario":        Scenario[scenario_name],
    })
    trainer.train()


def run_evaluation(n_episodes: int = 5, model_path: str = "models/ppo_autonomous_driver_final") -> None:
    """Run structured evaluation across all scenarios."""
    from rl_agent.evaluate import AgentEvaluator
    ev = AgentEvaluator(model_path=model_path, n_episodes=n_episodes)
    ev.load_model()
    ev.evaluate()


def launch_dashboard() -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    subprocess.run(
        ["streamlit", "run", "dashboard/app.py",
         "--server.port=8501",
         "--theme.base=dark",
         "--browser.serverAddress=localhost"],
        check=True,
    )


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="🚗 Autonomous Driving System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode rule --scenario STRAIGHT_ROAD
  python main.py --mode rl   --model models/ppo_final
  python main.py --mode train --timesteps 500000
  python main.py --mode eval  --episodes 5
  python main.py --mode dashboard
        """,
    )
    p.add_argument(
        "--mode",
        choices=["rule", "rl", "train", "eval", "dashboard", "benchmark"],
        default="rule",
        help="Operating mode",
    )
    p.add_argument(
        "--scenario",
        choices=[s.name for s in Scenario],
        default="STRAIGHT_ROAD",
        help="CARLA scenario to run",
    )
    p.add_argument("--model",      type=str, default="models/ppo_autonomous_driver_final",
                   help="Path to trained PPO model")
    p.add_argument("--timesteps",  type=int, default=500_000,
                   help="Training timesteps")
    p.add_argument("--episodes",   type=int, default=5,
                   help="Evaluation episodes per scenario")
    p.add_argument("--steps",      type=int, default=2000,
                   help="Max simulation steps per episode")
    p.add_argument("--device",     type=str, default="cpu",
                   choices=["cpu", "cuda"],
                   help="Compute device for perception models")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    banner = f"""
╔══════════════════════════════════════════════════════════╗
║      END-TO-END AUTONOMOUS DRIVING SYSTEM  v1.0          ║
║      Mode: {args.mode:<10}  Scenario: {args.scenario:<20}║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)

    if args.mode == "rule":
        run_rule_based(
            scenario_name=args.scenario,
            max_steps=args.steps,
            device=args.device,
        )
    elif args.mode == "rl":
        run_rl_agent(
            model_path=args.model,
            scenario_name=args.scenario,
            max_steps=args.steps,
        )
    elif args.mode == "train":
        run_training(
            timesteps=args.timesteps,
            scenario_name=args.scenario,
        )
    elif args.mode == "eval":
        run_evaluation(
            n_episodes=args.episodes,
            model_path=args.model,
        )
    elif args.mode == "dashboard":
        launch_dashboard()
    elif args.mode == "benchmark":
        from rl_agent.evaluate import PerceptionBenchmark
        PerceptionBenchmark.run(n_frames=100)


if __name__ == "__main__":
    main()
